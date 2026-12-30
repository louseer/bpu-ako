#!/usr/bin/env python3
"""Host-wide priority + FIFO fair board queue and remote-root resolver for BPU boards.

Zero external or optional stdlib C-extension dependencies (uses pure `json` + `fcntl.flock`
+ atomic `os.replace`, so it works even on custom Python builds lacking `_sqlite3` and
remains safe when `/home` is full by defaulting to `/tmp/bpu_board_queue_<uid>`).

Eliminates four critical scheduling bugs across concurrent multi-campaign runs:
1. Per-workspace private lock files (`<WS>/state/locks/board_<ip>.lock`) that had
   zero mutual exclusion across workspaces and truncated inodes with `open(..., "w")`.
2. Unfair kernel `flock` thundering-herd starvation when a subagent spawns 100+
   waiters on one board (starving single-worker Track A engines to <1% share).
3. Wrong `--remote-root /map/oe-skill-test` hardcoded for `10.68.6.101` (whose `/map`
   only has ~1 GiB free while `/userdata/oe-skill-test` has ~27+ GiB) or shared boards
   (`10.64.61.25` / `10.103.122.120` where `/tmp` must be used).
4. Accidental shell quotes in `--board` arguments (e.g. `10.64.32.115'`).

Queue semantics:
- Backed by a single host-wide directory (`/tmp/bpu_board_queue_<uid>`, override via
  `BPU_BOARD_QUEUE_DIR`), protected by a fast append-only metadata `fcntl.flock`
  (`meta.flock`) + per-board physical holder `fcntl.flock` (`board_<ip>.flock`,
  always opened in `"a+"` mode — NEVER truncated or unlinked).
- Waiters register `(ticket_id, board, pid, start_ticks, priority, campaign, model, label, kind, enqueued_at)`
  and wake strictly in `(priority ASC, campaign_fair_turn ASC, ticket_id ASC)` order after
  dead/zombie PIDs (verified via `/proc/<pid>/stat` `start_ticks`) are automatically reaped.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Iterator, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


def _load_safe_remote_roots() -> dict:
    fallback = {
        "10.68.6.101": "/userdata/oe-skill-test",
        "10.64.32.237": "/tmp",
        "10.64.61.25": "/tmp",
        "10.103.122.120": "/tmp",
        "10.64.32.229": "/map/oe-skill-test",
        "10.103.122.129": "/map/oe-skill-test",
        "10.64.32.115": "/map/oe-skill-test",
        "10.64.32.232": "/map/oe-skill-test",
        "10.64.61.147": "/map/oe-skill-test",
        "10.64.32.91": "/map/oe-skill-test",
        "10.64.32.86": "/map/oe-skill-test",
        "10.64.32.90": "/map/oe-skill-test",
        "10.103.43.129": "/map/oe-skill-test",
        "10.103.43.130": "/map/oe-skill-test",
        "10.64.32.133": "/map/oe-skill-test",
    }
    try:
        import chip_specs as _cs

        roots = {ip: str(cfg.get("workdir") or "/tmp") for ip, cfg in _cs.DEFAULT_BOARDS.items()}
        if roots:
            return roots
    except Exception:
        pass
    return fallback


def _default_queue_dir() -> str:
    env_dir = os.environ.get("BPU_BOARD_QUEUE_DIR", "").strip()
    if env_dir:
        return os.path.expanduser(env_dir)
    uid = os.getuid()
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
        return f"/dev/shm/bpu_board_queue_{uid}"
    return f"/tmp/bpu_board_queue_{uid}"


DEFAULT_QUEUE_DIR = _default_queue_dir()
BOARD_IP_CLEAN_RE = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})")

# Canonical safe remote workdirs per board IP (derived from chip_specs.DEFAULT_BOARDS SSOT)
BOARD_SAFE_REMOTE_ROOT = _load_safe_remote_roots()

# Default campaign priorities (lower number = higher priority)
DEFAULT_CAMPAIGN_PRIORITY = {
    "ota22_guikong": 10,
    "dt3in1": 10,
    "perception33": 20,
    "perception15_nv12fix": 30,
}

POLL_SLEEP_SECONDS = 1.0
DEFAULT_LOCK_TIMEOUT_SECONDS = 14400.0
UNIFIED_BOARD_LEASE_LOCK = "/tmp/.bpu_board_unified.lease"
REMOTE_BOARD_LEASE_LOCK = "/tmp/hbdk-agent-opt.board-lease"


def sanitize_board_ip(raw_board: str) -> str:
    """Strip accidental quotes/whitespace from board IP (e.g. \"10.64.32.115'\" -> \"10.64.32.115\")."""
    s = (raw_board or "").strip().strip("'\"")
    m = BOARD_IP_CLEAN_RE.search(s)
    if not m:
        raise ValueError(f"invalid board IP: {raw_board!r}")
    return m.group(1)


def _remote_idle_probe_script() -> str:
    """Build remote board idle probe command sharing `board_pool` process regexes (HWPERF-01)."""
    proc_match = (
        r"hbrt4|hrt_model|run-model|model_exec|hbm_rpc_service|hbm_infer|"
        r"simple_demo_request|ucp|dnn_|hbdk4\.|bpu_bench"
    )
    proc_exclude = (
        r"grep|hobot-log|hrut_remoteproc|unattended-upgrade|fail2ban|"
        r"networkd-dispatcher|j6p_openai_server|^ *[0-9]+ \[[A-Za-z0-9_./:-]+\]"
    )
    try:
        import board_pool as _bp

        proc_match = getattr(_bp, "BPU_PROC_MATCH_RE", proc_match)
        proc_exclude = getattr(_bp, "BPU_PROC_EXCLUDE_RE", proc_exclude)
    except Exception:
        pass
    return (
        'busy=""; '
        'for b in /sys/devices/system/bpu/bpu*; do '
        '  [ -d "$b" ] || continue; '
        '  bn=$(basename "$b"); '
        '  r=$(cat "$b/ratio" 2>/dev/null || true); '
        '  [ -z "$r" ] || [ "$r" = "0" ] || busy="$busy ${bn}.ratio=$r"; '
        '  for pr in $(awk \'$1 ~ /^[0-9]+$/ {print $1":"$2}\' "$b/users" 2>/dev/null); do '
        '    [ "${pr#*:}" = "0" ] || busy="$busy ${bn}.pid${pr%%:*}=${pr#*:}"; '
        '  done; '
        'done; '
        'p=$(ps -eo pid,stat,args 2>/dev/null '
        '  | awk \'$2 !~ /^Z/\' '
        '  | sed -E \'s/^ *([0-9]+) +[^ ]+ +/\\1 /\' '
        f'  | grep -E {shlex.quote(proc_match)} '
        f'  | grep -v -E {shlex.quote(proc_exclude)} '
        '  | head -3 | cut -c1-120 | tr \'\\n\' \';\'); '
        '[ -n "$p" ] && busy="$busy procs=[$p]"; '
        'if [ -z "$busy" ]; then echo "IDLE"; else echo "BUSY$busy"; fi'
    )


def wait_remote_board_idle(
    board_ip: str,
    *,
    ssh_user: str = "root",
    idle_span_s: float = 0.0,
    max_wait_s: float = 300.0,
    poll_s: float = 5.0,
) -> bool:
    """Poll the actual remote BPU board via SSH until confirmed idle for `idle_span_s` (HWPERF-01)."""
    ip = sanitize_board_ip(board_ip)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", ssh_user or ""):
        raise ValueError(f"invalid ssh_user: {ssh_user!r}")
    probe = _remote_idle_probe_script()
    cmd = [
        "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=8", "--", f"{ssh_user}@{ip}", probe,
    ]
    poll = max(0.2, float(poll_s))
    required_idle = max(0.0, float(idle_span_s))
    deadline = time.monotonic() + max(1.0, float(max_wait_s))
    idle_since: Optional[float] = None

    while True:
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            out = (res.stdout or "").strip()
            is_idle = (res.returncode == 0 and out.startswith("IDLE"))
        except Exception:
            is_idle = False

        now = time.monotonic()
        if is_idle:
            if idle_since is None:
                idle_since = now
            if (now - idle_since) >= required_idle:
                return True
        else:
            idle_since = None

        if now >= deadline:
            return False
        time.sleep(min(poll, max(0.1, deadline - now)))


def wait_active_board_runners(board_ip: str, max_wait_s: float = 300.0, poll_s: float = 2.0) -> bool:
    """Wait ONLY for actual on-board runner leaf processes (never outer lock-waiting bench_hbm/gate_e0!)."""
    ip = sanitize_board_ip(board_ip)
    leaf_markers = {"safe_hbm_perf_dev.py", "eval_outputs_dev.py", "pure_timing_dev.py", "strict_bench_dev.py"}
    my_pid = os.getpid()
    t0 = time.monotonic()
    while (time.monotonic() - t0) < max_wait_s:
        if not os.path.exists("/proc"):
            return True
        busy = False
        for pid in os.listdir("/proc"):
            if not pid.isdigit() or int(pid) == my_pid:
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as fh:
                    args = [x for x in fh.read().decode("utf-8", "ignore").split("\x00") if x]
                if not args or ip not in args:
                    continue
                if any(os.path.basename(x) in leaf_markers for x in args[1:]):
                    busy = True
                    break
            except Exception:
                continue
        if not busy:
            return True
        time.sleep(poll_s)
    return False


def resolve_remote_root(board_ip: str, requested_root: Optional[str] = None) -> str:
    """Ensure board-appropriate remote root (prevents filling /map on .101 or /userdata on .25)."""
    ip = sanitize_board_ip(board_ip)
    safe_default = BOARD_SAFE_REMOTE_ROOT.get(ip)
    if not requested_root:
        return safe_default or "/tmp"
    req = requested_root.rstrip("/")
    if ip == "10.68.6.101" and req.startswith("/map"):
        return "/userdata/oe-skill-test"
    if ip == "10.64.32.237" and req.startswith("/map"):
        return "/tmp"
    if ip in ("10.64.61.25", "10.103.122.120") and req.startswith(("/map", "/userdata")):
        return "/tmp"
    return req


def resolve_campaign_priority(
    campaign: str, kind: str = "bench", explicit_priority: Optional[int] = None
) -> int:
    """Compute numeric priority (lower = served earlier). Base=-5, Gate=-2 within campaign."""
    if explicit_priority is not None:
        base = int(explicit_priority)
    elif os.environ.get("BPU_BOARD_PRIORITY"):
        base = int(os.environ["BPU_BOARD_PRIORITY"])
    else:
        base = 50
        cname = (campaign or "").lower()
        for key, prio in DEFAULT_CAMPAIGN_PRIORITY.items():
            if key in cname:
                base = prio
                break
    if kind == "base":
        return base - 5
    if kind == "gate":
        return base - 2
    return base


def _proc_start_ticks(pid: int) -> Optional[int]:
    """Read Linux `/proc/<pid>/stat` starttime (field 22) and verify process is not a zombie."""
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists("/proc"):
        try:
            with open(stat_path, "r", encoding="utf-8", errors="replace") as sfh:
                raw = sfh.read()
            rparen = raw.rfind(")")
            if rparen < 0:
                return None
            after = raw[rparen + 2 :].split()
            if after[0] == "Z":
                return None
            return int(after[19])
        except Exception:
            return None
    try:
        os.kill(pid, 0)
        return 1
    except OSError:
        return None


def _is_entry_alive(pid: int, recorded_ticks: int) -> bool:
    cur_ticks = _proc_start_ticks(pid)
    if cur_ticks is None:
        return False
    if recorded_ticks > 0 and cur_ticks > 0 and cur_ticks != recorded_ticks:
        return False
    return True


def _empty_state() -> dict:
    return {"next_ticket_id": 1, "waiters": [], "campaign_turns": {}}


@contextmanager
def _locked_state(queue_dir: str, write: bool = True) -> Iterator[dict]:
    os.makedirs(queue_dir, mode=0o755, exist_ok=True)
    meta_lock_path = os.path.join(queue_dir, "meta.flock")
    state_path = os.path.join(queue_dir, "queue_state_v1.json")
    with open(meta_lock_path, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            state = _empty_state()
            if os.path.exists(state_path):
                try:
                    with open(state_path, "r", encoding="utf-8") as rfh:
                        loaded = json.load(rfh)
                    if isinstance(loaded, dict) and "waiters" in loaded:
                        state = loaded
                    else:
                        raise ValueError("missing 'waiters' key or non-dict queue state")
                except Exception as exc:
                    bak_path = f"{state_path}.corrupt.{int(time.time())}.{os.getpid()}"
                    try:
                        shutil.copy2(state_path, bak_path)
                    except OSError:
                        bak_path = "<backup-failed>"
                    print(
                        f"[board_lock] WARN: corrupt queue state {state_path} ({exc}); "
                        f"backed up to {bak_path} and reinitialized empty state.",
                        file=sys.stderr,
                    )
            yield state
            if write:
                tmp_path = f"{state_path}.tmp.{os.getpid()}"
                with open(tmp_path, "w", encoding="utf-8") as wfh:
                    json.dump(state, wfh, ensure_ascii=False)
                os.replace(tmp_path, state_path)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _reap_dead_in_state(state: dict, board: Optional[str] = None) -> int:
    kept = []
    reaped = 0
    for w in state.get("waiters", []):
        if board and w.get("board") != board:
            kept.append(w)
            continue
        if _is_entry_alive(int(w["pid"]), int(w.get("start_ticks", 0))):
            kept.append(w)
        else:
            reaped += 1
    state["waiters"] = kept
    return reaped


def _pick_next_ticket_in_state(state: dict, board: str, fair_share: bool = True) -> Optional[int]:
    waiting = [
        w for w in state.get("waiters", [])
        if w.get("board") == board and w.get("state") == "waiting"
    ]
    if not waiting:
        return None
    waiting.sort(key=lambda w: (int(w["priority"]), int(w["ticket_id"])))
    if not fair_share:
        return int(waiting[0]["ticket_id"])

    top_prio = int(waiting[0]["priority"])
    tier_rows = [w for w in waiting if int(w["priority"]) == top_prio]
    turns = (state.get("campaign_turns") or {}).get(board) or {}
    best_per_campaign = {}
    for w in tier_rows:
        camp = str(w.get("campaign", "default"))
        if camp not in best_per_campaign:
            best_per_campaign[camp] = (
                float(turns.get(camp, 0.0)),
                float(w.get("enqueued_at", 0.0)),
                int(w["ticket_id"]),
            )
    chosen = min(best_per_campaign.values())
    return int(chosen[2])


class RemoteBoardFlock:
    """Board-side SSH advisory flock (`/tmp/.bpu_board_unified.lease` + `/tmp/hbdk-agent-opt.board-lease`)."""

    def __init__(self, board_ip: str, ssh_user: str = "root", timeout_s: float = 1800.0):
        self.board_ip = sanitize_board_ip(board_ip)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", ssh_user or ""):
            raise ValueError(f"invalid ssh_user: {ssh_user!r}")
        self.ssh_user = ssh_user
        self.timeout_s = max(5.0, float(timeout_s))
        self.proc: Optional[subprocess.Popen] = None
        self.last_error: str = ""

    def acquire(self) -> bool:
        timeout_int = max(1, int(round(self.timeout_s)))
        # HWPERF-01: Use integer `flock -w` (BusyBox & util-linux compatible) and support
        # regular lock files (as well as pre-existing lock directories) without `test -d` failure.
        script = (
            f"set -eu; ulock='{UNIFIED_BOARD_LEASE_LOCK}'; llock='{REMOTE_BOARD_LEASE_LOCK}'; "
            "if [ -d \"$ulock\" ]; then exec 9<\"$ulock\"; else exec 9>>\"$ulock\"; fi; "
            "if [ -d \"$llock\" ]; then exec 8<\"$llock\"; else exec 8>>\"$llock\"; fi; "
            f"flock -x -w {timeout_int} 9 || exit 75; "
            f"flock -x -w {timeout_int} 8 || exit 75; "
            "echo HELD; while IFS= read -r _; do echo HELD; done"
        )
        cmd = [
            "ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
            "--", f"{self.ssh_user}@{self.board_ip}", script,
        ]
        self.last_error = ""
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
            )
            line = self.proc.stdout.readline().decode("utf-8", "replace").strip() if self.proc.stdout else ""
            if line == "HELD" and self.proc.poll() is None:
                return True
            err_b = b""
            if self.proc.stderr is not None:
                try:
                    err_b = self.proc.stderr.read() or b""
                except Exception:
                    err_b = b""
            rc = self.proc.poll()
            self.last_error = f"rc={rc} stdout={line!r} stderr={err_b.decode('utf-8', 'replace').strip()!r}"
        except Exception as exc:
            self.last_error = f"exception={exc!r}"
        self.release()
        return False

    def release(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass


@contextmanager
def acquire_board(
    board_ip: str,
    *,
    campaign: str = "default",
    model: str = "-",
    label: str = "-",
    kind: str = "bench",
    priority: Optional[int] = None,
    timeout_s: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
    fair_share: bool = True,
    also_remote_lease: bool = False,
    allow_local_only: bool = False,
    ssh_user: str = "root",
    queue_dir: Optional[str] = None,
    poll_s: float = POLL_SLEEP_SECONDS,
) -> Iterator[dict]:
    """Acquire exclusive, priority+FIFO fair host-wide access to `board_ip`."""
    ip = sanitize_board_ip(board_ip)
    qdir = os.path.expanduser(queue_dir or DEFAULT_QUEUE_DIR)
    os.makedirs(qdir, mode=0o755, exist_ok=True)
    # Physical flock file opened in "a+" mode — NEVER truncated with "w"!
    flock_path = os.path.join(qdir, f"board_{ip.replace('.', '_')}.flock")
    pid = os.getpid()
    ticks = _proc_start_ticks(pid) or 1
    eff_prio = resolve_campaign_priority(
        campaign, kind="base" if label == "base" else kind, explicit_priority=priority
    )

    ticket_id: Optional[int] = None
    flock_fh = open(flock_path, "a+", encoding="utf-8")
    remote_lease: Optional[RemoteBoardFlock] = None
    acquired_flock = False
    t0 = time.monotonic()

    try:
        with _locked_state(qdir, write=True) as state:
            _reap_dead_in_state(state, ip)
            ticket_id = int(state.get("next_ticket_id", 1))
            state["next_ticket_id"] = ticket_id + 1
            state.setdefault("waiters", []).append(
                {
                    "ticket_id": ticket_id,
                    "board": ip,
                    "pid": pid,
                    "start_ticks": ticks,
                    "priority": eff_prio,
                    "campaign": campaign,
                    "model": model,
                    "label": label,
                    "kind": kind,
                    "state": "waiting",
                    "enqueued_at": time.time(),
                    "acquired_at": None,
                }
            )

        while True:
            if (time.monotonic() - t0) > timeout_s:
                raise TimeoutError(
                    f"timed out after {timeout_s:.0f}s waiting for board {ip} (ticket={ticket_id})"
                )

            got_turn = False
            with _locked_state(qdir, write=True) as state:
                _reap_dead_in_state(state, ip)
                holders = [
                    w for w in state.get("waiters", [])
                    if w.get("board") == ip and w.get("state") == "holding"
                ]
                next_tid = None if holders else _pick_next_ticket_in_state(state, ip, fair_share=fair_share)
                if not holders and next_tid == ticket_id:
                    try:
                        fcntl.flock(flock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired_flock = True
                    except BlockingIOError:
                        acquired_flock = False

                    if acquired_flock:
                        now_ts = time.time()
                        for w in state.get("waiters", []):
                            if int(w["ticket_id"]) == ticket_id:
                                w["state"] = "holding"
                                w["acquired_at"] = now_ts
                                break
                        state.setdefault("campaign_turns", {}).setdefault(ip, {})[campaign] = now_ts
                        got_turn = True

            if got_turn:
                break
            time.sleep(poll_s)

        if also_remote_lease:
            rl = RemoteBoardFlock(
                ip,
                ssh_user=ssh_user,
                timeout_s=min(1800.0, max(30.0, timeout_s - (time.monotonic() - t0))),
            )
            if rl.acquire():
                remote_lease = rl
            elif not allow_local_only:
                raise RuntimeError(
                    f"Failed to acquire remote board lease on {ip} ({rl.last_error or 'unknown error'}). "
                    "Pass allow_local_only=True only when explicitly bypassing cross-host locking."
                )

        yield {
            "ticket_id": ticket_id,
            "board": ip,
            "priority": eff_prio,
            "waited_s": round(time.monotonic() - t0, 2),
            "remote_root": resolve_remote_root(ip),
            "remote_lease_held": remote_lease is not None,
        }
    finally:
        if remote_lease is not None:
            remote_lease.release()
        if ticket_id is not None:
            try:
                with _locked_state(qdir, write=True) as state:
                    state["waiters"] = [
                        w for w in state.get("waiters", []) if int(w.get("ticket_id", -1)) != ticket_id
                    ]
            except Exception:
                pass
        if acquired_flock:
            try:
                fcntl.flock(flock_fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        try:
            flock_fh.close()
        except Exception:
            pass


@contextmanager
def BoardFairLock(
    board_ip: str,
    *,
    caller: str = "ako-board-fabric",
    timeout_sec: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
    idle_guard_sec: int = 0,
    ssh_user: str = "root",
    allow_local_only: bool = False,
) -> Iterator[dict]:
    """Unified context manager acquiring host fair-queue + board-side lease + remote idle guard (HWPERF-01)."""
    with acquire_board(
        board_ip,
        campaign=caller,
        timeout_s=float(timeout_sec),
        also_remote_lease=True,
        allow_local_only=allow_local_only,
        ssh_user=ssh_user,
    ) as lease_info:
        if idle_guard_sec > 0:
            ok_idle = wait_remote_board_idle(
                board_ip,
                ssh_user=ssh_user,
                idle_span_s=float(idle_guard_sec),
                max_wait_s=max(float(idle_guard_sec) * 3.0, min(float(timeout_sec), 1800.0)),
            )
            if not ok_idle:
                raise TimeoutError(
                    f"Board {board_ip} did not confirm {idle_guard_sec}s remote idle within guard timeout."
                )
        yield lease_info


def queue_status(queue_dir: Optional[str] = None) -> dict:
    qdir = os.path.expanduser(queue_dir or DEFAULT_QUEUE_DIR)
    if not os.path.exists(os.path.join(qdir, "queue_state_v1.json")):
        return {"queue_dir": qdir, "reaped": 0, "boards": {}}
    with _locked_state(qdir, write=True) as state:
        reaped = _reap_dead_in_state(state)
        rows = list(state.get("waiters", []))

    rows.sort(key=lambda w: (w["board"], 0 if w["state"] == "holding" else 1, int(w["priority"]), int(w["ticket_id"])))
    now = time.time()
    boards: dict = {}
    for w in rows:
        b = w["board"]
        b_entry = boards.setdefault(b, {"holder": None, "waiting_count": 0, "waiters": []})
        acq = w.get("acquired_at")
        enq = float(w.get("enqueued_at", now))
        item = {
            "ticket_id": int(w["ticket_id"]),
            "pid": int(w["pid"]),
            "priority": int(w["priority"]),
            "campaign": w["campaign"],
            "model": w["model"],
            "label": w["label"],
            "kind": w["kind"],
            "state": w["state"],
            "wait_s": round((acq or now) - enq, 1),
            "held_s": round(now - acq, 1) if acq else None,
        }
        if w["state"] == "holding":
            b_entry["holder"] = item
        else:
            b_entry["waiting_count"] += 1
            b_entry["waiters"].append(item)
    return {"queue_dir": qdir, "reaped": reaped, "boards": boards}


def main() -> int:
    ap = argparse.ArgumentParser(description="Host-wide priority + FIFO fair BPU board queue.")
    sub = ap.add_subparsers(dest="subcmd")

    p_st = sub.add_parser("status", help="Show active holders and queued waiters across all boards")
    p_st.add_argument("--json", action="store_true")
    p_st.add_argument("--queue-dir", default=None)

    p_run = sub.add_parser("run", help="Run a command while holding the fair board lock")
    p_run.add_argument("--board", required=True)
    p_run.add_argument("--campaign", default="cli")
    p_run.add_argument("--model", default="-")
    p_run.add_argument("--label", default="-")
    p_run.add_argument("--kind", default="bench")
    p_run.add_argument("--priority", type=int, default=None)
    p_run.add_argument("--timeout", type=float, default=DEFAULT_LOCK_TIMEOUT_SECONDS)
    p_run.add_argument("--remote-lease", action="store_true")
    p_run.add_argument("--allow-local-only", action="store_true")
    p_run.add_argument("--ssh-user", default="root")
    p_run.add_argument("--queue-dir", default=None)
    p_run.add_argument("command", nargs=argparse.REMAINDER)

    p_rr = sub.add_parser("resolve-root", help="Resolve canonical safe remote workdir root for a board IP")
    p_rr.add_argument("--board", required=True)
    p_rr.add_argument("--requested-root", default=None)

    args = ap.parse_args()
    if args.subcmd in (None, "status"):
        st = queue_status(getattr(args, "queue_dir", None))
        if getattr(args, "json", False):
            print(json.dumps(st, ensure_ascii=False, indent=2))
        else:
            if not st["boards"]:
                print(f"BPU board queue empty (dir={st['queue_dir']}, reaped={st['reaped']})")
            for b, info in sorted(st["boards"].items()):
                h = info["holder"]
                h_str = (
                    f"HOLDING pid={h['pid']} {h['campaign']}:{h['model']}/{h['label']}({h['kind']}) prio={h['priority']} held={h['held_s']}s"
                    if h else "IDLE"
                )
                print(f"[{b}] {h_str} | waiting={info['waiting_count']}")
                for w in info["waiters"][:8]:
                    print(
                        f"    #{w['ticket_id']} prio={w['priority']} {w['campaign']}:{w['model']}/{w['label']}({w['kind']}) pid={w['pid']} wait={w['wait_s']}s"
                    )
                if info["waiting_count"] > 8:
                    print(f"    ... +{info['waiting_count'] - 8} more")
        return 0

    if args.subcmd == "resolve-root":
        print(resolve_remote_root(args.board, args.requested_root))
        return 0

    if args.subcmd == "run":
        cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not cmd:
            ap.error("expected -- COMMAND [ARGS ...]")
        with acquire_board(
            args.board,
            campaign=args.campaign,
            model=args.model,
            label=args.label,
            kind=args.kind,
            priority=args.priority,
            timeout_s=args.timeout,
            also_remote_lease=args.remote_lease,
            allow_local_only=args.allow_local_only,
            ssh_user=args.ssh_user,
            queue_dir=args.queue_dir,
        ):
            p = subprocess.run(cmd)
            return p.returncode
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
