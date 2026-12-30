#!/usr/bin/env python3
"""Multi-board BPU pool probe, selector, lease coordinator, and hbdk-agent-opt exporter.

Discovers all configured J6P / J6H / J6M / S6P boards via `chip_specs.parse_env_board_file()`
(`~/.horizon/.env.board` + `~/.horizon/boards.json` + `~/.dsh/oe-skills/workspace/.horizon/`),
probes live reachability / BPU idle status / ION carveout free / workdir & root disk free /
NIC speed / live temperature / active board leases in parallel over passwordless SSH, and provides:

  1. `status`: live table or JSON of all boards in the pool (with disk/temp/lease diagnostics)
  2. `pick`:   select 1..N optimal idle healthy boards matching `--chip`, `--min-ion-gb`,
               `--min-disk-gb`, `--min-root-gb`, `--max-temp-c`, `--prefer`, `--exclude`,
               `--no-shared`, `--allow-busy`, with optional `--claim-ttl <sec>` soft-lease
  3. `release`: release a previously claimed soft-lease by token or board IP
  4. `export-agent-opt`: emit `boards:` YAML list compatible with `hbdk-agent-opt`
                         `site_profile.yaml` / `portfolio.yaml` (`BoardTarget`)

Safety rule:
  - `status` and default `pick` (without `--claim-ttl`) are strictly read-only SSH probes.
  - Never calls RemoteBPU or modifies system config / foreign processes.
  - Shared busy-process detection regex is unified with `board_bench.sh` (`idle_once.sh` / `mon.sh`)
    so `board_pool.py` and `board_bench.sh` never disagree on IDLE vs BUSY.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import chip_specs  # noqa: E402

DEFAULT_SSH_TIMEOUT_S = 5
BYTES_PER_GIB = float(1024 ** 3)
KB_PER_GIB = float(1024 ** 2)
DEFAULT_MIN_ROOT_GB = 0.5
DEFAULT_MAX_TEMP_C = 85.0
AMPLE_DISK_GB = 5.0
LARGE_ION_THRESHOLD_GB = 2.0
LOCAL_LEASE_DIR = os.path.expanduser("~/.horizon/board_leases")
REMOTE_LEASE_FILE = "/tmp/.bpu_board_pool.lease"

# Unified BPU-active process regex shared across board_pool.py and board_bench.sh.
# Intentionally excludes generic `python` (e.g. idle HTTP/OpenAI wrapper scripts like Muse
# whose BPU engine is absent/defunct) — real BPU python workloads either appear in
# `/sys/devices/system/bpu/bpu*/users` (ratio > 0) or match `hbdk4|hbm_infer|bpu_bench`.
BPU_PROC_MATCH_RE = (
    r"hbrt4|hrt_model|run-model|model_exec|hbm_rpc_service|hbm_infer|"
    r"simple_demo_request|ucp|dnn_|hbdk4\.|bpu_bench"
)
BPU_PROC_EXCLUDE_RE = (
    r"grep|hobot-log|hrut_remoteproc|unattended-upgrade|fail2ban|"
    r"networkd-dispatcher|j6p_openai_server|^ *[0-9]+ \[[A-Za-z0-9_./:-]+\]"
)

PROBE_REMOTE_CMD = r"""
busy=""
for i in 0 1 2 3; do
  b=/sys/devices/system/bpu/bpu$i
  r=$(cat $b/ratio 2>/dev/null)
  [ -z "$r" ] || [ "$r" = "0" ] || busy="$busy bpu$i.ratio=$r"
  for pr in $(awk '$1 ~ /^[0-9]+$/ {print $1":"$2}' $b/users 2>/dev/null); do
    [ "${pr#*:}" = "0" ] || busy="$busy bpu$i.pid${pr%%:*}=${pr#*:}"
  done
done
procs=$(ps -eo pid,stat,args 2>/dev/null \
  | awk '$2 !~ /^Z/' \
  | sed -E 's/^ *([0-9]+) +[^ ]+ +/\1 /' \
  | grep -E '__PROC_MATCH__' \
  | grep -v -E '__PROC_EXCLUDE__' \
  | head -2 | cut -c1-80 | tr '\n' ';')
[ -n "$procs" ] && busy="$busy procs=[$procs]"
lease_info=""
if [ -f "__LEASE_FILE__" ]; then
  now_s=$(date +%s 2>/dev/null || echo 0)
  exp_s=$(awk -F= '$1=="expires_at"{print $2; exit}' "__LEASE_FILE__" 2>/dev/null)
  holder=$(awk -F= '$1=="holder"{print $2; exit}' "__LEASE_FILE__" 2>/dev/null)
  token=$(awk -F= '$1=="token"{print $2; exit}' "__LEASE_FILE__" 2>/dev/null)
  if [ -n "$exp_s" ] && [ "$exp_s" -gt "$now_s" ] 2>/dev/null; then
    rem=$((exp_s - now_s))
    lease_info="${holder:-unknown}:${token:-none}:${rem}s"
  fi
fi
carve_tot=$(grep -m1 "heap total size" /sys/kernel/debug/ion/heaps/carveout 2>/dev/null | awk '{print $NF}')
carve_used=$(awk '/^[[:space:]]*total[[:space:]]+[0-9]+/ {print $2; exit}' /sys/kernel/debug/ion/heaps/carveout 2>/dev/null)
freq=$(cat /sys/devices/system/bpu/bpu0/devfreq/*/cur_freq 2>/dev/null | head -1)
speed=$(ethtool eth0 2>/dev/null | awk '/Speed:/ {gsub(/[^0-9]/,"",$2); print $2; exit}')
wd=__WORKDIR__
wd_probe="$wd"
[ -d "$wd_probe" ] || wd_probe=$(dirname "$wd")
[ -d "$wd_probe" ] || wd_probe=/tmp
disk_kb=$(df -k "$wd_probe" 2>/dev/null | awk 'NR==2 {print $4}')
root_kb=$(df -k / 2>/dev/null | awk 'NR==2 {print $4}')
temp_mc=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -nr | head -1)
printf "BUSY=%s\nLEASE=%s\nCARVE_TOT=%s\nCARVE_USED=%s\nFREQ=%s\nSPEED=%s\nDISK_KB=%s\nROOT_KB=%s\nTEMP_MC=%s\n" \
  "$busy" "$lease_info" "${carve_tot:-0}" "${carve_used:-0}" "${freq:-0}" "${speed:-0}" "${disk_kb:-0}" "${root_kb:-0}" "${temp_mc:-0}"
"""


def _parse_int(val: Any, default: int = 0) -> int:
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return default


def _local_lease_path(board_ip: str, lease_dir: str = LOCAL_LEASE_DIR) -> str:
    safe_ip = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in board_ip)
    return os.path.join(lease_dir, f"{safe_ip}.lease.json")


def read_local_lease(
    board_ip: str,
    *,
    lease_dir: str = LOCAL_LEASE_DIR,
    now_s: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Return active local soft-lease dict if unexpired, else None."""
    path = _local_lease_path(board_ip, lease_dir=lease_dir)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    now = time.time() if now_s is None else now_s
    expires_at = float(data.get("expires_at") or 0.0)
    if expires_at <= now:
        return None
    return {
        **data,
        "remaining_s": max(1, int(expires_at - now)),
    }


def _local_lease_flock_path(board_ip: str, lease_dir: str = LOCAL_LEASE_DIR) -> str:
    safe_ip = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in board_ip)
    return os.path.join(lease_dir, f".{safe_ip}.lease.flock")


@contextmanager
def _lease_mutex(board_ip: str, lease_dir: str = LOCAL_LEASE_DIR) -> Iterator[None]:
    """Non-unlinked per-board advisory `fcntl.flock` protecting local lease check/unlink/create (HWPERF-04)."""
    os.makedirs(lease_dir, exist_ok=True)
    lpath = _local_lease_flock_path(board_ip, lease_dir=lease_dir)
    with open(lpath, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def write_local_lease(
    board_ip: str,
    *,
    ttl_s: int,
    holder: str = "",
    token: str = "",
    lease_dir: str = LOCAL_LEASE_DIR,
    now_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Atomically create a local soft-lease file under per-board `fcntl.flock` (zero TOCTOU — HWPERF-04)."""
    os.makedirs(lease_dir, exist_ok=True)
    path = _local_lease_path(board_ip, lease_dir=lease_dir)
    with _lease_mutex(board_ip, lease_dir=lease_dir):
        now = time.time() if now_s is None else now_s
        existing = read_local_lease(board_ip, lease_dir=lease_dir, now_s=now)
        if existing is not None:
            raise RuntimeError(
                f"board {board_ip} already locally leased by {existing.get('holder')} "
                f"({existing.get('remaining_s')}s left)"
            )
        if os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass
        lease_token = token or uuid.uuid4().hex[:12]
        lease_holder = holder or f"{os.environ.get('USER', 'user')}@{socket.gethostname()}:{os.getpid()}"
        payload = {
            "board_ip": board_ip,
            "token": lease_token,
            "holder": lease_holder,
            "created_at": int(now),
            "expires_at": int(now + max(1, ttl_s)),
            "ttl_s": int(max(1, ttl_s)),
        }
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return payload


def release_local_lease(
    board_ip: str,
    *,
    token: Optional[str] = None,
    lease_dir: str = LOCAL_LEASE_DIR,
) -> bool:
    """Release a local soft-lease atomically under per-board `fcntl.flock` (HWPERF-04)."""
    path = _local_lease_path(board_ip, lease_dir=lease_dir)
    if not os.path.isdir(lease_dir):
        return False
    with _lease_mutex(board_ip, lease_dir=lease_dir):
        if not os.path.isfile(path):
            return False
        if token:
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                if data.get("token") != token:
                    return False
            except (OSError, ValueError):
                return False
        try:
            os.unlink(path)
            return True
        except OSError:
            return False


def _render_probe_cmd(workdir: str) -> str:
    # HWPERF-03: Strict shlex.quote prevents $(...), backticks, $VAR, or quotes executing on board as root.
    safe_wd = shlex.quote(str(workdir or "/tmp"))
    return (
        PROBE_REMOTE_CMD
        .replace("__WORKDIR__", safe_wd)
        .replace("__PROC_MATCH__", BPU_PROC_MATCH_RE)
        .replace("__PROC_EXCLUDE__", BPU_PROC_EXCLUDE_RE)
        .replace("__LEASE_FILE__", REMOTE_LEASE_FILE)
    )


def probe_one_board(
    bcfg: Dict[str, Any],
    timeout_s: int = DEFAULT_SSH_TIMEOUT_S,
    lease_dir: str = LOCAL_LEASE_DIR,
) -> Dict[str, Any]:
    """Probe a single board over non-interactive SSH and return an immutable status dict."""
    ip = bcfg["board_ip"]
    user = bcfg.get("ssh_user", "root")
    workdir = bcfg.get("workdir", "/tmp")
    cmd = _render_probe_cmd(workdir)
    local_lease = read_local_lease(ip, lease_dir=lease_dir)
    local_lease_str = (
        f"local:{local_lease['holder']}:{local_lease['remaining_s']}s"
        if local_lease is not None
        else ""
    )
    base = {
        "name": bcfg.get("name") or f"{bcfg['chip_key']}-{ip.split('.')[-1]}",
        "board_ip": ip,
        "ssh_user": user,
        "chip_key": bcfg["chip_key"],
        "is_shared": bool(bcfg.get("is_shared", False)),
        "idle_span_s": int(bcfg.get("idle_span_s", 10)),
        "workdir": workdir,
        "cfg_ion_gb": float(bcfg.get("ion_carveout_gb", 2.0)),
        "cfg_nic_mbps": int(bcfg.get("nic_speed_mbps", 1000)),
        "priority": int(bcfg.get("priority", 80 if bcfg.get("is_shared") else 50)),
        "pool_rank": int(bcfg["pool_rank"]) if bcfg.get("pool_rank") is not None else 999,
        "bpulib_version": str(bcfg.get("bpulib_version") or ""),
        "bpu_fw_version": str(bcfg.get("bpu_fw_version") or ""),
        "role": bcfg.get("role", ""),
        "reachable": False,
        "idle": False,
        "busy_reason": "",
        "lease": local_lease_str,
        "ion_total_gb": float(bcfg.get("ion_carveout_gb", 2.0)),
        "ion_free_gb": 0.0,
        "disk_free_gb": 0.0,
        "root_free_gb": 0.0,
        "nic_speed_mbps": int(bcfg.get("nic_speed_mbps", 1000)),
        "bpu_freq_ghz": None,
        "max_temp_c": None,
        "error": "",
    }
    try:
        proc = subprocess.run(
            [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"ConnectTimeout={timeout_s}",
                f"{user}@{ip}",
                cmd,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s + 4,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {**base, "error": str(exc)}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"ssh rc={proc.returncode}").strip().splitlines()[-1]
        return {**base, "error": err}

    kv: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    busy = kv.get("BUSY", "").strip()
    remote_lease = kv.get("LEASE", "").strip()
    lease_combined = "; ".join(x for x in (local_lease_str, f"remote:{remote_lease}" if remote_lease else "") if x)
    carve_tot = _parse_int(kv.get("CARVE_TOT"))
    carve_used = _parse_int(kv.get("CARVE_USED"))
    carve_free = max(0, carve_tot - carve_used) if carve_tot > 0 else 0
    freq_hz = _parse_int(kv.get("FREQ"))
    speed = _parse_int(kv.get("SPEED"))
    disk_kb = _parse_int(kv.get("DISK_KB"))
    root_kb = _parse_int(kv.get("ROOT_KB"))
    temp_raw = _parse_int(kv.get("TEMP_MC"))

    # J6P thermal sysfs reports micro-Celsius (e.g. 30173000) or milli-Celsius (e.g. 30173)
    temp_c: Optional[float] = None
    if temp_raw > 1_000_000:
        temp_c = round(temp_raw / 1_000_000.0, 1)
    elif temp_raw > 1_000:
        temp_c = round(temp_raw / 1_000.0, 1)
    elif temp_raw > 0:
        temp_c = float(temp_raw)

    ion_tot_gb = round(carve_tot / BYTES_PER_GIB, 2) if carve_tot > 0 else base["cfg_ion_gb"]
    ion_free_gb = round(carve_free / BYTES_PER_GIB, 2) if carve_tot > 0 else base["cfg_ion_gb"]
    busy_full = "; ".join(x for x in (busy, f"lease=[{lease_combined}]" if lease_combined else "") if x)

    return {
        **base,
        "reachable": True,
        "idle": (busy == "" and lease_combined == ""),
        "busy_reason": busy_full,
        "lease": lease_combined,
        "ion_total_gb": ion_tot_gb,
        "ion_free_gb": ion_free_gb,
        "disk_free_gb": round(disk_kb / KB_PER_GIB, 2),
        "root_free_gb": round(root_kb / KB_PER_GIB, 2),
        "nic_speed_mbps": speed if speed > 0 else base["cfg_nic_mbps"],
        "bpu_freq_ghz": round(freq_hz / 1e9, 3) if freq_hz > 0 else None,
        "max_temp_c": temp_c,
    }


def probe_pool(
    chip: Optional[str] = "j6p",
    env_path: str = "~/.horizon/.env.board",
    timeout_s: int = DEFAULT_SSH_TIMEOUT_S,
    lease_dir: str = LOCAL_LEASE_DIR,
) -> List[Dict[str, Any]]:
    boards = chip_specs.list_boards(chip=chip, env_path=env_path)
    if not boards:
        return []
    max_workers = min(8, len(boards))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(probe_one_board, b, timeout_s, lease_dir) for b in boards]
        return [f.result() for f in futs]


def _default_board_priority(st: Dict[str, Any]) -> Tuple[int, int]:
    """Return (pool_rank, priority) where smaller is more preferred.

    Dedicated J6P boards follow `BOARD_POOL_NASH_P` order (.229 priority 10, .237 15, .129 25,
    .115 20, .232 30), ahead of legacy-kernel boards (.101 priority 40, .147 priority 50) and shared
    boards (80). Dedicated J6H boards follow `BOARD_POOL_NASH_H` order (.43.130/.32.133/.43.129
    priorities 52/54/56). Dedicated J6M boards follow `BOARD_POOL_NASH_M` order (.91/.86/.90
    priorities 60/65/70).
    """
    pool_rank = st.get("pool_rank")
    prio = st.get("priority")
    return (
        int(pool_rank) if pool_rank is not None else 999,
        int(prio) if prio is not None else (80 if st.get("is_shared") else 50),
    )


def rank_and_select(
    statuses: Sequence[Dict[str, Any]],
    *,
    count: int = 1,
    min_ion_gb: float = 0.0,
    min_disk_gb: float = 1.0,
    min_root_gb: float = DEFAULT_MIN_ROOT_GB,
    max_temp_c: float = DEFAULT_MAX_TEMP_C,
    allow_shared: bool = True,
    allow_busy: bool = False,
    prefer: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Pure ranking function for selecting optimal board(s) from probed statuses."""
    excl = {x.strip() for x in exclude if x.strip()}
    pref_order = {x.strip(): idx for idx, x in enumerate(prefer) if x.strip()}

    eligible: List[Dict[str, Any]] = []
    for st in statuses:
        if st["board_ip"] in excl or st["name"] in excl:
            continue
        if not st["reachable"]:
            continue
        if not allow_shared and st["is_shared"]:
            continue
        if not allow_busy and not st["idle"]:
            continue
        if st["ion_free_gb"] + 1e-6 < min_ion_gb:
            continue
        if st["disk_free_gb"] + 1e-6 < min_disk_gb:
            continue
        # Only enforce root_free_gb when probed (>0 or key explicitly present)
        if "root_free_gb" in st and float(st["root_free_gb"]) + 1e-6 < min_root_gb:
            continue
        temp_c = st.get("max_temp_c")
        if temp_c is not None and float(temp_c) > max_temp_c:
            continue
        eligible.append(st)

    def sort_key(st: Dict[str, Any]) -> tuple:
        # 1. Idle (including unleased) first
        # 2. Dedicated (non-shared) before shared (120s idle guard overhead)
        # 3. Explicit --prefer order if specified
        # 4. Ample workdir disk (>= 5 GiB) before tight-disk boards
        # 5. Model-size split:
        #    - Large HBM (min_ion_gb > 2.0): highest free ION first (.115 16G -> .101 5.79G),
        #      then pool priority / NIC / disk.
        #    - Regular HBM (<= 2.0): configured pool priority (.229 -> .237 -> .129 -> .115 -> .232
        #      ahead of legacy .101/.147), then NIC speed, disk, ION.
        #    - J6H pool uses priorities 52/54/56 (.43.130 -> .32.133 -> .43.129), J6M 60/65/70.
        pref_rank = pref_order.get(st["board_ip"], pref_order.get(st["name"], 999))
        large_model = min_ion_gb > LARGE_ION_THRESHOLD_GB
        disk_tier = 0 if st["disk_free_gb"] >= AMPLE_DISK_GB else 1
        pool_rank, prio = _default_board_priority(st)
        if large_model:
            return (
                0 if st["idle"] else 1,
                0 if not st["is_shared"] else 1,
                pref_rank,
                disk_tier,
                -st["ion_free_gb"],
                pool_rank,
                prio,
                -st["nic_speed_mbps"],
                -st["disk_free_gb"],
                st["board_ip"],
            )
        return (
            0 if st["idle"] else 1,
            0 if not st["is_shared"] else 1,
            pref_rank,
            disk_tier,
            pool_rank,
            prio,
            -st["nic_speed_mbps"],
            -st["disk_free_gb"],
            -st["ion_free_gb"],
            st["board_ip"],
        )

    ranked = sorted(eligible, key=sort_key)
    return ranked[: max(1, count)]


def build_agent_opt_boards(
    boards: Sequence[Dict[str, Any]],
    *,
    remote_runtime: Optional[str] = None,
    runs: int = 4,
    core_index: int = 0,
) -> List[Dict[str, Any]]:
    """Build `boards:` list matching `hbdk_agent_optimizer.board_queue.BoardTarget` schema."""
    entries: List[Dict[str, Any]] = []
    for idx, b in enumerate(boards):
        ip = b["board_ip"]
        chip_key = str(b.get("chip_key") or "j6p").lower()
        wd = str(b.get("workdir") or "/tmp").rstrip("/")
        tmp_root = f"{wd}/hbdk_agent_opt_board" if wd != "/tmp" else "/tmp/hbdk_agent_opt_board"
        eff_runtime = (
            remote_runtime
            if remote_runtime is not None
            else (
                f"{wd}/track_b_board"
                if chip_key in ("j6m", "j6h") and wd != "/tmp"
                else "/data/track_b_board"
            )
        )
        entry: Dict[str, Any] = {
            "name": b.get("name") or f"{chip_key}-{ip.split('.')[-1]}",
            "host": ip,
            "port": 22,
            "user": b.get("ssh_user", "root"),
            "role": "primary" if idx == 0 else "secondary",
            "remote_runtime": eff_runtime,
            "remote_tmp_root": tmp_root,
            "core_index": core_index,
            "runs": runs,
        }
        if chip_key in ("j6m", "j6h"):
            entry["chip"] = chip_key
            entry["max_cores"] = int(
                chip_specs.BASE_CHIP_SPECS.get(chip_key, {}).get("num_cores", 1)
            )
            entry["ion_carveout_gb"] = float(
                b.get("ion_carveout_gb", 1.62 if chip_key == "j6m" else 2.0)
            )
        entries.append(entry)
    return entries


def format_status_table(statuses: Sequence[Dict[str, Any]]) -> str:
    hdr = (
        f"{'NAME':<13} {'IP':<15} {'CHIP':<4} {'STATE':<11} {'SHARED':<6} "
        f"{'ION_FREE/TOT':<13} {'DISK_FREE':<10} {'ROOT_FREE':<10} {'NIC':<7} {'FREQ':<6} {'TEMP':<6} {'WORKDIR'}"
    )
    lines = [hdr, "-" * len(hdr)]
    for st in statuses:
        if not st["reachable"]:
            state = "OFFLINE"
        elif st["idle"]:
            state = "IDLE"
        elif st.get("lease") and not st.get("busy_reason", "").replace(f"lease=[{st['lease']}]", "").strip("; "):
            state = "LEASED"
        else:
            state = "BUSY"
        ion_s = f"{st['ion_free_gb']:.2f}/{st['ion_total_gb']:.2f}G" if st["reachable"] else f"-/{st['cfg_ion_gb']:.2f}G"
        disk_s = f"{st['disk_free_gb']:.2f}G" if st["reachable"] else "-"
        root_s = f"{st.get('root_free_gb', 0.0):.2f}G" if st["reachable"] and "root_free_gb" in st else "-"
        nic_s = f"{st['nic_speed_mbps']}M" if st["nic_speed_mbps"] else "-"
        freq_s = f"{st['bpu_freq_ghz']:.2f}G" if st["bpu_freq_ghz"] else "-"
        temp_s = f"{st['max_temp_c']:.1f}C" if st["max_temp_c"] is not None else "-"
        extra = ""
        if not st["reachable"] and st["error"]:
            extra = f"  ({st['error'][:50]})"
        elif st["busy_reason"]:
            extra = f"  ({st['busy_reason'][:60]})"
        lines.append(
            f"{st['name']:<13} {st['board_ip']:<15} {st['chip_key']:<4} {state:<11} "
            f"{'yes' if st['is_shared'] else 'no':<6} {ion_s:<13} {disk_s:<10} {root_s:<10} "
            f"{nic_s:<7} {freq_s:<6} {temp_s:<6} {st['workdir']}{extra}"
        )
    return "\n".join(lines)


def _format_yaml_boards(entries: Sequence[Dict[str, Any]]) -> str:
    lines = ["boards:"]
    for e in entries:
        lines.append(f"  - name: {e['name']}")
        lines.append(f"    host: {e['host']}")
        lines.append(f"    port: {e['port']}")
        lines.append(f"    user: {e['user']}")
        lines.append(f"    role: {e['role']}")
        if "chip" in e:
            lines.append(f"    chip: {e['chip']}")
        if "max_cores" in e:
            lines.append(f"    max_cores: {e['max_cores']}")
        if "ion_carveout_gb" in e:
            # BoardTarget schema field name is `ion_gb`
            lines.append(f"    ion_gb: {e['ion_carveout_gb']}")
        lines.append(f"    remote_runtime: {e['remote_runtime']}")
        lines.append(f"    remote_tmp_root: {e['remote_tmp_root']}")
        lines.append(f"    core_index: {e['core_index']}")
        lines.append(f"    runs: {e['runs']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Probe and print live status of all configured boards")
    p_st.add_argument("--chip", default=None, help="Filter by chip: j6p / j6h / j6m / s6p (default: all)")
    p_st.add_argument("--env-path", default="~/.horizon/.env.board")
    p_st.add_argument("--timeout", type=int, default=DEFAULT_SSH_TIMEOUT_S)
    p_st.add_argument("--lease-dir", default=LOCAL_LEASE_DIR)
    p_st.add_argument("--json", action="store_true", help="Emit JSON instead of table")

    p_pk = sub.add_parser("pick", help="Select optimal idle board(s) matching constraints")
    p_pk.add_argument("--chip", default="j6p", help="Target chip: j6p / j6h / j6m / s6p (default: j6p)")
    p_pk.add_argument("--count", type=int, default=1, help="Number of boards to pick")
    p_pk.add_argument("--min-ion-gb", type=float, default=0.0, help="Required free ION carveout in GiB")
    p_pk.add_argument("--min-disk-gb", type=float, default=1.0, help="Required free workdir disk in GiB")
    p_pk.add_argument("--min-root-gb", type=float, default=DEFAULT_MIN_ROOT_GB, help="Required free / overlay disk in GiB")
    p_pk.add_argument("--max-temp-c", type=float, default=DEFAULT_MAX_TEMP_C, help="Reject boards above this temperature in C")
    p_pk.add_argument("--no-shared", action="store_true", help="Exclude shared (120s guard) boards")
    p_pk.add_argument("--allow-busy", action="store_true", help="Allow busy boards as fallback if none idle")
    p_pk.add_argument("--prefer", default="", help="Comma-separated preferred board IPs/names")
    p_pk.add_argument("--exclude", default="", help="Comma-separated excluded board IPs/names")
    p_pk.add_argument("--claim-ttl", type=int, default=0, help="If >0, atomically write a local soft-lease for TTL seconds")
    p_pk.add_argument("--holder", default="", help="Optional holder tag recorded in local soft-lease")
    p_pk.add_argument("--lease-token", default="", help="Optional deterministic token for local soft-lease")
    p_pk.add_argument("--lease-dir", default=LOCAL_LEASE_DIR)
    p_pk.add_argument("--env-path", default="~/.horizon/.env.board")
    p_pk.add_argument("--timeout", type=int, default=DEFAULT_SSH_TIMEOUT_S)
    p_pk.add_argument("--json", action="store_true", help="Emit full JSON for picked boards")

    p_rel = sub.add_parser("release", help="Release local soft-lease(s) for board IP(s)")
    p_rel.add_argument("--board", required=True, help="Comma-separated board IP(s) to release")
    p_rel.add_argument("--token", default="", help="Optional lease token guard (release only if matching)")
    p_rel.add_argument("--lease-dir", default=LOCAL_LEASE_DIR)

    p_ex = sub.add_parser("export-agent-opt", help="Export boards YAML/JSON for hbdk-agent-opt")
    p_ex.add_argument("--chip", default="j6p", help="Target chip: j6p / j6h / j6m / s6p (default: j6p)")
    p_ex.add_argument("--only-healthy", action="store_true", help="Live-probe and include only reachable healthy boards")
    p_ex.add_argument("--no-shared", action="store_true", help="Exclude shared (120s guard) boards")
    p_ex.add_argument("--min-ion-gb", type=float, default=0.0)
    p_ex.add_argument("--min-root-gb", type=float, default=DEFAULT_MIN_ROOT_GB)
    p_ex.add_argument("--remote-runtime", default=None)
    p_ex.add_argument("--runs", type=int, default=4)
    p_ex.add_argument("--core-index", type=int, default=0)
    p_ex.add_argument("--env-path", default="~/.horizon/.env.board")
    p_ex.add_argument("--timeout", type=int, default=DEFAULT_SSH_TIMEOUT_S)
    p_ex.add_argument("--lease-dir", default=LOCAL_LEASE_DIR)
    p_ex.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "status":
        statuses = probe_pool(
            chip=args.chip,
            env_path=args.env_path,
            timeout_s=args.timeout,
            lease_dir=args.lease_dir,
        )
        if args.json:
            print(json.dumps(statuses, indent=2, ensure_ascii=False))
        else:
            print(format_status_table(statuses))
        return 0

    if args.cmd == "release":
        released = 0
        for ip in (x.strip() for x in args.board.split(",") if x.strip()):
            if release_local_lease(ip, token=args.token or None, lease_dir=args.lease_dir):
                released += 1
        print(f"released={released}")
        return 0

    if args.cmd == "pick":
        statuses = probe_pool(
            chip=args.chip,
            env_path=args.env_path,
            timeout_s=args.timeout,
            lease_dir=args.lease_dir,
        )
        ranked = rank_and_select(
            statuses,
            count=len(statuses) if args.claim_ttl > 0 else args.count,
            min_ion_gb=args.min_ion_gb,
            min_disk_gb=args.min_disk_gb,
            min_root_gb=args.min_root_gb,
            max_temp_c=args.max_temp_c,
            allow_shared=not args.no_shared,
            allow_busy=args.allow_busy,
            prefer=args.prefer.split(",") if args.prefer else (),
            exclude=args.exclude.split(",") if args.exclude else (),
        )
        picked: List[Dict[str, Any]] = []
        if args.claim_ttl > 0:
            for cand in ranked:
                if len(picked) >= max(1, args.count):
                    break
                try:
                    lease = write_local_lease(
                        cand["board_ip"],
                        ttl_s=args.claim_ttl,
                        holder=args.holder,
                        token=args.lease_token,
                        lease_dir=args.lease_dir,
                    )
                    picked.append({**cand, "claimed_lease": lease})
                except (RuntimeError, FileExistsError):
                    continue
        else:
            picked = ranked[: max(1, args.count)]

        if not picked:
            print(
                f"ERROR: no {args.chip} board matched (min_ion_gb={args.min_ion_gb}, "
                f"min_disk_gb={args.min_disk_gb}, min_root_gb={args.min_root_gb}, "
                f"allow_shared={not args.no_shared}, allow_busy={args.allow_busy})",
                file=sys.stderr,
            )
            return 1
        if args.json:
            print(json.dumps(picked, indent=2, ensure_ascii=False))
        else:
            for item in picked:
                print(item["board_ip"])
        return 0

    if args.cmd == "export-agent-opt":
        if args.only_healthy:
            statuses = probe_pool(
                chip=args.chip,
                env_path=args.env_path,
                timeout_s=args.timeout,
                lease_dir=args.lease_dir,
            )
            selected = rank_and_select(
                statuses,
                count=len(statuses) or 1,
                min_ion_gb=args.min_ion_gb,
                min_disk_gb=0.0,
                min_root_gb=args.min_root_gb,
                allow_shared=not args.no_shared,
                allow_busy=True,
            )
        else:
            raw = chip_specs.list_boards(chip=args.chip, env_path=args.env_path)
            selected = [
                b for b in raw
                if (not args.no_shared or not b.get("is_shared"))
                and float(b.get("ion_carveout_gb", 0.0)) + 1e-6 >= args.min_ion_gb
            ]
        entries = build_agent_opt_boards(
            selected,
            remote_runtime=args.remote_runtime,
            runs=args.runs,
            core_index=args.core_index,
        )
        if args.json:
            print(json.dumps(entries, indent=2, ensure_ascii=False))
        else:
            print(_format_yaml_boards(entries))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
