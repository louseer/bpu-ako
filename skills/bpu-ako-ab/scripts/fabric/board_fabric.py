#!/usr/bin/env python3
"""AKO v4.5 Unified Board Fabric (`board_fabric.py`).

Solves the 3-way board lock fragmentation & mid-campaign board-failure drift discovered in audit:
  1. Single authoritative board-side lease `/tmp/.bpu_board_unified.lease` + host fair queue
     via `bpu-hwperf-analyzer/scripts/board_lock.py`, plus `patch_agentic_hbdk_board_lease()`
     so `hbdk_agent_optimizer.locking.BoardLease` obeys the exact same cross-tool lock.
  2. Hardware-profile-aware board ranking:
     - Penalizes `10.64.32.115` (`100 Mbps` NIC) when `hbm_size_bytes > 250 MiB`;
     - Enforces `/userdata/oe-skill-test` workdir on `10.68.6.101` (never `/map`);
     - Enforces `/tmp` workdir on `10.64.32.237` (low `/map` space);
     - Enforces 120s idle guard on shared boards (`10.64.61.25` J6P, `10.103.122.120` S6P).
  3. Circuit-breaker quarantine (`BPU 557` / `SMMU CMD_SYNC` D-state hang) AND automated
     same-chip failover WITH mandatory `baseline` + `champion` re-anchoring before accepting
     any post-failover speedup claims.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import importlib
import os
import re
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SKILLS_ROOT = os.path.dirname(os.path.dirname(_SCRIPTS_DIR))
_HWPERF_SCRIPTS = os.path.join(_SKILLS_ROOT, "bpu-hwperf-analyzer", "scripts")
for _p in (_SCRIPTS_DIR, _HWPERF_SCRIPTS):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from fabric.state_store import DualModeStateStore  # noqa: E402

UNIFIED_BOARD_LEASE_PATH = "/tmp/.bpu_board_unified.lease"
LARGE_HBM_NIC_THRESHOLD_BYTES = 250 * 1024 * 1024  # 250 MiB
SHARED_BOARD_IDLE_GUARD_SEC = 120
DEFAULT_QUARANTINE_TTL_SEC = 1800  # 30 minutes circuit-breaker cooldown


@dataclass(frozen=True)
class BoardProfile:
    ip: str
    chip: str
    nic_mbps: int
    remote_workdir: str
    shared: bool = False
    priority_tier: int = 1
    name: str = ""
    ion_gb: float = 0.0
    priority: int = 100


def _derive_board_profiles_from_chip_specs() -> Tuple[List[BoardProfile], Dict[str, Tuple[str, ...]]]:
    """Derive board inventory and safe workdirs from canonical `chip_specs.py` + `board_lock.py`."""
    safe_roots: Dict[str, str] = {}
    try:
        bl_mod = importlib.import_module("board_lock")
        safe_roots = dict(getattr(bl_mod, "BOARD_SAFE_REMOTE_ROOT", {}) or {})
    except Exception:
        safe_roots = {}

    raw_boards: List[Dict[str, Any]] = []
    try:
        cs_mod = importlib.import_module("chip_specs")
        raw_boards = list(getattr(cs_mod, "DEFAULT_BOARDS", {}).values())
    except Exception:
        raw_boards = []

    if not raw_boards:
        # Fallback aligned 1:1 with `chip_specs.DEFAULT_BOARDS` for isolated execution
        raw_boards = [
            {"board_ip": "10.64.32.229", "name": "j6p-32-229", "chip_key": "j6p", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 10},
            {"board_ip": "10.64.32.237", "name": "j6p-32-237", "chip_key": "j6p", "nic_speed_mbps": 1000, "workdir": "/tmp", "is_shared": False, "ion_carveout_gb": 10.0, "priority": 15},
            {"board_ip": "10.64.32.115", "name": "j6p-32-115", "chip_key": "j6p", "nic_speed_mbps": 100, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 16.0, "priority": 20},
            {"board_ip": "10.103.122.129", "name": "j6p-122-129", "chip_key": "j6p", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 25},
            {"board_ip": "10.64.32.232", "name": "j6p-32-232", "chip_key": "j6p", "nic_speed_mbps": 100, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 30},
            {"board_ip": "10.68.6.101", "name": "j6p-6-101", "chip_key": "j6p", "nic_speed_mbps": 5000, "workdir": "/userdata/oe-skill-test", "is_shared": False, "ion_carveout_gb": 5.79, "priority": 40},
            {"board_ip": "10.64.61.147", "name": "j6p-61-147", "chip_key": "j6p", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 50},
            {"board_ip": "10.64.61.25", "name": "j6p-61-25", "chip_key": "j6p", "nic_speed_mbps": 1000, "workdir": "/tmp", "is_shared": True, "ion_carveout_gb": 8.0, "priority": 80},
            {"board_ip": "10.103.43.130", "name": "j6h-43-130", "chip_key": "j6h", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 52},
            {"board_ip": "10.64.32.133", "name": "j6h-32-133", "chip_key": "j6h", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 54},
            {"board_ip": "10.103.43.129", "name": "j6h-43-129", "chip_key": "j6h", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 2.0, "priority": 56},
            {"board_ip": "10.64.32.91", "name": "j6m-32-91", "chip_key": "j6m", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 1.62, "priority": 60},
            {"board_ip": "10.64.32.86", "name": "j6m-32-86", "chip_key": "j6m", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 1.62, "priority": 65},
            {"board_ip": "10.64.32.90", "name": "j6m-32-90", "chip_key": "j6m", "nic_speed_mbps": 1000, "workdir": "/map/oe-skill-test", "is_shared": False, "ion_carveout_gb": 1.62, "priority": 70},
            {"board_ip": "10.103.122.120", "name": "s6p-122-120", "chip_key": "s6p", "nic_speed_mbps": 2500, "workdir": "/tmp", "is_shared": True, "ion_carveout_gb": 45.0, "priority": 80},
        ]

    profiles: List[BoardProfile] = []
    safe_workdirs: Dict[str, Tuple[str, ...]] = {}
    for b in sorted(raw_boards, key=lambda x: (int(x.get("priority") or 100), str(x.get("board_ip") or ""))):
        ip = str(b.get("board_ip") or "").strip()
        if not ip:
            continue
        chip = _norm_chip(str(b.get("chip_key") or "j6p"))
        shared = bool(b.get("is_shared"))
        nic = int(b.get("nic_speed_mbps") or 1000)
        prio = int(b.get("priority") or 100)
        ion_gb = float(b.get("ion_carveout_gb") or 0.0)
        name = str(b.get("name") or "")
        # Respect canonical board_lock safe root when specified (e.g. .237/.25/.120 -> /tmp, .101 -> /userdata/oe-skill-test)
        base_wd = str(safe_roots.get(ip) or b.get("workdir") or "/tmp").rstrip("/") or "/tmp"
        if chip in ("J6H", "J6M"):
            remote_wd = base_wd
        else:
            remote_wd = f"{base_wd}/ako_bench" if not base_wd.endswith("/ako_bench") else base_wd
        tier = 3 if (shared and chip == "J6P") else (2 if nic <= 100 else 1)
        profiles.append(
            BoardProfile(
                ip=ip,
                chip=chip,
                nic_mbps=nic,
                remote_workdir=remote_wd,
                shared=shared,
                priority_tier=tier,
                name=name,
                ion_gb=ion_gb,
                priority=prio,
            )
        )
        # Strict non-/map allowlist for boards forbidding /map writes (.237, .101, .25, .120)
        if ip == "10.64.32.237":
            safe_workdirs[ip] = ("/tmp/ako_bench", "/userdata/oe-skill-test/ako_bench")
        elif ip == "10.68.6.101":
            safe_workdirs[ip] = ("/userdata/oe-skill-test/ako_bench",)
        elif base_wd == "/tmp" or shared:
            safe_workdirs[ip] = ("/tmp/ako_bench",)
        else:
            safe_workdirs[ip] = (f"{base_wd}/ako_bench", "/tmp/ako_bench")
    return profiles, safe_workdirs


FATAL_HARDWARE_HANG_SIGNATURES = (
    "cmd_sync",
    "smmu",
    "bpu core hang",
    "device or resource busy",
    "d-state",
)
_FATAL_BPU_557_RE = re.compile(
    r"(?:\bbpu\b[^.\n]{0,32}\b557\b|\bexception\s*(?:code\s*)?[:=#]?\s*557\b|\berror(?:\s+code)?\s*[:=#]?\s*557\b)",
    re.IGNORECASE,
)


def _norm_chip(chip: str) -> str:
    c = (chip or "J6P").strip().upper()
    if c in ("J6M", "NASH-M", "NASH_M", "B30G2", "B30GA", "BPU_MARCH_BPU30G2"):
        return "J6M"
    if c in ("S6P", "STARRY-P", "NASH-STARRY-P", "NASH_STARRY_P", "B30GUA", "BPU_MARCH_BPU30GUA"):
        return "S6P"
    if c in ("J6H", "NASH-H", "NASH_H", "B30H", "BPU_MARCH_BPU30H"):
        return "J6H"
    if c in ("J6P", "NASH-P", "NASH_P", "B30P", "B30PA", "BPU_MARCH_BPU30P"):
        return "J6P"
    if c in ("J6E", "NASH-E", "NASH_E", "B30G", "BPU_MARCH_BPU30G"):
        return "J6E"
    return "J6P"


DEFAULT_BOARD_PROFILES, _BOARD_SAFE_WORKDIRS = _derive_board_profiles_from_chip_specs()


def is_fatal_board_hang_error(error_msg: str) -> bool:
    txt = error_msg or ""
    low = txt.lower()
    return bool(_FATAL_BPU_557_RE.search(txt)) or any(sig in low for sig in FATAL_HARDWARE_HANG_SIGNATURES)


class BoardFabric:
    """Profile-aware BPU board pool manager, unified lock bridge, and re-anchoring failover."""

    def __init__(
        self,
        *,
        profiles: Optional[Sequence[BoardProfile]] = None,
        state_dir: Optional[str] = None,
    ) -> None:
        self.profiles = list(profiles or DEFAULT_BOARD_PROFILES)
        self._by_ip: Dict[str, BoardProfile] = {p.ip: p for p in self.profiles}
        base_state = state_dir or os.path.expanduser("~/.ako/fabric_state")
        self.store = DualModeStateStore(base_state)

    def get_profile(self, board_ip: str) -> BoardProfile:
        if board_ip in self._by_ip:
            return self._by_ip[board_ip]
        return BoardProfile(board_ip, "J6P", 1000, "/tmp/ako_bench", shared=False, priority_tier=2)

    def quarantine_board(self, board_ip: str, reason: str, *, ttl_sec: int = DEFAULT_QUARANTINE_TTL_SEC) -> None:
        now = time.time()
        self.store.put(
            "board_quarantine",
            board_ip,
            {
                "board_ip": board_ip,
                "status": "QUARANTINED",
                "reason": reason[:240],
                "quarantined_at": now,
                "expires_at": now + max(1, int(ttl_sec)),
            },
        )

    def is_quarantined(self, board_ip: str) -> bool:
        rec = self.store.get("board_quarantine", board_ip)
        if not rec or rec.get("status") != "QUARANTINED":
            return False
        return float(rec.get("expires_at") or 0.0) > time.time()

    def clear_quarantine(self, board_ip: str) -> None:
        self.store.put("board_quarantine", board_ip, {"board_ip": board_ip, "status": "HEALTHY", "expires_at": 0.0})

    def select_best_board(
        self,
        *,
        chip: str = "J6P",
        hbm_size_bytes: int = 0,
        preferred_ip: Optional[str] = None,
        exclude_ips: Sequence[str] = (),
        allow_shared: bool = True,
    ) -> BoardProfile:
        target_chip = _norm_chip(chip)
        excluded = set(exclude_ips)
        if preferred_ip and preferred_ip not in excluded and not self.is_quarantined(preferred_ip):
            prof = self.get_profile(preferred_ip)
            if _norm_chip(prof.chip) == target_chip and (allow_shared or not prof.shared):
                return prof

        scored: List[tuple[float, BoardProfile]] = []
        for p in self.profiles:
            if _norm_chip(p.chip) != target_chip:
                continue
            if p.ip in excluded or self.is_quarantined(p.ip):
                continue
            if p.shared and not allow_shared:
                continue
            penalty = float(p.priority_tier) * 10.0
            if p.shared:
                penalty += 50.0
            if p.nic_mbps <= 100 and hbm_size_bytes >= LARGE_HBM_NIC_THRESHOLD_BYTES:
                penalty += 200.0
            scored.append((penalty, p))

        if not scored:
            raise RuntimeError(f"No healthy {target_chip} board available (excluded={sorted(excluded)})")
        scored.sort(key=lambda item: (item[0], item[1].priority, item[1].ip))
        return scored[0][1]

    @contextlib.contextmanager
    def acquire_board(
        self,
        board_ip: str,
        *,
        caller: str = "ako-v4-board-fabric",
        timeout_sec: int = 1800,
        offline_lock_only: bool = False,
    ) -> Iterator[BoardProfile]:
        """Acquire host fair-queue + unified board-side lease (`board_lock.py`)."""
        prof = self.get_profile(board_ip)
        if offline_lock_only:
            lock_f = os.path.join(self.store.root_dir, f".offline_board_{board_ip.replace('.', '_')}.lock")
            from fabric.state_store import exclusive_file_lock

            with exclusive_file_lock(lock_f):
                yield prof
            return

        bl_mod = importlib.import_module("board_lock")
        idle_guard = SHARED_BOARD_IDLE_GUARD_SEC if prof.shared else 0
        with bl_mod.BoardFairLock(
            board_ip,
            caller=caller,
            timeout_sec=timeout_sec,
            idle_guard_sec=idle_guard,
        ):
            yield prof

    def execute_with_failover_reanchor(
        self,
        *,
        active_board_ip: str,
        chip: str,
        hbm_size_bytes: int,
        eval_fn: Callable[[str], Mapping[str, Any]],
        reanchor_fn: Callable[[str], Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Run `eval_fn(active_board_ip)`. If the board suffers a fatal hang/drop:
          1. Quarantine `active_board_ip` in `BoardFabric` state;
          2. Select a healthy backup board of the same chip;
          3. MANDATORY: Run `reanchor_fn(new_board_ip)` to re-measure `baseline` (and current
             `champion`) on the new board BEFORE running `eval_fn(new_board_ip)`, preventing
             cross-board clock/DDR variance from polluting A/B speedup claims.
        """
        try:
            res = dict(eval_fn(active_board_ip))
            if res.get("ok", True):
                return {
                    "ok": True,
                    "board_ip": active_board_ip,
                    "failover_occurred": False,
                    "reanchor_metrics": None,
                    "eval_result": res,
                }
            err_txt = str(res.get("error_msg") or "")
            if not is_fatal_board_hang_error(err_txt):
                return {
                    "ok": False,
                    "board_ip": active_board_ip,
                    "failover_occurred": False,
                    "reanchor_metrics": None,
                    "eval_result": res,
                }
            hang_reason = err_txt
        except Exception as exc:
            hang_reason = str(exc)
            if not is_fatal_board_hang_error(hang_reason):
                raise

        self.quarantine_board(active_board_ip, hang_reason)
        backup = self.select_best_board(
            chip=chip,
            hbm_size_bytes=hbm_size_bytes,
            exclude_ips=[active_board_ip],
        )
        reanchor_data = dict(reanchor_fn(backup.ip))
        if not reanchor_data.get("ok", True):
            raise RuntimeError(f"Failover re-anchoring failed on backup board {backup.ip}: {reanchor_data}")
        retry_res = dict(eval_fn(backup.ip))
        return {
            "ok": bool(retry_res.get("ok", True)),
            "board_ip": backup.ip,
            "previous_quarantined_board": active_board_ip,
            "failover_occurred": True,
            "reanchor_metrics": reanchor_data,
            "eval_result": retry_res,
        }


def patch_agentic_hbdk_board_lease(offline_lock_only: bool = False) -> bool:
    """Monkey-patch `hbdk_agent_optimizer.locking.BoardLease` in-process so any `agentic HBDK`
    routine called by AKO shares the unified `BoardFabric` lock instead of `/tmp/hbdk-agent-opt.board-lease`.
    """
    from substrate.agentic_hbdk_bridge import load_agentic_hbdk_modules

    ag = load_agentic_hbdk_modules()
    locking_mod = ag["modules"].get("locking")
    if locking_mod is None or not hasattr(locking_mod, "BoardLease"):
        return False

    fabric = BoardFabric()

    class _UnifiedBoardLeaseBridge:
        def __init__(self, board_ip: str, *_args: Any, **_kwargs: Any) -> None:
            self.board_ip = str(board_ip)
            self._cm: Any = None

        def __enter__(self) -> "_UnifiedBoardLeaseBridge":
            self._cm = fabric.acquire_board(
                self.board_ip,
                caller="agentic-hbdk-bridge",
                offline_lock_only=offline_lock_only,
            )
            self._cm.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            if self._cm is not None:
                self._cm.__exit__(exc_type, exc_val, exc_tb)

    setattr(locking_mod, "BoardLease", _UnifiedBoardLeaseBridge)
    return True


BOARD_MIN_FREE_DISK_MB = 1800.0
E1_BORDERLINE_RESHUFFLE_LOW = 0.9990
E1_BORDERLINE_RESHUFFLE_HIGH = 0.9993
E1_NEAR_MISS_FORENSICS_LOW = 0.9970
CONSTRUCTIVE_DRIFT_COS_THRESHOLD = 0.20

def _lookup_free_mb(free_mb_by_mount: Mapping[str, float], path: str) -> float:
    mount = "/" + path.strip("/").split("/", 1)[0]
    raw = free_mb_by_mount.get(path)
    if raw is None:
        raw = free_mb_by_mount.get(mount)
    return float(raw) if raw is not None else 0.0


def resolve_safe_board_workdir_and_eval_plan(
    board_ip: str,
    free_mb_by_mount: Mapping[str, float],
    *,
    hbm_size_mb: float = 500.0,
    inputs_same_schema: bool = True,
) -> Dict[str, Any]:
    """Select a safe board workdir + disk-safe sequential eval plan (upstream `.237` R3 fix).

    Never writes `/map` on `10.64.32.237`, `10.68.6.101`, `10.64.61.25`, or `10.103.122.120`;
    enforces sequential `base -> delete -> cand` upload and content-hash input deduplication
    (`inputs_same_schema=True`) to cap peak board disk.
    """
    candidates = _BOARD_SAFE_WORKDIRS.get(board_ip) or ("/map/oe-skill-test/ako_bench", "/tmp/ako_bench")
    min_needed_mb = max(BOARD_MIN_FREE_DISK_MB, 2.2 * float(hbm_size_mb))
    chosen: Optional[str] = None
    chosen_free_mb = 0.0
    for path in candidates:
        free_mb = _lookup_free_mb(free_mb_by_mount, path)
        if free_mb >= min_needed_mb:
            chosen = path
            chosen_free_mb = free_mb
            break
    if chosen is None:
        # Pick the highest-free whitelisted path and flag pre-cleanup required
        best_p = max(candidates, key=lambda p: _lookup_free_mb(free_mb_by_mount, p))
        chosen = best_p
        chosen_free_mb = _lookup_free_mb(free_mb_by_mount, best_p)

    return {
        "board_ip": board_ip,
        "remote_workdir": chosen,
        "free_mb": round(chosen_free_mb, 1),
        "min_needed_mb": round(min_needed_mb, 1),
        "needs_stale_cleanup": chosen_free_mb < min_needed_mb,
        "upload_mode": "sequential_base_delete_cand",
        "dedup_shared_inputs": bool(inputs_same_schema),
        "delete_tar_after_extract": True,
        "cleanup_on_exit": True,
    }


def plan_adaptive_e1_seed_gate(
    min_cos: float,
    *,
    primary_seeds: Sequence[int] = (101, 202, 303),
    unseen_seeds: Sequence[int] = (404, 505),
) -> Dict[str, Any]:
    """Trigger unseen-seed reshuffle on borderline E1 passes & drift forensics on near-misses."""
    cos_v = float(min_cos)
    borderline = E1_BORDERLINE_RESHUFFLE_LOW <= cos_v < E1_BORDERLINE_RESHUFFLE_HIGH
    near_miss = E1_NEAR_MISS_FORENSICS_LOW <= cos_v < E1_BORDERLINE_RESHUFFLE_LOW
    return {
        "min_cos": cos_v,
        "primary_e1_pass": cos_v >= E1_BORDERLINE_RESHUFFLE_LOW,
        "run_unseen_reshuffle": borderline,
        "unseen_seeds": list(unseen_seeds) if borderline else [],
        "run_drift_correlation": near_miss,
        "primary_seeds": list(primary_seeds),
    }


def compute_e1_drift_correlation(
    base_vec: Sequence[float],
    e1_base_vec: Sequence[float],
    cand_vec: Sequence[float],
) -> Dict[str, Any]:
    """Measure cosine alignment between `(cand - e1_base)` and `(e1_base - base)` E1 error vectors."""
    if not (len(base_vec) == len(e1_base_vec) == len(cand_vec)) or len(base_vec) == 0:
        raise ValueError("Vectors must be non-empty and of equal length")
    d_prev = [float(e) - float(b) for b, e in zip(base_vec, e1_base_vec)]
    d_new = [float(c) - float(e) for e, c in zip(e1_base_vec, cand_vec)]
    dot = sum(a * b for a, b in zip(d_prev, d_new))
    n1 = sum(a * a for a in d_prev) ** 0.5
    n2 = sum(b * b for b in d_new) ** 0.5
    cos_align = (dot / (n1 * n2)) if (n1 > 0.0 and n2 > 0.0) else 0.0
    return {
        "drift_cos_alignment": round(cos_align, 4),
        "constructive_interference": cos_align >= CONSTRUCTIVE_DRIFT_COS_THRESHOLD,
        "norm_e1_base_drift": round(n1, 6),
        "norm_cand_incremental_drift": round(n2, 6),
    }

