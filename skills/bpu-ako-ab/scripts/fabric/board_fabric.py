#!/usr/bin/env python3
"""AKO v4.0 Unified Board Fabric (`board_fabric.py`).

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
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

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


DEFAULT_BOARD_PROFILES: List[BoardProfile] = [
    BoardProfile("10.64.61.147", "J6P", 1000, "/map/ako_bench", shared=False, priority_tier=1),
    BoardProfile("10.68.6.101", "J6P", 1000, "/userdata/oe-skill-test/ako_bench", shared=False, priority_tier=1),
    BoardProfile("10.64.32.229", "J6P", 1000, "/map/ako_bench", shared=False, priority_tier=1),
    BoardProfile("10.103.122.129", "J6P", 1000, "/map/ako_bench", shared=False, priority_tier=1),
    BoardProfile("10.64.32.232", "J6P", 1000, "/map/ako_bench", shared=False, priority_tier=1),
    BoardProfile("10.64.32.237", "J6P", 1000, "/tmp/ako_bench", shared=False, priority_tier=2),
    BoardProfile("10.64.32.115", "J6P", 100, "/map/ako_bench", shared=False, priority_tier=2),
    BoardProfile("10.64.61.25", "J6P", 1000, "/map/ako_bench", shared=True, priority_tier=3),
    BoardProfile("10.103.43.130", "J6H", 1000, "/map/oe-skill-test", shared=False, priority_tier=1, name="j6h-43-130", ion_gb=2.0, priority=52),
    BoardProfile("10.64.32.133", "J6H", 1000, "/map/oe-skill-test", shared=False, priority_tier=1, name="j6h-32-133", ion_gb=2.0, priority=54),
    BoardProfile("10.103.43.129", "J6H", 1000, "/map/oe-skill-test", shared=False, priority_tier=1, name="j6h-43-129", ion_gb=2.0, priority=56),
    BoardProfile("10.64.32.91", "J6M", 1000, "/map/oe-skill-test", shared=False, priority_tier=1, name="j6m-32-91", ion_gb=1.62, priority=60),
    BoardProfile("10.64.32.86", "J6M", 1000, "/map/oe-skill-test", shared=False, priority_tier=1, name="j6m-32-86", ion_gb=1.62, priority=65),
    BoardProfile("10.64.32.90", "J6M", 1000, "/map/oe-skill-test", shared=False, priority_tier=1, name="j6m-32-90", ion_gb=1.62, priority=70),
    BoardProfile("10.103.122.120", "S6P", 1000, "/map/ako_bench", shared=True, priority_tier=1),
]

FATAL_HARDWARE_HANG_SIGNATURES = (
    "557",
    "cmd_sync",
    "smmu",
    "bpu core hang",
    "device or resource busy",
    "d-state",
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


def is_fatal_board_hang_error(error_msg: str) -> bool:
    low = (error_msg or "").lower()
    return any(sig in low for sig in FATAL_HARDWARE_HANG_SIGNATURES)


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
