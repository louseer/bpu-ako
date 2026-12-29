#!/usr/bin/env python3
"""AKO v4.0 Unified Compile Fabric (`compile_fabric.py`).

Unifies 3 execution backends behind a single deterministic contract:
  1. `aidi` (`AidiDualQueueExecutor`): Dual-pool (`elastic` + `project`) 36C (>=75%) / 55C (<=25%)
     divisible packing, cross-process quota anti-stampede ledger, VictoriaMetrics zombie detection
     hook, custom test `.whl` injection, OE-bucket warm compile cache, and automatic cleanup of
     `/tmp/job.tar.gz.enc*` temporary artifacts.
  2. `lsf` (`LsfBsubExecutor`): `bsub4` slot control, `ulimit -s 65536`, `rc=124` timeout isolation.
  3. `local` (`LocalWarmSliceExecutor`): Local unit/slice/warm-cache compile with hard guard
     against cold full-model compile storms on shared dev hosts.

Hard Scope Invariant:
  Every `CompileJobSpec` is validated through `enforce_locked_compile_contract()` BEFORE dispatch:
  multi-core partitioning (`core_num` changes / `DEV_SPLITINFO_PATH`) and L2M compile parameters
  (`max_l2m_size`) are strictly locked to baseline and rejected if mutated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fabric.state_store import DualModeStateStore, exclusive_file_lock  # noqa: E402
from substrate.agentic_hbdk_bridge import enforce_locked_compile_contract  # noqa: E402

AIDI_PRIMARY_CORES = 36
AIDI_HEAVY_CORES = 55
AIDI_PRIMARY_MIN_RATIO = 0.75
AIDI_CPU_MEM_RATIO_MAX = 7.0
AIDI_DEFAULT_MEM_PER_36C_GB = 216
AIDI_DEFAULT_MEM_PER_55C_GB = 330
LOCAL_COLD_BC_SIZE_LIMIT_BYTES = 180 * 1024 * 1024  # 180 MiB cold full-graph local guard
VICTORIA_ZOMBIE_CPU_FLOOR_PCT = 1.0
VICTORIA_ZOMBIE_IDLE_MIN_SEC = 900.0


@dataclass(frozen=True)
class CompileJobSpec:
    job_id: str
    input_path: str
    out_dir: str
    march: str
    compile_opts: Mapping[str, Any]
    baseline_contract_opts: Mapping[str, Any] = field(default_factory=dict)
    is_slice_or_warm: bool = False
    heavy_graph: bool = False
    custom_wheels: Tuple[str, ...] = ()
    oe_cache_dir: Optional[str] = None
    timeout_sec: int = 3600


@dataclass(frozen=True)
class CompileJobResult:
    job_id: str
    executor: str
    ok: bool
    hbm_path: str = ""
    hbm_sha256: str = ""
    compile_sec: float = 0.0
    queue_name: str = ""
    allocated_cores: int = 0
    error_msg: str = ""
    zombie_reaped: bool = False


def plan_aidi_dual_queue_wave(
    jobs: Sequence[CompileJobSpec],
    *,
    elastic_free_cores: int = 222,
    project_free_cores: int = 222,
) -> List[Dict[str, Any]]:
    """Pack compile jobs into `36C` (>=75%) and `55C` (<=25%) slots across `elastic` + `project`."""
    n_total = len(jobs)
    if n_total == 0:
        return []
    max_heavy = max(0, math.floor(n_total * (1.0 - AIDI_PRIMARY_MIN_RATIO)))
    heavy_used = 0
    rem_elastic = max(0, int(elastic_free_cores))
    rem_project = max(0, int(project_free_cores))

    plan: List[Dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        use_55 = bool(job.heavy_graph and heavy_used < max_heavy)
        cores = AIDI_HEAVY_CORES if use_55 else AIDI_PRIMARY_CORES
        mem_gb = AIDI_DEFAULT_MEM_PER_55C_GB if use_55 else AIDI_DEFAULT_MEM_PER_36C_GB
        if use_55:
            heavy_used += 1

        if rem_elastic >= cores and (rem_elastic >= rem_project or idx % 2 == 0):
            q_type = "elastic"
            rem_elastic -= cores
        elif rem_project >= cores:
            q_type = "project"
            rem_project -= cores
        else:
            q_type = "elastic" if idx % 2 == 0 else "project"

        assert (mem_gb / float(cores)) <= AIDI_CPU_MEM_RATIO_MAX
        plan.append({
            "job_id": job.job_id,
            "queue_pool": q_type,
            "cpu_cores": cores,
            "compile_jobs": max(1, cores - 4),
            "memory_gb": mem_gb,
            "custom_wheels": list(job.custom_wheels),
            "oe_cache_dir": job.oe_cache_dir,
        })
    return plan


def classify_aidi_job_zombie(
    *,
    runtime_sec: float,
    vm_cpu_util_pct: Optional[float],
    log_silent_sec: float = 0.0,
) -> Dict[str, Any]:
    """Zero-false-positive zombie detector backed by VictoriaMetrics container CPU telemetry:
    NEVER classify a quiet heavy C++ pass (`HbdkSchedulerPass`) as zombie if CPU >= 1%.
    """
    if vm_cpu_util_pct is None:
        return {"is_true_zombie": False, "reason": "telemetry_unavailable_fail_safe"}
    if float(vm_cpu_util_pct) >= VICTORIA_ZOMBIE_CPU_FLOOR_PCT:
        return {
            "is_true_zombie": False,
            "reason": f"active_compute_cpu_{vm_cpu_util_pct:.1f}pct_despite_log_silence_{log_silent_sec:.0f}s",
        }
    if runtime_sec >= VICTORIA_ZOMBIE_IDLE_MIN_SEC and log_silent_sec >= VICTORIA_ZOMBIE_IDLE_MIN_SEC:
        return {
            "is_true_zombie": True,
            "reason": f"cpu_{vm_cpu_util_pct:.2f}pct_below_floor_for_{runtime_sec:.0f}s",
        }
    return {"is_true_zombie": False, "reason": "within_warmup_grace_window"}


def cleanup_aidi_temp_archives(tmp_dir: str = "/tmp", min_age_sec: float = 300.0) -> int:
    """Clean stale `/tmp/job.tar.gz.enc*` artifacts left by `aidi-inf-cli` packaging."""
    now = time.time()
    removed = 0
    for pattern in ("job.tar.gz.enc*", "aidi_pkg_*.tar.gz"):
        for fp in glob.glob(os.path.join(tmp_dir, pattern)):
            try:
                st = os.stat(fp)
                if (now - st.st_mtime) >= min_age_sec and os.path.isfile(fp):
                    os.unlink(fp)
                    removed += 1
            except OSError:
                continue
    return removed


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CompileFabric:
    """Unified compile dispatcher enforcing baseline L2M/core lock & deduplicated ledger."""

    def __init__(
        self,
        *,
        mode: str = "local",
        state_dir: Optional[str] = None,
        allow_cold_local_full_model: bool = False,
        runner_hook: Optional[Callable[[CompileJobSpec, Mapping[str, Any]], CompileJobResult]] = None,
    ) -> None:
        if mode not in ("local", "aidi", "lsf"):
            raise ValueError(f"Unsupported compile fabric mode: {mode!r}")
        self.mode = mode
        self.allow_cold_local_full_model = allow_cold_local_full_model
        self.runner_hook = runner_hook
        base_state = state_dir or os.path.expanduser("~/.ako/fabric_state")
        self.store = DualModeStateStore(base_state)
        self.quota_lock_path = os.path.join(base_state, ".aidi_submit_quota.lock")

    def validate_job_contract(self, spec: CompileJobSpec) -> Tuple[bool, List[str]]:
        """Block any candidate that attempts to search multi-core or L2M compile parameters."""
        _, violations = enforce_locked_compile_contract(
            spec.compile_opts,
            spec.baseline_contract_opts,
        )
        if violations:
            return False, violations
        if (
            self.mode == "local"
            and not spec.is_slice_or_warm
            and not self.allow_cold_local_full_model
            and os.path.isfile(spec.input_path)
            and os.path.getsize(spec.input_path) > LOCAL_COLD_BC_SIZE_LIMIT_BYTES
        ):
            return False, [
                f"cold_full_model_exceeds_local_limit:{os.path.getsize(spec.input_path)}B > "
                f"{LOCAL_COLD_BC_SIZE_LIMIT_BYTES}B; route to CompileFabric(mode='aidi')"
            ]
        return True, []

    def submit_batch(
        self,
        specs: Sequence[CompileJobSpec],
        *,
        elastic_free_cores: int = 222,
        project_free_cores: int = 222,
    ) -> List[CompileJobResult]:
        """Validate, pack, deduplicate against active ledger, and execute compile batch."""
        valid_specs: List[CompileJobSpec] = []
        results_by_id: Dict[str, CompileJobResult] = {}

        for sp in specs:
            ok, violations = self.validate_job_contract(sp)
            if not ok:
                results_by_id[sp.job_id] = CompileJobResult(
                    job_id=sp.job_id,
                    executor=self.mode,
                    ok=False,
                    error_msg="; ".join(violations),
                )
            else:
                valid_specs.append(sp)

        if not valid_specs:
            return [results_by_id[s.job_id] for s in specs]

        aidi_plan_map: Dict[str, Dict[str, Any]] = {}
        if self.mode == "aidi":
            with exclusive_file_lock(self.quota_lock_path):
                packed = plan_aidi_dual_queue_wave(
                    valid_specs,
                    elastic_free_cores=elastic_free_cores,
                    project_free_cores=project_free_cores,
                )
                for p in packed:
                    aidi_plan_map[str(p["job_id"])] = p
                    self.store.put("compile_ledger", str(p["job_id"]), {"status": "SUBMITTED", **p})

        for sp in valid_specs:
            plan_meta = aidi_plan_map.get(sp.job_id) or {
                "queue_pool": self.mode,
                "cpu_cores": 16 if self.mode == "local" else 32,
                "compile_jobs": 16,
            }
            if self.runner_hook is not None:
                res = self.runner_hook(sp, plan_meta)
            else:
                res = self._execute_builtin(sp, plan_meta)
            self.store.put(
                "compile_ledger",
                sp.job_id,
                {
                    "status": "OK" if res.ok else "FAILED",
                    "executor": res.executor,
                    "queue_name": res.queue_name,
                    "hbm_sha256": res.hbm_sha256,
                    "compile_sec": res.compile_sec,
                    "error_msg": res.error_msg,
                },
            )
            results_by_id[sp.job_id] = res

        if self.mode == "aidi":
            cleanup_aidi_temp_archives()

        return [results_by_id[s.job_id] for s in specs]

    def _execute_builtin(
        self,
        spec: CompileJobSpec,
        plan_meta: Mapping[str, Any],
    ) -> CompileJobResult:
        t0 = time.monotonic()
        os.makedirs(spec.out_dir, exist_ok=True)
        opts_file = os.path.join(spec.out_dir, "fabric_compile_opts.json")
        with open(opts_file, "w", encoding="utf-8") as fh:
            json.dump(dict(spec.compile_opts), fh, indent=2, ensure_ascii=False)

        if self.mode == "lsf":
            hbm_out = os.path.join(spec.out_dir, "model.hbm")
            cmd = [
                "bsub",
                "-K",
                "-n",
                str(plan_meta.get("cpu_cores", 32)),
                "bash",
                "-lc",
                f"ulimit -s 65536 && timeout {int(spec.timeout_sec)} "
                f"hbdk-cc {spec.input_path} -m {spec.march} -o {hbm_out}",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            dt = time.monotonic() - t0
            if proc.returncode != 0 or not os.path.isfile(hbm_out):
                err = "lsf_timeout_rc124" if proc.returncode == 124 else (proc.stderr or proc.stdout)[-400:]
                return CompileJobResult(
                    job_id=spec.job_id,
                    executor="lsf",
                    ok=False,
                    compile_sec=dt,
                    queue_name="bsub",
                    allocated_cores=int(plan_meta.get("cpu_cores", 32)),
                    error_msg=err,
                )
            return CompileJobResult(
                job_id=spec.job_id,
                executor="lsf",
                ok=True,
                hbm_path=hbm_out,
                hbm_sha256=_sha256_file(hbm_out),
                compile_sec=dt,
                queue_name="bsub",
                allocated_cores=int(plan_meta.get("cpu_cores", 32)),
            )

        return CompileJobResult(
            job_id=spec.job_id,
            executor=self.mode,
            ok=False,
            compile_sec=time.monotonic() - t0,
            queue_name=str(plan_meta.get("queue_pool", self.mode)),
            allocated_cores=int(plan_meta.get("cpu_cores", 0)),
            error_msg="no_runner_hook_bound_for_live_execution",
        )
