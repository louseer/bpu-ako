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
import shlex
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ako_contracts as _ac  # noqa: E402
from fabric.state_store import DualModeStateStore, exclusive_file_lock  # noqa: E402
from substrate.agentic_hbdk_bridge import enforce_locked_compile_contract  # noqa: E402

# Canonical 3-tier AIDI CPU pack sizes aligned with `aidi-inf-cli/scripts/aidi_queue_pool.py`:
#   Tier-1 = 36C (3x36=108/111), Tier-2 = 55C (2x55=110/111), Tier-3 = 110C (1x110=110/111).
# Platform worker ceilings: `project` max=111C (360m hard kill), `elastic` max=96C (480m hard cap).
# Thus Tier-3 (110C) routed to `elastic` is automatically clamped to `min(110, 96) = 96C`.
AIDI_TIER_SIZES = (36, 55, 110)
AIDI_PRIMARY_CORES = 36
AIDI_HEAVY_CORES = 55
AIDI_GIANT_TIER_CORES = 110
AIDI_ELASTIC_MAX_WORKER_CORES = 96
AIDI_PROJECT_MAX_WORKER_CORES = 111
AIDI_ELASTIC_GIANT_CORES = AIDI_ELASTIC_MAX_WORKER_CORES  # backwards-compatible alias
AIDI_PRIMARY_MIN_RATIO = 0.75
AIDI_CPU_MEM_RATIO_MAX = 7.0
AIDI_DEFAULT_MEM_PER_36C_GB = 216
AIDI_DEFAULT_MEM_PER_55C_GB = 330
AIDI_DEFAULT_MEM_PER_96C_GB = 576
AIDI_DEFAULT_MEM_PER_110C_GB = 660
AIDI_PROJECT_HARD_WALL_MIN = 360.0
AIDI_WALLTIME_PROMOTE_RATIO = 0.70  # >252 min predicted @ 36C -> promote to Tier-3 (110C) on `elastic` (clamped 96C)
DEFAULT_STACK_ULIMIT_KB = 65536
DEFAULT_OMP_STACKSIZE = "64M"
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
    est_36c_p90_min: Optional[float] = None
    emit_pfir_inline: bool = False


def estimate_env_compile_multiplier(explicit_env: Optional[Mapping[str, Any]]) -> float:
    """Estimate compile-time inflation factor from heavy HBDK4 search/scheduling env flags."""
    if not explicit_env:
        return 1.0
    env = {str(k).strip(): str(v).strip() for k, v in explicit_env.items()}
    mult = 1.0
    if env.get("HBDK_GENERIC_ADAPTIVE_L1M") == "1":
        mult *= 1.35
    try:
        if int(env.get("HBDK_SCHED_L1M_TIGHT_RETRY") or "0") >= 2:
            mult *= 1.40
    except ValueError:
        pass
    try:
        tiling = int(env.get("CODEGEN_MAX_TILING_NUM") or "0")
        if tiling >= 24000:
            mult *= 1.45
        elif tiling >= 12000:
            mult *= 1.18
    except ValueError:
        pass
    try:
        if int(env.get("HBDK_POST_DP_LG_COALESCE_MAX_OPS") or "0") >= 1200:
            mult *= 1.25
    except ValueError:
        pass
    return round(min(2.60, mult), 3)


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


def resolve_aidi_warm_cache_plan(
    spec: CompileJobSpec,
    *,
    index_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve OE-bucket + hviz warm compile cache plan for a `CompileJobSpec`.

    Connects `spec.oe_cache_dir` (e.g. `dmpv2://OE-bucket/users/<user>/aidi_codegen_cache`
    or a direct `hviz` URL) to `~/.claude/skills/aidi-inf-cli/scripts/aidi_cache_manager.py`
    when available, degrading gracefully to `mode="off"` if unset or manager unavailable.
    """
    if not spec.oe_cache_dir:
        return {"warm_cache_mode": "off", "warm_cache_key": "", "warm_cache_hviz_url": ""}

    aidi_scripts = os.path.expanduser("~/.claude/skills/aidi-inf-cli/scripts")
    if aidi_scripts not in sys.path and os.path.isdir(aidi_scripts):
        sys.path.insert(0, aidi_scripts)
    try:
        import pathlib as _pl
        import aidi_cache_manager as acm  # type: ignore
    except Exception:
        return {
            "warm_cache_mode": "auto",
            "warm_cache_key": "",
            "warm_cache_hviz_url": spec.oe_cache_dir if spec.oe_cache_dir.startswith("http") else "",
        }

    opts = dict(spec.compile_opts or {})
    raw_envs = opts.get("explicit_env") or opts.get("envs") or {}
    envs = {str(k): str(v) for k, v in raw_envs.items()} if isinstance(raw_envs, Mapping) else {}
    lg = opts.get("max_layer_group_size")
    hbdk_tag = str(opts.get("hbdk_version") or opts.get("toolchain_tag") or "default")
    model_bucket = str(opts.get("model") or spec.job_id)
    key_info = acm.build_cache_key(
        march=spec.march,
        hbdk_tag=hbdk_tag,
        model_bucket=model_bucket,
        lg=lg,
        envs=envs,
    )
    key = key_info["cache_key"]
    idx_p = _pl.Path(index_path).expanduser() if index_path else None
    hit = acm.lookup_cache(key, index_path=idx_p)
    if hit and hit.get("hviz_url"):
        return {
            "warm_cache_mode": "readonly",
            "warm_cache_scope": "same_env_bc_only",
            "warm_cache_key": key,
            "warm_cache_hviz_url": str(hit["hviz_url"]),
            "warm_cache_sha256": str(hit.get("sha256") or ""),
            "warm_cache_rev": int(hit.get("rev") or 0),
        }
    return {
        "warm_cache_mode": "seed" if spec.heavy_graph else "auto",
        "warm_cache_scope": "same_env_bc_only",
        "warm_cache_key": key,
        "warm_cache_hviz_url": (
            spec.oe_cache_dir
            if spec.oe_cache_dir.startswith("http")
            else (acm.build_hviz_url(spec.oe_cache_dir) if spec.oe_cache_dir.endswith(".json") else "")
        ),
    }


def plan_aidi_dual_queue_wave(
    jobs: Sequence[CompileJobSpec],
    *,
    elastic_free_cores: int = 222,
    project_free_cores: int = 222,
) -> List[Dict[str, Any]]:
    """Pack compile jobs into the canonical `aidi-inf-cli` 3-tier sizes (`36C / 55C / 110C`).

    - Normal wave: `36C` (>=75%) / `55C` (<=25%) across `elastic` + `project`.
    - Wall-time protection: whenever `est_36c_p90_min * env_mult > 0.70 * 360m` (252m),
      promotes the job to **Tier-3 (`tier_cpu=110`)** and routes it to **`elastic`** (480m cap,
      avoiding `project`'s 360m hard kill), where `elastic`'s platform limit (`max_cpu_per_worker=96`)
      automatically clamps `cpu_cores = min(110, 96) = 96` (`clamped_by_queue_cap=True`).
    """
    n_total = len(jobs)
    if n_total == 0:
        return []
    max_heavy = max(0, math.floor(n_total * (1.0 - AIDI_PRIMARY_MIN_RATIO)))
    heavy_used = 0
    rem_elastic = max(0, int(elastic_free_cores))
    rem_project = max(0, int(project_free_cores))
    wall_promote_floor = AIDI_PROJECT_HARD_WALL_MIN * AIDI_WALLTIME_PROMOTE_RATIO

    plan: List[Dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        opts = job.compile_opts or {}
        raw_env = opts.get("explicit_env") or opts.get("envs") or {}
        env_mult = estimate_env_compile_multiplier(raw_env if isinstance(raw_env, Mapping) else None)
        est_36c_eff = (float(job.est_36c_p90_min) * env_mult) if job.est_36c_p90_min is not None else None
        walltime_promoted = bool(est_36c_eff is not None and est_36c_eff > wall_promote_floor)

        capacity_overflow = False
        if walltime_promoted:
            tier_cpu = AIDI_GIANT_TIER_CORES  # canonical Tier-3 = 110C
            q_type = "elastic"                # avoid `project` 360m hard kill -> elastic (480m cap)
            cores = min(tier_cpu, AIDI_ELASTIC_MAX_WORKER_CORES)  # elastic max_cpu_per_worker=96
            clamped_by_cap = cores < tier_cpu
            mem_gb = AIDI_DEFAULT_MEM_PER_96C_GB if cores == 96 else AIDI_DEFAULT_MEM_PER_110C_GB
            if rem_elastic < cores:
                capacity_overflow = True
            rem_elastic = max(0, rem_elastic - cores)
        else:
            use_55 = bool(job.heavy_graph and heavy_used < max_heavy)
            tier_cpu = AIDI_HEAVY_CORES if use_55 else AIDI_PRIMARY_CORES
            cores = tier_cpu
            clamped_by_cap = False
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
                capacity_overflow = True
                q_type = "elastic" if idx % 2 == 0 else "project"

        assert (mem_gb / float(cores)) <= AIDI_CPU_MEM_RATIO_MAX
        wc_info = resolve_aidi_warm_cache_plan(job)
        plan.append({
            "job_id": job.job_id,
            "queue_pool": q_type,
            "tier_cpu": tier_cpu,
            "cpu_cores": cores,
            "clamped_by_queue_cap": clamped_by_cap,
            "capacity_overflow": capacity_overflow,
            "compile_jobs": max(1, cores - 4),
            "memory_gb": mem_gb,
            "stack_ulimit_kb": DEFAULT_STACK_ULIMIT_KB,
            "omp_stacksize": DEFAULT_OMP_STACKSIZE,
            "env_compile_multiplier": env_mult,
            "est_36c_effective_p90_min": round(est_36c_eff, 1) if est_36c_eff is not None else None,
            "walltime_promoted": walltime_promoted,
            "emit_pfir_inline": bool(job.emit_pfir_inline),
            "custom_wheels": list(job.custom_wheels),
            "oe_cache_dir": job.oe_cache_dir,
            **wc_info,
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
        dispatch_specs: List[CompileJobSpec] = []
        with exclusive_file_lock(self.quota_lock_path):
            existing_ledger = self.store.list_namespace("compile_ledger")
            active_elastic_used = 0
            active_project_used = 0
            for rec in existing_ledger.values():
                if rec.get("status") == "SUBMITTED":
                    c_used = int(rec.get("cpu_cores") or 0)
                    if rec.get("queue_pool") == "elastic":
                        active_elastic_used += c_used
                    elif rec.get("queue_pool") == "project":
                        active_project_used += c_used

            for sp in valid_specs:
                prev = existing_ledger.get(sp.job_id)
                if prev and prev.get("status") == "OK":
                    hbm_p = str(prev.get("hbm_path") or "")
                    if not hbm_p or os.path.isfile(hbm_p):
                        results_by_id[sp.job_id] = CompileJobResult(
                            job_id=sp.job_id,
                            executor=str(prev.get("executor") or self.mode),
                            ok=True,
                            hbm_path=hbm_p,
                            hbm_sha256=str(prev.get("hbm_sha256") or ""),
                            compile_sec=float(prev.get("compile_sec") or 0.0),
                            queue_name=str(prev.get("queue_name") or ""),
                            allocated_cores=int(prev.get("cpu_cores") or 0),
                        )
                        continue
                if prev and prev.get("status") == "SUBMITTED":
                    results_by_id[sp.job_id] = CompileJobResult(
                        job_id=sp.job_id,
                        executor=self.mode,
                        ok=False,
                        queue_name=str(prev.get("queue_pool") or self.mode),
                        allocated_cores=int(prev.get("cpu_cores") or 0),
                        error_msg="duplicate_job_already_submitted_in_ledger",
                    )
                    continue
                dispatch_specs.append(sp)

            if self.mode == "aidi" and dispatch_specs:
                eff_elastic = max(0, int(elastic_free_cores) - active_elastic_used)
                eff_project = max(0, int(project_free_cores) - active_project_used)
                packed = plan_aidi_dual_queue_wave(
                    dispatch_specs,
                    elastic_free_cores=eff_elastic,
                    project_free_cores=eff_project,
                )
                for p in packed:
                    aidi_plan_map[str(p["job_id"])] = p
                    self.store.put("compile_ledger", str(p["job_id"]), {"status": "SUBMITTED", **p})

        for sp in dispatch_specs:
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
                    "queue_pool": plan_meta.get("queue_pool", self.mode),
                    "cpu_cores": res.allocated_cores or int(plan_meta.get("cpu_cores") or 0),
                    "hbm_path": res.hbm_path,
                    "hbm_sha256": res.hbm_sha256,
                    "compile_sec": res.compile_sec,
                    "error_msg": res.error_msg,
                },
            )
            results_by_id[sp.job_id] = res

        if self.mode == "aidi":
            cleanup_aidi_temp_archives()

        return [results_by_id[s.job_id] for s in specs]

    @staticmethod
    def _build_lsf_shell_cmd(spec: CompileJobSpec, plan_meta: Mapping[str, Any], hbm_out: str) -> str:
        """Build safely quoted LSF compile command forwarding validated `explicit_env` and `compile_opts`."""
        opts = dict(spec.compile_opts or {})
        raw_env = opts.get("explicit_env") or opts.get("envs") or {}
        env_exports: List[str] = [f"export OMP_STACKSIZE={shlex.quote(DEFAULT_OMP_STACKSIZE)}"]
        if isinstance(raw_env, Mapping):
            clean_env, _ = _ac.strip_hard_forbidden_envs(raw_env, allow_forbidden_env=False)
            for ek, ev in sorted(clean_env.items()):
                if _ac.is_valid_env_key_identifier(ek):
                    env_exports.append(f"export {ek}={shlex.quote(str(ev))}")
        cc_args: List[str] = [
            "hbdk-cc",
            shlex.quote(spec.input_path),
            "-m",
            shlex.quote(spec.march),
            "-o",
            shlex.quote(hbm_out),
        ]
        if opts.get("opt") is not None:
            cc_args.append(f"-O{int(opts['opt'])}")
        if opts.get("jobs") is not None or plan_meta.get("compile_jobs"):
            cc_args.extend(["-j", str(int(opts.get("jobs") or plan_meta.get("compile_jobs") or 16))])
        if opts.get("balance") is not None:
            cc_args.extend(["--balance", str(int(opts["balance"]))])
        if opts.get("max_layer_group_size") is not None:
            cc_args.extend(["--max-layer-group-size", str(int(opts["max_layer_group_size"]))])
        if opts.get("max_l2m_size") is not None:
            cc_args.extend(["--max-l2m-size", str(int(opts["max_l2m_size"]))])
        prefix = " && ".join([f"ulimit -s {int(DEFAULT_STACK_ULIMIT_KB)}", *env_exports])
        return f"{prefix} && timeout {int(spec.timeout_sec)} {' '.join(cc_args)}"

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
            shell_cmd = self._build_lsf_shell_cmd(spec, plan_meta, hbm_out)
            cmd = [
                "bsub",
                "-K",
                "-n",
                str(int(plan_meta.get("cpu_cores", 32))),
                "bash",
                "-lc",
                shell_cmd,
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=max(60, int(spec.timeout_sec) + 120),
                )
            except subprocess.TimeoutExpired:
                return CompileJobResult(
                    job_id=spec.job_id,
                    executor="lsf",
                    ok=False,
                    compile_sec=time.monotonic() - t0,
                    queue_name="bsub",
                    allocated_cores=int(plan_meta.get("cpu_cores", 32)),
                    error_msg="lsf_subprocess_timeout",
                )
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
