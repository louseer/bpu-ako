#!/usr/bin/env python3
"""AKO v4.0 Substrate Adapter to `hbdk_agent_optimizer` (`agentic HBDK` >= 0.3.1).

Provides typed Python interfaces over `hbdk_agent_optimizer` under strict AKO invariants:
  - Multi-core schemes are OUT OF SCOPE (core topology is locked to baseline).
  - `max_l2m_size` / L2M compile parameters are OUT OF SEARCH SPACE (strictly locked to baseline).

Interfaces:
  - `I-1`: `audit_and_plan_io_alignment()` & `enforce_locked_compile_contract()` — Reference HBM
           static IO / authorized baseline L2M & core contract lock + Pre-Convert NV12
           `image_preprocess(SKIP, divisor=1, mean=128, std=128)` & missing output
           `qnt.const_fake_quant` auto-repair specification.
  - `I-2`: `probe_compiler_capabilities()` — CAPI `_get_env_var_list()` + `CapabilityRegistry`
           (293 `EnvVarSetup.h` entries + `FOR_INTERNAL_USE` visibility) replacing raw `.so` scans.
  - `I-3`: `analyze_whitebox_diagnostics()` — 3-ledger memory decomposition (`DDR`, `L2M`,
           `Off-L1` distinguishing real `traffic_elimination` from `tier_migration`) and HPM
           `>1 us` `prev_unit -> next_unit` transition bubble matrix.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import importlib
import json
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

AGENTIC_MIN_VERSION = "0.3.1"

DEFAULT_AGENTIC_SEARCH_PATHS: Tuple[str, ...] = (
    "/home/users/qiang01.liu/workspace/hbdk4_agent_optimizer/src",
    "/workspace/hbdk4_agent_optimizer/src",
    "/home/users/qiang01.liu/workspace/.venv-hbdk-agent-optimizer/lib/python3.10/site-packages",
    "/workspace/.venv-hbdk-agent-optimizer/lib/python3.10/site-packages",
)

# Compile keys strictly excluded from AKO candidate search / warm-start overrides
LOCKED_CONTRACT_KEYS: Tuple[str, ...] = (
    "max_l2m_size",
    "l2m_size",
    "l2m_mb",
    "core_num",
    "cores",
    "num_cores",
)
FORBIDDEN_SEARCH_OPT_KEYS: frozenset[str] = frozenset(LOCKED_CONTRACT_KEYS)
FORBIDDEN_MULTICORE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "DEV_SPLITINFO_PATH",
        "HBDK_POST_SCG_SYNC_ELIDE",
        "HBDK_SYNC_POST_ELIDE_OPT",
        "HBDK_SCG_INTERNAL_OUTPUT_COMPOSE",
        "MAX_SYNC_LAYERS",
    }
)

PHYSICAL_TRAFFIC_ELIM_PCT = -5.0
TIER_MIGRATION_TOTAL_TOL_PCT = 2.0
TIER_MIGRATION_L2M_COMP_RATIO = 0.50
DEFAULT_HPM_BUBBLE_MIN_US = 1.0
DEFAULT_BPU_FREQ_GHZ = 1.5
NV12_CANONICAL_MEAN = (128, 128, 128)
NV12_CANONICAL_STD = (128, 128, 128)


def _candidate_agentic_paths() -> List[str]:
    paths: List[str] = []
    env_p = os.environ.get("AGENTIC_HBDK_PYTHONPATH", "").strip()
    if env_p:
        paths.extend(p for p in env_p.split(os.pathsep) if p)
    active_env_file = os.path.expanduser("~/.local/share/hbdk-agent-optimizer/active_env")
    if os.path.isfile(active_env_file):
        try:
            with open(active_env_file, encoding="utf-8") as fh:
                env_root = fh.read().strip()
            if env_root:
                for pyver in ("python3.10", "python3.11", "python3.12"):
                    sp = os.path.join(env_root, "lib", pyver, "site-packages")
                    if os.path.isdir(sp):
                        paths.append(sp)
        except OSError:
            pass
    for p in DEFAULT_AGENTIC_SEARCH_PATHS:
        if os.path.isdir(p):
            paths.append(p)
    return paths


def load_agentic_hbdk_modules() -> Dict[str, Any]:
    """Import `hbdk_agent_optimizer` (>= 0.3.1) in-process without subprocess overhead."""
    for p in reversed(_candidate_agentic_paths()):
        if p not in sys.path:
            sys.path.insert(0, p)
    loaded: Dict[str, Any] = {"available": False, "version": None, "modules": {}}
    try:
        pkg = importlib.import_module("hbdk_agent_optimizer")
        loaded["available"] = True
        loaded["version"] = str(getattr(pkg, "__version__", None) or AGENTIC_MIN_VERSION)
        for sub_name in ("alignment", "build", "capabilities", "diagnostics", "accuracy", "locking", "codegen_replay"):
            try:
                loaded["modules"][sub_name] = importlib.import_module(f"hbdk_agent_optimizer.{sub_name}")
            except Exception:
                continue
    except Exception:
        pass
    return loaded


_NO_L2M_CHIP_KEYS = frozenset({
    "j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2",
})


def _is_no_l2m_hardware(chip: Optional[str] = None, march: Optional[str] = None) -> bool:
    for val in (chip, march):
        if val and str(val).strip().lower() in _NO_L2M_CHIP_KEYS:
            return True
    return False


def resolve_authorized_l2m_quota(
    *,
    explicit_max_l2m_bytes: Optional[int] = None,
    ref_hbm_meta: Optional[Mapping[str, Any]] = None,
    chip: Optional[str] = None,
    march: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed baseline L2M contract resolver (read-only lock, NEVER searched):
    NEVER infer compile ceiling `max_l2m_size` from `modelMemoryRequirement.l2Memory` allocation,
    and NEVER silently coerce `None` to `0`.
    On L2M-less hardware (J6M / nash-m / b30g2 / B30GA), locks quota to 0 and rejects >0 requests.
    """
    if _is_no_l2m_hardware(chip, march):
        if explicit_max_l2m_bytes is not None and int(explicit_max_l2m_bytes) > 0:
            raise ValueError(
                f"Target hardware ({chip or march}) has no L2M; explicit_max_l2m_bytes={explicit_max_l2m_bytes} > 0 is invalid"
            )
        if explicit_max_l2m_bytes is not None and int(explicit_max_l2m_bytes) < 0:
            raise ValueError(f"explicit_max_l2m_bytes must be >= 0, got {explicit_max_l2m_bytes}")
        return {
            "authorized_l2m_bytes": 0,
            "source": "hardware_no_l2m",
            "searchable": False,
            "status": "LOCKED_HARDWARE_NO_L2M",
        }
    if explicit_max_l2m_bytes is not None:
        if int(explicit_max_l2m_bytes) < 0:
            raise ValueError(f"explicit_max_l2m_bytes must be >= 0, got {explicit_max_l2m_bytes}")
        return {
            "authorized_l2m_bytes": int(explicit_max_l2m_bytes),
            "source": "explicit_baseline_contract",
            "searchable": False,
            "status": "LOCKED_TO_CONTRACT",
        }
    meta = ref_hbm_meta or {}
    compile_args = meta.get("compile_args") or meta.get("hbdk_compile_args") or {}
    if isinstance(compile_args, Mapping) and compile_args.get("max_l2m_size") is not None:
        return {
            "authorized_l2m_bytes": int(compile_args["max_l2m_size"]),
            "source": "ref_hbm_compile_args",
            "searchable": False,
            "status": "LOCKED_TO_CONTRACT",
        }
    req = meta.get("modelMemoryRequirement")
    alloc_only = req.get("l2Memory") if isinstance(req, Mapping) else None
    return {
        "authorized_l2m_bytes": None,
        "observed_l2m_allocation_only": int(alloc_only) if isinstance(alloc_only, (int, float)) else None,
        "source": "compiler_default_null_locked",
        "searchable": False,
        "status": "LOCKED_COMPILER_DEFAULT",
    }


def enforce_locked_compile_contract(
    candidate_opts: Mapping[str, Any],
    baseline_opts: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Enforce AKO's two hard search-space exclusions on any candidate `compile_opts`:
      1. L2M compile parameters (`max_l2m_size`, `l2m_size`, `l2m_mb`) are locked to baseline.
      2. Multi-core parameters (`core_num`, `cores`, `DEV_SPLITINFO_PATH`, SCG multi-core envs)
         are locked/stripped and never varied in candidate search.

    Returns `(sanitized_opts_copy, violations)`.
    """
    base = dict(baseline_opts or {})
    cleaned: Dict[str, Any] = dict(candidate_opts)
    violations: List[str] = []

    for key in LOCKED_CONTRACT_KEYS:
        if key in cleaned:
            base_val = base.get(key)
            if cleaned[key] != base_val:
                violations.append(
                    f"locked_contract_key_modified:{key} (cand={cleaned[key]!r} != base={base_val!r})"
                )
                if key in base:
                    cleaned[key] = base_val
                else:
                    cleaned.pop(key, None)

    raw_env = cleaned.get("explicit_env")
    if isinstance(raw_env, Mapping):
        raw_base_env = base.get("explicit_env")
        base_env: Mapping[str, Any] = raw_base_env if isinstance(raw_base_env, Mapping) else {}
        new_env: Dict[str, str] = {}
        for ek, ev in raw_env.items():
            eks = str(ek)
            if eks in FORBIDDEN_MULTICORE_ENV_KEYS and str(base_env.get(eks, "")) != str(ev):
                violations.append(f"multicore_env_out_of_scope:{eks}={ev}")
                continue
            if "L2M_SIZE" in eks.upper() and str(base_env.get(eks, "")) != str(ev):
                violations.append(f"l2m_compile_env_out_of_scope:{eks}={ev}")
                continue
            new_env[eks] = str(ev)
        cleaned["explicit_env"] = new_env

    return cleaned, violations


def audit_and_plan_io_alignment(
    *,
    bc_meta: Mapping[str, Any],
    ref_hbm_meta: Optional[Mapping[str, Any]] = None,
    explicit_max_l2m_bytes: Optional[int] = None,
    chip: Optional[str] = None,
    march: Optional[str] = None,
) -> Dict[str, Any]:
    """Interface `I-1`: Static IO / NV12 / Output-FQ / Locked-L2M contract audit + repair spec."""
    l2m_audit = resolve_authorized_l2m_quota(
        explicit_max_l2m_bytes=explicit_max_l2m_bytes,
        ref_hbm_meta=ref_hbm_meta,
        chip=chip,
        march=march,
    )
    if not ref_hbm_meta:
        return {
            "status": "NO_REF_HBM",
            "l2m_audit": l2m_audit,
            "mismatches": [],
            "auto_repair_spec": {"needed": False, "actions": []},
        }

    bc_inputs = list(bc_meta.get("inputs") or [])
    ref_inputs = list(ref_hbm_meta.get("inputs") or [])
    bc_outputs = list(bc_meta.get("outputs") or [])
    ref_outputs = list(ref_hbm_meta.get("outputs") or [])

    mismatches: List[Dict[str, Any]] = []
    actions: List[Dict[str, Any]] = []

    ref_in_by_name = {str(p.get("name") or f"in_{i}"): p for i, p in enumerate(ref_inputs)}
    for idx, bp in enumerate(bc_inputs):
        pname = str(bp.get("name") or f"in_{idx}")
        rp = ref_in_by_name.get(pname) or (ref_inputs[idx] if idx < len(ref_inputs) else None)
        if not rp:
            mismatches.append({"port": pname, "direction": "input", "issue": "missing_in_ref_hbm"})
            continue
        r_sem = str(rp.get("semantic") or rp.get("pyramid_type") or rp.get("source") or "").lower()
        b_sem = str(bp.get("semantic") or bp.get("source") or "ddr").lower()
        ref_has_mean128 = bool(rp.get("centered_128") or rp.get("mean_128") or "nv12" in r_sem or "pyramid" in r_sem)
        bc_has_preproc = bool(bp.get("has_image_preprocess", False))
        if ("nv12" in r_sem or "pyramid" in r_sem) and "nv12" not in b_sem:
            mismatches.append({
                "port": pname,
                "direction": "input",
                "issue": "nv12_preprocess_missing",
                "detail": f"ref semantic={r_sem!r} vs bc semantic={b_sem!r}",
            })
            actions.append({
                "op": "insert_nv12_convert_and_preprocess",
                "port": pname,
                "image_convert": "nv12",
                "image_preprocess": (
                    {
                        "mode": "SKIP",
                        "divisor": 1,
                        "mean": list(NV12_CANONICAL_MEAN),
                        "std": list(NV12_CANONICAL_STD),
                    }
                    if ref_has_mean128 and not bc_has_preproc
                    else None
                ),
            })

    ref_out_by_name = {str(p.get("name") or f"out_{i}"): p for i, p in enumerate(ref_outputs)}
    for idx, bp in enumerate(bc_outputs):
        pname = str(bp.get("name") or f"out_{idx}")
        rp = ref_out_by_name.get(pname) or (ref_outputs[idx] if idx < len(ref_outputs) else None)
        if not rp:
            mismatches.append({"port": pname, "direction": "output", "issue": "missing_in_ref_hbm"})
            continue
        b_dtype = str(bp.get("dtype") or "").lower()
        r_dtype = str(rp.get("dtype") or "").lower()
        if r_dtype in ("int8", "si8", "uint8", "ui8", "int16", "si16") and b_dtype in ("fp16", "f16", "fp32", "f32"):
            mismatches.append({
                "port": pname,
                "direction": "output",
                "issue": "output_fake_quant_missing",
                "detail": f"bc output dtype={b_dtype} lacks terminal quant contract vs ref={r_dtype}",
            })
            actions.append({
                "op": "attach_output_fake_quant_contract",
                "port": pname,
                "target_dtype": r_dtype,
                "scale": rp.get("scale"),
                "zero_point": rp.get("zero_point", 0),
                "target_layout": rp.get("layout"),
            })

    status = "STATIC_CONTRACT_VERIFIED" if not mismatches else "NEEDS_AUTO_REPAIR"
    return {
        "status": status,
        "l2m_audit": l2m_audit,
        "mismatches": mismatches,
        "auto_repair_spec": {
            "needed": len(actions) > 0,
            "actions": actions,
        },
    }


def probe_compiler_capabilities(
    *,
    compiler_root: Optional[str] = None,
    build_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Interface `I-2`: Query CAPI `_get_env_var_list` + `agentic HBDK` `CapabilityRegistry`."""
    capi_envs: Set[str] = set()
    try:
        from hbdk4.compiler._mlir_libs import _hbdk as _hbdk_capi  # type: ignore

        capi_fn = getattr(_hbdk_capi, "_get_env_var_list", None) or getattr(
            getattr(_hbdk_capi, "_hbdk", None), "_get_env_var_list", None
        )
        if callable(capi_fn):
            raw_list: Any = capi_fn()
            for item in list(raw_list) if raw_list else []:
                if isinstance(item, str):
                    capi_envs.add(item)
                elif isinstance(item, Mapping) and item.get("name"):
                    capi_envs.add(str(item["name"]))
                elif hasattr(item, "name"):
                    capi_envs.add(str(getattr(item, "name")))
    except Exception:
        pass

    ag = load_agentic_hbdk_modules()
    vis_count = 0
    bit_exact_envs: Set[str] = set()
    near_exact_envs: Set[str] = set()
    stage5_insensitive: Set[str] = set()
    for_internal_use: Optional[bool] = None

    caps_mod = ag["modules"].get("capabilities")
    build_mod = ag["modules"].get("build")
    if caps_mod is not None:
        try:
            if hasattr(caps_mod, "load_compiler_env_visibility"):
                vis_doc = caps_mod.load_compiler_env_visibility()
                if isinstance(vis_doc, Mapping):
                    vis_map = vis_doc.get("env_visibility") or vis_doc
                    vis_count = len(vis_map) if hasattr(vis_map, "__len__") else 0
            reg = (
                caps_mod.CapabilityRegistry.load_default()
                if hasattr(caps_mod.CapabilityRegistry, "load_default")
                else caps_mod.CapabilityRegistry()
            )
            if vis_count == 0:
                reg_vis = getattr(reg, "env_visibility", None) or {}
                vis_count = len(reg_vis)
            if hasattr(caps_mod, "derive_registry_track_a_env_sets"):
                try:
                    sets = caps_mod.derive_registry_track_a_env_sets(reg)
                except TypeError:
                    sets = caps_mod.derive_registry_track_a_env_sets()
                if isinstance(sets, tuple) and len(sets) >= 3:
                    bit_exact_envs = {k for k in sets[0] if k not in FORBIDDEN_MULTICORE_ENV_KEYS}
                    near_exact_envs = {k for k in sets[1] if k not in FORBIDDEN_MULTICORE_ENV_KEYS}
                    stage5_insensitive = set(sets[2])
        except Exception:
            pass

    if build_mod is not None and build_dir and os.path.isdir(build_dir):
        try:
            from pathlib import Path

            insp = build_mod.inspect_frozen_build(Path(build_dir))
            for_internal_use = getattr(insp, "for_internal_use", None)
        except Exception:
            pass

    if not capi_envs and compiler_root and os.path.isdir(compiler_root):
        scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        cp_mod = importlib.import_module("compiler_presets")
        capi_envs = set(cp_mod.probe_supported_compiler_envs(compiler_root))

    capi_envs -= FORBIDDEN_MULTICORE_ENV_KEYS
    return {
        "agentic_hbdk_available": bool(ag["available"]),
        "agentic_hbdk_version": ag["version"],
        "capi_env_count": len(capi_envs),
        "supported_envs": sorted(capi_envs),
        "visibility_table_count": vis_count,
        "for_internal_use": for_internal_use,
        "bit_exact_envs": sorted(bit_exact_envs),
        "near_exact_envs": sorted(near_exact_envs),
        "stage5_insensitive_envs": sorted(stage5_insensitive),
        "search_space_exclusions": {
            "multicore_schemes": "excluded",
            "l2m_compile_params": "locked_to_baseline",
        },
        "vpu_prefetch_policy": "default_blocked_opt_in_with_pf0_twin_and_wallclock_fallback",
    }


def _read_json_or_gz(path: str) -> Dict[str, Any]:
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    return data if isinstance(data, dict) else {}


def parse_perf_three_ledger(perf_doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract normalized 3-ledger static/board metrics (`DDR`, `L2M`, `Off-L1 = DDR + L2M`)."""
    raw_summary = perf_doc.get("summary")
    summary: Mapping[str, Any] = raw_summary if isinstance(raw_summary, Mapping) else perf_doc

    def _pick_num(*keys: str) -> Optional[float]:
        for k in keys:
            val = summary.get(k)
            if isinstance(val, (int, float)):
                return float(val)
        return None

    cycles = _pick_num("total_cycles", "cycles", "cycles_per_run", "estimated_cycles")
    lat_us = _pick_num("latency_us", "latency (us)", "total_latency_us")
    if cycles is None and lat_us is not None:
        freq_ghz = _pick_num("freq_ghz") or DEFAULT_BPU_FREQ_GHZ
        cycles = lat_us * freq_ghz * 1000.0

    ddr_r = _pick_num("ddr_read_bytes", "DDR read bytes per run")
    ddr_w = _pick_num("ddr_write_bytes", "DDR write bytes per run")
    ddr_tot = _pick_num("ddr_bytes", "DDR bytes per run")
    if ddr_tot is None and (ddr_r is not None or ddr_w is not None):
        ddr_tot = float(ddr_r or 0.0) + float(ddr_w or 0.0)

    l2m_r = _pick_num("l2m_read_bytes", "L2M read bytes per run")
    l2m_w = _pick_num("l2m_write_bytes", "L2M write bytes per run")
    l2m_tot = _pick_num("l2m_bytes", "L2M bytes per run")
    if l2m_tot is None and (l2m_r is not None or l2m_w is not None):
        l2m_tot = float(l2m_r or 0.0) + float(l2m_w or 0.0)

    counters_measured = ddr_tot is not None and l2m_tot is not None
    off_l1 = (float(ddr_tot or 0.0) + float(l2m_tot or 0.0)) if (ddr_tot is not None or l2m_tot is not None) else None

    return {
        "total_cycles": float(cycles or 0.0),
        "latency_us": lat_us,
        "ddr_bytes": int(ddr_tot) if ddr_tot is not None else None,
        "l2m_bytes": int(l2m_tot) if l2m_tot is not None else None,
        "total_off_l1_bytes": int(off_l1) if off_l1 is not None else None,
        "counters_measured": counters_measured,
        "sync_op_count": 0,
    }


def classify_memory_ledger_delta(
    base_ledger: Mapping[str, Any],
    cand_ledger: Mapping[str, Any],
) -> Dict[str, Any]:
    """Classify A/B memory movement into `traffic_elimination` vs `tier_migration` vs `schedule_compaction`."""
    b_ddr = base_ledger.get("ddr_bytes")
    c_ddr = cand_ledger.get("ddr_bytes")
    b_l2m = base_ledger.get("l2m_bytes")
    c_l2m = cand_ledger.get("l2m_bytes")
    b_tot = base_ledger.get("total_off_l1_bytes")
    c_tot = cand_ledger.get("total_off_l1_bytes")
    if (
        not isinstance(b_ddr, (int, float))
        or not isinstance(c_ddr, (int, float))
        or not isinstance(b_tot, (int, float))
        or not isinstance(c_tot, (int, float))
        or float(b_tot) <= 0.0
    ):
        return {"classification": "unmeasured", "ddr_delta_pct": None, "off_l1_delta_pct": None}

    fb_ddr = float(b_ddr)
    fc_ddr = float(c_ddr)
    fb_l2m = float(b_l2m) if isinstance(b_l2m, (int, float)) else 0.0
    fc_l2m = float(c_l2m) if isinstance(c_l2m, (int, float)) else 0.0
    fb_tot = float(b_tot)
    fc_tot = float(c_tot)

    ddr_delta = fc_ddr - fb_ddr
    l2m_delta = fc_l2m - fb_l2m
    tot_delta = fc_tot - fb_tot
    ddr_pct = 100.0 * ddr_delta / max(fb_ddr, 1.0)
    tot_pct = 100.0 * tot_delta / fb_tot

    cand_cyc = float(cand_ledger.get("total_cycles") or 0.0)
    base_cyc = float(base_ledger.get("total_cycles") or 0.0)

    if tot_pct <= PHYSICAL_TRAFFIC_ELIM_PCT:
        kind = "traffic_elimination"
    elif (
        abs(tot_pct) <= TIER_MIGRATION_TOTAL_TOL_PCT
        and ddr_pct <= PHYSICAL_TRAFFIC_ELIM_PCT
        and l2m_delta >= TIER_MIGRATION_L2M_COMP_RATIO * abs(ddr_delta)
    ):
        kind = "tier_migration"
    elif abs(ddr_pct) <= TIER_MIGRATION_TOTAL_TOL_PCT and cand_cyc < base_cyc:
        kind = "schedule_compaction"
    elif tot_pct >= -PHYSICAL_TRAFFIC_ELIM_PCT:
        kind = "traffic_regression"
    else:
        kind = "neutral"

    return {
        "classification": kind,
        "ddr_delta_bytes": int(ddr_delta),
        "l2m_delta_bytes": int(l2m_delta),
        "off_l1_delta_bytes": int(tot_delta),
        "ddr_delta_pct": round(ddr_pct, 3),
        "off_l1_delta_pct": round(tot_pct, 3),
    }


def analyze_hpm_transition_bubbles(
    events: Sequence[Mapping[str, Any]],
    *,
    min_bubble_us: float = DEFAULT_HPM_BUBBLE_MIN_US,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Compute `>1 us` all-engine critical bubbles grouped by `prev_unit -> next_unit`."""
    norm: List[Tuple[float, float, str]] = []
    for ev in events:
        unit = str(ev.get("unit") or ev.get("engine") or "").strip().upper()
        s = ev.get("start_us", ev.get("begin_us"))
        e = ev.get("end_us")
        if not unit or not isinstance(s, (int, float)) or not isinstance(e, (int, float)):
            continue
        fs, fe = float(s), float(e)
        if fe > fs:
            norm.append((fs, fe, unit))
    if not norm:
        return {"total_bubble_us": 0.0, "bubble_count": 0, "by_transition": {}, "top_bubbles": []}

    norm.sort(key=lambda x: (x[0], x[1]))
    merged: List[List[Any]] = [[norm[0][0], norm[0][1], norm[0][2], norm[0][2]]]
    for s, e, u in norm[1:]:
        cur = merged[-1]
        if s <= float(cur[1]):
            if e >= float(cur[1]):
                cur[1] = e
                cur[3] = u
        else:
            merged.append([s, e, u, u])

    by_trans: Dict[str, float] = defaultdict(float)
    bubbles: List[Dict[str, Any]] = []
    for idx in range(len(merged) - 1):
        prev_end = float(merged[idx][1])
        prev_u = str(merged[idx][3])
        next_start = float(merged[idx + 1][0])
        next_u = str(merged[idx + 1][2])
        gap = next_start - prev_end
        if gap >= min_bubble_us:
            key = f"{prev_u}->{next_u}"
            by_trans[key] += gap
            bubbles.append({
                "transition": key,
                "start_us": round(prev_end, 3),
                "end_us": round(next_start, 3),
                "duration_us": round(gap, 3),
            })

    bubbles.sort(key=lambda b: -float(b["duration_us"]))
    sorted_trans = {k: round(v, 3) for k, v in sorted(by_trans.items(), key=lambda kv: -kv[1])}
    return {
        "total_bubble_us": round(sum(by_trans.values()), 3),
        "bubble_count": len(bubbles),
        "by_transition": sorted_trans,
        "top_bubbles": bubbles[:top_n],
    }


def analyze_whitebox_diagnostics(
    *,
    perf_json_path: Optional[str] = None,
    hpm_events: Optional[Sequence[Mapping[str, Any]]] = None,
    freq_ghz: float = DEFAULT_BPU_FREQ_GHZ,
) -> Dict[str, Any]:
    """Interface `I-3`: Unified single-contract 3-ledger + HPM transition bubble diagnostics."""
    ledger: Dict[str, Any] = {
        "total_cycles": 0.0,
        "ddr_bytes": None,
        "l2m_bytes": None,
        "total_off_l1_bytes": None,
        "counters_measured": False,
        "sync_op_count": 0,
    }
    if perf_json_path and os.path.isfile(perf_json_path):
        ledger = parse_perf_three_ledger(_read_json_or_gz(perf_json_path))

    bubbles = analyze_hpm_transition_bubbles(hpm_events or ())
    bubble_cycles = float(bubbles["total_bubble_us"]) * max(freq_ghz, 0.1) * 1000.0
    return {
        "ledger": ledger,
        "hpm_bubbles": bubbles,
        "static_l1_metrics": {
            "tmp7_cycles": float(ledger["total_cycles"]),
            "off_l1_bytes": int(ledger["total_off_l1_bytes"] or 0),
            "ddr_bytes": ledger["ddr_bytes"],
            "l2m_bytes": ledger["l2m_bytes"],
            "counters_measured": bool(ledger["counters_measured"]),
            "sync_op_count": 0,
            "critical_bubble_cycles": round(bubble_cycles, 1),
        },
    }
