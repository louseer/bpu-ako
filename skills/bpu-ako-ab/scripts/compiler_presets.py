#!/usr/bin/env python3
"""AKO v3.4 Compiler `explicit_env` Preset Library & Guardrails (`bpu-ako-ab`).

Empirical motivation (from 12 accepted Layer-1 recipes + 119 Layer-2 cards):
  - All Top-5 latency wins (`-14.1% .. -24.3%`) combine `BC_EQUIV` (`d`) with structured
    `HBDK_*` / `DEV_B30_*` compiler flags (`explicit_env`) and a compact `lg x balance` grid.
  - Several flags have proven sign-flip conditions (e.g. `HBDK_NATIVE_LOAD_TO_VIEW_DDR=1`
    wins `-353..-663 us` when `b30vpu.warp == 0` but regresses `+1.6 ms` when `b30vpu.warp > 0`;
    `HBDK_L2M_SMART_BUDGET=1` only helps when `max_l2m_size > 0`; `DEV_B30_ENABLE_VPU_PREFETCH=1`
    and `HBDK_COMPRESS_ENABLE=1` are hard-forbidden due to repeated multi-ms regressions).

This module provides:
  1. Three clean, composable preset tiers (`B1_SAFE_CORE`, `B2_GRAPH_CLEANUP`, `B3_CONDITIONAL`).
  2. `HARD_FORBIDDEN_ENVS` + `E1_ONLY_ENV_KEYS` static safety blocklists.
  3. `build_compiler_preset_envs(signals, tier="E0")` — returns clean, validated dicts ready
     for `solution/compile_opts.json["explicit_env"]`.
  4. `scrub_and_apply_explicit_env(base_env, explicit_env)` — deterministic host-env scrub
     (`HBDK_*`, `DEV_B30_*`, `DEV_ENABLE_*`, `MAX_LAYER_GROUP_SIZE`) followed by whitelisted
     injection, shared by `solution_build_qat_bc.py.tmpl` and `repro_runner.py`.
  5. `validate_explicit_env(env_map, tier="E0")` — checks for hard-forbidden and tier-mismatched
     compiler flags.

Standard library only, Python 3.10+.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

# Prefix patterns scrubbed from host environment before injecting `explicit_env`
SCRUB_ENV_PREFIXES: Tuple[str, ...] = (
    "HBDK_",
    "DEV_B30_",
    "DEV_ENABLE_",
    "DEV_DISABLE_",
)
SCRUB_ENV_EXACT: Tuple[str, ...] = (
    "MAX_LAYER_GROUP_SIZE",
)

# ---------------------------------------------------------------------------
# Tier B1: Safe Core (universally E0 0-Byte Bit-Exact across 6+ accepted models)
# ---------------------------------------------------------------------------
B1_SAFE_CORE: Dict[str, str] = {
    "HBDK_POST_DP_LG_COALESCE": "1",
    "HBDK_POST_DP_LG_COALESCE_LOOKAHEAD": "1",
    "HBDK_POST_DP_LG_COALESCE_MAX_OPS": "800",
    "HBDK_POST_DP_LG_COALESCE_MAX_TILES": "16",
    "HBDK_DP_EXEMPT_SMALL_OUTPUT_DEFINER": "1",
    "HBDK_I16F_CONV_WEIGHT_REUSE": "1",
    "HBDK_SPLAT_LOAD_TO_CONST_GEN": "1",
    "HBDK_VPU_FUSION_FOLD_TRAILING_SLICE": "1",
    "HBDK_VPU_WARP2D_SI16_FAST": "1",
    "DEV_B30_DISABLE_WARP_SPLIT_AT_HW": "0",
    "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1",
}

# ---------------------------------------------------------------------------
# Tier B2: Graph Cleanup + Attention Pre-Layout (E0 Bit-Exact; strong on SDPA/DiT/BEV)
# ---------------------------------------------------------------------------
B2_GRAPH_CLEANUP: Dict[str, str] = {
    "HBDK_BATCH_SAME_WEIGHT_LINEAR": "1",
    "HBDK_CANONICALIZE_TRANSPOSE_CONCAT": "1",
    "HBDK_CONCAT_PREFER_HEAD_SPLIT_LAYOUT": "1",
    "HBDK_PAD_THROUGH_CONCAT": "1",
    "HBDK_RESHAPE_PRESERVE_USER_LAYOUT": "1",
    "HBDK_SDPA_SINK_KV_PREP": "1",
    "HBDK_SDPA_VAE_CLEANUP": "1",
    "HBDK_UNFOLD_SMALL_Q_SDPA_MAX_Q": "256",
    "HBDK_FOLD_MULTIUSE_SLICE": "1",
    "HBDK_SPLIT_DISJOINT_LOAD_SLICES": "1",
}

# ---------------------------------------------------------------------------
# Tier B3: Conditional / Signal-Gated Envs (each guarded by explicit model/perf signals)
# ---------------------------------------------------------------------------
B3_CONDITIONAL_SPECS: Dict[str, Dict[str, Any]] = {
    "HBDK_NATIVE_LOAD_TO_VIEW_DDR": {
        "value": "1",
        "gate": "warp_count_eq_0",
        "evidence": "CAND-CARD-F9619F37E0 / neg-84992f434637: -353..-663 us when b30vpu.warp==0; +1.6 ms regression when warp>0",
    },
    "HBDK_L2M_SMART_BUDGET": {
        "value": "1",
        "gate": "l2m_gt_0",
        "evidence": "1204T1_dt_3in1 (12 MiB L2M): improves L2M allocation when max_l2m_size > 0; no-op/risk when L2M==0",
    },
    "DEV_ENABLE_L2M_WEIGHT": {
        "value": "0",
        "gate": "l2m_eq_0",
        "evidence": "1204T1_dt_stage12 (L2M=0): avoids spurious weight L2M tagging when baseline L2M is disabled",
    },
    "DEV_B30_ENABLE_AAE_CACHE": {
        "value": "1",
        "gate": "aae_or_warp_active",
        "evidence": "1204T1_dt_3in1: helps AAE/warp-heavy models reduce repeated AAE lookups",
    },
    "HBDK_ELTWISE_SPLIT_BY_PERF": {
        "value": "1",
        "gate": "large_graph_or_vae_exposed",
        "evidence": "1204T1_dt_3in1: splits large eltwise ops by perf model on >6k-op or VAE-heavy graphs",
    },
    "HBDK_CONV_HW_BALANCE_BROADCAST_SUMIN": {
        "value": "1",
        "gate": "conv_heavy",
        "evidence": "1204T1_dt_3in1: balances broadcast sumin across HW tiles on Conv-heavy stages",
    },
}

# ---------------------------------------------------------------------------
# Hard Forbidden Envs (backed by L2 negative_patterns; NEVER emitted by AKO presets)
# ---------------------------------------------------------------------------
HARD_FORBIDDEN_ENVS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "HBDK_COMPRESS_ENABLE": (
        ("1", "true", "on"),
        "L2 negative_pattern: activation/weight compression consistently regresses J6P latency",
    ),
    "DEV_B30_ENABLE_VPU_PREFETCH": (
        ("1", "true", "on"),
        "L2 negative_pattern (1204T1_dt_stage12): VPU prefetch inflates DDR/L1M contention",
    ),
    "DEV_B30_ENABLE_VPU_PRELOAD": (
        ("1", "true", "on"),
        "L2 negative_pattern (1204T1_dt_stage12): VPU preload stalls TAE/LDDR overlap",
    ),
    "DEV_B30_TRANS_AAE_SHARE_PORT": (
        ("0", "false", "off"),
        "L2 negative_pattern: disabling TRANS/AAE port sharing causes serialization regression",
    ),
}

# E1-only flags (non-bit-exact approximation; strictly blocked on E0 trunk)
E1_ONLY_ENV_KEYS: Dict[str, str] = {
    "HBDK_SOFTMAX_USE_FAST_EXP": "Non-bit-exact softmax approximation (E1 branch only)",
    "HBDK_ENABLE_F16_SOFTMAX_APPROX": "Non-bit-exact softmax approximation (E1 branch only)",
    "DEV_B30_SOFTMAX_F16_FAST": "Non-bit-exact softmax approximation (E1 branch only)",
}

# Named preset aliases supported by CLI `--compiler-presets`
PRESET_ALIASES: Tuple[str, ...] = ("none", "b1", "b1+b2", "b1+b2+b3", "auto")


def extract_model_signals(
    scan_doc: Optional[Mapping[str, Any]] = None,
    equiv_scan_doc: Optional[Mapping[str, Any]] = None,
    prof_summary: Optional[Mapping[str, Any]] = None,
    baseline_l2m_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract normalized static + dynamic model signals used to gate Tier B3 presets
    and micro-grid dimensions (`lg=28` unlock, spill-gated HPC, etc.)."""
    scan = scan_doc or {}
    eq = equiv_scan_doc or {}
    prof = prof_summary or {}

    live_ops = eq.get("live_op_counts") or scan.get("op_counts") or {}
    op_count = int(scan.get("op_count") or scan.get("total_ops") or sum(int(v) for v in live_ops.values()) or 0)

    # Warp count: check pre-convert hbir.grid_sample / hbir.warp AND post-convert b30vpu.warp if present
    warp_keys = ("hbir.grid_sample", "hbir.warp", "b30vpu.warp", "b30.warp")
    warp_count = sum(int(live_ops.get(k) or 0) for k in warp_keys)
    if warp_count == 0 and scan.get("warp_count") is not None:
        warp_count = int(scan.get("warp_count") or 0)
    warp_known = bool(live_ops) or (scan.get("warp_count") is not None)

    conv_count = int(
        live_ops.get("hbir.conv")
        or live_ops.get("b30.conv2d")
        or scan.get("conv_count")
        or sum(int(c.get("conv_count") or c.get("conv2d") or 0) for c in (scan.get("candidates") or []))
        or 0
    )

    c0 = prof.get("core0") or {}
    exposed_us = c0.get("exposed_us") or {}
    aae_total_us = float(c0.get("aae_total_us") or (c0.get("other_unit_busy_us") or {}).get("AAE") or 0.0)
    aae_skew_ratio = float(c0.get("aae_skew_ratio") or 0.0)
    vae_exposed_us = float(exposed_us.get("VAE") or 0.0)
    vpu_exposed_us = float(exposed_us.get("VPU") or 0.0)
    aae_exposed_us = float(exposed_us.get("AAE") or 0.0)
    unit_pct = c0.get("unit_pct") or {}
    vae_pct = float(unit_pct.get("VAE") or 0.0)

    return {
        "op_count": op_count,
        "warp_count": warp_count,
        "warp_known": warp_known,
        "conv_count": conv_count,
        "baseline_l2m_mb": baseline_l2m_mb,
        "aae_total_us": aae_total_us,
        "aae_skew_ratio": aae_skew_ratio,
        "aae_exposed_us": aae_exposed_us,
        "vae_exposed_us": vae_exposed_us,
        "vpu_exposed_us": vpu_exposed_us,
        "vae_pct": vae_pct,
    }


def evaluate_b3_conditional_envs(
    signals: Mapping[str, Any],
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Evaluate Tier B3 conditional flags against model/profiling signals.

    Returns:
      (enabled_env_dict, decision_log_list)
    """
    enabled: Dict[str, str] = {}
    decisions: List[Dict[str, Any]] = []

    l2m_mb = signals.get("baseline_l2m_mb")
    warp_known = bool(signals.get("warp_known"))
    warp_count = int(signals.get("warp_count") or 0)
    op_count = int(signals.get("op_count") or 0)
    conv_count = int(signals.get("conv_count") or 0)
    aae_active = (
        warp_count > 0
        or float(signals.get("aae_total_us") or 0.0) >= 200.0
        or float(signals.get("aae_skew_ratio") or 0.0) >= 1.5
    )
    vae_or_large = (
        op_count >= 6000
        or float(signals.get("vae_exposed_us") or 0.0) >= 300.0
        or float(signals.get("vae_pct") or 0.0) >= 25.0
    )

    gate_eval = {
        "warp_count_eq_0": (
            warp_known and warp_count == 0,
            f"warp_known={warp_known}, warp_count={warp_count}",
        ),
        "l2m_gt_0": (
            l2m_mb is not None and float(l2m_mb) > 0.0,
            f"baseline_l2m_mb={l2m_mb}",
        ),
        "l2m_eq_0": (
            l2m_mb is not None and float(l2m_mb) <= 0.0,
            f"baseline_l2m_mb={l2m_mb}",
        ),
        "aae_or_warp_active": (
            aae_active,
            f"warp_count={warp_count}, aae_total_us={signals.get('aae_total_us')}, aae_skew={signals.get('aae_skew_ratio')}",
        ),
        "large_graph_or_vae_exposed": (
            vae_or_large,
            f"op_count={op_count}, vae_exposed_us={signals.get('vae_exposed_us')}, vae_pct={signals.get('vae_pct')}",
        ),
        "conv_heavy": (
            conv_count >= 20,
            f"conv_count={conv_count}",
        ),
    }

    for env_key, spec in B3_CONDITIONAL_SPECS.items():
        gate_name = spec["gate"]
        passed, detail = gate_eval[gate_name]
        if passed:
            enabled[env_key] = str(spec["value"])
        decisions.append({
            "env": env_key,
            "value": str(spec["value"]),
            "gate": gate_name,
            "enabled": bool(passed),
            "detail": detail,
            "evidence": spec["evidence"],
        })

    return enabled, decisions


def validate_explicit_env(
    env_map: Mapping[str, Any],
    tier: str = "E0",
) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    """Validate an `explicit_env` mapping against hard-forbidden and tier-specific guardrails.

    Returns:
      (violations_list, sanitized_env_dict)
    """
    violations: List[Dict[str, str]] = []
    clean: Dict[str, str] = {}
    tier_u = str(tier or "E0").upper()

    for raw_k, raw_v in (env_map or {}).items():
        k = str(raw_k).strip()
        v = str(raw_v).strip()
        if not k:
            continue
        if k in HARD_FORBIDDEN_ENVS:
            bad_vals, reason = HARD_FORBIDDEN_ENVS[k]
            if v.lower() in bad_vals:
                violations.append({
                    "env": k,
                    "value": v,
                    "severity": "HARD_BLOCK",
                    "reason": reason,
                })
                continue
        if tier_u == "E0" and k in E1_ONLY_ENV_KEYS:
            violations.append({
                "env": k,
                "value": v,
                "severity": "TIER_BLOCK",
                "reason": E1_ONLY_ENV_KEYS[k],
            })
            continue
        clean[k] = v

    return violations, clean


def build_compiler_preset_envs(
    signals: Optional[Mapping[str, Any]] = None,
    preset_mode: str = "auto",
    tier: str = "E0",
) -> Dict[str, Any]:
    """Build B1 / B1+B2 / B1+B2+B3_gated preset dicts for candidate generation.

    Returns a dict with:
      - `b1`: B1_SAFE_CORE (validated)
      - `b1_b2`: B1 + B2_GRAPH_CLEANUP (validated)
      - `b1_b2_b3`: B1 + B2 + signal-gated B3 (validated)
      - `b3_decisions`: per-flag gating explanation list
      - `signals`: normalized input signals
    """
    sig = dict(signals or {})
    b3_env, b3_decisions = evaluate_b3_conditional_envs(sig)

    _, b1 = validate_explicit_env(B1_SAFE_CORE, tier=tier)
    _, b1_b2 = validate_explicit_env({**B1_SAFE_CORE, **B2_GRAPH_CLEANUP}, tier=tier)
    _, b1_b2_b3 = validate_explicit_env({**B1_SAFE_CORE, **B2_GRAPH_CLEANUP, **b3_env}, tier=tier)

    mode = str(preset_mode or "auto").strip().lower()
    if mode not in PRESET_ALIASES:
        raise ValueError(f"Unsupported compiler preset mode '{preset_mode}'; choose from {PRESET_ALIASES}")

    selected_full = (
        {}
        if mode == "none"
        else (b1 if mode == "b1" else (b1_b2 if mode == "b1+b2" else b1_b2_b3))
    )

    return {
        "mode": mode,
        "b1": b1,
        "b1_b2": b1_b2,
        "b1_b2_b3": b1_b2_b3,
        "selected_full": selected_full,
        "b3_enabled": b3_env,
        "b3_decisions": b3_decisions,
        "signals": sig,
    }


def scrub_and_apply_explicit_env(
    base_env: Mapping[str, str],
    explicit_env: Optional[Mapping[str, Any]] = None,
    *,
    tier: str = "E0",
    strict: bool = False,
) -> Tuple[Dict[str, str], List[str], List[Dict[str, str]]]:
    """Return a clean child-process env dict:
      1. Scrubs ambient `HBDK_*`, `DEV_B30_*`, `DEV_ENABLE_*`, `DEV_DISABLE_*`, `MAX_LAYER_GROUP_SIZE`
         from `base_env` so host shells never pollute compile determinism.
      2. Validates and injects whitelisted `explicit_env`.
    Returns `(child_env, scrubbed_keys, violations)`.
    """
    child_env: Dict[str, str] = {}
    scrubbed: List[str] = []
    for k, v in base_env.items():
        if k in SCRUB_ENV_EXACT or any(k.startswith(pfx) for pfx in SCRUB_ENV_PREFIXES):
            scrubbed.append(k)
            continue
        child_env[k] = v

    violations, clean = validate_explicit_env(explicit_env or {}, tier=tier)
    if strict and violations:
        desc = "; ".join(f"{v['env']}={v['value']} ({v['reason']})" for v in violations)
        raise ValueError(f"Blocked forbidden compiler explicit_env: {desc}")

    for k, v in clean.items():
        child_env[k] = v
    return child_env, sorted(scrubbed), violations
