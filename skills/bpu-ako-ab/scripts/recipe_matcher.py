#!/usr/bin/env python3
"""
recipe_matcher.py — Multi-Recipe Knowledge Base Auto-Router & Safe Seed Pruner
for `bpu-ako-ab`.

Implements:
  1. Hard Filters (must pass before scoring):
       - `march` exact match (e.g. `nash-p` vs `nash-starry-p`)
       - `tier`: `e0` by default; `e1` only when `allow_e1=True`
       - `acceptance_status == "ACCEPTED"` and `mock == False`
       - `backend == "qat_bc"` (when matching a QAT `.bc` model)
  2. 4-Tier Routing Funnel:
       - Tier 0 (`STRICT_REPRO`):   `input_bc_sha256` exact match (zero-agent replay)
       - Tier 1 (`RETRAIN_REPLAY`): `topology_fingerprint.topology_sha256` exact match
                                    (same-topology retrain zero-agent replay)
       - Tier 2 (`WARM_START_AKO`): composite structural similarity `score >= 0.60`
                                    (recipe-seeded AKO warm-start)
       - Tier 3 (`COLD_START_AKO`): no recipe reaches `0.60` (standard cold-start AKO)
  3. 4-Dimensional Composite Similarity Score (for Tier 2):
       score = 0.35 * mod_prefix_jaccard
             + 0.30 * op_3gram_cos
             + 0.25 * recipe_applicability
             + 0.10 * io_quant_sim
  4. Deterministic Tie-Breakers:
       Tier (0 > 1 > 2) -> `toolchain_digest` match -> `score` (> 0.03 margin)
       -> `net_gain_pct` -> `exported_at_utc` -> `(model_id, tier)`
  5. Safe Seed Recipe Pruner (`load_and_prune_seed_recipe`):
       - Loads a recipe directory / `recipe_resolved.json` / `<model>__<tier>.yaml`
       - Prunes HPC `regions` whose `mod_prefixes` do not match the target `.bc`
       - Prunes `shared_nhwc_producers` whose module paths do not match the target `.bc`
       - ALWAYS strips `max_l2m_size` / `max_l2m_mb` from `compile_opts` so baseline
         L2M quota is freshly locked from the new model's `ref_deploy.hbm`
       - ALWAYS enforces `forbid_post_convert_bc_edit=True`
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import compiler_presets as _presets  # noqa: E402
import kb_config as _kb_config  # noqa: E402
import toolchain_probe as _tp  # noqa: E402
import topology_fingerprint as tfp  # noqa: E402

WEIGHT_MOD_PREFIX_JACCARD = 0.35
WEIGHT_OP_3GRAM_COS = 0.30
WEIGHT_RECIPE_APPLICABILITY = 0.25
WEIGHT_IO_QUANT_SIM = 0.10
CROSS_FAMILY_MOD_JACCARD_CEIL = 0.05

WARM_START_THRESHOLD = 0.60
SCORE_TIE_MARGIN = 0.03

TIER_RANK_ORDER = {
    "STRICT_REPRO": 0,
    "RETRAIN_REPLAY": 1,
    "WARM_START_AKO": 2,
    "COLD_START_AKO": 3,
}

L2M_COMPILE_OPT_KEYS = frozenset({
    "max_l2m_size",
    "max_l2m_mb",
    "l2m_size",
    "l2m_mb",
    "core_num",
    "cores",
    "num_cores",
})
INACTIVE_RECIPE_STATUSES = frozenset({"superseded", "deprecated", "quarantined_test", "archived"})
MULTICORE_ENV_EXCLUSIONS = frozenset({
    "DEV_SPLITINFO_PATH",
    "HBDK_POST_SCG_SYNC_ELIDE",
    "HBDK_SYNC_POST_ELIDE_OPT",
    "HBDK_SCG_INTERNAL_OUTPUT_COMPOSE",
    "MAX_SYNC_LAYERS",
})


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _cosine_dict(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for k, va in a.items():
        fa = float(va or 0.0)
        na += fa * fa
        if k in b:
            dot += fa * float(b[k] or 0.0)
    for vb in b.values():
        fb = float(vb or 0.0)
        nb += fb * fb
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


def _jaccard_set(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return (inter / union) if union else 0.0


def mod_prefix_matches(prefix: str, raw_mods: Sequence[str], norm_mods: Optional[Set[str]] = None) -> Tuple[bool, str]:
    """Check whether an HPC `prefix` or `mod_contains` token hits any module path in the target `.bc`.

    Checks:
      1. Exact raw prefix match (`mod == prefix or mod.startswith(prefix + ".")`) -> `"exact"`
      2. Normalized prefix match (`layers.0` <-> `layers.*`) -> `"normalized"`
      3. Dotted segment containment (`"." + prefix in mod` or normalized equivalent, used by
         `shared_nhwc_producers` `mod_contains` rules like `head.feat_quant.1.activation_post_process`) -> `"contains"`
    Returns `(hit, match_kind)` where `match_kind` is `"exact" | "normalized" | "contains" | "none"`.
    """
    p = str(prefix or "").strip()
    if not p:
        return False, "none"
    p_dot = p + "."
    for m in raw_mods:
        if m == p or m.startswith(p_dot):
            return True, "exact"
    norm_p = tfp.normalize_mod_prefix(p)
    norm_p_dot = norm_p + "."
    norm_pool = norm_mods if norm_mods is not None else {tfp.normalize_mod_prefix(m) for m in raw_mods if m}
    for nm in norm_pool:
        if nm == norm_p or nm.startswith(norm_p_dot):
            return True, "normalized"
    # Dotted segment containment for `mod_contains` rules (requires '.' boundary on the left)
    dot_p = "." + p
    for m in raw_mods:
        if dot_p in m:
            return True, "contains"
    dot_norm_p = "." + norm_p
    for nm in norm_pool:
        if dot_norm_p in nm:
            return True, "contains"
    return False, "none"


def compute_io_quant_similarity(sig_a: Dict[str, Any], sig_b: Dict[str, Any]) -> float:
    """Compute IO rank/dtype, op-count scale, and qnt bitwidth histogram similarity."""
    # 1. Op-count scale ratio
    cnt_a = max(1, int(sig_a.get("op_count") or 0))
    cnt_b = max(1, int(sig_b.get("op_count") or 0))
    op_ratio = min(cnt_a, cnt_b) / max(cnt_a, cnt_b)

    # 2. IO rank multiset cosine
    io_a = sig_a.get("io_signature") or {}
    io_b = sig_b.get("io_signature") or {}
    rank_hist_a: Dict[str, int] = {}
    rank_hist_b: Dict[str, int] = {}
    for r in io_a.get("input_ranks") or []:
        rank_hist_a[f"in:{r}"] = rank_hist_a.get(f"in:{r}", 0) + 1
    for r in io_a.get("output_ranks") or []:
        rank_hist_a[f"out:{r}"] = rank_hist_a.get(f"out:{r}", 0) + 1
    for r in io_b.get("input_ranks") or []:
        rank_hist_b[f"in:{r}"] = rank_hist_b.get(f"in:{r}", 0) + 1
    for r in io_b.get("output_ranks") or []:
        rank_hist_b[f"out:{r}"] = rank_hist_b.get(f"out:{r}", 0) + 1
    io_rank_sim = _cosine_dict(rank_hist_a, rank_hist_b)

    # 3. Quantization bitwidth histogram cosine
    qnt_sim = _cosine_dict(sig_a.get("qnt_bits_hist") or {}, sig_b.get("qnt_bits_hist") or {})

    return (0.40 * op_ratio) + (0.30 * io_rank_sim) + (0.30 * qnt_sim)


def compute_recipe_applicability(
    kb_entry: Dict[str, Any],
    target_sig: Dict[str, Any],
    target_raw_mods: Sequence[str],
    target_norm_mods: Set[str],
) -> Tuple[float, Dict[str, Any]]:
    """Estimate static applicability of a KB recipe's optimizations on the target `.bc`."""
    checks: List[float] = []
    detail: Dict[str, Any] = {}

    # A. HPC region prefixes hit rate
    hpc_prefixes = [str(p) for p in (kb_entry.get("hpc_region_prefixes") or []) if str(p).strip()]
    if hpc_prefixes:
        hits = 0
        for pref in hpc_prefixes:
            ok, _ = mod_prefix_matches(pref, target_raw_mods, target_norm_mods)
            if ok:
                hits += 1
        hpc_rate = hits / len(hpc_prefixes)
        checks.append(hpc_rate)
        detail["hpc_prefix_hits"] = f"{hits}/{len(hpc_prefixes)}"

    # B. Shared NHWC producer rules hit rate
    nhwc_rules = [str(p) for p in (kb_entry.get("shared_nhwc_rules") or []) if str(p).strip()]
    if nhwc_rules:
        nh_hits = 0
        for rule in nhwc_rules:
            ok, _ = mod_prefix_matches(rule, target_raw_mods, target_norm_mods)
            if ok:
                nh_hits += 1
        nh_rate = nh_hits / len(nhwc_rules)
        checks.append(nh_rate)
        detail["shared_nhwc_hits"] = f"{nh_hits}/{len(nhwc_rules)}"

    # C. Equiv pass structural target signals
    eq_flags = kb_entry.get("equiv_active_passes") or {}
    t_sig = target_sig.get("equiv_signals") or {}
    eq_checks: List[float] = []
    if eq_flags.get("enable_sibling_fusion"):
        has_sib = (int(t_sig.get("conv1x1_count") or 0) >= 2) or (int(t_sig.get("linear_count") or 0) >= 2)
        eq_checks.append(1.0 if has_sib else 0.0)
    if eq_flags.get("enable_cse") or eq_flags.get("enable_redundancy_elim"):
        # CSE / Redundancy elim are broadly applicable on pre-convert QAT HBIR graphs
        has_ops = int(target_sig.get("op_count") or 0) > 0
        eq_checks.append(1.0 if has_ops else 0.0)
    if eq_flags.get("allow_e1_commute"):
        has_r2d = int(t_sig.get("resize2d_count") or 0) > 0 and int(t_sig.get("conv1x1_count") or 0) > 0
        eq_checks.append(1.0 if has_r2d else 0.0)
    if eq_flags.get("allow_e1_rmsnorm_fusion"):
        has_rms = int(t_sig.get("rsqrt_count") or 0) > 0
        eq_checks.append(1.0 if has_rms else 0.0)
    if eq_checks:
        eq_rate = sum(eq_checks) / len(eq_checks)
        checks.append(eq_rate)
        detail["equiv_signal_rate"] = round(eq_rate, 4)

    # D. Compile-option portability (`max_layer_group_size` / `enable_hpc`) is always portable
    if not checks:
        return 0.5, {"note": "compile_opts_only_or_no_metadata"}
    return sum(checks) / len(checks), detail


def _derive_bottleneck_profile(sig: Dict[str, Any]) -> Dict[str, float]:
    explicit_bp = sig.get("bottleneck_profile")
    if isinstance(explicit_bp, dict) and explicit_bp:
        return {str(k): float(v or 0.0) for k, v in explicit_bp.items()}
    eq = sig.get("equiv_signals") or {}
    op_cnt = float(max(int(sig.get("op_count") or 1), 1))
    qhist = sig.get("qnt_bits_hist") or {}
    q_tot = float(max(sum(int(v or 0) for v in qhist.values()), 1))
    i16_cnt = float(sum(int(v or 0) for k, v in qhist.items() if "16" in str(k)))
    grams = sig.get("op_3gram_top") or {}
    conv_g = sum(float(v) for k, v in grams.items() if "conv" in k)
    warp_g = sum(float(v) for k, v in grams.items() if "warp" in k or "resize" in k or "grid_sample" in k)
    g_tot = float(max(sum(float(v) for v in grams.values()), 1.0))
    return {
        "conv_ratio": round(max(float(eq.get("conv1x1_count") or 0) / op_cnt, conv_g / g_tot * 0.5), 4),
        "matmul_sdpa_ratio": round(float(eq.get("linear_count") or 0) / op_cnt, 4),
        "warp_ratio": round(max(float(eq.get("resize2d_count") or 0) / op_cnt, warp_g / g_tot * 0.5), 4),
        "i16_quant_ratio": round(i16_cnt / q_tot, 4),
        "norm_ratio": round(float(eq.get("rsqrt_count") or 0) / op_cnt, 4),
    }


def score_kb_entry(
    kb_entry: Dict[str, Any],
    target_bc_sha256: Optional[str],
    target_fp: Dict[str, Any],
    target_sig: Dict[str, Any],
    target_raw_mods: Sequence[str],
    target_norm_mods: Set[str],
    current_toolchain_digest: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute 4-tier route + 4-dim composite similarity (with cross-family bottleneck smoothing)."""
    entry_sig = kb_entry.get("signature") or {}
    entry_in_sha = kb_entry.get("input_bc_sha256")
    entry_topo_sha = kb_entry.get("topology_sha256") or entry_sig.get("topology_sha256")
    target_topo_sha = target_fp.get("topology_sha256")

    set_a = set(target_sig.get("norm_mod_prefixes") or [])
    set_b = set(entry_sig.get("norm_mod_prefixes") or [])
    mod_jaccard = _jaccard_set(set_a, set_b)
    op3_cos = _cosine_dict(target_sig.get("op_3gram_top") or {}, entry_sig.get("op_3gram_top") or {})
    bp_cos = _cosine_dict(_derive_bottleneck_profile(target_sig), _derive_bottleneck_profile(entry_sig))
    applicability, app_detail = compute_recipe_applicability(
        kb_entry=kb_entry,
        target_sig=target_sig,
        target_raw_mods=target_raw_mods,
        target_norm_mods=target_norm_mods,
    )
    io_q_sim = compute_io_quant_similarity(target_sig, entry_sig)

    # When PyTorch module prefixes belong to different codebases (`mod_jaccard <= 0.05`),
    # smooth the structural slot with micro-architectural `bottleneck_profile` cosine
    # so models with identical compute/memory bottlenecks can still warm-start.
    effective_struct_sim = (
        max(mod_jaccard, 0.85 * bp_cos)
        if (mod_jaccard <= CROSS_FAMILY_MOD_JACCARD_CEIL and op3_cos >= 0.35)
        else mod_jaccard
    )
    composite = (
        WEIGHT_MOD_PREFIX_JACCARD * effective_struct_sim
        + WEIGHT_OP_3GRAM_COS * op3_cos
        + WEIGHT_RECIPE_APPLICABILITY * applicability
        + WEIGHT_IO_QUANT_SIM * io_q_sim
    )

    if target_bc_sha256 and entry_in_sha and target_bc_sha256 == entry_in_sha:
        route = "STRICT_REPRO"
        composite = 1.0
    elif target_topo_sha and entry_topo_sha and target_topo_sha == entry_topo_sha:
        route = "RETRAIN_REPLAY"
        composite = 1.0
    elif composite >= WARM_START_THRESHOLD:
        route = "WARM_START_AKO"
    else:
        route = "COLD_START_AKO"

    tc_match = bool(
        current_toolchain_digest
        and kb_entry.get("toolchain_digest")
        and current_toolchain_digest == kb_entry.get("toolchain_digest")
    )
    # Prefer larger latency reduction (note: export_recipes records gain_pct = 100*(cand-base)/base,
    # which is negative for speedups like -7.13%, whereas positive values may appear if caller passes +7.13).
    # We normalize `speedup_pct = -gain_val` when gain_val < 0 else gain_val? No: keep sign-aware convention:
    # `speedup_pct = -gain_val` (because in export_recipes.py gain_pct < 0 means faster!).
    gain_pct = kb_entry.get("gain_pct")
    gain_val = float(gain_pct) if isinstance(gain_pct, (int, float)) else 0.0
    speedup_pct = -gain_val

    return {
        "model_id": kb_entry.get("model_id"),
        "tier": kb_entry.get("tier"),
        "route": route,
        "tier_rank": TIER_RANK_ORDER[route],
        "score": round(composite, 4),
        "breakdown": {
            "mod_prefix_jaccard": round(mod_jaccard, 4),
            "bottleneck_profile_cos": round(bp_cos, 4),
            "effective_struct_sim": round(effective_struct_sim, 4),
            "op_3gram_cos": round(op3_cos, 4),
            "recipe_applicability": round(applicability, 4),
            "io_quant_sim": round(io_q_sim, 4),
            "applicability_detail": app_detail,
        },
        "toolchain_match": tc_match,
        "toolchain_digest": kb_entry.get("toolchain_digest"),
        "gain_pct": gain_val,
        "speedup_pct": round(speedup_pct, 4),
        "exported_at_utc": kb_entry.get("exported_at_utc") or "",
        "yaml_path": kb_entry.get("yaml_path"),
        "script_path": kb_entry.get("script_path"),
        "asset_dir": kb_entry.get("asset_dir"),
        "march": kb_entry.get("march"),
        "acceptance_status": kb_entry.get("acceptance_status"),
    }


_MARCH_ALIASES: Dict[str, str] = {
    "j6p": "nash-p",
    "nash-p": "nash-p",
    "nash_p": "nash-p",
    "b30p": "nash-p",
    "b30pa": "nash-p",
    "bpu_march_bpu30p": "nash-p",
    "j6h": "nash-h",
    "nash-h": "nash-h",
    "nash_h": "nash-h",
    "b30h": "nash-h",
    "bpu_march_bpu30h": "nash-h",
    "j6m": "nash-m",
    "nash-m": "nash-m",
    "nash_m": "nash-m",
    "b30g2": "nash-m",
    "b30ga": "nash-m",
    "bpu_march_bpu30g2": "nash-m",
    "j6e": "nash-e",
    "nash-e": "nash-e",
    "nash_e": "nash-e",
    "b30g": "nash-e",
    "bpu_march_bpu30g": "nash-e",
    "s6p": "nash-starry-p",
    "starry-p": "nash-starry-p",
    "nash-starry-p": "nash-starry-p",
    "nash_starry_p": "nash-starry-p",
    "b30gua": "nash-starry-p",
    "bpu_march_bpu30gua": "nash-starry-p",
}

# B30PA sibling bins (`nash-p` 4-core <-> `nash-h` 3-core) share identical per-core
# micro-architecture, L1M (8 MiB), L2M (24 MiB) & DDR (204 GB/s) and may cross-seed
# as WARM_START_AKO (never STRICT_REPRO / RETRAIN_REPLAY).
_B30PA_SIBLING_MARCHES = frozenset({"nash-p", "nash-h"})


def _canon_march(raw: Optional[str]) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    return _MARCH_ALIASES.get(s, s)


def _is_cross_bin_b30pa_transfer(entry_march: str, target_march: str) -> bool:
    em = _canon_march(entry_march)
    tm = _canon_march(target_march)
    return bool(em and tm and em != tm and em in _B30PA_SIBLING_MARCHES and tm in _B30PA_SIBLING_MARCHES)


def _passes_hard_filters(
    entry: Dict[str, Any],
    march: str,
    allow_e1: bool,
    allow_mock: bool,
    current_toolchain_digest: Optional[str] = None,
    toolchain_available: bool = False,
) -> Tuple[bool, str]:
    if str(entry.get("backend") or "qat_bc") != "qat_bc":
        return False, f"backend={entry.get('backend')}!=qat_bc"
    entry_march = _canon_march(entry.get("march"))
    target_march = _canon_march(march)
    if target_march and entry_march and entry_march != target_march:
        if not (entry_march in _B30PA_SIBLING_MARCHES and target_march in _B30PA_SIBLING_MARCHES):
            return False, f"march={entry_march}!={target_march}"
    entry_tier = str(entry.get("tier") or "e0").lower()
    if entry_tier == "e1" and not allow_e1:
        return False, "tier=e1 excluded (pass --allow-e1 to enable)"
    if entry_tier == "e0_pfir" and toolchain_available and current_toolchain_digest:
        exp_tc = str(entry.get("toolchain_digest") or "").strip()
        if exp_tc and exp_tc != current_toolchain_digest:
            return False, "tier=e0_pfir excluded on drifted toolchain_digest (falling back to pure Pre-Convert e0)"
    if not allow_mock and bool(entry.get("mock", False)):
        return False, "mock=True excluded"
    lifecycle = str(entry.get("status") or "active").strip().lower()
    if lifecycle in INACTIVE_RECIPE_STATUSES:
        return False, f"status={lifecycle} excluded"
    status = str(entry.get("acceptance_status") or "")
    if status != "ACCEPTED":
        return False, f"acceptance_status={status}!=ACCEPTED"
    return True, "ok"


def _rank_candidates(scored: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply deterministic tie-breaking:
      1. Tier rank (STRICT_REPRO < RETRAIN_REPLAY < WARM_START_AKO < COLD_START_AKO)
      2. Exact march match before cross-bin B30PA sibling transfer (`nash-p` <-> `nash-h`)
      3. Toolchain digest match (True > False)
      4. Composite score (buckets of `SCORE_TIE_MARGIN` so close scores within 0.03
         defer to higher real-board `gain_pct`!)
      5. `gain_pct` descending
      6. `score` descending (exact tiebreaker inside same gain)
      7. `exported_at_utc` descending
      8. `(model_id, tier)` ascending
    """
    if not scored:
        return []

    # First sort by primary keys to form score-margin clusters within same (tier_rank, cross_bin, toolchain_match)
    def base_key(c: Dict[str, Any]) -> Tuple[Any, ...]:
        return (
            c["tier_rank"],
            1 if c.get("cross_bin_march_transfer") else 0,
            0 if c["toolchain_match"] else 1,
            -c["score"],
            -c.get("speedup_pct", -c["gain_pct"]),
            c["model_id"] or "",
            c["tier"] or "",
        )

    ordered = sorted(scored, key=base_key)

    # Apply the 0.03 score tie-margin rule inside each (tier_rank, cross_bin, toolchain_match) group:
    # any candidate within `SCORE_TIE_MARGIN` of the remaining top score competes on
    # (speedup_pct desc, score desc, exported_at_utc desc, model_id asc).
    result: List[Dict[str, Any]] = []
    idx = 0
    n = len(ordered)
    while idx < n:
        grp_key = (
            ordered[idx]["tier_rank"],
            bool(ordered[idx].get("cross_bin_march_transfer")),
            ordered[idx]["toolchain_match"],
        )
        j = idx + 1
        while j < n and (
            ordered[j]["tier_rank"],
            bool(ordered[j].get("cross_bin_march_transfer")),
            ordered[j]["toolchain_match"],
        ) == grp_key:
            j += 1
        pool = list(ordered[idx:j])
        while pool:
            top_score = max(c["score"] for c in pool)
            contenders = [c for c in pool if (top_score - c["score"]) <= SCORE_TIE_MARGIN]
            winner = max(
                contenders,
                key=lambda c: (
                    c.get("speedup_pct", -c["gain_pct"]),
                    c["score"],
                    c["exported_at_utc"],
                ),
            )
            tied = [
                c
                for c in contenders
                if (c.get("speedup_pct", -c["gain_pct"]), c["score"], c["exported_at_utc"])
                == (winner.get("speedup_pct", -winner["gain_pct"]), winner["score"], winner["exported_at_utc"])
            ]
            winner = sorted(tied, key=lambda c: (c["model_id"] or "", c["tier"] or ""))[0]
            result.append(winner)
            pool.remove(winner)
        idx = j

    return result


def match_bc_against_kb(
    bc_path: str,
    kb_path: Optional[str] = None,
    march: str = "nash-p",
    allow_e1: bool = False,
    allow_mock: bool = False,
    current_toolchain_digest: Optional[str] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Match a target QAT `.bc` against a multi-recipe KB (`index.json` or its directory).

    When `kb_path` is None or `"auto"`, resolves the active global KB via `kb_config.resolve_kb_path()`.
    """
    kb_abs, kb_source = _kb_config.resolve_kb_path(kb_path, require_exists=True)
    index_path = os.path.join(kb_abs, "index.json") if os.path.isdir(kb_abs) else kb_abs
    if not os.path.isfile(index_path):
        raise FileNotFoundError(f"Recipe KB index.json not found: {index_path}")
    kb_dir = os.path.dirname(index_path)

    index_doc = _read_json(index_path)
    recipes = list(index_doc.get("recipes") or [])

    bc_abs = os.path.abspath(os.path.expanduser(bc_path))
    bc_sha = _sha256_file(bc_abs)
    prof = tfp.extract_bc_profile(bc_abs)
    target_fp = prof["fingerprint"]
    target_sig = prof["signature"]
    target_raw_mods = prof["raw_mods"]
    target_norm_mods = {tfp.normalize_mod_prefix(m) for m in target_raw_mods if m}

    eff_tc_digest = current_toolchain_digest
    tc_avail = bool(current_toolchain_digest)
    if eff_tc_digest is None:
        tc_probe = _tp.probe_toolchain(include_pytorch=False)
        tc_avail = bool(tc_probe.get("hbdk4_available"))
        if tc_avail:
            eff_tc_digest = str(tc_probe.get("toolchain_digest") or "") or None

    scored: List[Dict[str, Any]] = []
    filtered_out: List[Dict[str, str]] = []
    for entry in recipes:
        ok, reason = _passes_hard_filters(
            entry,
            march=march,
            allow_e1=allow_e1,
            allow_mock=allow_mock,
            current_toolchain_digest=eff_tc_digest,
            toolchain_available=tc_avail,
        )
        if not ok:
            filtered_out.append({
                "model_id": str(entry.get("model_id") or ""),
                "tier": str(entry.get("tier") or ""),
                "reason": reason,
            })
            continue
        item = score_kb_entry(
            kb_entry=entry,
            target_bc_sha256=bc_sha,
            target_fp=target_fp,
            target_sig=target_sig,
            target_raw_mods=target_raw_mods,
            target_norm_mods=target_norm_mods,
            current_toolchain_digest=eff_tc_digest,
        )
        cross_bin = _is_cross_bin_b30pa_transfer(str(entry.get("march") or ""), march)
        item["cross_bin_march_transfer"] = cross_bin
        if cross_bin and item["route"] in ("STRICT_REPRO", "RETRAIN_REPLAY"):
            item["route"] = "WARM_START_AKO"
            item["tier_rank"] = TIER_RANK_ORDER["WARM_START_AKO"]
        # Attach resolved absolute paths for direct execution / warm-start seeding
        if item.get("script_path"):
            item["script_abs_path"] = os.path.join(kb_dir, str(item["script_path"]))
        if item.get("asset_dir"):
            item["resolved_json_abs_path"] = os.path.join(kb_dir, str(item["asset_dir"]), "recipe_resolved.json")
        scored.append(item)

    ranked = _rank_candidates(scored)
    best = ranked[0] if ranked else None
    decision = best["route"] if best else "COLD_START_AKO"
    recommended_action = _build_recommended_action(decision, best, bc_abs)

    return {
        "bc_path": bc_abs,
        "bc_sha256": bc_sha,
        "kb_index_path": index_path,
        "kb_dir": kb_dir,
        "kb_source": kb_source,
        "march": _canon_march(march) or march,
        "allow_e1": allow_e1,
        "warm_start_threshold": WARM_START_THRESHOLD,
        "decision": decision,
        "best_match": best if (best and decision != "COLD_START_AKO") else None,
        "top_candidates": ranked[: max(1, top_k)],
        "total_kb_recipes": len(recipes),
        "eligible_count": len(ranked),
        "filtered_out": filtered_out,
        "target_topology_sha256": target_fp.get("topology_sha256"),
        "target_op_count": target_fp.get("op_count"),
        "recommended_action": recommended_action,
    }


def _build_recommended_action(decision: str, best: Optional[Dict[str, Any]], bc_abs: str) -> str:
    if decision == "STRICT_REPRO" and best:
        return (
            f"Zero-Agent Strict Repro (1 compile, byte-exact SHA-256): "
            f"{best.get('script_abs_path') or best.get('script_path')} ./out/model.hbm"
        )
    if decision == "RETRAIN_REPLAY" and best:
        return (
            f"Zero-Agent Same-Topology Retrain Replay (1 compile, Gate G3.5 PASS): "
            f"MODEL_BC={bc_abs} {best.get('script_abs_path') or best.get('script_path')} ./out/model_retrain.hbm"
        )
    if decision == "WARM_START_AKO" and best:
        return (
            f"Recipe-Seeded AKO Warm-Start (score={best['score']}, seed={best['model_id']}__{best['tier']}): "
            f"init_workspace.py --backend qat_bc --qat-bc {bc_abs} --seed-recipe {best.get('resolved_json_abs_path')}"
        )
    return (
        f"Cold-Start AKO (no KB recipe reached score >= {WARM_START_THRESHOLD:.2f}): "
        f"init_workspace.py --backend qat_bc --qat-bc {bc_abs}"
    )


def resolve_recipe_json_path(seed_path: str) -> Tuple[str, str]:
    """Resolve `--seed-recipe` (accepting `recipe_resolved.json`, `<model>__<tier>.yaml`, or asset dir).

    Returns `(resolved_json_path, recipes_root_dir)`.
    """
    p = os.path.abspath(os.path.expanduser(seed_path))
    if os.path.isdir(p):
        cand = os.path.join(p, "recipe_resolved.json")
        if os.path.isfile(cand):
            # Typical layout: `<recipes_root>/assets/<model>__<tier>/recipe_resolved.json`
            recipes_root = os.path.dirname(os.path.dirname(p))
            return cand, recipes_root
        raise FileNotFoundError(f"No recipe_resolved.json found in directory: {p}")

    if p.endswith(".json") and os.path.isfile(p):
        parent = os.path.dirname(p)
        if os.path.basename(os.path.dirname(parent)) == "assets":
            return p, os.path.dirname(os.path.dirname(parent))
        return p, parent

    if p.endswith((".yaml", ".yml")) and os.path.isfile(p):
        recipes_root = os.path.dirname(p)
        stem = os.path.splitext(os.path.basename(p))[0]
        cand = os.path.join(recipes_root, "assets", stem, "recipe_resolved.json")
        if os.path.isfile(cand):
            return cand, recipes_root
        raise FileNotFoundError(
            f"YAML recipe {p} requires companion {cand} (exported by export_recipes.py)"
        )

    raise FileNotFoundError(f"Seed recipe path not found or unsupported format: {seed_path}")


def _extract_region_prefixes(region: Dict[str, Any]) -> List[str]:
    prefs: List[str] = []
    if isinstance(region.get("mod_prefixes"), list):
        prefs.extend(str(x) for x in region["mod_prefixes"] if str(x).strip())
    for k in ("prefix", "mod_prefix"):
        v = region.get(k)
        if isinstance(v, str) and v.strip() and v.strip() not in prefs:
            prefs.append(v.strip())
    return prefs


def _extract_nhwc_rule_mod(rule: Any) -> str:
    if isinstance(rule, str):
        return rule.strip()
    if isinstance(rule, dict):
        for k in ("mod_prefix", "prefix", "producer_mod", "mod_contains", "mod", "name"):
            v = rule.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def load_and_prune_seed_recipe(
    seed_recipe_path: str,
    target_bc_path: Optional[str] = None,
    allow_e1_seed: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load an exported AKO recipe and safely prune it for warm-starting a new `.bc`.

    Safety invariants enforced unconditionally:
      1. `forbid_post_convert_bc_edit=True` is forced on `qat_bc_recipe`.
      2. Baseline L2M quota keys (`max_l2m_size`, `max_l2m_mb`) are ALWAYS stripped
         from `compile_opts` so the new model's `ref_deploy.hbm` locks its own L2M.
      3. E1 flags (`allow_e1_*`) in `equiv_spec` are stripped unless `allow_e1_seed=True`
         so Phase-1 E0 trunk stays 100% pure E0.
      4. When `target_bc_path` is provided, HPC `regions` and `shared_nhwc_producers`
         whose module prefixes do not match any op in the target `.bc` are statically
         pruned before compilation begins.
    """
    resolved_json, recipes_root = resolve_recipe_json_path(seed_recipe_path)
    recipe_doc = _read_json(resolved_json)

    model_id = str(recipe_doc.get("model_id") or "unknown")
    tier = str(recipe_doc.get("tier") or "e0").lower()
    if tier == "e1" and not allow_e1_seed:
        raise ValueError(
            f"Seed recipe '{model_id}__e1' is tier=e1; pass --allow-e1-seed to explicitly allow E1 seeding."
        )

    pipeline = recipe_doc.get("pipeline") or {}
    stage1 = pipeline.get("stage1_equiv") or {}
    stage2 = pipeline.get("stage2_hpc_and_compile") or pipeline.get("stage2_hpc_compile") or {}

    def _load_asset_json(rel: Optional[str], default: Dict[str, Any]) -> Dict[str, Any]:
        if not rel:
            return copy.deepcopy(default)
        abs_p = rel if os.path.isabs(rel) else os.path.join(recipes_root, rel)
        if not os.path.isfile(abs_p):
            return copy.deepcopy(default)
        return _read_json(abs_p)

    raw_equiv = _load_asset_json(stage1.get("spec_file") or stage1.get("equiv_spec_file"), {})
    raw_hpc = _load_asset_json(
        stage2.get("recipe_file") or stage2.get("hpc_recipe_file"),
        {"backend": "qat_bc", "regions": []},
    )
    raw_opts = _load_asset_json(stage2.get("compile_opts_file"), {})

    # Optional bc_patch.py path
    bc_patch_rel = stage1.get("patch_py") or stage1.get("bc_patch_file")
    bc_patch_abs = None
    if bc_patch_rel:
        cand_patch = bc_patch_rel if os.path.isabs(bc_patch_rel) else os.path.join(recipes_root, bc_patch_rel)
        if os.path.isfile(cand_patch):
            bc_patch_abs = cand_patch

    # 1. Sanitize equiv_spec (protect E0 trunk purity unless --allow-e1-seed)
    pruned_equiv = copy.deepcopy(raw_equiv)
    stripped_e1_flags: List[str] = []
    if not allow_e1_seed:
        for k in (
            "allow_e1_commute",
            "allow_e1_rmsnorm_fusion",
            "allow_e1_mixed_out_fq",
            "allow_e1_linear_shaping",
        ):
            if pruned_equiv.get(k):
                stripped_e1_flags.append(k)
            if k in pruned_equiv:
                pruned_equiv[k] = False

    # 2. Sanitize compile_opts (ALWAYS strip L2M & core keys — never searched or transplanted;
    #    carry over portable schedule knobs AND toolchain-sanitized `explicit_env`!)
    pruned_opts = copy.deepcopy(raw_opts)
    stripped_l2m_keys: Dict[str, Any] = {}
    for k in sorted(L2M_COMPILE_OPT_KEYS):
        if k in pruned_opts:
            stripped_l2m_keys[k] = pruned_opts.pop(k)

    portable_opts_patch: Dict[str, Any] = {}
    for k in ("enable_hpc", "max_layer_group_size", "opt", "balance"):
        if k in pruned_opts and pruned_opts[k] is not None:
            portable_opts_patch[k] = pruned_opts[k]

    raw_explicit_env = pruned_opts.get("explicit_env")
    if isinstance(raw_explicit_env, dict) and raw_explicit_env:
        seed_tier = "E1" if allow_e1_seed else "E0"
        candidate_env = {
            str(ek): str(ev)
            for ek, ev in raw_explicit_env.items()
            if str(ek) not in MULTICORE_ENV_EXCLUSIONS and "L2M_SIZE" not in str(ek).upper()
        }
        viols, _ = _presets.validate_explicit_env(candidate_env, tier=seed_tier)
        bad_env_keys = {v["env"] for v in viols if v["severity"] in ("HARD_BLOCK", "TIER_BLOCK")}
        clean_seed_env = {k: v for k, v in candidate_env.items() if k not in bad_env_keys}
        pruned_opts["explicit_env"] = clean_seed_env
        if clean_seed_env:
            portable_opts_patch["explicit_env"] = dict(clean_seed_env)

    # 3. Statically prune HPC regions & shared_nhwc_producers against target .bc
    pruned_hpc = copy.deepcopy(raw_hpc)
    pruned_hpc["backend"] = "qat_bc"
    pruned_hpc["forbid_post_convert_bc_edit"] = True

    kept_regions: List[Dict[str, Any]] = []
    dropped_regions: List[Dict[str, Any]] = []
    kept_nhwc: List[Any] = []
    dropped_nhwc: List[Dict[str, Any]] = []
    target_topo_sha: Optional[str] = None
    topology_exact_match = False

    if target_bc_path and os.path.isfile(target_bc_path):
        prof = tfp.extract_bc_profile(target_bc_path)
        target_raw_mods = prof["raw_mods"]
        target_norm_mods = {tfp.normalize_mod_prefix(m) for m in target_raw_mods if m}
        target_topo_sha = prof["fingerprint"].get("topology_sha256")
        seed_fp = (recipe_doc.get("contract") or {}).get("topology_fingerprint") or {}
        topology_exact_match = bool(
            target_topo_sha and seed_fp.get("topology_sha256") and target_topo_sha == seed_fp.get("topology_sha256")
        )

        for reg in (raw_hpc.get("regions") or []):
            prefs = _extract_region_prefixes(reg)
            if not prefs:
                dropped_regions.append({"region": reg.get("name"), "reason": "no_mod_prefixes"})
                continue
            matched_prefs: List[str] = []
            match_kinds: List[str] = []
            for pref in prefs:
                hit, kind = mod_prefix_matches(pref, target_raw_mods, target_norm_mods)
                if hit:
                    matched_prefs.append(pref)
                    match_kinds.append(kind)
            if matched_prefs:
                reg_copy = copy.deepcopy(reg)
                reg_copy["mod_prefixes"] = matched_prefs
                if "prefix" in reg_copy:
                    reg_copy["prefix"] = matched_prefs[0]
                reg_copy["_seed_match_kind"] = "exact" if all(k == "exact" for k in match_kinds) else "normalized"
                kept_regions.append(reg_copy)
            else:
                dropped_regions.append({
                    "region": reg.get("name") or prefs[0],
                    "mod_prefixes": prefs,
                    "reason": "no_matching_mod_in_target_bc",
                })

        for rule in (raw_hpc.get("shared_nhwc_producers") or []):
            rule_mod = _extract_nhwc_rule_mod(rule)
            if not rule_mod:
                kept_nhwc.append(copy.deepcopy(rule))
                continue
            hit, kind = mod_prefix_matches(rule_mod, target_raw_mods, target_norm_mods)
            if hit:
                kept_nhwc.append(copy.deepcopy(rule))
            else:
                dropped_nhwc.append({"rule": rule, "reason": "no_matching_mod_in_target_bc"})

        pruned_hpc["regions"] = kept_regions
        pruned_hpc["shared_nhwc_producers"] = kept_nhwc
    else:
        kept_regions = copy.deepcopy(raw_hpc.get("regions") or [])
        kept_nhwc = copy.deepcopy(raw_hpc.get("shared_nhwc_producers") or [])

    seed_bundle = {
        "schema_version": "bpu-ako-seed-recipe/v1",
        "source_model_id": model_id,
        "source_tier": tier,
        "source_recipe_json": resolved_json,
        "source_gain_pct": (recipe_doc.get("acceptance") or {}).get("net_gain_pct"),
        "source_march": (recipe_doc.get("contract") or {}).get("march"),
        "source_toolchain_digest": (recipe_doc.get("toolchain") or {}).get("toolchain_digest"),
        "target_bc_path": os.path.abspath(target_bc_path) if target_bc_path else None,
        "target_topology_sha256": target_topo_sha,
        "topology_exact_match": topology_exact_match,
        "equiv_spec": pruned_equiv,
        "bc_patch_source": bc_patch_abs,
        "hpc_recipe": pruned_hpc,
        "compile_opts_sanitized": pruned_opts,
        "compile_opts_patch": portable_opts_patch,
        "l2m_relock_enforced": True,
    }

    diff_report = {
        "source_model_id": model_id,
        "source_tier": tier,
        "topology_exact_match": topology_exact_match,
        "l2m_relock_enforced": True,
        "stripped_l2m_keys": stripped_l2m_keys,
        "stripped_e1_flags": stripped_e1_flags,
        "stripped_stage3_post_fold": bool((pipeline.get("stage3_post_fold") or {}).get("enabled")),
        "regions_total": len(raw_hpc.get("regions") or []),
        "regions_kept": len(kept_regions),
        "regions_dropped": dropped_regions,
        "shared_nhwc_total": len(raw_hpc.get("shared_nhwc_producers") or []),
        "shared_nhwc_kept": len(kept_nhwc),
        "shared_nhwc_dropped": dropped_nhwc,
        "portable_compile_opts_patch": portable_opts_patch,
    }
    return seed_bundle, diff_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Match a QAT .bc against a multi-recipe AKO knowledge base.")
    ap.add_argument("--bc", required=True, help="Target pre-convert QAT .bc path")
    ap.add_argument("--kb", default=None, help="Path to recipes KB directory or index.json (default: auto-resolved global KB)")
    ap.add_argument("--march", default="nash-p", help="Target BPU march (default: nash-p)")
    ap.add_argument("--allow-e1", action="store_true", default=False, help="Include E1 recipes in matching")
    ap.add_argument("--allow-mock", action="store_true", default=False, help="Include mock recipes (offline tests only)")
    ap.add_argument("--toolchain-digest", default=None, help="Optional current toolchain_digest for tie-breaking")
    ap.add_argument("--top-k", type=int, default=5, help="Number of top candidates to report")
    ap.add_argument("--out-json", default=None, help="Optional output JSON report path")
    args = ap.parse_args(argv)

    res = match_bc_against_kb(
        bc_path=args.bc,
        kb_path=args.kb,
        march=args.march,
        allow_e1=args.allow_e1,
        allow_mock=args.allow_mock,
        current_toolchain_digest=args.toolchain_digest,
        top_k=args.top_k,
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
