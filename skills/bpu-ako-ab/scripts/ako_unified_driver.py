#!/usr/bin/env python3
"""Unified AKO Orchestrator bridging `bpu-ako-ab`, decoupled `bpu-qat-bc-equiv-opt` (`BC_EQUIV`),
decoupled `bpu-qat-bc-hpc-opt` (`BC_HPC`), and `bpu-hwperf-analyzer`.

Subcommands:
  1. `plan-qat-bc`:
       Reads an AKO `qat_bc` workspace (`plan.json`, `shared/qat_source/model_qat.bc`, baseline
       `perf.json` + optional `occ.json` from `bpu-hwperf-analyzer`), runs BOTH:
         - `bpu-qat-bc-equiv-opt` (`scan`: pre-convert E-CSE / E-REDUND / E-FUSE / E-COMMUTE)
         - `bpu-qat-bc-hpc-opt` (`scan`: Regime 1-4 L1M/L2M HpcContext candidates)
       and emits a strict single-variable-per-iteration queue in `state/qat_bc_candidates.json`.
  2. `apply-step`:
       Writes candidate step `K` from `state/qat_bc_candidates.json` into decoupled
       `solution/qat_bc_equiv_spec.json`, `solution/qat_bc_recipe.json`,
       `solution/compile_opts.json`, and `solution/solution_meta.json` (never touching
       read-only `shared/` or `scripts/bench.sh`, and keeping `forbid_post_convert_bc_edit=True`).
  3. `report`:
       Locates the baseline and best/final build directories in the AKO workspace and invokes
       `bpu-hwperf-analyzer/scripts/run_hwperf_analyzer.py` to produce ONE zero-dependency
       All-in-One multi-variant comparison HTML (plus optional OE-bucket + hviz URL).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import compiler_presets as _compiler_presets  # noqa: E402
import kb_config as _kb_config  # noqa: E402
import l2_kb_advisor as _l2_advisor  # noqa: E402
import recipe_matcher as _recipe_matcher  # noqa: E402
import toolchain_probe as _toolchain_probe  # noqa: E402


def _should_gate_hpc(
    scan_doc: Dict[str, Any],
    occ_doc: Optional[Dict[str, Any]] = None,
    force_hpc: bool = False,
    no_hpc: bool = False,
) -> Tuple[bool, str]:
    """Spill-gated HpcContext decision (AKO v3.4):
      - `--no-hpc` disables c-layer manual HpcContext; `--force-hpc` enables it unconditionally.
      - Default: skip manual HpcContext on REGIME_2/REGIME_4 or when `occ.json` proves low spill
        (`< 1.0 MiB` activation DDR store) AND no explicit high-spill candidate exists.
      - When `occ_doc` is absent (offline / scan-only), honor REGIME_1 scan candidates directly.
    """
    if no_hpc:
        return False, "disabled via --no-hpc"
    regime_raw = str(scan_doc.get("regime") or scan_doc.get("recommended_regime") or "REGIME_1").upper()
    if not force_hpc and (any(tok in regime_raw for tok in ("REGIME_2", "REGIME_4")) or regime_raw in ("2", "4")):
        return False, f"skipped for {regime_raw}"
    if force_hpc:
        return True, "forced via --force-hpc"
    if occ_doc:
        occ_sum = occ_doc.get("summary") or {}
        occ_segs = occ_doc.get("segments") or []
        total_spill_mb = float(
            occ_sum.get("ddr_st_act_mb", occ_sum.get("ddr_act_store_mb", 0.0)) or 0.0
        )
        seg_spill_mb = sum(
            float(s.get("ddr_st_act_mb", s.get("ddr_act_store_mb", 0.0)) or 0.0)
            for s in occ_segs
        )
        eff_spill = max(total_spill_mb, seg_spill_mb)
        l1m_peak = occ_sum.get("l1m_peak_mb")
        if eff_spill < 1.0 and (l1m_peak is None or float(l1m_peak) >= 5.5):
            return False, f"low activation spill ({eff_spill:.2f} MiB < 1.0 MiB) & healthy L1M peak ({l1m_peak} MiB)"
        return True, f"spill-gated enabled (spill={eff_spill:.2f} MiB, l1m_peak={l1m_peak})"
    return True, f"REGIME_1 scan candidates ({regime_raw})"


def build_aidi_microgrid_wave(
    *,
    base_equiv_spec: Dict[str, Any],
    base_recipe: Dict[str, Any],
    preset_bundle: Dict[str, Any],
    signals: Dict[str, Any],
    sweep_lgs: Tuple[int, ...] = (60,),
    sweep_balances: Tuple[int, ...] = (100, 90),
    baseline_l2m_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate Wave A parallel micro-grid manifest for AIDI CPU cluster dispatch (AKO v3.4).

    Core 6-arm Wave A:
      {B1, B1+B2+B3_gated} x {lg in (60, 36)} x {balance in (100, 90)} (compact curated 6 arms)
      + optional `lg=28` arm when `op_count >= 10000` (e.g. 3in1 super-graphs).
    """
    b1 = preset_bundle["b1"]
    b_full = preset_bundle["selected_full"] or preset_bundle["b1_b2_b3"]
    op_count = int(signals.get("op_count") or 0)

    primary_lg = sweep_lgs[0] if sweep_lgs else 60
    alt_lg = 36 if primary_lg != 36 else 60
    b_hi = sweep_balances[0] if sweep_balances else 100
    b_lo = next((b for b in sweep_balances if b != b_hi), 90)
    # Respect low-balance L1M saturation guard on L2M=0
    if baseline_l2m_mb is not None and baseline_l2m_mb <= 0.0 and b_lo < 80:
        b_lo = 90

    raw_arms = [
        ("waveA_b1_lg60_bal100", "B1", primary_lg, b_hi, b1),
        ("waveA_full_lg60_bal100", "B1+B2+B3_gated", primary_lg, b_hi, b_full),
        ("waveA_full_lg60_bal90", "B1+B2+B3_gated", primary_lg, b_lo, b_full),
        ("waveA_b1_lg36_bal100", "B1", alt_lg, b_hi, b1),
        ("waveA_full_lg36_bal100", "B1+B2+B3_gated", alt_lg, b_hi, b_full),
        ("waveA_full_lg36_bal90", "B1+B2+B3_gated", alt_lg, b_lo, b_full),
    ]
    if op_count >= 10000:
        raw_arms.append(("waveA_full_lg28_bal90", "B1+B2+B3_gated", 28, b_lo, b_full))

    arms: List[Dict[str, Any]] = []
    for idx, (aname, ptag, lg_v, bal_v, env_d) in enumerate(raw_arms, 1):
        arms.append({
            "arm_id": f"A{idx:02d}",
            "name": aname,
            "preset_tag": ptag,
            "tier": "E0",
            "compile_opts_patch": {
                "max_layer_group_size": int(lg_v),
                "balance": int(bal_v),
                "explicit_env": copy.deepcopy(env_d),
            },
            "equiv_spec": copy.deepcopy(base_equiv_spec),
            "recipe": copy.deepcopy(base_recipe),
        })

    return {
        "schema_version": "ako-aidi-microgrid-wave-v1",
        "wave": "A",
        "op_count": op_count,
        "baseline_l2m_mb": baseline_l2m_mb,
        "total_arms": len(arms),
        "wave_b_trigger": "Run `ako_unified_driver.py plan-balance-refine` if bal=90 beats bal=100 by > 2*noise_us",
        "arms": arms,
    }


def generate_balance_refine_steps(
    *,
    base_equiv_spec: Dict[str, Any],
    base_recipe: Dict[str, Any],
    base_compile_opts: Dict[str, Any],
    bal100_us: float,
    bal90_us: float,
    noise_us: float,
    refine_points: Tuple[int, ...] = (85, 88, 91, 92),
    baseline_l2m_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Wave B local balance refinement around the 90 plateau (`{85, 88, 91, 92}`), triggered
    ONLY when `bal=90` beats `bal=100` by `> 2 * noise_us` (probing the `91 -> 92` VPU cliff)."""
    gain_us = float(bal100_us) - float(bal90_us)
    threshold_us = 2.0 * max(0.0, float(noise_us))
    triggered = gain_us > threshold_us
    steps: List[Dict[str, Any]] = []

    if triggered:
        base_env = copy.deepcopy(base_compile_opts.get("explicit_env") or {})
        base_lg = base_compile_opts.get("max_layer_group_size")
        for b_pt in refine_points:
            if baseline_l2m_mb is not None and baseline_l2m_mb <= 0.0 and int(b_pt) < 80:
                continue
            patch: Dict[str, Any] = {"balance": int(b_pt)}
            if base_lg is not None:
                patch["max_layer_group_size"] = int(base_lg)
            if base_env:
                patch["explicit_env"] = copy.deepcopy(base_env)
            steps.append({
                "step_id": len(steps) + 1,
                "tier": "E0",
                "name": f"waveB_balance_refine_{int(b_pt)}",
                "layer": "b",
                "path_kind": "compile-knobs",
                "opp_id": "O-R1-BAL",
                "levels": ["B"],
                "target_metric": "span_us",
                "hypothesis": (
                    f"[Wave B Balance Refine] Probe balance={int(b_pt)} around golden plateau [88..91] "
                    f"(bal=90 won by -{gain_us:.1f}us > 2*noise={threshold_us:.1f}us; guards 91->92 VPU cliff)"
                ),
                "equiv_spec": copy.deepcopy(base_equiv_spec),
                "recipe": copy.deepcopy(base_recipe),
                "compile_opts_patch": patch,
            })

    return {
        "schema_version": "ako-balance-refine-v1",
        "wave": "B",
        "triggered": triggered,
        "bal100_us": float(bal100_us),
        "bal90_us": float(bal90_us),
        "gain_us": round(gain_us, 3),
        "noise_us": float(noise_us),
        "threshold_us": round(threshold_us, 3),
        "reason": (
            f"TRIGGERED: bal=90 beat bal=100 by {gain_us:.1f} us (> 2*noise {threshold_us:.1f} us)"
            if triggered
            else f"SKIPPED: gain {gain_us:.1f} us <= 2*noise {threshold_us:.1f} us"
        ),
        "steps": steps,
    }


def _parse_build_from_result(result_txt: str) -> Optional[str]:
    with open(result_txt, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("BENCH "):
                m = re.search(r"\bbuild=(\S+)", line)
                if m and m.group(1) != "none":
                    return m.group(1)
    return None


def _infer_baseline_l2m_mb(scan_doc: Dict[str, Any], base_compile_opts: Dict[str, Any]) -> Optional[float]:
    if base_compile_opts.get("max_l2m_mb") is not None:
        return float(base_compile_opts["max_l2m_mb"])
    if base_compile_opts.get("max_l2m_size") is not None:
        return float(base_compile_opts["max_l2m_size"]) / (1024.0 * 1024.0)
    ref_info = scan_doc.get("ref_hbm_info") or scan_doc.get("ref_hbm") or {}
    if isinstance(ref_info, dict) and ref_info.get("l2m_mib") is not None:
        return float(ref_info["l2m_mib"])
    return None


def _clean_seed_region(reg: Dict[str, Any], baseline_l2m_mb: Optional[float]) -> Dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in reg.items() if not str(k).startswith("_")}
    if baseline_l2m_mb is not None and baseline_l2m_mb <= 0.0:
        out["memory"] = "L1M"
        out["memory_space"] = "L1M"
    return out


def _sanitize_seed_compile_opts_patch(
    raw_patch: Dict[str, Any],
    base_compile_opts: Dict[str, Any],
    allow_l2m_search: bool,
) -> Dict[str, Any]:
    patch: Dict[str, Any] = {}
    for k, v in (raw_patch or {}).items():
        if not allow_l2m_search and k in ("max_l2m_size", "max_l2m_mb"):
            continue
        if base_compile_opts.get(k) != v:
            patch[k] = v
    return patch


def _first_existing_path(*candidates: Optional[str]) -> Optional[str]:
    """Return the first non-empty candidate path that actually exists as a regular file."""
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def _plan_core_num(plan_doc: Optional[Dict[str, Any]]) -> int:
    if not isinstance(plan_doc, dict):
        return 1
    cores = plan_doc.get("cores")
    if isinstance(cores, (list, tuple)) and cores:
        return max(1, len(cores))
    if plan_doc.get("core_num") is not None:
        return max(1, int(plan_doc["core_num"]))
    return 1


def generate_candidates_from_scan(
    scan_doc: Dict[str, Any],
    base_compile_opts: Dict[str, Any],
    whole_chip_l2m_mb: float = 24.0,
    allow_e1: bool = False,
    equiv_scan_doc: Optional[Dict[str, Any]] = None,
    allow_l2m_search: bool = False,
    sweep_lgs: Tuple[int, ...] = (60,),
    seed_recipe_doc: Optional[Dict[str, Any]] = None,
    *,
    sweep_balances: Tuple[int, ...] = (100, 90),
    compiler_presets: str = "auto",
    compile_mode: str = "local",
    prof_summary: Optional[Dict[str, Any]] = None,
    occ_doc: Optional[Dict[str, Any]] = None,
    force_hpc: bool = False,
    no_hpc: bool = False,
    l2_advice: Optional[Dict[str, Any]] = None,
    chip: Optional[str] = None,
    core_num: int = 1,
) -> List[Dict[str, Any]]:
    """Translate decoupled `bpu-qat-bc-equiv-opt` + `bpu-qat-bc-hpc-opt` scan reports into
    strict single-variable AKO v3.4 iteration steps:

        **d (`BC_EQUIV` incl. built-in BEV/DiT patterns)
         → b (Compiler Presets B1 / B1+B2+B3_gated + `lg x balance` micro-grid)
         → c (Spill-Gated `HpcContext`, top 2 non-BARRIER regions)**

    Default search-space policy:
      1. L2M search is DISABLED by default (`allow_l2m_search=False`); `max_l2m_size` / `max_l2m_mb`
         stays strictly identical to the baseline model (`compile_opts.json` / `ref_deploy.hbm`).
      2. Compiler presets (`B1` safe core, `B1+B2+B3_gated`) and compact `lg x balance`
         micro-grid run BEFORE manual `HpcContext` (`d -> b -> c`), backed by empirical
         attribution across all 12 accepted Layer-1 recipes.
      3. When `l2_advice` is supplied, hard-forbidden / conditional-sign-flip steps are filtered
         via Layer-2 guardrails (`filter_steps_with_l2_guards`).
    """
    candidates_raw = (
        scan_doc.get("candidates")
        or scan_doc.get("top_candidates")
        or scan_doc.get("top_modules")
        or []
    )
    baseline_l2m_mb = 0.0 if float(whole_chip_l2m_mb) <= 0.0 else _infer_baseline_l2m_mb(scan_doc, base_compile_opts)
    signals = _compiler_presets.extract_model_signals(
        scan_doc=scan_doc,
        equiv_scan_doc=equiv_scan_doc,
        prof_summary=prof_summary,
        baseline_l2m_mb=baseline_l2m_mb,
        core_num=max(1, int(core_num)),
    )
    preset_bundle = _compiler_presets.build_compiler_preset_envs(
        signals=signals,
        preset_mode=compiler_presets,
        tier="E0",
        chip=chip,
    )

    steps: List[Dict[str, Any]] = []
    cur_equiv: Dict[str, Any] = {
        "enable_bc_patch": False,
        "enable_redundancy_elim": True,
        "enable_cse": True,
        "enable_sibling_fusion": False,
        "enable_homog_separable_1d": False,
        "enable_f16_sat_clip_bypass": False,
        "enable_layernorm_pre_transpose": False,
        "enable_concat_flatten": False,
        "enable_zero_keepalive_reassoc": False,
        "enable_warp_batch_fusion": False,
        "enable_f16_mul_roundtrip_elim": False,
        "fuse_conv": True,
        "fuse_linear": True,
        "protect_attention_qkv": True,
        "max_conv_out_channels": 512,
        "max_linear_out_channels": 18432,
        "allow_e1_commute": False,
        "allow_e1_rmsnorm_fusion": False,
        "allow_e1_mixed_out_fq": False,
        "allow_e1_linear_shaping": False,
        "replace_index_type": True,
        "cse_exclude_ops": [],
        "cse_exclude_mod_substrings": [],
    }
    cur_recipe: Dict[str, Any] = {
        "backend": "qat_bc",
        "forbid_post_convert_bc_edit": True,
        "replace_index_type": True,
        "shared_nhwc_producers": [],
        "regions": [],
        "skip_regions": [],
    }

    seeded_region_prefixes: set = set()
    seeded_lgs: set = set()
    seed_covered_cse_redund = False
    seed_covered_sibling_fuse = False
    seed_covered_qkv_fuse = False
    seed_covered_bev = False
    seed_covered_warp_batch = False
    seed_covered_env = False

    if seed_recipe_doc:
        src_model = str(seed_recipe_doc.get("source_model_id") or "seed")
        src_tier = str(seed_recipe_doc.get("source_tier") or "e0")
        src_gain = seed_recipe_doc.get("source_gain_pct")
        gain_tag = f", source gain={src_gain}%" if src_gain is not None else ""

        seed_eq = copy.deepcopy(cur_equiv)
        seed_eq.update(copy.deepcopy(seed_recipe_doc.get("equiv_spec") or {}))
        if not allow_e1:
            seed_eq["allow_e1_commute"] = False
            seed_eq["allow_e1_rmsnorm_fusion"] = False
            seed_eq["allow_e1_mixed_out_fq"] = False
            seed_eq["allow_e1_linear_shaping"] = False

        raw_seed_hpc = copy.deepcopy(seed_recipe_doc.get("hpc_recipe") or {})
        seed_regions = [
            _clean_seed_region(r, baseline_l2m_mb)
            for r in (raw_seed_hpc.get("regions") or [])
        ]
        seed_hpc: Dict[str, Any] = {
            "backend": "qat_bc",
            "forbid_post_convert_bc_edit": True,
            "replace_index_type": bool(raw_seed_hpc.get("replace_index_type", True)),
            "shared_nhwc_producers": copy.deepcopy(raw_seed_hpc.get("shared_nhwc_producers") or []),
            "regions": seed_regions,
            "skip_regions": copy.deepcopy(raw_seed_hpc.get("skip_regions") or []),
        }
        for reg in seed_regions:
            for p in _recipe_matcher._extract_region_prefixes(reg):
                seeded_region_prefixes.add(p)

        seed_opts_patch = _sanitize_seed_compile_opts_patch(
            seed_recipe_doc.get("compile_opts_patch") or {},
            base_compile_opts=base_compile_opts,
            allow_l2m_search=allow_l2m_search,
        )
        if "max_layer_group_size" in seed_opts_patch:
            seeded_lgs.add(int(seed_opts_patch["max_layer_group_size"]))
        if seed_opts_patch.get("explicit_env"):
            seed_covered_env = True

        seed_levels: List[str] = []
        if any(seed_eq.get(k) for k in ("enable_bc_patch", "enable_redundancy_elim", "enable_cse", "enable_sibling_fusion")):
            seed_levels.append("BC_EQUIV")
        if seed_regions or seed_hpc["shared_nhwc_producers"]:
            seed_levels.append("BC_HPC")
        if seed_opts_patch:
            seed_levels.append("B")
        if not seed_levels:
            seed_levels = ["BC_EQUIV"]

        seed_step: Dict[str, Any] = {
            "step_id": len(steps) + 1,
            "name": f"seed_replay_{src_model}_{src_tier}",
            "layer": "d+b+c",
            "path_kind": "seed-warm-start",
            "opp_id": "O-R1-00",
            "levels": seed_levels,
            "target_metric": "span_us",
            "hypothesis": (
                f"[Warm-Start Seed Replay] Apply pruned seed recipe '{src_model}__{src_tier}' "
                f"({len(seed_regions)} matched HPC regions, baseline L2M freshly locked{gain_tag})"
            ),
            "equiv_spec": copy.deepcopy(seed_eq),
            "recipe": copy.deepcopy(seed_hpc),
            "compile_opts_patch": copy.deepcopy(seed_opts_patch),
            "seed_origin": f"{src_model}__{src_tier}",
        }
        if seed_recipe_doc.get("bc_patch_source") and seed_eq.get("enable_bc_patch"):
            seed_step["bc_patch_source"] = seed_recipe_doc["bc_patch_source"]
        steps.append(seed_step)

        has_eq_axis = "BC_EQUIV" in seed_levels
        has_hpc_axis = "BC_HPC" in seed_levels
        has_b_axis = "B" in seed_levels
        if has_eq_axis and (has_hpc_axis or has_b_axis):
            empty_hpc = copy.deepcopy(cur_recipe)
            eq_only_step: Dict[str, Any] = {
                "step_id": len(steps) + 1,
                "name": f"seed_decomp_equiv_only_{src_model}",
                "layer": "d",
                "path_kind": "ir-only",
                "opp_id": "O-R1-00",
                "levels": ["BC_EQUIV"],
                "target_metric": "span_us",
                "hypothesis": f"[Warm-Start Decomposition] Isolate seed '{src_model}__{src_tier}' BC_EQUIV passes only (baseline compile_opts & no HPC)",
                "equiv_spec": copy.deepcopy(seed_eq),
                "recipe": empty_hpc,
                "compile_opts_patch": {},
                "seed_origin": f"{src_model}__{src_tier}",
            }
            if seed_recipe_doc.get("bc_patch_source") and seed_eq.get("enable_bc_patch"):
                eq_only_step["bc_patch_source"] = seed_recipe_doc["bc_patch_source"]
            steps.append(eq_only_step)

        if has_hpc_axis and has_b_axis:
            hpc_only_step: Dict[str, Any] = {
                "step_id": len(steps) + 1,
                "name": f"seed_decomp_equiv_hpc_{src_model}",
                "layer": "c",
                "path_kind": "ir-only",
                "opp_id": "O-R1-00",
                "levels": ["BC_EQUIV", "BC_HPC"] if has_eq_axis else ["BC_HPC"],
                "target_metric": "st_mb",
                "hypothesis": f"[Warm-Start Decomposition] Isolate seed '{src_model}__{src_tier}' matched HPC regions without compile_opts patch",
                "equiv_spec": copy.deepcopy(seed_eq),
                "recipe": copy.deepcopy(seed_hpc),
                "compile_opts_patch": {},
                "seed_origin": f"{src_model}__{src_tier}",
            }
            if seed_recipe_doc.get("bc_patch_source") and seed_eq.get("enable_bc_patch"):
                hpc_only_step["bc_patch_source"] = seed_recipe_doc["bc_patch_source"]
            steps.append(hpc_only_step)

        cur_equiv = copy.deepcopy(seed_eq)
        cur_recipe = copy.deepcopy(seed_hpc)
        seed_covered_cse_redund = bool(seed_eq.get("enable_cse") and seed_eq.get("enable_redundancy_elim"))
        seed_covered_sibling_fuse = bool(seed_eq.get("enable_sibling_fusion"))
        seed_covered_qkv_fuse = bool(seed_eq.get("enable_sibling_fusion") and not seed_eq.get("protect_attention_qkv", True))
        seed_covered_bev = any(
            bool(seed_eq.get(k))
            for k in (
                "enable_homog_separable_1d",
                "enable_f16_sat_clip_bypass",
                "enable_layernorm_pre_transpose",
                "enable_concat_flatten",
                "enable_zero_keepalive_reassoc",
                "enable_warp_batch_fusion",
            )
        )
        seed_covered_warp_batch = bool(seed_eq.get("enable_warp_batch_fusion") or seed_eq.get("enable_bc_patch"))

    # =========================================================================
    # LAYER d: Pre-Convert QAT .bc Equivalence Passes (`BC_EQUIV`, pure E0)
    # =========================================================================
    if equiv_scan_doc is not None:
        cse_cnt = int((equiv_scan_doc.get("e_cse") or {}).get("total_cse_eliminated") or 0)
        red_cnt = sum(int(v) for v in (equiv_scan_doc.get("e_redund") or {}).values())
        bev_info = equiv_scan_doc.get("e_bev_patterns") or {}
        bev_hits = int(bev_info.get("total_e0_pattern_hits") or 0)

        if not seed_covered_cse_redund:
            cur_equiv = copy.deepcopy(cur_equiv)
            cur_equiv["enable_redundancy_elim"] = True
            cur_equiv["enable_cse"] = True
            if bev_hits > 0 and not seed_covered_bev:
                cur_equiv["enable_homog_separable_1d"] = bool(bev_info.get("homog_separable_1d_count"))
                cur_equiv["enable_f16_sat_clip_bypass"] = bool(bev_info.get("f16_sat_clip_count"))
                cur_equiv["enable_layernorm_pre_transpose"] = bool(bev_info.get("layernorm_pre_transpose_count"))
                cur_equiv["enable_concat_flatten"] = bool(bev_info.get("concat_flatten_count"))
                cur_equiv["enable_zero_keepalive_reassoc"] = bool(bev_info.get("zero_keepalive_adds_saved"))
            if bool(bev_info.get("warp_batch_fusion_count")) and not seed_covered_warp_batch:
                cur_equiv["enable_warp_batch_fusion"] = True
            bev_tag = f" + E-BEV ({bev_hits} structural hits)" if bev_hits > 0 else ""
            steps.append({
                "step_id": len(steps) + 1,
                "name": "e0_cse_and_redundancy_elim",
                "layer": "d",
                "path_kind": "ir-only",
                "opp_id": "O-R1-01",
                "levels": ["BC_EQUIV"],
                "target_metric": "span_us",
                "hypothesis": (
                    f"Apply pre-convert E0 equivalence passes E-REDUND ({red_cnt} rewrites) "
                    f"+ E-CSE ({cse_cnt} duplicate ops){bev_tag}"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {},
            })
        elif bool(bev_info.get("warp_batch_fusion_count")) and not seed_covered_warp_batch:
            # Even when an earlier seed recipe already covered E-CSE + E-REDUND (e.g. a 45ms E0/E1
            # champion BC), emit a dedicated single-variable E0 step for unlocked E-WARP-BATCH!
            cur_equiv = copy.deepcopy(cur_equiv)
            cur_equiv["enable_warp_batch_fusion"] = True
            wb_cnt = int(bev_info.get("warp_batch_fusion_count") or 0)
            wb_saved = int(bev_info.get("warp_batch_branches_saved") or 0)
            steps.append({
                "step_id": len(steps) + 1,
                "name": "e0_warp_batch_fusion",
                "layer": "d",
                "path_kind": "ir-only",
                "opp_id": "O-R1-01",
                "levels": ["BC_EQUIV"],
                "target_metric": "span_us",
                "hypothesis": (
                    f"Apply pure-E0 Pass E-WARP-BATCH ({wb_cnt} multi-frame hbir.warp concat group(s), "
                    f"saving {wb_saved} fragmented single-frame warp launches & 0-TOPS cliff spills)"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {},
            })

        fuse_after = equiv_scan_doc.get("e_fuse_unlocked_after_cse") or {}
        strict_groups = int(fuse_after.get("conv1x1_group_count") or 0) + int(fuse_after.get("linear_group_count") or 0)
        if strict_groups > 0 and not seed_covered_sibling_fuse:
            cur_equiv = copy.deepcopy(cur_equiv)
            cur_equiv["enable_sibling_fusion"] = True
            steps.append({
                "step_id": len(steps) + 1,
                "name": "e0_sibling_projection_fusion",
                "layer": "d",
                "path_kind": "ir-only",
                "opp_id": "O-R1-01",
                "levels": ["BC_EQUIV"],
                "target_metric": "ld_mb",
                "hypothesis": (
                    f"Enable E-FUSE horizontal sibling Conv1x1/4D-reshape-Linear fusion "
                    f"({strict_groups} E0 groups unlocked after CSE)"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {},
            })

        qkv_iso = equiv_scan_doc.get("e_fuse_unlocked_if_qkv_norm_isolated") or {}
        if int(qkv_iso.get("linear_group_count") or 0) > int(fuse_after.get("linear_group_count") or 0) and not seed_covered_qkv_fuse:
            eq_qkv = copy.deepcopy(cur_equiv)
            eq_qkv["enable_sibling_fusion"] = True
            eq_qkv["protect_attention_qkv"] = False
            steps.append({
                "step_id": len(steps) + 1,
                "name": "e0_norm_isolated_qkv_fusion",
                "layer": "d",
                "path_kind": "ir-only",
                "opp_id": "O-R1-01",
                "levels": ["BC_EQUIV"],
                "target_metric": "tae_busy_us",
                "hypothesis": (
                    f"Extend E-FUSE to LayerNorm-isolated Attention Q/KV projections "
                    f"({qkv_iso.get('linear_group_count')} total Linear groups, preflight-verified SDPA count)"
                ),
                "equiv_spec": eq_qkv,
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {},
            })
    elif not seed_recipe_doc:
        cur_equiv["enable_sibling_fusion"] = True
        steps.append({
            "step_id": 1,
            "name": "e0_pre_convert_equiv_passes",
            "layer": "d",
            "path_kind": "ir-only",
            "opp_id": "O-R1-01",
            "levels": ["BC_EQUIV"],
            "target_metric": "span_us",
            "hypothesis": "Apply decoupled pre-convert E0 equivalence passes (E-REDUND + E-CSE + E-FUSE via bpu-qat-bc-equiv-opt)",
            "equiv_spec": copy.deepcopy(cur_equiv),
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": {},
        })

    # =========================================================================
    # LAYER b (AKO v3.4 Priority #2, BEFORE c): Compiler Presets + lg/balance Micro-Grid
    # =========================================================================
    primary_lg = sweep_lgs[0] if sweep_lgs else 60
    base_lg = base_compile_opts.get("max_layer_group_size")
    base_bal = int(base_compile_opts.get("balance", 100))
    use_presets = (preset_bundle["mode"] != "none") and not seed_covered_env

    # Single-point lg sweep (preserving legacy step name `sweep_max_lg_<lg>` when lg differs from baseline)
    for lg in sweep_lgs:
        if base_lg == lg or lg in seeded_lgs:
            continue
        steps.append({
            "step_id": len(steps) + 1,
            "name": f"sweep_max_lg_{lg}",
            "layer": "b",
            "path_kind": "compile-knobs",
            "opp_id": "O-R1-01",
            "levels": ["B"],
            "target_metric": "ld_mb",
            "hypothesis": f"Tune compiler max_layer_group_size={lg} (baseline L2M strictly locked)",
            "equiv_spec": copy.deepcopy(cur_equiv),
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": {"max_layer_group_size": lg},
        })

    if use_presets:
        b1_env = preset_bundle["b1"]
        full_env = preset_bundle["selected_full"]
        b3_enabled_keys = sorted(preset_bundle["b3_enabled"].keys())

        # b-1: Safe Core Preset B1 + primary_lg + bal=100
        patch_b1: Dict[str, Any] = {"explicit_env": copy.deepcopy(b1_env), "balance": base_bal}
        if base_lg != primary_lg:
            patch_b1["max_layer_group_size"] = primary_lg
        steps.append({
            "step_id": len(steps) + 1,
            "name": f"compiler_preset_b1_lg{primary_lg}_bal{base_bal}",
            "layer": "b",
            "path_kind": "compile-knobs",
            "opp_id": "O-R1-01",
            "levels": ["B"],
            "target_metric": "span_us",
            "hypothesis": (
                f"Apply AKO v4.5 Compiler Preset B1 Safe Core ({len(b1_env)} E0 flags: Post-DP Coalesce 800/16, "
                f"WARP_SPLIT_AT_HW=0, VPU Warp2D Fast; OOO-Load permanently forbidden) @ lg={primary_lg}, bal={base_bal}"
            ),
            "equiv_spec": copy.deepcopy(cur_equiv),
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": patch_b1,
        })

        # b-2: Full Gated Preset B1+B2+B3_gated + primary_lg + bal=100 (only if richer than B1)
        if full_env != b1_env:
            patch_full: Dict[str, Any] = {"explicit_env": copy.deepcopy(full_env), "balance": base_bal}
            if base_lg != primary_lg:
                patch_full["max_layer_group_size"] = primary_lg
            b3_note = f" + B3_gated={b3_enabled_keys}" if b3_enabled_keys else ""
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"compiler_preset_full_lg{primary_lg}_bal{base_bal}",
                "layer": "b",
                "path_kind": "compile-knobs",
                "opp_id": "O-R1-01",
                "levels": ["B"],
                "target_metric": "span_us",
                "hypothesis": (
                    f"Apply AKO v3.4 Compiler Preset {preset_bundle['mode']} ({len(full_env)} E0 flags: B1 + B2 "
                    f"Graph/Attention Cleanup{b3_note}) @ lg={primary_lg}, bal={base_bal}"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": patch_full,
            })

        active_env = full_env if full_env else b1_env

        # b-3: Balance micro-grid probe (e.g. bal=90 vs bal=100)
        for bal in sweep_balances:
            if int(bal) == base_bal:
                continue
            patch_bal: Dict[str, Any] = {"explicit_env": copy.deepcopy(active_env), "balance": int(bal)}
            if base_lg != primary_lg:
                patch_bal["max_layer_group_size"] = primary_lg
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"compiler_microgrid_lg{primary_lg}_bal{int(bal)}",
                "layer": "b",
                "path_kind": "compile-knobs",
                "opp_id": "O-R1-01",
                "levels": ["B"],
                "target_metric": "span_us",
                "hypothesis": (
                    f"Probe 2D micro-grid balance={int(bal)} (vs {base_bal}) with Preset {preset_bundle['mode']} "
                    f"@ lg={primary_lg} (avoids 91->92 VPU cliff; triggers Wave B refine if gain > 2*noise)"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": patch_bal,
            })

        # b-4: Compact alt-lg micro-grid point (`lg=36`, plus `lg=28` on >=10k-op super-graphs)
        alt_lgs: List[int] = []
        if 36 not in sweep_lgs and 36 not in seeded_lgs and base_lg != 36:
            alt_lgs.append(36)
        if int(signals.get("op_count") or 0) >= 10000 and 28 not in sweep_lgs and 28 not in seeded_lgs:
            alt_lgs.append(28)
        for alg in alt_lgs:
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"compiler_microgrid_lg{alg}_bal{base_bal}",
                "layer": "b",
                "path_kind": "compile-knobs",
                "opp_id": "O-R1-01",
                "levels": ["B"],
                "target_metric": "span_us",
                "hypothesis": (
                    f"Probe 2D micro-grid max_layer_group_size={alg} with Post-DP Coalesce 800/16 "
                    f"(proven to beat lg=60 on dense multi-stage graphs like 1204T1_dt_3in1)"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {
                    "max_layer_group_size": alg,
                    "balance": base_bal,
                    "explicit_env": copy.deepcopy(active_env),
                },
            })

    # Opt-in L2M quota search (DISABLED by default; permanently disabled on L2M-less chips like J6M)
    if allow_l2m_search and float(whole_chip_l2m_mb) > 0.0:
        sweet_l2m = 8.0 if whole_chip_l2m_mb <= 12.0 else 12.0
        if baseline_l2m_mb != sweet_l2m:
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"lock_l2m_quota_{int(sweet_l2m)}m",
                "layer": "b",
                "path_kind": "compile-knobs",
                "opp_id": "O-R1-02",
                "levels": ["B"],
                "target_metric": "LL2M",
                "hypothesis": f"Explicit opt-in L2M quota search {sweet_l2m:.0f} MiB (chip total {whole_chip_l2m_mb:.0f} MiB)",
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {"max_l2m_mb": sweet_l2m},
            })

    # =========================================================================
    # LAYER c (AKO v3.4 Priority #3, Spill-Gated): Block-Level HpcContext (`BC_HPC`)
    # =========================================================================
    enable_hpc_layer, hpc_gate_reason = _should_gate_hpc(
        scan_doc, occ_doc=occ_doc, force_hpc=force_hpc, no_hpc=no_hpc
    )
    if enable_hpc_layer:
        # Expand any `CONTAINS_WARP_HOIST_REQUIRED` parent candidates into their clean
        # warp-adjacent pure-Conv subregions (e.g. `*.extra_encoder`) so `hbir.warp` is never
        # wrapped inside `HpcContext` while adjacent pure-Conv spill blocks are still captured!
        expanded_cands: List[Dict[str, Any]] = []
        seen_pfxs: set = set()
        for m in candidates_raw:
            if m.get("eligible", True) is False:
                continue
            m_flags = list(m.get("flags") or [])
            w_subs = m.get("warp_adjacent_pure_conv_subregions") or []
            if "CONTAINS_WARP_HOIST_REQUIRED" in m_flags and w_subs:
                for ws in w_subs:
                    wp = ws.get("mod_prefix")
                    if wp and wp not in seen_pfxs:
                        seen_pfxs.add(wp)
                        expanded_cands.append({
                            "prefix": wp,
                            "conv_count": int(ws.get("conv2d") or 4),
                            "flags": ["WARP_ADJACENT_SUBPREFIX_LOO_REQUIRED"],
                            "eligible": True,
                        })
                continue
            mp = m.get("prefix") or m.get("mod_prefix") or m.get("module") or m.get("name")
            if mp and mp not in seen_pfxs:
                seen_pfxs.add(mp)
                expanded_cands.append(m)
        for ws in (scan_doc.get("warp_adjacent_pure_conv_subregions") or []):
            wp = ws.get("mod_prefix")
            if wp and wp not in seen_pfxs:
                seen_pfxs.add(wp)
                expanded_cands.append({
                    "prefix": wp,
                    "conv_count": int(ws.get("conv2d") or 4),
                    "flags": ["WARP_ADJACENT_SUBPREFIX_LOO_REQUIRED"],
                    "eligible": True,
                })

        ordered_cands = sorted(
            expanded_cands,
            key=lambda m: ("BARRIER_RISK_OVERLAP" in (m.get("flags") or []),),
        )
        # Keep top-2 by default (up to 4 if --force-hpc) to stay surgical & low-overhead
        max_hpc_regions = 4 if force_hpc else 2
        added_regions: List[Dict[str, Any]] = copy.deepcopy(cur_recipe.get("regions") or [])
        for idx, mod in enumerate(ordered_cands[:max_hpc_regions]):
            prefix = mod.get("prefix") or mod.get("mod_prefix") or mod.get("module") or mod.get("name")
            if not prefix or prefix in seeded_region_prefixes:
                continue
            conv_cnt = int(mod.get("conv_count") or mod.get("conv2d") or mod.get("eligible_convs") or 4)
            if conv_cnt <= 0:
                continue
            flags = list(mod.get("flags") or [])
            has_barrier_risk = "BARRIER_RISK_OVERLAP" in flags
            is_warp_adj = "WARP_ADJACENT_SUBPREFIX_LOO_REQUIRED" in flags
            if is_warp_adj or conv_cnt <= 8 or (baseline_l2m_mb is not None and baseline_l2m_mb <= 0.0):
                mem_space = "L1M"
            else:
                mem_space = "Adaptive"
            reg_entry: Dict[str, Any] = {
                "name": f"r{idx+1}_{prefix.split('.')[-1]}",
                "mod_prefixes": [prefix],
                "prefix": prefix,
                "in_layout": "LsAny",
                "out_layout": "Ls16WxC",
                "layout": "Ls16WxC",
                "tiling": [[1, 1]],
                "memory": mem_space,
                "memory_space": mem_space,
            }
            if has_barrier_risk or conv_cnt > 16:
                reg_entry["block_partition"] = True
                reg_entry["max_convs_per_block"] = 8 if has_barrier_risk else 12
            added_regions = added_regions + [reg_entry]
            rec_i = copy.deepcopy(cur_recipe)
            rec_i["regions"] = copy.deepcopy(added_regions)
            barrier_note = " [BARRIER_RISK_OVERLAP: fine block_partition<=8]" if has_barrier_risk else ""
            if is_warp_adj:
                barrier_note += " [WARP-ADJACENT sub-prefix: verify marginal gain via loo-ablate]"
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"hpc_region_{reg_entry['name']}_{mem_space}",
                "layer": "c",
                "path_kind": "ir-only",
                "opp_id": "O-R1-02",
                "levels": ["BC_HPC"],
                "target_metric": "st_mb",
                "hypothesis": (
                    f"[Spill-Gated HPC: {hpc_gate_reason}] Wrap {prefix} ({conv_cnt} convs) in Pure-NHWC HpcContext "
                    f"({mem_space}, in=LsAny, out=Ls16WxC, tiling=[[1,1]], baseline L2M locked){barrier_note}"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": rec_i,
                "compile_opts_patch": {},
            })
        cur_recipe["regions"] = copy.deepcopy(added_regions)

    for st in steps:
        st.setdefault("tier", "E0")

    if l2_advice is not None:
        steps, _ = _l2_advisor.filter_steps_with_l2_guards(steps, l2_advice, signals=signals)

    if allow_e1:
        for e1_st in generate_e1_branch_candidates(
            base_equiv_spec=cur_equiv,
            base_recipe=cur_recipe,
            equiv_scan_doc=equiv_scan_doc,
        ):
            st_copy = copy.deepcopy(e1_st)
            st_copy["step_id"] = len(steps) + 1
            steps.append(st_copy)

    _ = compile_mode  # Wave A manifest is built alongside steps in `cmd_plan_qat_bc`
    return steps


def generate_e1_branch_candidates(
    base_equiv_spec: Dict[str, Any],
    base_recipe: Dict[str, Any],
    equiv_scan_doc: Optional[Dict[str, Any]] = None,
    e1_probe_doc: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Generate post-E0 single-variable E1 mathematical-equivalence candidates for the
    independent `ako/e1-opt` verification branch.

    AKO v3.4: When `e1_probe_doc` (output of `probe-e1` / `e1_sensitivity_probe.py`) is supplied:
      - Automatically prunes passes with `PRUNE_EARLY` and no safe isolated prefixes (saving
        hours of futile full-model compiles!).
      - Automatically attaches `e1_allow_mod_prefixes_by_pass` / `e1_deny_mod_prefixes_by_pass`
        onto branch-isolated steps so toxic heads (e.g. `god`) are skipped while safe heads pass.
      - Includes opt-in `E-POSTNORM-F16` (`enable_f16_mul_roundtrip_elim`) when scanned > 0.
    """
    e1_info = (equiv_scan_doc or {}).get("e1_opportunities") or {}
    fuse_after = (equiv_scan_doc or {}).get("e_fuse_unlocked_after_cse") or {}
    probe_passes = (e1_probe_doc or {}).get("passes") or {}

    def _probe_filter(pass_name: str) -> Tuple[bool, Dict[str, Any], str]:
        if pass_name not in probe_passes:
            return True, {}, ""
        pr = probe_passes[pass_name]
        gev = pr.get("global_eval") or {}
        iso = pr.get("isolation")
        verdict = str(gev.get("verdict") or "")
        min_cos = gev.get("min_cos")
        if verdict == "PASS_HIGH_CONF":
            return True, {}, f" [probe-e1: PASS_HIGH_CONF min_cos={min_cos}]"
        if iso:
            safe_pfxs = list(iso.get("safe_allow_prefixes") or [])
            deny_pfxs = list(iso.get("toxic_deny_prefixes") or [])
            if not safe_pfxs:
                return False, {}, " [probe-e1: PRUNE_EARLY all branches toxic]"
            patch_extra = {
                "e1_allow_mod_prefixes_by_pass": {pass_name: safe_pfxs},
                "e1_deny_mod_prefixes_by_pass": {pass_name: deny_pfxs},
            }
            c_cos = (iso.get("combined_eval") or {}).get("min_cos")
            return True, patch_extra, f" [probe-e1 isolated allow={safe_pfxs} deny={deny_pfxs} min_cos={c_cos}]"
        if verdict == "BORDERLINE":
            return True, {}, f" [probe-e1: BORDERLINE min_cos={min_cos}]"
        return False, {}, f" [probe-e1: PRUNE_EARLY min_cos={min_cos}]"

    raw_commute = (
        e1_info["resize_conv1x1_count"]
        if "resize_conv1x1_count" in e1_info
        else (fuse_after.get("resize_conv1x1_count") if equiv_scan_doc is not None else 1)
    )
    commute_cnt = int(raw_commute or 0)
    raw_rmsnorm = (
        e1_info["decomposed_rmsnorm_count"]
        if "decomposed_rmsnorm_count" in e1_info
        else (fuse_after.get("decomposed_rmsnorm_count") if equiv_scan_doc is not None else 1)
    )
    rmsnorm_cnt = int(raw_rmsnorm or 0)
    mixed_fq_cnt = int(e1_info.get("mixed_out_fq_extra_conv_groups") or 0) + int(
        e1_info.get("mixed_out_fq_extra_linear_groups") or 0
    )
    f16_mul_rt_cnt = int(e1_info.get("f16_mul_roundtrip_count") or 0)

    e1_steps: List[Dict[str, Any]] = []
    running_eq = copy.deepcopy(base_equiv_spec)

    if commute_cnt > 0:
        ok, extra, pnote = _probe_filter("e1_commute")
        if ok:
            patch_d: Dict[str, Any] = {"allow_e1_commute": True, **extra}
            running_eq = copy.deepcopy(running_eq)
            running_eq.update(copy.deepcopy(patch_d))
            e1_steps.append({
                "step_id": len(e1_steps) + 1,
                "tier": "E1",
                "branch": "ako/e1-opt",
                "name": "e1_resize_conv_commutation",
                "levels": ["BC_EQUIV_E1"],
                "target_metric": "tae_busy_us",
                "hypothesis": (
                    f"[Post-E0 E1 Branch] Enable Pass E1-COMMUTE ({commute_cnt} Resize2d <-> 1x1 Conv sites: "
                    f"-75% 1x1 MACs & -50% upsample/transpose channels, gated by cos >= 0.999 & net gain vs E0 best){pnote}"
                ),
                "equiv_spec_patch": patch_d,
                "equiv_spec": copy.deepcopy(running_eq),
                "recipe": copy.deepcopy(base_recipe),
                "compile_opts_patch": {},
            })

    if rmsnorm_cnt > 0:
        ok, extra, pnote = _probe_filter("e1_rmsnorm")
        if ok:
            patch_d = {"allow_e1_rmsnorm_fusion": True, **extra}
            running_eq = copy.deepcopy(running_eq)
            running_eq.update(copy.deepcopy(patch_d))
            e1_steps.append({
                "step_id": len(e1_steps) + 1,
                "tier": "E1",
                "branch": "ako/e1-opt",
                "name": "e1_decomposed_rmsnorm_fusion",
                "levels": ["BC_EQUIV_E1"],
                "target_metric": "vpu_busy_us",
                "hypothesis": (
                    f"[Post-E0 E1 Branch] Enable Pass E1-RMSNORM ({rmsnorm_cnt} unrolled x*rsqrt(mean(x^2)+eps) "
                    f"subgraphs folded into native hbir.rms_norm -> b30vpu.rmsnorm_head, gated by cos >= 0.999){pnote}"
                ),
                "equiv_spec_patch": patch_d,
                "equiv_spec": copy.deepcopy(running_eq),
                "recipe": copy.deepcopy(base_recipe),
                "compile_opts_patch": {},
            })

    if mixed_fq_cnt > 0 or equiv_scan_doc is None:
        ok, extra, pnote = _probe_filter("e1_mixed_out_fq")
        if ok:
            patch_d = {"enable_sibling_fusion": True, "allow_e1_mixed_out_fq": True, **extra}
            running_eq = copy.deepcopy(running_eq)
            running_eq.update(copy.deepcopy(patch_d))
            e1_steps.append({
                "step_id": len(e1_steps) + 1,
                "tier": "E1",
                "branch": "ako/e1-opt",
                "name": "e1_mixed_out_fq_sibling_fusion",
                "levels": ["BC_EQUIV_E1"],
                "target_metric": "ld_mb",
                "hypothesis": (
                    f"[Post-E0 E1 Branch] Enable Pass E1-MIXED-FUSE (horizontal sibling Conv1x1/Linear fusion "
                    f"across distinct output FakeQuant scales, preserving per-branch slice -> out_fq){pnote}"
                ),
                "equiv_spec_patch": patch_d,
                "equiv_spec": copy.deepcopy(running_eq),
                "recipe": copy.deepcopy(base_recipe),
                "compile_opts_patch": {},
            })

    if f16_mul_rt_cnt > 0:
        ok, extra, pnote = _probe_filter("e1_f16_mul_roundtrip")
        if ok:
            patch_d = {"enable_f16_mul_roundtrip_elim": True, **extra}
            running_eq = copy.deepcopy(running_eq)
            running_eq.update(copy.deepcopy(patch_d))
            e1_steps.append({
                "step_id": len(e1_steps) + 1,
                "tier": "E1",
                "branch": "ako/e1-opt",
                "name": "e1_f16_mul_roundtrip_elim",
                "levels": ["BC_EQUIV_E1"],
                "target_metric": "vae_busy_us",
                "hypothesis": (
                    f"[Post-E0 E1 Branch] Enable Pass E-POSTNORM-F16 ({f16_mul_rt_cnt} f16->f32->mul->f16 "
                    f"roundtrips folded to native f16 mul, gated by cos >= 0.999){pnote}"
                ),
                "equiv_spec_patch": patch_d,
                "equiv_spec": copy.deepcopy(running_eq),
                "recipe": copy.deepcopy(base_recipe),
                "compile_opts_patch": {},
            })

    return e1_steps


def _load_latest_prof_summary(ws: str) -> Optional[Dict[str, Any]]:
    traj_root = os.path.join(ws, "trajectory")
    if not os.path.isdir(traj_root):
        return None
    cands = sorted(
        os.path.join(traj_root, d, "prof_summary.json")
        for d in os.listdir(traj_root)
        if os.path.isfile(os.path.join(traj_root, d, "prof_summary.json"))
    )
    if not cands:
        return None
    try:
        return json.load(open(cands[-1], encoding="utf-8"))
    except Exception:
        return None


def cmd_plan_qat_bc(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    plan = json.load(open(os.path.join(ws, "plan.json"), encoding="utf-8"))
    base_opts = json.load(open(os.path.join(ws, "solution", "compile_opts.json"), encoding="utf-8"))
    qat_skill = os.path.expanduser(plan.get("qat_bc_skill_dir") or "~/.claude/skills/bpu-qat-bc-hpc-opt")
    equiv_skill = os.path.expanduser(plan.get("qat_bc_equiv_skill_dir") or "~/.claude/skills/bpu-qat-bc-equiv-opt")
    scan_py = os.path.join(qat_skill, "scripts", "scan_and_slice_bc.py")
    equiv_py = os.path.join(equiv_skill, "scripts", "run_qat_bc_equiv.py")

    equiv_scan_doc: Optional[Dict[str, Any]] = None
    if args.equiv_scan_json and os.path.isfile(args.equiv_scan_json):
        equiv_scan_doc = json.load(open(args.equiv_scan_json, encoding="utf-8"))

    scan_json = args.scan_json
    if not scan_json:
        src_bc = os.path.join(ws, "shared", "qat_source", "model_qat.bc")
        if not os.path.isfile(src_bc):
            raise SystemExit(f"Missing {src_bc} and no --scan-json provided")
        if equiv_scan_doc is None and os.path.isfile(equiv_py):
            equiv_json = os.path.join(ws, "state", "qat_equiv_scan_report.json")
            subprocess.run([sys.executable, equiv_py, "scan", "--bc", src_bc, "--out-json", equiv_json], check=True)
            equiv_scan_doc = json.load(open(equiv_json, encoding="utf-8"))
        scan_json = os.path.join(ws, "state", "qat_scan_report.json")
        cmd = [sys.executable, scan_py, "scan", "--bc", src_bc, "--out-json", scan_json]
        ref_hbm = os.path.join(ws, "shared", "qat_source", "ref_deploy.hbm")
        if os.path.isfile(ref_hbm):
            cmd.extend(["--ref-hbm", ref_hbm])
        if args.perf_json:
            cmd.extend(["--perf-json", args.perf_json])
        if args.occ_json:
            cmd.extend(["--mem-payload", args.occ_json])
        subprocess.run(cmd, check=True)
    elif equiv_scan_doc is None:
        default_eq = os.path.join(ws, "state", "qat_equiv_scan_report.json")
        if os.path.isfile(default_eq):
            equiv_scan_doc = json.load(open(default_eq, encoding="utf-8"))

    sweep_lgs = tuple(int(x.strip()) for x in str(args.sweep_lg).split(",") if x.strip())
    sweep_balances = tuple(int(x.strip()) for x in str(getattr(args, "sweep_balance", "100,90")).split(",") if x.strip())
    compile_mode = str(getattr(args, "compile_mode", "local") or "local").strip().lower()
    compiler_presets = str(getattr(args, "compiler_presets", "auto") or "auto").strip().lower()
    scan_doc = json.load(open(scan_json, encoding="utf-8"))
    occ_doc = json.load(open(args.occ_json, encoding="utf-8")) if (args.occ_json and os.path.isfile(args.occ_json)) else None
    prof_summary = _load_latest_prof_summary(ws)

    # Resolve optional seed recipe (explicit --seed-recipe > state/seed_recipe.json)
    seed_recipe_doc: Optional[Dict[str, Any]] = None
    src_bc_ws = os.path.join(ws, "shared", "qat_source", "model_qat.bc")
    if getattr(args, "seed_recipe", None):
        seed_recipe_doc, diff_rep = _recipe_matcher.load_and_prune_seed_recipe(
            seed_recipe_path=args.seed_recipe,
            target_bc_path=src_bc_ws if os.path.isfile(src_bc_ws) else None,
            allow_e1_seed=bool(getattr(args, "allow_e1_seed", False)),
        )
        os.makedirs(os.path.join(ws, "state"), exist_ok=True)
        with open(os.path.join(ws, "state", "seed_recipe.json"), "w", encoding="utf-8") as fh:
            json.dump(seed_recipe_doc, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(ws, "state", "seed_recipe_diff.json"), "w", encoding="utf-8") as fh:
            json.dump(diff_rep, fh, indent=2, ensure_ascii=False)
    else:
        default_seed_json = os.path.join(ws, "state", "seed_recipe.json")
        if os.path.isfile(default_seed_json):
            seed_recipe_doc = json.load(open(default_seed_json, encoding="utf-8"))

    plan_l2m_mb = 24.0 if plan.get("whole_chip_l2m_mb") is None else float(plan["whole_chip_l2m_mb"])
    plan_cores = _plan_core_num(plan)
    baseline_l2m_mb = 0.0 if plan_l2m_mb <= 0.0 else _infer_baseline_l2m_mb(scan_doc, base_opts)
    signals = _compiler_presets.extract_model_signals(
        scan_doc=scan_doc,
        equiv_scan_doc=equiv_scan_doc,
        prof_summary=prof_summary,
        baseline_l2m_mb=baseline_l2m_mb,
        core_num=plan_cores,
    )
    seed_origin = (
        f"{seed_recipe_doc.get('source_model_id')}__{seed_recipe_doc.get('source_tier')}"
        if seed_recipe_doc
        else None
    )

    # Layer-2 Knowledge Card Advisor + Executable Negative Guardrails (opt-out via --no-l2-kb)
    l2_advice: Optional[Dict[str, Any]] = None
    if not getattr(args, "no_l2_kb", False):
        l2_advice = _l2_advisor.advise_from_l2_kb(
            kb_dir=getattr(args, "kb", None),
            model_name=str(plan.get("exp") or os.path.basename(ws)),
            family=getattr(args, "family", None),
            seed_origin=seed_origin,
            platform=str(plan.get("chip") or "J6P"),
            signals=signals,
        )

    # Phase 1 (Trunk): High-priority E0 ONLY (`allow_e1=False`), ordered d -> b -> c
    raw_e0_steps = generate_candidates_from_scan(
        scan_doc=scan_doc,
        base_compile_opts=base_opts,
        whole_chip_l2m_mb=plan_l2m_mb,
        allow_e1=False,
        equiv_scan_doc=equiv_scan_doc,
        allow_l2m_search=bool(args.allow_l2m_search),
        sweep_lgs=sweep_lgs,
        seed_recipe_doc=seed_recipe_doc,
        sweep_balances=sweep_balances,
        compiler_presets=compiler_presets,
        compile_mode=compile_mode,
        prof_summary=prof_summary,
        occ_doc=occ_doc,
        force_hpc=bool(getattr(args, "force_hpc", False)),
        no_hpc=bool(getattr(args, "no_hpc", False)),
        l2_advice=None,  # filter explicitly below so we capture `blocked_by_guards` in JSON
        chip=str(plan.get("chip") or "") or None,
        core_num=plan_cores,
    )
    blocked_by_guards: List[Dict[str, Any]] = []
    if l2_advice is not None:
        e0_steps, blocked_by_guards = _l2_advisor.filter_steps_with_l2_guards(
            raw_e0_steps, l2_advice, signals=signals
        )
    else:
        e0_steps = raw_e0_steps

    out_q = args.out or os.path.join(ws, "state", "qat_bc_candidates.json")
    os.makedirs(os.path.dirname(out_q), exist_ok=True)
    with open(out_q, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "workspace": ws,
                "phase": "PHASE_1_E0_HIGH_PRIORITY",
                "tier": "E0",
                "order": "d -> b -> c (AKO v3.4)",
                "compile_mode": compile_mode,
                "compiler_presets": compiler_presets,
                "scan_source": scan_json,
                "seed_origin": seed_origin,
                "signals": signals,
                "l2_kb_summary": {
                    "available": bool(l2_advice and l2_advice.get("available")),
                    "family": l2_advice.get("family") if l2_advice else None,
                    "positive_cards_count": len((l2_advice or {}).get("positive_cards") or []),
                    "negative_patterns_count": len((l2_advice or {}).get("negative_patterns") or []),
                    "blocked_steps_count": len(blocked_by_guards),
                },
                "steps": e0_steps,
                "blocked_by_guards": blocked_by_guards,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    seed_note = f" (warm-started from {seed_origin})" if seed_origin else ""
    guard_note = f", blocked_by_guards={len(blocked_by_guards)}" if blocked_by_guards else ""
    print(
        f"Generated {len(e0_steps)} Phase-1 (High-Priority E0, d->b->c) QAT-BC AKO steps"
        f"{seed_note}{guard_note} -> {out_q}"
    )

    # AIDI parallel Wave A micro-grid manifest when `--compile-mode aidi`
    if compile_mode == "aidi":
        preset_bundle = _compiler_presets.build_compiler_preset_envs(
            signals=signals,
            preset_mode=compiler_presets,
            tier="E0",
            chip=str(plan.get("chip") or "") or None,
        )
        d_steps = [s for s in e0_steps if s.get("layer") == "d"]
        wave_eq = d_steps[-1]["equiv_spec"] if d_steps else (e0_steps[0]["equiv_spec"] if e0_steps else {})
        wave_rec = {"backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": []}
        wave_doc = build_aidi_microgrid_wave(
            base_equiv_spec=wave_eq,
            base_recipe=wave_rec,
            preset_bundle=preset_bundle,
            signals=signals,
            sweep_lgs=sweep_lgs,
            sweep_balances=sweep_balances,
            baseline_l2m_mb=baseline_l2m_mb,
        )
        wave_path = os.path.join(ws, "state", "aidi_microgrid_wave.json")
        with open(wave_path, "w", encoding="utf-8") as fh:
            json.dump(wave_doc, fh, indent=2, ensure_ascii=False)
        print(f"Generated AIDI Wave A parallel micro-grid ({wave_doc['total_arms']} arms) -> {wave_path}")

    # Phase 2 (Post-E0 Independent Branch): Pre-stage E1 queue in separate file `state/qat_bc_e1_candidates.json`
    if not args.no_e1_branch:
        e1_probe_doc: Optional[Dict[str, Any]] = None
        probe_p = getattr(args, "e1_probe_json", None) or os.path.join(ws, "state", "e1_sensitivity_probe.json")
        if probe_p and os.path.isfile(probe_p):
            e1_probe_doc = json.load(open(probe_p, encoding="utf-8"))
        seed_eq = e0_steps[-1]["equiv_spec"] if e0_steps else {}
        seed_rec = e0_steps[-1]["recipe"] if e0_steps else {"backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": []}
        e1_steps = generate_e1_branch_candidates(
            base_equiv_spec=seed_eq,
            base_recipe=seed_rec,
            equiv_scan_doc=equiv_scan_doc,
            e1_probe_doc=e1_probe_doc,
        )
        out_e1 = args.out_e1 or os.path.join(ws, "state", "qat_bc_e1_candidates.json")
        with open(out_e1, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "workspace": ws,
                    "phase": "PHASE_2_POST_E0_INDEPENDENT_E1_BRANCH",
                    "tier": "E1",
                    "branch": "ako/e1-opt",
                    "requires_e0_sealed_first": True,
                    "scan_source": scan_json,
                    "e1_probe_applied": bool(e1_probe_doc),
                    "steps": e1_steps,
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        print(
            f"Pre-staged {len(e1_steps)} Phase-2 (Post-E0 Independent E1 Branch) steps -> {out_e1} "
            f"(run `probe-e1` & `init-e1-branch` after sealing E0 winner)"
        )


def _current_git_branch(ws: str) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def cmd_init_e1_branch(args: argparse.Namespace) -> None:
    """Seal the current high-priority E0 winner on the trunk and switch to an isolated
    Git branch (`ako/e1-opt`) for post-E0 E1 mathematical-equivalence iterations.
    """
    ws = os.path.abspath(args.workspace)
    base_ref = args.base_ref or "HEAD"
    branch_name = args.branch or "ako/e1-opt"

    rev = subprocess.run(
        ["git", "rev-parse", "--verify", base_ref],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    if rev.returncode != 0:
        raise SystemExit(
            f"Cannot resolve E0 anchor commit '{base_ref}' in {ws}; commit your sealed E0 winner before starting the E1 branch."
        )
    e0_sha = rev.stdout.strip()

    subprocess.run(["git", "tag", "-f", "ako-e0-sealed", e0_sha], cwd=ws, check=True)
    target_ws = ws
    if getattr(args, "worktree_dir", None):
        target_ws = os.path.abspath(args.worktree_dir)
        subprocess.run(["git", "worktree", "add", "-B", branch_name, target_ws, e0_sha], cwd=ws, check=True)
        # Carry untracked heavy shared/ fixtures (.bin, .npy, qat_source) and state/ helpers via symlinks
        for root_dir, _, files in os.walk(os.path.join(ws, "shared")):
            rel_root = os.path.relpath(root_dir, ws)
            dst_root = os.path.join(target_ws, rel_root)
            os.makedirs(dst_root, exist_ok=True)
            for fn in files:
                src_f = os.path.join(root_dir, fn)
                dst_f = os.path.join(dst_root, fn)
                if not os.path.exists(dst_f):
                    os.symlink(src_f, dst_f)
        for rel in (
            "state/prebuilt",
            "state/tools",
            "state/e0",
            "state/qat_equiv_scan_report.json",
            "state/e1_sensitivity_probe.json",
            "state/e1_safe_equiv_spec.json",
        ):
            src_p = os.path.join(ws, rel)
            dst_p = os.path.join(target_ws, rel)
            if os.path.exists(src_p) and not os.path.exists(dst_p):
                os.makedirs(os.path.dirname(dst_p), exist_ok=True)
                os.symlink(src_p, dst_p)
    else:
        sol_dir = os.path.join(ws, "solution")
        if os.path.isdir(sol_dir):
            os.chmod(sol_dir, 0o755)
            for fn in os.listdir(sol_dir):
                fp = os.path.join(sol_dir, fn)
                if os.path.isfile(fp):
                    os.chmod(fp, 0o755 if fn == "build.py" or fn.endswith(".sh") else 0o644)
        subprocess.run(["git", "checkout", "-B", branch_name, e0_sha], cwd=ws, check=True)

    equiv_path = os.path.join(target_ws, "solution", "qat_bc_equiv_spec.json")
    rec_path = os.path.join(target_ws, "solution", "qat_bc_recipe.json")
    meta_path = os.path.join(target_ws, "solution", "solution_meta.json")

    base_equiv = json.load(open(equiv_path, encoding="utf-8")) if os.path.isfile(equiv_path) else {}
    base_rec = json.load(open(rec_path, encoding="utf-8")) if os.path.isfile(rec_path) else {
        "backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": []
    }
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}

    equiv_scan_doc: Optional[Dict[str, Any]] = None
    eq_scan_path = _first_existing_path(
        args.equiv_scan_json,
        os.path.join(target_ws, "state", "qat_equiv_scan_report.json"),
        os.path.join(ws, "state", "qat_equiv_scan_report.json"),
    )
    if eq_scan_path:
        with open(eq_scan_path, encoding="utf-8") as efh:
            equiv_scan_doc = json.load(efh)

    e1_probe_doc: Optional[Dict[str, Any]] = None
    probe_path = _first_existing_path(
        getattr(args, "e1_probe_json", None),
        os.path.join(target_ws, "state", "e1_sensitivity_probe.json"),
        os.path.join(ws, "state", "e1_sensitivity_probe.json"),
    )
    if probe_path:
        with open(probe_path, encoding="utf-8") as pfh:
            e1_probe_doc = json.load(pfh)

    e1_steps = generate_e1_branch_candidates(
        base_equiv_spec=base_equiv,
        base_recipe=base_rec,
        equiv_scan_doc=equiv_scan_doc,
        e1_probe_doc=e1_probe_doc,
    )
    out_e1 = args.out or os.path.join(target_ws, "state", "qat_bc_e1_candidates.json")
    os.makedirs(os.path.dirname(out_e1), exist_ok=True)
    with open(out_e1, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "workspace": target_ws,
                "e0_trunk_workspace": ws,
                "phase": "PHASE_2_POST_E0_INDEPENDENT_E1_BRANCH",
                "tier": "E1",
                "branch": branch_name,
                "e0_anchor_commit": e0_sha,
                "steps": e1_steps,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    new_meta = dict(meta)
    new_meta["equivalence_tier"] = "E1"
    new_meta["branch"] = branch_name
    new_meta["e0_anchor_commit"] = e0_sha
    new_meta["notes"] = f"Initialized independent post-E0 E1 branch {branch_name} from E0 anchor {e0_sha[:10]}"
    if os.path.isfile(meta_path):
        os.chmod(meta_path, 0o644)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2, ensure_ascii=False)

    print(
        f"Switched to independent E1 branch '{branch_name}' at {target_ws} anchored at E0 commit {e0_sha[:10]} "
        f"(tag: ako-e0-sealed) with {len(e1_steps)} E1 steps -> {out_e1}"
    )


def cmd_apply_step(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    meta_path = os.path.join(ws, "solution", "solution_meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}

    tier = args.tier
    if tier == "auto":
        cur_br = _current_git_branch(ws)
        if str(meta.get("equivalence_tier") or "").upper() == "E1" or cur_br.startswith(("ako/e1", "e1-")):
            tier = "E1"
        else:
            tier = "E0"

    default_q = (
        os.path.join(ws, "state", "qat_bc_e1_candidates.json")
        if tier == "E1"
        else os.path.join(ws, "state", "qat_bc_candidates.json")
    )
    q_path = args.queue or default_q
    doc = json.load(open(q_path, encoding="utf-8"))
    step = next((s for s in doc["steps"] if int(s["step_id"]) == int(args.step)), None)
    if step is None:
        raise SystemExit(f"Step {args.step} not found in {q_path}")

    step_tier = str(step.get("tier") or tier).upper()
    equiv_path = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
    rec_path = os.path.join(ws, "solution", "qat_bc_recipe.json")
    opts_path = os.path.join(ws, "solution", "compile_opts.json")

    opts = json.load(open(opts_path, encoding="utf-8"))
    new_opts = dict(opts)
    new_opts.update(step.get("compile_opts_patch") or {})
    if isinstance(new_opts.get("explicit_env"), dict):
        viols, clean_env = _compiler_presets.validate_explicit_env(
            new_opts["explicit_env"],
            tier=step_tier,
            allow_tight_retry_2=bool(step.get("allow_tight_retry_2")),
        )
        hard_viols = [v for v in viols if str(v.get("severity") or "").upper() == "HARD_BLOCK"]
        if hard_viols:
            reasons = "; ".join(f"{v['env']}={v['value']} ({v['reason']})" for v in hard_viols)
            raise SystemExit(f"Step {args.step} violates HARD_BLOCK env guards: {reasons}")
        new_opts["explicit_env"] = clean_env

    new_meta = dict(meta)
    new_meta["iter"] = int(args.step)
    new_meta["equivalence_tier"] = step_tier
    new_meta["layer"] = step.get("layer")
    new_meta["path_kind"] = step.get("path_kind")
    new_meta["opp_id"] = step.get("opp_id")
    new_meta["levels"] = list(step.get("levels") or ["BC_EQUIV"])
    new_meta["notes"] = step.get("hypothesis", "")

    if "equiv_spec_patch" in step and os.path.isfile(equiv_path):
        cur_eq = json.load(open(equiv_path, encoding="utf-8"))
        new_eq = dict(cur_eq)
        for pk, pv in (step["equiv_spec_patch"] or {}).items():
            if isinstance(pv, dict) and isinstance(new_eq.get(pk), dict):
                merged = dict(new_eq[pk])
                merged.update(pv)
                new_eq[pk] = merged
            else:
                new_eq[pk] = pv
        with open(equiv_path, "w", encoding="utf-8") as fh:
            json.dump(new_eq, fh, indent=2, ensure_ascii=False)
    elif "equiv_spec" in step:
        with open(equiv_path, "w", encoding="utf-8") as fh:
            json.dump(step["equiv_spec"], fh, indent=2, ensure_ascii=False)

    if "recipe" in step:
        with open(rec_path, "w", encoding="utf-8") as fh:
            json.dump(step["recipe"], fh, indent=2, ensure_ascii=False)
    bc_patch_src = step.get("bc_patch_source")
    if bc_patch_src and os.path.isfile(bc_patch_src):
        shutil.copy2(bc_patch_src, os.path.join(ws, "solution", "bc_patch.py"))
    with open(opts_path, "w", encoding="utf-8") as fh:
        json.dump(new_opts, fh, indent=2, ensure_ascii=False)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2, ensure_ascii=False)
    print(f"Applied {step_tier} step {args.step} ({step['name']}) to {ws}/solution/")


def _collect_variant_args(build_dir: str) -> Tuple[str, List[str], Optional[str], Optional[str]]:
    hbm = os.path.join(build_dir, "model.hbm")
    dec = sorted(glob.glob(os.path.join(build_dir, "decoded", "**", "*.json"), recursive=True))
    logs = sorted(glob.glob(os.path.join(build_dir, "**", "*.core_0.log"), recursive=True))
    bc = os.path.join(build_dir, "model_convert.bc")
    return hbm, dec, (logs[len(logs) // 2] if logs else None), (bc if os.path.isfile(bc) else None)


def cmd_report(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    plan = json.load(open(os.path.join(ws, "plan.json"), encoding="utf-8"))
    perf_skill = os.path.expanduser(plan.get("perf_skill_dir") or "~/.claude/skills/bpu-hwperf-analyzer")
    runner_py = os.path.join(perf_skill, "scripts", "run_hwperf_analyzer.py")
    if not os.path.isfile(runner_py):
        raise SystemExit(f"run_hwperf_analyzer.py not found at {runner_py}")

    traj_dirs = sorted(glob.glob(os.path.join(ws, "trajectory", "*")))
    base_build = args.base_build
    final_build = args.final_build
    if not base_build:
        for td in traj_dirs:
            if td.endswith("_baseline") and os.path.isfile(os.path.join(td, "result.txt")):
                base_build = _parse_build_from_result(os.path.join(td, "result.txt"))
                break
    if not final_build:
        for td in reversed(traj_dirs):
            if os.path.basename(td).endswith(("_final", "_best")) or "iter-" in os.path.basename(td):
                rp = os.path.join(td, "result.txt")
                if os.path.isfile(rp):
                    final_build = _parse_build_from_result(rp)
                    if final_build:
                        break
    if not base_build or not final_build:
        raise SystemExit("Could not auto-locate baseline and final build directories; pass --base-build and --final-build")

    rep_dir = args.out_dir or os.path.join(ws, "perf_report_unified")
    os.makedirs(rep_dir, exist_ok=True)

    b_hbm, b_dec, b_log, b_bc = _collect_variant_args(base_build)
    cmd_base = [
        sys.executable, runner_py,
        "--label", "baseline", "--display", f"{plan['exp']} · Baseline",
        "--hbm", b_hbm, "--decoded", *b_dec,
        "--out-dir", os.path.join(rep_dir, "base"),
    ]
    if b_log:
        cmd_base.extend(["--hwperf-log", b_log])
    if b_bc:
        cmd_base.extend(["--bc", b_bc])
    subprocess.run(cmd_base, check=True)

    extra_bundles = [os.path.join(rep_dir, "base", "bundle_baseline.json")]
    if args.e0_build:
        e0_hbm, e0_dec, e0_log, e0_bc = _collect_variant_args(args.e0_build)
        cmd_e0 = [
            sys.executable, runner_py,
            "--label", "e0_winner", "--display", f"{plan['exp']} · E0 Sealed Winner (0-byte)",
            "--hbm", e0_hbm, "--decoded", *e0_dec,
            "--out-dir", os.path.join(rep_dir, "e0_winner"),
        ]
        if e0_log:
            cmd_e0.extend(["--hwperf-log", e0_log])
        if e0_bc:
            cmd_e0.extend(["--bc", e0_bc])
        subprocess.run(cmd_e0, check=True)
        extra_bundles.append(os.path.join(rep_dir, "e0_winner", "bundle_e0_winner.json"))

    f_hbm, f_dec, f_log, f_bc = _collect_variant_args(final_build)
    out_html = args.out_html or os.path.join(rep_dir, f"{plan['exp']}_ako_ab_all_in_one.html")
    cmd_fin = [
        sys.executable, runner_py,
        "--label", "final", "--display", f"{plan['exp']} · Optimized Final",
        "--hbm", f_hbm, "--decoded", *f_dec,
        "--out-dir", os.path.join(rep_dir, "final"),
        "--out-html", out_html,
        "--title", f"{plan['exp']} · AKO 多变体四账合一剖析报告",
    ]
    for eb in extra_bundles:
        cmd_fin.extend(["--extra-bundle", eb])
    if f_log:
        cmd_fin.extend(["--hwperf-log", f_log])
    if f_bc:
        cmd_fin.extend(["--bc", f_bc])
    if args.oe_bucket_dir:
        cmd_fin.extend(["--oe-bucket-dir", args.oe_bucket_dir])
    if args.verify_playwright:
        cmd_fin.append("--verify-playwright")
    subprocess.run(cmd_fin, check=True)

    # Deliverable B: 8-Section AKO Summary & Retrospective HTML Report (cross-linked with Deliverable A)
    if not getattr(args, "no_summary_html", False):
        summary_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_ako_summary_report.py")
        out_summary = getattr(args, "out_summary_html", None) or os.path.join(
            rep_dir, f"{plan['exp']}_ako_summary_report.html"
        )
        deliv_a_href = os.path.basename(out_html)
        if args.oe_bucket_dir and args.oe_bucket_dir.startswith("/horizon-bucket/"):
            rel_oe = args.oe_bucket_dir[len("/horizon-bucket/"):]
            deliv_a_href = f"https://hviz.aidi.hobot.cc/file/static?filePath=dmpv2://{rel_oe}/{os.path.basename(out_html)}"
        cmd_sum = [
            sys.executable,
            summary_py,
            "--workspace", ws,
            "--deliverable-a-href", deliv_a_href,
            "--out-html", out_summary,
        ]
        if getattr(args, "e1_workspace", None):
            cmd_sum.extend(["--e1-workspace", args.e1_workspace])
        if args.oe_bucket_dir:
            cmd_sum.extend(["--oe-bucket-dir", args.oe_bucket_dir])
            if args.oe_bucket_dir.startswith("/horizon-bucket/"):
                cmd_sum.extend(["--oe-prefix-uri", f"dmpv2://{args.oe_bucket_dir[len('/horizon-bucket/'):]}"])
        subprocess.run(cmd_sum, check=True)

    # Auto-export accepted E0 (and optional E1) winner(s) into the shared global KB + rebuild kb_portal.html
    if not getattr(args, "no_export_recipes", False):
        export_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_recipes.py")
        cmd_exp = [
            sys.executable,
            export_py,
            "--workspace", ws,
            "--tier", "accepted",
            "--merge",
        ]
        if getattr(args, "e1_workspace", None):
            cmd_exp.extend(["--e1-workspace", os.path.abspath(args.e1_workspace)])
        res_exp = subprocess.run(cmd_exp, check=False, capture_output=True, text=True)
        if res_exp.returncode == 0:
            if res_exp.stdout.strip():
                print(res_exp.stdout.strip())
        else:
            print(
                f"[WARN] Auto export-recipes after report did not complete (rc={res_exp.returncode}); "
                f"if this workspace uses custom AIDI/hbdk-model-opt scripts, register via `ako_unified_driver.py register-recipe --manifest <m.json>`.\n"
                f"  detail: {(res_exp.stderr or res_exp.stdout).strip()[:400]}",
                file=sys.stderr,
            )


def cmd_triage(args: argparse.Namespace) -> None:
    """Outer-loop Opportunity Identification: invoke summarize_opportunities.py on workspace."""
    triage_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize_opportunities.py")
    cmd = [
        sys.executable,
        triage_py,
        "--workspace", os.path.abspath(args.workspace),
        "--round", str(int(args.round)),
    ]
    if args.prof_json:
        cmd.extend(["--prof-json", args.prof_json])
    if args.decoded_json:
        cmd.extend(["--decoded-json", args.decoded_json])
    if args.occ_json:
        cmd.extend(["--occ-json", args.occ_json])
    if getattr(args, "mac_waterfall", None):
        cmd.extend(["--mac-waterfall", args.mac_waterfall])
    if getattr(args, "kb", None):
        cmd.extend(["--kb", args.kb])
    if getattr(args, "family", None):
        cmd.extend(["--family", args.family])
    if getattr(args, "no_l2_kb", False):
        cmd.append("--no-l2-kb")
    if args.out_json:
        cmd.extend(["--out-json", args.out_json])
    if args.append_iterations:
        cmd.append("--append-iterations")
    subprocess.run(cmd, check=True)


def cmd_plan_balance_refine(args: argparse.Namespace) -> None:
    """AKO v3.4 Wave B balance local refinement ({85, 88, 91, 92}) if bal=90 beat bal=100 by > 2*noise."""
    ws = os.path.abspath(args.workspace)
    base_opts = json.load(open(os.path.join(ws, "solution", "compile_opts.json"), encoding="utf-8"))
    equiv_path = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
    rec_path = os.path.join(ws, "solution", "qat_bc_recipe.json")
    base_equiv = json.load(open(equiv_path, encoding="utf-8")) if os.path.isfile(equiv_path) else {}
    base_rec = json.load(open(rec_path, encoding="utf-8")) if os.path.isfile(rec_path) else {
        "backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": []
    }
    points = tuple(int(x.strip()) for x in str(args.points).split(",") if x.strip())
    baseline_l2m_mb = _infer_baseline_l2m_mb({}, base_opts)

    res = generate_balance_refine_steps(
        base_equiv_spec=base_equiv,
        base_recipe=base_rec,
        base_compile_opts=base_opts,
        bal100_us=float(args.bal100_us),
        bal90_us=float(args.bal90_us),
        noise_us=float(args.noise_us),
        refine_points=points,
        baseline_l2m_mb=baseline_l2m_mb,
    )
    out_p = args.out or os.path.join(ws, "state", "qat_bc_balance_refine.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f"[plan-balance-refine] {res['reason']} ({len(res['steps'])} steps) -> {out_p}")


def cmd_advise_kb(args: argparse.Namespace) -> None:
    """Query Layer-2 knowledge_cards for family/bottleneck advice & executable guard rules."""
    signals: Dict[str, Any] = {}
    plan_chip: Optional[str] = None
    if args.workspace and os.path.isdir(args.workspace):
        ws = os.path.abspath(args.workspace)
        plan_p = os.path.join(ws, "plan.json")
        plan_doc: Dict[str, Any] = {}
        if os.path.isfile(plan_p):
            try:
                plan_doc = json.load(open(plan_p, encoding="utf-8"))
                plan_chip = str(plan_doc.get("chip") or "").strip() or None
            except Exception:
                plan_doc = {}
                plan_chip = None
        prof = _load_latest_prof_summary(ws)
        eq_p = os.path.join(ws, "state", "qat_equiv_scan_report.json")
        sc_p = os.path.join(ws, "state", "qat_scan_report.json")
        eq_doc = json.load(open(eq_p, encoding="utf-8")) if os.path.isfile(eq_p) else None
        sc_doc = json.load(open(sc_p, encoding="utf-8")) if os.path.isfile(sc_p) else None
        opts_p = os.path.join(ws, "solution", "compile_opts.json")
        opts_doc = json.load(open(opts_p, encoding="utf-8")) if os.path.isfile(opts_p) else {}
        l2m = _infer_baseline_l2m_mb(sc_doc or {}, opts_doc)
        signals = _compiler_presets.extract_model_signals(
            scan_doc=sc_doc,
            equiv_scan_doc=eq_doc,
            prof_summary=prof,
            baseline_l2m_mb=l2m,
            core_num=_plan_core_num(plan_doc),
        )
    if args.warp_count is not None:
        signals["warp_count"] = int(args.warp_count)
        signals["warp_known"] = True
    if args.l2m_mb is not None:
        signals["baseline_l2m_mb"] = float(args.l2m_mb)

    eff_platform = args.platform or plan_chip or "J6P"
    bottlenecks = [x.strip() for x in str(args.bottlenecks or "").split(",") if x.strip()]
    advice = _l2_advisor.advise_from_l2_kb(
        kb_dir=args.kb,
        model_name=args.model,
        family=args.family,
        platform=eff_platform,
        bottlenecks=bottlenecks,
        signals=signals,
        top_k_positive=int(args.top_k),
        top_k_negative=int(args.top_k),
    )
    txt = json.dumps(advice, indent=2, ensure_ascii=False)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)


def cmd_probe_e1(args: argparse.Namespace) -> None:
    """AKO v3.4 Pre-Compile E1 Per-Branch Numerical Sensitivity Probe (3-Seed CPU HBIR feed)."""
    ws = os.path.abspath(args.workspace) if args.workspace else os.getcwd()
    plan_p = os.path.join(ws, "plan.json")
    plan = json.load(open(plan_p, encoding="utf-8")) if os.path.isfile(plan_p) else {}
    equiv_skill = os.path.expanduser(plan.get("qat_bc_equiv_skill_dir") or "~/.claude/skills/bpu-qat-bc-equiv-opt")
    probe_py = os.path.join(equiv_skill, "scripts", "e1_sensitivity_probe.py")
    if not os.path.isfile(probe_py):
        # Fallback relative to repo sibling skill directory
        repo_alt = os.path.abspath(
            os.path.join(SCRIPT_DIR, "..", "..", "bpu-qat-bc-equiv-opt", "scripts", "e1_sensitivity_probe.py")
        )
        if os.path.isfile(repo_alt):
            probe_py = repo_alt
        else:
            raise SystemExit(f"e1_sensitivity_probe.py not found at {probe_py}")

    base_bc = args.base_bc or os.path.join(ws, "shared", "qat_source", "model_qat.bc")
    out_json = args.out_json or os.path.join(ws, "state", "e1_sensitivity_probe.json")
    out_safe = args.out_safe_spec or os.path.join(ws, "state", "e1_safe_equiv_spec.json")
    cmd = [
        sys.executable,
        probe_py,
        "--base-bc", os.path.abspath(base_bc),
        "--passes", args.passes,
        "--seeds", args.seeds,
        "--min-cos", str(float(args.min_cos)),
        "--high-conf-cos", str(float(args.high_conf_cos)),
        "--prefix-depth", str(int(args.prefix_depth)),
        "--out-json", os.path.abspath(out_json),
        "--out-safe-spec", os.path.abspath(out_safe),
    ]
    if args.e1_bc:
        cmd.extend(["--e1-bc", os.path.abspath(args.e1_bc)])
    if not args.isolate_by_prefix:
        cmd.append("--no-isolate-by-prefix")
    base_spec = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
    if os.path.isfile(base_spec):
        cmd.extend(["--base-equiv-spec", base_spec])
    subprocess.run(cmd, check=True)


def cmd_export_recipes(args: argparse.Namespace) -> None:
    """Export zero-agent deterministic HBM reproduction recipes (`export_recipes.py`)."""
    export_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_recipes.py")
    is_auto_global = not args.out_dir or str(args.out_dir).strip().lower() == "auto"
    eff_out_dir, kb_src = _kb_config.resolve_kb_path(args.out_dir, require_exists=False)
    if is_auto_global:
        print(f"[KB] Using global KB ({kb_src}): {eff_out_dir}", file=sys.stderr)
    cmd = [
        sys.executable,
        export_py,
        "--out-dir", eff_out_dir,
        "--tier", args.tier,
    ]
    if args.workspace and not args.workspaces:
        cmd.extend(["--workspace", os.path.abspath(args.workspace)])
    if args.workspaces:
        cmd.extend(["--workspaces", args.workspaces])
    if args.e1_workspace:
        cmd.extend(["--e1-workspace", os.path.abspath(args.e1_workspace)])
    if args.e0_ref:
        cmd.extend(["--e0-ref", args.e0_ref])
    if args.allow_mock:
        cmd.append("--allow-mock")
    if args.bundle_source_bc:
        cmd.append("--bundle-source-bc")
    if args.bundle_ref_hbm:
        cmd.append("--bundle-ref-hbm")
    if args.bundle_converted_bc:
        cmd.append("--bundle-converted-bc")
    if args.oe_source_uri:
        cmd.extend(["--oe-source-uri", args.oe_source_uri])
    if getattr(args, "merge", False) or is_auto_global:
        cmd.append("--merge")
    if getattr(args, "no_global_kb", False):
        cmd.append("--no-global-kb")
    subprocess.run(cmd, check=True)


def cmd_match_recipe(args: argparse.Namespace) -> None:
    """Match a pre-convert QAT `.bc` against a multi-recipe AKO knowledge base (`recipe_matcher.py`)."""
    tc_digest = args.toolchain_digest
    if tc_digest is None:
        try:
            tc_digest = _toolchain_probe.probe_toolchain(include_pytorch=False).get("toolchain_digest")
        except Exception:
            tc_digest = None
    res = _recipe_matcher.match_bc_against_kb(
        bc_path=args.bc,
        kb_path=args.kb,
        march=args.march,
        allow_e1=bool(args.allow_e1),
        allow_mock=bool(args.allow_mock),
        current_toolchain_digest=tc_digest,
        top_k=int(args.top_k),
    )
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)


def cmd_sync_kb(args: argparse.Namespace) -> None:
    """Synchronize the global AKO Recipe KB across OE-bucket, Docker container mirror, and local Mac."""
    if args.show_status:
        kb_path, kb_src = _kb_config.resolve_kb_path(args.local_dir, require_exists=False)
        idx_p = os.path.join(kb_path, "index.json") if os.path.isdir(kb_path) else kb_path
        idx_exists = os.path.isfile(idx_p)
        idx_sha = _kb_config.sha256_file(idx_p) if idx_exists else None
        total = None
        models: List[str] = []
        if idx_exists:
            doc = json.load(open(idx_p, encoding="utf-8"))
            total = doc.get("total_recipes")
            models = [f"{r.get('model_id')}__{r.get('tier')}" for r in (doc.get("recipes") or [])]
        print(json.dumps({
            "resolved_kb": kb_path,
            "source": kb_src,
            "index_exists": idx_exists,
            "index_sha256": idx_sha,
            "total_recipes": total,
            "recipes": models,
            "oe_bucket_mounted": os.path.isdir("/horizon-bucket/OE-bucket"),
            "config": _kb_config.load_ako_config(),
        }, indent=2, ensure_ascii=False))
        return

    res = _kb_config.sync_kb(
        direction=args.direction,
        local_dir=args.local_dir,
        canonical_dir=args.canonical_dir,
        remote_host=args.remote_host,
        include_heavy_sidecars=bool(args.include_heavy),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_register_recipe(args: argparse.Namespace) -> None:
    """Register board-verified E0/E1 winner(s) from a structured JSON manifest into the shared KB."""
    export_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_recipes.py")
    is_auto_global = not args.out_dir or str(args.out_dir).strip().lower() == "auto"
    eff_out_dir, kb_src = _kb_config.resolve_kb_path(args.out_dir, require_exists=False)
    if is_auto_global:
        print(f"[KB] Registering manifest into global KB ({kb_src}): {eff_out_dir}", file=sys.stderr)
    cmd = [
        sys.executable,
        export_py,
        "--from-manifest", os.path.abspath(args.manifest),
        "--out-dir", eff_out_dir,
        "--merge",
    ]
    if args.allow_mock:
        cmd.append("--allow-mock")
    if args.bundle_source_bc:
        cmd.append("--bundle-source-bc")
    if args.bundle_ref_hbm:
        cmd.append("--bundle-ref-hbm")
    if getattr(args, "no_global_kb", False):
        cmd.append("--no-global-kb")
    subprocess.run(cmd, check=True)


def cmd_kb_portal(args: argparse.Namespace) -> None:
    """Generate/refresh the standalone interactive hviz HTML portal (`kb_portal.html`) for the shared KB."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import build_kb_portal as _build_kb_portal

    argv: List[str] = []
    if args.kb:
        argv += ["--kb", args.kb]
    if args.out:
        argv += ["--out", args.out]
    if args.oe_uri:
        argv += ["--oe-uri", args.oe_uri]
    if args.bump_rev:
        argv.append("--bump-rev")
    else:
        argv.append("--no-bump-rev")
    if args.verify_hviz:
        argv.append("--verify-hviz")
    if args.apply_actions:
        argv += ["--apply-actions", args.apply_actions]
    if args.no_mirror:
        argv.append("--no-mirror")
    rc = _build_kb_portal.main(argv)
    if rc != 0:
        raise SystemExit(rc)


def run_self_test() -> None:
    scan_l2m0 = {
        "regime": "REGIME_1_SPILL_OR_TRANSPOSE_4D_CONV",
        "ref_hbm_info": {"l2m_mib": 0.0},
        "candidates": [{"prefix": "backbone.stage3", "conv_count": 12}],
    }
    equiv_scan = {
        "e_cse": {"total_cse_eliminated": 42},
        "e_redund": {"bypassed_redundant_fqs": 5},
        "e_fuse_unlocked_after_cse": {"conv1x1_group_count": 0, "linear_group_count": 6},
        "e_fuse_unlocked_if_qkv_norm_isolated": {"linear_group_count": 6},
        "e1_opportunities": {
            "resize_conv1x1_count": 3,
            "decomposed_rmsnorm_count": 16,
            "mixed_out_fq_extra_conv_groups": 0,
            "mixed_out_fq_extra_linear_groups": 0,
        },
    }
    # 1. Default Phase-1 (High-Priority E0, AKO v3.4 d -> b -> c): NO E1, NO L2M search, B1/B2/B3 presets + micro-grid
    steps_default = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_l2m_mb": None},
        equiv_scan_doc=equiv_scan,
    )
    names = [s["name"] for s in steps_default]
    assert all(s.get("tier") == "E0" for s in steps_default), f"Found non-E0 step in E0 trunk: {steps_default}"
    assert not any(n.startswith("e1_") for n in names), f"Unexpected E1 step in E0 trunk: {names}"
    assert not any("l2m" in n.lower() for n in names), f"Unexpected L2M search step in default mode: {names}"
    lg_steps = [s for s in steps_default if s["name"].startswith("sweep_max_lg_")]
    assert [s["name"] for s in lg_steps] == ["sweep_max_lg_60"], f"Expected only sweep_max_lg_60, got {lg_steps}"
    # Verify d -> b -> c ordering (compiler presets precede manual HpcContext)
    layers_seq = [s["layer"] for s in steps_default]
    assert layers_seq.index("d") < layers_seq.index("b") < layers_seq.index("c"), f"Expected d->b->c order, got {layers_seq}"
    assert any(n.startswith("compiler_preset_b1_") for n in names), f"Expected B1 compiler preset step in {names}"
    assert any("_bal90" in n for n in names), f"Expected balance=90 micro-grid step in {names}"
    for s in steps_default:
        patch = s.get("compile_opts_patch") or {}
        assert "max_l2m_mb" not in patch and "max_l2m_size" not in patch, f"Mutated L2M in default mode: {s}"
        for reg in s["recipe"].get("regions", []):
            assert reg["memory"] == "L1M", f"Expected L1M under baseline L2M=0, got {reg}"

    # 2. Phase-2 (Post-E0 Independent E1 Branch): generated cleanly after E0 winner
    e1_steps = generate_e1_branch_candidates(
        base_equiv_spec=steps_default[-1]["equiv_spec"],
        base_recipe=steps_default[-1]["recipe"],
        equiv_scan_doc=equiv_scan,
    )
    assert [s["name"] for s in e1_steps] == [
        "e1_resize_conv_commutation",
        "e1_decomposed_rmsnorm_fusion",
    ]
    assert all(s["tier"] == "E1" and s["branch"] == "ako/e1-opt" for s in e1_steps)

    # 3. When baseline already has max_layer_group_size=60, 0 extra lg sweep steps are emitted
    steps_already_lg60 = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_layer_group_size": 60, "max_l2m_size": 0},
        equiv_scan_doc=equiv_scan,
    )
    assert not any(s["name"].startswith("sweep_max_lg_") for s in steps_already_lg60)

    # 4. Explicit opt-in `--allow-l2m-search` enables L2M quota candidate
    steps_optin_l2m = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_l2m_mb": None},
        equiv_scan_doc=equiv_scan,
        allow_l2m_search=True,
    )
    assert any(s["name"] == "lock_l2m_quota_12m" for s in steps_optin_l2m)
    print("SELF_TEST=PASS (AKO v3.4: d->b->c + Compiler Presets B1/B2/B3 + lg/bal micro-grid + E0/E1 isolation + L2M lock)")


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_test()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tri = sub.add_parser(
        "triage",
        help="Outer-loop Round R opportunity identification (AAE-skew / TAE-idle / TAE-efficiency / memory-occupancy / pipeline + L2 KB cards)",
    )
    p_tri.add_argument("--workspace", default=".")
    p_tri.add_argument("--prof-json", default=None)
    p_tri.add_argument("--decoded-json", default=None)
    p_tri.add_argument("--occ-json", default=None)
    p_tri.add_argument("--mac-waterfall", default=None, help="Optional mac_waterfall_<label>.json from bpu-hwperf-analyzer")
    p_tri.add_argument("--round", type=int, default=1)
    p_tri.add_argument("--kb", default=None, help="Optional global KB path for Layer-2 knowledge card retrieval")
    p_tri.add_argument("--family", default=None, help="Optional explicit KB family (e.g. dt_family, transformer_sdpa, bev_warp)")
    p_tri.add_argument("--no-l2-kb", action="store_true", default=False, help="Disable automatic Layer-2 knowledge card retrieval")
    p_tri.add_argument("--out-json", default=None)
    p_tri.add_argument("--append-iterations", action="store_true")
    p_tri.set_defaults(func=cmd_triage)

    p_plan = sub.add_parser(
        "plan-qat-bc",
        help="Generate Phase-1 (E0 d->b->c + Compiler Presets + micro-grid + L2 guards) & Phase-2 (E1 branch) queues",
    )
    p_plan.add_argument("--workspace", default=".")
    p_plan.add_argument("--scan-json", default=None, help="Precomputed hpc scan_report.json (runs scan_and_slice_bc if omitted)")
    p_plan.add_argument("--equiv-scan-json", default=None, help="Optional precomputed equiv_scan.json from bpu-qat-bc-equiv-opt")
    p_plan.add_argument("--perf-json", default=None)
    p_plan.add_argument("--occ-json", default=None)
    p_plan.add_argument("--allow-e1", action="store_true", help="Kept for backward compatibility; E1 is always isolated in state/qat_bc_e1_candidates.json")
    p_plan.add_argument("--no-e1-branch", action="store_true", default=False, help="Skip generating post-E0 E1 branch queue")
    p_plan.add_argument(
        "--allow-l2m-search",
        action="store_true",
        default=False,
        help="Opt-in L2M quota search (disabled by default; L2M stays identical to baseline)",
    )
    p_plan.add_argument(
        "--sweep-lg",
        default="60",
        help="Comma-separated max_layer_group_size candidates to search (default: '60')",
    )
    p_plan.add_argument(
        "--sweep-balance",
        default="100,90",
        help="Comma-separated balance micro-grid values (default: '100,90'; avoids 91->92 VPU cliff)",
    )
    p_plan.add_argument(
        "--compiler-presets",
        choices=("auto", "b1", "b1+b2", "b1+b2+b3", "large-lg", "multicore", "none"),
        default="auto",
        help="Compiler explicit_env preset tier (default: 'auto' = B1 + B2 + signal-gated B3)",
    )
    p_plan.add_argument(
        "--compile-mode",
        choices=("local", "aidi"),
        default="local",
        help="'local' emits 4 compact b-layer steps; 'aidi' additionally emits state/aidi_microgrid_wave.json (Wave A)",
    )
    p_plan.add_argument("--force-hpc", action="store_true", default=False, help="Force c-layer manual HpcContext steps even under low spill")
    p_plan.add_argument("--no-hpc", action="store_true", default=False, help="Skip c-layer manual HpcContext steps")
    p_plan.add_argument("--kb", default=None, help="Optional global KB path for Layer-2 guardrails & advice")
    p_plan.add_argument("--family", default=None, help="Optional explicit KB family for Layer-2 retrieval")
    p_plan.add_argument("--no-l2-kb", action="store_true", default=False, help="Opt-out of Layer-2 knowledge card retrieval & guardrails")
    p_plan.add_argument("--e1-probe-json", default=None, help="Optional state/e1_sensitivity_probe.json from `probe-e1` to prune/isolate E1 steps")
    p_plan.add_argument(
        "--seed-recipe",
        default=None,
        help="Optional exported recipe (recipe_resolved.json / <model>__<tier>.yaml / asset dir) to warm-start candidate queue",
    )
    p_plan.add_argument("--allow-e1-seed", action="store_true", default=False, help="Allow E1 seed recipe when --seed-recipe is set")
    p_plan.add_argument("--out", default=None, help="Output path for Phase-1 E0 candidate queue")
    p_plan.add_argument("--out-e1", default=None, help="Output path for Phase-2 E1 branch candidate queue")
    p_plan.set_defaults(func=cmd_plan_qat_bc)

    p_bref = sub.add_parser(
        "plan-balance-refine",
        help="AKO v3.4 Wave B: emit 4-point balance refine {85,88,91,92} ONLY if bal=90 beat bal=100 by > 2*noise",
    )
    p_bref.add_argument("--workspace", default=".")
    p_bref.add_argument("--bal100-us", type=float, required=True, help="Measured median latency (us) at balance=100")
    p_bref.add_argument("--bal90-us", type=float, required=True, help="Measured median latency (us) at balance=90")
    p_bref.add_argument("--noise-us", type=float, required=True, help="Measured board noise (us)")
    p_bref.add_argument("--points", default="85,88,91,92", help="Comma-separated Wave B balance probe points (default: 85,88,91,92)")
    p_bref.add_argument("--out", default=None, help="Output JSON path (default: <ws>/state/qat_bc_balance_refine.json)")
    p_bref.set_defaults(func=cmd_plan_balance_refine)

    p_adv = sub.add_parser(
        "advise-kb",
        help="AKO v3.4: Query Layer-2 knowledge_cards for family/bottleneck advice & executable guard rules",
    )
    p_adv.add_argument("--workspace", default=None, help="Optional AKO workspace for auto signal extraction")
    p_adv.add_argument("--kb", default=None, help="Optional KB path (default: auto-resolved global KB)")
    p_adv.add_argument("--model", default=None, help="Model name or alias (e.g. 1204T1_dt_3in1)")
    p_adv.add_argument("--family", default=None, help="Explicit family (e.g. dt_family, transformer_sdpa, bev_warp)")
    p_adv.add_argument("--platform", default=None, help="Target BPU platform (auto-detected from <workspace>/plan.json if omitted, else J6P)")
    p_adv.add_argument("--bottlenecks", default="", help="Comma-separated bottleneck types (e.g. AAE-skew,TAE-idle,memory-occupancy)")
    p_adv.add_argument("--warp-count", type=int, default=None, help="Optional explicit warp/grid_sample op count")
    p_adv.add_argument("--l2m-mb", type=float, default=None, help="Optional explicit baseline L2M quota in MiB")
    p_adv.add_argument("--top-k", type=int, default=8, help="Max positive & negative cards to return (default: 8)")
    p_adv.add_argument("--out-json", default=None, help="Optional output JSON file")
    p_adv.set_defaults(func=cmd_advise_kb)

    p_pe1 = sub.add_parser(
        "probe-e1",
        help="AKO v3.4: Pre-compile 3-Seed CPU HBIR E1 sensitivity probe + automatic per-branch prefix isolation",
    )
    p_pe1.add_argument("--workspace", default=".", help="AKO workspace directory")
    p_pe1.add_argument("--base-bc", default=None, help="Baseline pre-convert QAT .bc (default: <ws>/shared/qat_source/model_qat.bc)")
    p_pe1.add_argument("--e1-bc", default=None, help="Optional pre-built E1 .bc for direct 3-Seed comparison")
    p_pe1.add_argument("--passes", default="e1_commute,e1_rmsnorm,e1_mixed_out_fq,e1_f16_mul_roundtrip")
    p_pe1.add_argument("--seeds", default="101,202,303")
    p_pe1.add_argument("--min-cos", type=float, default=0.999)
    p_pe1.add_argument("--high-conf-cos", type=float, default=0.9995)
    p_pe1.add_argument("--prefix-depth", type=int, default=2)
    p_pe1.add_argument("--isolate-by-prefix", dest="isolate_by_prefix", action="store_true", default=True)
    p_pe1.add_argument("--no-isolate-by-prefix", dest="isolate_by_prefix", action="store_false")
    p_pe1.add_argument("--out-json", default=None, help="Output probe report JSON (default: <ws>/state/e1_sensitivity_probe.json)")
    p_pe1.add_argument("--out-safe-spec", default=None, help="Output safe E1 equiv_spec JSON (default: <ws>/state/e1_safe_equiv_spec.json)")
    p_pe1.set_defaults(func=cmd_probe_e1)

    p_e1 = sub.add_parser(
        "init-e1-branch",
        help="Tag current sealed E0 winner (`ako-e0-sealed`) and switch to independent Git branch `ako/e1-opt`",
    )
    p_e1.add_argument("--workspace", default=".")
    p_e1.add_argument("--base-ref", default="HEAD", help="Git ref/commit of sealed E0 winner (default: HEAD)")
    p_e1.add_argument("--branch", default="ako/e1-opt", help="Independent Git branch name for E1 iterations")
    p_e1.add_argument(
        "--worktree-dir",
        default=None,
        help="Optional separate Git worktree directory for `ako/e1-opt` so the sealed E0 workspace stays untouched",
    )
    p_e1.add_argument("--equiv-scan-json", default=None)
    p_e1.add_argument("--e1-probe-json", default=None, help="Optional e1_sensitivity_probe.json from `probe-e1`")
    p_e1.add_argument("--out", default=None)
    p_e1.set_defaults(func=cmd_init_e1_branch)

    p_app = sub.add_parser("apply-step", help="Write step K from E0 trunk or E1 branch candidate queue into solution/")
    p_app.add_argument("--workspace", default=".")
    p_app.add_argument("--queue", default=None)
    p_app.add_argument("--tier", choices=("auto", "E0", "E1"), default="auto")
    p_app.add_argument("--step", type=int, required=True)
    p_app.set_defaults(func=cmd_apply_step)

    p_rep = sub.add_parser(
        "report",
        help="Build cross-linked Deliverable A (All-in-One HWPERF HTML) + Deliverable B (8-section AKO Summary HTML)",
    )
    p_rep.add_argument("--workspace", default=".")
    p_rep.add_argument("--e1-workspace", default=None, help="Optional `ako/e1-opt` branch worktree directory to merge into Deliverable B")
    p_rep.add_argument("--base-build", default=None)
    p_rep.add_argument("--e0-build", default=None, help="Optional E0 sealed winner build dir when reporting from E1 branch")
    p_rep.add_argument("--final-build", default=None)
    p_rep.add_argument("--out-dir", default=None)
    p_rep.add_argument("--out-html", default=None)
    p_rep.add_argument("--out-summary-html", default=None, help="Output path for Deliverable B 8-section summary HTML")
    p_rep.add_argument("--no-summary-html", action="store_true", default=False, help="Skip generating Deliverable B summary HTML")
    p_rep.add_argument(
        "--no-export-recipes",
        action="store_true",
        default=False,
        help="Skip automatic export-recipes --tier accepted --merge into the shared global KB",
    )
    p_rep.add_argument("--oe-bucket-dir", default=None)
    p_rep.add_argument("--verify-playwright", action="store_true")
    p_rep.set_defaults(func=cmd_report)

    p_exp = sub.add_parser(
        "export-recipes",
        help="Export zero-agent deterministic HBM reproduction recipes (<model>__<tier>.{yaml,sh} + index.json)",
    )
    p_exp.add_argument("--workspace", default=".", help="Single AKO workspace directory (default: .)")
    p_exp.add_argument("--workspaces", default=None, help="Comma-separated list of AKO workspaces for batch export")
    p_exp.add_argument("--e1-workspace", default=None, help="Optional `ako/e1-opt` branch worktree directory")
    p_exp.add_argument("--e0-ref", default=None, help="Optional Git ref for E0 solution snapshot (default: ako-e0-sealed)")
    p_exp.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for self-contained recipes package (default: auto-resolved global KB when omitted or 'auto')",
    )
    p_exp.add_argument("--tier", choices=("accepted", "e0", "e0_pfir", "e1", "all"), default="accepted")
    p_exp.add_argument("--allow-mock", action="store_true", default=False)
    p_exp.add_argument("--bundle-source-bc", action="store_true", default=False)
    p_exp.add_argument("--bundle-ref-hbm", action="store_true", default=False)
    p_exp.add_argument("--bundle-converted-bc", action="store_true", default=False)
    p_exp.add_argument("--oe-source-uri", default=None)
    p_exp.add_argument(
        "--merge",
        action="store_true",
        default=False,
        help="Incrementally merge exported recipes into existing <out-dir>/index.json knowledge base",
    )
    p_exp.add_argument(
        "--no-global-kb",
        action="store_true",
        default=False,
        help="Skip automatic mirror-merge of ACCEPTED non-mock recipes into the shared global KB",
    )
    p_exp.set_defaults(func=cmd_export_recipes)

    p_reg = sub.add_parser(
        "register-recipe",
        help="Register verified E0/E1 winner(s) from a JSON manifest into the shared KB (for AIDI / hbdk-model-opt / custom workspaces)",
    )
    p_reg.add_argument("--manifest", required=True, help="Path to single recipe manifest JSON or {\"recipes\": [...]} batch manifest")
    p_reg.add_argument(
        "--out-dir",
        default=None,
        help="Target KB directory (default: auto-resolved global KB via AKO_RECIPE_KB / ~/.ako/config.json)",
    )
    p_reg.add_argument("--allow-mock", action="store_true", default=False, help="Offline test only: allow mock=True manifest")
    p_reg.add_argument("--bundle-source-bc", action="store_true", default=False)
    p_reg.add_argument("--bundle-ref-hbm", action="store_true", default=False)
    p_reg.add_argument("--no-global-kb", action="store_true", default=False)
    p_reg.set_defaults(func=cmd_register_recipe)

    p_match = sub.add_parser(
        "match-recipe",
        help="Match a pre-convert QAT .bc against a multi-recipe KB (4-tier routing: STRICT_REPRO / RETRAIN_REPLAY / WARM_START_AKO / COLD_START_AKO)",
    )
    p_match.add_argument("--bc", required=True, help="Target pre-convert QAT .bc path")
    p_match.add_argument(
        "--kb",
        default=None,
        help="Multi-recipe KB directory or index.json path (default: auto-resolved global KB via AKO_RECIPE_KB / ~/.ako/config.json)",
    )
    p_match.add_argument("--march", default="nash-p", help="Target BPU march (default: nash-p)")
    p_match.add_argument("--allow-e1", action="store_true", default=False, help="Allow matching E1 recipes")
    p_match.add_argument("--allow-mock", action="store_true", default=False, help="Offline test only: include mock recipes")
    p_match.add_argument("--toolchain-digest", default=None, help="Optional toolchain_digest override for tie-breaking")
    p_match.add_argument("--top-k", type=int, default=5, help="Number of ranked candidates to return")
    p_match.add_argument("--out-json", default=None, help="Optional JSON report path")
    p_match.set_defaults(func=cmd_match_recipe)

    p_sync = sub.add_parser(
        "sync-kb",
        help="Inspect or synchronize the shared global AKO Recipe KB across OE-bucket, Docker container mirror, and local Mac",
    )
    p_sync.add_argument("--direction", choices=("pull", "push"), default="pull", help="Sync direction: pull from OE-bucket (default) or push to OE-bucket")
    p_sync.add_argument("--local-dir", default=None, help="Optional local mirror directory override")
    p_sync.add_argument("--canonical-dir", default=None, help="Optional canonical OE-bucket KB directory override")
    p_sync.add_argument("--remote-host", default=None, help="SSH host for Mac/offline sync (default: from ~/.ako/config.json or rtx5090)")
    p_sync.add_argument("--include-heavy", action="store_true", default=False, help="Also sync large .bc/.hbm sidecars (default: skip to keep mirrors lightweight)")
    p_sync.add_argument("--status", dest="show_status", action="store_true", default=False, help="Print resolved global KB status & recipe list without syncing")
    p_sync.set_defaults(func=cmd_sync_kb)

    p_portal = sub.add_parser(
        "kb-portal",
        help="Build/refresh the standalone interactive hviz HTML Management Portal (`kb_portal.html`) for the shared KB",
    )
    p_portal.add_argument("--kb", default=None, help="KB directory (default: auto-resolved global KB via kb_config.py)")
    p_portal.add_argument("--out", default=None, help="Output HTML path (default: <kb>/kb_portal.html)")
    p_portal.add_argument("--oe-uri", default=None, help="Explicit dmpv2://OE-bucket/... base URI for hviz links")
    p_portal.add_argument("--bump-rev", action="store_true", default=True, help="Write cache-busted kb_portal_r<N>.html + portal_latest.json (default: on)")
    p_portal.add_argument("--no-bump-rev", dest="bump_rev", action="store_false", help="Skip writing kb_portal_r<N>.html")
    p_portal.add_argument("--verify-hviz", action="store_true", default=False, help="Verify hviz static URL returns HTTP 200 OK")
    p_portal.add_argument("--apply-actions", default=None, help="Apply exported kb_review_actions_*.json (reviews & draft cards) before rebuilding")
    p_portal.add_argument("--no-mirror", action="store_true", default=False, help="Skip refreshing configured container mirror")
    p_portal.set_defaults(func=cmd_kb_portal)

    def _cmd_deep_explore(a: argparse.Namespace) -> None:
        from deep_explore.runner import DeepExploreConfig, DeepExploreRunner
        import build_deep_explore_report as _bder

        plan_doc: Dict[str, Any] = {}
        plan_p = os.path.join(os.path.abspath(a.workspace), "plan.json")
        if os.path.isfile(plan_p):
            try:
                plan_doc = json.load(open(plan_p, encoding="utf-8"))
            except Exception:
                plan_doc = {}
        eff_chip = str(a.chip or plan_doc.get("chip") or "j6p").strip()
        if a.core_num is not None:
            eff_core_num = int(a.core_num)
        else:
            locked_cores = plan_doc.get("cores")
            eff_core_num = max(1, len(locked_cores)) if isinstance(locked_cores, list) and locked_cores else 1

        cfg = DeepExploreConfig(
            workspace=a.workspace,
            budget_hours=float(a.budget_hours),
            max_trials=int(a.max_trials),
            target_mac_pct=float(a.target_mac_pct),
            plateau_waves=int(a.plateau_waves),
            chip=eff_chip,
            core_num=eff_core_num,
            allow_shared_boards=bool(a.allow_shared_boards),
            enable_e1_stage=bool(a.enable_e1_stage),
            enable_post_fold=bool(a.enable_post_fold),
            compile_jobs=int(a.jobs),
        )
        summary = DeepExploreRunner(config=cfg).run()
        out_html = a.out_html or os.path.join(os.path.abspath(a.workspace), "reports", "deep_explore_dashboard.html")
        _bder.generate_deep_explore_html(
            db_path=summary["db_path"],
            out_html=out_html,
            title=f"{os.path.basename(os.path.abspath(a.workspace))} · AKO v3.5 Deep-Explore",
            oe_bucket_dir=a.oe_bucket_dir,
        )

    p_deep = sub.add_parser(
        "deep-explore",
        help="AKO v3.5r2: Long-running autonomous multi-stage optimization engine (SQLite WAL + 4D Pareto + UCB1 + LOO)",
    )
    p_deep.add_argument("--workspace", default=".")
    p_deep.add_argument("--budget-hours", type=float, default=2.0)
    p_deep.add_argument("--max-trials", type=int, default=40)
    p_deep.add_argument("--target-mac-pct", type=float, default=55.0)
    p_deep.add_argument("--plateau-waves", type=int, default=3)
    p_deep.add_argument("--chip", default=None, help="Target chip override (default: inherit from <workspace>/plan.json, else j6p)")
    p_deep.add_argument("--core-num", type=int, default=None, help="Active core count override (default: inherit len(plan.json['cores']), else 1)")
    p_deep.add_argument("--allow-shared-boards", action="store_true", default=False)
    p_deep.add_argument("--enable-e1-stage", action="store_true", default=False)
    p_deep.add_argument("--enable-post-fold", action="store_true", default=False, help="Opt-in Stage 3.5 Post-Fold IR tail exploration (isolated e0_pfir track)")
    p_deep.add_argument("--jobs", type=int, default=16)
    p_deep.add_argument("--out-html", default=None)
    p_deep.add_argument("--oe-bucket-dir", default=None)
    p_deep.set_defaults(func=_cmd_deep_explore)

    def _cmd_hotspot_slice(a: argparse.Namespace) -> None:
        import hotspot_slice_loop as _hsl

        argv_s = ["--mac-waterfall", a.mac_waterfall, "--out-json", a.out_json, "--top-k", str(a.top_k)]
        if a.mac_shaped_prefixes:
            argv_s.extend(["--mac-shaped-prefixes", a.mac_shaped_prefixes])
        _hsl.main(argv_s)

    p_hsl = sub.add_parser(
        "hotspot-slice-loop",
        help="AKO v3.5r2 Phase 3A: Plan/verify hotspot subgraph slices with R-11 single-region warm-cache gate",
    )
    p_hsl.add_argument("--mac-waterfall", required=True)
    p_hsl.add_argument("--out-json", required=True)
    p_hsl.add_argument("--mac-shaped-prefixes", default=None)
    p_hsl.add_argument("--top-k", type=int, default=5)
    p_hsl.set_defaults(func=_cmd_hotspot_slice)

    def _cmd_pkg_gaps(a: argparse.Namespace) -> None:
        import compiler_gap_packager as _cgp

        argv_g = ["--mac-waterfall", a.mac_waterfall, "--out-dir", a.out_dir, "--model-name", a.model_name]
        if a.deep_explore_summary:
            argv_g.extend(["--deep-explore-summary", a.deep_explore_summary])
        _cgp.main(argv_g)

    p_gap = sub.add_parser(
        "package-compiler-gaps",
        help="AKO v3.5r2 Phase 3B: Generate unticked feature-flow spec.md drafts from detected compiler gaps",
    )
    p_gap.add_argument("--mac-waterfall", required=True)
    p_gap.add_argument("--out-dir", required=True)
    p_gap.add_argument("--model-name", default="model")
    p_gap.add_argument("--deep-explore-summary", default=None)
    p_gap.set_defaults(func=_cmd_pkg_gaps)

    import v4_cli_commands as _v4_cli
    _v4_cli.register_v4_subcommands(sub, legacy_export_fn=cmd_export_recipes)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
