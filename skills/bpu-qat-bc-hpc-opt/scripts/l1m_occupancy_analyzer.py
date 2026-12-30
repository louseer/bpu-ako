#!/usr/bin/env python3
"""
l1m_occupancy_analyzer.py — v3.2 Tri-Source Chip-Aware L1M Occupancy Closed-Loop
Analyzer & Prescription Generator for Horizon BPU (J6P nash-p, J6H nash-h, J6M nash-m & S6P nash-starry-p).

Joins three authoritative sources:
  1. `occ.json` from `bpu-onchip-mem-occupancy` (`l1m_max`, `ddr_st_act`, `l2m_max`,
     `l2m_ld`, `l2m_st` curves + `summary` + `segments`);
  2. `model-codegen-info.json` from `hbdk4.compiler.compile(..., enable_opt_info_dump=True)`
     (`opIds`, `validDoingOpsNum`, `tilingSnapshots`, `elapsedComputeCycles`,
     `elapsedDdrCycles`, `limitL1mByteSize`);
  3. Pre-convert QAT HBIR `.bc` (and optional converted backend `.bc`) for
     `#hbdk.track` (`Mod`, `OP`), `#hbdk.source_info` (`layerId`, `layerName`),
     and SSA consumer topological distance (`max_consumer_topo_distance`).

Enforces J6P 3-Tier On-Chip Memory Hierarchy Priority (Single-Core Execution):
  1. Tier-1 Primary Target — L1M (`8.0 MiB / core` fixed ultra-fast SRAM, compiler
     `limitL1mByteSize = 7,549,747 Bytes ≈ 7.20 MiB`): maximize L1M tile residency and
     eliminate premature low-watermark (`L1M_max < 5.5 MiB`) activation spills first!
  2. Tier-2 Spill Fallback — L2M (UCP boot-time static per-core allocation `[12, 0, 0, 12] MiB`,
     `24 MiB` total across 4 cores): strictly lock compilation `max_l2m_size` to the
     reference `.hbm`'s deployed quota (e.g. `12 MiB` on `core 0/3`, `0 MiB` on `core 1/2`),
     absorbs medium/long-lifetime skip tensors that cannot stay in L1M; also emits an
     optional system-level sweet-spot yield metric (`GB/s per MiB`) if UCP re-partitioning
     is later considered.
  3. Tier-3 Last Resort — External DDR: only true IO and capacity-exceeding tensors.

Classifies low-watermark activation spills (`L1M_max < 5.5 MiB`) into four actionable
buckets and emits L1M-first prescriptions (`MemorySpace.L1M` micro-blocks with
non-splitting `tiling=[(1, 1)]`, closed-loop no-halo tiling, and single-point `lg=60` tuning):
  - `SHORT_CHAIN_BREAK` (`topo_dist <= 60`, normal Conv/Eltwise premature group break)
    -> route to `MemorySpace.L1M` fine-grained block `HpcContext` (`<=8..12` Convs)
       or single-point `--sweep-lg 60` (`enable_hpc=True`, shared `--cache-dir`);
  - `BYPASS_OR_NO_HALO_TILING` (warp bypass or halo-free `1x1 Conv / Linear / Eltwise`
    over-tiled group) -> route to micro-block `HpcContext(MemorySpace.L1M)` or
    closed-loop no-halo tiling `N_new = max(1, ceil(N_cur * l1m_max_mb / 6.8))`
    (automatically blocks `3x3 / dwconv` spatial halo convolutions);
  - `LONG_SKIP_TO_L2M` (`topo_dist > 60` UNet/encoder-decoder long skip connections)
    -> forbid L1M `HpcContext` wrapping (would evict active tiles); let compiler place
       in the locked deployment L2M fallback quota before spilling to DDR;
  - `HARD_ZONE_OPERATOR_FUSION` (`a_hard_adj`: decomposed Softmax / LayerNorm / Warp /
    Attention SDPA adjacency) -> emit ranked hotspot cluster report for `bpu-ako-ab`
    Level A source fusion or HBDK lowering fusion.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from l2m_reuse_simulator import (  # noqa: E402
    DEFAULT_QUOTAS_MB,
    audit_l2m_buffer_reuse_and_marginal_quotas,
    extract_l2m_events_from_hbm_hwperf,
    print_l2m_reuse_report,
    reconstruct_l2m_buffer_lifetimes,
    run_l2m_reuse_analysis,
    simulate_l2m_quota_knapsack,
    summarize_l2m_temporal_vacancy,
)

__all__ = [
    "DEFAULT_QUOTAS_MB",
    "audit_deployment_l2m_quota",
    "audit_l2m_buffer_reuse_and_marginal_quotas",
    "classify_spill_and_prescribe",
    "compute_no_halo_closed_loop_tiling",
    "extract_l2m_events_from_hbm_hwperf",
    "parse_codegen_info",
    "parse_occupancy_payload",
    "print_analysis_report",
    "print_l2m_reuse_report",
    "reconstruct_l2m_buffer_lifetimes",
    "resolve_l1m_l2m_thresholds",
    "run_l2m_reuse_analysis",
    "run_tri_source_l1m_analysis",
    "simulate_l2m_quota_knapsack",
    "summarize_l2m_temporal_vacancy",
]

MIB = 1024 * 1024
SINGLE_CORE_L1M_CAP_MB = 8.0
SINGLE_CORE_L1M_COMPILER_LIMIT_BYTES = 7_549_747
CHIP_TOTAL_L2M_MB = 24.0
DEFAULT_UCP_BOOT_L2M_LAYOUT_MB = (12.0, 0.0, 0.0, 12.0)
DEFAULT_DEPLOY_L2M_MB = 12.0
FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB = 1.0

DEFAULT_LOW_WATERMARK_MB = 5.5
DEFAULT_TARGET_L1M_MB = 6.8
DEFAULT_LONG_SKIP_TOPO_DIST = 60

_J6M_CHIP_TOKENS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2"})
_J6H_CHIP_TOKENS = frozenset({"j6h", "nash-h", "nash_h", "b30h", "bpu_march_bpu30h"})
_S6P_CHIP_TOKENS = frozenset({"s6p", "nash-starry-p", "nash_starry_p", "starry-p", "b30gua", "bpu_march_bpu30gua"})
DEFAULT_J6H_UCP_BOOT_L2M_LAYOUT_MB = (12.0, 0.0, 12.0)


def resolve_l1m_l2m_thresholds(
    occ_summary: Optional[Dict[str, Any]] = None,
    chip: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve chip-specific L1M/L2M occupancy thresholds and capacities.

    Preserves J6P defaults (8 MiB L1M, 24 MiB L2M, 4 cores) when neither `chip` nor
    `occ_summary` identifies J6H (3 cores, 8 MiB L1M, 24 MiB L2M), J6M, or S6P.
    """
    summary = occ_summary if isinstance(occ_summary, dict) else {}
    raw_chip = chip
    if raw_chip is None:
        raw_chip = summary.get("chip") or summary.get("chip_key") or summary.get("march")
    norm = str(raw_chip or "").strip().lower()

    is_j6m = (
        norm in _J6M_CHIP_TOKENS
        or norm.startswith(("nash-m", "nash_m", "b30g2", "b30ga"))
    )
    is_j6h = (
        norm in _J6H_CHIP_TOKENS
        or norm.startswith(("nash-h", "nash_h", "b30h"))
    )
    is_s6p = (
        norm in _S6P_CHIP_TOKENS
        or norm.startswith(("nash-starry-p", "nash_starry_p", "b30gua"))
    )

    if not is_j6m and not is_j6h and not is_s6p:
        raw_l1m_cap = summary.get("l1m_cap_mb")
        if raw_l1m_cap is not None:
            try:
                if abs(float(raw_l1m_cap) - 6.0) <= 0.05:
                    is_j6m = True
            except (TypeError, ValueError):
                pass

    if is_j6m:
        return {
            "chip_key": "j6m",
            "num_cores": 1,
            "l1m_cap_mb": 6.0,
            "compiler_limit_mb": 5.40,
            "low_watermark_mb": 4.1,
            "target_l1m_mb": 5.1,
            "whole_chip_l2m_mb": 0.0,
            "default_deploy_l2m_mb": 0.0,
            "ucp_boot_layout_mb": (0.0,),
        }
    if is_j6h:
        return {
            "chip_key": "j6h",
            "num_cores": 3,
            "l1m_cap_mb": SINGLE_CORE_L1M_CAP_MB,
            "compiler_limit_mb": 7.2,
            "low_watermark_mb": DEFAULT_LOW_WATERMARK_MB,
            "target_l1m_mb": DEFAULT_TARGET_L1M_MB,
            "whole_chip_l2m_mb": CHIP_TOTAL_L2M_MB,
            "default_deploy_l2m_mb": DEFAULT_DEPLOY_L2M_MB,
            "ucp_boot_layout_mb": DEFAULT_J6H_UCP_BOOT_L2M_LAYOUT_MB,
        }
    if is_s6p:
        return {
            "chip_key": "s6p",
            "num_cores": 4,
            "l1m_cap_mb": 8.0,
            "compiler_limit_mb": 7.2,
            "low_watermark_mb": 5.5,
            "target_l1m_mb": 6.8,
            "whole_chip_l2m_mb": 12.0,
            "default_deploy_l2m_mb": 12.0,
            "ucp_boot_layout_mb": (12.0, 0.0, 0.0, 0.0),
        }
    return {
        "chip_key": "j6p",
        "num_cores": 4,
        "l1m_cap_mb": SINGLE_CORE_L1M_CAP_MB,
        "compiler_limit_mb": 7.2,
        "low_watermark_mb": DEFAULT_LOW_WATERMARK_MB,
        "target_l1m_mb": DEFAULT_TARGET_L1M_MB,
        "whole_chip_l2m_mb": CHIP_TOTAL_L2M_MB,
        "default_deploy_l2m_mb": DEFAULT_DEPLOY_L2M_MB,
        "ucp_boot_layout_mb": DEFAULT_UCP_BOOT_L2M_LAYOUT_MB,
    }

HARD_ZONE_NAME_TOKENS = (
    "softmax",
    "layernorm",
    "layer_norm",
    "rms_norm",
    "rmsnorm",
    "warp",
    "grid_sample",
    "attn",
    "attention",
    "sdpa",
)

HARD_ZONE_OP_NAMES = frozenset({
    "hbir.warp",
    "hbir.grid_sample",
    "hbir.softmax",
    "hbir.layernorm",
    "b30.warp",
    "b30vpu.warp",
    "b30vpu.layernorm_head",
})


def compute_no_halo_closed_loop_tiling(
    n_cur: int,
    l1m_max_mb: float,
    has_halo_conv: bool,
    target_l1m_mb: Optional[float] = None,
    chip: Optional[str] = None,
) -> Tuple[Optional[int], str]:
    """Compute closed-loop tile count `N_new = max(1, ceil(N_cur * l1m_max / target_l1m))`
    strictly gated on `has_halo_conv == False`.
    """
    if has_halo_conv:
        return None, "BLOCKED_SPATIAL_HALO_CONV"
    if n_cur <= 1:
        return 1, "ALREADY_SINGLE_TILE"
    eff_target = (
        float(target_l1m_mb)
        if target_l1m_mb is not None
        else float(resolve_l1m_l2m_thresholds(chip=chip)["target_l1m_mb"])
    )
    eff_l1m = max(0.25, min(float(l1m_max_mb), eff_target))
    n_new = max(1, int(math.ceil(float(n_cur) * eff_l1m / eff_target)))
    if n_new >= n_cur:
        return n_cur, "NO_REDUCTION_NEEDED"
    return n_new, "OK_NO_HALO_SCALED"


def audit_deployment_l2m_quota(
    configured_l2m_mb: Optional[float],
    target_deploy_l2m_mb: float = DEFAULT_DEPLOY_L2M_MB,
    observed_l2m_peak_mb: Optional[float] = None,
    l2m_traffic_mib: Optional[float] = None,
    latency_us: Optional[float] = None,
    ucp_boot_layout_mb: Optional[Sequence[float]] = None,
    chip: Optional[str] = None,
    whole_chip_l2m_mb: Optional[float] = None,
    l1m_cap_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Audit compiled L2M size against the model's locked UCP deployment quota (e.g. `12 MiB`
    on `core 0/3`, `0 MiB` on `core 1/2` under `[12, 0, 0, 12] MiB` boot config on J6P, or
    strictly `0 MiB` on J6M which has no physical L2M), while keeping L1M as Tier-1 primary SRAM.
    """
    th = resolve_l1m_l2m_thresholds(chip=chip)
    eff_chip_l2m = float(whole_chip_l2m_mb) if whole_chip_l2m_mb is not None else float(th["whole_chip_l2m_mb"])
    eff_l1m_cap = float(l1m_cap_mb) if l1m_cap_mb is not None else float(th["l1m_cap_mb"])
    eff_boot_layout = tuple(ucp_boot_layout_mb) if ucp_boot_layout_mb is not None else tuple(th["ucp_boot_layout_mb"])
    no_l2m = eff_chip_l2m <= 0.0
    if no_l2m:
        target_deploy_l2m_mb = 0.0
    target_bytes = int(round(target_deploy_l2m_mb * MIB))
    if no_l2m:
        if configured_l2m_mb is None:
            status = "MISMATCH_NO_L2M_HARDWARE"
            compliant = False
            reason = (
                f"J6M has no physical L2M (0 MiB); max_l2m_size=None is invalid and must be locked to 0."
            )
        elif configured_l2m_mb > 0.05:
            status = "OVER_DEPLOY_QUOTA"
            compliant = False
            reason = (
                f"Compiled L2M ({configured_l2m_mb:.2f} MiB) exceeds hardware capacity: "
                f"J6M has no physical L2M (must be 0 MiB / 0 B)."
            )
        else:
            status = "MATCHED_DEPLOY_QUOTA"
            compliant = True
            reason = (
                f"Compiled L2M (0.00 MiB / 0 B) matches J6M hardware "
                f"(Tier-1={eff_l1m_cap:g} MiB L1M, no physical L2M, Tier-2=DDR)."
            )
    elif configured_l2m_mb is None:
        status = "MISMATCH_UNBOUNDED_NONE"
        compliant = False
        reason = (
            f"max_l2m_size=None lets compiler search up to {eff_chip_l2m:.0f} MiB, "
            f"violating locked UCP deployment quota ({target_deploy_l2m_mb:.2f} MiB / {target_bytes} B)."
        )
    elif abs(configured_l2m_mb - target_deploy_l2m_mb) > 0.05:
        status = "OVER_DEPLOY_QUOTA" if configured_l2m_mb > target_deploy_l2m_mb else "UNDER_DEPLOY_QUOTA"
        compliant = False
        reason = (
            f"Compiled L2M ({configured_l2m_mb:.2f} MiB) does not match locked deployment quota "
            f"({target_deploy_l2m_mb:.2f} MiB / {target_bytes} B under UCP {list(eff_boot_layout)} MiB)."
        )
    else:
        status = "MATCHED_DEPLOY_QUOTA"
        compliant = True
        reason = (
            f"Compiled L2M ({configured_l2m_mb:.2f} MiB / {target_bytes} B) strictly matches "
            f"deployment quota (Tier-1={eff_l1m_cap:g} MiB L1M, Tier-2={target_deploy_l2m_mb:g} MiB L2M fallback, Tier-3=DDR)."
        )

    if observed_l2m_peak_mb is not None and observed_l2m_peak_mb > target_deploy_l2m_mb + 0.05:
        status = "OVER_DEPLOY_QUOTA_PEAK"
        compliant = False
        reason = (
            f"Observed L2M peak ({observed_l2m_peak_mb:.2f} MiB) exceeds deployment quota "
            f"({target_deploy_l2m_mb:.2f} MiB)."
        )

    sweet_spot: Dict[str, Any] = {
        "feishu_redline_gbps_per_mb": FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB,
    }
    if (
        not no_l2m
        and l2m_traffic_mib is not None
        and latency_us is not None
        and latency_us > 0
        and target_deploy_l2m_mb > 0
    ):
        total_bw_gbps = (l2m_traffic_mib * float(MIB)) / (latency_us * 1000.0)
        avg_yield = total_bw_gbps / target_deploy_l2m_mb
        sweet_spot["l2m_total_traffic_mib"] = round(l2m_traffic_mib, 2)
        sweet_spot["ddr_bw_avoided_gbps"] = round(total_bw_gbps, 2)
        sweet_spot["avg_yield_gbps_per_mb"] = round(avg_yield, 2)
        if observed_l2m_peak_mb is not None and observed_l2m_peak_mb <= 6.0 and target_deploy_l2m_mb >= 12.0:
            sweet_spot["system_repartition_advisory"] = (
                f"Peak L2M ({observed_l2m_peak_mb:.2f} MiB) <= 6.0 MiB: system UCP could optionally "
                f"donate 6.0 MiB to another core without losing L2M fallback traffic."
            )
        elif avg_yield < FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB and target_deploy_l2m_mb > 6.0:
            sweet_spot["system_repartition_advisory"] = (
                f"Avg L2M yield ({avg_yield:.2f} GB/s/MiB) < {FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB:.1f} "
                f"GB/s/MiB at {target_deploy_l2m_mb:.0f} MiB: compile stays locked at {target_deploy_l2m_mb:g} MiB "
                f"now, while 6 MiB is a candidate if system-level UCP re-allocation is later needed."
            )
        else:
            sweet_spot["system_repartition_advisory"] = (
                f"Keep locked {target_deploy_l2m_mb:g} MiB deployment quota "
                f"(avg yield {avg_yield:.2f} GB/s/MiB)."
            )

    mem_hierarchy = (
        f"L1M({eff_l1m_cap:g}MiB/core) -> DDR (no L2M)"
        if no_l2m
        else f"L1M({eff_l1m_cap:g}MiB/core) -> L2M(locked_deploy_quota) -> DDR"
    )
    return {
        "execution_mode": "single_core_serial",
        "memory_hierarchy": mem_hierarchy,
        "chip_total_l2m_mb": eff_chip_l2m,
        "ucp_boot_layout_mb": list(eff_boot_layout),
        "target_deploy_l2m_mb": round(target_deploy_l2m_mb, 3),
        "target_deploy_l2m_bytes": target_bytes,
        "configured_l2m_mb": configured_l2m_mb,
        "observed_l2m_peak_mb": observed_l2m_peak_mb,
        "compliant": compliant,
        "status": status,
        "required_max_l2m_size_bytes": target_bytes,
        "required_max_l2m_mb": round(target_deploy_l2m_mb, 3),
        "message": reason,
        "system_sweet_spot": sweet_spot,
    }


def parse_occupancy_payload(
    occ_path: str,
    low_watermark_mb: Optional[float] = None,
    target_deploy_l2m_mb: Optional[float] = None,
    chip: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse `bpu-onchip-mem-occupancy` JSON (`occ.json`) and quantify low-watermark DDR spills."""
    with open(occ_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data.get("summary", {})
    th = resolve_l1m_l2m_thresholds(occ_summary=summary, chip=chip)
    eff_low_watermark_mb = float(low_watermark_mb) if low_watermark_mb is not None else float(th["low_watermark_mb"])
    curves = data.get("curves", {})
    bin_us = float(data.get("bin_us", 50.0))
    l1m_max = [float(x) for x in curves.get("l1m_max", [])]
    ddr_st_act = [float(x) for x in curves.get("ddr_st_act", [])]
    l2m_max = [float(x) for x in curves.get("l2m_max", [])]
    l2m_ld = [float(x) for x in curves.get("l2m_ld", [])]
    l2m_st = [float(x) for x in curves.get("l2m_st", [])]

    # Curve values for bandwidth series are GB/s (1e9 B/s): bytes_in_bin = gbps * bin_us * 1000
    gbps_bin_to_mib = (bin_us * 1000.0) / float(MIB)
    total_spill_mib = 0.0
    low_45_mib = 0.0
    low_water_mib = 0.0
    mid_65_mib = 0.0
    high_65_mib = 0.0
    low_water_bins = 0
    spill_bins = 0

    n_bins = min(len(l1m_max), len(ddr_st_act))
    for idx in range(n_bins):
        st_val = ddr_st_act[idx]
        if st_val <= 0.0:
            continue
        mib = st_val * gbps_bin_to_mib
        lm = l1m_max[idx]
        total_spill_mib += mib
        spill_bins += 1
        if lm < 4.5:
            low_45_mib += mib
        if lm < eff_low_watermark_mb:
            low_water_mib += mib
            low_water_bins += 1
        elif lm < 6.5:
            mid_65_mib += mib
        else:
            high_65_mib += mib

    l2m_traffic_mib = (sum(l2m_ld) + sum(l2m_st)) * gbps_bin_to_mib if (l2m_ld or l2m_st) else 0.0

    segments_out: List[Dict[str, Any]] = []
    seg_l1m_by_prefix: Dict[str, float] = {}
    seg_spill_by_prefix: Dict[str, float] = {}
    seg_l1m_by_hier: Dict[str, float] = {}
    seg_spill_by_hier: Dict[str, float] = {}
    for seg in data.get("segments", []):
        seg_name = str(seg.get("seg", ""))
        st_mb = float(seg.get("ddr_st_act_mb") or 0.0)
        lm_mb = float(seg.get("l1m_max_mb") or summary.get("l1m_peak_mb") or 0.0)
        ld_act_mb = float(seg.get("ddr_ld_act_mb") or 0.0)
        l2m_st_mb = float(seg.get("l2m_st_mb") or 0.0)
        l2m_ld_mb = float(seg.get("l2m_ld_mb") or 0.0)
        segments_out.append({
            "seg": seg_name,
            "busy_us": float(seg.get("busy_us") or 0.0),
            "ddr_st_act_mb": round(st_mb, 3),
            "ddr_ld_act_mb": round(ld_act_mb, 3),
            "l1m_max_mb": round(lm_mb, 3),
            "l1m_avg_mb": round(float(seg.get("l1m_avg_mb") or 0.0), 3),
            "l2m_st_mb": round(l2m_st_mb, 3),
            "l2m_ld_mb": round(l2m_ld_mb, 3),
        })
        norm_tokens = [t.strip() for t in seg_name.replace("/", ".").split(".") if t.strip()]
        if norm_tokens and norm_tokens[0].lower() not in ("io", "input-output", "other"):
            hier_key = ".".join(norm_tokens)
            seg_l1m_by_hier[hier_key] = max(seg_l1m_by_hier.get(hier_key, 0.0), lm_mb)
            seg_spill_by_hier[hier_key] = seg_spill_by_hier.get(hier_key, 0.0) + st_mb
        for tok in norm_tokens:
            if tok.lower() not in ("io", "input-output", "other"):
                seg_l1m_by_prefix[tok] = max(seg_l1m_by_prefix.get(tok, 0.0), lm_mb)
                seg_spill_by_prefix[tok] = seg_spill_by_prefix.get(tok, 0.0) + st_mb

    cfg_l2m = summary.get("l2m_cap_mb")
    eff_target_l2m = (
        target_deploy_l2m_mb
        if target_deploy_l2m_mb is not None
        else (float(cfg_l2m) if cfg_l2m is not None else float(th["default_deploy_l2m_mb"]))
    )
    obs_l2m_peak = max(l2m_max) if l2m_max else summary.get("l2m_peak_mb")
    lat_us = float(summary.get("latency_us") or 0.0)
    l2m_audit = audit_deployment_l2m_quota(
        configured_l2m_mb=float(cfg_l2m) if cfg_l2m is not None else (0.0 if th["whole_chip_l2m_mb"] <= 0.0 else None),
        target_deploy_l2m_mb=eff_target_l2m,
        observed_l2m_peak_mb=float(obs_l2m_peak) if obs_l2m_peak is not None else None,
        l2m_traffic_mib=l2m_traffic_mib,
        latency_us=lat_us,
        chip=th["chip_key"],
        whole_chip_l2m_mb=th["whole_chip_l2m_mb"],
        l1m_cap_mb=th["l1m_cap_mb"],
    )

    low_pct = (100.0 * low_water_mib / total_spill_mib) if total_spill_mib > 1e-9 else 0.0
    return {
        "label": summary.get("label", os.path.basename(occ_path)),
        "chip_key": th["chip_key"],
        "latency_us": lat_us,
        "bin_us": bin_us,
        "n_bins": n_bins,
        "l1m_cap_mb": float(summary.get("l1m_cap_mb") or th["l1m_cap_mb"]),
        "l1m_avg_mb": float(summary.get("l1m_avg_mb") or 0.0),
        "l1m_p95_mb": float(summary.get("l1m_p95_mb") or 0.0),
        "l1m_peak_mb": float(summary.get("l1m_peak_mb") or 0.0),
        "l2m_avg_mb": float(summary.get("l2m_avg_mb") or 0.0),
        "l2m_peak_mb": float(obs_l2m_peak or 0.0),
        "l2m_traffic_mib": round(l2m_traffic_mib, 3),
        "spill_total_mib": round(total_spill_mib, 3),
        "spill_lt_4_5_mib": round(low_45_mib, 3),
        "spill_low_watermark_mib": round(low_water_mib, 3),
        "spill_low_watermark_pct": round(low_pct, 2),
        "spill_5_5_to_6_5_mib": round(mid_65_mib, 3),
        "spill_ge_6_5_mib": round(high_65_mib, 3),
        "low_watermark_threshold_mb": eff_low_watermark_mb,
        "low_watermark_bins": low_water_bins,
        "active_spill_bins": spill_bins,
        "segments": segments_out,
        "seg_l1m_by_hier": seg_l1m_by_hier,
        "seg_spill_by_hier": seg_spill_by_hier,
        "seg_l1m_by_token": seg_l1m_by_prefix,
        "seg_spill_by_token": seg_spill_by_prefix,
        "l2m_quota_audit": l2m_audit,
    }


def parse_codegen_info(codegen_path: str, max_lg_param: Optional[int] = None) -> Dict[str, Any]:
    """Parse `model-codegen-info.json` emitted with `enable_opt_info_dump=True`."""
    with open(codegen_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    func_infos = data.get("funcInfos") or []
    if not func_infos:
        return {"func_name": "", "lg_count": 0, "layer_groups": [], "capped_lg_count": 0}

    fi = func_infos[0]
    blocks = fi.get("blockInfos") or [[]]
    raw_lgs = blocks[0] if blocks else []

    layer_groups: List[Dict[str, Any]] = []
    max_valid_doing = 0
    total_ddr_cycles = 0
    total_comp_cycles = 0

    for idx, entry in enumerate(raw_lgs):
        cs = entry.get("codegenSnapshot", {})
        sched = cs.get("scheduleSnapshot", {})
        tiling_snaps = cs.get("tilingSnapshots") or []
        tiling_axes = [
            {"axis": int(t.get("axis", 0)), "number": int(t.get("number", 1))}
            for t in tiling_snaps
            if isinstance(t, dict) and isinstance(t.get("number"), int)
        ]
        n_tiles = 1
        for t in tiling_axes:
            n_tiles *= max(1, t["number"])
        valid_doing = int(cs.get("validDoingOpsNum") or 0)
        max_valid_doing = max(max_valid_doing, valid_doing)
        ddr_c = int(cs.get("elapsedDdrCycles") or 0)
        comp_c = int(cs.get("elapsedComputeCycles") or 0)
        total_ddr_cycles += ddr_c
        total_comp_cycles += comp_c
        op_ids = [int(x) for x in (entry.get("opIds") or [])]

        layer_groups.append({
            "lg_idx": idx,
            "op_ids": op_ids,
            "op_id_count": len(op_ids),
            "valid_doing_ops": valid_doing,
            "elapsed_compute_cycles": comp_c,
            "elapsed_ddr_cycles": ddr_c,
            "ddr_to_compute_ratio": round(ddr_c / max(comp_c, 1), 4),
            "limit_l1m_bytes": int(sched.get("limitL1mByteSize") or SINGLE_CORE_L1M_COMPILER_LIMIT_BYTES),
            "keep_l1m_config": int((cs.get("choiceConfig") or {}).get("keepL1mConfig") or 0),
            "tiling_axes": tiling_axes,
            "total_tile_count": n_tiles,
        })

    inferred_cap = max_lg_param if max_lg_param is not None else (max_valid_doing if max_valid_doing >= 16 else None)
    capped_lgs = [
        lg["lg_idx"]
        for lg in layer_groups
        if inferred_cap is not None and lg["valid_doing_ops"] >= inferred_cap
    ]

    return {
        "func_name": str(fi.get("funcName", "")),
        "model_hash": str(data.get("modelHash", "")),
        "lg_count": len(layer_groups),
        "max_valid_doing_ops": max_valid_doing,
        "inferred_lg_cap": inferred_cap,
        "capped_lg_count": len(capped_lgs),
        "capped_lg_indices": capped_lgs,
        "total_ddr_cycles": total_ddr_cycles,
        "total_compute_cycles": total_comp_cycles,
        "layer_groups": layer_groups,
    }


def extract_bc_topology_profile(
    qat_bc_path: str,
    conv_bc_path: Optional[str] = None,
    long_skip_topo_dist: int = DEFAULT_LONG_SKIP_TOPO_DIST,
) -> Dict[str, Any]:
    """Extract per-module/per-op topological consumer distances, halo flags, and hard-zone flags."""
    from hbdk4.compiler import load
    from qat_bc_graph_passes import _is_pure_const_val, parse_track_source_info
    from qat_bc_hpc_editor import has_spatial_halo_conv

    qat_mod = load(qat_bc_path)
    qat_ops = list(qat_mod.functions[0].op.regions[0].blocks[0].operations)
    pos_of = {op: idx for idx, op in enumerate(qat_ops)}
    const_memo: Dict[Any, bool] = {}

    non_const_rank: Dict[int, int] = {}
    rk = 0
    for idx, op in enumerate(qat_ops):
        is_c = len(op.results) == 1 and _is_pure_const_val(op.results[0], const_memo)
        if not is_c and op.name not in ("hbir.constant", "func.return", "hbir.info"):
            non_const_rank[idx] = rk
            rk += 1

    mod_stats: Dict[str, Dict[str, Any]] = {}
    long_skip_producers: List[Dict[str, Any]] = []

    for idx, op in enumerate(qat_ops):
        if idx not in non_const_rank:
            continue
        info = parse_track_source_info(op)
        mod = info["mod"]
        prefix = ".".join(mod.split(".")[:3]) if mod else "<no_mod>"
        st = mod_stats.setdefault(
            prefix,
            {
                "mod_prefix": prefix,
                "qat_op_begin": idx,
                "qat_op_end": idx + 1,
                "op_count": 0,
                "conv_count": 0,
                "has_halo_conv": False,
                "has_hard_op": False,
                "max_consumer_topo_distance": 0,
                "long_skip_out_count": 0,
            },
        )
        st["qat_op_begin"] = min(st["qat_op_begin"], idx)
        st["qat_op_end"] = max(st["qat_op_end"], idx + 1)
        st["op_count"] += 1
        if op.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"):
            st["conv_count"] += 1
            if has_spatial_halo_conv([op]):
                st["has_halo_conv"] = True
        low_mod = (mod + " " + info["op_tag"] + " " + op.name).lower()
        if op.name in HARD_ZONE_OP_NAMES or any(tok in low_mod for tok in HARD_ZONE_NAME_TOKENS):
            st["has_hard_op"] = True

        src_rk = non_const_rank[idx]
        max_dist = 0
        goes_to_return = False
        for res in op.results:
            for use in res.uses:
                u_op = use.owner
                if u_op.name == "func.return":
                    goes_to_return = True
                    continue
                u_idx = pos_of.get(u_op)
                if u_idx is not None and u_idx in non_const_rank:
                    max_dist = max(max_dist, non_const_rank[u_idx] - src_rk)
        st["max_consumer_topo_distance"] = max(st["max_consumer_topo_distance"], max_dist)
        if max_dist > long_skip_topo_dist and not goes_to_return:
            st["long_skip_out_count"] += 1
            long_skip_producers.append({
                "qat_op_idx": idx,
                "op_name": op.name,
                "mod": mod,
                "mod_prefix": prefix,
                "consumer_topo_distance": max_dist,
                "shape": str(op.results[0].type) if op.results else "",
            })

    # Optional walked-op map on converted backend BC so `model-codegen-info.json` `opIds` resolve to exact `Mod`
    walked_conv_map: Dict[int, Dict[str, Any]] = {}
    if conv_bc_path and os.path.isfile(conv_bc_path):
        conv_mod = load(conv_bc_path)
        walked: List[Any] = []

        def _walk(o: Any) -> None:
            walked.append(o)
            for reg in o.regions:
                for blk in reg.blocks:
                    for sub in blk.operations:
                        _walk(sub)

        for top_op in conv_mod.functions[0].op.regions[0].blocks[0].operations:
            _walk(top_op)

        for w_idx, w_op in enumerate(walked):
            inf = parse_track_source_info(w_op)
            walked_conv_map[w_idx] = {
                "op_name": w_op.name,
                "mod": inf["mod"],
                "mod_prefix": ".".join(inf["mod"].split(".")[:3]) if inf["mod"] else "",
                "layer_id": inf["layer_id"],
                "layer_name": inf["layer_name"],
            }

    return {
        "qat_total_ops": len(qat_ops),
        "qat_non_const_ops": rk,
        "module_profiles": mod_stats,
        "long_skip_producers": long_skip_producers,
        "walked_conv_map": walked_conv_map,
    }


def classify_spill_and_prescribe(
    mod_prefix: str,
    l1m_max_mb: float,
    spill_mib: float,
    has_hard_op: bool,
    has_halo_conv: bool,
    max_consumer_topo_distance: int,
    n_cur_tiles: int = 1,
    valid_doing_ops: int = 0,
    lg_cap: Optional[int] = None,
    deploy_l2m_mb: Optional[float] = None,
    low_watermark_mb: Optional[float] = None,
    long_skip_topo_dist: int = DEFAULT_LONG_SKIP_TOPO_DIST,
    target_l1m_mb: Optional[float] = None,
    chip: Optional[str] = None,
    whole_chip_l2m_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify a spilling module/LG into one of the 4 v3.2 categories and emit an L1M-first prescription."""
    th = resolve_l1m_l2m_thresholds(chip=chip)
    eff_l1m_cap = float(th["l1m_cap_mb"])
    eff_whole_l2m = float(whole_chip_l2m_mb) if whole_chip_l2m_mb is not None else float(th["whole_chip_l2m_mb"])
    eff_deploy_l2m = float(deploy_l2m_mb) if deploy_l2m_mb is not None else float(th["default_deploy_l2m_mb"])
    eff_low_wm = float(low_watermark_mb) if low_watermark_mb is not None else float(th["low_watermark_mb"])
    eff_target_l1m = float(target_l1m_mb) if target_l1m_mb is not None else float(th["target_l1m_mb"])
    is_low_water = l1m_max_mb < eff_low_wm

    if has_hard_op:
        category = "HARD_ZONE_OPERATOR_FUSION"
        action = (
            "Do NOT wrap in manual 4D HpcContext (Forbidden Zone). Route hotspot cluster to "
            "`bpu-ako-ab` Level A PyTorch/plugin operator fusion (e.g. fused Attention/LayerNorm/GridSample) "
            "or HBDK backend lowering pass."
        )
        recipe_hint = {"lever": "level_a_or_backend_fusion", "allow_manual_hpc": False}
    elif max_consumer_topo_distance > long_skip_topo_dist:
        if eff_whole_l2m <= 0.0:
            category = "LONG_SKIP_DDR_NO_L2M"
            action = (
                f"Long-range skip tensor (topo_distance={max_consumer_topo_distance} > {long_skip_topo_dist}): "
                f"J6M has no physical L2M (0 MiB). Forbid L1M Mega-HPC wrapping (prevents evicting active tiles "
                f"from {eff_l1m_cap:g} MiB L1M); keep skip tensor in DDR or compress channel/precision "
                f"(never suggest L2M fallback)."
            )
            recipe_hint = {
                "lever": "ddr_skip_keep_or_compress",
                "allow_l1m_hpc": False,
                "has_l2m": False,
                "locked_deploy_l2m_mb": 0.0,
            }
        else:
            category = "LONG_SKIP_TO_L2M"
            action = (
                f"Long-range skip tensor (topo_distance={max_consumer_topo_distance} > {long_skip_topo_dist}): "
                f"forbid L1M Mega-HPC wrapping (prevents evicting active tiles from {eff_l1m_cap:g} MiB L1M); "
                f"let compiler spill-fallback into locked deployment L2M (`--max-l2m-mb {eff_deploy_l2m:g}`) before DDR."
            )
            recipe_hint = {
                "lever": "l2m_spill_fallback_only",
                "allow_l1m_hpc": False,
                "locked_deploy_l2m_mb": eff_deploy_l2m,
            }
    elif not has_halo_conv and n_cur_tiles > 1 and is_low_water:
        n_new, tile_status = compute_no_halo_closed_loop_tiling(
            n_cur=n_cur_tiles,
            l1m_max_mb=l1m_max_mb,
            has_halo_conv=False,
            target_l1m_mb=eff_target_l1m,
        )
        category = "BYPASS_OR_NO_HALO_TILING"
        action = (
            f"Halo-free low-watermark tiling spill (`L1M_max={l1m_max_mb:.2f} MiB < {eff_low_wm:.1f} MiB`): "
            f"force `MemorySpace.L1M` micro-block `HpcContext` or closed-loop tile scaling "
            f"`N_cur={n_cur_tiles} -> N_new={n_new}` ({tile_status}) to fill {eff_l1m_cap:g} MiB L1M."
        )
        recipe_hint = {
            "lever": "l1m_micro_block_or_no_halo_tiling",
            "mod_prefix": mod_prefix,
            "memory": "L1M",
            "tiling_n_cur": n_cur_tiles,
            "tiling_n_new": n_new,
            "tiling_status": tile_status,
        }
    else:
        category = "SHORT_CHAIN_BREAK"
        hit_cap_note = (
            f" (hits `max_layer_group_size={lg_cap}` ceiling)"
            if (lg_cap is not None and valid_doing_ops >= lg_cap)
            else ""
        )
        tiling_guard = (
            " Spatial 3x3/dwconv halo detected -> explicit spatial `tiling_infos` strictly blocked."
            if has_halo_conv
            else ""
        )
        action = (
            f"Short-range premature LG break (`topo_distance={max_consumer_topo_distance} <= {long_skip_topo_dist}`"
            f"{hit_cap_note}): bind fine-grained `MemorySpace.L1M` `block_partition` (`<=8..12` Convs, "
            f"with non-splitting `tiling=[(1, 1)]` when differentiating L1M vs L2M) or test single-point "
            f"`--sweep-lg 60` with `enable_hpc=True` and shared `--cache-dir`.{tiling_guard}"
        )
        recipe_hint = {
            "lever": "l1m_block_hpc_or_sweep_lg60",
            "mod_prefix": mod_prefix,
            "memory": "L1M",
            "block_partition": True,
            "max_convs_per_block": 8,
            "tiling": [(1, 1)],
            "explicit_spatial_tiling_allowed": not has_halo_conv,
        }

    return {
        "mod_prefix": mod_prefix,
        "category": category,
        "low_watermark": is_low_water,
        "l1m_max_mb": round(l1m_max_mb, 3),
        "spill_mib": round(spill_mib, 3),
        "has_hard_op": has_hard_op,
        "has_halo_conv": has_halo_conv,
        "max_consumer_topo_distance": max_consumer_topo_distance,
        "n_cur_tiles": n_cur_tiles,
        "valid_doing_ops": valid_doing_ops,
        "action": action,
        "recipe_hint": recipe_hint,
    }


def run_tri_source_l1m_analysis(
    qat_bc_path: str,
    occ_path: Optional[str] = None,
    codegen_path: Optional[str] = None,
    conv_bc_path: Optional[str] = None,
    ref_hbm_path: Optional[str] = None,
    configured_l2m_mb: Optional[float] = None,
    target_deploy_l2m_mb: Optional[float] = None,
    max_lg_param: Optional[int] = None,
    low_watermark_mb: Optional[float] = None,
    target_l1m_mb: Optional[float] = None,
    long_skip_topo_dist: int = DEFAULT_LONG_SKIP_TOPO_DIST,
    hbm_path: Optional[str] = None,
    hwperf_log_path: Optional[str] = None,
    perf_json_path: Optional[str] = None,
    sim_l2m_quotas_mb: Sequence[float] = DEFAULT_QUOTAS_MB,
    chip: Optional[str] = None,
) -> Dict[str, Any]:
    """Run end-to-end tri-source chip-aware L1M Occupancy + locked deployment L2M fallback analysis."""
    occ_raw_summary: Dict[str, Any] = {}
    if occ_path and os.path.isfile(occ_path):
        try:
            with open(occ_path, "r", encoding="utf-8") as f:
                occ_raw_summary = (json.load(f) or {}).get("summary", {}) or {}
        except (OSError, ValueError):
            occ_raw_summary = {}

    th = resolve_l1m_l2m_thresholds(occ_summary=occ_raw_summary, chip=chip)
    eff_low_wm = float(low_watermark_mb) if low_watermark_mb is not None else float(th["low_watermark_mb"])
    eff_target_l1m = float(target_l1m_mb) if target_l1m_mb is not None else float(th["target_l1m_mb"])
    eff_whole_l2m = float(th["whole_chip_l2m_mb"])

    if ref_hbm_path and os.path.isfile(ref_hbm_path) and target_deploy_l2m_mb is None:
        from qat_bc_graph_passes import inspect_reference_hbm

        ref_info = inspect_reference_hbm(ref_hbm_path)
        target_deploy_l2m_mb = float(ref_info.get("l2m_mib", th["default_deploy_l2m_mb"]))

    eff_deploy_l2m_mb = (
        0.0
        if eff_whole_l2m <= 0.0
        else (float(target_deploy_l2m_mb) if target_deploy_l2m_mb is not None else float(th["default_deploy_l2m_mb"]))
    )

    bc_prof = extract_bc_topology_profile(
        qat_bc_path=qat_bc_path,
        conv_bc_path=conv_bc_path,
        long_skip_topo_dist=long_skip_topo_dist,
    )
    mod_profiles = bc_prof["module_profiles"]
    walked_map = bc_prof["walked_conv_map"]

    occ_summary: Optional[Dict[str, Any]] = None
    if occ_path and os.path.isfile(occ_path):
        occ_summary = parse_occupancy_payload(
            occ_path=occ_path,
            low_watermark_mb=eff_low_wm,
            target_deploy_l2m_mb=eff_deploy_l2m_mb,
            chip=th["chip_key"],
        )
        l2m_audit = occ_summary["l2m_quota_audit"]
    elif configured_l2m_mb is None:
        # F-10: Do NOT default unprovided configured_l2m_mb to eff_deploy_l2m_mb (would trivially report MATCHED).
        l2m_audit = audit_deployment_l2m_quota(
            configured_l2m_mb=None,
            target_deploy_l2m_mb=eff_deploy_l2m_mb,
            chip=th["chip_key"],
            whole_chip_l2m_mb=eff_whole_l2m,
            l1m_cap_mb=th["l1m_cap_mb"],
        )
        l2m_audit["status"] = "UNKNOWN_NOT_PROVIDED"
        l2m_audit["compliant"] = False
        l2m_audit["message"] = (
            "Neither --occ-json nor --configured-l2m-mb was provided; compiled L2M quota is unknown "
            f"(target deploy quota={eff_deploy_l2m_mb:.2f} MiB)."
        )
    else:
        l2m_audit = audit_deployment_l2m_quota(
            configured_l2m_mb=float(configured_l2m_mb),
            target_deploy_l2m_mb=eff_deploy_l2m_mb,
            chip=th["chip_key"],
            whole_chip_l2m_mb=eff_whole_l2m,
            l1m_cap_mb=th["l1m_cap_mb"],
        )

    cg_summary: Optional[Dict[str, Any]] = None
    lg_by_prefix: Dict[str, Dict[str, Any]] = {}
    ranked_lgs: List[Dict[str, Any]] = []
    if codegen_path and os.path.isfile(codegen_path):
        cg_summary = parse_codegen_info(codegen_path, max_lg_param=max_lg_param)
        for lg in cg_summary["layer_groups"]:
            prefixes: List[str] = []
            for oid in lg["op_ids"]:
                w = walked_map.get(oid)
                if w and w["mod_prefix"]:
                    prefixes.append(w["mod_prefix"])
            dom_prefix = max(set(prefixes), key=prefixes.count) if prefixes else "<unmapped_lg>"
            lg_enriched = dict(lg)
            lg_enriched["mod_prefix"] = dom_prefix
            ranked_lgs.append(lg_enriched)

            agg = lg_by_prefix.setdefault(
                dom_prefix,
                {"lg_count": 0, "ddr_cycles": 0, "comp_cycles": 0, "max_tiles": 1, "max_valid_doing": 0},
            )
            agg["lg_count"] += 1
            agg["ddr_cycles"] += lg["elapsed_ddr_cycles"]
            agg["comp_cycles"] += lg["elapsed_compute_cycles"]
            agg["max_tiles"] = max(agg["max_tiles"], lg["total_tile_count"])
            agg["max_valid_doing"] = max(agg["max_valid_doing"], lg["valid_doing_ops"])

        ranked_lgs.sort(key=lambda x: (-x["elapsed_ddr_cycles"], -x["ddr_to_compute_ratio"]))

    prescriptions: List[Dict[str, Any]] = []
    category_totals: Dict[str, Dict[str, Any]] = {}

    for prefix, mp in sorted(mod_profiles.items(), key=lambda kv: kv[1]["qat_op_begin"]):
        if prefix == "<no_mod>" or mp["op_count"] < 4:
            continue
        tokens = [t for t in prefix.split(".") if t]
        l1m_est = 4.5 if eff_l1m_cap_gt_6(th["l1m_cap_mb"]) else 3.4
        spill_est = 0.0
        if occ_summary is not None:
            # F-10: Exact / longest hierarchical prefix matching avoids both bag-of-tokens `min` false-zeros
            # and parent-sum `max` over-attribution.
            hier_l1m = occ_summary.get("seg_l1m_by_hier") or {}
            hier_sp = occ_summary.get("seg_spill_by_hier") or {}
            matched_hier_key: Optional[str] = None
            for depth_k in range(len(tokens), 0, -1):
                cand_k = ".".join(tokens[:depth_k])
                if cand_k in hier_sp or cand_k in hier_l1m:
                    matched_hier_key = cand_k
                    break
            if matched_hier_key is not None:
                l1m_est = float(hier_l1m.get(matched_hier_key, occ_summary["l1m_avg_mb"]))
                spill_est = float(hier_sp.get(matched_hier_key, 0.0))
            else:
                # Check if any finer child segment sits strictly underneath `prefix.`
                child_keys = [
                    k for k in hier_sp
                    if k == prefix or k.startswith(prefix + ".")
                ]
                if child_keys:
                    l1m_est = max(float(hier_l1m.get(k, 0.0)) for k in child_keys)
                    spill_est = sum(float(hier_sp.get(k, 0.0)) for k in child_keys)
                else:
                    # Fallback to deepest matching token (avoid min() collapsing real spill to 0.0)
                    tok_l1m = [occ_summary["seg_l1m_by_token"][t] for t in reversed(tokens) if t in occ_summary["seg_l1m_by_token"]]
                    tok_sp = [occ_summary["seg_spill_by_token"][t] for t in reversed(tokens) if t in occ_summary["seg_spill_by_token"]]
                    l1m_est = float(tok_l1m[0]) if tok_l1m else float(occ_summary["l1m_avg_mb"])
                    spill_est = float(tok_sp[0]) if tok_sp else 0.0

        lg_agg = lg_by_prefix.get(prefix, {})
        presc = classify_spill_and_prescribe(
            mod_prefix=prefix,
            l1m_max_mb=l1m_est,
            spill_mib=spill_est,
            has_hard_op=mp["has_hard_op"],
            has_halo_conv=mp["has_halo_conv"],
            max_consumer_topo_distance=mp["max_consumer_topo_distance"],
            n_cur_tiles=int(lg_agg.get("max_tiles", 1)),
            valid_doing_ops=int(lg_agg.get("max_valid_doing", 0)),
            lg_cap=cg_summary["inferred_lg_cap"] if cg_summary else max_lg_param,
            deploy_l2m_mb=eff_deploy_l2m_mb,
            low_watermark_mb=eff_low_wm,
            long_skip_topo_dist=long_skip_topo_dist,
            target_l1m_mb=eff_target_l1m,
            chip=th["chip_key"],
            whole_chip_l2m_mb=eff_whole_l2m,
        )
        presc["qat_op_range"] = [mp["qat_op_begin"], mp["qat_op_end"]]
        presc["conv_count"] = mp["conv_count"]
        presc["lg_ddr_cycles"] = int(lg_agg.get("ddr_cycles", 0))
        prescriptions.append(presc)

        cat = presc["category"]
        ct = category_totals.setdefault(cat, {"module_count": 0, "conv_count": 0, "lg_ddr_cycles": 0})
        ct["module_count"] += 1
        ct["conv_count"] += mp["conv_count"]
        ct["lg_ddr_cycles"] += presc["lg_ddr_cycles"]

    prescriptions.sort(key=lambda x: (-x["lg_ddr_cycles"], -x["spill_mib"], -x["conv_count"]))

    l2m_reuse_audit: Optional[Dict[str, Any]] = None
    eff_eval_hbm = hbm_path or ref_hbm_path
    if eff_whole_l2m > 0.0:
        if eff_eval_hbm and hwperf_log_path and perf_json_path:
            l2m_reuse_audit = run_l2m_reuse_analysis(
                hbm_path=eff_eval_hbm,
                hwperf_log_path=hwperf_log_path,
                perf_json_path=perf_json_path,
                quotas_mb=sim_l2m_quotas_mb,
            )
        elif occ_path and os.path.isfile(occ_path):
            l2m_reuse_audit = run_l2m_reuse_analysis(
                occ_json_path=occ_path,
                quotas_mb=sim_l2m_quotas_mb,
            )

    return {
        "schema_version": "3.2",
        "chip_key": th["chip_key"],
        "thresholds": {
            "l1m_cap_mb": th["l1m_cap_mb"],
            "compiler_limit_mb": th["compiler_limit_mb"],
            "low_watermark_mb": eff_low_wm,
            "target_l1m_mb": eff_target_l1m,
            "whole_chip_l2m_mb": eff_whole_l2m,
        },
        "qat_bc": qat_bc_path,
        "conv_bc": conv_bc_path,
        "ref_hbm": ref_hbm_path,
        "occ_json": occ_path,
        "codegen_json": codegen_path,
        "l2m_quota_audit": l2m_audit,
        "l2m_reuse_audit": l2m_reuse_audit,
        "occupancy_summary": occ_summary,
        "codegen_summary": (
            {k: v for k, v in cg_summary.items() if k != "layer_groups"} if cg_summary else None
        ),
        "top_ddr_layer_groups": ranked_lgs[:20],
        "category_summary": category_totals,
        "long_skip_producers_top20": bc_prof["long_skip_producers"][:20],
        "prescriptions": prescriptions,
    }


def eff_l1m_cap_gt_6(cap_mb: float) -> bool:
    return float(cap_mb) > 6.5


def print_analysis_report(rep: Dict[str, Any], top_n: int = 15) -> None:
    l2m = rep["l2m_quota_audit"]
    th = rep.get("thresholds") or {}
    l1m_cap_label = f"{th.get('l1m_cap_mb', SINGLE_CORE_L1M_CAP_MB):g} MiB/Core"
    print(f"=== v3.2 Tri-Source {l1m_cap_label} L1M Occupancy & L2M Spill-Fallback Audit ===")
    print(f"Memory Hierarchy : {l2m['memory_hierarchy']}")
    print(f"L2M Deploy Quota : [{l2m['status']}] {l2m['message']}")
    sw = l2m.get("system_sweet_spot", {})
    if "system_repartition_advisory" in sw:
        print(f"System L2M Note  : {sw['system_repartition_advisory']}")

    l2m_reuse = rep.get("l2m_reuse_audit")
    if l2m_reuse and l2m_reuse.get("marginal_quota_curve_reuse"):
        print(
            f"L2M Reuse Audit  : lifetimes={l2m_reuse['n_write_lifetimes']:,d} | "
            f"load_ratio={l2m_reuse['aggregate_load_ratio']:.3f} | "
            f"1:1 pass-through={l2m_reuse['single_use_pct']:.1f}% | "
            f"UCP sweet-spot={l2m_reuse['recommended_ucp_sweet_spot_mb']:g} MiB"
        )

    occ = rep.get("occupancy_summary")
    if occ:
        print(
            f"Occupancy        : label={occ['label']} | lat={occ['latency_us']:.1f} us | "
            f"L1M avg/p95/peak={occ['l1m_avg_mb']:.2f}/{occ['l1m_p95_mb']:.2f}/{occ['l1m_peak_mb']:.2f} MiB | "
            f"L2M fallback peak={occ['l2m_peak_mb']:.2f} MiB"
        )
        print(
            f"Activation Spill : total={occ['spill_total_mib']:.2f} MiB | "
            f"low-watermark (<{occ['low_watermark_threshold_mb']:.1f} MiB)={occ['spill_low_watermark_mib']:.2f} MiB "
            f"({occ['spill_low_watermark_pct']:.1f}%) | >=6.5 MiB={occ['spill_ge_6_5_mib']:.2f} MiB"
        )

    cg = rep.get("codegen_summary")
    if cg:
        print(
            f"Codegen LGs      : total={cg['lg_count']} LGs | max_validDoingOps={cg['max_valid_doing_ops']} | "
            f"capped_at_limit={cg['capped_lg_count']} | ddr_cycles={cg['total_ddr_cycles']:,} | "
            f"comp_cycles={cg['total_compute_cycles']:,}"
        )

    print("\n--- 4-Class L1M Spill Prescription Summary ---")
    for cat, st in sorted(rep["category_summary"].items()):
        print(
            f"  {cat:28s}: modules={st['module_count']:3d} | convs={st['conv_count']:4d} | "
            f"lg_ddr_cycles={st['lg_ddr_cycles']:,}"
        )

    print(f"\n--- Top {top_n} Module Prescriptions (L1M-First) ---")
    for item in rep["prescriptions"][:top_n]:
        rng = item["qat_op_range"]
        print(
            f"  [{item['category']:27s}] {item['mod_prefix']:46s} "
            f"ops=[{rng[0]}..{rng[1]}) conv={item['conv_count']:3d} "
            f"topo={item['max_consumer_topo_distance']:4d} halo={str(item['has_halo_conv']):5s} "
            f"l1m={item['l1m_max_mb']:.2f}M"
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="v3.2 Tri-source chip-aware L1M Occupancy & locked deployment L2M fallback analyzer."
    )
    ap.add_argument("--bc", required=True, help="Input pre-convert QAT HBIR .bc")
    ap.add_argument("--conv-bc", default=None, help="Optional converted backend .bc for exact LG opId -> Mod mapping")
    ap.add_argument("--ref-hbm", default=None, help="Optional deployment reference .hbm to auto-lock L2M quota")
    ap.add_argument("--occ-json", default=None, help="Optional bpu-onchip-mem-occupancy occ.json")
    ap.add_argument("--codegen-json", default=None, help="Optional model-codegen-info.json (enable_opt_info_dump=True)")
    ap.add_argument("--chip", default=None, help="Target chip/march override (j6p, j6h/nash-h/b30h, j6m/nash-m/b30g2, s6p)")
    ap.add_argument("--target-deploy-l2m-mb", type=float, default=None, help="Locked deployment L2M quota in MiB (auto-detected from --ref-hbm when omitted)")
    ap.add_argument("--configured-l2m-mb", type=float, default=None, help="Configured max_l2m_size in MiB to audit")
    ap.add_argument("--max-lg", type=int, default=None, help="Known max_layer_group_size used during compile")
    ap.add_argument("--low-watermark-mb", type=float, default=None, help="Override L1M low-watermark threshold (auto: 4.1 J6M, 5.5 J6P/J6H/S6P)")
    ap.add_argument("--target-l1m-mb", type=float, default=None, help="Override target L1M fill MiB (auto: 5.1 J6M, 6.8 J6P/J6H/S6P)")
    ap.add_argument("--long-skip-topo-dist", type=int, default=DEFAULT_LONG_SKIP_TOPO_DIST)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out-json", default=None, help="Output JSON report path")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    rep = run_tri_source_l1m_analysis(
        qat_bc_path=args.bc,
        occ_path=args.occ_json,
        codegen_path=args.codegen_json,
        conv_bc_path=args.conv_bc,
        ref_hbm_path=args.ref_hbm,
        configured_l2m_mb=args.configured_l2m_mb,
        target_deploy_l2m_mb=args.target_deploy_l2m_mb,
        max_lg_param=args.max_lg,
        low_watermark_mb=args.low_watermark_mb,
        target_l1m_mb=args.target_l1m_mb,
        long_skip_topo_dist=args.long_skip_topo_dist,
        chip=args.chip,
    )
    print_analysis_report(rep, top_n=args.top)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"\nSaved L1M occupancy prescription report -> {args.out_json}")


if __name__ == "__main__":
    main()
