#!/usr/bin/env python3
"""Outer-loop Opportunity Triage & Registration helper for `bpu-ako-ab`.

Reads a baseline (or current best) `prof_summary.json`, optional decoded `hwperf` JSON,
and optional `occ.json` (`bpu-hwperf-analyzer` L1M/L2M occupancy output) to automatically
identify, classify, rank, and persist structured optimization opportunities into
`state/opportunities_r<N>.json` (and optionally append Markdown tables to `ITERATIONS.md`).

Four canonical opportunity categories:
  1. `TAE-idle`          — High TAE idle / gap ratio; clusters TAE gaps >= 30 us (< 200 us merge)
                           ranked by `gap_len * concurrent_unit_busy`.
  2. `TAE-efficiency`    — High TAE busy but low effective TOPS (`ops / TAE time` or low util).
  3. `memory-occupancy`  — High DDR traffic (`DDR_RATIO > 1.3` or high spill) while L1M/L2M
                           occupancy peak/avg is under-utilized (`L1M_peak < 5.5 MiB` etc.).
  4. `pipeline`          — TRANS / LDDR / STORE / VAE / VPU imbalance, idle bubbles, or CPU fallback.

Standard library only, Python 3.10+.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


TAE_GAP_MIN_US = 30.0
TAE_GAP_CLUSTER_DIST_US = 200.0
L1M_LOW_WATERMARK_MB = 5.5
L1M_CAP_MB = 8.0
AAE_SKEW_TRIGGER_RATIO = 2.0
AAE_SKEW_MIN_MAX_US = 500.0
AAE_EXPOSED_TRIGGER_US = 300.0
_AAE_SUB_RE = re.compile(r"^AAE([0-5])$", re.IGNORECASE)
_UNIT_NORM = {
    "LDDR": "LDDR", "LOAD": "LDDR", "LOAD0": "LDDR", "LOAD1": "LDDR", "LOAD2": "LDDR", "LOAD3": "LDDR",
    "STORE": "STORE", "STO": "STORE",
    "TRANS": "TRANS", "TAE": "TAE", "VAE": "VAE", "VPU": "VPU",
    "AAE": "AAE", "AAE0": "AAE", "AAE1": "AAE", "AAE2": "AAE", "AAE3": "AAE", "AAE4": "AAE", "AAE5": "AAE",
}


def _merge(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    out: List[List[float]] = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return [(x[0], x[1]) for x in out]


def _union_len(intervals: List[Tuple[float, float]]) -> float:
    return sum(b - a for a, b in _merge(intervals))


def _overlap_len(intervals: List[Tuple[float, float]], lo: float, hi: float) -> float:
    if hi <= lo or not intervals:
        return 0.0
    clipped = [(max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi]
    return _union_len(clipped)


def _subtract_intervals(
    base_ivs: List[Tuple[float, float]],
    mask_ivs: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    base = _merge(base_ivs)
    mask = _merge(mask_ivs)
    if not base or not mask:
        return base
    out: List[Tuple[float, float]] = []
    mi = 0
    for a, b in base:
        cur = a
        while mi < len(mask) and mask[mi][1] <= cur:
            mi += 1
        j = mi
        while j < len(mask) and mask[j][0] < b:
            ms, me = mask[j]
            if ms > cur:
                out.append((cur, min(ms, b)))
            cur = max(cur, me)
            if cur >= b:
                break
            j += 1
        if cur < b:
            out.append((cur, b))
    return out


def _extract_exposed_and_aae_from_decoded(decoded_doc: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float], float, float]:
    """Fallback calculation of `exposed_us` (`unit \\ TAE`) and 6-core AAE skew directly from
    decoded hwperf JSON when older `prof_summary.json` files lack v3.4 fields."""
    details = decoded_doc.get("details") or []
    if not details or not isinstance(details[0], list):
        return {}, {}, 0.0, 0.0
    unit_ivs: Dict[str, List[Tuple[float, float]]] = {}
    aae_sub_ivs: Dict[str, List[Tuple[float, float]]] = {}
    for r in details[0]:
        a = r.get("start_time (us)", r.get("start_time"))
        w = r.get("working_time (us)", r.get("working_time"))
        if a is None or w is None:
            continue
        s, e = float(a), float(a) + float(w)
        if e <= s:
            continue
        raw_u = str(r.get("inst_type") or "").strip()
        u = _UNIT_NORM.get(raw_u.upper(), raw_u.upper())
        unit_ivs.setdefault(u, []).append((s, e))
        m = _AAE_SUB_RE.match(raw_u)
        if m:
            aae_sub_ivs.setdefault(f"AAE{m.group(1)}", []).append((s, e))

    tae_iv = unit_ivs.get("TAE", [])
    exposed = {
        u: round(_union_len(_subtract_intervals(unit_ivs.get(u, []), tae_iv)), 3)
        for u in ("LDDR", "STORE", "TRANS", "VAE", "VPU", "AAE")
    }
    aae_total = round(_union_len(unit_ivs.get("AAE", [])), 3)
    aae_sub = (
        {f"AAE{i}": round(_union_len(aae_sub_ivs.get(f"AAE{i}", [])), 3) for i in range(6)}
        if aae_sub_ivs
        else {}
    )
    skew = 0.0
    if len(aae_sub) >= 2:
        vals = [v for v in aae_sub.values() if v >= 0.0]
        mx = max(vals) if vals else 0.0
        if mx > 0.0:
            med = float(statistics.median(vals))
            if med <= 1e-6:
                pos = [v for v in vals if v > 0.0]
                med = min(pos) if pos else 1.0
            skew = round(mx / max(med, 1.0), 3)
    return exposed, aae_sub, aae_total, skew


def _read_json(path: Optional[str]) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _find_tae_gap_clusters(decoded_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Scan core 0 decoded hwperf JSON for TAE idle gaps >= 30 us, cluster within < 200 us,
    and score each cluster by `idle_us * concurrent_non_tae_busy_ratio`."""
    details = decoded_doc.get("details") or []
    if not details or not isinstance(details[0], list):
        return []
    rows = details[0]
    tae_ivs: List[Tuple[float, float]] = []
    other_ivs: List[Tuple[float, float]] = []
    other_by_unit: Dict[str, List[Tuple[float, float]]] = {}
    max_end = 0.0
    for r in rows:
        a = r.get("start_time (us)", r.get("start_time"))
        w = r.get("working_time (us)", r.get("working_time"))
        if a is None or w is None:
            continue
        s, e = float(a), float(a) + float(w)
        if e <= s:
            continue
        if e > max_end:
            max_end = e
        u = str(r.get("inst_type") or "").upper()
        if u == "TAE":
            tae_ivs.append((s, e))
        else:
            other_ivs.append((s, e))
            other_by_unit.setdefault(u, []).append((s, e))
    if max_end <= 0.0:
        return []

    merged_tae = _merge(tae_ivs)
    raw_gaps: List[Tuple[float, float]] = []
    prev = 0.0
    for s, e in merged_tae:
        if s - prev >= TAE_GAP_MIN_US:
            raw_gaps.append((prev, s))
        prev = max(prev, e)
    if max_end - prev >= TAE_GAP_MIN_US:
        raw_gaps.append((prev, max_end))
    if not raw_gaps:
        return []

    # Cluster nearby gaps (< 200 us apart)
    clusters: List[List[Tuple[float, float]]] = [[raw_gaps[0]]]
    for g in raw_gaps[1:]:
        if g[0] - clusters[-1][-1][1] < TAE_GAP_CLUSTER_DIST_US:
            clusters[-1].append(g)
        else:
            clusters.append([g])

    ranked: List[Dict[str, Any]] = []
    for cl in clusters:
        c_lo, c_hi = cl[0][0], cl[-1][1]
        idle_us = sum(e - s for s, e in cl)
        conc_us = _overlap_len(other_ivs, c_lo, c_hi)
        unit_shares = {
            u: round(_overlap_len(ivs, c_lo, c_hi), 2)
            for u, ivs in other_by_unit.items()
        }
        dom_unit = max(unit_shares.items(), key=lambda kv: kv[1])[0] if unit_shares else "IDLE"
        score = idle_us * max(0.1, conc_us / max(c_hi - c_lo, 1e-6))
        ranked.append({
            "window_us": [round(c_lo, 2), round(c_hi, 2)],
            "gap_count": len(cl),
            "tae_idle_us": round(idle_us, 2),
            "concurrent_busy_us": round(conc_us, 2),
            "dominant_unit": dom_unit,
            "score": round(score, 2),
        })
    ranked.sort(key=lambda x: -x["score"])
    return ranked[:5]


def identify_opportunities(
    prof_summary: Dict[str, Any],
    occ_doc: Optional[Dict[str, Any]] = None,
    decoded_doc: Optional[Dict[str, Any]] = None,
    floor_doc: Optional[Dict[str, Any]] = None,
    round_num: int = 1,
    backend: str = "qat_bc",
    evidence_paths: Optional[Dict[str, str]] = None,
    l2_advice: Optional[Dict[str, Any]] = None,
    mac_waterfall: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Derive ranked Opportunity Register entries from measured prof / occ / decoded artifacts."""
    ev = evidence_paths or {}
    c0 = prof_summary.get("core0") or {}
    span_us = float(c0.get("span_us") or prof_summary.get("span_us") or 0.0)
    unit_pct = c0.get("unit_pct") or {}
    unit_us = c0.get("unit_busy_us") or {}
    ddr = prof_summary.get("ddr") or {}
    ddr_ratio = prof_summary.get("ddr_ratio")
    top_stages = prof_summary.get("top_stages") or []

    # AKO v3.4: Read `exposed_us` & 6-core `aae_sub_us`/`aae_skew_ratio` from prof_summary,
    # falling back seamlessly to `decoded_doc` when analyzing older prof_summary.json files.
    exposed_us = dict(c0.get("exposed_us") or {})
    aae_sub_us = dict(c0.get("aae_sub_us") or {})
    aae_total_us = float(c0.get("aae_total_us") or (c0.get("other_unit_busy_us") or {}).get("AAE") or 0.0)
    aae_skew_ratio = float(c0.get("aae_skew_ratio") or 0.0)
    if (not exposed_us or not aae_sub_us) and decoded_doc:
        dec_exp, dec_sub, dec_aae_tot, dec_skew = _extract_exposed_and_aae_from_decoded(decoded_doc)
        if not exposed_us:
            exposed_us = dec_exp
        if not aae_sub_us and dec_sub:
            aae_sub_us = dec_sub
        if aae_total_us <= 0.0 and dec_aae_tot > 0.0:
            aae_total_us = dec_aae_tot
        if aae_skew_ratio <= 0.0 and dec_skew > 0.0:
            aae_skew_ratio = dec_skew

    occ_sum = (occ_doc or {}).get("summary") or {}
    occ_segs = (occ_doc or {}).get("segments") or []

    tae_pct = float(unit_pct.get("TAE") or 0.0)
    tae_idle_pct = max(0.0, 100.0 - tae_pct)
    lddr_pct = float(unit_pct.get("LDDR") or 0.0)
    store_pct = float(unit_pct.get("STORE") or 0.0)
    trans_pct = float(unit_pct.get("TRANS") or 0.0)
    vae_pct = float(unit_pct.get("VAE") or 0.0)
    vpu_pct = float(unit_pct.get("VPU") or 0.0)
    idle_us = float(c0.get("idle_us") or 0.0)
    idle_pct = (100.0 * idle_us / span_us) if span_us > 0 else 0.0

    # Preferred layer order per backend (AKO v3.4):
    # qat_bc (no PyTorch export): d(BC_EQUIV) -> b(Compiler Presets + lg/balance) -> c(Spill-Gated HpcContext)
    # pytorch (with source):      a(PyTorch)  -> b(compile)    -> c(HpcContext) -> d(BC_EQUIV)
    is_qat = backend == "qat_bc"

    raw_opps: List[Dict[str, Any]] = []

    # 0a. MAC Waterfall Orthogonal Opportunities (`TAE-geom-pad` & `multicore-sync`, AKO v3.5r2)
    wf_wc = (mac_waterfall or {}).get("whole_chip") or {}
    wf_fac = wf_wc.get("factors_us") or {}
    wf_hotspots = (mac_waterfall or {}).get("top_hotspots") or []
    geom_loss_us = float(wf_fac.get("L_tae_geom_pad") or 0.0)
    mc_loss_us = float(wf_fac.get("L_multicore_sync_skew") or 0.0)
    eff_mac_pct = float(wf_wc.get("effective_mac_util_pct") or 0.0)

    if geom_loss_us >= max(200.0, span_us * 0.08):
        geom_hs = next((h for h in wf_hotspots if h.get("dominant_factor") == "L_tae_geom_pad"), None)
        loc_geom = str((geom_hs or {}).get("mod_prefix") or (geom_hs or {}).get("seg") or "tae_geom_hotspots")
        est_geom = round(min(span_us * 0.25, geom_loss_us * 0.35), 1)
        raw_opps.append({
            "type": "TAE-geom-pad",
            "location": loc_geom,
            "metric_before": (
                f"L_tae_geom_pad={geom_loss_us:.1f}us, effective_MAC_util={eff_mac_pct:.1f}% [measured]"
            ),
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "mac_waterfall.json",
            "hypothesis": (
                "TAE geometry/padding waste (4Hx16Wx8C/32K lane underfill or unaligned token shapes) "
                "reduces effective MAC utilization; apply E-TOKEN-2D-BALANCE / E-CHANNEL-PAD-ALIGN (d) "
                "and B4 CODEGEN_MAX_TILING_NUM / HBDK_I16F_CONV_WEIGHT_REUSE (b)."
            ),
            "candidate_layers": [
                "d (BC_EQUIV E-TOKEN-2D-BALANCE / E-CHANNEL-PAD-ALIGN / E-FUSE)",
                "b (Compiler Presets B1 + B4_MICROARCH_SPACE)",
                "c (Hotspot Slice Loop)",
            ],
            "estimated_gain_us": est_geom,
            "confidence": 0.84,
            "cost": 1.0,
            "exposed_us": geom_loss_us,
        })

    wf_n_cores = int((mac_waterfall or {}).get("n_cores") or 1)
    if wf_n_cores > 1 and mc_loss_us >= max(150.0, span_us * 0.05):
        est_mc = round(min(span_us * 0.22, mc_loss_us * 0.40), 1)
        raw_opps.append({
            "type": "multicore-sync",
            "location": "whole_chip_multicore_sync",
            "metric_before": f"L_multicore_sync_skew={mc_loss_us:.1f}us (n_cores={wf_n_cores}) [measured]",
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "mac_waterfall.json",
            "hypothesis": (
                "Multi-core barrier synchronization and tail skew stall non-bottleneck cores; "
                "apply B2_MULTICORE_SYNC_FA (HBDK_GENERAL_SYNC_ELIDE=1, HBDK_SYNC_ALLTOALL_NARROW=2, "
                "MAX_SYNC_LAYERS=120) while keeping HBDK_POST_SPLIT_GENERIC_FUSION off."
            ),
            "candidate_layers": [
                "b (Compiler Preset B2_MULTICORE_SYNC_FA + lg/balance)",
                "d (BC_EQUIV E-CSE / E-FUSE)",
            ],
            "estimated_gain_us": est_mc,
            "confidence": 0.86,
            "cost": 0.8,
            "exposed_us": mc_loss_us,
        })

    # 0. AAE-skew (AKO v3.4 high-confidence critical-path opportunity: 6-core AAE warp imbalance)
    aae_max_us = max((float(v) for v in aae_sub_us.values()), default=0.0)
    aae_exp_us = float(exposed_us.get("AAE") or 0.0)
    if (aae_skew_ratio >= AAE_SKEW_TRIGGER_RATIO and aae_max_us >= AAE_SKEW_MIN_MAX_US) or (
        aae_exp_us >= AAE_EXPOSED_TRIGGER_US
    ):
        med_sub = float(statistics.median(list(aae_sub_us.values()))) if aae_sub_us else 0.0
        est_aae_gain = round(max(aae_exp_us * 0.45, max(0.0, aae_max_us - med_sub) * 0.35), 1)
        sub_desc = (
            ", ".join(f"{k}={v:.0f}us" for k, v in sorted(aae_sub_us.items()) if v > 0.0)
            if aae_sub_us
            else f"AAE_total={aae_total_us:.1f}us"
        )
        raw_opps.append({
            "type": "AAE-skew",
            "location": "b30.warp / AAE0..AAE5",
            "metric_before": (
                f"AAE_skew={aae_skew_ratio:.2f}x (max={aae_max_us:.1f}us, exposed={aae_exp_us:.1f}us; {sub_desc}) [measured]"
            ),
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "prof_summary.json",
            "hypothesis": (
                "6-core AAE warp execution is heavily skewed onto 1-2 engines; enable "
                "DEV_B30_DISABLE_WARP_SPLIT_AT_HW=0 + HBDK_VPU_WARP2D_SI16_FAST=1 (Preset B1) "
                "and test balance=90 to spread warp across AAE0..AAE5."
            ),
            "candidate_layers": ["b (Compiler Preset B1: WARP_SPLIT_AT_HW=0 + balance=90)", "d (BC_EQUIV E-HOMOG-1D)"],
            "estimated_gain_us": est_aae_gain,
            "confidence": 0.90,
            "cost": 0.7,
            "exposed_us": aae_exp_us,
            "aae_skew_ratio": aae_skew_ratio,
        })

    # 1. TAE-idle
    gap_clusters = _find_tae_gap_clusters(decoded_doc or {})
    if span_us > 0 and (tae_idle_pct >= 35.0 or gap_clusters):
        top_cl_desc = (
            f"; top gap cluster {gap_clusters[0]['window_us']} ({gap_clusters[0]['tae_idle_us']} us, dom={gap_clusters[0]['dominant_unit']})"
            if gap_clusters
            else ""
        )
        layers = (
            ["d (BC_EQUIV)", "b (Compiler Presets B1/B2/B3 + lg/balance)", "c (Spill-Gated HpcContext)"]
            if is_qat
            else ["a (PyTorch)", "b (Compiler Presets + lg/balance)", "c (HpcContext)"]
        )
        non_tae_exp_sum = sum(float(exposed_us.get(u) or 0.0) for u in ("LDDR", "STORE", "TRANS", "VAE", "VPU", "AAE"))
        est_gain_us = (
            round(min(span_us * 0.22, non_tae_exp_sum * 0.25), 1)
            if non_tae_exp_sum > 0.0
            else round(span_us * min(0.18, tae_idle_pct / 500.0), 1)
        )
        exp_desc = f", exposed_sum={non_tae_exp_sum:.0f}us" if non_tae_exp_sum > 0.0 else ""
        raw_opps.append({
            "type": "TAE-idle",
            "location": top_stages[0]["stage"] if top_stages else "whole_graph",
            "metric_before": f"TAE_idle={tae_idle_pct:.1f}% (TAE_busy={tae_pct:.1f}%, span={span_us:.1f} us{exp_desc}){top_cl_desc} [measured]",
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "prof_summary.json",
            "hypothesis": (
                "TAE idle gaps dominate critical path due to dependency stalls / small layer groups / "
                "non-TAE frontend chains; eliminate redundant ops, apply B1/B2 Post-DP Coalesce + lg/balance grid."
            ),
            "candidate_layers": layers,
            "estimated_gain_us": est_gain_us,
            "confidence": 0.8 if gap_clusters else 0.65,
            "cost": 1.0,
            "gap_clusters": gap_clusters,
        })

    # 2. TAE-efficiency (high TAE busy, check effective TOPS vs floor)
    floor_comp = ((floor_doc or {}).get("aggregate") or {}).get("compute_floor_us")
    eff_ratio = (float(floor_comp) / max(float(unit_us.get("TAE") or 0.0), 1e-6)) if (floor_comp and unit_us.get("TAE")) else None
    if tae_pct >= 50.0 and (eff_ratio is None or eff_ratio < 0.65):
        eff_str = f", TAE_eff={eff_ratio*100:.1f}%" if eff_ratio is not None else ""
        layers = (
            ["d (BC_EQUIV E-FUSE/E-CSE)", "b (Compiler Presets B1/B2)", "c (Spill-Gated HpcContext)"]
            if is_qat
            else ["a (PyTorch fusion)", "b (compile)", "c (HpcContext)"]
        )
        est_gain_us = round(span_us * 0.08, 1) if span_us > 0 else 0.0
        raw_opps.append({
            "type": "TAE-efficiency",
            "location": top_stages[0]["stage"] if top_stages else "tae_hot_modules",
            "metric_before": f"TAE_busy={tae_pct:.1f}% ({float(unit_us.get('TAE') or 0.0):.1f} us){eff_str} [measured]",
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "prof_summary.json",
            "hypothesis": (
                "TAE is active but effective MAC utilization is low (small pointwise/sibling Linear/Conv1x1 "
                "or unmerged projections); fuse sibling 1x1/Linear projections and hoist loop-invariant ops."
            ),
            "candidate_layers": layers,
            "estimated_gain_us": est_gain_us,
            "confidence": 0.7,
            "cost": 1.2,
        })

    # 3. memory-occupancy (high DDR ratio / spill vs under-utilized L1M/L2M; ranked with exposed LDDR+STORE)
    l1m_peak = occ_sum.get("l1m_peak_mb")
    l1m_avg = occ_sum.get("l1m_avg_mb")
    spill_segs = [s for s in occ_segs if float(s.get("ddr_st_act_mb", s.get("ddr_act_store_mb", 0.0)) or 0.0) >= 0.5]
    mem_exp_us = float(exposed_us.get("LDDR") or 0.0) + float(exposed_us.get("STORE") or 0.0)
    high_ddr = (ddr_ratio is not None and float(ddr_ratio) >= 1.35) or lddr_pct >= 35.0 or store_pct >= 15.0 or bool(spill_segs) or mem_exp_us >= 400.0
    low_l1m = (l1m_peak is not None and float(l1m_peak) < L1M_LOW_WATERMARK_MB) or (l1m_avg is not None and float(l1m_avg) < 3.5)
    if high_ddr or low_l1m:
        ddr_mb = float(ddr.get("whole_chip_total_bytes") or ddr.get("total_bytes_per_core") or 0.0) / 1e6
        l1_str = f", L1M_avg/peak={l1m_avg}/{l1m_peak} MiB (cap {L1M_CAP_MB} MiB)" if l1m_peak is not None else ""
        exp_mem_s = f", exposed_LDDR+ST={mem_exp_us:.0f}us" if mem_exp_us > 0.0 else ""
        loc = (
            spill_segs[0].get("seg") or spill_segs[0].get("name")
            if spill_segs
            else (top_stages[0]["stage"] if top_stages else "ddr_spill_blocks")
        )
        layers = (
            ["d (BC_EQUIV E-CSE/E-FUSE)", "b (Compiler Presets B1/B2/B3 + lg/balance)", "c (Spill-Gated HpcContext L1M-first)"]
            if is_qat
            else ["a (PyTorch)", "b (Compiler Presets + lg/balance)", "c (HpcContext L1M-first)"]
        )
        est_gain_us = (
            round(min(span_us * 0.18, max(mem_exp_us * 0.35, span_us * 0.05)), 1)
            if (span_us > 0 and mem_exp_us > 0.0)
            else (round(span_us * min(0.15, max(0.05, (lddr_pct + store_pct) / 400.0)), 1) if span_us > 0 else 0.0)
        )
        raw_opps.append({
            "type": "memory-occupancy",
            "location": str(loc),
            "metric_before": (
                f"LDDR={lddr_pct:.1f}%, STORE={store_pct:.1f}%{exp_mem_s}, DDR={ddr_mb:.2f} MB, "
                f"DDR_RATIO={ddr_ratio if ddr_ratio is not None else 'na'}{l1_str} [measured]"
            ),
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "prof_summary.json",
            "hypothesis": (
                "High off-chip DDR traffic / activation spill while on-chip 8 MiB L1M is under-utilized; "
                "eliminate repeated reads via E-CSE/E-FUSE, apply B1/B2/B3 coalesce + OOO-load, and gate HpcContext on spill."
            ),
            "candidate_layers": layers,
            "estimated_gain_us": est_gain_us,
            "confidence": 0.85 if (high_ddr and low_l1m) else 0.72,
            "cost": 1.0,
            "exposed_us": mem_exp_us,
        })

    # 4. pipeline / other (TRANS / VAE / VPU / idle bubbles — ranked using exposed non-TAE time!)
    pipe_exp_map = {u: float(exposed_us.get(u) or 0.0) for u in ("TRANS", "VAE", "VPU")}
    pipe_exp_max = max(pipe_exp_map.values(), default=0.0)
    if trans_pct >= 12.0 or vae_pct >= 20.0 or vpu_pct >= 15.0 or idle_pct >= 15.0 or pipe_exp_max >= 300.0:
        drivers = [
            f"{k}={v:.1f}%" + (f"(exp={pipe_exp_map[k]:.0f}us)" if pipe_exp_map.get(k, 0.0) > 0.0 else "")
            for k, v in (("TRANS", trans_pct), ("VAE", vae_pct), ("VPU", vpu_pct))
            if v >= 12.0 or pipe_exp_map.get(k, 0.0) >= 300.0
        ]
        if idle_pct >= 15.0:
            drivers.append(f"idle={idle_pct:.1f}%")
        layers = (
            ["d (BC_EQUIV E-REDUND/E-BEV)", "b (Compiler Presets B1/B2 + balance)", "c (Pure-NHWC HpcContext)"]
            if is_qat
            else ["a (PyTorch)", "b (compile)", "c (HpcContext)"]
        )
        pipe_exp_sum = sum(pipe_exp_map.values())
        est_gain_us = (
            round(min(span_us * 0.16, max(pipe_exp_sum * 0.30, span_us * 0.04)), 1)
            if (span_us > 0 and pipe_exp_sum > 0.0)
            else (round(span_us * min(0.12, max(trans_pct, vae_pct, vpu_pct, idle_pct) / 300.0), 1) if span_us > 0 else 0.0)
        )
        raw_opps.append({
            "type": "pipeline",
            "location": top_stages[0]["stage"] if top_stages else "pipeline_hotspots",
            "metric_before": ", ".join(drivers) + " [measured]",
            "evidence": ", ".join(f"{k}={v}" for k, v in ev.items() if v) or "prof_summary.json",
            "hypothesis": (
                "Exposed layout round-trips (TRANS), redundant elementwise/clip/tile ops (VAE/VPU), or sync bubbles (idle) "
                "stall the critical path; run built-in E-BEV/E-REDUND passes and Preset B1/B2 graph cleanup."
            ),
            "candidate_layers": layers,
            "estimated_gain_us": est_gain_us,
            "confidence": 0.78 if pipe_exp_max >= 300.0 else 0.72,
            "cost": 0.9,
            "exposed_us": pipe_exp_sum,
        })

    # Rank by (estimated_gain * confidence / cost) descending and assign OPP-IDs
    raw_opps.sort(
        key=lambda o: (float(o["estimated_gain_us"]) * float(o["confidence"]) / max(float(o["cost"]), 0.1)),
        reverse=True,
    )
    out: List[Dict[str, Any]] = []
    for idx, opp in enumerate(raw_opps, 1):
        entry = dict(opp)
        entry["opp_id"] = f"O-R{round_num}-{idx:02d}"
        entry["round"] = round_num
        entry["status"] = "OPEN"
        entry["priority_score"] = round(
            float(opp["estimated_gain_us"]) * float(opp["confidence"]) / max(float(opp["cost"]), 0.1), 2
        )
        out.append(entry)

    if l2_advice and l2_advice.get("available"):
        import l2_kb_advisor as _l2
        out = _l2.attach_l2_cards_to_opportunities(out, l2_advice)
    return out


def render_opportunity_markdown(opps: List[Dict[str, Any]], round_num: int) -> str:
    lines = [
        f"## Opportunity Register (Round R{round_num})",
        "",
        "| OPP-ID | Round | Type | Location | Metric Before | Candidate Layers | Est. Gain (us) | Status |",
        "|--------|-------|------|----------|---------------|------------------|----------------|--------|",
    ]
    for o in opps:
        layers_s = " -> ".join(o.get("candidate_layers") or [])
        lines.append(
            f"| {o['opp_id']} | R{o['round']} | {o['type']} | {o['location']} | "
            f"{o['metric_before']} | {layers_s} | {o['estimated_gain_us']} [estimated] | {o['status']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default=".", help="AKO workspace directory")
    ap.add_argument("--prof-json", default=None, help="Path to prof_summary.json (auto-detects latest baseline/best if omitted)")
    ap.add_argument("--decoded-json", default=None, help="Optional median decoded hwperf JSON for TAE gap cluster scan")
    ap.add_argument("--occ-json", default=None, help="Optional occ.json from bpu-hwperf-analyzer")
    ap.add_argument("--mac-waterfall", default=None, help="Optional mac_waterfall_<label>.json from bpu-hwperf-analyzer")
    ap.add_argument("--round", type=int, default=1, help="Outer-loop round index (default: 1)")
    ap.add_argument("--kb", default=None, help="Optional global KB path for Layer-2 knowledge card retrieval")
    ap.add_argument("--family", default=None, help="Optional explicit KB family (e.g. dt_family, transformer_sdpa, bev_warp)")
    ap.add_argument("--no-l2-kb", action="store_true", default=False, help="Disable automatic Layer-2 knowledge card retrieval")
    ap.add_argument("--out-json", default=None, help="Output JSON path (default: <ws>/state/opportunities_r<N>.json)")
    ap.add_argument("--append-iterations", action="store_true", help="Append Opportunity Register table to ITERATIONS.md")
    args = ap.parse_args(argv)

    ws = os.path.abspath(args.workspace)
    plan = _read_json(os.path.join(ws, "plan.json"))
    floor_doc = _read_json(os.path.join(ws, "shared", "floor.json"))

    prof_path = args.prof_json
    if not prof_path:
        traj_root = os.path.join(ws, "trajectory")
        if os.path.isdir(traj_root):
            cands = sorted(
                os.path.join(traj_root, d, "prof_summary.json")
                for d in os.listdir(traj_root)
                if os.path.isfile(os.path.join(traj_root, d, "prof_summary.json"))
            )
            if cands:
                prof_path = cands[-1]
    if not prof_path or not os.path.isfile(prof_path):
        raise SystemExit("No prof_summary.json found; pass --prof-json or run scripts/bench.sh baseline first")

    prof_summary = _read_json(prof_path)
    occ_doc = _read_json(args.occ_json)
    decoded_doc = _read_json(args.decoded_json)
    mac_wf_doc = _read_json(args.mac_waterfall)

    # First derive raw opportunities so we know which bottlenecks to feed into L2 KB advisor
    opps = identify_opportunities(
        prof_summary=prof_summary,
        occ_doc=occ_doc,
        decoded_doc=decoded_doc,
        floor_doc=floor_doc,
        round_num=args.round,
        backend=str(plan.get("backend") or "qat_bc"),
        evidence_paths={
            "prof": prof_path,
            "occ": args.occ_json or "",
            "decoded": args.decoded_json or "",
            "mac_waterfall": args.mac_waterfall or "",
        },
        mac_waterfall=mac_wf_doc or None,
    )

    l2_advice: Optional[Dict[str, Any]] = None
    if not args.no_l2_kb:
        try:
            import compiler_presets as _cp
            import l2_kb_advisor as _l2

            sig = _cp.extract_model_signals(prof_summary=prof_summary)
            l2_advice = _l2.advise_from_l2_kb(
                kb_dir=args.kb,
                model_name=str(plan.get("exp") or os.path.basename(ws)),
                family=args.family,
                platform=str(plan.get("chip") or "J6P"),
                bottlenecks=[str(o.get("type") or "") for o in opps],
                signals=sig,
            )
            if l2_advice is not None and l2_advice.get("available"):
                opps = _l2.attach_l2_cards_to_opportunities(opps, l2_advice)
        except Exception:
            l2_advice = None

    out_json = args.out_json or os.path.join(ws, "state", f"opportunities_r{args.round}.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    payload = {
        "workspace": ws,
        "round": args.round,
        "backend": plan.get("backend") or "qat_bc",
        "source_prof": prof_path,
        "l2_kb_advice": l2_advice,
        "opportunities": opps,
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    md = render_opportunity_markdown(opps, args.round)
    if args.append_iterations:
        iter_md = os.path.join(ws, "ITERATIONS.md")
        with open(iter_md, "a", encoding="utf-8") as fh:
            fh.write("\n" + md)

    print(f"Identified {len(opps)} opportunities for Round R{args.round} -> {out_json}")
    for o in opps:
        print(f"  [{o['opp_id']}] {o['type']:16s} score={o['priority_score']:6.2f}  {o['metric_before']}")


if __name__ == "__main__":
    main()
