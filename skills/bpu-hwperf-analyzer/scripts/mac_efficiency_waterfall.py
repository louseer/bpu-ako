#!/usr/bin/env python3
"""Orthogonal 4-Factor MAC Efficiency Waterfall & Compiler-Gap Detector (AKO v3.5r2).

Implements the R-03 verified mathematical contract:
  1. Three-tier physical TAE peak denominators (`B30ConvConfig.cpp:314` + `ConvPatterns.cpp:1326`):
       - `int8`  (`si8 x si8`):   32.768 TOPS/GHz per core
       - `i16f`  (`si16 x si8`):  16.384 TOPS/GHz per core (Hi + Lo 2x physical INT8 conv)
       - `i16fw` (`si16 x si16`):  8.192 TOPS/GHz per core (4x physical INT8 conv)
  2. Disjoint timeline partition + sweep-line `1/k` Shapley concurrency apportionment:
       - `L_pure_bubble_us` is carved out FIRST as `|I_tae_idle \\ U_{u!=TAE} I_u|` so
         overlapping non-TAE engines never swallow true all-engine-idle bubbles.
       - Concurrent non-TAE intervals inside `I_tae_idle` receive exact `1/k` microsecond
         shares, guaranteeing exact microsecond conservation:
         `effective_ideal_mac_us + sum(factors_us.values()) == span_us` (< 1e-6 us).
  3. B30 `getKhwc()` hardware tile geometry efficiency calculator and compiler interface-gap
     detector (`gap-seed-i16f-hilo-weight-reuse`, `gap-seed-generic-fusion-multicore-tiling`).
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "ako-mac-waterfall-v1"
INT8_TOPS_PER_GHZ = 32.768
I16F_TOPS_PER_GHZ = 16.384
I16FW_TOPS_PER_GHZ = 8.192
DEFAULT_FREQ_HZ = 1_500_000_000
MIB_BYTES = 1024.0 * 1024.0
I16F_REREAD_GAP_RATIO = 1.35
LOW_GEOM_EFF_THRESHOLD = 0.60
MIN_TOKEN_BALANCE_LEN = 64
EPS_US = 1e-9

# B30ConvParam::getKhwc() parallelism modes: (mode_name, K, H, W, C)
B30_NORM_CONV_MODES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("1W_32K_4H_8W_4C", 32, 4, 8, 4),
    ("2W_16K_4H_16W_4C", 16, 4, 16, 4),
)
B30_DWS_CONV_MODES: Tuple[Tuple[str, int, int, int, int], ...] = (
    ("DWS_1W_8K_8H_8W_8C", 8, 8, 8, 8),
    ("DWS_2W_4K_8H_16W_4C", 4, 8, 16, 4),
)


def compute_three_tier_tops(
    freq_ghz: float,
    n_cores: int = 1,
    *,
    int8_tops_per_ghz: float = INT8_TOPS_PER_GHZ,
) -> Dict[str, float]:
    """Return physical TAE peak TOPS across `n_cores` for INT8, I16F, and I16FW."""
    cores = max(1, int(n_cores))
    f_ghz = max(0.1, float(freq_ghz))
    int8_per_ghz = float(int8_tops_per_ghz or INT8_TOPS_PER_GHZ)
    i16f_per_ghz = int8_per_ghz / 2.0
    i16fw_per_ghz = int8_per_ghz / 4.0
    return {
        "int8": round(int8_per_ghz * f_ghz * cores, 6),
        "int16": round(i16f_per_ghz * f_ghz * cores, 6),
        "i16f": round(i16f_per_ghz * f_ghz * cores, 6),
        "i16fw": round(i16fw_per_ghz * f_ghz * cores, 6),
    }


def _normalize_dtype_tier(raw_dtype: Optional[str]) -> str:
    dt = str(raw_dtype or "int8").strip().lower()
    if dt in ("i16fw", "int16xint16", "int16x16", "si16xsi16", "si16x16", "i16x16", "double_int16"):
        return "i16fw"
    if dt in ("int16", "i16f", "si16", "int16xint8", "int16x8", "si16xsi8", "si16x8", "i16x8", "fp16", "f16"):
        return "i16f"
    return "int8"


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping or touching `[start, end)` intervals cleanly without mutating input."""
    valid = sorted((float(s), float(e)) for s, e in intervals if float(e) - float(s) > EPS_US)
    if not valid:
        return []
    merged: List[Tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe + EPS_US:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def subtract_intervals(
    base: Sequence[Tuple[float, float]],
    cut: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Compute exact set difference `union(base) \\ union(cut)`."""
    m_base = merge_intervals(base)
    m_cut = merge_intervals(cut)
    if not m_base or not m_cut:
        return m_base
    out: List[Tuple[float, float]] = []
    j = 0
    for bs, be in m_base:
        cur = bs
        while j < len(m_cut) and m_cut[j][1] <= cur + EPS_US:
            j += 1
        k = j
        while k < len(m_cut) and m_cut[k][0] < be - EPS_US:
            cs, ce = m_cut[k]
            if cs > cur + EPS_US:
                out.append((cur, min(be, cs)))
            cur = max(cur, ce)
            if cur >= be - EPS_US:
                break
            k += 1
        if cur < be - EPS_US:
            out.append((cur, be))
    return out


def intersect_intervals(
    lhs: Sequence[Tuple[float, float]],
    rhs: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Compute exact intersection `union(lhs) n union(rhs)`."""
    a, b = merge_intervals(lhs), merge_intervals(rhs)
    out: List[Tuple[float, float]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi - lo > EPS_US:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def union_len(intervals: Sequence[Tuple[float, float]]) -> float:
    return sum(e - s for s, e in merge_intervals(intervals))


def exact_concurrency_apportion(
    idle_windows: Sequence[Tuple[float, float]],
    unit_intervals: Mapping[str, Sequence[Tuple[float, float]]],
) -> Tuple[Dict[str, float], float]:
    """Apportion `idle_windows` across concurrent non-TAE units via true O(N log N) event sweep-line (HWPERF-09).

    Returns `(shares_by_unit, pure_bubble_us)` where:
      `sum(shares_by_unit.values()) + pure_bubble_us == union_len(idle_windows)`.
    """
    shares: Dict[str, float] = {u: 0.0 for u in unit_intervals}
    m_idle = merge_intervals(idle_windows)
    if not m_idle:
        return shares, 0.0

    # Sweep events: `(timestamp, kind, delta)` where kind == -1 is idle window, kind >= 0 is unit index.
    unit_names = list(unit_intervals.keys())
    events: List[Tuple[float, int, int]] = []
    for s, e in m_idle:
        events.append((s, -1, 1))
        events.append((e, -1, -1))
    for u_idx, unit in enumerate(unit_names):
        c_ivs = intersect_intervals(m_idle, unit_intervals[unit])
        for s, e in c_ivs:
            events.append((s, u_idx, 1))
            events.append((e, u_idx, -1))

    if not events:
        return shares, 0.0

    events.sort(key=lambda item: item[0])
    idle_depth = 0
    unit_depth = [0] * len(unit_names)
    active_unit_indices: set[int] = set()
    pure_bubble = 0.0

    n_ev = len(events)
    idx = 0
    prev_t = events[0][0]
    while idx < n_ev:
        cur_t = events[idx][0]
        dt = cur_t - prev_t
        if dt > EPS_US and idle_depth > 0:
            n_act = len(active_unit_indices)
            if n_act == 0:
                pure_bubble += dt
            else:
                w = dt / float(n_act)
                for u_i in active_unit_indices:
                    shares[unit_names[u_i]] += w
        while idx < n_ev and events[idx][0] == cur_t:
            _, kind, delta = events[idx]
            if kind == -1:
                idle_depth += delta
            else:
                new_d = unit_depth[kind] + delta
                unit_depth[kind] = new_d
                if new_d > 0:
                    active_unit_indices.add(kind)
                else:
                    active_unit_indices.discard(kind)
            idx += 1
        prev_t = cur_t

    return shares, pure_bubble


def _align_up(val: int, align: int) -> int:
    return ((max(1, int(val)) + align - 1) // align) * align


def compute_b30_conv_geom_efficiency(
    h: int,
    w: int,
    k_out: int,
    c_in: int,
    *,
    is_dws: bool = False,
) -> Dict[str, Any]:
    """Compute B30 TAE hardware array geometric lane fill ratio from `B30ConvParam::getKhwc()`."""
    modes = B30_DWS_CONV_MODES if is_dws else B30_NORM_CONV_MODES
    eff_vol = float(max(1, h) * max(1, w) * max(1, k_out) * max(1, c_in))
    best_mode = modes[0][0]
    best_eff = 0.0
    mode_scores: Dict[str, float] = {}
    for m_name, pk, ph, pw, pc in modes:
        padded = float(
            _align_up(h, ph) * _align_up(w, pw) * _align_up(k_out, pk) * _align_up(c_in, pc)
        )
        eff = min(1.0, eff_vol / max(padded, 1.0))
        mode_scores[m_name] = round(eff, 4)
        if eff > best_eff:
            best_eff = eff
            best_mode = m_name

    suggested = None
    if not is_dws and (h == 1 or w == 1) and (h * w) >= MIN_TOKEN_BALANCE_LEN and best_eff < LOW_GEOM_EFF_THRESHOLD:
        suggested = "E-TOKEN-2D-BALANCE"
    elif not is_dws and (k_out % 32 != 0 or c_in % 4 != 0) and best_eff < LOW_GEOM_EFF_THRESHOLD:
        suggested = "E-CHANNEL-PAD-ALIGN"

    return {
        "shape_hwkc": [int(h), int(w), int(k_out), int(c_in)],
        "best_mode": best_mode,
        "best_eff": round(best_eff, 4),
        "modes": mode_scores,
        "suggested_pass": suggested,
    }


def _extract_core_unit_intervals(
    l1_payload: Mapping[str, Any],
    l2_payload: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, List[float], Dict[int, Dict[str, List[Tuple[float, float]]]], str]:
    n_cores = max(1, int(l1_payload.get("n_cores") or 1))
    l1_events = list(l1_payload.get("events") or [])
    raw_l2_events = list((l2_payload or {}).get("events") or [])
    l1_is_coarsened = any(int(ev.get("n") or 1) > 1 for ev in l1_events if isinstance(ev, Mapping))
    # Prefer high-resolution 1:1 ACU L2 events over coarsened L1 HTML visualization bars on 1-core
    # runs (and always fall back to L2 on stripped `debug=False` HBMs where L1 `events` is empty).
    use_l2 = bool(raw_l2_events) and (
        not l1_events or (n_cores == 1 and (l1_is_coarsened or len(raw_l2_events) > len(l1_events)))
    )
    l2_events = raw_l2_events if use_l2 else []
    units = list(
        ((l2_payload or {}).get("units") if use_l2 else None)
        or l1_payload.get("units")
        or ((l2_payload or {}).get("units") if raw_l2_events else None)
        or []
    )
    node_start = float(l1_payload.get("node_start") or 0.0)
    lat_us = float(
        l1_payload.get("latency_us")
        or ((l2_payload or {}).get("summary") or {}).get("latency_us")
        or 0.0
    )
    by_core: Dict[int, Dict[str, List[Tuple[float, float]]]] = {
        c: {u: [] for u in units} for c in range(n_cores)
    }
    core_max_end = [0.0] * n_cores

    if not use_l2:
        for ev in l1_events:
            c = int(ev.get("core") or 0)
            u_idx = int(ev.get("unit") or 0)
            if c < 0 or c >= n_cores or u_idx < 0 or u_idx >= len(units):
                continue
            s = max(0.0, float(ev.get("start") or 0.0) - node_start)
            e = max(s, float(ev.get("end") or 0.0) - node_start)
            if e - s > EPS_US:
                by_core[c][units[u_idx]].append((s, e))
                core_max_end[c] = max(core_max_end[c], e)

    # High-resolution L2 1:1 ACU disassembly events (`[unit_idx, seg_idx, start_us, end_us, ...]`).
    # Since L2 disassembly captures representative core 0 only, analyze timeline over eff_cores = 1
    # so unlogged cores 1..N-1 are never miscounted as 100% idle pure bubble!
    if l2_events:
        n_cores = 1
        by_core = {0: {u: [] for u in units}}
        core_max_end = [0.0]
        for ev2 in l2_events:
            if not isinstance(ev2, (list, tuple)) or len(ev2) < 4:
                continue
            u_idx = int(ev2[0])
            if u_idx < 0 or u_idx >= len(units):
                continue
            s = max(0.0, float(ev2[2]))
            e = max(s, float(ev2[3]))
            if e - s > EPS_US:
                by_core[0][units[u_idx]].append((s, e))
                core_max_end[0] = max(core_max_end[0], e)

    for c in range(n_cores):
        if core_max_end[c] <= EPS_US:
            core_max_end[c] = lat_us
    if lat_us > max(core_max_end, default=0.0):
        idx_max = core_max_end.index(max(core_max_end))
        core_max_end[idx_max] = lat_us
    return n_cores, core_max_end, by_core, ("l2_acu" if use_l2 else "l1_events")


def _compute_ideal_mac_us(
    segments: Sequence[Mapping[str, Any]],
    per_core_peaks: Mapping[str, float],
    n_cores: int,
) -> Tuple[float, float, float, Dict[str, float], bool]:
    """Sum exact per-core ideal MAC microseconds across segments using 3-tier denominators."""
    total_ops = 0.0
    equiv_int8_ops = 0.0
    tiers_acc = {"int8": 0.0, "i16f": 0.0, "i16fw": 0.0}
    has_tiers = False
    per_core_ideal = [0.0] * n_cores
    for seg in segments:
        tier = _normalize_dtype_tier(seg.get("tae_dtype"))
        peak_tops = per_core_peaks[tier]
        ops_core = seg.get("ops_core") or []
        tiers_core = seg.get("ops_by_tier_core") or []
        for c in range(n_cores):
            td = tiers_core[c] if c < len(tiers_core) else None
            if isinstance(td, Mapping) and any(float(td.get(k) or 0.0) > 0 for k in ("int8", "i16f", "i16fw")):
                for tk in ("int8", "i16f", "i16fw"):
                    tv = float(td.get(tk) or 0.0)
                    if tv > 0:
                        per_core_ideal[c] += tv / (per_core_peaks[tk] * 1e6)
            elif c < len(ops_core):
                val = ops_core[c]
                if isinstance(val, (int, float)) and val > 0:
                    per_core_ideal[c] += float(val) / (peak_tops * 1e6)
        wc_ops = seg.get("ops_wholechip")
        if isinstance(wc_ops, (int, float)) and wc_ops > 0:
            total_ops += float(wc_ops)
        eq_ops = seg.get("equiv_int8_ops_wholechip")
        if isinstance(eq_ops, (int, float)) and eq_ops > 0:
            equiv_int8_ops += float(eq_ops)
        twc = seg.get("ops_by_tier_wholechip")
        if isinstance(twc, Mapping):
            has_tiers = True
            for tk in ("int8", "i16f", "i16fw"):
                tiers_acc[tk] += float(twc.get(tk) or 0.0)
    mean_ideal = sum(per_core_ideal) / float(n_cores) if any(per_core_ideal) else 0.0
    return mean_ideal, total_ops, equiv_int8_ops, tiers_acc, has_tiers


def _extract_spill_ratios(l2_payload: Optional[Mapping[str, Any]]) -> Tuple[float, float, Optional[float]]:
    """Compute DDR-activation spill share out of total LOAD/STORE traffic (DDR + L2M — HWPERF-07)."""
    if not isinstance(l2_payload, Mapping):
        return 0.0, 0.0, None
    s = l2_payload.get("summary") or {}
    ld_tot = float(s.get("ddr_ld_total_mb") or 0.0) + float(s.get("l2m_ld_mb") or 0.0)
    st_tot = float(s.get("ddr_st_total_mb") or 0.0) + float(s.get("l2m_st_mb") or 0.0)
    ld_act = float(s.get("ddr_ld_act_mb") or 0.0)
    st_act = float(s.get("ddr_st_act_mb") or 0.0)
    ld_wt = s.get("ddr_ld_wt_mb")
    r_ld = min(1.0, max(0.0, ld_act / ld_tot)) if ld_tot > 0.0 else 0.0
    r_st = min(1.0, max(0.0, st_act / st_tot)) if st_tot > 0.0 else 0.0
    wt_mb = float(ld_wt) if isinstance(ld_wt, (int, float)) else None
    return r_ld, r_st, wt_mb


def _rank_segment_hotspots(
    segments: Sequence[Mapping[str, Any]],
    per_core_peaks: Mapping[str, float],
    top_k: int,
) -> List[Dict[str, Any]]:
    hotspots: List[Dict[str, Any]] = []
    for seg in segments:
        seg_name = str(seg.get("seg") or "unknown")
        tier = _normalize_dtype_tier(seg.get("tae_dtype"))
        peak_c = per_core_peaks[tier]
        busy_list = [float(x or 0.0) for x in (seg.get("busy_total") or [0.0])]
        wall_us = max(busy_list) if busy_list else max(0.0, float(seg.get("end") or 0.0) - float(seg.get("start") or 0.0))
        ub_list = seg.get("unit_busy_total") or [{}]
        tae_us = sum(float((ub or {}).get("TAE") or 0.0) for ub in ub_list) / float(max(1, len(ub_list)))
        tiers_core = seg.get("ops_by_tier_core") or []
        per_c_ideal: List[float] = []
        for td in tiers_core:
            if isinstance(td, Mapping) and any(float(td.get(k) or 0.0) > 0 for k in ("int8", "i16f", "i16fw")):
                per_c_ideal.append(
                    sum(
                        float(td.get(tk) or 0.0) / (per_core_peaks[tk] * 1e6)
                        for tk in ("int8", "i16f", "i16fw")
                        if float(td.get(tk) or 0.0) > 0
                    )
                )
        if per_c_ideal:
            ideal_us = sum(per_c_ideal) / float(len(per_c_ideal))
        else:
            ops_c = [float(x) for x in (seg.get("ops_core") or []) if isinstance(x, (int, float)) and x > 0]
            ideal_us = (sum(ops_c) / float(max(1, len(ops_c)))) / (peak_c * 1e6) if ops_c else 0.0
        eff_ideal = min(wall_us, ideal_us)
        loss_us = max(0.0, wall_us - eff_ideal)
        geom_loss = max(0.0, tae_us - eff_ideal)
        idle_loss = max(0.0, wall_us - tae_us)
        dom = "L_tae_geom_pad" if geom_loss >= idle_loss else "L_exposed_non_tae_non_spill"
        actions = (
            ["d_mac_shaping", "b_tiling_budget"]
            if dom == "L_tae_geom_pad"
            else ["b_large_lg_fusion", "c_slice_hpc"]
        )
        hotspots.append({
            "seg": seg_name,
            "mod_prefix": seg_name,
            "tae_dtype": tier,
            "wall_us": round(wall_us, 3),
            "tae_busy_us": round(tae_us, 3),
            "ideal_mac_us": round(ideal_us, 3),
            "loss_us": round(loss_us, 3),
            "eff_mac_util_pct": round(100.0 * eff_ideal / max(wall_us, EPS_US), 2) if wall_us > EPS_US else 0.0,
            "dominant_factor": dom,
            "shape_alerts": [],
            "recommended_actions": actions,
        })
    hotspots.sort(key=lambda r: -r["loss_us"])
    for idx, row in enumerate(hotspots[: max(1, int(top_k))], 1):
        row["rank"] = idx
    return hotspots[: max(1, int(top_k))]


def _detect_compiler_gaps(
    *,
    n_cores: int,
    actual_wt_mb: Optional[float],
    unique_weight_mb: Optional[float],
    multicore_sync_us: float,
    span_us: float,
) -> Tuple[List[Dict[str, Any]], Optional[float], Optional[float]]:
    gaps: List[Dict[str, Any]] = []
    reread_ratio: Optional[float] = None
    excess_wt_mb: Optional[float] = None
    if actual_wt_mb is not None and unique_weight_mb is not None and unique_weight_mb > 0.1:
        reread_ratio = round(actual_wt_mb / unique_weight_mb, 3)
        excess_wt_mb = round(max(0.0, actual_wt_mb - unique_weight_mb), 3)
        if reread_ratio >= I16F_REREAD_GAP_RATIO:
            ev_s = f"i16f_weight_reread_ratio={reread_ratio}x (excess={excess_wt_mb} MiB)"
            anc_s = "hbdk/lib/Conversion/HbirPartition/PostQuantPatterns/Int16ConvPatterns.cpp:218"
            gaps.append({
                "gap_id": "gap-seed-i16f-hilo-weight-reuse",
                "severity": "HIGH",
                "evidence": ev_s,
                "evidence_metric": ev_s,
                "target_cpp": anc_s,
                "hbdk_source_anchor": anc_s,
            })
    if n_cores > 1 and span_us > 0 and (multicore_sync_us / span_us) >= 0.12:
        ev_mc = f"multicore_sync_skew_us={multicore_sync_us:.1f} ({100.0*multicore_sync_us/span_us:.1f}%)"
        anc_mc = "hbdk/lib/Dialect/B30Fusion/Transforms/B30FusionMultiCoreLegalizePass.cpp:41"
        gaps.append({
            "gap_id": "gap-seed-generic-fusion-multicore-tiling",
            "severity": "MEDIUM",
            "evidence": ev_mc,
            "evidence_metric": ev_mc,
            "target_cpp": anc_mc,
            "hbdk_source_anchor": anc_mc,
        })
    return gaps, reread_ratio, excess_wt_mb


def analyze_mac_waterfall(
    l1_payload: Mapping[str, Any],
    l2_payload: Optional[Mapping[str, Any]] = None,
    *,
    unique_weight_mb: Optional[float] = None,
    top_k_hotspots: int = 20,
) -> Dict[str, Any]:
    """Compute exact orthogonal 4-factor MAC efficiency waterfall from L1 (+ optional L2) payload."""
    spec = l1_payload.get("chip_spec") or {}
    chip_key = str(spec.get("chip_key") or "j6p").lower()
    freq_hz = int(spec.get("freq_hz") or DEFAULT_FREQ_HZ)
    freq_ghz = float(freq_hz) / 1e9

    reported_n_cores = max(1, int(l1_payload.get("n_cores") or 1))
    n_cores, core_spans, by_core, timeline_source = _extract_core_unit_intervals(l1_payload, l2_payload)
    span_us = max(float(l1_payload.get("latency_us") or 0.0), max(core_spans, default=0.0))
    mean_core_span = sum(core_spans) / float(n_cores) if core_spans else span_us
    tail_skew_us = max(0.0, span_us - mean_core_span)

    int8_tops_per_ghz = float(spec.get("int8_tops_per_ghz") or INT8_TOPS_PER_GHZ)
    per_core_peaks = compute_three_tier_tops(
        freq_ghz=freq_ghz, n_cores=1, int8_tops_per_ghz=int8_tops_per_ghz
    )
    whole_peaks = compute_three_tier_tops(
        freq_ghz=freq_ghz, n_cores=reported_n_cores, int8_tops_per_ghz=int8_tops_per_ghz
    )
    segments = [dict(s) for s in (l1_payload.get("segments") or [])]
    l2_segs_by_name = (
        {str(s2.get("seg")): s2 for s2 in (l2_payload.get("segments") or [])}
        if isinstance(l2_payload, Mapping)
        else {}
    )
    for s1 in segments:
        s2_m = l2_segs_by_name.get(str(s1.get("seg")))
        if s2_m:
            ub_l = s1.get("unit_busy_total") or []
            has_tae = any(float((ub or {}).get("TAE") or 0.0) > 0 for ub in ub_l)
            if not has_tae and s2_m.get("unit_us"):
                s1["unit_busy_total"] = [dict(s2_m["unit_us"])]
                if s2_m.get("busy_us"):
                    s1["busy_total"] = [float(s2_m["busy_us"])]
    if not segments and isinstance(l2_payload, Mapping):
        for s2 in (l2_payload.get("segments") or []):
            ops_v = float(s2.get("ops_g") or 0.0) * 1e9
            ops_per_core = ops_v / float(reported_n_cores)
            segments.append({
                "seg": s2.get("seg") or "all",
                "tae_dtype": s2.get("tae_dtype") or "int8",
                "start": s2.get("t_start", 0.0),
                "end": s2.get("t_end", span_us),
                "busy_total": [float(s2.get("busy_us") or span_us)],
                "unit_busy_total": [dict(s2.get("unit_us") or {})],
                "ops_core": [ops_per_core] * reported_n_cores if ops_per_core > 0 else [],
                "ops_wholechip": ops_v,
            })
    # HWPERF-07: Preserve all reported cores in `_compute_ideal_mac_us` even when L2 ACU fallback
    # only captured core 0's timeline, and explicitly flag `core0_only=True` with skew caveat.
    core0_only = bool(reported_n_cores > 1 and n_cores == 1)
    ops_n_cores = reported_n_cores if core0_only else n_cores
    raw_ideal_us, defined_ops, equiv_int8_ops, tiers_acc, has_tiers = _compute_ideal_mac_us(
        segments, per_core_peaks, ops_n_cores
    )

    # Per-core exact timeline partition -> averaged across cores so identity holds exactly
    tae_busy_acc = 0.0
    pure_bubble_acc = 0.0
    unit_share_acc: Dict[str, float] = {}
    for c in range(n_cores):
        c_span = core_spans[c]
        tae_ivs = merge_intervals(by_core[c].get("TAE") or [])
        tae_busy_acc += union_len(intersect_intervals([(0.0, c_span)], tae_ivs))
        idle_ivs = subtract_intervals([(0.0, c_span)], tae_ivs)
        non_tae_map = {u: ivs for u, ivs in by_core[c].items() if u != "TAE"}
        shares, bubble = exact_concurrency_apportion(idle_ivs, non_tae_map)
        pure_bubble_acc += bubble
        for u, v in shares.items():
            unit_share_acc[u] = unit_share_acc.get(u, 0.0) + v

    tae_busy_mean = tae_busy_acc / float(n_cores)
    pure_bubble_mean = pure_bubble_acc / float(n_cores)
    mean_shares = {u: v / float(n_cores) for u, v in unit_share_acc.items()}

    r_ld_act, r_st_act, actual_wt_mb = _extract_spill_ratios(l2_payload)
    sync_us = mean_shares.get("SYNC", 0.0)
    ld_share = mean_shares.get("LOAD", 0.0) + mean_shares.get("LDDR", 0.0)
    st_share = mean_shares.get("STORE", 0.0)
    spill_us = ld_share * r_ld_act + st_share * r_st_act
    other_non_tae = sum(v for u, v in mean_shares.items() if u != "SYNC") - spill_us
    exposed_non_spill_us = max(0.0, other_non_tae + pure_bubble_mean)

    eff_ideal_us = min(tae_busy_mean, raw_ideal_us)
    geom_pad_us = max(0.0, tae_busy_mean - eff_ideal_us)
    mc_sync_skew_us = max(0.0, tail_skew_us + sync_us)

    factors_us = {
        "L_exposed_non_tae_non_spill": round(exposed_non_spill_us, 6),
        "L_spill_recompute": round(spill_us, 6),
        "L_tae_geom_pad": round(geom_pad_us, 6),
        "L_multicore_sync_skew": round(mc_sync_skew_us, 6),
    }
    dominant = max(factors_us.items(), key=lambda kv: kv[1])[0]
    breakdown = {u: round(v, 4) for u, v in sorted(mean_shares.items())}
    breakdown["PURE_BUBBLE"] = round(pure_bubble_mean, 4)

    gaps, reread_ratio, excess_wt_mb = _detect_compiler_gaps(
        n_cores=reported_n_cores,
        actual_wt_mb=actual_wt_mb,
        unique_weight_mb=unique_weight_mb,
        multicore_sync_us=mc_sync_skew_us,
        span_us=span_us,
    )
    hotspots = _rank_segment_hotspots(segments, per_core_peaks, top_k=top_k_hotspots)

    bpu_ops_eff = float(l1_payload.get("bpu_ops_effective") or 0.0)
    if bpu_ops_eff <= 0 and isinstance(l2_payload, Mapping):
        bpu_ops_eff = float((l2_payload.get("summary") or {}).get("total_ops_g") or 0.0) * 1e9
    eff_model_ops = bpu_ops_eff if bpu_ops_eff > 0 else defined_ops
    logical_tops = round(eff_model_ops / (span_us * 1e6), 3) if (eff_model_ops > 0 and span_us > EPS_US) else None
    equiv_tops = round(equiv_int8_ops / (span_us * 1e6), 3) if (equiv_int8_ops > 0 and span_us > EPS_US) else None

    whole_chip_obj: Dict[str, Any] = {
        "timeline_source": timeline_source,
        "core0_only": core0_only,
        "multicore_skew_caveat": (
            f"L2 ACU fallback captured core 0 only out of {reported_n_cores} reported cores; "
            "inter-core tail_skew_us may be understated."
            if core0_only
            else None
        ),
        "span_us": round(span_us, 6),
        "tae_busy_us": round(tae_busy_mean, 6),
        "ideal_mac_us": round(raw_ideal_us, 6),
        "effective_ideal_mac_us": round(eff_ideal_us, 6),
        "ideal_clamped": bool(raw_ideal_us > tae_busy_mean + 1e-3),
        "defined_ops": round(defined_ops, 1),
        "bpu_ops_effective": round(bpu_ops_eff, 1) if bpu_ops_eff > 0 else None,
        "equiv_int8_ops": round(equiv_int8_ops, 1) if equiv_int8_ops > 0 else None,
        "ops_by_tier": {k: round(v, 1) for k, v in tiers_acc.items()} if has_tiers else None,
        "logical_tops": logical_tops,
        "equiv_int8_tops": equiv_tops,
        "peak_tops": whole_peaks,
        "effective_mac_util_pct": round(100.0 * eff_ideal_us / max(span_us, EPS_US), 2) if span_us > EPS_US else 0.0,
        "tae_duty_cycle_pct": round(100.0 * tae_busy_mean / max(mean_core_span, EPS_US), 2) if mean_core_span > EPS_US else 0.0,
        "tae_active_geom_eff_pct": round(100.0 * eff_ideal_us / max(tae_busy_mean, EPS_US), 2) if tae_busy_mean > EPS_US else 0.0,
        "pure_bubble_us": round(pure_bubble_mean, 6),
        "loss_total_us": round(max(0.0, span_us - eff_ideal_us), 6),
        "factors_us": factors_us,
        "exposed_breakdown_us": breakdown,
        "geom_sub_breakdown": {
            "i16f_weight_reread_ratio": reread_ratio,
            "i16f_excess_weight_mb": excess_wt_mb,
        },
        "dominant_factor": dominant,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "chip_key": chip_key,
        "freq_ghz": round(freq_ghz, 4),
        "n_cores": reported_n_cores,
        "whole_chip": whole_chip_obj,
        "top_hotspots": hotspots,
        "detected_compiler_gaps": gaps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute orthogonal 4-factor BPU MAC efficiency waterfall")
    ap.add_argument("--l1-json", required=True, help="Path to l1_<label>.json from parse_hwperf_inputs.py")
    ap.add_argument("--l2-json", default=None, help="Optional path to occ_<label>.json from extract_mem_occupancy.py")
    ap.add_argument("--unique-weight-mb", type=float, default=None, help="Optional unique constant weight MiB in .bc")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    with open(args.l1_json, encoding="utf-8") as fh:
        l1_doc = json.load(fh)
    l2_doc = None
    if args.l2_json and os.path.isfile(args.l2_json):
        with open(args.l2_json, encoding="utf-8") as fh:
            l2_doc = json.load(fh)

    wf = analyze_mac_waterfall(
        l1_doc,
        l2_doc,
        unique_weight_mb=args.unique_weight_mb,
        top_k_hotspots=args.top_k,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(wf, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
