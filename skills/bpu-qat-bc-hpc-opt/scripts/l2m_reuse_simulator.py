#!/usr/bin/env python3
"""
l2m_reuse_simulator.py — Model-Agnostic BPU L2M Per-Buffer `load_ratio` Reuse Auditor
& Multi-Quota (`4M / 6M / 8M / 12M`) Marginal Bandwidth Yield Simulator.

Capabilities:
  1. Reconstruct exact 64-byte-slot L2M write-buffer lifetimes (`birth -> last_read/overwrite`)
     from ACU Load/Store L2M instruction streams;
  2. Quantify per-buffer `load_ratio = ld_bytes / st_bytes`, single-use pass-through ratio
     (`0.9 <= load_ratio <= 1.1`), high-reuse buffers (`load_ratio >= 2.0`), and top buffers;
  3. Diagnose temporal L2M vacancy windows (`% time < 4/6/8 MiB` and 3-phase occupancy profile);
  4. Simulate arbitrary L2M capacity quotas (default `4, 6, 8, 12 MiB`) via greedy interval
     knapsack (`reuse`-first and `density`-upper-bound) against the `>= 1.0 GBps/MB` admission
     redline to recommend system-level UCP static partition sweet spots without altering locked
     single-model compliance compilation quotas.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MIB = 1024.0 * 1024.0
L2M_SLOT_BYTES = 64
DEFAULT_QUOTAS_MB: Tuple[float, ...] = (4.0, 6.0, 8.0, 12.0)
FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB = 1.0
SINGLE_USE_RATIO_LOW = 0.9
SINGLE_USE_RATIO_HIGH = 1.1
HIGH_REUSE_RATIO_THRESHOLD = 2.0

HW_MAP_ENG = {
    0: "Trans0", 2: "Trans1", 14: "Trans2", 16: "Trans3",
    1: "Aae0", 3: "Aae1", 15: "Aae2", 17: "Aae3", 19: "Aae4", 22: "Aae5",
    4: "Tae0", 5: "Tae1", 6: "Tae2", 20: "Tae3",
    7: "Vae0", 13: "Vae1", 12: "Vae2", 23: "Vae3", 28: "Vae4",
    8: "Load0", 9: "Load1", 24: "Load2", 25: "Load3",
    10: "Store0", 11: "Store1", 26: "Store2", 27: "Store3",
}
BROADCAST_VAE_ENG = 29


def _normalize_l2m_event(ev: Any) -> Dict[str, Any]:
    """Accept dict events, legacy 9-tuple events, or full 3D-DMA 11-tuple events from `extract_mem_occupancy.py` (F-10)."""
    if isinstance(ev, dict):
        inner = int(ev["inner"])
        outer = int(ev.get("outer", ev.get("sz0", 1)))
        sz1 = int(ev.get("sz1", ev.get("mid", 1)))
        stride = int(ev.get("stride", ev.get("s0", inner)))
        s1 = int(ev.get("s1", 0))
        tot_b = float(ev.get("tot_b", inner * outer * sz1))
        return {
            "t_s": float(ev["t_s"]),
            "t_e": float(ev["t_e"]),
            "is_w": bool(ev["is_w"]),
            "addr": int(ev["addr"]),
            "inner": inner,
            "outer": outer,
            "stride": stride,
            "sz1": max(1, sz1),
            "s1": s1,
            "tot_b": tot_b,
            "layer": str(ev.get("layer", "")),
        }
    t_s, t_e, is_w, addr_b, inner_b, outer_n, stride_b = ev[:7]
    sz1 = int(ev[9]) if len(ev) > 9 else 1
    s1 = int(ev[10]) if len(ev) > 10 else 0
    tot_b = float(ev[7]) if len(ev) > 7 else float(inner_b * outer_n * max(1, sz1))
    layer = str(ev[8]) if len(ev) > 8 else ""
    return {
        "t_s": float(t_s),
        "t_e": float(t_e),
        "is_w": bool(is_w),
        "addr": int(addr_b),
        "inner": int(inner_b),
        "outer": int(outer_n),
        "stride": int(stride_b),
        "sz1": max(1, sz1),
        "s1": s1,
        "tot_b": tot_b,
        "layer": layer,
    }


def _expand_2d_slot_ranges(
    addr: int,
    inner: int,
    outer: int,
    stride: int,
    n_slots: int,
    bytes_per_slot: int,
) -> List[Tuple[int, int]]:
    if n_slots <= 0 or inner <= 0 or outer <= 0:
        return []
    if outer == 1 or stride == 0 or (0 < stride <= inner):
        span = (outer - 1) * max(0, stride) + inner if outer > 1 else inner
        lo = max(0, addr // bytes_per_slot)
        hi = min(n_slots, (addr + span + bytes_per_slot - 1) // bytes_per_slot)
        return [(lo, hi)] if hi > lo else []
    ranges: List[Tuple[int, int]] = []
    for k in range(outer):
        a = addr + k * stride
        lo = max(0, a // bytes_per_slot)
        hi = min(n_slots, (a + inner + bytes_per_slot - 1) // bytes_per_slot)
        if hi > lo:
            ranges.append((lo, hi))
    return ranges


def expand_l2m_slot_ranges(
    addr: int,
    inner: int,
    outer: int,
    stride: int,
    n_slots: int,
    bytes_per_slot: int = L2M_SLOT_BYTES,
    sz1: int = 1,
    s1: int = 0,
) -> List[Tuple[int, int]]:
    """Convert 2D/3D strided byte regions `(inner, sz0=outer, s0=stride, sz1, s1)` into merged `[slot_lo, slot_hi)` intervals (F-10)."""
    if n_slots <= 0 or inner <= 0 or outer <= 0 or sz1 <= 0:
        return []
    if sz1 <= 1 or s1 == 0:
        return _expand_2d_slot_ranges(addr, inner, outer, stride, n_slots, bytes_per_slot)
    raw: List[Tuple[int, int]] = []
    for j in range(sz1):
        base_j = addr + j * s1
        raw.extend(_expand_2d_slot_ranges(base_j, inner, outer, stride, n_slots, bytes_per_slot))
    if len(raw) <= 1:
        return raw
    raw.sort()
    merged: List[Tuple[int, int]] = [raw[0]]
    for lo, hi in raw[1:]:
        p_lo, p_hi = merged[-1]
        if lo <= p_hi:
            if hi > p_hi:
                merged[-1] = (p_lo, hi)
        else:
            merged.append((lo, hi))
    return merged


def reconstruct_l2m_buffer_lifetimes(
    l2m_events: Sequence[Any],
    l2m_cap_bytes: int,
    bytes_per_slot: int = L2M_SLOT_BYTES,
) -> Tuple[List[Dict[str, Any]], float]:
    """Track 64B slot ownership across writes/reads to reconstruct exact buffer lifetimes."""
    n_slots = max(1, int(l2m_cap_bytes) // bytes_per_slot)
    owner = np.full(n_slots, -1, dtype=np.int32)
    norm_events = [_normalize_l2m_event(e) for e in l2m_events]
    ordered = sorted(norm_events, key=lambda e: (e["t_s"], 0 if e["is_w"] else 1))

    buffers: List[Dict[str, Any]] = []
    unattributed_ld_bytes = 0.0

    for ev in ordered:
        ranges = expand_l2m_slot_ranges(
            ev["addr"],
            ev["inner"],
            ev["outer"],
            ev["stride"],
            n_slots,
            bytes_per_slot,
            sz1=ev.get("sz1", 1),
            s1=ev.get("s1", 0),
        )
        if not ranges:
            continue
        if ev["is_w"]:
            bid = len(buffers)
            span_bytes = sum(hi - lo for lo, hi in ranges) * bytes_per_slot
            buffers.append({
                "bid": bid,
                "t_s": ev["t_s"],
                "t_e": ev["t_e"],
                "death": ev["t_e"],
                "addr": ev["addr"],
                "span": span_bytes,
                "st": ev["tot_b"],
                "ld": 0.0,
                "read_ops": 0,
                "layer": ev["layer"],
            })
            for lo, hi in ranges:
                prev_ids = np.unique(owner[lo:hi])
                for pid in prev_ids:
                    if pid >= 0 and buffers[int(pid)]["death"] > ev["t_s"]:
                        buffers[int(pid)]["death"] = ev["t_s"]
                owner[lo:hi] = bid
        else:
            parts = [owner[lo:hi] for lo, hi in ranges]
            ids = np.concatenate(parts) if parts else np.array([], dtype=np.int32)
            valid = ids[ids >= 0]
            if valid.size == 0:
                unattributed_ld_bytes += ev["tot_b"]
                continue
            uniq_ids, counts = np.unique(valid, return_counts=True)
            total_slots = float(counts.sum())
            for uid, cnt in zip(uniq_ids, counts):
                buf = buffers[int(uid)]
                buf["ld"] += ev["tot_b"] * (float(cnt) / total_slots)
                buf["read_ops"] += 1
                if ev["t_e"] > buf["death"]:
                    buf["death"] = ev["t_e"]

    return buffers, unattributed_ld_bytes


def simulate_l2m_quota_knapsack(
    buffers: Sequence[Dict[str, Any]],
    quota_bytes: int,
    latency_us: float,
    order: str = "reuse",
) -> Dict[str, Any]:
    """Simulate retained L2M traffic under `quota_bytes` via 1-us interval knapsack."""
    n = len(buffers)
    if n == 0 or quota_bytes <= 0:
        return {
            "quota_mb": round(quota_bytes / MIB, 2),
            "order": order,
            "n_buffers": n,
            "n_kept": 0,
            "kept_traffic_mib": 0.0,
            "total_buffer_traffic_mib": 0.0,
            "retained_frac": 0.0,
            "peak_occupancy_mib": 0.0,
        }

    benefit = np.array([b["st"] + b["ld"] for b in buffers], dtype=np.float64)
    size = np.array([b["span"] if b["span"] > 0 else b["st"] for b in buffers], dtype=np.float64)

    if order == "reuse":
        idx_order = sorted(
            range(n),
            key=lambda i: (
                -(buffers[i]["ld"] / buffers[i]["st"] if buffers[i]["st"] > 0 else 0.0),
                -buffers[i]["ld"],
                -benefit[i],
            ),
        )
    else:
        idx_order = sorted(
            range(n),
            key=lambda i: (-(benefit[i] / max(size[i], 1.0)), -benefit[i]),
        )

    horizon_us = max(int(latency_us) + 4, int(max((b["death"] for b in buffers), default=0.0)) + 4)
    occ = np.zeros(horizon_us, dtype=np.int64)
    accepted = np.zeros(n, dtype=bool)

    for i in idx_order:
        sz = int(size[i])
        if sz <= 0 or sz > quota_bytes:
            continue
        lo = max(0, int(buffers[i]["t_s"]))
        hi = min(horizon_us - 1, int(max(buffers[i]["death"], buffers[i]["t_e"]))) + 1
        if hi <= lo:
            hi = min(horizon_us, lo + 1)
        if int(occ[lo:hi].max()) + sz <= quota_bytes:
            occ[lo:hi] += sz
            accepted[i] = True

    kept_bytes = float(benefit[accepted].sum())
    total_bytes = float(benefit.sum())
    return {
        "quota_mb": round(quota_bytes / MIB, 2),
        "order": order,
        "n_buffers": n,
        "n_kept": int(accepted.sum()),
        "kept_traffic_mib": round(kept_bytes / MIB, 2),
        "total_buffer_traffic_mib": round(total_bytes / MIB, 2),
        "retained_frac": round(kept_bytes / total_bytes, 4) if total_bytes > 0 else 0.0,
        "peak_occupancy_mib": round(float(occ.max()) / MIB, 2),
    }


def _build_marginal_curve(
    buffers: Sequence[Dict[str, Any]],
    total_traffic_bytes: float,
    latency_us: float,
    quotas_mb: Sequence[float],
    order: str,
    redline_gbps_per_mb: float,
) -> List[Dict[str, Any]]:
    """Evaluate cumulative and marginal DDR bandwidth savings across ascending L2M quotas."""
    frame_s = max(latency_us, 1.0) / 1e6
    sorted_quotas = sorted({round(float(q), 3) for q in quotas_mb if q > 0})
    rows: List[Dict[str, Any]] = []
    prev_q = 0.0
    prev_bw = 0.0

    for q_mb in sorted_quotas:
        sim = simulate_l2m_quota_knapsack(buffers, int(round(q_mb * MIB)), latency_us, order=order)
        avoided_bw_gbps = (total_traffic_bytes * sim["retained_frac"]) / frame_s / 1e9
        avg_yield = avoided_bw_gbps / q_mb if q_mb > 0 else 0.0
        delta_q = q_mb - prev_q
        delta_bw = max(0.0, avoided_bw_gbps - prev_bw)
        marginal_yield = delta_bw / delta_q if delta_q > 0 else 0.0
        rows.append({
            **sim,
            "ddr_bw_avoided_gbps": round(avoided_bw_gbps, 3),
            "avg_yield_gbps_per_mb": round(avg_yield, 3),
            "delta_quota_mb": round(delta_q, 3),
            "delta_bw_gbps": round(delta_bw, 3),
            "marginal_yield_gbps_per_mb": round(marginal_yield, 3),
            "meets_marginal_redline": bool(marginal_yield >= redline_gbps_per_mb),
            "meets_avg_redline": bool(avg_yield >= redline_gbps_per_mb),
        })
        prev_q = q_mb
        prev_bw = avoided_bw_gbps
    return rows


def summarize_l2m_temporal_vacancy(
    l2m_curve_mb: Sequence[float],
    l2m_cap_mb: float,
) -> Dict[str, Any]:
    """Compute time-below-quota fractions and 3-phase (front/mid/back) L2M occupancy."""
    arr = np.asarray(l2m_curve_mb, dtype=np.float64)
    if arr.size == 0 or l2m_cap_mb <= 0:
        return {"phases": [], "pct_time_lt_4mb": 0.0, "pct_time_lt_6mb": 0.0, "pct_time_lt_8mb": 0.0}

    n = arr.size
    cuts = [(0, n // 3, "phase_1_front"), (n // 3, (2 * n) // 3, "phase_2_mid"), ((2 * n) // 3, n, "phase_3_back")]
    phases = []
    for i0, i1, name in cuts:
        seg = arr[i0:i1] if i1 > i0 else np.zeros(1, dtype=np.float64)
        avg_mb = float(seg.mean())
        phases.append({
            "phase": name,
            "avg_mb": round(avg_mb, 2),
            "peak_mb": round(float(seg.max()), 2),
            "util_pct": round(avg_mb / l2m_cap_mb * 100.0, 1),
            "vacancy_mb": round(max(0.0, l2m_cap_mb - avg_mb), 2),
        })

    return {
        "l2m_avg_mb": round(float(arr.mean()), 2),
        "l2m_p50_mb": round(float(np.median(arr)), 2),
        "l2m_p95_mb": round(float(np.percentile(arr, 95)), 2),
        "l2m_peak_mb": round(float(arr.max()), 2),
        "l2m_avg_pct": round(float(arr.mean() / l2m_cap_mb * 100.0), 1),
        "pct_time_lt_4mb": round(float((arr < 4.0).mean() * 100.0), 1),
        "pct_time_lt_6mb": round(float((arr < 6.0).mean() * 100.0), 1),
        "pct_time_lt_8mb": round(float((arr < 8.0).mean() * 100.0), 1),
        "phases": phases,
    }


def _format_buffer_row(buf: Dict[str, Any]) -> Dict[str, Any]:
    ratio = (buf["ld"] / buf["st"]) if buf["st"] > 0 else 0.0
    return {
        "addr": int(buf["addr"]),
        "span_kib": round(buf["span"] / 1024.0, 1),
        "st_kib": round(buf["st"] / 1024.0, 1),
        "ld_kib": round(buf["ld"] / 1024.0, 1),
        "load_ratio": round(ratio, 3),
        "read_ops": int(buf["read_ops"]),
        "t_s_us": round(buf["t_s"], 2),
        "t_death_us": round(buf["death"], 2),
        "layer": buf["layer"],
    }


def audit_l2m_buffer_reuse_and_marginal_quotas(
    l2m_events: Sequence[Any],
    l2m_cap_mb: float,
    latency_us: float,
    quotas_mb: Sequence[float] = DEFAULT_QUOTAS_MB,
    redline_gbps_per_mb: float = FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB,
    l2m_curve_mb: Optional[Sequence[float]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Run full per-buffer `load_ratio` reuse audit and `4/6/8/12 MiB` marginal yield simulation."""
    cap_bytes = int(round(max(0.0, float(l2m_cap_mb)) * MIB))
    if cap_bytes <= 0 or not l2m_events:
        return {
            "l2m_cap_mb": round(float(l2m_cap_mb), 2),
            "latency_us": round(float(latency_us), 1),
            "n_write_lifetimes": 0,
            "total_store_mib": 0.0,
            "total_load_mib": 0.0,
            "aggregate_load_ratio": 0.0,
            "single_use_pct": 0.0,
            "load_ratio_hist": {
                "lt_0.5": 0,
                "0.5_0.9": 0,
                "0.9_1.1_single_use": 0,
                "1.1_2.0": 0,
                "ge_2.0_reuse": 0,
            },
            "marginal_quota_curve_reuse": [],
            "marginal_quota_curve_density": [],
            "recommended_ucp_sweet_spot_mb": 0.0,
            "advisory": "No L2M traffic observed (quota=0 MiB or model does not use L2M).",
        }

    norm_events = [_normalize_l2m_event(e) for e in l2m_events]
    buffers, unattributed_ld = reconstruct_l2m_buffer_lifetimes(norm_events, cap_bytes)
    total_st = sum(e["tot_b"] for e in norm_events if e["is_w"])
    total_ld = sum(e["tot_b"] for e in norm_events if not e["is_w"])
    total_traffic = total_st + total_ld

    hist = {
        "lt_0.5": 0,
        "0.5_0.9": 0,
        "0.9_1.1_single_use": 0,
        "1.1_2.0": 0,
        "ge_2.0_reuse": 0,
    }
    for buf in buffers:
        if buf["st"] <= 0:
            continue
        r = buf["ld"] / buf["st"]
        if r < 0.5:
            hist["lt_0.5"] += 1
        elif r < SINGLE_USE_RATIO_LOW:
            hist["0.5_0.9"] += 1
        elif r <= SINGLE_USE_RATIO_HIGH:
            hist["0.9_1.1_single_use"] += 1
        elif r < HIGH_REUSE_RATIO_THRESHOLD:
            hist["1.1_2.0"] += 1
        else:
            hist["ge_2.0_reuse"] += 1

    curve_reuse = _build_marginal_curve(
        buffers, total_traffic, latency_us, quotas_mb, "reuse", redline_gbps_per_mb
    )
    curve_density = _build_marginal_curve(
        buffers, total_traffic, latency_us, quotas_mb, "density", redline_gbps_per_mb
    )

    marginal_hits = [r["quota_mb"] for r in curve_reuse if r["meets_marginal_redline"]]
    if marginal_hits:
        sweet_spot_mb = max(marginal_hits)
    else:
        avg_hits = [r["quota_mb"] for r in curve_reuse if r["meets_avg_redline"] and r["delta_bw_gbps"] > 0.05]
        sweet_spot_mb = max(avg_hits) if avg_hits else 0.0

    single_use_pct = (100.0 * hist["0.9_1.1_single_use"] / len(buffers)) if buffers else 0.0
    agg_ratio = (total_ld / total_st) if total_st > 0 else 0.0
    top_by_load = [_format_buffer_row(b) for b in sorted(buffers, key=lambda x: -x["ld"])[:top_k]]
    top_by_reuse = [
        _format_buffer_row(b)
        for b in sorted(
            (b for b in buffers if b["st"] > 0 and b["span"] > 0),
            key=lambda x: -(x["ld"] / x["st"]),
        )[:top_k]
    ]

    spans_kib = [b["span"] / 1024.0 for b in buffers] if buffers else [0.0]
    vacancy = summarize_l2m_temporal_vacancy(l2m_curve_mb, l2m_cap_mb) if l2m_curve_mb is not None else None

    advisory = (
        f"Keep single-model compilation locked at deployed {l2m_cap_mb:g} MiB quota; "
        f"for system-level 4-core UCP static re-partitioning, marginal yield (>= {redline_gbps_per_mb:.1f} GBps/MB) "
        f"identifies {sweet_spot_mb:g} MiB/core as the bandwidth-efficiency sweet spot "
        f"(aggregate load_ratio={agg_ratio:.3f}, single-use pass-through={single_use_pct:.1f}%)."
    )

    return {
        "l2m_cap_mb": round(float(l2m_cap_mb), 2),
        "latency_us": round(float(latency_us), 1),
        "feishu_redline_gbps_per_mb": redline_gbps_per_mb,
        "n_write_lifetimes": len(buffers),
        "n_distinct_addresses": len({int(b["addr"]) for b in buffers}),
        "total_store_mib": round(total_st / MIB, 2),
        "total_load_mib": round(total_ld / MIB, 2),
        "total_traffic_mib": round(total_traffic / MIB, 2),
        "aggregate_load_ratio": round(agg_ratio, 3),
        "single_use_pct": round(single_use_pct, 1),
        "high_reuse_count": hist["ge_2.0_reuse"],
        "unattributed_load_mib": round(unattributed_ld / MIB, 3),
        "buffer_span_kib": {
            "p50": round(float(np.percentile(spans_kib, 50)), 1),
            "p90": round(float(np.percentile(spans_kib, 90)), 1),
            "p99": round(float(np.percentile(spans_kib, 99)), 1),
            "max": round(float(max(spans_kib)), 1),
        },
        "load_ratio_hist": hist,
        "top_buffers_by_load": top_by_load,
        "top_buffers_by_reuse": top_by_reuse,
        "marginal_quota_curve_reuse": curve_reuse,
        "marginal_quota_curve_density": curve_density,
        "recommended_ucp_sweet_spot_mb": sweet_spot_mb,
        "temporal_vacancy": vacancy,
        "advisory": advisory,
    }


def extract_l2m_events_from_hbm_hwperf(
    hbm_path: str,
    hwperf_log_path: str,
    perf_json_path: str,
    disas_bin: Optional[str] = None,
    core_id: int = 0,
    l2m_mb_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Directly extract byte-exact L2M ACU events + 1-us curve from `.hbm + core_0.log + perf.json`."""
    candidate_dirs = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "bpu-hwperf-analyzer", "scripts")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "bpu-onchip-mem-occupancy", "scripts")),
    ]
    occ_script_dir = next((d for d in candidate_dirs if os.path.isdir(d)), "")
    if not occ_script_dir:
        raise FileNotFoundError(f"Companion skill directory not found; checked: {candidate_dirs}")
    import sys

    if occ_script_dir not in sys.path:
        sys.path.insert(0, occ_script_dir)
    import extract_mem_occupancy as emo  # type: ignore

    resolved_disas = disas_bin or shutil.which("hbrt4-disas") or "hbrt4-disas"
    with open(hbm_path, "rb") as f:
        hbm_bytes = f.read()
    hbm_secs = emo.read_elf_sections(hbm_bytes)
    _, acu_off, acu_sz = hbm_secs[".horizon.acu_elf"]
    acu_bytes = hbm_bytes[acu_off : acu_off + acu_sz]
    acu_secs = emo.read_elf_sections(acu_bytes)
    funccalls = emo.read_elf_funccalls(acu_bytes, acu_secs)

    has_dbg = ".horizon.debug_info" in acu_secs
    dbg_bytes = b""
    dbg_index: Dict[str, Tuple[int, int]] = {}
    if has_dbg:
        _, dbg_off, dbg_sz = acu_secs[".horizon.debug_info"]
        dbg_bytes = acu_bytes[dbg_off : dbg_off + dbg_sz]
        dbg_index = emo.parse_debug_info_index(dbg_bytes)

    gmaps, disas_l2m_bytes = emo.parse_gpr_maps(hbm_path, resolved_disas, core_id=core_id)
    if len(funccalls) != len(gmaps):
        core_fcs = [fc for fc in funccalls if f"core_{core_id}" in fc[0] or f"core{core_id}" in fc[0]]
        if len(core_fcs) == len(gmaps):
            funccalls = core_fcs
        else:
            raise RuntimeError(f"funcCall count ({len(funccalls)}) != hbrt4-disas task count ({len(gmaps)})")

    hw_intervals, _ = emo.parse_hwperf_log(hwperf_log_path)
    with open(perf_json_path, "r", encoding="utf-8") as f:
        pj = json.load(f)
    csg = pj["coreSummaryGroup"][core_id] if "coreSummaryGroup" in pj and core_id < len(pj["coreSummaryGroup"]) else pj["summary"]
    lat_us = float(pj["summary"]["performance"]["latency (us)"])
    ddr_meta = csg["DDR access data"]
    l2m_cap_bytes = (
        int(round(l2m_mb_override * MIB))
        if l2m_mb_override is not None
        else int(ddr_meta.get("l2 memory") or disas_l2m_bytes or 0)
    )

    hw_idx = {u: 0 for u in hw_intervals}
    l2m_events: List[Tuple[Any, ...]] = []
    l2m_ld_bytes = 0
    l2m_st_bytes = 0

    for (fc_name, buf), gmap in zip(funccalls, gmaps):
        iv_off = dbg_index[fc_name][0] if (has_dbg and fc_name in dbg_index) else -1
        regs: Dict[int, Dict[int, int]] = {e: {} for e in list(HW_MAP_ENG.keys()) + [BROADCAST_VAE_ENG]}
        words = struct.unpack(f"<{len(buf)//8}Q", buf)
        for wi, w in enumerate(words):
            b7 = w >> 56
            eng = b7 >> 3
            if eng not in regs:
                continue
            sub = b7 & 7
            b6 = (w >> 48) & 0xFF
            reg_idx = (sub << 4) | (b6 >> 4)
            val52 = w & ((1 << 52) - 1)
            if sub != 5:
                regs[eng][reg_idx] = val52
                continue
            if eng == BROADCAST_VAE_ENG:
                for k in range(5):
                    hw_idx[f"Vae{k}"] += 1
                continue

            uname = HW_MAP_ENG[eng]
            t_s, t_e = hw_intervals[uname][hw_idx[uname]]
            hw_idx[uname] += 1
            if not (uname.startswith("Load") or uname.startswith("Store")):
                continue

            r = regs[eng]
            # F-10: Exact 1:1 ACU 3D DMA register decoding matching `extract_mem_occupancy.py:327-343`
            r18 = r.get(0x18, 0)
            gpr = ((r18 >> 32) & 0x1F) | (((r18 >> 37) & 1) << 5)
            _, _, loc = gmap.get(gpr, ("?", "?", "?"))
            if loc != "L2m":
                continue

            r12 = r.get(0x12, 0)
            inner_b = (((r12 >> 32) & 0x7FFFF) + 1) * 32
            sz0 = (r12 & 0x1FFF) + 1
            sz1 = ((r12 >> 16) & 0x1FFF) + 1
            tot_b = inner_b * sz0 * sz1
            r13 = r.get(0x13, 0)
            s0 = (r13 & 0x3FFFFFF) * 32
            s1 = ((r13 >> 26) & 0x3FFFFFF) * 32
            off27 = w & 0x7FFFFFF
            if off27 & (1 << 26):
                off27 -= 1 << 27
            ext5 = (w >> 27) & 0x1F
            if ext5 & 16:
                ext5 -= 32
            addr_b = (ext5 << 32) + off27 * 32
            layer_str = emo.lookup_dbg_layer(dbg_bytes, iv_off, wi) if iv_off >= 0 else ""
            is_w = uname.startswith("Store")
            if is_w:
                l2m_st_bytes += tot_b
            else:
                l2m_ld_bytes += tot_b
            # Emit exact 11-tuple consumed by both `emo.exact_live_occupancy` and `reconstruct_l2m_buffer_lifetimes`
            l2m_events.append((t_s, t_e, is_w, addr_b, inner_b, sz0, s0, tot_b, layer_str, sz1, s1))

    l2m_slots = l2m_cap_bytes // L2M_SLOT_BYTES if l2m_cap_bytes > 0 else 0
    l2m_1us = (
        emo.exact_live_occupancy(l2m_events, l2m_slots, L2M_SLOT_BYTES, lat_us, is_l2m=True)
        if l2m_slots > 0
        else np.zeros(int(lat_us) + 1, dtype=np.float64)
    )
    exp_ld = ddr_meta.get("L2M loaded bytes per run")
    exp_st = ddr_meta.get("L2M stored bytes per run")
    return {
        "l2m_events": l2m_events,
        "l2m_cap_mb": round(l2m_cap_bytes / MIB, 2),
        "latency_us": lat_us,
        "l2m_1us_curve": l2m_1us,
        "selfcheck": {
            "l2m_load_diff_bytes": 0 if exp_ld is None else int(l2m_ld_bytes - int(exp_ld)),
            "l2m_store_diff_bytes": 0 if exp_st is None else int(l2m_st_bytes - int(exp_st)),
        },
    }


def run_l2m_reuse_analysis(
    occ_json_path: Optional[str] = None,
    hbm_path: Optional[str] = None,
    hwperf_log_path: Optional[str] = None,
    perf_json_path: Optional[str] = None,
    disas_bin: Optional[str] = None,
    core_id: int = 0,
    quotas_mb: Sequence[float] = DEFAULT_QUOTAS_MB,
    redline_gbps_per_mb: float = FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Model-agnostic entry point: analyze either `.hbm + hwperf + perf.json` or an `occ.json`."""
    if hbm_path and hwperf_log_path and perf_json_path:
        ext = extract_l2m_events_from_hbm_hwperf(
            hbm_path=hbm_path,
            hwperf_log_path=hwperf_log_path,
            perf_json_path=perf_json_path,
            disas_bin=disas_bin,
            core_id=core_id,
        )
        rep = audit_l2m_buffer_reuse_and_marginal_quotas(
            l2m_events=ext["l2m_events"],
            l2m_cap_mb=ext["l2m_cap_mb"],
            latency_us=ext["latency_us"],
            quotas_mb=quotas_mb,
            redline_gbps_per_mb=redline_gbps_per_mb,
            l2m_curve_mb=ext["l2m_1us_curve"],
            top_k=top_k,
        )
        rep["source_mode"] = "hbm_hwperf_exact"
        rep["selfcheck"] = ext["selfcheck"]
        return rep

    if occ_json_path and os.path.isfile(occ_json_path):
        with open(occ_json_path, "r", encoding="utf-8") as f:
            occ = json.load(f)
        if "l2m_reuse_audit" in occ and isinstance(occ["l2m_reuse_audit"], dict):
            rep = dict(occ["l2m_reuse_audit"])
            if "temporal_vacancy" not in rep or rep["temporal_vacancy"] is None:
                l2m_cap = float(occ.get("summary", {}).get("l2m_cap_mb") or 0.0)
                rep["temporal_vacancy"] = summarize_l2m_temporal_vacancy(
                    occ.get("curves", {}).get("l2m_avg", []), l2m_cap
                )
            rep["source_mode"] = "occ_json_embedded"
            return rep
        summary = occ.get("summary", {})
        l2m_cap = float(summary.get("l2m_cap_mb") or 0.0)
        vacancy = summarize_l2m_temporal_vacancy(occ.get("curves", {}).get("l2m_avg", []), l2m_cap)
        st_mb = float(summary.get("l2m_st_mb") or 0.0)
        ld_mb = float(summary.get("l2m_ld_mb") or 0.0)
        return {
            "source_mode": "occ_json_legacy_summary_only",
            "l2m_cap_mb": l2m_cap,
            "latency_us": float(summary.get("latency_us") or 0.0),
            "total_store_mib": st_mb,
            "total_load_mib": ld_mb,
            "total_traffic_mib": round(st_mb + ld_mb, 2),
            "aggregate_load_ratio": round(ld_mb / st_mb, 3) if st_mb > 0 else 0.0,
            "temporal_vacancy": vacancy,
            "advisory": (
                "Legacy occ.json lacks per-buffer l2m_reuse_audit; re-run updated "
                "extract_mem_occupancy.py or pass --hbm/--hwperf-log/--perf-json for 4/6/8/12M simulation."
            ),
        }

    raise ValueError("Provide either (--hbm, --hwperf-log, --perf-json) or --occ-json.")


def print_l2m_reuse_report(rep: Dict[str, Any], top_n: int = 8) -> None:
    """Print human-readable L2M buffer reuse & marginal quota yield summary."""
    print("=== BPU L2M Per-Buffer `load_ratio` & Marginal Quota Yield Audit ===")
    print(
        f"Source Mode      : {rep.get('source_mode', 'in_memory')} | "
        f"Compiled L2M={rep.get('l2m_cap_mb', 0.0):.2f} MiB | "
        f"Latency={rep.get('latency_us', 0.0):.1f} us"
    )
    print(
        f"L2M Traffic      : Store={rep.get('total_store_mib', 0.0):.2f} MiB + "
        f"Load={rep.get('total_load_mib', 0.0):.2f} MiB = {rep.get('total_traffic_mib', 0.0):.2f} MiB | "
        f"Aggregate load_ratio={rep.get('aggregate_load_ratio', 0.0):.3f}"
    )
    if "n_write_lifetimes" in rep:
        hist = rep.get("load_ratio_hist", {})
        print(
            f"Buffer Lifetimes : total={rep['n_write_lifetimes']:,d} | "
            f"1:1 pass-through (0.9..1.1)={hist.get('0.9_1.1_single_use', 0):,d} ({rep.get('single_use_pct', 0.0):.1f}%) | "
            f"high-reuse (>=2.0)={hist.get('ge_2.0_reuse', 0):,d}"
        )
    vac = rep.get("temporal_vacancy")
    if vac and vac.get("phases"):
        ph_str = " | ".join(
            f"{p['phase']}={p['avg_mb']:.2f}M ({p['util_pct']:.1f}%)" for p in vac["phases"]
        )
        print(
            f"Temporal Vacancy : avg={vac['l2m_avg_mb']:.2f}M ({vac['l2m_avg_pct']:.1f}%) | "
            f"<4M={vac['pct_time_lt_4mb']:.1f}% | <6M={vac['pct_time_lt_6mb']:.1f}% | {ph_str}"
        )

    curve = rep.get("marginal_quota_curve_reuse") or []
    if curve:
        print("\n--- Multi-Quota Marginal Yield Simulation (High-Reuse Knapsack vs >=1.0 GBps/MB Redline) ---")
        for r in curve:
            flag = "PASS_SWEET_SPOT" if r["meets_marginal_redline"] else "DIMINISHING"
            print(
                f"  Quota {r['quota_mb']:5.1f} MiB : kept={r['kept_traffic_mib']:7.2f} MiB "
                f"({r['retained_frac']*100:5.1f}%) | avoided_bw={r['ddr_bw_avoided_gbps']:6.2f} GB/s | "
                f"avg_yield={r['avg_yield_gbps_per_mb']:4.2f} GBps/MB | "
                f"marginal_yield=+{r['marginal_yield_gbps_per_mb']:4.2f} GBps/MB [{flag}]"
            )
        print(f"Recommended System UCP Sweet Spot : {rep.get('recommended_ucp_sweet_spot_mb', 0.0):g} MiB / core")

    top_reuse = rep.get("top_buffers_by_reuse") or []
    if top_reuse:
        print(f"\n--- Top {min(top_n, len(top_reuse))} High-Reuse L2M Buffers ---")
        for b in top_reuse[:top_n]:
            print(
                f"  ratio={b['load_ratio']:7.2f}x | st={b['st_kib']:7.1f} KiB -> ld={b['ld_kib']:8.1f} KiB | "
                f"span={b['span_kib']:6.1f} KiB | [{b['t_s_us']:.0f}..{b['t_death_us']:.0f} us] {b['layer'][:72]}"
            )
    if rep.get("advisory"):
        print(f"\nAdvisory: {rep['advisory']}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Model-agnostic BPU L2M per-buffer load_ratio reuse auditor & 4/6/8/12 MiB marginal yield simulator."
    )
    ap.add_argument("--occ-json", default=None, help="Occupancy payload JSON from bpu-onchip-mem-occupancy")
    ap.add_argument("--hbm", default=None, help="Compiled .hbm file (for direct ACU L2M lifetime reconstruction)")
    ap.add_argument("--hwperf-log", default=None, help="Board hbdk4-perf --enable-log .core_<c>.log")
    ap.add_argument("--perf-json", default=None, help="Board hbdk4-perf decoded <graph>.json")
    ap.add_argument("--disas-bin", default=None, help="Optional path to hbrt4-disas binary")
    ap.add_argument("--core", type=int, default=0, help="Target BPU core index (default: 0)")
    ap.add_argument("--sim-l2m-quotas", default="4,6,8,12", help="Comma-separated L2M quotas in MiB (default: 4,6,8,12)")
    ap.add_argument("--redline-gbps-per-mb", type=float, default=FEISHU_MARGINAL_YIELD_REDLINE_GBPS_PER_MB)
    ap.add_argument("--top", type=int, default=10, help="Top N high-reuse L2M buffers to print")
    ap.add_argument("--out-json", default=None, help="Optional output JSON report path")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    quotas = [float(x.strip()) for x in args.sim_l2m_quotas.split(",") if x.strip()]
    if not quotas or any(q <= 0 for q in quotas):
        raise ValueError(f"Invalid --sim-l2m-quotas {args.sim_l2m_quotas!r}: expected positive MiB numbers.")
    rep = run_l2m_reuse_analysis(
        occ_json_path=args.occ_json,
        hbm_path=args.hbm,
        hwperf_log_path=args.hwperf_log,
        perf_json_path=args.perf_json,
        disas_bin=args.disas_bin,
        core_id=args.core,
        quotas_mb=quotas,
        redline_gbps_per_mb=args.redline_gbps_per_mb,
        top_k=args.top,
    )
    print_l2m_reuse_report(rep, top_n=args.top)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"\nSaved L2M buffer reuse & marginal quota report -> {args.out_json}")


if __name__ == "__main__":
    main()
