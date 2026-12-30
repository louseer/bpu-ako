#!/usr/bin/env python3
"""Offline L2M What-If Capacity Occupancy & DDR Spill Curve Simulator.

Given ANY compiled B30 `.hbm` (whether compiled with 0 MiB, 4 MiB, 6 MiB, 12 MiB, or 24 MiB L2M)
and the 1:1 aligned ACU + HWPERF Heap Load/Store event stream (`category == Heap` across BOTH
`location == Ddr` and `location == L2m`), this module reconstructs the complete, capacity-agnostic
pool of Heap Tensor lifetimes and replays HBDK4's `HbdkPromoteL2mPass` algorithm:
  1. 64-byte slot generational tracking across `funcCall` boundaries (separately per `(region, loc)`),
  2. Co-read Union-Find + same-generation overlapping/adjacent burst-write Tensor aggregation,
  3. Priority ordering by `allocScore = loaded_bytes / max(lifetime_us, eps)` (matching HBDK4
     `HbdkPromoteL2mPass::getAllocScore`) with 64-byte aligned 2D address-aware First-Fit interval
     packing under any target L2M capacity `Q` (e.g. `0, 2, 4, 6, 8, 12, 16, 20, 24 MiB`).

For each simulated quota `Q`, produces:
  - Exact 1-us continuous-time simulated L2M occupancy curve (downsampled to `bin_us` avg/max),
  - Exact simulated per-bin L2M Load / Store bandwidth (`GB/s`),
  - Exact simulated per-bin DDR Temp Activation Load / Store (Spill) bandwidth (`GB/s`),
  - Exact summary KPIs (L2M avg/p95/peak MiB & %, DDR Temp Spill Load/Store MiB, total DDR MiB,
    saved DDR MiB vs 0M, avoided DDR BW GB/s, marginal yield GB/s/MiB).

Because Heap events are collected across BOTH DDR (`region_5000`) and L2M (`region_6000`),
simulating `Q` works equally well when scaling DOWN (e.g. 12M HBM -> 4/6/8M), scaling UP
(e.g. 12M HBM -> 16/20/24M), or extrapolating from a 0M-L2M HBM (0M HBM -> 2..24M) without
recompiling a single `.hbm`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

MIB = 1024.0 * 1024.0
SLOT_BYTES = 64
ALIGN_BYTES = 64
DEFAULT_WHATIF_QUOTAS_J6P: Tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0)
DEFAULT_WHATIF_QUOTAS_S6P: Tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 12.0)
BURST_WRITE_SEQ_WINDOW = 20
SPAN_CONTIGUITY_RATIO = 1.25
# Small soft tie-break boost for units already placed in L2M by the compiled HBM.
# Absorbs minor static-PerfModel vs measured-wall-clock lifetime noise among equal-shape
# sibling tensors without preventing genuine capacity-unlock swaps across quotas.
COMPILED_L2M_TIEBREAK_BOOST = 1.35
MIN_LIFETIME_US = 0.1
PACKED_US_LIMIT = 1 << 20


def _merge_span_dicts(dicts: Sequence[Dict[Tuple[int, int], int]]) -> Dict[Tuple[int, int], int]:
    merged: Dict[Tuple[int, int], int] = {}
    for d in dicts:
        for k, nb in d.items():
            merged[k] = merged.get(k, 0) + nb
    return merged


def _compute_curve_agreement(
    actual_curve: Sequence[float], sim_curve: Sequence[float]
) -> Tuple[float, float, float, float]:
    """Compute `(actual_avg, sim_avg, mae_mb, pearson_r)` over overlapping curve bins."""
    n = min(len(actual_curve), len(sim_curve))
    if n <= 0:
        return 0.0, 0.0, 0.0, 0.0
    a_sum = 0.0
    s_sum = 0.0
    abs_err = 0.0
    for i in range(n):
        av = float(actual_curve[i])
        sv = float(sim_curve[i])
        a_sum += av
        s_sum += sv
        abs_err += abs(sv - av)
    a_mean = a_sum / n
    s_mean = s_sum / n
    cov = 0.0
    va = 0.0
    vs = 0.0
    for i in range(n):
        da = float(actual_curve[i]) - a_mean
        ds = float(sim_curve[i]) - s_mean
        cov += da * ds
        va += da * da
        vs += ds * ds
    denom = (va * vs) ** 0.5
    if denom > 1e-12:
        pearson_r = cov / denom
    else:
        pearson_r = 1.0 if abs_err < 1e-9 else 0.0
    return a_mean, s_mean, abs_err / n, pearson_r


def _expand_strided_slots(
    addr_b: int,
    unit_b: int,
    sz0: int,
    sz1: int,
    s0: int,
    s1: int,
    slot_bytes: int = SLOT_BYTES,
) -> List[Tuple[int, int]]:
    """Expand a 3D B30 ACU Load/Store descriptor `(unit_b, sz0, sz1, s0, s1)` into slot ranges."""
    if unit_b <= 0 or sz0 <= 0 or sz1 <= 0:
        return []
    if sz0 == 1 or s0 <= unit_b:
        span0 = (sz0 - 1) * s0 + unit_b if sz0 > 1 else unit_b
        if sz1 == 1 or s1 <= span0:
            span = (sz1 - 1) * s1 + span0 if sz1 > 1 else span0
            lo = max(0, addr_b // slot_bytes)
            hi = max(lo, (addr_b + span + slot_bytes - 1) // slot_bytes)
            return [(lo, hi)] if hi > lo else []
        out: List[Tuple[int, int]] = []
        for j in range(sz1):
            a = addr_b + j * s1
            lo = max(0, a // slot_bytes)
            hi = max(lo, (a + span0 + slot_bytes - 1) // slot_bytes)
            if hi > lo:
                out.append((lo, hi))
        return out
    out = []
    for j in range(sz1):
        base_j = addr_b + j * s1
        for i in range(sz0):
            a = base_j + i * s0
            lo = max(0, a // slot_bytes)
            hi = max(lo, (a + unit_b + slot_bytes - 1) // slot_bytes)
            if hi > lo:
                out.append((lo, hi))
    return out


def _add_interval_bytes(
    arr: Any, t_s: float, t_e: float, nbytes: float, bin_us: int, n_bins: int
) -> None:
    """Proportionally split `nbytes` across `[t_s, t_e]` bins without sub-50ns byte loss (HWPERF-10)."""
    if nbytes <= 0 or n_bins <= 0:
        return
    dur = t_e - t_s
    b0 = max(0, min(n_bins - 1, int(t_s / bin_us)))
    if dur <= 0.0:
        arr[b0] += nbytes
        return
    b1 = max(0, min(n_bins - 1, int(t_e / bin_us)))
    if b0 >= b1:
        arr[b0] += nbytes
        return
    for b in range(b0, b1 + 1):
        ov = min(t_e, (b + 1) * bin_us) - max(t_s, b * bin_us)
        if ov > 0.0:
            arr[b] += nbytes * (ov / dur)


def reconstruct_heap_tensor_units(
    heap_events_by_reg: Dict[Tuple[str, str], List[Tuple[Any, ...]]],
    reg_sizes: Optional[Dict[Tuple[str, str], int]] = None,
    slot_bytes: int = SLOT_BYTES,
) -> Tuple[List[Dict[str, Any]], float]:
    """Reconstruct unified Heap Tensor units from both DDR-Heap and L2M-Heap ACU events.

    Each event tuple in `heap_events_by_reg[(region_name, location)]` has shape:
        `(seq, t_s, t_e, is_store, addr_b, unit_b, sz0, sz1, s0, s1, tot_b)`
    Returns `(units, unattributed_load_bytes)`.
    """
    all_units: List[Dict[str, Any]] = []
    unattr_load_bytes = 0.0
    reg_sizes = reg_sizes or {}

    for reg_key, evs in heap_events_by_reg.items():
        if not evs:
            continue
        reg_name, reg_loc = reg_key
        is_orig_l2m = str(reg_loc) == "L2m"
        max_end = int(reg_sizes.get(reg_key, 0))
        for ev in evs:
            _, _, _, _, addr_b, unit_b, sz0, sz1, s0, s1, _ = ev
            hi_b = addr_b + max(0, sz1 - 1) * s1 + max(0, sz0 - 1) * s0 + unit_b
            if hi_b > max_end:
                max_end = hi_b
        n_slots = max(1, (max_end + slot_bytes - 1) // slot_bytes)
        if np is not None:
            owner: Any = np.full(n_slots, -1, dtype=np.int32)
            s_birth: Any = np.full(n_slots, -1.0, dtype=np.float64)
            s_wend: Any = np.full(n_slots, -1.0, dtype=np.float64)
            s_death: Any = np.full(n_slots, -1.0, dtype=np.float64)
        else:
            owner = [-1] * n_slots
            s_birth = [-1.0] * n_slots
            s_wend = [-1.0] * n_slots
            s_death = [-1.0] * n_slots

        buffers: List[Dict[str, Any]] = []
        parent: List[int] = []

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        def _emit_packed(o_arr: Any, b_arr: Any, d_arr: Any, kill_t: Optional[float]) -> None:
            if np is None or o_arr.size == 0:
                return
            ds = np.minimum(d_arr, kill_t) if kill_t is not None else d_arr
            b_us = np.maximum(0, b_arr.astype(np.int64))
            d_us = np.maximum(0, ds.astype(np.int64))
            valid = d_us > b_us
            if not np.any(valid):
                return
            o_v = o_arr[valid].astype(np.int64)
            b_v = b_us[valid]
            d_v = d_us[valid]
            if int(d_v.max()) < PACKED_US_LIMIT:
                packed = (o_v << 40) | (b_v << 20) | d_v
                uniq, cnts = np.unique(packed, return_counts=True)
                for p_val, cnt in zip(uniq.tolist(), cnts.tolist()):
                    uid = p_val >> 40
                    bu = (p_val >> 20) & 0xFFFFF
                    du = p_val & 0xFFFFF
                    sp = buffers[uid]["slot_spans"]
                    k2 = (bu, du)
                    sp[k2] = sp.get(k2, 0) + cnt * slot_bytes
            else:
                keys = np.rec.fromarrays([o_v, b_v, d_v])
                uniq, cnts = np.unique(keys, return_counts=True)
                for (uid, bu, du), cnt in zip(uniq, cnts):
                    sp = buffers[int(uid)]["slot_spans"]
                    k2 = (int(bu), int(du))
                    sp[k2] = sp.get(k2, 0) + int(cnt) * slot_bytes

        def _flush_slots(lo_c: int, hi_c: int, kill_t: Optional[float] = None) -> None:
            """Emit exact 64B slot generational spans `(birth_us, death_us) -> bytes` into owning buffers."""
            if lo_c >= hi_c:
                return
            if np is not None:
                o_sl = owner[lo_c:hi_c]
                b_sl = s_birth[lo_c:hi_c]
                w_sl = s_wend[lo_c:hi_c]
                d_sl = s_death[lo_c:hi_c]
                if kill_t is not None:
                    mask = (o_sl >= 0) & (b_sl >= 0.0) & (kill_t >= w_sl)
                else:
                    mask = (o_sl >= 0) & (b_sl >= 0.0)
                if not np.any(mask):
                    return
                _emit_packed(o_sl[mask], b_sl[mask], d_sl[mask], kill_t)
            else:
                for idx in range(lo_c, hi_c):
                    uid = owner[idx]
                    if uid < 0 or s_birth[idx] < 0.0:
                        continue
                    if kill_t is not None and kill_t < s_wend[idx]:
                        continue
                    b_i = max(0, int(s_birth[idx]))
                    d_raw = min(s_death[idx], kill_t) if kill_t is not None else s_death[idx]
                    d_i = max(0, int(d_raw))
                    if d_i > b_i:
                        sp = buffers[uid]["slot_spans"]
                        k2 = (b_i, d_i)
                        sp[k2] = sp.get(k2, 0) + slot_bytes

        # Sort events chronologically (matching exact_live_occupancy: Store before Load at equal t_s)
        evs_ordered = sorted(evs, key=lambda x: (float(x[1]), 0 if x[3] else 1, int(x[0])))

        for ev in evs_ordered:
            seq, t_s, t_e, is_store, addr_b, unit_b, sz0, sz1, s0, s1, tot_b = ev
            t_s_f = float(t_s)
            t_e_f = float(t_e)
            ranges = _expand_strided_slots(addr_b, unit_b, sz0, sz1, s0, s1, slot_bytes)
            if not ranges:
                continue
            if is_store:
                bid = len(buffers)
                parent.append(bid)
                span_b = sum(hi - lo for lo, hi in ranges) * slot_bytes
                lo_s = min(lo for lo, _ in ranges)
                hi_s = max(hi for _, hi in ranges)
                buffers.append({
                    "bid": bid,
                    "birth_seq": int(seq),
                    "death_seq": int(seq),
                    "t_birth": t_s_f,
                    "t_w_end": t_e_f,
                    "t_death": t_e_f,
                    "lo_s": lo_s,
                    "hi_s": hi_s,
                    "size": span_b,
                    "st": float(tot_b),
                    "ld": 0.0,
                    "st_evs": [(t_s_f, t_e_f, float(tot_b))],
                    "ld_evs": [],
                    "slot_spans": {},
                })
                if np is not None:
                    # Batch all flushed slots across strided ranges so np.unique runs ONCE per Store
                    flush_o: List[Any] = []
                    flush_b: List[Any] = []
                    flush_d: List[Any] = []
                    conc_pids: List[Any] = []
                    for lo, hi in ranges:
                        lo_c = max(0, min(n_slots, lo))
                        hi_c = max(0, min(n_slots, hi))
                        if lo_c >= hi_c:
                            continue
                        o_sl = owner[lo_c:hi_c]
                        b_sl = s_birth[lo_c:hi_c]
                        w_sl = s_wend[lo_c:hi_c]
                        d_sl = s_death[lo_c:hi_c]
                        has_own = o_sl >= 0
                        if not np.any(has_own):
                            o_sl[:] = bid
                            b_sl[:] = t_s_f
                            w_sl[:] = t_e_f
                            d_sl[:] = t_e_f
                            continue
                        old_mask = has_own & (t_s_f >= w_sl)
                        if np.any(old_mask):
                            flush_o.append(o_sl[old_mask].copy())
                            flush_b.append(b_sl[old_mask].copy())
                            flush_d.append(d_sl[old_mask].copy())
                        conc_mask = has_own & (t_s_f < w_sl)
                        if np.any(conc_mask):
                            new_mask = ~conc_mask
                            if np.any(new_mask):
                                o_sl[new_mask] = bid
                                b_sl[new_mask] = t_s_f
                                w_sl[new_mask] = t_e_f
                                d_sl[new_mask] = t_e_f
                            w_sl[conc_mask] = np.maximum(w_sl[conc_mask], t_e_f)
                            d_sl[conc_mask] = np.maximum(d_sl[conc_mask], t_e_f)
                            conc_pids.append(o_sl[conc_mask].copy())
                        else:
                            o_sl[:] = bid
                            b_sl[:] = t_s_f
                            w_sl[:] = t_e_f
                            d_sl[:] = t_e_f
                    if flush_o:
                        all_o = np.concatenate(flush_o) if len(flush_o) > 1 else flush_o[0]
                        all_b = np.concatenate(flush_b) if len(flush_b) > 1 else flush_b[0]
                        all_d = np.concatenate(flush_d) if len(flush_d) > 1 else flush_d[0]
                        _emit_packed(all_o, all_b, all_d, t_s_f)
                        for pid in np.unique(all_o).tolist():
                            pb = buffers[pid]
                            if pb["death_seq"] > seq:
                                pb["death_seq"] = int(seq)
                            if pb["t_death"] > t_s_f:
                                pb["t_death"] = t_s_f
                    if conc_pids:
                        all_c = np.concatenate(conc_pids) if len(conc_pids) > 1 else conc_pids[0]
                        for pid in np.unique(all_c).tolist():
                            _union(pid, bid)
                else:
                    for lo, hi in ranges:
                        lo_c = max(0, min(n_slots, lo))
                        hi_c = max(0, min(n_slots, hi))
                        if lo_c >= hi_c:
                            continue
                        _flush_slots(lo_c, hi_c, kill_t=t_s_f)
                        seen_old: set[int] = set()
                        seen_conc: set[int] = set()
                        for idx in range(lo_c, hi_c):
                            pid = owner[idx]
                            if pid >= 0 and t_s_f >= s_wend[idx]:
                                seen_old.add(pid)
                                owner[idx] = bid
                                s_birth[idx] = t_s_f
                                s_wend[idx] = t_e_f
                                s_death[idx] = t_e_f
                            elif pid >= 0 and t_s_f < s_wend[idx]:
                                seen_conc.add(pid)
                                if t_e_f > s_wend[idx]:
                                    s_wend[idx] = t_e_f
                                if t_e_f > s_death[idx]:
                                    s_death[idx] = t_e_f
                            else:
                                owner[idx] = bid
                                s_birth[idx] = t_s_f
                                s_wend[idx] = t_e_f
                                s_death[idx] = t_e_f
                        for pid in seen_old:
                            pb = buffers[pid]
                            if pb["death_seq"] > seq:
                                pb["death_seq"] = int(seq)
                            if pb["t_death"] > t_s_f:
                                pb["t_death"] = t_s_f
                        for pid in seen_conc:
                            _union(pid, bid)
            else:
                if np is not None:
                    parts = []
                    for lo, hi in ranges:
                        lo_c = max(0, min(n_slots, lo))
                        hi_c = max(0, min(n_slots, hi))
                        if lo_c >= hi_c:
                            continue
                        o_sl = owner[lo_c:hi_c]
                        live = o_sl >= 0
                        if np.any(live):
                            parts.append(o_sl[live])
                            d_sl = s_death[lo_c:hi_c]
                            d_sl[live] = np.maximum(d_sl[live], t_e_f)
                    if not parts:
                        unattr_load_bytes += float(tot_b)
                        continue
                    valid = np.concatenate(parts)
                    uids_arr, cnts_arr = np.unique(valid, return_counts=True)
                    uid_cnt_pairs = [(int(u), int(c)) for u, c in zip(uids_arr.tolist(), cnts_arr.tolist())]
                    tot_cnt = float(cnts_arr.sum())
                else:
                    counts: Counter[int] = Counter()
                    for lo, hi in ranges:
                        lo_c = max(0, min(n_slots, lo))
                        hi_c = max(0, min(n_slots, hi))
                        if lo_c < hi_c:
                            for idx in range(lo_c, hi_c):
                                pid = owner[idx]
                                if pid >= 0:
                                    counts[pid] += 1
                                    if t_e_f > s_death[idx]:
                                        s_death[idx] = t_e_f
                    if not counts:
                        unattr_load_bytes += float(tot_b)
                        continue
                    uid_cnt_pairs = sorted(counts.items())
                    tot_cnt = float(sum(counts.values()))
                u0 = uid_cnt_pairs[0][0]
                for uid, cnt in uid_cnt_pairs:
                    b = buffers[uid]
                    frac_b = float(tot_b) * (float(cnt) / tot_cnt)
                    b["ld"] += frac_b
                    b["ld_evs"].append((t_s_f, t_e_f, frac_b))
                    if seq > b["death_seq"]:
                        b["death_seq"] = int(seq)
                    if t_e_f > b["t_death"]:
                        b["t_death"] = t_e_f
                    _union(u0, uid)

        _flush_slots(0, n_slots, kill_t=None)

        # Stage 1 merge: co-read buffers via Union-Find
        groups_1: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for b in buffers:
            groups_1[_find(b["bid"])].append(b)

        v1: List[Dict[str, Any]] = []
        for grp in groups_1.values():
            lo_b = min(x["lo_s"] for x in grp) * slot_bytes
            hi_b = max(x["hi_s"] for x in grp) * slot_bytes
            sz_sum = sum(x["size"] for x in grp)
            span_b = hi_b - lo_b
            eff_sz = span_b if span_b <= sz_sum * SPAN_CONTIGUITY_RATIO else sz_sum
            st_evs: List[Tuple[float, float, float]] = []
            ld_evs: List[Tuple[float, float, float]] = []
            for x in grp:
                st_evs.extend(x["st_evs"])
                ld_evs.extend(x["ld_evs"])
            v1.append({
                "birth_seq": min(x["birth_seq"] for x in grp),
                "death_seq": max(x["death_seq"] for x in grp),
                "t_birth": min(x["t_birth"] for x in grp),
                "t_death": max(x["t_death"] for x in grp),
                "lo_b": lo_b,
                "hi_b": hi_b,
                "size": eff_sz,
                "st": sum(x["st"] for x in grp),
                "ld": sum(x["ld"] for x in grp),
                "st_evs": st_evs,
                "ld_evs": ld_evs,
                "slot_spans": _merge_span_dicts([x["slot_spans"] for x in grp]),
            })

        # Stage 2 merge: same-generation overlapping or adjacent burst-write tiles
        n_v1 = len(v1)
        p2 = list(range(n_v1))

        def _f2(x: int) -> int:
            while p2[x] != x:
                p2[x] = p2[p2[x]]
                x = p2[x]
            return x

        def _u2(a: int, b: int) -> None:
            ra, rb = _f2(a), _f2(b)
            if ra != rb:
                p2[rb] = ra

        ord_lo = sorted(range(n_v1), key=lambda i: (v1[i]["lo_b"], v1[i]["birth_seq"]))
        for idx_a in range(n_v1):
            ia = ord_lo[idx_a]
            a = v1[ia]
            for idx_b in range(idx_a + 1, n_v1):
                ib = ord_lo[idx_b]
                b = v1[ib]
                if b["lo_b"] > a["hi_b"]:
                    break
                if not (a["death_seq"] <= b["birth_seq"] or b["death_seq"] <= a["birth_seq"]):
                    if b["lo_b"] < a["hi_b"] or abs(a["birth_seq"] - b["birth_seq"]) <= BURST_WRITE_SEQ_WINDOW:
                        _u2(ia, ib)

        groups_2: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for i in range(n_v1):
            groups_2[_f2(i)].append(v1[i])

        for grp in groups_2.values():
            lo_b = min(x["lo_b"] for x in grp)
            hi_b = max(x["hi_b"] for x in grp)
            sz_sum = sum(x["size"] for x in grp)
            span_b = hi_b - lo_b
            eff_sz = span_b if span_b <= sz_sum * SPAN_CONTIGUITY_RATIO else sz_sum
            eff_sz = (int(eff_sz) + ALIGN_BYTES - 1) & ~(ALIGN_BYTES - 1)
            st_evs = []
            ld_evs = []
            for x in grp:
                st_evs.extend(x["st_evs"])
                ld_evs.extend(x["ld_evs"])
            t_b = min(x["t_birth"] for x in grp)
            t_d = max(x["t_death"] for x in grp)
            all_units.append({
                "birth_seq": min(x["birth_seq"] for x in grp),
                "death_seq": max(x["death_seq"] for x in grp),
                "t_birth": t_b,
                "t_death": max(t_b, t_d),
                "lo_b": lo_b,
                "hi_b": hi_b,
                "size": eff_sz,
                "st": sum(x["st"] for x in grp),
                "ld": sum(x["ld"] for x in grp),
                "orig_l2m": is_orig_l2m,
                "reg": reg_name,
                "st_evs": st_evs,
                "ld_evs": ld_evs,
                "slot_spans": _merge_span_dicts([x["slot_spans"] for x in grp]),
            })

    return all_units, unattr_load_bytes


def simulate_single_l2m_quota(
    units: Sequence[Dict[str, Any]],
    quota_mb: float,
    *,
    latency_us: float,
    bin_us: int,
    n_bins: int,
    non_heap_ddr_bytes: float,
    total_heap_st_bytes: float,
    total_heap_ld_bytes: float,
    compiled_l2m_boost: float = COMPILED_L2M_TIEBREAK_BOOST,
) -> Dict[str, Any]:
    """Run 2D address-aware First-Fit placement under `quota_mb` and synthesize 1-us curves."""
    quota_bytes = int(round(max(0.0, float(quota_mb)) * MIB))
    n_us = max(1, int(latency_us) + 1)
    scale_gbps = 1.0 / (bin_us * 1000.0)

    if np is not None:
        occ_diff: Any = np.zeros(n_us + 2, dtype=np.int64)
        l2m_ld_bins: Any = np.zeros(n_bins, dtype=np.float64)
        l2m_st_bins: Any = np.zeros(n_bins, dtype=np.float64)
        ddr_ld_act_bins: Any = np.zeros(n_bins, dtype=np.float64)
        ddr_st_act_bins: Any = np.zeros(n_bins, dtype=np.float64)
    else:
        occ_diff = [0] * (n_us + 2)
        l2m_ld_bins = [0.0] * n_bins
        l2m_st_bins = [0.0] * n_bins
        ddr_ld_act_bins = [0.0] * n_bins
        ddr_st_act_bins = [0.0] * n_bins

    kept_st = 0.0
    kept_ld = 0.0
    n_promoted = 0

    if quota_bytes > 0 and units:
        # Match HBDK4 L2MPromoter::selectFeature:
        #   - Only units with consumers (`ld > 0`) are promoted;
        #   - allocScore = loaded_bytes / lifeTimeCycle (measured in execution time us);
        #   - Small soft tie-break boost for units already compiled into L2M absorbs
        #     static-PerfModel vs measured-wall-clock noise without blocking cross-quota swaps.
        boost_val = max(1.0, float(compiled_l2m_boost))

        def _score(i: int) -> Tuple[float, float, int]:
            u = units[i]
            dur_us = max(MIN_LIFETIME_US, float(u["t_death"]) - float(u["t_birth"]))
            base = float(u["ld"]) / dur_us
            if u.get("orig_l2m"):
                base *= boost_val
            return (-base, -float(u["ld"]), int(u["birth_seq"]))

        order = sorted(range(len(units)), key=_score)
        placed: List[Tuple[float, float, int, int]] = []
        promoted_mask = [False] * len(units)

        for i in order:
            u = units[i]
            if float(u["ld"]) <= 0.0:
                continue
            sz = int(u["size"])
            if sz <= 0 or sz > quota_bytes:
                continue
            b0, d0 = float(u["t_birth"]), float(u["t_death"])
            conflicts = [
                (plo, phi) for pb, pd, plo, phi in placed if not (pd < b0 or d0 < pb)
            ]
            if not conflicts:
                addr = 0
            else:
                conflicts.sort()
                addr = 0
                for plo, phi in conflicts:
                    if addr + sz <= plo:
                        break
                    if phi > addr:
                        addr = phi
            if addr + sz <= quota_bytes:
                placed.append((b0, d0, addr, addr + sz))
                promoted_mask[i] = True
                n_promoted += 1
                kept_st += u["st"]
                kept_ld += u["ld"]
                # Integrate exact 64B slot generational spans (handles gradual tiled write/free)
                spans = u.get("slot_spans")
                if spans:
                    for (bu, du), nb in spans.items():
                        b_i = max(0, min(n_us - 1, int(bu)))
                        d_i = max(b_i, min(n_us, int(du)))
                        if d_i > b_i and nb > 0:
                            occ_diff[b_i] += nb
                            occ_diff[d_i] -= nb
                else:
                    t0_i = max(0, min(n_us - 1, int(u["t_birth"])))
                    t1_i = max(t0_i + 1, min(n_us, int(u["t_death"]) + 1))
                    occ_diff[t0_i] += sz
                    occ_diff[t1_i] -= sz

        for i, u in enumerate(units):
            is_l2m = promoted_mask[i]
            st_target = l2m_st_bins if is_l2m else ddr_st_act_bins
            ld_target = l2m_ld_bins if is_l2m else ddr_ld_act_bins
            for t_s, t_e, nb in u["st_evs"]:
                _add_interval_bytes(st_target, t_s, t_e, nb, bin_us, n_bins)
            for t_s, t_e, nb in u["ld_evs"]:
                _add_interval_bytes(ld_target, t_s, t_e, nb, bin_us, n_bins)
    else:
        # 0 MiB L2M: all Heap traffic spills to DDR
        for u in units:
            for t_s, t_e, nb in u["st_evs"]:
                _add_interval_bytes(ddr_st_act_bins, t_s, t_e, nb, bin_us, n_bins)
            for t_s, t_e, nb in u["ld_evs"]:
                _add_interval_bytes(ddr_ld_act_bins, t_s, t_e, nb, bin_us, n_bins)

    if np is not None:
        occ_1us_mb = np.cumsum(occ_diff[:n_us]) / MIB
        # Clamp tiny integer-rounding boundary artifacts mathematically to quota_mb
        if quota_mb > 0:
            occ_1us_mb = np.minimum(occ_1us_mb, float(quota_mb))

        l2m_avg_bin: List[float] = []
        l2m_max_bin: List[float] = []
        for b in range(n_bins):
            i0 = b * bin_us
            i1 = min(n_us, (b + 1) * bin_us)
            if i0 >= i1:
                l2m_avg_bin.append(0.0)
                l2m_max_bin.append(0.0)
            else:
                seg = occ_1us_mb[i0:i1]
                l2m_avg_bin.append(round(float(seg.mean()), 3))
                l2m_max_bin.append(round(float(seg.max()), 3))
        avg_mb = float(occ_1us_mb.mean())
        p50_mb = float(np.median(occ_1us_mb))
        p95_mb = float(np.percentile(occ_1us_mb, 95))
        peak_mb = float(occ_1us_mb.max())
    else:
        occ_list: List[float] = []
        acc = 0
        cap_f = float(quota_mb)
        for idx in range(n_us):
            acc += occ_diff[idx]
            val = acc / MIB
            if cap_f > 0.0 and val > cap_f:
                val = cap_f
            occ_list.append(val)
        l2m_avg_bin = []
        l2m_max_bin = []
        for b in range(n_bins):
            i0 = b * bin_us
            i1 = min(n_us, (b + 1) * bin_us)
            if i0 >= i1:
                l2m_avg_bin.append(0.0)
                l2m_max_bin.append(0.0)
            else:
                seg = occ_list[i0:i1]
                l2m_avg_bin.append(round(sum(seg) / len(seg), 3))
                l2m_max_bin.append(round(max(seg), 3))
        sorted_occ = sorted(occ_list)
        n_o = len(sorted_occ)

        def _pct(p: float) -> float:
            if n_o == 0:
                return 0.0
            pos = (p / 100.0) * (n_o - 1)
            lo_i = int(pos)
            hi_i = min(n_o - 1, lo_i + 1)
            frac = pos - lo_i
            return sorted_occ[lo_i] * (1.0 - frac) + sorted_occ[hi_i] * frac

        avg_mb = sum(occ_list) / n_o if n_o else 0.0
        p50_mb = _pct(50.0)
        p95_mb = _pct(95.0)
        peak_mb = sorted_occ[-1] if n_o else 0.0

    ddr_st_act_bytes = max(0.0, total_heap_st_bytes - kept_st)
    ddr_ld_act_bytes = max(0.0, total_heap_ld_bytes - kept_ld)
    saved_bytes = kept_st + kept_ld
    total_ddr_bytes = non_heap_ddr_bytes + ddr_st_act_bytes + ddr_ld_act_bytes
    frame_s = max(latency_us, 1.0) / 1e6
    total_heap_bytes = total_heap_st_bytes + total_heap_ld_bytes

    return {
        "quota_mb": round(float(quota_mb), 2),
        "n_units_total": len(units),
        "n_units_promoted": n_promoted,
        "l2m_avg_mb": round(avg_mb, 2),
        "l2m_p50_mb": round(p50_mb, 2),
        "l2m_p95_mb": round(p95_mb, 2),
        "l2m_peak_mb": round(peak_mb, 2),
        "l2m_avg_pct": round(avg_mb / quota_mb * 100.0, 1) if quota_mb > 0 else 0.0,
        "l2m_peak_pct": round(peak_mb / quota_mb * 100.0, 1) if quota_mb > 0 else 0.0,
        "l2m_st_mb": round(kept_st / MIB, 2),
        "l2m_ld_mb": round(kept_ld / MIB, 2),
        "ddr_st_act_mb": round(ddr_st_act_bytes / MIB, 2),
        "ddr_ld_act_mb": round(ddr_ld_act_bytes / MIB, 2),
        "ddr_total_mb": round(total_ddr_bytes / MIB, 2),
        "ddr_saved_vs_0m_mb": round(saved_bytes / MIB, 2),
        "heap_covered_pct": round(saved_bytes / total_heap_bytes * 100.0, 1) if total_heap_bytes > 0 else 0.0,
        "ddr_bw_gbps": round(total_ddr_bytes / frame_s / 1e9, 2),
        "ddr_bw_avoided_gbps": round(saved_bytes / frame_s / 1e9, 2),
        "curves": {
            "l2m_avg": l2m_avg_bin,
            "l2m_max": l2m_max_bin,
            "l2m_ld": [round(float(x * scale_gbps), 2) for x in l2m_ld_bins],
            "l2m_st": [round(float(x * scale_gbps), 2) for x in l2m_st_bins],
            "ddr_ld_act": [round(float(x * scale_gbps), 2) for x in ddr_ld_act_bins],
            "ddr_st_act": [round(float(x * scale_gbps), 2) for x in ddr_st_act_bins],
        },
    }


def _default_whatif_quotas(
    whole_chip_l2m_mb: float,
    compiled_l2m_mb: float,
    explicit_quotas: Optional[Sequence[float]] = None,
) -> List[float]:
    if whole_chip_l2m_mb <= 0.0 and not explicit_quotas:
        return [0.0]
    if explicit_quotas:
        base = [round(float(q), 2) for q in explicit_quotas if float(q) >= 0.0]
    elif whole_chip_l2m_mb <= 12.5:
        base = list(DEFAULT_WHATIF_QUOTAS_S6P)
    else:
        base = list(DEFAULT_WHATIF_QUOTAS_J6P)
    quotas = set(base)
    quotas.add(0.0)
    if compiled_l2m_mb > 0.0:
        quotas.add(round(float(compiled_l2m_mb), 2))
    return sorted(q for q in quotas if q <= max(whole_chip_l2m_mb, compiled_l2m_mb, max(base, default=0.0)) + 1e-6)


def build_l2m_whatif_suite(
    heap_events_by_reg: Dict[Tuple[str, str], List[Tuple[Any, ...]]],
    *,
    reg_sizes: Optional[Dict[Tuple[str, str], int]],
    compiled_l2m_mb: float,
    whole_chip_l2m_mb: float,
    latency_us: float,
    bin_us: int,
    n_bins: int,
    non_heap_ddr_bytes: float,
    actual_l2m_bytes: float,
    actual_l2m_avg_bin: Optional[Sequence[float]] = None,
    quotas_mb: Optional[Sequence[float]] = None,
    redline_gbps_per_mb: float = 1.0,
    compiled_l2m_boost: float = COMPILED_L2M_TIEBREAK_BOOST,
) -> Dict[str, Any]:
    """Build the full multi-quota L2M occupancy & DDR spill what-if simulation suite."""
    if whole_chip_l2m_mb <= 0.0 and compiled_l2m_mb <= 0.0 and not quotas_mb:
        return {
            "supported": False,
            "reason": "Chip has no physical L2M",
            "whole_chip_l2m_mb": 0.0,
            "compiled_l2m_mb": 0.0,
            "quotas_mb": [0.0],
            "sweep_rows": [],
            "results_by_quota": {},
        }
    units, unattr_ld = reconstruct_heap_tensor_units(heap_events_by_reg, reg_sizes=reg_sizes)
    total_heap_st = sum(u["st"] for u in units)
    total_heap_ld = sum(u["ld"] for u in units)
    total_heap_bytes = total_heap_st + total_heap_ld
    target_quotas = _default_whatif_quotas(whole_chip_l2m_mb, compiled_l2m_mb, quotas_mb)

    results_by_quota: Dict[str, Dict[str, Any]] = {}
    sweep_rows: List[Dict[str, Any]] = []
    prev_q = 0.0
    prev_bw = 0.0
    best_bw_so_far = 0.0

    for q in target_quotas:
        sim = simulate_single_l2m_quota(
            units,
            q,
            latency_us=latency_us,
            bin_us=bin_us,
            n_bins=n_bins,
            non_heap_ddr_bytes=non_heap_ddr_bytes,
            total_heap_st_bytes=total_heap_st,
            total_heap_ld_bytes=total_heap_ld,
            compiled_l2m_boost=compiled_l2m_boost,
        )
        q_key = f"{q:g}"
        bw_saved = sim["ddr_bw_avoided_gbps"]
        # Track monotonic envelope (compiler searchL2mSize picks best q <= L)
        is_frag_dip = bw_saved < best_bw_so_far - 0.01
        best_bw_so_far = max(best_bw_so_far, bw_saved)
        delta_q = q - prev_q
        delta_bw = bw_saved - prev_bw
        marg_yield = (delta_bw / delta_q) if delta_q > 0 else 0.0
        avg_yield = (bw_saved / q) if q > 0 else 0.0
        sim["avg_yield_gbps_per_mb"] = round(avg_yield, 3)
        sim["marginal_yield_gbps_per_mb"] = round(marg_yield, 3)
        sim["meets_marginal_redline"] = bool(q > 0 and marg_yield >= redline_gbps_per_mb)
        sim["is_frag_dip"] = bool(is_frag_dip)
        results_by_quota[q_key] = sim

        sweep_rows.append({
            "quota_key": q_key,
            "quota_mb": sim["quota_mb"],
            "l2m_avg_mb": sim["l2m_avg_mb"],
            "l2m_peak_mb": sim["l2m_peak_mb"],
            "l2m_avg_pct": sim["l2m_avg_pct"],
            "l2m_peak_pct": sim["l2m_peak_pct"],
            "ddr_st_act_mb": sim["ddr_st_act_mb"],
            "ddr_ld_act_mb": sim["ddr_ld_act_mb"],
            "ddr_total_mb": sim["ddr_total_mb"],
            "ddr_saved_vs_0m_mb": sim["ddr_saved_vs_0m_mb"],
            "heap_covered_pct": sim["heap_covered_pct"],
            "ddr_bw_gbps": sim["ddr_bw_gbps"],
            "ddr_bw_avoided_gbps": sim["ddr_bw_avoided_gbps"],
            "avg_yield_gbps_per_mb": sim["avg_yield_gbps_per_mb"],
            "marginal_yield_gbps_per_mb": sim["marginal_yield_gbps_per_mb"],
            "meets_marginal_redline": sim["meets_marginal_redline"],
            "is_frag_dip": sim["is_frag_dip"],
        })
        prev_q = q
        prev_bw = bw_saved

    # Self-validation accuracy check at the compiled L2M quota (both traffic AND occupancy curve!)
    validation = None
    if compiled_l2m_mb > 0:
        ckey = f"{round(float(compiled_l2m_mb), 2):g}"
        if ckey in results_by_quota:
            sim_c = results_by_quota[ckey]
            sim_l2m_mb = sim_c["ddr_saved_vs_0m_mb"]
            act_l2m_mb = round(actual_l2m_bytes / MIB, 2)
            err_heap_pct = (
                round((sim_l2m_mb - act_l2m_mb) / (total_heap_bytes / MIB) * 100.0, 2)
                if total_heap_bytes > 0
                else 0.0
            )
            validation = {
                "compiled_l2m_mb": round(float(compiled_l2m_mb), 2),
                "actual_l2m_traffic_mb": act_l2m_mb,
                "simulated_l2m_traffic_mb": sim_l2m_mb,
                "err_pct_of_heap": err_heap_pct,
            }
            if actual_l2m_avg_bin:
                a_avg, s_avg, mae_mb, corr_r = _compute_curve_agreement(
                    actual_l2m_avg_bin, sim_c["curves"]["l2m_avg"]
                )
                validation["actual_l2m_avg_mb"] = round(a_avg, 2)
                validation["simulated_l2m_avg_mb"] = round(s_avg, 2)
                validation["occ_mae_mb"] = round(mae_mb, 3)
                validation["occ_pearson_r"] = round(corr_r, 4)

    return {
        "method": "HbdkPromoteL2mPass 2D Address-Aware First-Fit (slot-exact spans, allocScore = loaded_bytes / lifeTime_us)",
        "compiled_l2m_mb": round(float(compiled_l2m_mb), 2),
        "whole_chip_l2m_mb": round(float(whole_chip_l2m_mb), 2),
        "total_heap_mb": round(total_heap_bytes / MIB, 2),
        "total_heap_st_mb": round(total_heap_st / MIB, 2),
        "total_heap_ld_mb": round(total_heap_ld / MIB, 2),
        "non_heap_ddr_mb": round(non_heap_ddr_bytes / MIB, 2),
        "n_tensor_units": len(units),
        "unattributed_load_mb": round(unattr_ld / MIB, 3),
        "redline_gbps_per_mb": redline_gbps_per_mb,
        "quotas_mb": target_quotas,
        "quota_keys": [f"{q:g}" for q in target_quotas],
        "validation_at_compiled": validation,
        "sweep_summary": sweep_rows,
        "by_quota": results_by_quota,
    }
