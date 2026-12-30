#!/usr/bin/env python3
"""Layer-2 (Deep B30 ACU) on-chip L1M/L2M occupancy and 5-way DDR traffic extractor.

Supports J6P (nash-p, 4 cores, 8 MiB L1M, 24 MiB L2M), J6H (nash-h, 3 cores, 8 MiB L1M,
24 MiB L2M), J6M (nash-m, 1 core, 6 MiB L1M, 0 MiB L2M), and S6P (nash-starry-p, 4 cores,
8 MiB L1M, 12 MiB L2M) with board-queried dynamic BPU clock frequency and automatic HWPERF
tick calibration. Preserves 100% API and `occ.json` schema compatibility for `bpu-qat-bc-hpc-opt`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import chip_specs  # noqa: E402
import l2m_whatif_simulator as l2m_sim  # noqa: E402
import phase_classifier  # noqa: E402
import vpu_disas_engine as vde  # noqa: E402
from acu_disas_engine import (  # noqa: E402, F401
    BROADCAST_VAE_ENG,
    HW_MAP_ENG,
    UNIT_GROUP_IDX,
    UNIT_GROUPS,
    exact_live_occupancy,
    lookup_dbg_layer,
    merge_timeline_events,
    parse_debug_info_index,
    parse_gpr_maps,
    parse_hwperf_log,
    parse_hwperf_log_calibrated,
    read_elf_funccalls,
    read_elf_sections,
    union_len,
)

# Backward-compat alias in case external scripts inspect parse_disas_registers
parse_disas_registers = parse_gpr_maps
build_classifier = phase_classifier.build_layer_classifier


class AlignmentMismatchError(RuntimeError):
    """Raised when static ACU triggers and dynamic HWPERF events are not 1:1 (e.g. MoE branches)."""

    def __init__(self, message: str, selfcheck: Dict[str, Any]):
        super().__init__(message)
        self.selfcheck = selfcheck


def _auto_bin_us(lat_us: float, explicit_bin_us: Optional[int]) -> int:
    if explicit_bin_us is not None and explicit_bin_us > 0:
        return explicit_bin_us
    raw_bin = max(1, int(round(lat_us / 1300.0)))
    for cand in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500):
        if cand >= raw_bin:
            return cand
    return 500


def extract_core_occupancy(
    *,
    hbm_path: str,
    hwperf_log_path: str,
    perf_json_path: str,
    label: str,
    core: int = 0,
    disas_bin: Optional[str] = None,
    l1m_mb: Optional[float] = None,
    l2m_mb: Optional[float] = None,
    bin_us: Optional[int] = None,
    seg_rules: Optional[str] = None,
    phase_rules_py: Optional[str] = None,
    kind: Optional[str] = None,
    vpu_l1m: str = "layer",
    sim_l2m_quotas: Optional[List[float]] = None,
    chip_override: Optional[str] = None,
    freq_hz: Optional[int] = None,
    allow_mismatch: bool = False,
) -> Dict[str, Any]:
    """Run Layer-2 B30 ACU disassembly + HWPERF 1:1 alignment for one core and return payload dict."""
    resolved_disas = disas_bin or shutil.which("hbrt4-disas") or "hbrt4-disas"
    with open(perf_json_path, encoding="utf-8") as fh_pj:
        pj = json.load(fh_pj)
    csg = (
        pj["coreSummaryGroup"][core]
        if "coreSummaryGroup" in pj and core < len(pj["coreSummaryGroup"])
        else pj["summary"]
    )
    lat_us = float(pj["summary"]["performance"]["latency (us)"])
    ddr_meta = csg["DDR access data"]
    march_name = chip_override or pj["summary"].get("model info", {}).get("BPU march", "nash-p")

    spec = chip_specs.resolve_chip_spec(
        march_name,
        freq_hz=freq_hz,
        search_dir=os.path.dirname(os.path.abspath(hwperf_log_path)),
    )
    eff_l1m_mb = float(l1m_mb) if l1m_mb is not None else spec["l1m_per_core_mb"]
    n_vae = int(spec.get("vae_engines_per_core", 5))
    active_vae_names = {f"Vae{k}" for k in range(n_vae)}
    active_vae_engs = [e for e, name in vde.VAE_ENG_MAP.items() if name in active_vae_names]

    with open(hbm_path, "rb") as fh:
        hbm_bytes = fh.read()
    hbm_secs = read_elf_sections(hbm_bytes)
    if ".horizon.acu_elf" not in hbm_secs:
        raise RuntimeError(f"HBM {hbm_path} has no .horizon.acu_elf section")
    _, acu_off, acu_sz = hbm_secs[".horizon.acu_elf"]
    acu_bytes = hbm_bytes[acu_off : acu_off + acu_sz]
    acu_secs = read_elf_sections(acu_bytes)
    funccalls = read_elf_funccalls(acu_bytes, acu_secs)

    has_dbg = ".horizon.debug_info" in acu_secs
    dbg_bytes = b""
    dbg_index: Dict[str, tuple[int, int]] = {}
    if has_dbg:
        _, dbg_off, dbg_sz = acu_secs[".horizon.debug_info"]
        dbg_bytes = acu_bytes[dbg_off : dbg_off + dbg_sz]
        dbg_index = parse_debug_info_index(dbg_bytes)

    gmaps, disas_l2m_bytes = parse_gpr_maps(hbm_path, resolved_disas, core_id=core)
    if len(funccalls) != len(gmaps):
        core_fcs = [fc for fc in funccalls if f"core_{core}" in fc[0] or f"core{core}" in fc[0]]
        if len(core_fcs) == len(gmaps):
            funccalls = core_fcs
        else:
            raise AlignmentMismatchError(
                f"funcCall count ({len(funccalls)}) != hbrt4-disas task count ({len(gmaps)}) for core {core}",
                {"funccalls": len(funccalls), "gmaps": len(gmaps)},
            )

    hw_intervals, hw_max_t, ticks_per_us = parse_hwperf_log_calibrated(
        hwperf_log_path, target_latency_us=lat_us
    )

    l2m_cap_bytes = (
        int(round(l2m_mb * 1048576))
        if l2m_mb is not None
        else int(ddr_meta.get("l2 memory") or disas_l2m_bytes or 0)
    )
    # Clamp single-core L2M ceiling to whole-chip physical L2M on S6P (12 MiB) / J6P (24 MiB)
    max_chip_l2m_bytes = int(round(spec["whole_chip_l2m_mb"] * 1048576))
    if l2m_mb is None and l2m_cap_bytes > max_chip_l2m_bytes:
        l2m_cap_bytes = max_chip_l2m_bytes
    l2m_cap_mb = round(l2m_cap_bytes / 1048576.0, 2)
    l1m_slots = int(round(eff_l1m_mb * 1048576 / 128))
    l2m_slots = l2m_cap_bytes // 64 if l2m_cap_bytes > 0 else 0

    eff_bin_us = _auto_bin_us(lat_us, bin_us)
    layer_details = csg.get("layer details", [])
    combined_layer_names = [r.get("layer name", "") for r in layer_details] + [
        r.get("source_layer_names", "")
        for core_rows in pj.get("details", [])
        if isinstance(core_rows, list)
        for r in core_rows
    ]
    classify_layer, seg_order = phase_classifier.build_layer_classifier(
        rules_path=seg_rules,
        layer_names=combined_layer_names,
        phase_rules_py=phase_rules_py,
        kind=kind,
    )
    seg_idx_map = {s: i for i, s in enumerate(seg_order)}

    layer_ops: Dict[str, int] = {}
    seg_total_ops: Counter = Counter()
    for r in layer_details:
        ln = r.get("layer name", "")
        ops = int(r.get("origin ops", 0))
        if ops > 0:
            layer_ops[ln] = ops
            seg_total_ops[classify_layer(ln)] += ops

    perf_meta = pj.get("summary", {}).get("performance", {}) or {}
    eff_ops_whole = int(
        round(
            float(
                perf_meta.get("BPU OPs per run (effective)")
                or perf_meta.get("original float ops")
                or 0.0
            )
        )
    )
    n_cores_pj = max(1, len(pj.get("details", [])) or 1)
    fallback_core_ops = int(round(eff_ops_whole / float(n_cores_pj))) if eff_ops_whole > 0 else 0
    if not seg_total_ops and fallback_core_ops > 0 and seg_order:
        seg_total_ops[seg_order[0]] += fallback_core_ops

    details_core = pj["details"][core] if "details" in pj and core < len(pj["details"]) else []
    vpu_rows_json = [r for r in details_core if r.get("inst_type") == "VPU"]
    spu_rows_json = [r for r in details_core if r.get("inst_type") == "SPU"]

    hw_idx = {u: 0 for u in hw_intervals}
    l1m_events: List[tuple] = []
    l2m_events: List[tuple] = []
    if np is None:
        raise RuntimeError(
            "numpy is required by extract_mem_occupancy.extract_occupancy(); install numpy before running Layer-2 ACU extraction."
        )
    heap_events_by_reg: Dict[tuple[str, str], List[tuple]] = defaultdict(list)
    heap_reg_sizes: Dict[tuple[str, str], int] = {}
    non_heap_l2m_bytes = 0.0
    t_seq = 0

    nbins = int(lat_us / eff_bin_us) + 2
    bw = {k: np.zeros(nbins, dtype=np.float64) for k in (
        "ddr_ld_wt", "ddr_ld_act", "ddr_ld_in", "ddr_st_act", "ddr_st_out", "l2m_ld", "l2m_st"
    )}
    vpu_ops_per_bin = np.zeros(nbins, dtype=np.float64)
    vae_ops_per_bin = np.zeros(nbins, dtype=np.float64)
    vae_total_ops = 0
    seg_vae_ops: Counter = Counter()
    seg_vpu_ops: Counter = Counter()
    seg_bytes = {k: Counter() for k in bw}
    seg_tae_ivs: Dict[str, list] = defaultdict(list)
    seg_all_ivs: Dict[str, list] = defaultdict(list)
    seg_unit_ivs: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    unit_all_ivs: Dict[str, list] = defaultdict(list)
    layer_tae_ivs: Dict[str, list] = defaultdict(list)
    raw_timeline: List[tuple] = []
    cat_totals: Counter = Counter()

    def add_bytes_to_bins(arr: Any, t_s: float, t_e: float, nbytes: float) -> None:
        # HWPERF-10: Use exact `dur = t_e - t_s` without 50ns clamping so sub-50ns straddling transfers lose 0 bytes.
        if nbytes <= 0 or nbins <= 0:
            return
        dur = t_e - t_s
        b0 = max(0, min(nbins - 1, int(t_s / eff_bin_us)))
        if dur <= 0.0:
            arr[b0] += nbytes
            return
        b1 = max(0, min(nbins - 1, int(t_e / eff_bin_us)))
        if b0 >= b1:
            arr[b0] += nbytes
            return
        for b in range(b0, b1 + 1):
            ov = min(t_e, (b + 1) * eff_bin_us) - max(t_s, b * eff_bin_us)
            if ov > 0.0:
                arr[b] += nbytes * (ov / dur)

    for (fc_name, buf), gmap in zip(funccalls, gmaps):
        iv_off = dbg_index[fc_name][0] if (has_dbg and fc_name in dbg_index) else -1
        regs = {e: {} for e in list(HW_MAP_ENG.keys()) + [BROADCAST_VAE_ENG]}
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
            # Bit 2 of `sub` (sub & 4) is the B30 ACU GO trigger bit:
            #   - B30PA (J6P/S6P): bank 1 + GO => sub == 5
            #   - B30GA (J6M/J6E): Load/Store emits B30AcuOpDummy on bank 3 + GO => sub == 7 (`needSetClkBeforeLdStGo`)
            if (sub & 4) == 0:
                regs[eng][reg_idx] = val52
                if eng == BROADCAST_VAE_ENG:
                    for v_eng in active_vae_engs:
                        regs[v_eng][reg_idx] = val52
                continue

            go_reg_idx = ((sub & 0x3) << 4) | (b6 >> 4)
            regs[eng][go_reg_idx] = val52
            if eng == BROADCAST_VAE_ENG:
                for v_eng in active_vae_engs:
                    regs[v_eng][go_reg_idx] = val52

            t_seq += 1
            r = regs[eng]
            layer_str = lookup_dbg_layer(dbg_bytes, iv_off, wi) if iv_off >= 0 else ""
            seg_name = classify_layer(layer_str)
            if seg_name not in seg_idx_map:
                seg_idx_map[seg_name] = len(seg_order)
                seg_order.append(seg_name)
            seg_id = seg_idx_map[seg_name]

            if eng == BROADCAST_VAE_ENG:
                if any(hw_idx[f"Vae{k}"] >= len(hw_intervals[f"Vae{k}"]) for k in range(n_vae)):
                    raise AlignmentMismatchError(f"Broadcast VAE ran past HWPERF Vae0..{n_vae - 1} events", {})
                t_s = min(hw_intervals[f"Vae{k}"][hw_idx[f"Vae{k}"]][0] for k in range(n_vae))
                t_e = max(hw_intervals[f"Vae{k}"][hw_idx[f"Vae{k}"]][1] for k in range(n_vae))
                for k in range(n_vae):
                    hw_idx[f"Vae{k}"] += 1
                v = r.get(0x05, 0)
                if v >> 48:
                    s = v & 0xFFFF
                    sz = ((v >> 16) & 0xFFFF) + 1
                    l1m_events.append((t_s, t_e, False, s, s + sz, layer_str))
                cfg_v = r.get(0x10, 0)
                func_v = (cfg_v >> 36) & 0xF
                tsz_v = r.get(0x06, 0) if func_v == 5 else (r.get(0x02, 0) or r.get(0x06, 0))
                rep_v = max(1, (r.get(0x04, 0) >> 16) & 0xFFFF)
                bcast_ops = vde._vae_tensor_elements(tsz_v) * rep_v * vde._vae_ops_per_elem(cfg_v) * n_vae
                if bcast_ops > 0:
                    vae_total_ops += bcast_ops
                    seg_vae_ops[seg_name] += bcast_ops
                    add_bytes_to_bins(vae_ops_per_bin, t_s, t_e, float(bcast_ops))
                raw_timeline.append((UNIT_GROUP_IDX["VAE"], seg_id, t_s, t_e))
                unit_all_ivs["VAE"].append((t_s, t_e))
                seg_all_ivs[seg_name].append((t_s, t_e))
                seg_unit_ivs[seg_name]["VAE"].append((t_s, t_e))
                continue

            uname = HW_MAP_ENG[eng]
            if hw_idx[uname] >= len(hw_intervals[uname]):
                raise AlignmentMismatchError(
                    f"Static ACU trigger count exceeded HWPERF {uname} events (conditional/MoE graph)",
                    {"unit": uname, "hwperf_len": len(hw_intervals[uname])},
                )
            t_s, t_e = hw_intervals[uname][hw_idx[uname]]
            hw_idx[uname] += 1

            if uname.startswith("Load"):
                ug_name = "LOAD"
                v = r.get(0x01, 0)
                if v >> 48:
                    s = v & 0xFFFF
                    sz = ((v >> 16) & 0xFFFF) + 1
                    l1m_events.append((t_s, t_e, True, s, s + sz, layer_str))
                r18 = r.get(0x18, 0)
                gpr = ((r18 >> 32) & 0x1F) | (((r18 >> 37) & 1) << 5)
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
                    off27 -= (1 << 27)
                ext5 = (w >> 27) & 0x1F
                if ext5 & 16:
                    ext5 -= 32
                addr_b = (ext5 << 32) + off27 * 32
                rn, cat, loc = gmap.get(gpr, ("?", "?", "?"))
                # HWPERF-10: Only Heap allocations belong in `heap_events_by_reg`; non-Heap L2m
                # transfers (e.g. pinned Param weights / ModelInput) are tracked in `non_heap_l2m_bytes`
                # so L2M What-If preserves 100% of traffic across all simulated quotas.
                if cat == "Heap":
                    hkey = (rn, loc)
                    heap_events_by_reg[hkey].append(
                        (t_seq, t_s, t_e, False, addr_b, inner_b, sz0, sz1, s0, s1, tot_b)
                    )
                elif loc == "L2m":
                    non_heap_l2m_bytes += tot_b
                if loc == "L2m":
                    key = "l2m_ld"
                    l2m_events.append((t_s, t_e, False, addr_b, inner_b, sz0, s0, tot_b, layer_str, sz1, s1))
                elif "Param" in cat:
                    key = "ddr_ld_wt"
                elif "ModelInput" in cat:
                    key = "ddr_ld_in"
                else:
                    key = "ddr_ld_act"
                cat_totals[key] += tot_b
                seg_bytes[key][seg_name] += tot_b
                add_bytes_to_bins(bw[key], t_s, t_e, tot_b)

            elif uname.startswith("Store"):
                ug_name = "STORE"
                v = r.get(0x05, 0)
                if v >> 48:
                    s = v & 0xFFFF
                    sz = ((v >> 16) & 0xFFFF) + 1
                    l1m_events.append((t_s, t_e, False, s, s + sz, layer_str))
                r18 = r.get(0x18, 0)
                gpr = ((r18 >> 32) & 0x1F) | (((r18 >> 37) & 1) << 5)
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
                    off27 -= (1 << 27)
                ext5 = (w >> 27) & 0x1F
                if ext5 & 16:
                    ext5 -= 32
                addr_b = (ext5 << 32) + off27 * 32
                rn, cat, loc = gmap.get(gpr, ("?", "?", "?"))
                if cat == "Heap":
                    hkey = (rn, loc)
                    heap_events_by_reg[hkey].append(
                        (t_seq, t_s, t_e, True, addr_b, inner_b, sz0, sz1, s0, s1, tot_b)
                    )
                elif loc == "L2m":
                    non_heap_l2m_bytes += tot_b
                if loc == "L2m":
                    key = "l2m_st"
                    l2m_events.append((t_s, t_e, True, addr_b, inner_b, sz0, s0, tot_b, layer_str, sz1, s1))
                elif "ModelOutput" in cat:
                    key = "ddr_st_out"
                else:
                    key = "ddr_st_act"
                cat_totals[key] += tot_b
                seg_bytes[key][seg_name] += tot_b
                add_bytes_to_bins(bw[key], t_s, t_e, tot_b)

            elif uname.startswith("Tae"):
                ug_name = "TAE"
                for lr, is_w in ((0x01, True), (0x05, False), (0x09, False)):
                    v = r.get(lr, 0)
                    if v >> 48:
                        s = v & 0xFFFF
                        sz = ((v >> 16) & 0xFFFF) + 1
                        l1m_events.append((t_s, t_e, is_w, s, s + sz, layer_str))
                w14 = r.get(0x14, 0)
                if w14:
                    ws = w14 & 0xFFFF
                    wsz = ((w14 >> 16) & 0xFFFF) * 2
                    if wsz > 0 and ws + wsz <= l1m_slots:
                        l1m_events.append((t_s, t_e, False, ws, ws + wsz, layer_str))
                seg_tae_ivs[seg_name].append((t_s, t_e))
                if layer_str in layer_ops:
                    layer_tae_ivs[layer_str].append((t_s, t_e))

            elif uname.startswith("Vae"):
                ug_name = "VAE"
                for lr, is_w in ((0x01, True), (0x05, False), (0x09, False), (0x0D, False)):
                    v = r.get(lr, 0)
                    if v >> 48:
                        s = v & 0xFFFF
                        sz = ((v >> 16) & 0xFFFF) + 1
                        l1m_events.append((t_s, t_e, is_w, s, s + sz, layer_str))
                cfg_v = r.get(0x10, 0)
                func_v = (cfg_v >> 36) & 0xF
                tsz_v = r.get(0x06, 0) if func_v == 5 else (r.get(0x02, 0) or r.get(0x06, 0))
                rep_v = max(1, (r.get(0x04, 0) >> 16) & 0xFFFF)
                v_ops = vde._vae_tensor_elements(tsz_v) * rep_v * vde._vae_ops_per_elem(cfg_v)
                if v_ops > 0:
                    vae_total_ops += v_ops
                    seg_vae_ops[seg_name] += v_ops
                    add_bytes_to_bins(vae_ops_per_bin, t_s, t_e, float(v_ops))

            elif uname.startswith("Trans"):
                ug_name = "TRANS"
                for lr, is_w in ((0x01, True), (0x05, False)):
                    v = r.get(lr, 0)
                    if v >> 48:
                        s = v & 0xFFFF
                        sz = ((v >> 16) & 0xFFFF) + 1
                        l1m_events.append((t_s, t_e, is_w, s, s + sz, layer_str))
            else:
                ug_name = "AAE"
                for lr, is_w in ((0x01, True), (0x05, False)):
                    v = r.get(lr, 0)
                    if v >> 48:
                        s = v & 0xFFFF
                        sz = ((v >> 16) & 0xFFFF) + 1
                        l1m_events.append((t_s, t_e, is_w, s, s + sz, layer_str))

            raw_timeline.append((UNIT_GROUP_IDX[ug_name], seg_id, t_s, t_e))
            unit_all_ivs[ug_name].append((t_s, t_e))
            seg_all_ivs[seg_name].append((t_s, t_e))
            seg_unit_ivs[seg_name][ug_name].append((t_s, t_e))

    # Extract zero-debug-info VPU launches directly from .horizon.acu_elf + .horizon.vpu_elf
    static_vpu_launches = vde.extract_acu_vpu_launches(
        hbm_bytes=hbm_bytes,
        hbm_secs=hbm_secs,
        acu_bytes=acu_bytes,
        acu_secs=acu_secs,
        funccalls=funccalls,
        l1m_max_bytes=int(round(eff_l1m_mb * 1048576)),
    )
    aligned_vpu_launches: List[Dict[str, Any]] = []
    vpu_total_ops = 0
    vpu_l1m_rd_bytes = 0
    vpu_l1m_wr_bytes = 0
    vpu_engine_us = 0.0
    vpu_align_ok = True
    for vpu_u in ("Vpu0", "Vpu1"):
        hw_v = hw_intervals.get(vpu_u, [])
        st_v = static_vpu_launches.get(vpu_u, [])
        if st_v and len(st_v) == len(hw_v):
            for (t_s, t_e), st_item in zip(hw_v, st_v):
                prof = st_item.get("profile") or {}
                fc_nm = st_item.get("func_call", "")
                wi_v = int(st_item.get("word_idx") or 0)
                iv_off_v = dbg_index[fc_nm][0] if (has_dbg and fc_nm in dbg_index) else -1
                l_str_v = lookup_dbg_layer(dbg_bytes, iv_off_v, wi_v) if iv_off_v >= 0 else ""
                seg_nm_v = classify_layer(l_str_v)
                ops_v = int(prof.get("total_ops") or 0)
                rd_v = int(prof.get("l1m_read_bytes") or 0)
                wr_v = int(prof.get("l1m_write_bytes") or 0)
                vpu_total_ops += ops_v
                vpu_l1m_rd_bytes += rd_v
                vpu_l1m_wr_bytes += wr_v
                vpu_engine_us += max(0.0, t_e - t_s)
                if ops_v > 0:
                    seg_vpu_ops[seg_nm_v] += ops_v
                    add_bytes_to_bins(vpu_ops_per_bin, t_s, t_e, float(ops_v))
                aligned_vpu_launches.append({
                    "unit": vpu_u,
                    "t_start": t_s,
                    "t_end": t_e,
                    "seg_name": seg_nm_v,
                    "profile": prof,
                })
        else:
            if st_v and hw_v and len(st_v) != len(hw_v):
                vpu_align_ok = False
            for t_s, t_e in hw_v:
                vpu_engine_us += max(0.0, t_e - t_s)
                aligned_vpu_launches.append({
                    "unit": vpu_u,
                    "t_start": t_s,
                    "t_end": t_e,
                    "seg_name": classify_layer(""),
                    "profile": None,
                })

    if vpu_rows_json:
        for vr in vpu_rows_json:
            t_s = float(vr.get("start_time (us)", vr.get("start_time", 0.0)))
            t_e = t_s + float(vr.get("working_time (us)", vr.get("working_time", 0.0)))
            seg_name = classify_layer(vr.get("source_layer_names", ""))
            if seg_name not in seg_idx_map:
                seg_idx_map[seg_name] = len(seg_order)
                seg_order.append(seg_name)
            seg_id = seg_idx_map[seg_name]
            raw_timeline.append((UNIT_GROUP_IDX["VPU"], seg_id, t_s, t_e))
            unit_all_ivs["VPU"].append((t_s, t_e))
            seg_all_ivs[seg_name].append((t_s, t_e))
            seg_unit_ivs[seg_name]["VPU"].append((t_s, t_e))
    else:
        # On debug=False stripped HBMs, `pj["details"]` is empty (`[[]]`).
        # Recover exact Vpu0/Vpu1 intervals from calibrated `.core_0.log` + ELF disassembly!
        for vl in aligned_vpu_launches:
            t_s, t_e = float(vl["t_start"]), float(vl["t_end"])
            seg_name = str(vl["seg_name"])
            if seg_name not in seg_idx_map:
                seg_idx_map[seg_name] = len(seg_order)
                seg_order.append(seg_name)
            seg_id = seg_idx_map[seg_name]
            raw_timeline.append((UNIT_GROUP_IDX["VPU"], seg_id, t_s, t_e))
            unit_all_ivs["VPU"].append((t_s, t_e))
            seg_all_ivs[seg_name].append((t_s, t_e))
            seg_unit_ivs[seg_name]["VPU"].append((t_s, t_e))

    l1m_events_acu = list(l1m_events)
    l1m_events_strict = list(l1m_events)
    vpu_ext_events = spu_ext_events = vpu_rows_matched = spu_rows_matched = 0
    if vpu_l1m != "off" and vpu_rows_json and has_dbg:
        ranges_by_layer = defaultdict(set)
        for ev in l1m_events_acu:
            if ev[5]:
                ranges_by_layer[ev[5]].add((ev[3], ev[4]))
        for inst_type, rows in (("VPU", vpu_rows_json), ("SPU", spu_rows_json)):
            for vr in rows:
                rngs = ranges_by_layer.get(vr.get("source_layer_names", ""))
                if not rngs:
                    continue
                if inst_type == "VPU":
                    vpu_rows_matched += 1
                else:
                    spu_rows_matched += 1
                t_s = float(vr.get("start_time (us)", vr.get("start_time", 0.0)))
                t_e = t_s + float(vr.get("working_time (us)", vr.get("working_time", 0.0)))
                for s, e in rngs:
                    l1m_events.append((t_s, t_e, False, s, e, ""))
                    l1m_events_strict.append((t_s, t_e, 2, s, e, ""))
                    if inst_type == "VPU":
                        vpu_ext_events += 1
                    else:
                        spu_ext_events += 1
        if vpu_l1m == "layer_strict":
            l1m_events = l1m_events_strict
    elif vpu_l1m != "off" and aligned_vpu_launches:
        # Zero-debug-info CB0 L1M pointer envelope recovery (`CB[511..]`)
        for vl in aligned_vpu_launches:
            prof = vl.get("profile")
            if not prof:
                continue
            ptrs = prof.get("pointer_addrs") or []
            spans = prof.get("pointer_spans") or []
            if not ptrs:
                continue
            vpu_rows_matched += 1
            t_s, t_e = float(vl["t_start"]), float(vl["t_end"])
            for p_idx, addr_b in enumerate(ptrs):
                span_b = spans[p_idx] if p_idx < len(spans) else 4096
                s_slot = max(0, min(l1m_slots, int(addr_b) // 128))
                e_slot = max(s_slot, min(l1m_slots, (int(addr_b) + int(span_b) + 127) // 128))
                if e_slot > s_slot:
                    l1m_events.append((t_s, t_e, False, s_slot, e_slot, ""))
                    l1m_events_strict.append((t_s, t_e, 2, s_slot, e_slot, ""))
                    vpu_ext_events += 1
        if vpu_l1m == "layer_strict":
            l1m_events = l1m_events_strict

    align_mismatches = {
        u: (hw_idx[u], len(hw_intervals[u]))
        for u in HW_MAP_ENG.values()
        if hw_idx[u] != len(hw_intervals[u])
    }
    ddr_ld_sum = cat_totals["ddr_ld_wt"] + cat_totals["ddr_ld_act"] + cat_totals["ddr_ld_in"]
    ddr_st_sum = cat_totals["ddr_st_act"] + cat_totals["ddr_st_out"]

    def _maybe_int(key: str) -> Optional[int]:
        v = ddr_meta.get(key)
        return None if v is None else int(v)

    exp_ddr_ld = _maybe_int("DDR loaded bytes per run")
    exp_ddr_st = _maybe_int("DDR stored bytes per run")
    exp_l2m_ld = _maybe_int("L2M loaded bytes per run")
    exp_l2m_st = _maybe_int("L2M stored bytes per run")

    selfcheck = {
        "engine_alignment_mismatches": align_mismatches,
        "ddr_load_diff_bytes": 0 if exp_ddr_ld is None else ddr_ld_sum - exp_ddr_ld,
        "ddr_store_diff_bytes": 0 if exp_ddr_st is None else ddr_st_sum - exp_ddr_st,
        "l2m_load_diff_bytes": 0 if exp_l2m_ld is None else cat_totals["l2m_ld"] - exp_l2m_ld,
        "l2m_store_diff_bytes": 0 if exp_l2m_st is None else cat_totals["l2m_st"] - exp_l2m_st,
        "hwperf_end_diff_us": round(hw_max_t - lat_us, 3),
        "hwperf_ticks_per_us": round(ticks_per_us, 3),
    }
    checked = [
        k for k, exp in (
            ("ddr_load_diff_bytes", exp_ddr_ld),
            ("ddr_store_diff_bytes", exp_ddr_st),
            ("l2m_load_diff_bytes", exp_l2m_ld),
            ("l2m_store_diff_bytes", exp_l2m_st),
        ) if exp is not None
    ]
    all_ok = not align_mismatches and all(selfcheck[k] == 0 for k in checked)
    if not all_ok and not allow_mismatch:
        raise AlignmentMismatchError(f"[{label}] SELF-CHECK MISMATCH: {selfcheck}", selfcheck)

    l1m_1us = exact_live_occupancy(l1m_events, l1m_slots, 128, lat_us, is_l2m=False)
    l1m_1us_acu = exact_live_occupancy(l1m_events_acu, l1m_slots, 128, lat_us, is_l2m=False) if vpu_ext_events else l1m_1us
    l1m_1us_strict = exact_live_occupancy(l1m_events_strict, l1m_slots, 128, lat_us, is_l2m=False) if vpu_ext_events else l1m_1us
    l2m_1us = exact_live_occupancy(l2m_events, l2m_slots, 64, lat_us, is_l2m=True) if l2m_slots > 0 else np.zeros(int(lat_us) + 1)

    ops_per_bin = np.zeros(nbins, dtype=np.float64)
    if layer_ops:
        for ln, ops in layer_ops.items():
            ivs = layer_tae_ivs.get(ln)
            if not ivs:
                continue
            tot_dur = sum(max(e - s, 0.01) for s, e in ivs)
            for s, e in ivs:
                add_bytes_to_bins(ops_per_bin, s, e, ops * (max(e - s, 0.01) / tot_dur))
    elif fallback_core_ops > 0 and unit_all_ivs["TAE"]:
        tae_ivs_all = unit_all_ivs["TAE"]
        tot_tae_dur = sum(max(e - s, 0.01) for s, e in tae_ivs_all)
        if tot_tae_dur > 0:
            for s, e in tae_ivs_all:
                add_bytes_to_bins(
                    ops_per_bin, s, e, fallback_core_ops * (max(e - s, 0.01) / tot_tae_dur)
                )

    n_valid_bins = int(lat_us / eff_bin_us) + 1
    l1m_avg_bin, l1m_max_bin, l1m_avg_acu_bin, l1m_max_acu_bin = [], [], [], []
    l1m_avg_strict_bin, l1m_max_strict_bin, l2m_avg_bin, l2m_max_bin = [], [], [], []
    for b in range(n_valid_bins):
        i0, i1 = b * eff_bin_us, min(len(l1m_1us), (b + 1) * eff_bin_us)
        if i0 >= i1:
            for lst in (l1m_avg_bin, l1m_max_bin, l1m_avg_acu_bin, l1m_max_acu_bin,
                        l1m_avg_strict_bin, l1m_max_strict_bin, l2m_avg_bin, l2m_max_bin):
                lst.append(0.0)
        else:
            s1, s2, s3, s4 = l1m_1us[i0:i1], l2m_1us[i0:i1], l1m_1us_acu[i0:i1], l1m_1us_strict[i0:i1]
            l1m_avg_bin.append(round(float(s1.mean()), 3))
            l1m_max_bin.append(round(float(s1.max()), 3))
            l1m_avg_acu_bin.append(round(float(s3.mean()), 3))
            l1m_max_acu_bin.append(round(float(s3.max()), 3))
            l1m_avg_strict_bin.append(round(float(s4.mean()), 3))
            l1m_max_strict_bin.append(round(float(s4.max()), 3))
            l2m_avg_bin.append(round(float(s2.mean()), 3))
            l2m_max_bin.append(round(float(s2.max()), 3))

    scale_gbps = 1.0 / (eff_bin_us * 1000.0)
    scale_tops = 1.0 / (eff_bin_us * 1e6)
    scale_gops = 1.0 / (eff_bin_us * 1000.0)

    def arr_r(a: Any, sc: float, nd: int = 2) -> List[float]:
        return [round(float(x * sc), nd) for x in a[:n_valid_bins]]

    def unit_util_per_bin(ivs: List[tuple]) -> List[float]:
        mask = np.zeros(int(lat_us) + 2, dtype=np.int8)
        for s, e in ivs:
            mask[max(0, int(s)) : min(len(mask), int(e) + 1)] = 1
        return [
            round(float(mask[b * eff_bin_us : min(len(mask), (b + 1) * eff_bin_us)].mean()), 3)
            if min(len(mask), (b + 1) * eff_bin_us) > b * eff_bin_us else 0.0
            for b in range(n_valid_bins)
        ]

    segments_out = []
    for seg_name in seg_order:
        ivs = seg_all_ivs.get(seg_name, [])
        if not ivs:
            continue
        busy_us = union_len(ivs)
        tae_us = union_len(seg_tae_ivs.get(seg_name, []))
        act_mask = np.zeros(len(l1m_1us), dtype=bool)
        for s, e in ivs:
            act_mask[max(0, int(s)) : min(len(act_mask), int(e) + 1)] = True
        l1_s = l1m_1us[act_mask] if np.any(act_mask) else np.array([0.0])
        l1_s_acu = l1m_1us_acu[act_mask] if np.any(act_mask) else np.array([0.0])
        l2_s = l2m_1us[act_mask] if np.any(act_mask) else np.array([0.0])
        ops_g = seg_total_ops.get(seg_name, 0) / 1e9
        tops = (seg_total_ops.get(seg_name, 0) / (tae_us * 1e6)) if tae_us > 1e-3 else 0.0
        seg_vpu_us = union_len(seg_unit_ivs[seg_name].get("VPU", []))
        seg_vae_us = union_len(seg_unit_ivs[seg_name].get("VAE", []))
        s_vpu_ops = seg_vpu_ops.get(seg_name, 0)
        s_vae_ops = seg_vae_ops.get(seg_name, 0)
        segments_out.append({
            "seg": seg_name,
            "seg_idx": seg_idx_map[seg_name],
            "t_start": round(min(s for s, _ in ivs), 1),
            "t_end": round(max(e for _, e in ivs), 1),
            "busy_us": round(busy_us, 1),
            "tae_us": round(tae_us, 1),
            "vpu_us": round(seg_vpu_us, 1),
            "vae_us": round(seg_vae_us, 1),
            "unit_us": {u: round(union_len(seg_unit_ivs[seg_name].get(u, [])), 2) for u in UNIT_GROUPS},
            "ops_g": round(ops_g, 2),
            "tops": round(tops, 2),
            "vpu_ops_m": round(s_vpu_ops / 1e6, 2),
            "vpu_gops": round(s_vpu_ops / (seg_vpu_us * 1e3), 2) if seg_vpu_us > 1e-3 else 0.0,
            "vae_ops_m": round(s_vae_ops / 1e6, 2),
            "vae_gops": round(s_vae_ops / (seg_vae_us * 1e3), 2) if seg_vae_us > 1e-3 else 0.0,
            "ddr_ld_wt_mb": round(seg_bytes["ddr_ld_wt"][seg_name] / 1048576.0, 2),
            "ddr_ld_act_mb": round(seg_bytes["ddr_ld_act"][seg_name] / 1048576.0, 2),
            "ddr_ld_in_mb": round(seg_bytes["ddr_ld_in"][seg_name] / 1048576.0, 2),
            "ddr_st_act_mb": round(seg_bytes["ddr_st_act"][seg_name] / 1048576.0, 2),
            "ddr_st_out_mb": round(seg_bytes["ddr_st_out"][seg_name] / 1048576.0, 2),
            "l2m_ld_mb": round(seg_bytes["l2m_ld"][seg_name] / 1048576.0, 2),
            "l2m_st_mb": round(seg_bytes["l2m_st"][seg_name] / 1048576.0, 2),
            "l1m_avg_mb": round(float(l1_s.mean()), 2),
            "l1m_max_mb": round(float(l1_s.max()), 2),
            "l1m_avg_mb_acu": round(float(l1_s_acu.mean()), 2),
            "l1m_max_mb_acu": round(float(l1_s_acu.max()), 2),
            "l1m_vpu_delta_max_mb": round(float((l1_s - l1_s_acu).max()), 2),
            "l2m_avg_mb": round(float(l2_s.mean()), 2),
            "l2m_max_mb": round(float(l2_s.max()), 2),
        })

    comp_ivs = (
        unit_all_ivs["TAE"] + unit_all_ivs["VAE"] + unit_all_ivs["VPU"]
        + unit_all_ivs["TRANS"] + unit_all_ivs["AAE"]
    )
    vpu_union_us = union_len(unit_all_ivs["VPU"])
    vae_union_us = union_len(unit_all_ivs["VAE"])
    vpu_breakdown = vde.summarize_vpu_kernels(aligned_vpu_launches) if aligned_vpu_launches else []
    n_vpu_hw = len(hw_intervals.get("Vpu0", [])) + len(hw_intervals.get("Vpu1", []))
    summary = {
        "label": label,
        "chip_spec": spec,
        "march": f"{spec['march_perf']} (core {core}, {spec['freq_ghz']} GHz [{spec['freq_source']}])",
        "num_cores": int(spec.get("num_cores", 4)),
        "bpu_arch": spec.get("bpu_arch"),
        "internal_march": spec.get("internal_march"),
        "tae_engines_per_core": int(spec.get("tae_engines_per_core", 4)),
        "vae_engines_per_core": int(spec.get("vae_engines_per_core", 5)),
        "aae_engines_per_core": int(spec.get("aae_engines_per_core", 6)),
        "ddr_qos_per_core_gbps": float(spec.get("ddr_qos_per_core_gbps", 0.0)),
        "cmn_bus_peak_gbps": float(spec.get("cmn_bus_peak_gbps", 0.0)),
        "has_debug_info": has_dbg,
        "latency_us": round(lat_us, 1),
        "latency_ms": round(lat_us / 1000.0, 3),
        "fps": round(1e6 / lat_us, 2),
        "l1m_cap_mb": eff_l1m_mb,
        "l2m_cap_mb": l2m_cap_mb,
        "whole_chip_l2m_mb": spec["whole_chip_l2m_mb"],
        "l1m_avg_mb": round(float(l1m_1us.mean()), 2),
        "l1m_p50_mb": round(float(np.median(l1m_1us)), 2),
        "l1m_p95_mb": round(float(np.percentile(l1m_1us, 95)), 2),
        "l1m_peak_mb": round(float(l1m_1us.max()), 2),
        "l1m_avg_pct": round(float(l1m_1us.mean() / eff_l1m_mb * 100.0), 1) if eff_l1m_mb > 0 else 0.0,
        "l1m_peak_pct": round(float(l1m_1us.max() / eff_l1m_mb * 100.0), 1) if eff_l1m_mb > 0 else 0.0,
        "l1m_avg_mb_acu": round(float(l1m_1us_acu.mean()), 2),
        "l1m_p95_mb_acu": round(float(np.percentile(l1m_1us_acu, 95)), 2),
        "l1m_peak_mb_acu": round(float(l1m_1us_acu.max()), 2),
        "l1m_avg_mb_strict": round(float(l1m_1us_strict.mean()), 2),
        "l1m_p95_mb_strict": round(float(np.percentile(l1m_1us_strict, 95)), 2),
        "l1m_peak_mb_strict": round(float(l1m_1us_strict.max()), 2),
        "vpu_l1m_mode": vpu_l1m,
        "vpu_l1m_ext_events": vpu_ext_events,
        "vpu_rows": len(vpu_rows_json),
        "vpu_launches": len(aligned_vpu_launches),
        "vpu_align_ok": vpu_align_ok,
        "vpu_engine_us": round(vpu_engine_us, 1),
        "vpu_ops_m": round(vpu_total_ops / 1e6, 3),
        "vpu_ops_g": round(vpu_total_ops / 1e9, 4),
        "vpu_active_gops": round(vpu_total_ops / (vpu_union_us * 1e3), 2) if vpu_union_us > 1e-3 else 0.0,
        "vpu_whole_gops": round(vpu_total_ops / (lat_us * 1e3), 2) if lat_us > 1e-3 else 0.0,
        "vpu_l1m_rd_mb": round(vpu_l1m_rd_bytes / 1048576.0, 2),
        "vpu_l1m_wr_mb": round(vpu_l1m_wr_bytes / 1048576.0, 2),
        "vae_ops_g": round(vae_total_ops / 1e9, 4),
        "vae_active_gops": round(vae_total_ops / (vae_union_us * 1e3), 2) if vae_union_us > 1e-3 else 0.0,
        "vae_whole_gops": round(vae_total_ops / (lat_us * 1e3), 2) if lat_us > 1e-3 else 0.0,
        "spu_rows": len(spu_rows_json),
        "spu_rows_matched": spu_rows_matched,
        "spu_ext_events": spu_ext_events,
        "spu_busy_us": round(sum(float(r.get("working_time (us)", 0.0)) for r in spu_rows_json), 1),
        "vpu_rows_matched": vpu_rows_matched,
        "vpu_busy_us": round(vpu_union_us, 1),
        "vpu_busy_pct": round(vpu_union_us / lat_us * 100.0, 1),
        "l1m_vpu_delta_avg_mb": round(float((l1m_1us - l1m_1us_acu).mean()), 2),
        "l1m_vpu_delta_peak_mb": round(float((l1m_1us - l1m_1us_acu).max()), 2),
        "l2m_avg_mb": round(float(l2m_1us.mean()), 2),
        "l2m_p50_mb": round(float(np.median(l2m_1us)), 2),
        "l2m_p95_mb": round(float(np.percentile(l2m_1us, 95)), 2),
        "l2m_peak_mb": round(float(l2m_1us.max()), 2),
        "l2m_avg_pct": round(float(l2m_1us.mean() / l2m_cap_mb * 100.0), 1) if l2m_cap_mb > 0 else 0.0,
        "l2m_peak_pct": round(float(l2m_1us.max() / l2m_cap_mb * 100.0), 1) if l2m_cap_mb > 0 else 0.0,
        "ddr_total_mb": round((ddr_ld_sum + ddr_st_sum) / 1048576.0, 2),
        "ddr_ld_total_mb": round(ddr_ld_sum / 1048576.0, 2),
        "ddr_ld_wt_mb": round(cat_totals["ddr_ld_wt"] / 1048576.0, 2),
        "ddr_ld_act_mb": round(cat_totals["ddr_ld_act"] / 1048576.0, 2),
        "ddr_ld_in_mb": round(cat_totals["ddr_ld_in"] / 1048576.0, 2),
        "ddr_st_total_mb": round(ddr_st_sum / 1048576.0, 2),
        "ddr_st_act_mb": round(cat_totals["ddr_st_act"] / 1048576.0, 2),
        "ddr_st_out_mb": round(cat_totals["ddr_st_out"] / 1048576.0, 2),
        "l2m_ld_mb": round(cat_totals["l2m_ld"] / 1048576.0, 2),
        "l2m_st_mb": round(cat_totals["l2m_st"] / 1048576.0, 2),
        "temp_mem_mb": round(ddr_meta.get("temporary memory", 0) / 1048576.0, 2),
        "total_ops_g": round(sum(seg_total_ops.values()) / 1e9, 2),
        "unit_busy_us": {u: round(union_len(unit_all_ivs[u]), 1) for u in UNIT_GROUPS},
        "comp_busy_us": round(union_len(comp_ivs), 1),
        "n_acu_insts": sum(len(hw_intervals[u]) for u in HW_MAP_ENG.values()) + (len(vpu_rows_json) or n_vpu_hw),
    }

    quotas = (
        [q for q in sim_l2m_quotas if q <= spec["whole_chip_l2m_mb"]]
        if sim_l2m_quotas
        else list(spec["default_l2m_quotas_mb"])
    )
    l2m_reuse_audit = None
    companion_candidates = [
        os.path.abspath(os.path.join(HERE, "..", "..", "bpu-qat-bc-hpc-opt", "scripts")),
        os.path.expanduser("~/.claude/skills/bpu-qat-bc-hpc-opt/scripts"),
    ]
    companion_dir = next((d for d in companion_candidates if os.path.isdir(d)), "")
    if l2m_cap_mb > 0 and l2m_events and companion_dir:
        if companion_dir not in sys.path:
            sys.path.insert(0, companion_dir)
        from l2m_reuse_simulator import audit_l2m_buffer_reuse_and_marginal_quotas  # type: ignore

        l2m_reuse_audit = audit_l2m_buffer_reuse_and_marginal_quotas(
            l2m_events=l2m_events,
            l2m_cap_mb=l2m_cap_mb,
            latency_us=lat_us,
            quotas_mb=quotas,
            l2m_curve_mb=l2m_1us,
        )

    # Offline L2M what-if occupancy & DDR spill simulator (0..24M J6P / 0..12M S6P)
    # Works for ANY compiled HBM (0M, 4M, 6M, 12M, 24M) by unifying DDR-Heap + L2M-Heap lifetimes.
    # Chips with no physical L2M (e.g. J6M / B30GA) explicitly skip fake L2M What-If simulation.
    l2m_whatif = None
    if spec["whole_chip_l2m_mb"] <= 0.0:
        l2m_whatif = {
            "supported": False,
            "reason": f"{spec['name']} has no physical L2M",
            "whole_chip_l2m_mb": 0.0,
            "compiled_l2m_mb": 0.0,
            "quotas_mb": [0.0],
            "sweep_rows": [],
            "results_by_quota": {},
        }
    elif heap_events_by_reg:
        non_heap_ddr_bytes = float(
            cat_totals["ddr_ld_wt"] + cat_totals["ddr_ld_in"] + cat_totals["ddr_st_out"] + non_heap_l2m_bytes
        )
        # Note: any non-Heap Intermediate DDR activations remain fixed inside non_heap_ddr_bytes
        heap_ddr_bytes = sum(
            ev[10] for (rn, loc), evs in heap_events_by_reg.items() if loc != "L2m" for ev in evs
        )
        actual_ddr_act_bytes = float(cat_totals["ddr_ld_act"] + cat_totals["ddr_st_act"])
        if actual_ddr_act_bytes > heap_ddr_bytes:
            non_heap_ddr_bytes += actual_ddr_act_bytes - heap_ddr_bytes
        actual_l2m_bytes = float(cat_totals["l2m_ld"] + cat_totals["l2m_st"])
        l2m_whatif = l2m_sim.build_l2m_whatif_suite(
            heap_events_by_reg,
            reg_sizes=heap_reg_sizes,
            compiled_l2m_mb=l2m_cap_mb,
            whole_chip_l2m_mb=spec["whole_chip_l2m_mb"],
            latency_us=lat_us,
            bin_us=eff_bin_us,
            n_bins=n_valid_bins,
            non_heap_ddr_bytes=non_heap_ddr_bytes,
            actual_l2m_bytes=actual_l2m_bytes,
            actual_l2m_avg_bin=l2m_avg_bin,
            quotas_mb=sim_l2m_quotas,
        )

    gap_us = max(0.5, round(lat_us / 30000.0, 1))
    return {
        "summary": summary,
        "selfcheck": selfcheck,
        "vpu_breakdown": vpu_breakdown,
        "l2m_reuse_audit": l2m_reuse_audit,
        "l2m_whatif": l2m_whatif,
        "units": UNIT_GROUPS,
        "seg_order": seg_order,
        "bin_us": eff_bin_us,
        "n_bins": n_valid_bins,
        "curves": {
            "l1m_avg": l1m_avg_bin,
            "l1m_max": l1m_max_bin,
            "l1m_avg_acu": l1m_avg_acu_bin,
            "l1m_max_acu": l1m_max_acu_bin,
            "l1m_avg_strict": l1m_avg_strict_bin,
            "l1m_max_strict": l1m_max_strict_bin,
            "l2m_avg": l2m_avg_bin,
            "l2m_max": l2m_max_bin,
            "ddr_ld_wt": arr_r(bw["ddr_ld_wt"], scale_gbps),
            "ddr_ld_act": arr_r(bw["ddr_ld_act"], scale_gbps),
            "ddr_ld_in": arr_r(bw["ddr_ld_in"], scale_gbps),
            "ddr_st_act": arr_r(bw["ddr_st_act"], scale_gbps),
            "ddr_st_out": arr_r(bw["ddr_st_out"], scale_gbps),
            "l2m_ld": arr_r(bw["l2m_ld"], scale_gbps),
            "l2m_st": arr_r(bw["l2m_st"], scale_gbps),
            "tops": arr_r(ops_per_bin, scale_tops),
            "vpu_gops": arr_r(vpu_ops_per_bin, scale_gops),
            "vae_gops": arr_r(vae_ops_per_bin, scale_gops),
            "util_tae": unit_util_per_bin(unit_all_ivs["TAE"]),
            "util_vae": unit_util_per_bin(unit_all_ivs["VAE"]),
            "util_vpu": unit_util_per_bin(unit_all_ivs["VPU"]),
            "util_load": unit_util_per_bin(unit_all_ivs["LOAD"]),
            "util_store": unit_util_per_bin(unit_all_ivs["STORE"]),
            "util_comp": unit_util_per_bin(comp_ivs),
        },
        "segments": segments_out,
        "events": merge_timeline_events(raw_timeline, gap_us=gap_us),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract L1M/L2M occupancy and 5-way DDR traffic (J6P + S6P)")
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--hwperf-log", required=True)
    ap.add_argument("--perf-json", required=True)
    ap.add_argument("--disas-bin", default=shutil.which("hbrt4-disas") or "hbrt4-disas")
    ap.add_argument("--label", required=True)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--chip", default=None, help="Optional j6p / s6p override (default: from perf.json)")
    ap.add_argument("--freq-hz", type=int, default=None, help="Optional live board BPU freq in Hz")
    ap.add_argument("--l1m-mb", type=float, default=None)
    ap.add_argument("--l2m-mb", type=float, default=None)
    ap.add_argument("--bin-us", type=int, default=None)
    ap.add_argument("--seg-rules", default=None)
    ap.add_argument("--vpu-l1m", choices=["off", "layer", "layer_strict"], default="layer")
    ap.add_argument("--sim-l2m-quotas", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-mismatch", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    quotas = [float(x.strip()) for x in args.sim_l2m_quotas.split(",") if x.strip()] if args.sim_l2m_quotas else None
    try:
        payload = extract_core_occupancy(
            hbm_path=args.hbm,
            hwperf_log_path=args.hwperf_log,
            perf_json_path=args.perf_json,
            label=args.label,
            core=args.core,
            disas_bin=args.disas_bin,
            l1m_mb=args.l1m_mb,
            l2m_mb=args.l2m_mb,
            bin_us=args.bin_us,
            seg_rules=args.seg_rules,
            vpu_l1m=args.vpu_l1m,
            sim_l2m_quotas=quotas,
            chip_override=args.chip,
            freq_hz=args.freq_hz,
            allow_mismatch=args.allow_mismatch,
        )
    except AlignmentMismatchError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    s = payload["summary"]
    print(f"[{args.label}] SELF-CHECK PASSED | Saved {args.out} ({os.path.getsize(args.out)/1024:.1f} KB) in {time.time()-t_start:.1f}s")
    print(f"  Chip/March: {s['march']} | Latency: {s['latency_ms']} ms | L1M avg/peak: {s['l1m_avg_mb']}/{s['l1m_peak_mb']} MiB | L2M({s['l2m_cap_mb']}M) avg/peak: {s['l2m_avg_mb']}/{s['l2m_peak_mb']} MiB")
    print(f"  DDR Load: Wt={s['ddr_ld_wt_mb']} + Act={s['ddr_ld_act_mb']} + In={s['ddr_ld_in_mb']} = {s['ddr_ld_total_mb']} MiB | DDR Store Spill={s['ddr_st_act_mb']} MiB")


if __name__ == "__main__":
    main()
