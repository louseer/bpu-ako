#!/usr/bin/env python3
"""
scan_and_slice_bc.py — Stage 1 & Stage 2 CLI for `bpu-qat-bc-hpc-opt`.

Subcommands:
  scan         Inspect a QAT .bc (optionally fused with baseline hbdk4-perf JSON
               and/or bpu-onchip-mem-occupancy payload.json) to rank top
               HpcContext-eligible 4D Conv/ResBlock/ConvNeXt regions while
               automatically flagging:
                 - Forbidden Zones (hbir.warp, hbir.softmax / Flash-SDPA, SwiGLU/Linear MLP)
                 - Weight-bound / VAE-bound / TAE-saturated walls (early stop!)
                 - Scattered ModuleList clusters (`cluster_count > 1`, e.g. `input_proj.0..3`)
                 - Total whole-model ceiling (`eligible_span_pct`) so <2% span models stop early
                 - Multi-consumer 4D boundary tensors needing `hoist_shared_nhwc_view`

  slice        Losslessly extract a subgraph from a QAT .bc using MLIR `op.clone()`:
                 - Automatically splits scattered `--mod-prefix` matches into contiguous
                   clusters (select via `--cluster-idx`, default 0) so interleaved
                   Transformer layers are never dragged into a small projection slice;
                 - Automatically pulls upstream sole-consumer / entry `qnt.const_fake_quant`
                   producers AND downstream boundary `qnt.const_fake_quant` users so
                   `convert()` achieves 0 CPU `hbtl` out of the box!

  sanitize-bc  Cross-version MLIR text roundtrip with `enable_debug_info=True` so
               100% of `#hbdk.track` layer names and `resultMap` attributes survive
               when migrating BCs across HBDK versions (4.9/4.11 -> 4.14+).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    from hbdk4.compiler import convert, ir, load, save, statistics
    from hbdk4.compiler._mlir_libs._mlir.ir import Operation, RankedTensorType, Value
    from hbdk4.compiler.overlay import Module as OverlayModule

    from qat_bc_hpc_editor import (
        FORBIDDEN_IN_HPC_OPS,
        QatBcHpcEditor,
        check_bc_loadable_subprocess,
        collect_const_chain,
        detect_bc_stage,
        eliminate_converted_hbtl_casts,
        inspect_reference_hbm,
        is_decomposed_sdpa_region,
        is_pure_const_tree,
        is_swiglu_or_linear_mlp_region,
        mod_prefix_hit,
        parse_mod_name,
        partition_into_l1m_blocks,
        scan_graph_optimization_opportunities,
    )
except ModuleNotFoundError:
    # Allow `analyze-l2m` and `sanitize-bc` to run on hosts without hbdk4 installed.
    Operation = RankedTensorType = Value = object  # type: ignore


def _mod_group_key(mod: str, depth: int) -> str:
    if not mod:
        return "<no_mod>"
    parts = mod.split(".")
    return ".".join(parts[: min(depth, len(parts))])


def _is_4d_tensor(val: Value) -> bool:
    ty = val.type
    return isinstance(ty, RankedTensorType) and ty.rank == 4


def _extract_perf_rows(data: Any) -> List[Dict[str, Any]]:
    """Extract instruction/layer perf rows from either dict (`hbdk4-perf`) or list (`float_perf.json`)."""
    if isinstance(data, list):
        if data and isinstance(data[0], dict) and "details" in data[0]:
            return _extract_perf_rows(data[0])
        if data and isinstance(data[0], list):
            return [r for r in data[0] if isinstance(r, dict)]
        return [r for r in data if isinstance(r, dict)]
    if not isinstance(data, dict):
        return []
    details = data.get("details")
    if not details:
        return []
    if isinstance(details, list) and details and isinstance(details[0], list):
        return [r for r in details[0] if isinstance(r, dict)]
    return [r for r in details if isinstance(r, dict)]


def _extract_layer_mods(names: Any) -> List[str]:
    if not names:
        return []
    raw_list = names if isinstance(names, list) else [str(names)]
    mods: List[str] = []
    for item in raw_list:
        s = str(item)
        m = re.search(r'"Mod"\s*:\s*"([^"]+)"', s)
        if m:
            mods.append(m.group(1))
        elif "Mod:" in s:
            mods.append(s.split("Mod:")[-1].split(",")[0].strip().strip('"'))
        else:
            mods.append(s.strip().strip('"'))
    return mods


def _merge_intervals(ivs: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not ivs:
        return []
    s_ivs = sorted(ivs)
    merged: List[Tuple[float, float]] = [s_ivs[0]]
    for s, e in s_ivs[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def _union_len(ivs: Sequence[Tuple[float, float]]) -> float:
    return sum(e - s for s, e in _merge_intervals(ivs))


def _intersection_len(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> float:
    """Exact total overlap length between two sorted merged interval lists."""
    ma = _merge_intervals(a)
    mb = _merge_intervals(b)
    i = j = 0
    total = 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            total += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return total


def _load_perf_module_stats(perf_json: Optional[str], depth: int) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Aggregate total & per-module union latency (us), unit busy time, and cross-module overlap ratio (Law 7)."""
    if not perf_json or not os.path.isfile(perf_json):
        return 0.0, {}
    with open(perf_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_ivs: List[Tuple[float, float]] = []
    intervals: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    unit_intervals: Dict[str, Dict[str, List[Tuple[float, float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for row in _extract_perf_rows(data):
        st = row.get("start_time (us)", row.get("start_time"))
        wt = row.get("working_time (us)")
        et = row.get("end_time")
        if st is None:
            continue
        start = float(st)
        if wt is not None:
            end = start + float(wt)
        elif et is not None:
            end = float(et)
        else:
            continue
        if end <= start:
            continue
        all_ivs.append((start, end))
        mods = _extract_layer_mods(row.get("source_layer_names"))
        if not mods:
            continue
        inst_type = str(row.get("inst_type", "")).upper()
        for mod in mods:
            key = _mod_group_key(mod, depth)
            intervals[key].append((start, end))
            if inst_type:
                unit_intervals[key][inst_type].append((start, end))

    merged_by_key = {k: _merge_intervals(v) for k, v in intervals.items()}
    merged_tae_by_key = {k: _merge_intervals(unit_intervals[k].get("TAE", [])) for k in intervals}
    merged_vpu_by_key = {k: _merge_intervals(unit_intervals[k].get("VPU", [])) for k in intervals}

    out: Dict[str, Dict[str, float]] = {}
    for key, ivs in merged_by_key.items():
        u_len = sum(e - s for s, e in ivs)
        ext_all: List[Tuple[float, float]] = []
        ext_vpu: List[Tuple[float, float]] = []
        ext_tae: List[Tuple[float, float]] = []
        for other_k, other_ivs in merged_by_key.items():
            if other_k == key:
                continue
            ext_all.extend(other_ivs)
            ext_vpu.extend(merged_vpu_by_key[other_k])
            ext_tae.extend(merged_tae_by_key[other_k])
        ov_len = _intersection_len(ivs, ext_all) if u_len > 0 else 0.0
        het_ov = (
            _intersection_len(merged_tae_by_key[key], ext_vpu)
            + _intersection_len(merged_vpu_by_key[key], ext_tae)
        )
        overlap_ratio = round(min(1.0, ov_len / u_len), 3) if u_len > 0 else 0.0
        hetero_overlap_ratio = round(min(1.0, het_ov / u_len), 3) if u_len > 0 else 0.0

        out[key] = {
            "union_us": round(u_len, 2),
            "tae_us": round(_union_len(unit_intervals[key].get("TAE", [])), 2),
            "vae_us": round(_union_len(unit_intervals[key].get("VAE", [])), 2),
            "vpu_us": round(_union_len(unit_intervals[key].get("VPU", [])), 2),
            "trans_us": round(_union_len(unit_intervals[key].get("TRANS", [])), 2),
            "load_us": round(_union_len(unit_intervals[key].get("LOAD", [])), 2),
            "store_us": round(_union_len(unit_intervals[key].get("STORE", [])), 2),
            "overlap_ratio": overlap_ratio,
            "hetero_overlap_ratio": hetero_overlap_ratio,
        }
    return round(_union_len(all_ivs), 2), out


def _load_mem_payload_stats(payload_json: Optional[str]) -> Dict[str, Dict[str, float]]:
    """Extract segment-level DDR Spill / ActLoad / WeightLoad from bpu-onchip-mem-occupancy payload."""
    if not payload_json or not os.path.isfile(payload_json):
        return {}
    with open(payload_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    res: Dict[str, Dict[str, float]] = {}
    for seg in data.get("segments", []):
        name = seg.get("seg") or seg.get("name") or ""
        if not name:
            continue
        spill_mb = float(seg.get("ddr_st_act_mb", seg.get("ddr_act_store_mb", 0.0)))
        act_ld_mb = float(seg.get("ddr_ld_act_mb", seg.get("ddr_act_load_mb", 0.0)))
        wt_ld_mb = float(seg.get("ddr_ld_wt_mb", seg.get("ddr_weight_mb", 0.0)))
        l2m_ld = float(seg.get("l2m_ld_mb", seg.get("l2m_load_mb", 0.0)))
        l2m_st = float(seg.get("l2m_st_mb", seg.get("l2m_store_mb", 0.0)))
        busy_ms = (
            float(seg["busy_us"]) / 1000.0
            if "busy_us" in seg
            else float(seg.get("busy_ms", 0.0))
        )
        res[name] = {
            "ddr_spill_mb": round(spill_mb, 3),
            "ddr_act_load_mb": round(act_ld_mb, 3),
            "ddr_weight_mb": round(wt_ld_mb, 3),
            "l2m_mb": round(l2m_ld + l2m_st, 3),
            "busy_ms": round(busy_ms, 3),
        }
    return res


def _match_mem_segment_stats(key: str, mem_stats: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Match module prefix `key` against `bpu-onchip-mem-occupancy` segment names (including `'a / b'` compound names)."""
    if not mem_stats:
        return {}
    if key in mem_stats:
        return mem_stats[key]
    best: Dict[str, float] = {}
    best_len = 0
    for seg_name, seg_v in mem_stats.items():
        dotted = ".".join(t.strip() for t in seg_name.split("/") if t.strip())
        candidates = [dotted] + [t.strip() for t in re.split(r"[/|,]+", seg_name) if t.strip()]
        for cand in candidates:
            if not cand or cand.lower().startswith("io"):
                continue
            if key.startswith(cand) or cand.startswith(key) or (len(cand) >= 6 and cand in key):
                if len(cand) > best_len:
                    best = seg_v
                    best_len = len(cand)
    return best


def cmd_scan(args: argparse.Namespace) -> None:
    ok_load, probe_msg = check_bc_loadable_subprocess(args.bc)
    if not ok_load:
        raise RuntimeError(
            f"BC '{args.bc}' failed safe subprocess load check: {probe_msg}\n"
            f"Hint: Make sure this is the pre-convert QAT HBIR .bc (not an older converted deploy .bc). "
            f"If needed, run `scan_and_slice_bc.py sanitize-bc` with the exporter's Python venv."
        )

    m = load(args.bc)
    stage_info = detect_bc_stage(m)
    if stage_info["stage"] == "converted_backend_bc":
        raise ValueError(
            f"'{args.bc}' is an already-converted backend BC (dialects={stage_info['dialects']}), "
            f"not a QAT HBIR .bc (`hbir.*` + `qnt.*`)."
        )

    fn = m.functions[0]
    ops = list(fn.op.regions[0].blocks[0].operations)

    total_perf_us, perf_stats = _load_perf_module_stats(args.perf_json, args.depth)
    mem_stats = _load_mem_payload_stats(args.mem_payload)

    groups: Dict[str, Dict[str, Any]] = {}
    shared_4d_fanout: List[Dict[str, Any]] = []
    tracked_op_count = 0

    for idx, op in enumerate(ops):
        if op.name in ("func.return", "hbir.info"):
            continue
        mod = parse_mod_name(op)
        if mod:
            tracked_op_count += 1
        key = _mod_group_key(mod, args.depth)
        g = groups.setdefault(
            key,
            {
                "mod_prefix": key,
                "first_idx": idx,
                "last_idx": idx,
                "op_indices": [],
                "op_count": 0,
                "ops_list": [],
                "conv2d_count": 0,
                "matmul_count": 0,
                "layernorm_count": 0,
                "reduce_4d_count": 0,
                "transpose_4d_count": 0,
                "pixel_shuffle_candidates": 0,
                "forbidden_ops": collections.Counter(),
                "has_4d_io": False,
                "has_existing_hpc": False,
            },
        )
        g["last_idx"] = idx
        g["op_indices"].append(idx)
        g["op_count"] += 1
        g["ops_list"].append(op)
        if op.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"):
            g["conv2d_count"] += 1
        elif op.name in ("hbir.matmul", "hbir.linear"):
            g["matmul_count"] += 1
        elif op.name == "hbir.layernorm":
            g["layernorm_count"] += 1
        elif op.name.startswith("hbir.reduce_") and op.results and _is_4d_tensor(op.results[0]):
            g["reduce_4d_count"] += 1
        elif op.name == "hbir.transpose" and op.results and _is_4d_tensor(op.results[0]):
            g["transpose_4d_count"] += 1
        elif op.name == "hbir.reshape" and op.results and isinstance(op.results[0].type, RankedTensorType):
            if op.results[0].type.rank == 6:
                g["pixel_shuffle_candidates"] += 1
        if op.name in FORBIDDEN_IN_HPC_OPS:
            g["forbidden_ops"][op.name] += 1
        if "hpc_indicator" in op.name or op.name == "hbir.fusion":
            g["has_existing_hpc"] = True
        if any(_is_4d_tensor(r) for r in op.results):
            g["has_4d_io"] = True

        for r in op.results:
            if not _is_4d_tensor(r):
                continue
            uses = list(r.uses)
            consumer_groups = {
                _mod_group_key(parse_mod_name(u.owner), args.depth)
                for u in uses
                if u.owner.name != "func.return"
            }
            has_slice_consumer = any(u.owner.name == "hbir.slice" for u in uses)
            if len(consumer_groups) >= 2 and (len(uses) >= 3 or has_slice_consumer):
                shared_4d_fanout.append({
                    "op_idx": idx,
                    "op_name": op.name,
                    "mod": mod,
                    "shape": list(r.type.shape),
                    "use_count": len(uses),
                    "has_slice_consumer": has_slice_consumer,
                    "consumer_groups": sorted(consumer_groups),
                })

    ranked = []
    for key, g in groups.items():
        if key == "<no_mod>" or g["op_count"] < args.min_ops:
            continue
        p = perf_stats.get(key, {})
        m_hit = _match_mem_segment_stats(key, mem_stats)

        clusters = QatBcHpcEditor.split_into_contiguous_clusters(g["op_indices"], ops)
        cluster_ranges = [[c[0], c[-1] + 1] for c in clusters]
        l1m_blocks = partition_into_l1m_blocks(clusters[0], ops) if clusters else []

        flags: List[str] = []
        forbidden = dict(g["forbidden_ops"])
        if is_decomposed_sdpa_region(g["ops_list"]):
            flags.append("FORBIDDEN_SDPA_FLASH_ATTN")
        if is_swiglu_or_linear_mlp_region(g["ops_list"]):
            flags.append("FORBIDDEN_LINEAR_MLP_NO_CONV")
        if "hbir.warp" in forbidden:
            flags.append("CONTAINS_WARP_HOIST_REQUIRED")
        if len(clusters) > 1:
            flags.append(f"SCATTERED_{len(clusters)}_CLUSTERS")
        if len(l1m_blocks) > 1:
            flags.append(f"SPLIT_INTO_{len(l1m_blocks)}_L1M_BLOCKS")
        if g["layernorm_count"] > 0:
            flags.append("HAS_4D_LAYERNORM_SUPPORTED")
        if g["conv2d_count"] == 0 and g["matmul_count"] > 0:
            flags.append("MATMUL_ONLY_CHECK_WEIGHT_WALL")
        if p and p.get("union_us", 0.0) > 0:
            u_us = max(p["union_us"], 1e-6)
            if p["vae_us"] / u_us > 0.75 and g["conv2d_count"] <= 4:
                flags.append("VAE_BOUND_LIKELY_WALL")
            if (
                p["tae_us"] / u_us > 0.85
                and p.get("trans_us", 0.0) / u_us < 0.04
                and m_hit.get("ddr_spill_mb", 0.0) < 0.25
            ):
                flags.append("TAE_COMPUTE_SATURATED_USE_G1_G4_OR_LG")
            if p.get("overlap_ratio", 0.0) > 0.30 or p.get("hetero_overlap_ratio", 0.0) > 0.25:
                flags.append("BARRIER_RISK_OVERLAP")
        if m_hit:
            tot_ddr = m_hit["ddr_weight_mb"] + m_hit["ddr_act_load_mb"] + m_hit["ddr_spill_mb"]
            if tot_ddr > 0 and m_hit["ddr_weight_mb"] / tot_ddr > 0.75 and m_hit["ddr_spill_mb"] < 1.0:
                flags.append("WEIGHT_BOUND_LIKELY_WALL")

        eligible = (
            g["conv2d_count"] >= 2
            and g["has_4d_io"]
            and "FORBIDDEN_SDPA_FLASH_ATTN" not in flags
            and "FORBIDDEN_LINEAR_MLP_NO_CONV" not in flags
            and "WEIGHT_BOUND_LIKELY_WALL" not in flags
            and "VAE_BOUND_LIKELY_WALL" not in flags
        )
        # Discount single-chain per-conv NCHW<->NHWC transposes (up to 3 per conv) already folded by HBDK 4.14+ enable_hpc
        excess_transpose_4d = max(0, g["transpose_4d_count"] - g["conv2d_count"] * 3)
        warp_or_ps_bonus = (
            (18.0 if "hbir.warp" in forbidden else 0.0)
            + g["pixel_shuffle_candidates"] * 8.0
        )
        score = (
            g["conv2d_count"] * 1.5
            + excess_transpose_4d * 2.0
            + warp_or_ps_bonus
            + p.get("union_us", 0.0) * 0.02
            + m_hit.get("ddr_spill_mb", 0.0) * 4.0
            + m_hit.get("ddr_act_load_mb", 0.0) * 1.0
        )
        if "TAE_COMPUTE_SATURATED_USE_G1_G4_OR_LG" in flags:
            score *= 0.35
        if "BARRIER_RISK_OVERLAP" in flags:
            score *= 0.55
        # Penalize oversized >32-Conv modules unless block-partitioned (`god-lidar` / `e2e_dt_3in1` lesson)
        if g["conv2d_count"] > 32:
            score *= 0.65
        if not eligible:
            score *= 0.1

        # Auto-drilldown into depth+2 sub-blocks for oversized (>24 Conv) container modules
        sub_drilldown: List[Dict[str, Any]] = []
        if eligible and g["conv2d_count"] > 24:
            sub_map: Dict[str, Dict[str, Any]] = {}
            sub_depth = args.depth + 2
            for s_idx in g["op_indices"]:
                s_op = ops[s_idx]
                s_mod = parse_mod_name(s_op)
                s_key = _mod_group_key(s_mod, sub_depth)
                if s_key in ("<no_mod>", key):
                    continue
                sb = sub_map.setdefault(
                    s_key,
                    {"mod_prefix": s_key, "conv2d": 0, "pixel_shuffle_6d": 0, "max_act_elems": 0},
                )
                if s_op.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"):
                    sb["conv2d"] += 1
                elif s_op.name == "hbir.reshape" and s_op.results and getattr(s_op.results[0].type, "rank", 0) == 6:
                    sb["pixel_shuffle_6d"] += 1
                for sr in s_op.results:
                    if _is_4d_tensor(sr):
                        elems = 1
                        for dm in sr.type.shape:
                            if dm > 0:
                                elems *= int(dm)
                        if elems > sb["max_act_elems"]:
                            sb["max_act_elems"] = elems
            sub_drilldown = sorted(
                [v for v in sub_map.values() if v["conv2d"] >= 2],
                key=lambda v: (v["pixel_shuffle_6d"] > 0, v["max_act_elems"], v["conv2d"]),
                reverse=True,
            )[:6]

        # Auto-drilldown into pure-Conv sub-prefixes when a parent module contains `hbir.warp`!
        # (`dt_3in1` empirical lesson: `temporal_fusion.{dynamic,god,road_structure}` contains
        # `hbir.warp` which cannot be wrapped inside `HpcContext`, hiding pure-Conv sub-modules
        # like `*.extra_encoder` that save -39.5 MB/run DDR spill when wrapped in L1M HpcContext.)
        warp_adj_subregions: List[Dict[str, Any]] = []
        if "hbir.warp" in forbidden:
            w_sub_map: Dict[str, Dict[str, Any]] = {}
            w_sub_depth = args.depth + 1
            for s_idx in g["op_indices"]:
                s_op = ops[s_idx]
                s_mod = parse_mod_name(s_op)
                s_key = _mod_group_key(s_mod, w_sub_depth)
                if s_key in ("<no_mod>", key):
                    continue
                wsb = w_sub_map.setdefault(
                    s_key,
                    {
                        "mod_prefix": s_key,
                        "op_indices": [],
                        "ops_list": [],
                        "conv2d": 0,
                        "transpose_4d": 0,
                        "forbidden_ops": collections.Counter(),
                        "max_act_elems": 0,
                    },
                )
                wsb["op_indices"].append(s_idx)
                wsb["ops_list"].append(s_op)
                if s_op.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"):
                    wsb["conv2d"] += 1
                elif s_op.name == "hbir.transpose" and s_op.results and _is_4d_tensor(s_op.results[0]):
                    wsb["transpose_4d"] += 1
                if s_op.name in FORBIDDEN_IN_HPC_OPS:
                    wsb["forbidden_ops"][s_op.name] += 1
                for sr in s_op.results:
                    if _is_4d_tensor(sr):
                        elems = 1
                        for dm in sr.type.shape:
                            if dm > 0:
                                elems *= int(dm)
                        if elems > wsb["max_act_elems"]:
                            wsb["max_act_elems"] = elems

            for wsb in w_sub_map.values():
                if (
                    wsb["conv2d"] >= 2
                    and not wsb["forbidden_ops"]
                    and not is_decomposed_sdpa_region(wsb["ops_list"])
                    and not is_swiglu_or_linear_mlp_region(wsb["ops_list"])
                ):
                    w_clusters = QatBcHpcEditor.split_into_contiguous_clusters(wsb["op_indices"], ops)
                    if len(w_clusters) == 1:
                        warp_adj_subregions.append({
                            "mod_prefix": wsb["mod_prefix"],
                            "parent_prefix": key,
                            "conv2d": wsb["conv2d"],
                            "transpose_4d": wsb["transpose_4d"],
                            "op_count": len(wsb["op_indices"]),
                            "slice_range": [w_clusters[0][0], w_clusters[0][-1] + 1],
                            "max_act_elems": wsb["max_act_elems"],
                            "recommended_memory": "L1M",
                        })
            warp_adj_subregions.sort(key=lambda v: (v["conv2d"], v["max_act_elems"]), reverse=True)

        ranked.append({
            "mod_prefix": key,
            "eligible": eligible,
            "score": round(score, 2),
            "slice_range": cluster_ranges[0],
            "full_span_range": [g["first_idx"], g["last_idx"] + 1],
            "cluster_count": len(clusters),
            "cluster_ranges": cluster_ranges,
            "recommended_l1m_block_count": len(l1m_blocks),
            "op_count": g["op_count"],
            "conv2d": g["conv2d_count"],
            "matmul": g["matmul_count"],
            "layernorm_4d": g["layernorm_count"],
            "transpose_4d": g["transpose_4d_count"],
            "pixel_shuffle_6d": g["pixel_shuffle_candidates"],
            "forbidden_ops": forbidden,
            "flags": flags,
            "perf": p,
            "mem": m_hit,
            "sub_region_drilldown": sub_drilldown,
            "warp_adjacent_pure_conv_subregions": warp_adj_subregions,
        })

    ranked.sort(key=lambda x: (x["eligible"], x["score"]), reverse=True)

    elig_items = [x for x in ranked if x["eligible"]]
    elig_ops = sum(x["op_count"] for x in elig_items)
    elig_op_pct = round(100.0 * elig_ops / max(len(ops), 1), 2)
    elig_perf_us = round(sum(x["perf"].get("union_us", 0.0) for x in elig_items), 2)
    elig_perf_pct = round(100.0 * elig_perf_us / total_perf_us, 2) if total_perf_us > 0 else None

    # Scan export-free algebraic graph pass opportunities (G1 / G2 / G4) & optional reference HBM contract
    graph_opps = scan_graph_optimization_opportunities(m)
    ref_hbm_info = inspect_reference_hbm(args.ref_hbm) if args.ref_hbm else None

    recommended_levers: List[str] = []
    if ref_hbm_info is not None:
        recommended_levers.append(
            f"IO_CONTRACT_AND_L2M_LOCK (--ref-hbm; toolkit={ref_hbm_info['toolkit_version']}, "
            f"graph={ref_hbm_info['graph_name']}, l2m={ref_hbm_info.get('l2m_mib', 0.0):g}MiB)"
        )
    if graph_opps["g1_conv1x1_group_count"] > 0 or graph_opps["g1_linear_group_count"] > 0:
        recommended_levers.append(
            f"UPSTREAM_EQUIV_OPT_E_FUSE (run `bpu-qat-bc-equiv-opt` first: "
            f"{graph_opps['g1_conv1x1_group_count']} conv1x1 groups, {graph_opps['g1_linear_group_count']} linear groups)"
        )
    if graph_opps["g2_inverse_transpose_pairs"] > 0 or graph_opps["g2_redundant_fq_count"] > 0:
        recommended_levers.append(
            f"UPSTREAM_EQUIV_OPT_E_REDUND (run `bpu-qat-bc-equiv-opt` first: "
            f"{graph_opps['g2_inverse_transpose_pairs']} inv-transpose, {graph_opps['g2_redundant_fq_count']} dup-fq)"
        )
    if graph_opps["g4_resize_conv1x1_count"] > 0:
        recommended_levers.append(
            f"UPSTREAM_EQUIV_OPT_E1_BRANCH (post-E0 `ako/e1-opt` in `bpu-qat-bc-equiv-opt`: "
            f"{graph_opps['g4_resize_conv1x1_count']} upsample->1x1conv sites)"
        )
    if elig_items:
        recommended_levers.append(
            "ADAPTIVE_BLOCK_HPC (tiling=None transpose fold + non-splitting tiling=[(1,1)] L1M/L2M activation; sub-block split for >12-Conv modules)"
        )
    recommended_levers.append(
        "SCHEDULER_CO_OPT (enable_hpc=True + --sweep-lg 60 + Warm-Cache-First --cache-dir; baseline L2M locked)"
    )

    conv_heavy_elig = sorted(elig_items, key=lambda x: x["conv2d"], reverse=True)[:3]

    if tracked_op_count == 0:
        regime = "MISSING_DEBUG_TRACK_METADATA"
        whole_model_advisory = (
            "MISSING_DEBUG_TRACK_METADATA: 0 ops carry `#hbdk.track` Mod names! "
            "Use original QAT .bc or `sanitize-bc` with `enable_debug_info=True`."
        )
    elif len(elig_items) == 0:
        regime = "REGIME_4_MATMUL_SDPA_OR_VAE"
        whole_model_advisory = (
            "REGIME_4 (0 eligible 4D Conv regions): Skip manual 4D HpcContext (never wrap 3D tokens or pure MLP); "
            "run upstream `bpu-qat-bc-equiv-opt` then `--ref-hbm` + `enable_hpc=True` + `--sweep-lg 60`."
        )
    elif elig_perf_pct is not None and elig_perf_pct < 8.0:
        regime = "REGIME_3_LOW_4D_SPAN_MIXED_PIPELINE"
        whole_model_advisory = (
            f"REGIME_3 (4D Conv span={elig_perf_pct}% < 8%): Skip slice HpcContext; run full-graph "
            f"`fast_hpc_search.py` with `--ref-hbm --cache-dir --sweep-lg 60` (after upstream `bpu-qat-bc-equiv-opt`)."
        )
    elif conv_heavy_elig and all(
        "TAE_COMPUTE_SATURATED_USE_G1_G4_OR_LG" in x["flags"] for x in conv_heavy_elig
    ):
        regime = "REGIME_2_TAE_COMPUTE_SATURATED"
        whole_model_advisory = (
            "REGIME_2 (TAE compute-saturated, Spill=0): Layout HpcContext alone has <0.3% ceiling; "
            "delegate algebraic fusion/commutation to `bpu-qat-bc-equiv-opt` and run `enable_hpc=True` + `--sweep-lg 60`."
        )
    else:
        regime = "REGIME_1_SPILL_OR_TRANSPOSE_4D_CONV"
        whole_model_advisory = (
            "REGIME_1 (4D Conv Spill/Transpose): Anchor `enable_hpc=True` + `--sweep-lg 60` on warm cache first, "
            "then evaluate fine-grained L1M/L2M Block HpcContext (`tiling=None` & `tiling=[(1,1)]`) + full-graph LOO ablation."
        )

    warp_adj_all: List[Dict[str, Any]] = []
    for item in ranked:
        warp_adj_all.extend(item.get("warp_adjacent_pure_conv_subregions") or [])

    summary = {
        "bc_path": os.path.abspath(args.bc),
        "total_ops": len(ops),
        "tracked_ops": tracked_op_count,
        "regime": regime,
        "eligible_region_count": len(elig_items),
        "eligible_op_pct": elig_op_pct,
        "total_perf_union_us": total_perf_us,
        "eligible_perf_union_us": elig_perf_us,
        "eligible_perf_pct": elig_perf_pct,
        "whole_model_advisory": whole_model_advisory,
        "recommended_levers": recommended_levers,
        "graph_pass_opportunities": graph_opps,
        "reference_hbm": ref_hbm_info,
        "inputs": [(x.name, str(x.type)) for x in fn.flatten_inputs],
        "outputs": [(x.name, str(x.type)) for x in fn.flatten_outputs],
        "top_candidates": ranked[: args.top],
        "warp_adjacent_pure_conv_subregions": warp_adj_all[:12],
        "shared_4d_fanout_tensors": shared_4d_fanout[:20],
    }

    print(f"=== QAT BC Multi-Lever Scan: {args.bc} (total_ops={len(ops)}, tracked={tracked_op_count}) ===")
    print(f"Regime  : {regime}")
    print(f"Advisory: {whole_model_advisory}")
    print("Recommended Levers:")
    for lv in recommended_levers:
        print(f"  * {lv}")
    print(
        f"Graph Pass Hits: G1_conv1x1={graph_opps['g1_conv1x1_group_count']} groups "
        f"(saves {graph_opps['g1_conv1x1_branches_saved']} dispatches) | "
        f"G1_linear={graph_opps['g1_linear_group_count']} groups | "
        f"G2_inv_tr={graph_opps['g2_inverse_transpose_pairs']} dup_fq={graph_opps['g2_redundant_fq_count']} | "
        f"G4_resize_conv1x1={graph_opps['g4_resize_conv1x1_count']} sites"
    )
    print(f"\n{'Rank':>4s} {'Elig':>4s} {'Score':>7s} {'Cluster0':>13s} {'Clst':>4s} {'Blk':>3s} {'Conv':>5s} {'Tr4D':>5s} {'Us':>8s} {'SpillM':>7s} {'Prefix'} | Flags")
    for rank, item in enumerate(summary["top_candidates"], 1):
        rng = f"[{item['slice_range'][0]},{item['slice_range'][1]})"
        us = item["perf"].get("union_us", 0.0)
        sp = item["mem"].get("ddr_spill_mb", 0.0)
        fl = ",".join(item["flags"]) if item["flags"] else "-"
        print(
            f"{rank:4d} {'YES' if item['eligible'] else 'NO ':>4s} {item['score']:7.1f} {rng:>13s} "
            f"{item['cluster_count']:4d} {item['recommended_l1m_block_count']:3d} "
            f"{item['conv2d']:5d} {item['transpose_4d']:5d} {us:8.1f} {sp:7.2f} {item['mod_prefix']} | {fl}"
        )

    if warp_adj_all:
        print(
            f"\nWarp-Adjacent Pure-Conv Sub-Prefixes ({len(warp_adj_all)} found — safe L1M HpcContext targets without hbir.warp; require full-graph LOO ablation):"
        )
        for wsb in warp_adj_all[:8]:
            wrng = f"[{wsb['slice_range'][0]},{wsb['slice_range'][1]})"
            print(
                f"  {wrng:>13s} conv={wsb['conv2d']:3d} tr4d={wsb['transpose_4d']:3d} "
                f"mem={wsb['recommended_memory']} {wsb['mod_prefix']} (inside {wsb['parent_prefix']})"
            )

    if shared_4d_fanout:
        print(f"\nShared 4D fanout tensors needing hoist_shared_nhwc_view ({len(shared_4d_fanout)} found, top 8):")
        for item in shared_4d_fanout[:8]:
            print(
                f"  op{item['op_idx']:4d} {item['op_name']:20s} shape={item['shape']} "
                f"uses={item['use_count']} slice_user={item['has_slice_consumer']} mod={item['mod']}"
            )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nSaved scan report -> {args.out_json}")


def method_clone(
    module,
    begin_idx: int,
    end_idx: int,
    include_boundary_fq: bool = True,
    io_prefix: str = "slice",
    explicit_op_indices: Optional[Sequence[int]] = None,
) -> Tuple[object, Dict[str, Any]]:
    """Losslessly clone a subgraph into a standalone QAT HBIR Module using `op.clone()`.

    Automatically pulls:
      1. Pure constant producer chains (`hbir.constant` + static const transforms);
      2. Upstream input boundary `qnt.const_fake_quant` (and NHWC->NCHW adapter chains
         feeding them) so sliced inputs carry exact QAT quantization scales and never
         degrade to CPU `hbtl.call` (`native::Conv2d` / `native::Linear`);
      3. Sole-consumer downstream `qnt.const_fake_quant` users (`hbdk-slice` parity).
    """
    fn = module.functions[0]
    ops = list(fn.op.regions[0].blocks[0].operations)
    if explicit_op_indices is not None:
        core_ops = [ops[i] for i in explicit_op_indices if ops[i].name not in ("func.return", "hbir.info")]
    else:
        if begin_idx < 0 or end_idx > len(ops) or begin_idx >= end_idx:
            raise ValueError(f"Invalid slice range [{begin_idx}, {end_idx}) for total_ops={len(ops)}")
        core_ops = [op for op in ops[begin_idx:end_idx] if op.name not in ("func.return", "hbir.info")]

    if not core_ops:
        raise ValueError("Slice selection contains 0 non-terminator ops")

    selected: Set[Operation] = set(core_ops)
    const_memo: Dict[Value, bool] = {}

    # 1. Pull pure constant producer chains
    for op in list(selected):
        chain: List[Operation] = []
        seen: Set[Operation] = set()
        for v in op.operands:
            collect_const_chain(v, chain, seen, const_memo)
        selected.update(chain)

    # 2. Pull upstream entry `qnt.const_fake_quant` producers (prevents missing input scale -> CPU hbtl!)
    if include_boundary_fq:
        for _ in range(4):
            added_in = False
            for op in list(selected):
                if len(op.results) == 1 and is_pure_const_tree(op.results[0], const_memo):
                    continue
                for v in op.operands:
                    ow = v.owner
                    if not isinstance(ow, Operation) or ow in selected:
                        continue
                    if ow.name in ("qnt.const_fake_quant", "qnt.barrier"):
                        selected.add(ow)
                        added_in = True
                    elif ow.name in ("hbir.transpose", "hbir.reshape", "hbir.cast_type") and len(ow.operands) == 1:
                        up = ow.operands[0].owner
                        if isinstance(up, Operation) and up.name == "qnt.const_fake_quant":
                            selected.add(ow)
                            selected.add(up)
                            added_in = True
            if not added_in:
                break

        # Re-pull constant chains for any newly added quantizers
        for op in list(selected):
            chain = []
            seen = set()
            for v in op.operands:
                collect_const_chain(v, chain, seen, const_memo)
            selected.update(chain)

        # 3. Pull immediate downstream boundary fake-quant ops (including 2-hop conv -> transpose -> fq)
        # F-08: Skip pure constant trees (matching Step 2) so shared constants never pull sibling layers' weight FQs.
        for _ in range(8):
            added_out = False
            for op in list(selected):
                if len(op.results) == 1 and is_pure_const_tree(op.results[0], const_memo):
                    continue
                for r in op.results:
                    ext_users = [u.owner for u in r.uses if u.owner not in selected]
                    if not ext_users:
                        continue
                    if all(u.name == "qnt.const_fake_quant" for u in ext_users):
                        for u in ext_users:
                            selected.add(u)
                            added_out = True
                    elif (
                        len(ext_users) == 1
                        and ext_users[0].name in ("hbir.transpose", "hbir.reshape", "hbir.cast_type")
                        and len(ext_users[0].results) == 1
                    ):
                        tr_u = ext_users[0]
                        tr_ext = [u2.owner for u2 in tr_u.results[0].uses if u2.owner not in selected]
                        if tr_ext and all(u2.name == "qnt.const_fake_quant" for u2 in tr_ext):
                            selected.add(tr_u)
                            for u2 in tr_ext:
                                selected.add(u2)
                            added_out = True
            if not added_out:
                break

        # Pull constant chains for any newly added downstream quantizers
        for op in list(selected):
            chain = []
            seen = set()
            for v in op.operands:
                collect_const_chain(v, chain, seen, const_memo)
            selected.update(chain)

    pos_of = {op: i for i, op in enumerate(ops)}
    ordered_ops = sorted(selected, key=lambda o: pos_of[o])

    live_ins: List[Value] = []
    seen_in: Set[Value] = set()
    for op in ordered_ops:
        for v in op.operands:
            ow = v.owner
            if isinstance(ow, Operation) and ow in selected:
                continue
            if v not in seen_in:
                seen_in.add(v)
                live_ins.append(v)

    live_outs: List[Value] = []
    seen_out: Set[Value] = set()
    for op in ordered_ops:
        for r in op.results:
            if any(u.owner not in selected for u in r.uses):
                if r not in seen_out:
                    seen_out.add(r)
                    live_outs.append(r)

    if not live_outs:
        raise RuntimeError(f"Slice [{begin_idx}, {end_idx}) produced 0 live outputs")

    ctx = module.module.context
    with ctx, ir.Location.unknown():
        new_mlir_mod = ir.Module.create()
        for named_attr in module.module.operation.attributes:
            new_mlir_mod.operation.attributes[named_attr.name] = named_attr.attr

        in_types = [v.type for v in live_ins]
        out_types = [v.type for v in live_outs]
        fn_ty = ir.FunctionType.get(in_types, out_types)
        sym_name_attr = fn.opview.sym_name

        with ir.InsertionPoint(new_mlir_mod.body):
            new_fn_op = ir.Operation.create(
                "func.func",
                attributes={
                    "sym_name": sym_name_attr,
                    "function_type": ir.TypeAttr.get(fn_ty),
                },
                regions=1,
            )
            entry = ir.Block.create_at_start(new_fn_op.regions[0], in_types)
            vmap: Dict[Value, Value] = {orig: arg for orig, arg in zip(live_ins, entry.arguments)}
            def _remap_nested_regions(root_op: Any, val_map: Dict[Value, Value]) -> None:
                """Recursively remap implicit outer SSA captures inside cloned op regions (F-08)."""
                stack = [root_op]
                while stack:
                    cur = stack.pop()
                    for reg in getattr(cur, "regions", ()) or ():
                        for blk in getattr(reg, "blocks", ()) or ():
                            for child in getattr(blk, "operations", ()) or ():
                                for ci, c_opnd in enumerate(list(child.operands)):
                                    nv_c = val_map.get(c_opnd)
                                    if nv_c is not None:
                                        child.operands[ci] = nv_c
                                if getattr(child, "regions", None):
                                    stack.append(child)

            with ir.InsertionPoint(entry):
                for op in ordered_ops:
                    cloned = op.clone()
                    for i, operand in enumerate(list(cloned.operands)):
                        nv = vmap.get(operand)
                        if nv is not None:
                            cloned.operands[i] = nv
                    if getattr(cloned, "regions", None):
                        _remap_nested_regions(cloned, vmap)
                    for old_r, new_r in zip(op.results, cloned.results):
                        vmap[old_r] = new_r
                ir.Operation.create("func.return", operands=[vmap[v] for v in live_outs])

    new_mlir_mod.operation.verify()
    sliced_mod = OverlayModule(new_mlir_mod)
    for i, a in enumerate(sliced_mod.functions[0].flatten_inputs):
        a.name = f"{io_prefix}_in_{i}"
    for i, a in enumerate(sliced_mod.functions[0].flatten_outputs):
        a.name = f"{io_prefix}_out_{i}"

    meta = {
        "begin_idx": pos_of[ordered_ops[0]],
        "end_idx": pos_of[ordered_ops[-1]] + 1,
        "requested_range": [begin_idx, end_idx],
        "cloned_op_count": len(ordered_ops),
        "live_in_types": [str(v.type) for v in live_ins],
        "live_out_types": [str(v.type) for v in live_outs],
    }
    return sliced_mod, meta


def cmd_slice(args: argparse.Namespace) -> None:
    m = load(args.bc)
    stage_info = detect_bc_stage(m)
    if stage_info["stage"] != "qat_hbir_bc":
        raise ValueError(
            f"Refusing to slice non-QAT BC (stage={stage_info['stage']}, dialects={stage_info['dialects']}); "
            "bpu-qat-bc-hpc-opt strictly slices pre-convert QAT HBIR (.bc) only."
        )
    fn = m.functions[0]
    ops = list(fn.op.regions[0].blocks[0].operations)

    explicit_indices: Optional[List[int]] = None
    if args.mod_prefix:
        matched = [
            i
            for i, op in enumerate(ops)
            if op.name not in ("func.return", "hbir.info")
            and mod_prefix_hit(parse_mod_name(op), args.mod_prefix)
        ]
        if not matched:
            raise ValueError(f"No operations matched --mod-prefix {args.mod_prefix}")

        clusters = QatBcHpcEditor.split_into_contiguous_clusters(matched, ops, max_unrelated_gap=args.max_cluster_gap)
        if len(clusters) > 1 and not args.merge_all_clusters:
            if args.cluster_idx < 0 or args.cluster_idx >= len(clusters):
                raise ValueError(
                    f"--cluster-idx {args.cluster_idx} out of range for {len(clusters)} detected clusters: "
                    f"{[(c[0], c[-1]+1, len(c)) for c in clusters]}"
                )
            chosen = clusters[args.cluster_idx]
            print(
                f"[slice] Detected {len(clusters)} scattered clusters for {args.mod_prefix}; "
                f"slicing contiguous cluster #{args.cluster_idx} [{chosen[0]}, {chosen[-1]+1}) "
                f"({len(chosen)} matched ops) instead of full span [{matched[0]}, {matched[-1]+1})!"
            )
            begin_idx = min(chosen)
            end_idx = max(chosen) + 1
            explicit_indices = list(chosen)
        else:
            begin_idx = min(matched)
            end_idx = max(matched) + 1
            explicit_indices = list(matched)
    elif args.begin is not None and args.end is not None:
        begin_idx, end_idx = args.begin, args.end
    else:
        raise ValueError("Provide either --begin/--end or --mod-prefix")

    sliced, meta = method_clone(
        m,
        begin_idx,
        end_idx,
        include_boundary_fq=not args.no_boundary_fq,
        io_prefix=args.io_prefix,
        explicit_op_indices=explicit_indices,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save(sliced, args.out)
    print(f"Saved QAT slice -> {args.out}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))

    if args.verify_convert:
        sliced_loaded = load(args.out)
        if getattr(args, "replace_index_type", False) and hasattr(sliced_loaded, "replace_index_tensor_type"):
            sliced_loaded.replace_index_tensor_type()
        conv_m = convert(sliced_loaded, args.march)
        conv_fn = conv_m.functions[0]
        conv_fn.remove_io_op(op_types=["Dequantize", "Quantize", "Cast"])
        stats = statistics(conv_m, expand_fusion=False)
        hbtl = [k for k in stats[0] if "hbtl" in k.lower()]
        forbid_post_convert = bool(getattr(args, "forbid_post_convert_edit", True))
        if hbtl and not forbid_post_convert:
            eliminate_converted_hbtl_casts(conv_m)
            stats = statistics(conv_m, expand_fusion=False)
            hbtl = [k for k in stats[0] if "hbtl" in k.lower()]
        if hbtl:
            raise RuntimeError(
                f"Sliced BC failed 0-hbtl check after convert({args.march}): {hbtl} "
                f"(forbid_post_convert_edit={forbid_post_convert}). "
                f"Hint: widen --begin by 1-2 ops, slice a single cluster (--cluster-idx), pass --replace-index-type, "
                f"or resolve pre-convert via `bpu-qat-bc-equiv-opt`."
            )
        print(f"Verified convert({args.march}) + remove_io_op: 0 CPU hbtl ops.")
        if args.out_converted:
            save(conv_m, args.out_converted)
            print(f"Saved converted slice -> {args.out_converted}")


def cmd_sanitize_bc(args: argparse.Namespace) -> None:
    """Migrate a BC across HBDK versions while preserving 100% of `#hbdk.track` locations."""
    src_py = args.source_python or sys.executable
    dst_py = args.target_python or sys.executable

    with tempfile.NamedTemporaryFile(suffix=".mlir", delete=False) as tf:
        mlir_path = tf.name

    try:
        dump_script = (
            "import re, sys\n"
            "from hbdk4.compiler import load\n"
            "m = load(sys.argv[1])\n"
            "asm = m.module.operation.get_asm(enable_debug_info=True)\n"
            "# Strip legacy mac_num attributes that trigger 4.14+ abort while preserving #hbdk.track!\n"
            "asm = re.sub(r',?\\s*original_mac_num\\s*=\\s*\\[[^\\]]*\\]', '', asm)\n"
            "with open(sys.argv[2], 'w', encoding='utf-8') as f:\n"
            "    f.write(asm)\n"
        )
        subprocess.run([src_py, "-c", dump_script, args.bc, mlir_path], check=True)

        parse_script = (
            "import os, sys\n"
            "from hbdk4.compiler import ir, save\n"
            "from hbdk4.compiler.overlay import Module as OverlayModule\n"
            "with open(sys.argv[1], 'r', encoding='utf-8') as f:\n"
            "    asm = f.read()\n"
            "ctx = ir.Context()\n"
            "with ctx:\n"
            "    mod = ir.Module.parse(asm)\n"
            "om = OverlayModule(mod)\n"
            "os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)\n"
            "save(om, sys.argv[2])\n"
        )
        subprocess.run([dst_py, "-c", parse_script, mlir_path, args.out], check=True)
        print(f"Sanitized BC with full `#hbdk.track` debugInfo preserved -> {args.out}")
    finally:
        if os.path.exists(mlir_path):
            os.remove(mlir_path)


def _parse_quotas_csv(raw: str) -> List[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --sim-l2m-quotas {raw!r}: expected positive comma-separated MiB values.")
    return vals


def cmd_analyze_l1m(args: argparse.Namespace) -> None:
    from l1m_occupancy_analyzer import print_analysis_report, run_tri_source_l1m_analysis

    quotas = _parse_quotas_csv(args.sim_l2m_quotas)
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
        hbm_path=args.hbm,
        hwperf_log_path=args.hwperf_log,
        perf_json_path=args.perf_json,
        sim_l2m_quotas_mb=quotas,
        chip=args.chip,
    )
    print_analysis_report(rep, top_n=args.top)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"\nSaved L1M occupancy prescription report -> {args.out_json}")


def cmd_analyze_l2m(args: argparse.Namespace) -> None:
    from l2m_reuse_simulator import print_l2m_reuse_report, run_l2m_reuse_analysis

    quotas = _parse_quotas_csv(args.sim_l2m_quotas)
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Scan a QAT .bc for HPC hotspots, slice subgraphs, or sanitize BCs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_scan = sub.add_parser("scan", help="Rank HpcContext-eligible 4D hot regions, Graph Passes (G1-G4) & Regimes.")
    sp_scan.add_argument("--bc", required=True, help="Input QAT .bc path")
    sp_scan.add_argument("--ref-hbm", default=None, help="Optional deployment reference .hbm to audit IO contract & toolkit version")
    sp_scan.add_argument("--perf-json", default=None, help="Optional baseline hbdk4-perf or float_perf JSON")
    sp_scan.add_argument("--mem-payload", default=None, help="Optional bpu-onchip-mem-occupancy payload JSON")
    sp_scan.add_argument("--depth", type=int, default=3, help="PyTorch Mod dot-prefix grouping depth (default: 3)")
    sp_scan.add_argument("--min-ops", type=int, default=8, help="Ignore tiny groups with fewer ops (default: 8)")
    sp_scan.add_argument("--top", type=int, default=20, help="Show top N groups (default: 20)")
    sp_scan.add_argument("--out-json", default=None, help="Optional output scan JSON path")
    sp_scan.set_defaults(func=cmd_scan)

    sp_slice = sub.add_parser("slice", help="Losslessly slice a subgraph from a QAT .bc.")
    sp_slice.add_argument("--bc", required=True, help="Input QAT .bc path")
    sp_slice.add_argument("--begin", type=int, default=None, help="Start op index (inclusive)")
    sp_slice.add_argument("--end", type=int, default=None, help="End op index (exclusive)")
    sp_slice.add_argument("--mod-prefix", action="append", default=[], help="Module prefix(es) to slice")
    sp_slice.add_argument("--cluster-idx", type=int, default=0, help="Which contiguous cluster to slice when --mod-prefix is scattered (default: 0)")
    sp_slice.add_argument("--max-cluster-gap", type=int, default=32, help="Max non-const unrelated gap before splitting clusters (default: 32)")
    sp_slice.add_argument("--merge-all-clusters", action="store_true", help="Force spanning [min, max) across all scattered clusters")
    sp_slice.add_argument("--no-boundary-fq", action="store_true", help="Do not pull boundary fake_quant")
    sp_slice.add_argument("--io-prefix", default="slice", help="Prefix for sliced IO tensor names (default: slice)")
    sp_slice.add_argument("--out", required=True, help="Output sliced QAT .bc path")
    sp_slice.add_argument("--verify-convert", action="store_true", help="Run convert + remove_io_op + 0-hbtl check")
    sp_slice.add_argument("--replace-index-type", action="store_true", default=False, help="Run replace_index_tensor_type() before convert() during --verify-convert")
    sp_slice.add_argument("--forbid-post-convert-edit", dest="forbid_post_convert_edit", action="store_true", default=True, help="Strictly forbid post-convert hbtl cast repair during --verify-convert (default: True)")
    sp_slice.add_argument("--allow-post-convert-edit", dest="forbid_post_convert_edit", action="store_false", help="Explicit opt-in only: repair post-convert hbtl casts during --verify-convert")
    sp_slice.add_argument("--out-converted", default=None, help="Optional path to save converted slice .bc")
    sp_slice.add_argument("--march", default="nash-p", help="Target BPU march (nash-p / nash-h / nash-m / nash-starry-p; default: nash-p)")
    sp_slice.set_defaults(func=cmd_slice)

    sp_san = sub.add_parser("sanitize-bc", help="Migrate BC across HBDK versions while preserving #hbdk.track layer names.")
    sp_san.add_argument("--bc", required=True, help="Input .bc path")
    sp_san.add_argument("--out", required=True, help="Output sanitized .bc path")
    sp_san.add_argument("--source-python", default=None, help="Python binary with older HBDK able to load --bc")
    sp_san.add_argument("--target-python", default=None, help="Python binary with target HBDK (e.g. 4.14+) to save --out")
    sp_san.set_defaults(func=cmd_sanitize_bc)

    sp_l1m = sub.add_parser("analyze-l1m", help="v3.2 Tri-source chip-aware L1M Occupancy & L2M fallback closed-loop spill analyzer (J6P/J6H/J6M/S6P).")
    sp_l1m.add_argument("--bc", required=True, help="Input pre-convert QAT HBIR .bc")
    sp_l1m.add_argument("--conv-bc", default=None, help="Optional converted backend .bc for LG opId -> Mod mapping")
    sp_l1m.add_argument("--ref-hbm", default=None, help="Optional deployment reference .hbm to auto-lock L2M quota")
    sp_l1m.add_argument("--occ-json", default=None, help="Optional bpu-onchip-mem-occupancy occ.json")
    sp_l1m.add_argument("--codegen-json", default=None, help="Optional model-codegen-info.json (enable_opt_info_dump=True)")
    sp_l1m.add_argument("--chip", default=None, help="Target chip/march override (j6p, j6h/nash-h/b30h, j6m/nash-m/b30g2, s6p)")
    sp_l1m.add_argument("--hbm", default=None, help="Optional compiled .hbm for direct L2M buffer reuse simulation")
    sp_l1m.add_argument("--hwperf-log", default=None, help="Optional hbdk4-perf .core_0.log for direct L2M buffer reuse simulation")
    sp_l1m.add_argument("--perf-json", default=None, help="Optional hbdk4-perf <graph>.json for direct L2M buffer reuse simulation")
    sp_l1m.add_argument("--sim-l2m-quotas", default="4,6,8,12", help="Comma-separated L2M quotas in MiB for marginal yield simulation (default: 4,6,8,12)")
    sp_l1m.add_argument("--target-deploy-l2m-mb", type=float, default=None)
    sp_l1m.add_argument("--configured-l2m-mb", type=float, default=None)
    sp_l1m.add_argument("--max-lg", type=int, default=None)
    sp_l1m.add_argument("--low-watermark-mb", type=float, default=None, help="Override L1M low-watermark threshold (auto: 4.1 J6M, 5.5 J6P/J6H/S6P)")
    sp_l1m.add_argument("--target-l1m-mb", type=float, default=None, help="Override target L1M fill MiB (auto: 5.1 J6M, 6.8 J6P/J6H/S6P)")
    sp_l1m.add_argument("--long-skip-topo-dist", type=int, default=60)
    sp_l1m.add_argument("--top", type=int, default=15)
    sp_l1m.add_argument("--out-json", default=None)
    sp_l1m.set_defaults(func=cmd_analyze_l1m)

    sp_l2m = sub.add_parser(
        "analyze-l2m",
        help="Model-agnostic L2M per-buffer load_ratio reuse auditor & 4/6/8/12 MiB marginal yield simulator (no .bc required).",
    )
    sp_l2m.add_argument("--occ-json", default=None, help="Occupancy payload JSON from bpu-onchip-mem-occupancy")
    sp_l2m.add_argument("--hbm", default=None, help="Compiled .hbm file (for exact instruction-level L2M reconstruction)")
    sp_l2m.add_argument("--hwperf-log", default=None, help="Board hbdk4-perf --enable-log .core_<c>.log")
    sp_l2m.add_argument("--perf-json", default=None, help="Board hbdk4-perf decoded <graph>.json")
    sp_l2m.add_argument("--disas-bin", default=None, help="Optional path to hbrt4-disas binary")
    sp_l2m.add_argument("--core", type=int, default=0, help="Target BPU core index (default: 0)")
    sp_l2m.add_argument("--sim-l2m-quotas", default="4,6,8,12", help="Comma-separated L2M quotas in MiB to simulate (default: 4,6,8,12)")
    sp_l2m.add_argument("--redline-gbps-per-mb", type=float, default=1.0, help="System UCP marginal yield redline in GBps/MB (default: 1.0)")
    sp_l2m.add_argument("--top", type=int, default=10, help="Top N high-reuse L2M buffers to display (default: 10)")
    sp_l2m.add_argument("--out-json", default=None, help="Optional output JSON path")
    sp_l2m.set_defaults(func=cmd_analyze_l2m)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
