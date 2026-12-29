#!/usr/bin/env python3
"""Layer-1 whole-chip & multi-core HWPERF analyzer (J6P + J6H + J6M + S6P + MoE compatible).

Supports two usage modes:
  1. Unified API `build_l1_payload(...)`: produces whole-chip & per-core segments,
     deduplicated effective bandwidth (when `--bc` or `--segtab` provided, gracefully
     omitted when absent), dynamic-frequency dual-denominator TOPS, binned whole-chip
     DDR interval series, and auto-selected microsecond Tile drill-down windows.
  2. Legacy CLI compatibility: writes `<prefix>.rows.tsv.gz`, `segtab_<prefix>.json`,
     `summary_<prefix>.json`, and `interval_<prefix>.json` when `--out-dir` is given.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import chip_specs  # noqa: E402
import phase_classifier  # noqa: E402
from acu_disas_engine import union_len  # noqa: E402

CANON_UNITS = ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS"]
COMPUTE_UNITS = ("TAE", "VAE", "VPU", "TRANS")

REPEAT_RE = re.compile("重复|repeat", re.IGNORECASE)
SPLIT_RE = re.compile("分摊|各算|按词表|split", re.IGNORECASE)
ONLYCORE_RE = re.compile("只在|only", re.IGNORECASE)


def row_time(r: Dict[str, Any]) -> Tuple[float, float]:
    a = r.get("start_time (us)", r.get("start_time", 0.0))
    b = r.get("working_time (us)", r.get("working_time", 0.0))
    return float(a), float(b)


def details_of(doc: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    d = doc.get("details")
    if d is None:
        raise ValueError("Decoded JSON has no details[]; expected hbdk4-perf --hwperf output")
    return d


def node_end(doc: Dict[str, Any]) -> float:
    vals = [a + b for core in details_of(doc) for a, b in (row_time(r) for r in core)]
    return max(vals) if vals else float(doc["summary"]["performance"]["latency (us)"])


def ddr_of_core(doc: Dict[str, Any], core_idx: int) -> Dict[str, float]:
    csg = doc.get("coreSummaryGroup")
    src = (
        csg[core_idx]["DDR access data"]
        if isinstance(csg, list) and core_idx < len(csg) and "DDR access data" in csg[core_idx]
        else doc["summary"]["DDR access data"]
    )
    ld = float(src.get("DDR loaded bytes per run", src.get("load", 0.0)) or 0.0)
    st = float(src.get("DDR stored bytes per run", src.get("store", 0.0)) or 0.0)
    tot = float(src.get("DDR bytes per run", src.get("ddr", ld + st)) or (ld + st))
    xfer = float(src.get("Total Transfer bytes per run", src.get("xfer", tot)) or tot)
    return {"ddr": tot, "load": ld, "store": st, "xfer": xfer}


def interval_of(doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    iv = doc.get("summary", {}).get("interval info")
    if not iv:
        return None
    return {
        "interval_time_ms": float(iv["interval time (ms)"]),
        "interval_number": int(iv["interval number"]),
        "load_mbps": list(iv["interval ddr loading bandwidth (megabytes/s)"]),
        "store_mbps": list(iv["interval ddr storing bandwidth (megabytes/s)"]),
    }


def dedup_kind(label: str) -> str:
    if not label:
        return "single"
    if REPEAT_RE.search(label):
        return "repeat"
    if ONLYCORE_RE.search(label):
        return "onlycore"
    if SPLIT_RE.search(label):
        return "split"
    return "repeat"


def compute_bc_segtab(
    bc_path: str,
    classify_fn: Callable[[str], str],
    seg_order: List[str],
    parsed_rows: List[Dict[str, Any]],
    n_cores: int,
    tae_med: Dict[str, List[Optional[float]]],
    ddr_med: List[Dict[str, float]],
    latency_us: float,
    default_label: str = "repeat",
    labels_override: Optional[Dict[str, str]] = None,
    active_experts: Optional[str] = None,
    expert_segments: str = "routed experts",
) -> Dict[str, Any]:
    """Compute defined bytes and TAE MACs per segment from deployment `.bc`."""
    import numpy as np
    from hbdk4.compiler import ir, load  # type: ignore

    elem_bytes = {
        "si4": 0.5, "ui4": 0.5, "si8": 1.0, "ui8": 1.0, "i8": 1.0,
        "si16": 2.0, "i16": 2.0, "ui16": 2.0, "f16": 2.0, "bf16": 2.0,
        "si32": 4.0, "i32": 4.0, "ui32": 4.0, "f32": 4.0, "i1": 1.0,
    }
    term_ops = {"hbdk.return", "func.return", "hbir.return", "b30.return"}

    def tinfo(t):
        if not ir.RankedTensorType.isinstance(t):
            return 0, str(t), 0.0, []
        rt = ir.RankedTensorType(t)
        sh = list(rt.shape)
        n = int(np.prod(sh)) if sh else 1
        et = str(rt.element_type)
        if "quant.uniform<" in et:
            et_key = et.split("<", 1)[1].split(":", 1)[0].strip()
        else:
            et_key = et
        w = elem_bytes.get(et_key) or (
            0.5 if ("4" in et_key and "64" not in et_key)
            else 2.0 if "16" in et_key
            else 4.0 if "32" in et_key
            else 8.0 if "64" in et_key
            else 1.0
        )
        return n, et_key, n * w, sh

    def _extract_fusion_kind(op) -> str:
        for attr_name in ("fusionType", "fusion_type"):
            if attr_name in op.attributes:
                return str(op.attributes[attr_name])
        return ""

    def flatten(fop):
        src, leaves, consts = {}, [], []
        blk = fop.regions[0].blocks[0]
        for i, a in enumerate(blk.arguments):
            src[a] = ("arg", i)

        def s_of(v):
            return src.get(v, ("unk", -1))

        def visit(op, owner=None, fusion_kind=""):
            nm = op.name
            if nm == "hbdk.constant":
                consts.append(op)
                src[op.results[0]] = ("const", len(consts) - 1)
                if owner is not None:
                    owner["ins"].append(("const", len(consts) - 1))
                return
            if nm in term_ops:
                return
            cur_fkind = _extract_fusion_kind(op) if nm == "hbdk.fusion" else fusion_kind
            regs = [b for r in op.regions for b in r.blocks]
            if owner is None and regs and all(len(b.arguments) == len(op.operands) for b in regs):
                for b in regs:
                    for a, v in zip(b.arguments, op.operands):
                        src[a] = s_of(v)
                    ops_list = [o.operation for o in b.operations]
                    for o in ops_list:
                        visit(o, fusion_kind=cur_fkind)
                    if ops_list and ops_list[-1].name in term_ops:
                        for r, v in zip(op.results, ops_list[-1].operands):
                            src[r] = s_of(v)
                return
            leaf = {
                "name": nm,
                "loc": str(op.location),
                "op_ref": op,
                "fusion_kind": cur_fkind,
                "inner_ops": [],
                "ins": [s_of(v) for v in op.operands],
                "out_bytes": [tinfo(r.type)[2] for r in op.results],
            }
            leaves.append(leaf)
            lid = len(leaves) - 1
            for r in op.results:
                src[r] = ("leaf", lid)
            for b in regs:
                for o in b.operations:
                    visit(o.operation, owner=leaf, fusion_kind=cur_fkind)
            if owner is not None and nm not in term_ops:
                owner["inner_ops"].append((op, cur_fkind))

        outs = []
        for o in blk.operations:
            op_obj = o.operation
            if op_obj.name in term_ops:
                outs = [s_of(v) for v in op_obj.operands]
            else:
                visit(op_obj)
        return leaves, consts, blk, outs

    def const_bytes(op):
        n, et, b, _ = tinfo(op.results[0].type)
        a = op.attributes["values"]
        if n >= 1024 and et in ("si8", "ui8", "i8") and ir.DenseElementsAttr.isinstance(a):
            v = np.asarray(ir.DenseElementsAttr(a))
            if v.min() >= -8 and v.max() <= 7:
                return n * 0.5, "w4"
            return n * 1.0, "w8"
        if n >= 1024 and et in ("f16", "bf16"):
            return n * 2.0, "f16"
        return float(b), et

    def calc_macs(op):
        nm = op.name
        ins = [tinfo(v.type) for v in op.operands]
        outs_t = [tinfo(v.type) for v in op.results]
        if not outs_t or len(ins) < 2 or not outs_t[0][3]:
            return 0, ""
        osh = outs_t[0][3]
        out_elems = int(np.prod(osh)) if osh else 1
        if "matmul" in nm or nm.endswith((".linear", ".gemm", ".dot")):
            k_dim = ins[0][3][-1] if ins[0][3] else 1
            return out_elems * k_dim, f"{ins[0][1]}x{ins[1][1]}"
        if "conv" in nm and "resize" not in nm:
            w_sh = ins[1][3]
            if len(w_sh) >= 2:
                return out_elems * int(np.prod(w_sh[1:])), f"{ins[0][1]}x{ins[1][1]}"
        return 0, ""

    def classify_leaf_macs(leaf):
        tier_macs = {"int8": 0.0, "i16f": 0.0, "i16fw": 0.0}
        equiv_int8_macs = 0.0
        pairs = set()

        def _accum_one(op_obj, fkind):
            nonlocal equiv_int8_macs
            m, pair = calc_macs(op_obj)
            if m <= 0:
                return
            if fkind and "I16W" in fkind:
                tier_macs["i16fw"] += m / 4.0
                equiv_int8_macs += float(m)
                pairs.add("si16xsi16")
            elif fkind and "I16F" in fkind:
                tier_macs["i16f"] += m / 2.0
                equiv_int8_macs += float(m)
                pairs.add("si16xsi8")
            else:
                n16 = pair.count("16")
                if n16 >= 2 or "f16" in pair or "bf16" in pair or "32" in pair:
                    tier_macs["i16fw"] += float(m)
                    equiv_int8_macs += float(m) * 4.0
                elif n16 == 1:
                    tier_macs["i16f"] += float(m)
                    equiv_int8_macs += float(m) * 2.0
                else:
                    tier_macs["int8"] += float(m)
                    equiv_int8_macs += float(m)
                if pair:
                    pairs.add(pair)

        if leaf["inner_ops"]:
            for inner_op, inner_fk in leaf["inner_ops"]:
                _accum_one(inner_op, inner_fk)
        else:
            _accum_one(leaf["op_ref"], leaf.get("fusion_kind", ""))
        logical_macs = sum(tier_macs.values())
        return logical_macs, tier_macs, equiv_int8_macs, "".join(sorted(pairs))

    mod_ir = load(bc_path)
    func = mod_ir.functions[0]
    leaves, consts, blk, outs = flatten(func.op)
    in_names = [getattr(v, "name", "") or "" for v in func.inputs]
    in_b = [tinfo(a.type)[2] for a in blk.arguments]

    present: List[Set[str]] = [set() for _ in range(n_cores)]
    tae_rows: Dict[str, List[int]] = defaultdict(lambda: [0] * n_cores)
    all_rows: Dict[str, List[int]] = defaultdict(lambda: [0] * n_cores)
    for r in parsed_rows:
        c, ph = r["c"], r["ph"]
        present[c].add(ph)
        all_rows[ph][c] += 1
        if r["t"] == "TAE":
            tae_rows[ph][c] += 1

    # On `debug=False` production HBMs, hwperf `details` is either empty (`not any(present)`) or
    # carries no source locations (`present` only has "?" / "other" / "all (no debug_info)"),
    # whereas `.bc` ops retain real MLIR module locations. Collapse `.bc` phases into the single
    # runtime segment so defined_bytes & 3-tier MACs are never dropped.
    unnamed_tags = {"?", "other", "all (no debug_info)"}
    named_runtime_segs = {ph for s in present for ph in s if ph not in unnamed_tags}
    collapse_to_seg: Optional[str] = None
    if not any(present):
        collapse_to_seg = seg_order[0] if seg_order else "all (no debug_info)"
        for c in range(n_cores):
            present[c].add(collapse_to_seg)
    elif not named_runtime_segs:
        all_present_flat = [ph for s in present for ph in s]
        collapse_to_seg = "?" if "?" in all_present_flat else all_present_flat[0]

    for leaf in leaves:
        raw_ph = classify_fn(leaf["loc"])
        leaf["raw_phase"] = raw_ph
        leaf["phase"] = collapse_to_seg if collapse_to_seg is not None else raw_ph
        l_macs, t_macs, eq_macs, pair_s = classify_leaf_macs(leaf)
        leaf["macs"] = l_macs
        leaf["tier_macs"] = t_macs
        leaf["equiv_int8_macs"] = eq_macs
        leaf["pair"] = pair_s

    oi = {p: i for i, p in enumerate(seg_order)}
    acc: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "w4": 0.0,
            "w8": 0.0,
            "func_in": 0.0,
            "func_out": 0.0,
            "macs": 0.0,
            "equiv_int8_macs": 0.0,
            "tier_macs": {"int8": 0.0, "i16f": 0.0, "i16fw": 0.0},
            "pairs": set(),
        }
    )
    cons = defaultdict(set)
    cons_raw = defaultdict(set)
    for leaf in leaves:
        for s in set(leaf["ins"]):
            cons[s].add(leaf["phase"])
            cons_raw[s].add(leaf["raw_phase"])

    expert_set = {s.strip() for s in expert_segments.split(",") if s.strip()}
    act_num, act_den = (1, 1)
    if active_experts:
        parts = active_experts.split("/")
        act_num, act_den = int(parts[0]), int(parts[1])

    for s, phs in cons.items():
        phs_sorted = sorted(phs, key=lambda p: oi.get(p, 999))
        raw_sorted = sorted(cons_raw[s], key=lambda p: oi.get(p, 999))
        if s[0] == "const":
            nb, cls = const_bytes(consts[s[1]])
            first = phs_sorted[0]
            first_raw = raw_sorted[0] if raw_sorted else first
            scale = act_num / act_den if first_raw in expert_set else 1.0
            acc[first]["w4" if cls == "w4" else "w8"] += nb * scale
        elif s[0] == "arg":
            b = in_b[s[1]]
            nm = in_names[s[1]] if s[1] < len(in_names) else ""
            if nm.endswith("share_weight"):
                acc[phs_sorted[0]]["w8"] += b
            else:
                for p in phs_sorted:
                    acc[p]["func_in"] += b

    ret = [o.operation for o in blk.operations][-1]
    seen_outs = set()
    for s, v in zip(outs, ret.operands):
        if s[0] == "leaf" and s not in seen_outs:
            seen_outs.add(s)
            acc[leaves[s[1]]["phase"]]["func_out"] += tinfo(v.type)[2]

    for leaf in leaves:
        if leaf["macs"]:
            sc = act_num / act_den if leaf["raw_phase"] in expert_set else 1.0
            ph = leaf["phase"]
            acc[ph]["macs"] += leaf["macs"] * sc
            acc[ph]["equiv_int8_macs"] += leaf["equiv_int8_macs"] * sc
            for tk, tv in leaf["tier_macs"].items():
                acc[ph]["tier_macs"][tk] += tv * sc
            if leaf["pair"]:
                acc[ph]["pairs"].add(leaf["pair"])

    lmap = labels_override or {}
    included = []
    for p in sorted(acc, key=lambda x: oi.get(x, 999)):
        d = acc[p]
        nbytes = d["w4"] + d["w8"] + d["func_in"] + d["func_out"]
        pres = [c for c in range(n_cores) if p in present[c]]
        if (nbytes > 0 or d["macs"]) and pres:
            included.append((p, nbytes, pres))

    total_func = sum(nb for _, nb, _ in included)
    out_rows = []
    for p, nbytes, pres in included:
        d = acc[p]
        if n_cores == 1:
            label, shares, ev = "", [1.0], ""
        elif len(pres) < n_cores:
            label = "只在 core %s 上算" % "、".join(map(str, pres))
            shares = [1.0 if c in pres else 0.0 for c in range(n_cores)]
            ev = "MEASURED"
        else:
            mode = lmap.get(p, default_label)
            label = {"repeat": "各核重复", "split": "各核分摊", "only": "只在 core 0 上算"}[mode]
            if mode == "repeat":
                shares = [1.0] * n_cores
            elif mode == "only":
                shares = [1.0] + [0.0] * (n_cores - 1)
            else:
                base = tae_rows[p] if sum(tae_rows[p]) else all_rows[p]
                tot = sum(base) or 1
                shares = [x / tot for x in base]
            ev = "INFERRED"
        tm = d["tier_macs"]
        if tm["i16fw"] > 0 and tm["i16fw"] >= tm["int8"] and tm["i16fw"] >= tm["i16f"]:
            dt = "int16x16"
        elif tm["i16f"] > 0 and tm["i16f"] >= tm["int8"]:
            dt = "int16x8"
        else:
            pair = "".join(sorted(d["pairs"]))
            dt = "int16x16" if pair.count("16") >= 2 else ("int16x8" if "16" in pair else "int8")
        for c in range(n_cores):
            if shares[c] <= 0:
                continue
            out_rows.append({
                "seg": p, "core": c, "label": label, "ev": ev, "why": label or "单核 HBM",
                "bytes": nbytes * shares[c],
                "w": (d["w4"] + d["w8"]) * shares[c],
                "tae_dtype": dt if d["macs"] else None,
                "ops_core": 2.0 * d["macs"] * shares[c] if d["macs"] else None,
                "equiv_int8_ops_core": 2.0 * d["equiv_int8_macs"] * shares[c] if d["equiv_int8_macs"] else None,
                "ops_by_tier_core": (
                    {tk: 2.0 * tv * shares[c] for tk, tv in tm.items()} if d["macs"] else None
                ),
                "tae_busy": tae_med[p][c] if d["macs"] else None,
            })
    return {"cores": n_cores, "latency": latency_us, "sum_func": total_func, "ddr": ddr_med, "rows": out_rows}


def _tiles_of_core(core_rows: List[Dict[str, Any]], gap_us: float = 1.0) -> Tuple[str, List[Tuple[float, float]]]:
    if not core_rows:
        return "TAE", [(0.0, 1.0)]

    def merged_ivs(unit_name: str) -> List[List[float]]:
        ivs = sorted((r["s"], r["e"]) for r in core_rows if r["t"] == unit_name)
        out: List[List[float]] = []
        for a, b in ivs:
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    u_map = {k: merged_ivs(k) for k in COMPUTE_UNITS}
    busy = {k: sum(b - a for a, b in v) for k, v in u_map.items()}
    anchor = max(COMPUTE_UNITS, key=lambda k: busy[k]) if any(busy.values()) else "TAE"
    a0, b0 = min(r["s"] for r in core_rows), max(r["e"] for r in core_rows)
    au = u_map[anchor]
    cuts = [au[k + 1][0] for k in range(len(au) - 1) if au[k + 1][0] - au[k][1] > gap_us]
    edges = [a0] + cuts + [b0]
    tiles: List[Tuple[float, float]] = []
    for k in range(len(edges) - 1):
        x, y = edges[k], edges[k + 1]
        inside = [r["e"] for r in core_rows if x <= r["s"] < y]
        last = max(inside) if inside else y
        if y - last > 10.0:
            y = last
        tiles.append((x, y))
    return anchor, tiles


def _auto_select_tile_windows(
    core0_rows: List[Dict[str, Any]], seg_order: List[str], max_windows: int = 8
) -> Tuple[str, List[Dict[str, Any]]]:
    """Select representative 3-tile windows centered on the median busy point of major segments (>=3% busy)."""
    anchor, tiles = _tiles_of_core(core0_rows)
    if not core0_rows or not tiles:
        return anchor, []

    total_busy = union_len([(r["s"], r["e"]) for r in core0_rows]) or 1.0
    seg_busy_list = []
    for seg in seg_order:
        s_rows = [r for r in core0_rows if r["ph"] == seg]
        if not s_rows:
            continue
        b_us = union_len([(r["s"], r["e"]) for r in s_rows])
        mids = sorted(0.5 * (r["s"] + r["e"]) for r in s_rows)
        med_t = mids[len(mids) // 2]
        center_tile = next((idx for idx, (ta, tb) in enumerate(tiles) if ta <= med_t <= tb), len(tiles) // 2)
        seg_busy_list.append((b_us, seg, center_tile))

    seg_busy_list.sort(reverse=True)
    chosen = [x for x in seg_busy_list if x[0] / total_busy >= 0.03][:max_windows]
    if not chosen and seg_busy_list:
        chosen = seg_busy_list[: min(3, len(seg_busy_list))]

    grouped: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for _b, seg, ct in chosen:
        lo = max(0, ct - 1)
        hi = min(len(tiles) - 1, ct + 1)
        grouped[(lo, hi)].append(seg)

    windows = []
    for idx, ((lo, hi), phases) in enumerate(sorted(grouped.items()), start=1):
        t0, t1 = tiles[lo][0], tiles[hi][1]
        pad = max(0.5, 0.03 * max(1.0, t1 - t0))
        windows.append({
            "id": f"w{idx}",
            "title": " + ".join(phases),
            "main_phases": phases,
            "tile_lo": lo,
            "tile_hi": hi,
            "window_start": round(max(0.0, t0 - pad), 3),
            "window_end": round(t1 + pad, 3),
            "tiles": [{"tile": k, "start": round(tiles[k][0], 3), "end": round(tiles[k][1], 3)} for k in range(lo, hi + 1)],
        })
    return anchor, windows


def build_l1_payload(
    *,
    hbm_key: str,
    decoded_paths: List[str],
    chip: Optional[str] = None,
    freq_hz: Optional[int] = None,
    bc_path: Optional[str] = None,
    segtab_path: Optional[str] = None,
    seg_rules: Optional[str] = None,
    phase_rules_py: Optional[str] = None,
    kind: Optional[str] = None,
    default_label: str = "repeat",
    labels_override: Optional[Dict[str, str]] = None,
    active_experts: Optional[str] = None,
) -> Dict[str, Any]:
    """Build complete Layer-1 whole-chip & multi-core payload from 1..N decoded hwperf JSONs."""
    docs = []
    for p in decoded_paths:
        with open(p, encoding="utf-8") as fh:
            docs.append((p, json.load(fh)))
    docs.sort(key=lambda x: node_end(x[1]))
    picked_path, picked = docs[len(docs) // 2]

    march_in_json = picked.get("summary", {}).get("model info", {}).get("BPU march", "nash-p")
    spec = chip_specs.resolve_chip_spec(
        chip or march_in_json,
        freq_hz=freq_hz,
        search_dir=os.path.dirname(os.path.abspath(picked_path)),
    )

    n_cores = len(details_of(picked))
    lat_med = statistics.median(float(d["summary"]["performance"]["latency (us)"]) for _, d in docs)
    lats_all = [float(d["summary"]["performance"]["latency (us)"]) for _, d in docs]
    noise_us = round(max(lats_all) - min(lats_all), 3) if lats_all else 0.0

    ddr_med = []
    for c in range(n_cores):
        c_vals = [ddr_of_core(d, c) for _, d in docs]
        ddr_med.append({k: statistics.median(v[k] for v in c_vals) for k in ("ddr", "load", "store", "xfer")})

    csg0_for_cls = (
        picked["coreSummaryGroup"][0]
        if isinstance(picked.get("coreSummaryGroup"), list) and picked["coreSummaryGroup"]
        else picked.get("summary", {})
    )
    raw_layer_strs = [
        r.get("layer name", "") for r in csg0_for_cls.get("layer details", [])
    ] + [
        r.get("source_layer_names", "")
        for core_list in details_of(picked)
        for r in core_list
    ]
    classify_fn, seg_order = phase_classifier.build_layer_classifier(
        rules_path=seg_rules,
        layer_names=raw_layer_strs,
        phase_rules_py=phase_rules_py,
        kind=kind,
    )

    parsed_rows: List[Dict[str, Any]] = []
    for c, core_list in enumerate(details_of(picked)):
        for i, r in enumerate(core_list):
            s, w = row_time(r)
            src = r.get("source_layer_names", "")
            loc = phase_classifier.parse_source_loc(src)
            ph = classify_fn(src)
            if ph not in seg_order:
                seg_order.append(ph)
            parsed_rows.append({
                "c": c, "i": i, "t": r["inst_type"],
                "s": s, "e": s + w, "w": w,
                "op": loc["op"], "mod": loc["mod"], "hop": loc["hop"], "code": loc["code"],
                "ph": ph,
            })

    tae_runs = []
    for _, d in docs:
        per_core = []
        for core_list in details_of(d):
            iv = defaultdict(list)
            for r in core_list:
                if r["inst_type"] == "TAE":
                    a, b = row_time(r)
                    iv[classify_fn(r.get("source_layer_names", ""))].append((a, a + b))
            per_core.append({p: union_len(v) for p, v in iv.items()})
        tae_runs.append(per_core)
    tae_med: Dict[str, List[Optional[float]]] = defaultdict(lambda: [None] * n_cores)
    for p in {p for r in tae_runs for c in r for p in c}:
        for c in range(n_cores):
            xs = [r[c][p] for r in tae_runs if p in r[c]]
            if xs:
                tae_med[p][c] = statistics.median(xs)

    segtab_entry: Optional[Dict[str, Any]] = None
    if segtab_path:
        st_raw = json.load(open(segtab_path, encoding="utf-8"))
        segtab_entry = st_raw.get(hbm_key) or next(iter(st_raw.values()))
    elif bc_path:
        import subprocess as _sp

        probe = _sp.run(
            [sys.executable, "-c", "import sys; from hbdk4.compiler import load; load(sys.argv[1])", bc_path],
            stdout=_sp.DEVNULL,
            stderr=_sp.PIPE,
            text=True,
        )
        if probe.returncode != 0:
            err_tail = (probe.stderr or "").strip().splitlines()[-1:] or ["incompatible hbdk4 version"]
            print(
                f"[WARN] Skipping --bc {bc_path} ({err_tail[0]}); set matching hbdk4 PYTHONPATH for defined-byte BW.",
                file=sys.stderr,
            )
            segtab_entry = None
        else:
            try:
                segtab_entry = compute_bc_segtab(
                    bc_path=bc_path,
                    classify_fn=classify_fn,
                    seg_order=seg_order,
                    parsed_rows=parsed_rows,
                    n_cores=n_cores,
                    tae_med=tae_med,
                    ddr_med=ddr_med,
                    latency_us=lat_med,
                    default_label=default_label,
                    labels_override=labels_override,
                    active_experts=active_experts,
                )
            except Exception as exc:
                print(f"[WARN] compute_bc_segtab failed ({exc}); falling back to measured-only L1.", file=sys.stderr)
                segtab_entry = None

    # Also extract static origin ops from perf.json layer details and summary.performance
    json_seg_ops: Dict[str, float] = defaultdict(float)
    csg0 = (
        picked["coreSummaryGroup"][0]
        if isinstance(picked.get("coreSummaryGroup"), list) and picked["coreSummaryGroup"]
        else picked.get("summary", {})
    )
    for lr in csg0.get("layer details", []):
        ops = float(lr.get("origin ops", 0) or 0)
        if ops > 0:
            json_seg_ops[classify_fn(lr.get("layer name", ""))] += ops

    perf_summary = picked.get("summary", {}).get("performance", {}) or {}
    bpu_ops_effective = float(
        perf_summary.get("BPU OPs per run (effective)")
        or perf_summary.get("original float ops")
        or 0.0
    )

    observed_types = {r["t"] for r in parsed_rows}
    units = [u for u in CANON_UNITS if u in observed_types] + sorted(observed_types - set(CANON_UNITS))
    unit_idx = {u: i for i, u in enumerate(units)}
    seg_idx = {s: i for i, s in enumerate(seg_order)}

    seg_defs_by_core: List[Dict[str, Any]] = [dict() for _ in range(n_cores)]
    if segtab_entry:
        for r in segtab_entry.get("rows", []):
            if r["core"] < n_cores:
                seg_defs_by_core[r["core"]][r["seg"]] = r

    cores_rows = [[r for r in parsed_rows if r["c"] == c] for c in range(n_cores)]
    segments_out = []
    for ph in seg_order:
        per_c = [[r for r in cores_rows[c] if r["ph"] == ph] for c in range(n_cores)]
        sd = [seg_defs_by_core[c].get(ph) for c in range(n_cores)]
        has_synthetic_whole = (
            not parsed_rows
            and ph == seg_order[0]
            and (any(sd) or ph in json_seg_ops or bpu_ops_effective > 0)
        )
        if not any(per_c) and not has_synthetic_whole:
            continue
        sd0 = sd[0]
        label = next((s["label"] for s in sd if s), ("各核重复" if n_cores > 1 else ""))
        dk = dedup_kind(label)
        dtype = next((s.get("tae_dtype") for s in sd if s and s.get("tae_dtype")), "int8")

        bytes_core, ops_core, equiv_ops_core, tiers_core = [], [], [], []
        for c in range(n_cores):
            row = sd[c]
            if row is not None:
                bytes_core.append(row.get("bytes"))
                ops_core.append(row.get("ops_core"))
                equiv_ops_core.append(row.get("equiv_int8_ops_core"))
                tiers_core.append(row.get("ops_by_tier_core"))
            elif dk in ("repeat", "split") and sd0 is not None:
                bytes_core.append(sd0.get("bytes"))
                ops_core.append(sd0.get("ops_core"))
                equiv_ops_core.append(sd0.get("equiv_int8_ops_core"))
                tiers_core.append(sd0.get("ops_by_tier_core"))
            else:
                bytes_core.append(None)
                fallback_ops = json_seg_ops.get(ph)
                if fallback_ops is None and has_synthetic_whole and bpu_ops_effective > 0:
                    fallback_ops = bpu_ops_effective / float(n_cores) if dk == "split" else bpu_ops_effective
                ops_core.append(fallback_ops)
                equiv_ops_core.append(None)
                tiers_core.append(None)

        present_b = [v for v in bytes_core if v is not None]
        bytes_wc = (present_b[0] if dk in ("repeat", "single") else sum(present_b)) if present_b else None
        present_o = [v for v in ops_core if v is not None]
        ops_wc = (present_o[0] if dk in ("repeat", "single") else sum(present_o)) if present_o else None
        present_eq = [v for v in equiv_ops_core if v is not None]
        equiv_wc = (present_eq[0] if dk in ("repeat", "single") else sum(present_eq)) if present_eq else None
        present_t = [v for v in tiers_core if isinstance(v, dict)]
        if present_t:
            if dk in ("repeat", "single"):
                tiers_wc: Optional[Dict[str, float]] = dict(present_t[0])
            else:
                tiers_wc = {
                    tk: sum(float(d_t.get(tk, 0.0)) for d_t in present_t)
                    for tk in ("int8", "i16f", "i16fw")
                }
        else:
            tiers_wc = None

        all_s = [r["s"] for lst in per_c for r in lst]
        all_e = [r["e"] for lst in per_c for r in lst]
        seg_start = round(min(all_s), 3) if all_s else 0.0
        seg_end = round(max(all_e), 3) if all_e else round(lat_med, 3)
        busy_tot = (
            [round(union_len([(r["s"], r["e"]) for r in per_c[c]]), 3) for c in range(n_cores)]
            if any(per_c)
            else [round(lat_med, 3) for _ in range(n_cores)]
        )
        seg_rec: Dict[str, Any] = {
            "seg": ph,
            "seg_idx": seg_idx[ph],
            "label": label,
            "dedup_kind": dk,
            "tae_dtype": dtype,
            "start": seg_start,
            "end": seg_end,
            "busy_total": busy_tot,
            "unit_busy_total": [
                {u: round(union_len([(r["s"], r["e"]) for r in per_c[c] if r["t"] == u]), 3) for u in units}
                for c in range(n_cores)
            ],
            "bytes_core": bytes_core,
            "bytes_wholechip": bytes_wc,
            "ops_core": ops_core,
            "ops_wholechip": ops_wc,
        }
        if any(v is not None for v in equiv_ops_core):
            seg_rec["equiv_int8_ops_core"] = equiv_ops_core
            seg_rec["equiv_int8_ops_wholechip"] = equiv_wc
        if any(v is not None for v in tiers_core):
            seg_rec["ops_by_tier_core"] = tiers_core
            seg_rec["ops_by_tier_wholechip"] = tiers_wc
        segments_out.append(seg_rec)

    node_b = max((r["e"] for r in parsed_rows), default=lat_med)
    node_a = max(0.0, node_b - lat_med)
    display_gap = max(0.02, lat_med / 2000.0)

    merged_events: List[Dict[str, Any]] = []
    for r in sorted(parsed_rows, key=lambda x: (x["c"], x["t"], x["ph"], x["s"])):
        key = (r["c"], unit_idx[r["t"]], seg_idx[r["ph"]])
        if merged_events and merged_events[-1]["_k"] == key and r["s"] - merged_events[-1]["end"] <= display_gap:
            merged_events[-1]["end"] = round(max(merged_events[-1]["end"], r["e"]), 3)
            merged_events[-1]["n"] += 1
        else:
            merged_events.append({
                "_k": key, "core": key[0], "unit": key[1], "seg": key[2],
                "start": round(r["s"], 3), "end": round(r["e"], 3),
                "n": 1, "op": r["op"].split(".")[-1] if r["op"] else r["t"],
            })
    for m in merged_events:
        m.pop("_k", None)

    interval = interval_of(picked)
    if interval is not None:
        dt_us = interval["interval_time_ms"] * 1000.0
        ld_int = sum(v * dt_us for v in interval["load_mbps"])
        st_int = sum(v * dt_us for v in interval["store_mbps"])
        ld_sum = sum(d["load"] for d in ddr_med)
        st_sum = sum(d["store"] for d in ddr_med)
        interval["bin_us"] = dt_us
        interval["load_ratio_vs_counters"] = round(ld_int / ld_sum, 4) if ld_sum > 0 else None
        interval["store_ratio_vs_counters"] = round(st_int / st_sum, 4) if st_sum > 0 else None

    anchor_unit, tile_windows = _auto_select_tile_windows(cores_rows[0] if cores_rows else [], seg_order)
    for win in tile_windows:
        wa, wb = win["window_start"], win["window_end"]
        w_events: List[Dict[str, Any]] = []
        for r in sorted(parsed_rows, key=lambda x: (x["c"], x["t"], x["ph"], x["s"])):
            if r["e"] <= wa or r["s"] >= wb:
                continue
            w_key = (r["c"], unit_idx[r["t"]], seg_idx[r["ph"]], r["op"])
            if w_events and w_events[-1]["_k"] == w_key and r["s"] - w_events[-1]["end"] <= 0.02:
                w_events[-1]["end"] = round(max(w_events[-1]["end"], r["e"]), 3)
                w_events[-1]["n"] += 1
            else:
                w_events.append({
                    "_k": w_key, "core": w_key[0], "unit": w_key[1], "seg": w_key[2],
                    "start": round(r["s"], 3), "end": round(r["e"], 3),
                    "n": 1, "op": r["op"].split(".")[-1] if r["op"] else r["t"],
                })
        for we in w_events:
            we.pop("_k", None)
        win["events"] = w_events

    defined_sum = sum(s["bytes_wholechip"] for s in segments_out if s["bytes_wholechip"]) if segtab_entry else None
    logical_ops_sum = sum(float(s["ops_wholechip"]) for s in segments_out if s.get("ops_wholechip"))
    equiv_int8_ops_sum = sum(
        float(s["equiv_int8_ops_wholechip"]) for s in segments_out if s.get("equiv_int8_ops_wholechip")
    )
    tiers_sum = {"int8": 0.0, "i16f": 0.0, "i16fw": 0.0}
    has_tiers = False
    for seg_row in segments_out:
        twc = seg_row.get("ops_by_tier_wholechip")
        if isinstance(twc, dict):
            has_tiers = True
            for tk in ("int8", "i16f", "i16fw"):
                tiers_sum[tk] += float(twc.get(tk, 0.0))

    return {
        "hbm_key": hbm_key,
        "median_run_file": os.path.basename(picked_path),
        "median_run_path": os.path.abspath(picked_path),
        "n_runs": len(docs),
        "n_cores": n_cores,
        "latency_us": round(lat_med, 3),
        "latency_ms": round(lat_med / 1000.0, 3),
        "noise_us": noise_us,
        "node_start": round(node_a, 3),
        "node_end": round(node_b, 3),
        "chip_spec": spec,
        "has_defined_bytes": bool(segtab_entry is not None),
        "defined_bytes_wholechip": round(defined_sum, 1) if defined_sum is not None else None,
        "bpu_ops_effective": round(bpu_ops_effective, 1) if bpu_ops_effective > 0 else None,
        "logical_ops_wholechip": round(logical_ops_sum, 1) if logical_ops_sum > 0 else None,
        "equiv_int8_ops_wholechip": round(equiv_int8_ops_sum, 1) if equiv_int8_ops_sum > 0 else None,
        "ops_by_tier_wholechip": {k: round(v, 1) for k, v in tiers_sum.items()} if has_tiers else None,
        "ddr_load_bytes": [d["load"] for d in ddr_med],
        "ddr_store_bytes": [d["store"] for d in ddr_med],
        "units": units,
        "seg_order": seg_order,
        "segments": segments_out,
        "events": merged_events,
        "interval_whole_chip": interval,
        "tile_anchor_unit": anchor_unit,
        "tile_windows": tile_windows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse decoded hwperf JSONs into L1 payload or v3 4-file inputs")
    ap.add_argument("--hbm", required=True)
    ap.add_argument("--kind", default="auto")
    ap.add_argument("--decoded", nargs="+", required=True)
    ap.add_argument("--bc", default=None)
    ap.add_argument("--segtab", default=None)
    ap.add_argument("--seg-rules", default=None)
    ap.add_argument("--phase-rules", default=None)
    ap.add_argument("--chip", default=None)
    ap.add_argument("--freq-hz", type=int, default=None)
    ap.add_argument("--default-label", choices=["repeat", "split", "only"], default="repeat")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--active-experts", default=None)
    ap.add_argument("--out-json", default=None, help="Write unified L1 JSON payload")
    ap.add_argument("--out-dir", default=None, help="Legacy mode: write rows.tsv.gz + segtab + summary + interval")
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()

    ph_rules = args.phase_rules or (os.path.join(HERE, "phase_rules.py") if args.kind != "auto" else None)
    l1 = build_l1_payload(
        hbm_key=args.hbm,
        decoded_paths=args.decoded,
        chip=args.chip,
        freq_hz=args.freq_hz,
        bc_path=args.bc,
        segtab_path=args.segtab,
        seg_rules=args.seg_rules,
        phase_rules_py=ph_rules,
        kind=args.kind,
        default_label=args.default_label,
        labels_override=json.loads(args.labels) if args.labels else None,
        active_experts=args.active_experts,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(l1, fh, separators=(",", ":"), ensure_ascii=False)
        print(f"[{args.hbm}] Wrote L1 payload -> {args.out_json}")

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        prefix = args.out_prefix or re.sub(r"[^A-Za-z0-9_.-]+", "_", args.hbm)
        picked = json.load(open(args.decoded[len(args.decoded) // 2], encoding="utf-8"))
        rows_path = os.path.join(args.out_dir, f"{prefix}.rows.tsv.gz")
        with gzip.open(rows_path, "wt", encoding="utf-8") as fh:
            fh.write("core\tidx\tinst_type\tstart_us\twork_us\top\tmod\thop\tnsrc\tcode\n")
            for c, core_list in enumerate(details_of(picked)):
                for i, r in enumerate(core_list):
                    a, b = row_time(r)
                    src = r.get("source_layer_names", "")
                    loc = phase_classifier.parse_source_loc(src)
                    nsrc = src.count("#hbdk.debug_info")
                    fh.write(f"{c}\t{i}\t{r['inst_type']}\t{a}\t{b}\t{loc['op']}\t{loc['mod']}\t{loc['hop']}\t{nsrc}\t{loc['code']}\n")
        with open(os.path.join(args.out_dir, f"summary_{prefix}.json"), "w", encoding="utf-8") as fh:
            ddr_list = [{"ddr": ld + st, "load": ld, "store": st, "xfer": ld + st}
                        for ld, st in zip(l1["ddr_load_bytes"], l1["ddr_store_bytes"])]
            json.dump({args.hbm: {"kind": args.kind, "cores": l1["n_cores"], "latency": l1["latency_us"], "ddr": ddr_list}}, fh)
        if l1["interval_whole_chip"]:
            with open(os.path.join(args.out_dir, f"interval_{prefix}.json"), "w", encoding="utf-8") as fh:
                json.dump(l1["interval_whole_chip"], fh)


if __name__ == "__main__":
    main()
