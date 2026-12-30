#!/usr/bin/env python3
"""AKO v4.5 Representative 2-Block Proxy Slice Screening Engine (`proxy_slice_screen.py`).

Accelerates compiler `explicit_env` / Preset / Split-K / SDPA / BC_EQUIV screening by ~50x
(e.g. 340 min whole-graph cold compile -> 3-8 min local representative slice compile) because
`CodegenCache.cpp:96` hashes global `EnvVarSetup::getEnvVarList()` into every LayerGroup's
Blake3 key (0% warm-cache hit on any env-var sweep).

Enforces 4 Hardware-Grounded Fidelity Rules:
  1. Contiguous Multi-Block Seam (`min_blocks=2`): Never slice a single isolated block; extract
     >=2 contiguous homogeneous blocks (`blk[k]..blk[k+1]`) so inter-block DP / Post-DP LG
     Coalescing (`FFN -> norm -> residual`) matches full-graph topology.
  2. L2M Residency Guard: Small slices fit fully inside 12 MiB L2M; score primarily by
     `(latency_us, l1m_spill_mb, acu_insts)` and mark L2M-contention knobs (`balance`,
     `HBDK_I16F_CONV_WEIGHT_REUSE`, `HBDK_L2M_SMART_BUDGET`) as prune-only-on-severe-regression.
  3. Block-Scaled E1 Precision Floor: `cos_slice >= 1 - (1 - whole_floor) / n_blocks` to catch
     cascading FP24 drift before full-graph compilation.
  4. Stage-1.5 Filter Only (R-11): Slices prune losers and shortlist Top-K finalists; final
     acceptance ALWAYS requires whole-graph AIDI compile + same-board 3/5-Seed verification.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

MIN_CONTIGUOUS_PROXY_BLOCKS = 2
DEFAULT_WHOLE_GRAPH_E1_COS = 0.999
SEVERE_REGRESSION_PCT = 3.0

L2M_SENSITIVE_ENV_KEYS = frozenset({
    "HBDK_I16F_CONV_WEIGHT_REUSE",
    "HBDK_L2M_SMART_BUDGET",
    "DEV_ENABLE_L2M_WEIGHT",
})
GLOBAL_COALESCE_ONLY_ENV_KEYS = frozenset({
    "HBDK_POST_DP_LG_COALESCE_MAX_OPS",
    "CODEGEN_MAX_TILING_NUM",
    "HBDK_NATIVE_LOAD_TO_VIEW_DDR",
})

_ALL_INDEXED_SEG_RE = re.compile(r"(?<=\.)(\d+)(?=\.|$)")
_MOD_LOC_RE = re.compile(r'"Mod"\s*:\s*"([^"]+)"')


def _iter_indexed_mod_prefixes(mod_name: str) -> List[Tuple[str, int]]:
    """Yield every `(family_prefix, block_idx)` pair including nested ModuleLists like `net.0.blocks.3`."""
    hits: List[Tuple[str, int]] = []
    for m in _ALL_INDEXED_SEG_RE.finditer(mod_name):
        prefix = mod_name[: m.start() - 1]
        if prefix:
            hits.append((prefix, int(m.group(1))))
    return hits


def compute_scaled_e1_cos_floor(
    n_blocks_in_whole_graph: int,
    *,
    slice_blocks: int = MIN_CONTIGUOUS_PROXY_BLOCKS,
    whole_graph_floor: float = DEFAULT_WHOLE_GRAPH_E1_COS,
) -> float:
    """Fidelity Rule #3: tighten E1 cosine threshold on a K-block proxy slice proportionally to N/K."""
    n_tot = max(1, int(n_blocks_in_whole_graph))
    k_sl = max(1, min(n_tot, int(slice_blocks)))
    ratio = float(k_sl) / float(n_tot)
    allowed_drift = (1.0 - float(whole_graph_floor)) * ratio
    return round(1.0 - allowed_drift, 7)


def classify_knob_slice_fidelity(
    changed_envs: Mapping[str, Any],
    *,
    changed_balance: bool = False,
) -> Dict[str, Any]:
    """Fidelity Rule #2 & #4: classify whether a candidate's changed knobs are slice-faithful."""
    keys = {str(k).strip() for k in (changed_envs or {}).keys()}
    l2m_hits = sorted(keys & L2M_SENSITIVE_ENV_KEYS)
    if changed_balance:
        l2m_hits.append("balance")
    global_hits = sorted(keys & GLOBAL_COALESCE_ONLY_ENV_KEYS)
    if global_hits:
        mode = "whole_graph_required"
        note = "Global DP/tiling/coalesce knob may diverge or crash only on full-graph deep LGs"
    elif l2m_hits:
        mode = "prune_severe_only"
        note = "L2M-contention knob fits artificially inside 12 MiB slice; only prune if regression > 3%"
    else:
        mode = "high_fidelity"
        note = "Local block compute/L1M/fusion knob transfers reliably on >=2-block contiguous slice"
    return {
        "fidelity_mode": mode,
        "l2m_sensitive_keys": l2m_hits,
        "global_only_keys": global_hits,
        "note": note,
    }


def _canonical_family_template(family_prefix: str) -> str:
    """Normalize intermediate numeric indices (`net.0.blocks` -> `net.*.blocks`) to count unrolled steps."""
    return _ALL_INDEXED_SEG_RE.sub("*", family_prefix)


def discover_homogeneous_block_families_from_mods(
    op_mods: Sequence[str],
    *,
    min_repeat_blocks: int = 3,
    min_ops_per_block: int = 20,
    slice_blocks: int = MIN_CONTIGUOUS_PROXY_BLOCKS,
    perf_us_by_prefix: Optional[Mapping[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Cluster indexed repeated Mod prefixes (including nested `net.0.blocks.0..7`) into proxy families."""
    family_blocks: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
    for op_idx, mod_name in enumerate(op_mods):
        if not mod_name:
            continue
        for fam_prefix, blk_idx in _iter_indexed_mod_prefixes(mod_name):
            family_blocks[fam_prefix][blk_idx].append(op_idx)

    perf_map = perf_us_by_prefix or {}
    raw_families: List[Dict[str, Any]] = []
    for fam_prefix, blk_map in family_blocks.items():
        valid_blks = sorted(b for b, idxs in blk_map.items() if len(idxs) >= min_ops_per_block)
        if len(valid_blks) < min_repeat_blocks:
            continue

        # Pick `slice_blocks` contiguous indices with smallest op-span gap (Fidelity Rule #1)
        k_req = max(MIN_CONTIGUOUS_PROXY_BLOCKS, int(slice_blocks))
        best_span: Optional[Tuple[int, int, int, List[int]]] = None
        for i in range(len(valid_blks) - k_req + 1):
            window = valid_blks[i : i + k_req]
            if window[-1] - window[0] != k_req - 1:
                continue
            all_idxs = [idx for b in window for idx in blk_map[b]]
            begin_i, end_i = min(all_idxs), max(all_idxs) + 1
            span_len = end_i - begin_i
            if best_span is None or span_len < best_span[0]:
                best_span = (span_len, begin_i, end_i, window)

        if best_span is None:
            window = valid_blks[:k_req]
            all_idxs = [idx for b in window for idx in blk_map[b]]
            best_span = (max(all_idxs) + 1 - min(all_idxs), min(all_idxs), max(all_idxs) + 1, window)

        span_len, begin_i, end_i, chosen_blks = best_span
        total_fam_ops = sum(len(blk_map[b]) for b in valid_blks)
        est_perf_us = float(perf_map.get(fam_prefix) or 0.0)
        if est_perf_us <= 0.0 and perf_map:
            est_perf_us = sum(
                float(v) for k, v in perf_map.items() if k == fam_prefix or k.startswith(fam_prefix + ".")
            )

        raw_families.append({
            "family_prefix": fam_prefix,
            "canonical_template": _canonical_family_template(fam_prefix),
            "num_blocks": len(valid_blks),
            "block_indices": valid_blks,
            "total_family_ops": total_fam_ops,
            "est_perf_us": round(est_perf_us, 2),
            "proxy_blocks": chosen_blks,
            "proxy_mod_prefixes": [f"{fam_prefix}.{b}" for b in chosen_blks],
            "slice_begin_idx": begin_i,
            "slice_end_idx": end_i,
            "slice_span_ops": span_len,
            "op_reduction_ratio": round(len(op_mods) / max(1, span_len), 1),
        })

    # Merge unrolled twin instances (e.g. `noise_pred_net.0.blocks` + `noise_pred_net.1.blocks` = 16 DiT blocks)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fam in raw_families:
        grouped[fam["canonical_template"]].append(fam)

    families: List[Dict[str, Any]] = []
    for _tmpl, members in grouped.items():
        members.sort(key=lambda f: (f["slice_span_ops"], f["slice_begin_idx"]))
        rep = dict(members[0])
        total_equiv_blocks = sum(m["num_blocks"] for m in members)
        rep["num_blocks"] = total_equiv_blocks
        rep["instance_prefixes"] = [m["family_prefix"] for m in members]
        rep["total_family_ops"] = sum(m["total_family_ops"] for m in members)
        rep["est_perf_us"] = round(sum(m["est_perf_us"] for m in members), 2)
        rep["scaled_e1_cos_floor"] = compute_scaled_e1_cos_floor(
            total_equiv_blocks, slice_blocks=len(rep["proxy_blocks"])
        )
        families.append(rep)

    families.sort(key=lambda f: (f["est_perf_us"], f["total_family_ops"]), reverse=True)
    return families


def rank_slice_candidates(
    baseline_slice_metrics: Mapping[str, Mapping[str, float]],
    candidate_results: Sequence[Mapping[str, Any]],
    *,
    slice_weights: Optional[Mapping[str, float]] = None,
    top_k_for_whole_graph: int = 3,
    tier: str = "E1",
) -> Dict[str, Any]:
    """Rank candidates across multiple representative 2-block proxy slices & emit Top-K shortlist."""
    weights = dict(slice_weights or {})
    if not weights:
        for sname, bm in baseline_slice_metrics.items():
            weights[sname] = max(1.0, float(bm.get("weight") or bm.get("whole_graph_share") or 1.0))

    tier_u = str(tier or "E1").strip().upper()
    evaluated: List[Dict[str, Any]] = []
    pruned: List[Dict[str, Any]] = []

    for cand in candidate_results:
        label = str(cand["label"])
        fidelity = classify_knob_slice_fidelity(
            cand.get("changed_envs") or {},
            changed_balance=bool(cand.get("changed_balance")),
        )
        per_slice = cand.get("slices") or {}
        weighted_delta_us = 0.0
        weighted_base_us = 0.0
        gate_ok = bool(baseline_slice_metrics)
        fail_reasons: List[str] = []
        matched_slices = 0

        for sname, bm in baseline_slice_metrics.items():
            cm = per_slice.get(sname)
            if not cm or cm.get("latency_us") is None:
                gate_ok = False
                fail_reasons.append(f"{sname}:missing_slice")
                continue
            matched_slices += 1
            w = float(weights.get(sname, 1.0))
            b_us = float(bm["latency_us"])
            c_us = float(cm["latency_us"])
            weighted_base_us += w * b_us
            weighted_delta_us += w * (c_us - b_us)

            if tier_u == "E0":
                if cm.get("diff_bytes") is None:
                    gate_ok = False
                    fail_reasons.append(f"{sname}:missing_diff_bytes")
                elif int(cm["diff_bytes"]) != 0:
                    gate_ok = False
                    fail_reasons.append(f"{sname}:diff_bytes={cm['diff_bytes']}")
            else:
                floor = float(bm.get("scaled_e1_cos_floor") or DEFAULT_WHOLE_GRAPH_E1_COS)
                if cm.get("min_cos") is None:
                    gate_ok = False
                    fail_reasons.append(f"{sname}:missing_min_cos")
                elif float(cm["min_cos"]) < floor:
                    gate_ok = False
                    fail_reasons.append(f"{sname}:min_cos={cm['min_cos']:.6f}<{floor:.6f}")

        if matched_slices < len(baseline_slice_metrics):
            gate_ok = False

        pct_delta = (100.0 * weighted_delta_us / weighted_base_us) if weighted_base_us > 0 else 0.0
        severe_reg = pct_delta > SEVERE_REGRESSION_PCT
        keep_for_ranking = gate_ok and not (fidelity["fidelity_mode"] == "prune_severe_only" and severe_reg)
        if fidelity["fidelity_mode"] == "high_fidelity" and pct_delta > 1.5:
            keep_for_ranking = False
            fail_reasons.append(f"high_fidelity_regression_+{pct_delta:.2f}pct")

        rec = {
            "label": label,
            "weighted_delta_us": round(weighted_delta_us, 2),
            "weighted_delta_pct": round(pct_delta, 3),
            "fidelity_mode": fidelity["fidelity_mode"],
            "matched_slices": matched_slices,
            "expected_slices": len(baseline_slice_metrics),
            "gate_ok": gate_ok,
            "fail_reasons": fail_reasons,
        }
        if gate_ok and (keep_for_ranking or fidelity["fidelity_mode"] == "whole_graph_required"):
            evaluated.append(rec)
        else:
            pruned.append(rec)

    evaluated.sort(key=lambda r: r["weighted_delta_us"])
    shortlist = evaluated[: max(1, int(top_k_for_whole_graph))]
    return {
        "schema_version": "ako-proxy-slice-ranking-v45",
        "shortlist": shortlist,
        "all_passing": evaluated,
        "pruned": pruned,
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda p: p[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def compute_spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact Spearman rank correlation between proxy-slice and whole-graph latencies."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Need >=2 paired observations of equal length")
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def _extract_bc_op_mods(bc_path: str) -> Tuple[Any, List[str]]:
    from hbdk4.compiler import load  # type: ignore

    mod = load(bc_path)
    fn = mod.functions[0]
    ops = list(fn.op.regions[0].blocks[0].operations)
    mods: List[str] = []
    for op in ops:
        m = _MOD_LOC_RE.search(str(op.location))
        mods.append(m.group(1) if m else "")
    return mod, mods


def extract_proxy_slices_from_bc(
    bc_path: str,
    out_dir: str,
    *,
    top_families: int = 2,
    slice_blocks: int = MIN_CONTIGUOUS_PROXY_BLOCKS,
    march: str = "nash-p",
    verify_convert: bool = True,
    family_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Discover Top-K homogeneous block families and extract lossless 2-block QAT `.bc` slices."""
    hpc_scripts = os.path.expanduser("~/.claude/skills/bpu-qat-bc-hpc-opt/scripts")
    if hpc_scripts not in sys.path and os.path.isdir(hpc_scripts):
        sys.path.insert(0, hpc_scripts)
    from hbdk4.compiler import convert, load, save, statistics  # type: ignore
    from scan_and_slice_bc import method_clone  # type: ignore

    mod, op_mods = _extract_bc_op_mods(bc_path)
    families = discover_homogeneous_block_families_from_mods(
        op_mods,
        slice_blocks=slice_blocks,
    )
    if family_filter:
        allow = set(family_filter)
        families = [f for f in families if f["family_prefix"] in allow]
    selected = families[: max(1, int(top_families))]

    os.makedirs(out_dir, exist_ok=True)
    extracted: List[Dict[str, Any]] = []
    for idx, fam in enumerate(selected):
        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", fam["family_prefix"]).strip("_")[:48]
        out_bc = os.path.join(out_dir, f"proxy_{idx}_{safe_name}_{len(fam['proxy_blocks'])}blk.bc")
        sliced_mod, meta = method_clone(
            mod,
            fam["slice_begin_idx"],
            fam["slice_end_idx"],
            include_boundary_fq=True,
            io_prefix=f"p{idx}",
        )
        save(sliced_mod, out_bc)
        hbtl_ops: List[str] = []
        if verify_convert:
            reloaded = load(out_bc)
            if hasattr(reloaded, "replace_index_tensor_type"):
                reloaded.replace_index_tensor_type()
            conv_m = convert(reloaded, march)
            conv_m.functions[0].remove_io_op(op_types=["Dequantize", "Quantize", "Cast"])
            stats = statistics(conv_m, expand_fusion=False)
            hbtl_ops = [k for k in stats[0] if "hbtl" in k.lower()]
        extracted.append({
            **fam,
            "out_bc": os.path.abspath(out_bc),
            "slice_meta": meta,
            "convert_0_hbtl": len(hbtl_ops) == 0,
            "hbtl_ops": hbtl_ops,
        })

    manifest = {
        "schema_version": "ako-proxy-slice-suite-v45",
        "source_bc": os.path.abspath(bc_path),
        "total_ops": len(op_mods),
        "all_detected_families": families,
        "extracted_slices": extracted,
    }
    manifest_path = os.path.join(out_dir, "proxy_slice_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AKO v4.5 Representative 2-Block Proxy Slice Screening CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_disc = sub.add_parser("discover", help="Discover homogeneous repeated block families from a QAT .bc")
    p_disc.add_argument("--bc", required=True)
    p_disc.add_argument("--slice-blocks", type=int, default=MIN_CONTIGUOUS_PROXY_BLOCKS)
    p_disc.add_argument("--out-json", default=None)

    p_ext = sub.add_parser("extract", help="Extract Top-K contiguous >=2-block proxy QAT .bc slices")
    p_ext.add_argument("--bc", required=True)
    p_ext.add_argument("--out-dir", required=True)
    p_ext.add_argument("--top-families", type=int, default=2)
    p_ext.add_argument("--slice-blocks", type=int, default=MIN_CONTIGUOUS_PROXY_BLOCKS)
    p_ext.add_argument("--march", default="nash-p")
    p_ext.add_argument("--families", default=None, help="Comma-separated exact family_prefix allowlist")
    p_ext.add_argument("--no-verify-convert", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "discover":
        _, op_mods = _extract_bc_op_mods(args.bc)
        fams = discover_homogeneous_block_families_from_mods(op_mods, slice_blocks=args.slice_blocks)
        doc = {"bc": os.path.abspath(args.bc), "total_ops": len(op_mods), "families": fams}
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=2, ensure_ascii=False)
        print(json.dumps(doc, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "extract":
        fam_list = [s.strip() for s in args.families.split(",") if s.strip()] if args.families else None
        manifest = extract_proxy_slices_from_bc(
            args.bc,
            args.out_dir,
            top_families=args.top_families,
            slice_blocks=args.slice_blocks,
            march=args.march,
            verify_convert=not args.no_verify_convert,
            family_filter=fam_list,
        )
        for s in manifest["extracted_slices"]:
            print(
                f"[proxy-slice] {s['family_prefix']} ({s['num_blocks']} blks -> proxy {s['proxy_blocks']}, "
                f"{s['slice_span_ops']}/{manifest['total_ops']} ops, {s['op_reduction_ratio']}x smaller, "
                f"0_hbtl={s['convert_0_hbtl']}) -> {s['out_bc']}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
