#!/usr/bin/env python3
"""Hotspot-Guided Subgraph Slice Search + Incremental Whole-Graph Verification (`hotspot_slice_loop.py`).

Implements AKO v3.5r2 Phase 3A with hard R-11 & R-06 safeguards:
  1. Ranks Top-K low-MAC / high-spill subgraphs from `mac_waterfall_<label>.json`.
  2. Automatically skips any prefix listed in `mac_shaped_prefixes` (`R-06` non-spatial token guard).
  3. Searches local slice `(layout, tiling, memory)` candidates rapidly (~10-20s/slice).
  4. **R-11 Incremental Single-Region Whole-Graph Verification**:
     Never batch-merges multiple slice winners blindly (`neg-a4242bf776d9`). Each slice winner is
     merged ONE AT A TIME into the whole-graph recipe and verified via warm-cache compile + board
     evaluation (`net_gain_us > 2 * noise_us` and `diff_bytes == 0`); boundary-TRANS losers are
     rolled back immediately so whole-graph latency stays strictly monotonic.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

CANDIDATE_SLICE_CONFIGS: Tuple[Dict[str, Any], ...] = (
    {"layout": "Ls16WxC", "memory": "Adaptive", "tiling": None},
    {"layout": "Ls16WxC", "memory": "L1M", "tiling": [[1, 1]]},
    {"layout": "LsAny", "memory": "Adaptive", "tiling": None},
)

WHOLE_GRAPH_NOISE_GATE_MULT = 2.0


def _overlaps_shaped_prefix(mod_prefix: str, shaped_prefixes: Sequence[str]) -> bool:
    mp = str(mod_prefix).strip()
    for sp in shaped_prefixes:
        s = str(sp).strip()
        if s and (mp == s or mp.startswith(s + ".") or s.startswith(mp + ".")):
            return True
    return False


def run_hotspot_slice_loop(
    *,
    hotspots: Sequence[Mapping[str, Any]],
    base_whole_graph_us: float,
    base_noise_us: float,
    slice_eval_fn: Callable[[str, Dict[str, Any]], float],
    whole_graph_eval_fn: Callable[[List[Dict[str, Any]]], Dict[str, Any]],
    shaped_prefixes: Sequence[str] = (),
    top_k: int = 5,
    existing_regions: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run local slice search + incremental one-at-a-time whole-graph board verification (R-11)."""
    accepted: List[Dict[str, Any]] = [dict(r) for r in (existing_regions or ())]
    rolled_back: List[str] = []
    skipped_shaped: List[str] = []
    history: List[Dict[str, Any]] = []
    running_us = float(base_whole_graph_us)
    running_noise = max(1.0, float(base_noise_us))

    ranked = sorted(hotspots, key=lambda h: float(h.get("loss_us") or 0.0), reverse=True)[: max(1, int(top_k))]

    for idx, hs in enumerate(ranked, start=1):
        mod_prefix = str(hs.get("mod_prefix") or hs.get("seg") or "").strip()
        if not mod_prefix or mod_prefix == "other":
            continue
        if _overlaps_shaped_prefix(mod_prefix, shaped_prefixes):
            skipped_shaped.append(mod_prefix)
            continue

        # 1. Rapid local slice search
        slice_scores = [(float(slice_eval_fn(mod_prefix, cfg)), cfg) for cfg in CANDIDATE_SLICE_CONFIGS]
        slice_scores.sort(key=lambda pair: pair[0])
        best_slice_us, best_cfg = slice_scores[0]

        cand_region = {
            "name": f"hotspot_r{idx}_{mod_prefix.replace('.', '_')[:32]}",
            "mod_prefixes": [mod_prefix],
            "layout": best_cfg["layout"],
            "memory": best_cfg["memory"],
            "tiling": best_cfg["tiling"],
            "nhwc": True,
        }

        # 2. Incremental single-region whole-graph verification (R-11)
        trial_regions = copy.deepcopy(accepted) + [cand_region]
        wg_res = whole_graph_eval_fn(trial_regions)
        cand_wg_us = float(wg_res["median_us"])
        cand_noise = max(running_noise, float(wg_res.get("noise_us") or running_noise))
        raw_diff = wg_res.get("diff_bytes")
        diff_bytes: Optional[int] = int(raw_diff) if raw_diff is not None else None
        net_gain_us = running_us - cand_wg_us
        gate_us = WHOLE_GRAPH_NOISE_GATE_MULT * cand_noise

        keep = (diff_bytes is not None) and (diff_bytes == 0) and (net_gain_us > gate_us)
        if keep:
            accepted.append(cand_region)
            running_us = cand_wg_us
            running_noise = cand_noise
        else:
            rolled_back.append(mod_prefix)

        history.append({
            "mod_prefix": mod_prefix,
            "best_slice_us": round(best_slice_us, 3),
            "selected_cfg": best_cfg,
            "whole_graph_us": round(cand_wg_us, 3),
            "net_gain_us": round(net_gain_us, 3),
            "threshold_us": round(gate_us, 3),
            "diff_bytes": diff_bytes,
            "kept": keep,
        })

    return {
        "schema_version": "ako-hotspot-slice-loop-v1",
        "base_whole_graph_us": float(base_whole_graph_us),
        "final_whole_graph_us": round(running_us, 3),
        "total_net_gain_us": round(float(base_whole_graph_us) - running_us, 3),
        "accepted_regions": accepted,
        "rolled_back_regions": rolled_back,
        "skipped_shaped_prefixes": skipped_shaped,
        "history": history,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AKO v3.5r2 Hotspot Slice Search & Incremental Whole-Graph Verifier")
    ap.add_argument("--mac-waterfall", required=True, help="Path to mac_waterfall_<label>.json")
    ap.add_argument("--out-json", required=True, help="Output summary JSON path")
    ap.add_argument("--mac-shaped-prefixes", default=None, help="Optional state/mac_shaped_prefixes.json")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args(argv)

    with open(args.mac_waterfall, encoding="utf-8") as fh:
        wf = json.load(fh)
    shaped: List[str] = []
    if args.mac_shaped_prefixes and os.path.isfile(args.mac_shaped_prefixes):
        with open(args.mac_shaped_prefixes, encoding="utf-8") as sfh:
            shaped = list((json.load(sfh) or {}).get("prefixes") or [])

    # Plan-only dry-run emission when invoked standalone without live board callbacks
    hotspots = wf.get("top_hotspots") or []
    planned = [
        h for h in hotspots[: args.top_k]
        if not _overlaps_shaped_prefix(str(h.get("mod_prefix") or ""), shaped)
    ]
    out = {
        "schema_version": "ako-hotspot-slice-plan-v1",
        "source_waterfall": os.path.abspath(args.mac_waterfall),
        "shaped_prefixes_exempted": shaped,
        "planned_hotspots": planned,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"[hotspot-slice-loop] Planned {len(planned)} hotspot slice(s) -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
