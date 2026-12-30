#!/usr/bin/env python3
"""Build a single-file, zero-dependency All-in-One HTML report combining Layer-1
(whole-chip multi-core, defined-byte effective BW, dynamic-frequency dual-denominator TOPS,
and microsecond Tile windows) with Layer-2 (B30 ACU L1M/L2M occupancy & 5-way DDR Spill).

Also accepts legacy `--payload <key>=<occ.json>` CLI arguments so callers of the old
`build_occupancy_html.py` work seamlessly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(HERE, "..", "scripts"))
for _p in (HERE, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chip_specs  # noqa: E402
import mac_efficiency_waterfall  # noqa: E402
import parse_hwperf_inputs  # noqa: E402
from unified_template import HTML_TEMPLATE  # noqa: E402


def _normalize_variant(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Merge optional `l1` and `l2` payloads into a full-fidelity frontend variant record."""
    key = str(entry["key"])
    display = str(entry.get("display") or key)
    l1 = entry.get("l1")
    l2 = entry.get("l2")
    degrade_reason = entry.get("degrade_reason")

    if l1 is not None:
        spec = l1["chip_spec"]
        n_cores = int(l1["n_cores"])
        lat_us = float(l1["latency_us"])
        lat_ms = float(l1["latency_ms"])
        noise_us = float(l1.get("noise_us", 0.0))
        ddr_meas_mb = sum(l1["ddr_load_bytes"] + l1["ddr_store_bytes"]) / 1048576.0
        def_mb = (l1["defined_bytes_wholechip"] / 1048576.0) if l1.get("defined_bytes_wholechip") else None
        units = list(l1["units"])
        seg_order = list(l1["seg_order"])
        if l2 is not None and l2.get("events") and int(l1["n_cores"]) == 1:
            # Prefer fine-grained ~0.5us ACU + VPU events from L2 over coarse L1 display-merged blocks
            l2_units = list(l2.get("units", units))
            l2_seg_order = list(l2.get("seg_order", seg_order))
            for u in l2_units:
                if u not in units:
                    units.append(u)
            for s in l2_seg_order:
                if s not in seg_order:
                    seg_order.append(s)
            u_idx_map = {u: i for i, u in enumerate(units)}
            s_idx_map = {s: i for i, s in enumerate(seg_order)}
            events = [
                {
                    "core": 0,
                    "unit": u_idx_map[l2_units[ev[0]]],
                    "seg": s_idx_map[l2_seg_order[ev[1]]],
                    "start": ev[2],
                    "end": ev[3],
                    "n": ev[4],
                }
                for ev in l2["events"]
            ]
        else:
            events = list(l1["events"])
        tile_windows = list(l1.get("tile_windows", []))
        tile_anchor = l1.get("tile_anchor_unit", "TAE")
        if not tile_windows and events and n_cores == 1:
            synth_rows = [
                {
                    "c": 0,
                    "t": units[ev["unit"]],
                    "ph": seg_order[ev["seg"]],
                    "s": float(ev["start"]),
                    "e": float(ev["end"]),
                    "op": units[ev["unit"]],
                }
                for ev in events
                if 0 <= ev["unit"] < len(units) and 0 <= ev["seg"] < len(seg_order)
            ]
            tile_anchor, tile_windows = parse_hwperf_inputs._auto_select_tile_windows(synth_rows, seg_order)
            for win in tile_windows:
                wa, wb = win["window_start"], win["window_end"]
                win["events"] = [
                    {
                        "core": 0,
                        "unit": ev["unit"],
                        "seg": ev["seg"],
                        "start": round(float(ev["start"]), 3),
                        "end": round(float(ev["end"]), 3),
                        "n": ev.get("n", 1),
                        "op": units[ev["unit"]],
                    }
                    for ev in events
                    if float(ev["end"]) > wa and float(ev["start"]) < wb
                ]
        interval_wc = l1.get("interval_whole_chip")
    elif l2 is not None:
        s2 = l2["summary"]
        spec = s2.get("chip_spec") or chip_specs.resolve_chip_spec(s2.get("march", "j6p").split()[0])
        n_cores = 1
        lat_us = float(s2["latency_us"])
        lat_ms = float(s2["latency_ms"])
        noise_us = 0.0
        ddr_meas_mb = float(s2["ddr_total_mb"])
        def_mb = None
        units = list(l2["units"])
        seg_order = list(l2["seg_order"])
        events = [
            {"core": 0, "unit": ev[0], "seg": ev[1], "start": ev[2], "end": ev[3], "n": ev[4]}
            for ev in l2.get("events", [])
        ]
        tile_windows = []
        tile_anchor = "TAE"
        interval_wc = None
    else:
        raise ValueError(f"Variant {key!r} has neither l1 nor l2 payload")

    tae_den_map = spec.get("tae_denom", {})
    l2_seg_by_name = {s["seg"]: s for s in (l2.get("segments", []) if l2 else [])}

    merged_segments = []
    total_ops_whole = 0.0
    if l1 is not None:
        seen_names = set()
        for s1 in l1["segments"]:
            sname = s1["seg"]
            seen_names.add(sname)
            s2_match = l2_seg_by_name.get(sname, {})
            busy_c0 = s1["busy_total"][0] if s1["busy_total"] else 0.0
            tae_sum = sum(u.get("TAE", 0.0) for u in s1["unit_busy_total"])
            if tae_sum <= 1e-3 and s2_match.get("tae_us"):
                tae_sum = float(s2_match["tae_us"])
                if s2_match.get("busy_us"):
                    busy_c0 = float(s2_match["busy_us"])
            ops_wc = s1.get("ops_wholechip")
            if ops_wc:
                total_ops_whole += float(ops_wc)
            ops_g_val = round(float(ops_wc) / 1e9, 2) if ops_wc else s2_match.get("ops_g")
            tops_val = (
                (float(ops_wc) / (tae_sum * 1e6))
                if (ops_wc and tae_sum > 1e-3)
                else s2_match.get("tops")
            )
            dt = s1.get("tae_dtype") or "int8"
            den = tae_den_map.get(dt) or tae_den_map.get("int8") or {"cost_model_peak": 49.2, "measured_limit": 47.4}
            def_b_wc = s1.get("bytes_wholechip")
            eff_bw = (
                (float(def_b_wc) / (busy_c0 * 1e3))
                if (def_b_wc and busy_c0 > 1e-3)
                else None
            )
            merged_segments.append({
                "seg": sname,
                "seg_idx": s1["seg_idx"],
                "start": s1["start"],
                "end": s1["end"],
                "busy_us": busy_c0,
                "def_bytes_mb": round(float(def_b_wc) / 1048576.0, 2) if def_b_wc else None,
                "eff_bw_gbps": round(eff_bw, 2) if eff_bw is not None else None,
                "l1m_avg_mb": s2_match.get("l1m_avg_mb"),
                "l1m_max_mb": s2_match.get("l1m_max_mb"),
                "l1m_avg_mb_acu": s2_match.get("l1m_avg_mb_acu"),
                "l1m_max_mb_acu": s2_match.get("l1m_max_mb_acu"),
                "l1m_vpu_delta_max_mb": s2_match.get("l1m_vpu_delta_max_mb"),
                "l2m_avg_mb": s2_match.get("l2m_avg_mb"),
                "l2m_max_mb": s2_match.get("l2m_max_mb"),
                "ddr_ld_wt_mb": s2_match.get("ddr_ld_wt_mb"),
                "ddr_ld_act_mb": s2_match.get("ddr_ld_act_mb"),
                "ddr_ld_in_mb": s2_match.get("ddr_ld_in_mb"),
                "ddr_st_act_mb": s2_match.get("ddr_st_act_mb"),
                "ddr_st_out_mb": s2_match.get("ddr_st_out_mb"),
                "l2m_ld_mb": s2_match.get("l2m_ld_mb"),
                "l2m_st_mb": s2_match.get("l2m_st_mb"),
                "vpu_us": s2_match.get("vpu_us"),
                "vae_us": s2_match.get("vae_us"),
                "vpu_ops_m": s2_match.get("vpu_ops_m"),
                "vpu_gops": s2_match.get("vpu_gops"),
                "vae_ops_m": s2_match.get("vae_ops_m"),
                "vae_gops": s2_match.get("vae_gops"),
                "ops_g": ops_g_val,
                "tops": round(float(tops_val), 2) if tops_val else None,
                "util_cost_pct": round(float(tops_val) / den["cost_model_peak"] * 100.0, 1) if tops_val else None,
                "util_meas_pct": round(float(tops_val) / den["measured_limit"] * 100.0, 1) if tops_val else None,
            })
        # Include any L2-only segment that had ACU instructions without L1 detail rows
        den_default = tae_den_map.get("int8") or {"cost_model_peak": 49.2, "measured_limit": 47.4}
        for s2_seg in (l2.get("segments", []) if l2 else []):
            if s2_seg["seg"] in seen_names:
                continue
            if s2_seg["seg"] not in seg_order:
                seg_order.append(s2_seg["seg"])
            sidx = seg_order.index(s2_seg["seg"])
            tv = s2_seg.get("tops") or 0.0
            merged_segments.append({
                "seg": s2_seg["seg"],
                "seg_idx": sidx,
                "start": s2_seg["t_start"],
                "end": s2_seg["t_end"],
                "busy_us": s2_seg["busy_us"],
                "def_bytes_mb": None,
                "eff_bw_gbps": None,
                "l1m_avg_mb": s2_seg.get("l1m_avg_mb"),
                "l1m_max_mb": s2_seg.get("l1m_max_mb"),
                "l1m_avg_mb_acu": s2_seg.get("l1m_avg_mb_acu"),
                "l1m_max_mb_acu": s2_seg.get("l1m_max_mb_acu"),
                "l1m_vpu_delta_max_mb": s2_seg.get("l1m_vpu_delta_max_mb"),
                "l2m_avg_mb": s2_seg.get("l2m_avg_mb"),
                "l2m_max_mb": s2_seg.get("l2m_max_mb"),
                "ddr_ld_wt_mb": s2_seg.get("ddr_ld_wt_mb"),
                "ddr_ld_act_mb": s2_seg.get("ddr_ld_act_mb"),
                "ddr_ld_in_mb": s2_seg.get("ddr_ld_in_mb"),
                "ddr_st_act_mb": s2_seg.get("ddr_st_act_mb"),
                "ddr_st_out_mb": s2_seg.get("ddr_st_out_mb"),
                "l2m_ld_mb": s2_seg.get("l2m_ld_mb"),
                "l2m_st_mb": s2_seg.get("l2m_st_mb"),
                "vpu_us": s2_seg.get("vpu_us"),
                "vae_us": s2_seg.get("vae_us"),
                "vpu_ops_m": s2_seg.get("vpu_ops_m"),
                "vpu_gops": s2_seg.get("vpu_gops"),
                "vae_ops_m": s2_seg.get("vae_ops_m"),
                "vae_gops": s2_seg.get("vae_gops"),
                "ops_g": s2_seg.get("ops_g"),
                "tops": tv if tv > 0 else None,
                "util_cost_pct": round(tv / den_default["cost_model_peak"] * 100.0, 1) if tv > 0 else None,
                "util_meas_pct": round(tv / den_default["measured_limit"] * 100.0, 1) if tv > 0 else None,
            })
    elif l2 is not None:
        den = tae_den_map.get("int8") or {"cost_model_peak": 49.2, "measured_limit": 47.4}
        total_ops_whole = float(l2["summary"].get("total_ops_g", 0.0)) * 1e9
        for s2_seg in l2["segments"]:
            tv = s2_seg.get("tops") or 0.0
            merged_segments.append({
                "seg": s2_seg["seg"],
                "seg_idx": s2_seg["seg_idx"],
                "start": s2_seg["t_start"],
                "end": s2_seg["t_end"],
                "busy_us": s2_seg["busy_us"],
                "def_bytes_mb": None,
                "eff_bw_gbps": None,
                "l1m_avg_mb": s2_seg.get("l1m_avg_mb"),
                "l1m_max_mb": s2_seg.get("l1m_max_mb"),
                "l1m_avg_mb_acu": s2_seg.get("l1m_avg_mb_acu"),
                "l1m_max_mb_acu": s2_seg.get("l1m_max_mb_acu"),
                "l1m_vpu_delta_max_mb": s2_seg.get("l1m_vpu_delta_max_mb"),
                "l2m_avg_mb": s2_seg.get("l2m_avg_mb"),
                "l2m_max_mb": s2_seg.get("l2m_max_mb"),
                "ddr_ld_wt_mb": s2_seg.get("ddr_ld_wt_mb"),
                "ddr_ld_act_mb": s2_seg.get("ddr_ld_act_mb"),
                "ddr_ld_in_mb": s2_seg.get("ddr_ld_in_mb"),
                "ddr_st_act_mb": s2_seg.get("ddr_st_act_mb"),
                "ddr_st_out_mb": s2_seg.get("ddr_st_out_mb"),
                "l2m_ld_mb": s2_seg.get("l2m_ld_mb"),
                "l2m_st_mb": s2_seg.get("l2m_st_mb"),
                "vpu_us": s2_seg.get("vpu_us"),
                "vae_us": s2_seg.get("vae_us"),
                "vpu_ops_m": s2_seg.get("vpu_ops_m"),
                "vpu_gops": s2_seg.get("vpu_gops"),
                "vae_ops_m": s2_seg.get("vae_ops_m"),
                "vae_gops": s2_seg.get("vae_gops"),
                "ops_g": s2_seg.get("ops_g"),
                "tops": tv if tv > 0 else None,
                "util_cost_pct": round(tv / den["cost_model_peak"] * 100.0, 1) if tv > 0 else None,
                "util_meas_pct": round(tv / den["measured_limit"] * 100.0, 1) if tv > 0 else None,
            })

    bpu_ops_eff = float(l1.get("bpu_ops_effective") or 0.0) if l1 is not None else 0.0
    equiv_int8_ops = float(l1.get("equiv_int8_ops_wholechip") or 0.0) if l1 is not None else 0.0
    l2_ops_whole = float(l2["summary"].get("total_ops_g", 0.0)) * 1e9 if l2 is not None else 0.0

    if bpu_ops_eff > 0:
        eff_ops_denom = bpu_ops_eff
    elif l2_ops_whole > 0:
        # Use compiler-reported `origin ops` sum from perf.json so multi-variant A/B comparisons
        # share an identical op-count denominator regardless of HpcContext fusion wrappers in .bc.
        eff_ops_denom = l2_ops_whole
    else:
        eff_ops_denom = total_ops_whole

    whole_tops_a = round(eff_ops_denom / (lat_us * 1e6), 2) if (eff_ops_denom > 0 and lat_us > 0) else None
    equiv_int8_tops = round(equiv_int8_ops / (lat_us * 1e6), 2) if (equiv_int8_ops > 0 and lat_us > 0) else None

    mac_wf = entry.get("mac_waterfall")
    wf_ideal = float(((mac_wf or {}).get("whole_chip") or {}).get("ideal_mac_us") or 0.0)
    if mac_wf is None or (wf_ideal <= 0.0 and (eff_ops_denom > 0 or total_ops_whole > 0)):
        l1_for_wf = l1 if l1 is not None else {
            "chip_spec": spec,
            "n_cores": n_cores,
            "latency_us": lat_us,
            "units": units,
            "segments": [],
            "events": [],
        }
        mac_wf = mac_efficiency_waterfall.analyze_mac_waterfall(l1_for_wf, l2)

    l2_curves_out = dict(l2["curves"]) if (l2 is not None and l2.get("curves")) else None
    if (
        l2 is not None
        and l2_curves_out is not None
        and eff_ops_denom > 0
        and l2_curves_out.get("util_tae")
        and not any(float(x or 0.0) > 0.0 for x in (l2_curves_out.get("tops") or []))
    ):
        tae_busy_s2 = float(((l2["summary"].get("unit_busy_us") or {}).get("TAE")) or 0.0)
        if tae_busy_s2 > 1e-3:
            active_tops = eff_ops_denom / (tae_busy_s2 * 1e6)
            l2_curves_out["tops"] = [
                round(float(u or 0.0) * active_tops, 2) for u in l2_curves_out["util_tae"]
            ]

    return {
        "key": key,
        "display": display,
        "chip_spec": spec,
        "n_cores": n_cores,
        "latency_us": lat_us,
        "latency_ms": lat_ms,
        "noise_us": noise_us,
        "t_start": 0.0,
        "t_end": lat_us,
        "has_defined_bytes": bool(def_mb is not None),
        "defined_bytes_mb": round(def_mb, 3) if def_mb is not None else None,
        "ddr_measured_total_mb": round(ddr_meas_mb, 3),
        "whole_tops_a": whole_tops_a,
        "equiv_int8_tops": equiv_int8_tops,
        "mac_waterfall": mac_wf,
        "has_l2": bool(l2 is not None),
        "degrade_reason": degrade_reason,
        "l2_summary": l2["summary"] if l2 else None,
        "l2_selfcheck": l2.get("selfcheck") if l2 else None,
        "l2_vpu_breakdown": l2.get("vpu_breakdown") if l2 else None,
        "l2_reuse_audit": l2.get("l2m_reuse_audit") if l2 else None,
        "l2_whatif": l2.get("l2m_whatif") if l2 else None,
        "l2_bin_us": l2["bin_us"] if l2 else None,
        "l2_n_bins": l2["n_bins"] if l2 else None,
        "l2_curves": l2_curves_out,
        "units": units,
        "seg_order": seg_order,
        "segments": merged_segments,
        "events": events,
        "interval_whole_chip": interval_wc,
        "tile_anchor_unit": tile_anchor,
        "tile_windows": tile_windows,
    }


def generate_all_in_one_html(
    *,
    variants: List[Dict[str, Any]],
    title: str,
    out_path: str,
) -> str:
    if not variants:
        raise ValueError("At least one variant is required to build All-in-One HTML")
    normalized = [_normalize_variant(v) for v in variants]
    if len(normalized) > 1:
        canonical_segs: List[str] = []
        for vr in normalized:
            for s in vr.get("seg_order", []):
                if s != "other" and s not in canonical_segs:
                    canonical_segs.append(s)
        canonical_segs.append("other")
        new_idx_of = {s: i for i, s in enumerate(canonical_segs)}
        for vr in normalized:
            old_order = list(vr.get("seg_order", []))
            remap = {oi: new_idx_of[s] for oi, s in enumerate(old_order) if s in new_idx_of}
            vr["seg_order"] = list(canonical_segs)
            for srow in vr.get("segments", []):
                srow["seg_idx"] = new_idx_of.get(srow["seg"], len(canonical_segs) - 1)
            for ev in vr.get("events", []):
                ev["seg"] = remap.get(ev["seg"], len(canonical_segs) - 1)
            for tw in vr.get("tile_windows", []):
                for ev in tw.get("events", []):
                    ev["seg"] = remap.get(ev["seg"], len(canonical_segs) - 1)
    import re as _re

    report_obj = {"title": title, "variants": normalized}
    raw_json = json.dumps(report_obj, separators=(",", ":"), ensure_ascii=False)
    # HWPERF-02: Escape `</`, `<!--`, and `<script` inside inline <script> JSON payload
    safe_json = (
        _re.sub(r"(?i)<(/?script|!--)", lambda m: "<\\" + m.group(1), raw_json)
        .replace("</", "<\\/")
    )
    safe_title = (
        title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
    # Single-pass placeholder substitution prevents `--title` containing `__REPORT_JSON__` from expanding JSON in `<title>`
    _repl = {"__PAGE_TITLE__": safe_title, "__REPORT_JSON__": safe_json}
    html_str = _re.sub(
        r"__PAGE_TITLE__|__REPORT_JSON__",
        lambda m: _repl[m.group(0)],
        HTML_TEMPLATE,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html_str)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build single-file All-in-One BPU HWPERF Analyzer HTML")
    ap.add_argument("--title", required=True)
    ap.add_argument("--variant", action="append", default=[],
                    help="Unified variant spec: key=l1.json[,l2.json] or key=unified_bundle.json")
    ap.add_argument("--payload", action="append", default=[],
                    help="Legacy L2-only compatibility: key=occ_payload.json")
    ap.add_argument("--display", action="append", default=[], help="Display label: key=Human Title")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-png", default=None, help="Optional Playwright smoke check & screenshot path")
    args = ap.parse_args()

    disp_map: Dict[str, str] = {}
    for item in args.display:
        if "=" in item:
            k, v = item.split("=", 1)
            disp_map[k.strip()] = v.strip()

    def _load_json(p: str) -> Any:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    variants_in: List[Dict[str, Any]] = []
    for item in args.variant:
        k, rhs = item.split("=", 1)
        k = k.strip()
        parts = [p.strip() for p in rhs.split(",") if p.strip()]
        if len(parts) == 1:
            doc = _load_json(parts[0])
            if "l1" in doc or "l2" in doc:
                variants_in.append({
                    "key": k,
                    "display": disp_map.get(k, doc.get("display", k)),
                    "l1": doc.get("l1"),
                    "l2": doc.get("l2"),
                    "mac_waterfall": doc.get("mac_waterfall"),
                    "degrade_reason": doc.get("degrade_reason"),
                })
            elif "curves" in doc and "summary" in doc:
                variants_in.append({"key": k, "display": disp_map.get(k, k), "l1": None, "l2": doc})
            else:
                variants_in.append({"key": k, "display": disp_map.get(k, k), "l1": doc, "l2": None})
        else:
            l1_doc = _load_json(parts[0])
            l2_doc = _load_json(parts[1])
            variants_in.append({"key": k, "display": disp_map.get(k, k), "l1": l1_doc, "l2": l2_doc})

    for item in args.payload:
        k, path = item.split("=", 1)
        k = k.strip()
        l2_doc = _load_json(path.strip())
        variants_in.append({"key": k, "display": disp_map.get(k, k), "l1": None, "l2": l2_doc})

    out = generate_all_in_one_html(variants=variants_in, title=args.title, out_path=args.out)
    print(f"Wrote All-in-One HTML: {out} ({os.path.getsize(out)/1024:.1f} KB)")

    if args.verify_png:
        from verify_html import verify_single_html  # noqa: E402
        verify_single_html(out, screenshot_path=args.verify_png)


if __name__ == "__main__":
    main()
