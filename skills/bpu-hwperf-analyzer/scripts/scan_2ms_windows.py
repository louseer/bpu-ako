#!/usr/bin/env python3
"""Read-only 2ms HWPERF timeline window & 0-TOPS cliff scanner (`scan_2ms_windows.py`).

Evaluates 7-unit BPU timelines (either `debug=True` `decoded.json` or `debug=False`
`occ.json` 1:1 ACU instruction events + optional `mac_efficiency_waterfall` summary)
in fixed `--window-us` (default `2000 us`) windows against three triage criteria:

  - C1 (`C1_low_tae_duty`):        `tae_duty < 0.60`
  - C2 (`C2_low_tae_active_util`): `tae_busy_us > 10.0` and `tae_active_util < 0.50`
  - C3 (`C3_no_unit_saturated`):   `max_unit_duty <= 0.90` (`> 0.90` is exempt)

Also clusters attributed module paths matching `<prefix>.<idx>` (`K >= 2` repeating
blocks with `> 50%` window share) into canonical `repeating_families` and
`allow_mod_prefixes` for downstream Pre-Convert or Post-Fold optimization.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import chip_specs  # noqa: E402
import phase_classifier as pc  # noqa: E402

SCHEMA_VERSION = "ako-2ms-window-scan-v1"

DEFAULT_WINDOW_US = 2000.0
MIN_TAIL_WINDOW_US = 200.0
LOW_TAE_DUTY_THRESHOLD = 0.60
TAE_ACTIVE_MIN_BUSY_US = 10.0
LOW_TAE_ACTIVE_UTIL_THRESHOLD = 0.50
SATURATION_DUTY_THRESHOLD = 0.90
ZERO_TOPS_CLIFF_MIN_US = 200.0
DOMINANT_FAMILY_SHARE_THRESHOLD = 0.50
MIN_REPEATING_FAMILY_BLOCKS = 2
DEFAULT_FREQ_GHZ = 1.5
INT8_TOPS_PER_GHZ = float(chip_specs.INT8_TOPS_PER_GHZ)

CANONICAL_UNITS = ("TAE", "VAE", "VPU", "AAE", "LOAD", "STORE", "TRANS")
_UNIT_ALIAS: Dict[str, str] = {
    "TAE": "TAE",
    "VAE": "VAE",
    "VPU": "VPU",
    "AAE": "AAE",
    "LDDR": "LOAD",
    "LL2M": "LOAD",
    "LOAD": "LOAD",
    "STORE": "STORE",
    "TRANS": "TRANS",
}
_REPEAT_MOD_RE = re.compile(r"^(.+?)\.(\d+)(?:\.(.+))?$")


def merge_intervals(intervals: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping `(start_us, end_us)` intervals without mutating input."""
    valid = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    if not valid:
        return []
    merged: List[Tuple[float, float]] = [valid[0]]
    for start, end in valid[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def union_duration_us(intervals: Iterable[Tuple[float, float]]) -> float:
    return sum(e - s for s, e in merge_intervals(intervals))


def clip_intervals(
    intervals: Sequence[Tuple[float, float]],
    win_start: float,
    win_end: float,
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for s, e in intervals:
        cs = max(s, win_start)
        ce = min(e, win_end)
        if ce > cs:
            out.append((cs, ce))
    return out


def build_window_grid(
    span_us: float,
    window_us: float = DEFAULT_WINDOW_US,
    min_tail_us: float = MIN_TAIL_WINDOW_US,
) -> List[Tuple[float, float]]:
    if span_us <= 0.0:
        return []
    if window_us <= 0.0:
        raise ValueError(f"window_us must be positive, got {window_us}")
    bounds: List[Tuple[float, float]] = []
    cur = 0.0
    while cur < span_us - 1e-6:
        nxt = min(span_us, cur + window_us)
        bounds.append((cur, nxt))
        cur = nxt
    if len(bounds) >= 2 and (bounds[-1][1] - bounds[-1][0]) < min_tail_us:
        bounds[-2] = (bounds[-2][0], bounds[-1][1])
        bounds.pop()
    return bounds


def _normalize_unit(raw_unit: str) -> Optional[str]:
    u = str(raw_unit or "").strip().upper()
    for prefix, canon in _UNIT_ALIAS.items():
        if u == prefix or u.startswith(prefix):
            return canon
    return None


def _extract_mod_name(ev: Mapping[str, Any]) -> str:
    direct = str(ev.get("mod") or ev.get("module") or ev.get("module_name") or "").strip()
    if direct:
        if direct.startswith("Mod="):
            direct = direct[4:]
        return direct[6:] if direct.startswith("layer.") else direct
    locs = ev.get("source_layer_names") or ev.get("loc") or ""
    if isinstance(locs, list):
        locs = " | ".join(str(x) for x in locs)
    parsed = pc.parse_source_loc(str(locs))
    return parsed["mod"]


def _extract_events_with_source(
    decoded_doc: Optional[Mapping[str, Any]] = None,
    occ_doc: Optional[Mapping[str, Any]] = None,
    freq_ghz: float = DEFAULT_FREQ_GHZ,
) -> Tuple[List[Dict[str, Any]], str]:
    raw_list: Sequence[Mapping[str, Any]] = ()
    source = "none"
    if decoded_doc and isinstance(decoded_doc.get("details"), list) and decoded_doc["details"]:
        first = decoded_doc["details"][0]
        if isinstance(first, list) and first:
            raw_list = first
            source = "decoded_details"
        elif isinstance(first, Mapping):
            raw_list = decoded_doc["details"]
            source = "decoded_details"
    if not raw_list and occ_doc:
        if isinstance(occ_doc.get("events"), list) and occ_doc["events"]:
            source = "acu_occ_fallback"
            occ_units = list(occ_doc.get("units") or [])
            occ_segs = list(occ_doc.get("segments") or [])
            seg_names = {
                int(s.get("seg_idx", idx)): str(s.get("seg") or "")
                for idx, s in enumerate(occ_segs)
                if isinstance(s, Mapping)
            }
            decoded_occ: List[Mapping[str, Any]] = []
            for item in occ_doc["events"]:
                if isinstance(item, Mapping):
                    decoded_occ.append(item)
                elif isinstance(item, (list, tuple)) and len(item) >= 4:
                    u_idx, s_idx = int(item[0]), int(item[1])
                    u_name = str(occ_units[u_idx]) if 0 <= u_idx < len(occ_units) else ""
                    s_label = seg_names.get(s_idx, "")
                    if s_label.startswith("all ("):
                        s_label = ""
                    decoded_occ.append({
                        "unit": u_name,
                        "start_us": float(item[2]),
                        "end_us": float(item[3]),
                        "mod": s_label,
                        "ops": 0.0,
                    })
            raw_list = decoded_occ
        elif isinstance(occ_doc.get("hw_unit_intervals"), list) and occ_doc["hw_unit_intervals"]:
            source = "acu_occ_fallback"
            phases = list(occ_doc.get("phase_windows") or occ_doc.get("phase_Windows") or [])
            synth: List[Dict[str, Any]] = []
            for iv in occ_doc["hw_unit_intervals"]:
                if not isinstance(iv, Mapping):
                    continue
                s_u = float(iv.get("s", iv.get("start_us", 0.0)) or 0.0)
                e_u = float(iv.get("e", iv.get("end_us", 0.0)) or 0.0)
                mid = 0.5 * (s_u + e_u)
                mod_hit = ""
                for pw in phases:
                    if isinstance(pw, Mapping) and float(pw.get("s", 0.0)) <= mid <= float(pw.get("e", 0.0)):
                        mod_hit = str(pw.get("phase") or pw.get("mod") or "")
                        break
                synth.append({"unit": iv.get("unit"), "start_us": s_u, "end_us": e_u, "mod": mod_hit, "ops": 0.0})
            raw_list = synth

    cycles_per_us = max(freq_ghz, 0.1) * 1000.0
    events: List[Dict[str, Any]] = []
    for ev in raw_list:
        if not isinstance(ev, Mapping):
            continue
        unit = _normalize_unit(
            str(ev.get("inst_type") or ev.get("engine") or ev.get("unit") or ev.get("type") or "")
        )
        if unit is None:
            continue
        if "start_time (us)" in ev or "start_time" in ev:
            raw_st = ev.get("start_time (us)", ev.get("start_time"))
            if raw_st is None:
                continue
            start = float(raw_st)
            raw_wt = ev.get("working_time (us)", ev.get("working_time"))
            raw_et = ev.get("end_time (us)", ev.get("end_time"))
            if raw_wt is not None:
                end = start + float(raw_wt)
            elif raw_et is not None:
                end = float(raw_et)
            else:
                continue
        elif "start_us" in ev or "begin_us" in ev or "ts" in ev:
            start = float(ev.get("start_us", ev.get("begin_us", ev.get("ts", 0.0))) or 0.0)
            if "end_us" in ev and ev["end_us"] is not None:
                end = float(ev["end_us"])
            else:
                dur = float(ev.get("dur_us", ev.get("duration_us", ev.get("dur", 0.0))) or 0.0)
                end = start + dur
        elif "begin_ts" in ev and "end_ts" in ev:
            start = float(ev["begin_ts"]) / cycles_per_us
            end = float(ev["end_ts"]) / cycles_per_us
        else:
            continue
        if end <= start:
            continue
        ops = float(ev.get("ops", ev.get("macs", ev.get("workload", 0.0))) or 0.0)
        events.append({
            "unit": unit,
            "start_us": start,
            "end_us": end,
            "mod": _extract_mod_name(ev),
            "ops": ops,
        })
    return events, (source if events else "none")


def extract_normalized_events(
    decoded_doc: Optional[Mapping[str, Any]] = None,
    occ_doc: Optional[Mapping[str, Any]] = None,
    freq_ghz: float = DEFAULT_FREQ_GHZ,
) -> List[Dict[str, Any]]:
    """Extract normalized `{unit, start_us, end_us, mod, ops}` events with `occ.json` fallback."""
    events, _ = _extract_events_with_source(decoded_doc=decoded_doc, occ_doc=occ_doc, freq_ghz=freq_ghz)
    return events


def _compute_single_window(
    idx: int,
    w_start: float,
    w_end: float,
    by_unit: Mapping[str, Sequence[Tuple[float, float]]],
    events: Sequence[Mapping[str, Any]],
    peak_tops: float,
) -> Dict[str, Any]:
    dur = max(w_end - w_start, 1e-9)
    unit_busy: Dict[str, float] = {}
    unit_duty: Dict[str, float] = {}
    for u in CANONICAL_UNITS:
        clipped = clip_intervals(by_unit.get(u, ()), w_start, w_end)
        busy = union_duration_us(clipped)
        unit_busy[u] = round(busy, 3)
        unit_duty[u] = round(busy / dur, 4)

    tae_busy = unit_busy["TAE"]
    tae_duty = unit_duty["TAE"]
    max_unit = max(CANONICAL_UNITS, key=lambda u: unit_duty[u])
    max_duty = unit_duty[max_unit]

    win_ops = 0.0
    mod_busy: Dict[str, float] = defaultdict(float)
    for ev in events:
        ov_s = max(float(ev["start_us"]), w_start)
        ov_e = min(float(ev["end_us"]), w_end)
        if ov_e <= ov_s:
            continue
        frac = (ov_e - ov_s) / max(float(ev["end_us"]) - float(ev["start_us"]), 1e-9)
        if ev["unit"] == "TAE":
            win_ops += float(ev["ops"]) * frac
        if ev["mod"]:
            mod_busy[str(ev["mod"])] += (ov_e - ov_s)

    active_util: Optional[float] = None
    if tae_busy > TAE_ACTIVE_MIN_BUSY_US and win_ops > 0.0 and peak_tops > 0.0:
        eff_tops = (win_ops / (tae_busy * 1e-6)) / 1e12
        active_util = round(min(eff_tops / peak_tops, 1.0), 4)

    saturated = max_duty > SATURATION_DUTY_THRESHOLD
    rules: List[str] = []
    if not saturated:
        if tae_duty < LOW_TAE_DUTY_THRESHOLD:
            rules.append("C1_low_tae_duty")
        if active_util is not None and active_util < LOW_TAE_ACTIVE_UTIL_THRESHOLD:
            rules.append("C2_low_tae_active_util")
        if rules:
            rules.append("C3_no_unit_saturated")

    non_tae = sorted(
        ((u, unit_busy[u]) for u in CANONICAL_UNITS if u != "TAE" and unit_busy[u] > 0.0),
        key=lambda x: x[1],
        reverse=True,
    )
    dom_mods = sorted(mod_busy.items(), key=lambda x: x[1], reverse=True)[:5]
    return {
        "window_idx": idx,
        "start_us": round(w_start, 2),
        "end_us": round(w_end, 2),
        "duration_us": round(dur, 2),
        "tae_busy_us": tae_busy,
        "tae_duty": tae_duty,
        "tae_active_util": active_util,
        "max_unit": max_unit,
        "max_unit_duty": max_duty,
        "saturated_exempt": saturated,
        "flagged": len(rules) > 0,
        "triggered_rules": rules,
        "unit_busy_us": unit_busy,
        "top_non_tae_units": [{"unit": u, "busy_us": b} for u, b in non_tae[:3]],
        "dominant_modules": [{"mod": m, "attr_us": round(v, 2)} for m, v in dom_mods],
    }


def _find_zero_tops_cliffs(
    span_us: float,
    tae_merged: Sequence[Tuple[float, float]],
    by_unit: Mapping[str, Sequence[Tuple[float, float]]],
    min_cliff_us: float = ZERO_TOPS_CLIFF_MIN_US,
) -> List[Dict[str, Any]]:
    cliffs: List[Dict[str, Any]] = []
    prev_end = 0.0
    boundaries = list(tae_merged) + [(span_us, span_us)]
    for s, e in boundaries:
        gap = s - prev_end
        if gap >= min_cliff_us:
            active = {
                u: round(union_duration_us(clip_intervals(by_unit.get(u, ()), prev_end, s)), 2)
                for u in CANONICAL_UNITS
                if u != "TAE"
            }
            cliffs.append({
                "start_us": round(prev_end, 2),
                "end_us": round(s, 2),
                "duration_us": round(gap, 2),
                "active_units_us": {k: v for k, v in active.items() if v > 0.0},
            })
        prev_end = max(prev_end, e)
    return cliffs


def _cluster_repeating_families(
    flagged_windows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    fam_blocks: Dict[str, set[int]] = defaultdict(set)
    fam_us: Dict[str, float] = defaultdict(float)
    standalone_prefixes: List[str] = []

    for win in flagged_windows:
        mods = win.get("dominant_modules") or []
        total_attr = sum(float(m["attr_us"]) for m in mods) or 1.0
        for m in mods:
            mod_str = str(m["mod"])
            share = float(m["attr_us"]) / total_attr
            match = _REPEAT_MOD_RE.match(mod_str)
            if match:
                prefix, idx_s = match.group(1), int(match.group(2))
                fam_blocks[prefix].add(idx_s)
                fam_us[prefix] += float(m["attr_us"])
            elif share >= DOMINANT_FAMILY_SHARE_THRESHOLD:
                parts = mod_str.split(".")
                cand_p = ".".join(parts[:4]) if len(parts) >= 4 else mod_str
                if cand_p and cand_p not in standalone_prefixes:
                    standalone_prefixes.append(cand_p)

    families: List[Dict[str, Any]] = []
    allow_prefixes: List[str] = []
    for prefix, indices in sorted(fam_blocks.items(), key=lambda kv: fam_us[kv[0]], reverse=True):
        if len(indices) >= MIN_REPEATING_FAMILY_BLOCKS:
            ordered = sorted(indices)
            rep_pair = ordered[:2]
            families.append({
                "family_prefix": prefix,
                "block_indices": ordered,
                "block_count": len(ordered),
                "representative_2block": [f"{prefix}.{i}" for i in rep_pair],
                "attributed_us": round(fam_us[prefix], 2),
            })
            allow_prefixes.append(prefix)
        elif fam_us[prefix] > 0.0 and prefix not in standalone_prefixes:
            standalone_prefixes.append(prefix)

    for sp in standalone_prefixes:
        if sp not in allow_prefixes:
            allow_prefixes.append(sp)
    return families, allow_prefixes


def _resolve_scan_chip_spec(
    chip: Optional[str],
    decoded_doc: Optional[Mapping[str, Any]],
    occ_doc: Optional[Mapping[str, Any]],
    freq_ghz: float,
) -> Dict[str, Any]:
    """Resolve chip spec (incl. chip-accurate `int8_tops_per_ghz`, e.g. 24.576 on J6M — HWPERF-06)."""
    candidates: List[str] = []
    if chip:
        candidates.append(str(chip))
    if occ_doc and isinstance(occ_doc.get("summary"), Mapping):
        occ_sum = occ_doc["summary"]
        cs = occ_sum.get("chip_spec")
        if isinstance(cs, Mapping) and cs.get("chip_key"):
            candidates.append(str(cs["chip_key"]))
        if occ_sum.get("march"):
            candidates.append(str(occ_sum["march"]).split()[0])
    if decoded_doc and isinstance(decoded_doc.get("summary"), Mapping):
        dec_sum = decoded_doc["summary"]
        mi = dec_sum.get("model info") or dec_sum.get("model_info")
        if isinstance(mi, Mapping):
            bm = mi.get("BPU march") or mi.get("bpu_march") or mi.get("march")
            if bm:
                candidates.append(str(bm))
    for cand in candidates:
        try:
            return chip_specs.resolve_chip_spec(cand, freq_ghz=freq_ghz)
        except ValueError:
            continue
    return chip_specs.resolve_chip_spec("j6p", freq_ghz=freq_ghz)


def scan_timeline_windows(
    *,
    decoded_doc: Optional[Mapping[str, Any]] = None,
    occ_doc: Optional[Mapping[str, Any]] = None,
    window_us: float = DEFAULT_WINDOW_US,
    freq_ghz: float = DEFAULT_FREQ_GHZ,
    chip: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan a BPU timeline into fixed windows, 0-TOPS cliffs, and module families."""
    spec = _resolve_scan_chip_spec(chip, decoded_doc, occ_doc, freq_ghz)
    eff_tops_per_ghz = float(spec.get("int8_tops_per_ghz") or INT8_TOPS_PER_GHZ)
    peak_tops = max(freq_ghz, 0.1) * eff_tops_per_ghz

    events, timeline_source = _extract_events_with_source(
        decoded_doc=decoded_doc, occ_doc=occ_doc, freq_ghz=freq_ghz
    )
    if not events:
        return {
            "schema_version": SCHEMA_VERSION,
            "timeline_source": "none",
            "chip_key": spec.get("chip_key", "j6p"),
            "peak_tops": round(peak_tops, 4),
            "span_us": 0.0,
            "window_us": window_us,
            "windows": [],
            "flagged_window_count": 0,
            "zero_tops_cliffs": [],
            "repeating_families": [],
            "allow_mod_prefixes": [],
        }

    min_t = min(float(e["start_us"]) for e in events)
    norm_events = [
        {**e, "start_us": float(e["start_us"]) - min_t, "end_us": float(e["end_us"]) - min_t}
        for e in events
    ]
    explicit_span = 0.0
    if decoded_doc and isinstance(decoded_doc.get("summary"), Mapping):
        dec_sum = decoded_doc["summary"]
        explicit_span = max(explicit_span, float(dec_sum.get("total_latency_us") or 0.0))
        perf_sub = dec_sum.get("performance")
        if isinstance(perf_sub, Mapping):
            explicit_span = max(
                explicit_span,
                float(perf_sub.get("latency (us)") or perf_sub.get("latency_us") or 0.0),
            )
    if occ_doc:
        explicit_span = max(explicit_span, float(occ_doc.get("total_span_us") or 0.0))
        if isinstance(occ_doc.get("summary"), Mapping):
            explicit_span = max(explicit_span, float(occ_doc["summary"].get("latency_us") or 0.0))
    span_us = max([*(float(e["end_us"]) for e in norm_events), explicit_span])
    by_unit_raw: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for e in norm_events:
        by_unit_raw[str(e["unit"])].append((float(e["start_us"]), float(e["end_us"])))
    by_unit = {u: merge_intervals(iv) for u, iv in by_unit_raw.items()}

    grid = build_window_grid(span_us, window_us=window_us)
    windows = [
        _compute_single_window(i, ws, we, by_unit, norm_events, peak_tops)
        for i, (ws, we) in enumerate(grid)
    ]
    flagged = [w for w in windows if w["flagged"]]
    cliffs = _find_zero_tops_cliffs(span_us, by_unit.get("TAE", ()), by_unit)
    families, allow_prefixes = _cluster_repeating_families(flagged)

    return {
        "schema_version": SCHEMA_VERSION,
        "timeline_source": timeline_source,
        "chip_key": spec.get("chip_key", "j6p"),
        "int8_tops_per_ghz": eff_tops_per_ghz,
        "peak_tops": round(peak_tops, 4),
        "span_us": round(span_us, 2),
        "window_us": float(window_us),
        "freq_ghz": float(freq_ghz),
        "windows": windows,
        "flagged_window_count": len(flagged),
        "zero_tops_cliffs": cliffs,
        "repeating_families": families,
        "allow_mod_prefixes": allow_prefixes,
    }


def _read_optional_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input JSON file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Scan 2ms BPU HWPERF windows and 0-TOPS cliffs")
    ap.add_argument("--decoded-json", default=None, help="Decoded hwperf JSON (`details[0]`)")
    ap.add_argument("--occ-json", default=None, help="ACU disassembly occupancy JSON (`events`)")
    ap.add_argument("--window-us", type=float, default=DEFAULT_WINDOW_US)
    ap.add_argument("--freq-ghz", type=float, default=DEFAULT_FREQ_GHZ)
    ap.add_argument("--chip", default=None, help="Target BPU chip/march (j6p/j6h/j6m/s6p; auto-inferred when omitted)")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    if not args.decoded_json and not args.occ_json:
        raise ValueError("At least one of --decoded-json or --occ-json is required")

    report = scan_timeline_windows(
        decoded_doc=_read_optional_json(args.decoded_json),
        occ_doc=_read_optional_json(args.occ_json),
        window_us=args.window_us,
        freq_ghz=args.freq_ghz,
        chip=args.chip,
    )
    out_txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(out_txt + "\n")
    else:
        print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
