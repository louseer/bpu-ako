#!/usr/bin/env python3
"""Summarize decoded hbdk4-perf hwperf JSON (one file per run) into a compact profiling text.

Reads the five decoded JSON files of one bench call, picks the median-latency run by node end
(max start+working across cores, the same rule as bpu-offchip-perf/scripts/parse_hwperf_inputs.py),
and reports:

  * latency median / min / max and noise (max - min) over the runs;
  * per-core span and per-unit union busy percent for LDDR, LL2M, STORE, TRANS, TAE, VAE, VPU;
  * idle time and the internal idle gaps longer than 1.0 us;
  * DDR loaded / stored MB, the load rate (bpc) during LDDR busy, and DDR_RATIO;
  * the top stages / ops by busy time, keyed by the module or op name in source_layer_names.

It writes an ASCII prof.txt under 200 KB, a JSON summary, and prints the exact one-line
``LAT_US ...`` and ``PROF ...`` lines that scripts/bench.sh copies into result.txt.

Standard library only, Python 3.10+.

Usage:
  python3 -I summarize_prof.py --decoded runs/r1.json runs/r2.json runs/r3.json runs/r4.json \
      runs/r5.json --defined-bytes 4194304 --out-prof prof.txt --out-json prof_summary.json
"""
import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict

# Canonical profiling units in display order. AAE sub-engines (AAE0..AAE5) are tracked
# separately as `aae_sub_us` / `aae_skew_ratio` AND unioned into `AAE` so both 7-unit PROF
# line compatibility and 6-core AAE skew detection work seamlessly.
CORE_UNITS = ["LDDR", "LL2M", "STORE", "TRANS", "TAE", "VAE", "VPU"]
EXPOSED_UNITS = ["LDDR", "STORE", "TRANS", "VAE", "VPU", "AAE"]

# A decoder may print a single LOAD lane (LOAD, LOAD0..LOAD3) or split it into LDDR and LL2M.
UNIT_ALIASES = {
    "LDDR": "LDDR",
    "LOAD": "LDDR",
    "LOAD0": "LDDR",
    "LOAD1": "LDDR",
    "LOAD2": "LDDR",
    "LOAD3": "LDDR",
    "L2M": "LL2M",
    "LL2M": "LL2M",
    "STORE": "STORE",
    "STO": "STORE",
    "TRANS": "TRANS",
    "TAE": "TAE",
    "VAE": "VAE",
    "VPU": "VPU",
    "AAE": "AAE",
    "AAE0": "AAE",
    "AAE1": "AAE",
    "AAE2": "AAE",
    "AAE3": "AAE",
    "AAE4": "AAE",
    "AAE5": "AAE",
}

AAE_SUB_RE = re.compile(r"^AAE([0-5])$", re.IGNORECASE)

_J6M_CHIP_KEYS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2"})


def _resolve_aae_engine_count(chip_or_march="", summary_doc=None):
    """Resolve per-core AAE engine count (J6M=3, J6P/S6P=6) with safe fallback."""
    sdoc = summary_doc if isinstance(summary_doc, dict) else {}
    if sdoc.get("aae_engines_per_core") is not None:
        return max(1, int(sdoc["aae_engines_per_core"]))
    raw = str(chip_or_march or sdoc.get("chip_key") or sdoc.get("chip") or sdoc.get("march") or "").strip().lower()
    if raw:
        hwperf_dir = os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bpu-hwperf-analyzer", "scripts")
        )
        if os.path.isdir(hwperf_dir) and hwperf_dir not in sys.path:
            sys.path.insert(0, hwperf_dir)
        try:
            import chip_specs as _cs  # type: ignore
            spec = _cs.resolve_chip_spec(raw)
            if spec.get("aae_engines_per_core") is not None:
                return max(1, int(spec["aae_engines_per_core"]))
            raw = str(spec.get("chip_key") or raw).strip().lower()
        except Exception:
            pass
    if raw in _J6M_CHIP_KEYS:
        return 3
    return 6

DBG = re.compile(r'"OP"\s*:\s*"([^"]*)",\s*"Mod"\s*:\s*"([^"]*)"')
HOP = re.compile(r"unamed_([A-Za-z0-9]+)\.([A-Za-z0-9_]+?)_id_\d+")
CODE = re.compile(r"File '[^']*/([A-Za-z0-9_]+\.py)', line (\d+), in ([A-Za-z0-9_]+)")

MB = 1_000_000.0  # the report uses decimal MB, matching the board tooling


def row_time(row):
    """Start and working time in us, tolerating both field spellings."""
    a = row.get("start_time (us)", row.get("start_time"))
    b = row.get("working_time (us)", row.get("working_time"))
    return float(a), float(b)


def details_of(doc):
    d = doc.get("details")
    if d is None:
        raise SystemExit("decoded JSON has no details[]; pass hbdk4-perf --hwperf output")
    return d


def node_end(doc):
    return max(a + b for core in details_of(doc) for a, b in (row_time(r) for r in core))


def node_start(doc):
    return min(a for core in details_of(doc) for a, _ in (row_time(r) for r in core))


def union_len(intervals):
    """Total length of the union of [start, end) intervals."""
    iv = sorted(intervals)
    total, s, e = 0.0, None, None
    for a, b in iv:
        if s is None:
            s, e = a, b
        elif a > e:
            total += e - s
            s, e = a, b
        else:
            e = max(e, b)
    return total + (e - s if s is not None else 0.0)


def merge(intervals):
    """Merged [start, end) intervals, sorted."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def ddr_per_core(doc, n_cores):
    """Per-core DDR byte counters.

    The decoded JSON carries a whole-run ``summary."DDR access data"`` and, when present, one
    entry per core in ``coreSummaryGroup``. The board tooling treats the summary dict as a
    per-core counter and the group as the per-core list, so this function does the same.
    """
    keys = ("ddr", "load", "store", "xfer")

    def norm(d):
        return {
            "ddr": d.get("DDR bytes per run", d.get("ddr")),
            "load": d.get("DDR loaded bytes per run", d.get("load")),
            "store": d.get("DDR stored bytes per run", d.get("store")),
            "xfer": d.get("Total Transfer bytes per run", d.get("xfer")),
        }

    group = doc.get("coreSummaryGroup") or []
    if len(group) == n_cores:
        return [norm(g.get("DDR access data", {})) for g in group]
    s = norm((doc.get("summary") or {}).get("DDR access data", {}))
    return [dict(s) for _ in range(n_cores)]


def parse_loc(src):
    """(op, mod) from a decoded row's source_layer_names string."""
    src = src or ""
    m = DBG.search(src)
    if m:
        op, mod = m.group(1), m.group(2)
    else:
        op, mod = "", ""
    if mod.startswith("layer."):
        mod = mod[6:]
    if not mod and not op:
        h = HOP.search(src)
        c = CODE.search(src)
        if h:
            mod = h.group(2)
        elif c:
            mod = c.group(3)
    return op, mod


def stage_key(op, mod):
    if mod:
        return mod
    if op:
        return op.split(".")[-1]
    return "(no name)"


def unit_of(inst_type):
    u = str(inst_type or "").strip()
    return UNIT_ALIASES.get(u.upper(), u)


def aae_sub_of(inst_type):
    """Return canonical `'AAE0'..'AAE5'` if `inst_type` names a specific AAE engine, else None."""
    m = AAE_SUB_RE.match(str(inst_type or "").strip())
    return f"AAE{m.group(1)}" if m else None


def subtract_intervals(base_ivs, mask_ivs):
    """Exact interval set-difference `union(base_ivs) \\ union(mask_ivs)`."""
    base = merge(base_ivs)
    mask = merge(mask_ivs)
    if not base or not mask:
        return base
    out = []
    mi = 0
    for a, b in base:
        cur = a
        while mi < len(mask) and mask[mi][1] <= cur:
            mi += 1
        j = mi
        while j < len(mask) and mask[j][0] < b:
            ms, me = mask[j]
            if ms > cur:
                out.append((cur, min(ms, b)))
            cur = max(cur, me)
            if cur >= b:
                break
            j += 1
        if cur < b:
            out.append((cur, b))
    return out


def compute_aae_skew(aae_sub_us):
    """Compute `max / median` across the 6 AAE sub-engines (uses all non-zero lanes if >=2, else 0)."""
    if not aae_sub_us:
        return 0.0
    vals = [float(v) for v in aae_sub_us.values() if float(v) >= 0.0]
    if len(vals) < 2:
        return 0.0
    mx = max(vals)
    if mx <= 0.0:
        return 0.0
    med = float(statistics.median(vals))
    if med <= 1e-6:
        pos = [v for v in vals if v > 0.0]
        med = min(pos) if pos else 1.0
        return round(mx / max(med, 1.0), 3) if len(pos) < len(vals) else round(mx / med, 3)
    return round(mx / med, 3)


def collect(doc):
    """Per-core spans, per-unit interval lists, AAE sub-engine intervals, stage intervals and row counts."""
    cores = details_of(doc)
    n = len(cores)
    spans = []
    unit_iv = [defaultdict(list) for _ in range(n)]
    aae_sub_iv = [defaultdict(list) for _ in range(n)]
    stage_iv = [defaultdict(list) for _ in range(n)]
    stage_rows = defaultdict(int)
    raw_units = set()
    for c, core in enumerate(cores):
        starts = []
        ends = []
        for r in core:
            a, b = row_time(r)
            starts.append(a)
            ends.append(a + b)
            u = r.get("inst_type", "")
            raw_units.add(u)
            unit_iv[c][unit_of(u)].append((a, a + b))
            sub = aae_sub_of(u)
            if sub:
                aae_sub_iv[c][sub].append((a, a + b))
            op, mod = parse_loc(r.get("source_layer_names", ""))
            stage_iv[c][stage_key(op, mod)].append((a, a + b))
            stage_rows[stage_key(op, mod)] += 1
        if starts:
            spans.append((min(starts), max(ends)))
        else:
            spans.append((0.0, 0.0))
    return n, spans, unit_iv, aae_sub_iv, stage_iv, stage_rows, raw_units


def gaps_longer_than(busy, lo, hi, minimum):
    """Internal idle gaps longer than minimum inside [lo, hi]."""
    merged = merge(busy)
    gaps = []
    prev = lo
    for a, b in merged:
        if a - prev > minimum:
            gaps.append((prev, a, a - prev))
        prev = max(prev, b)
    if hi - prev > minimum:
        gaps.append((prev, hi, hi - prev))
    return sorted(gaps, key=lambda x: -x[2])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoded", nargs="+", required=True,
                    help="decoded hbdk4-perf JSON files, one per run (5 expected)")
    ap.add_argument("--defined-bytes", type=int, required=True,
                    help="model defined bytes (input + output + weight) for DDR_RATIO; 0 gives na")
    ap.add_argument("--min-ext-input-bytes", type=int, default=0,
                    help="minimum external input bytes read from DDR (recorded in prof.txt)")
    ap.add_argument("--out-prof", required=True, help="prof.txt output path")
    ap.add_argument("--out-json", required=True, help="prof_summary.json output path")
    ap.add_argument("--chip", default="", help="chip name for the header, for example J6P")
    ap.add_argument("--ddr-peak-gbps", type=float, default=0.0,
                    help="nominal whole-chip DDR bandwidth for the header")
    ap.add_argument("--idle-gap-us", type=float, default=1.0,
                    help="report internal idle gaps longer than this (default 1.0 us)")
    args = ap.parse_args()

    docs = []
    for p in args.decoded:
        with open(p) as fh:
            docs.append((p, json.load(fh)))
    if not docs:
        raise SystemExit("no decoded JSON supplied")

    ends = [node_end(d) for _, d in docs]
    order = sorted(range(len(docs)), key=lambda i: ends[i])
    mid = order[len(order) // 2]
    picked_path, picked = docs[mid]
    n_cores, spans, unit_iv, aae_sub_iv, stage_iv, stage_rows, raw_units = collect(picked)

    # Per-run latency: the runner-reported latency when every run has it, otherwise node end.
    reported = []
    for _, d in docs:
        try:
            reported.append(float(d["summary"]["performance"]["latency (us)"]))
        except (KeyError, TypeError, ValueError):
            reported = []
            break
    lats = reported if len(reported) == len(docs) else ends
    med_us = statistics.median(lats)
    min_us = min(lats)
    max_us = max(lats)
    noise_us = max_us - min_us

    # Core 0 drives the PROF line, matching the board profiling convention. The span is the
    # absolute node end (0 to the last instruction end), so it matches the reported latency and
    # the parse_hwperf_inputs.py node-end rule.
    span0 = spans[0][1] if spans else 0.0
    first_start0 = spans[0][0] if spans else 0.0
    unit_busy = {}
    for u in CORE_UNITS:
        unit_busy[u] = union_len(unit_iv[0].get(u, []))
    other_busy = {u: union_len(v) for u, v in unit_iv[0].items() if u not in CORE_UNITS}
    busy_all = union_len([iv for ivs in unit_iv[0].values() for iv in ivs])
    idle_us = max(0.0, span0 - busy_all)
    pct = {u: (100.0 * t / span0 if span0 else 0.0) for u, t in unit_busy.items()}
    top = max(CORE_UNITS, key=lambda u: unit_busy[u]) if span0 else "na"

    # AKO v3.4: Exact non-TAE-overlapped exposed time (`unit \\ TAE`) + chip-aware AAE skew
    n_aae = _resolve_aae_engine_count(args.chip, picked.get("summary"))
    tae_iv0 = unit_iv[0].get("TAE", [])
    exposed_us0 = {
        u: round(union_len(subtract_intervals(unit_iv[0].get(u, []), tae_iv0)), 3)
        for u in EXPOSED_UNITS
    }
    aae_total_us0 = round(union_len(unit_iv[0].get("AAE", [])), 3)
    aae_sub_us0 = (
        {f"AAE{i}": round(union_len(aae_sub_iv[0].get(f"AAE{i}", [])), 3) for i in range(n_aae)}
        if aae_sub_iv[0]
        else {}
    )
    aae_skew_ratio0 = compute_aae_skew(aae_sub_us0)

    # Per-core details for the text report.
    per_core = []
    for c in range(n_cores):
        s, e = spans[c]
        core_span = e
        ub = {u: union_len(unit_iv[c].get(u, [])) for u in CORE_UNITS}
        core_busy = union_len([iv for ivs in unit_iv[c].values() for iv in ivs])
        tae_ivc = unit_iv[c].get("TAE", [])
        exp_c = {
            u: round(union_len(subtract_intervals(unit_iv[c].get(u, []), tae_ivc)), 3)
            for u in EXPOSED_UNITS
        }
        aae_sub_c = (
            {f"AAE{i}": round(union_len(aae_sub_iv[c].get(f"AAE{i}", [])), 3) for i in range(n_aae)}
            if aae_sub_iv[c]
            else {}
        )
        per_core.append({
            "core": c, "span_us": core_span, "first_start_us": s, "end_us": e,
            "unit_busy_us": ub,
            "unit_pct": {u: (100.0 * t / core_span if core_span else 0.0) for u, t in ub.items()},
            "exposed_us": exp_c,
            "aae_total_us": round(union_len(unit_iv[c].get("AAE", [])), 3),
            "aae_sub_us": aae_sub_c,
            "aae_skew_ratio": compute_aae_skew(aae_sub_c),
            "idle_us": max(0.0, core_span - core_busy),
            "gaps": gaps_longer_than([iv for ivs in unit_iv[c].values() for iv in ivs],
                                     0.0, e, args.idle_gap_us)[:10],
        })

    # DDR counters: per-core dict from the median run.
    pc_ddr = ddr_per_core(picked, n_cores)
    per_core_ddr = pc_ddr[0] if pc_ddr else {}
    load_b = float(per_core_ddr.get("load") or 0.0)
    store_b = float(per_core_ddr.get("store") or 0.0)
    total_b = float(per_core_ddr.get("ddr") or 0.0) or (load_b + store_b)
    whole_chip_total = total_b * n_cores
    lddr_busy = unit_busy.get("LDDR", 0.0)
    bpc = (load_b / lddr_busy / 1e3) if lddr_busy > 0 else None
    ddr_ratio = (whole_chip_total / args.defined_bytes) if args.defined_bytes > 0 else None

    # Stage / op breakdown over all cores.
    stages = []
    for key in stage_iv[0].keys() | {k for c in range(1, n_cores) for k in stage_iv[c].keys()}:
        busy = sum(union_len(stage_iv[c].get(key, [])) for c in range(n_cores))
        share = 100.0 * busy / (span0 * n_cores) if span0 > 0 else 0.0
        stages.append({"stage": key, "rows": stage_rows.get(key, 0),
                       "busy_us": busy, "share_pct": share})
    stages.sort(key=lambda x: -x["busy_us"])
    top_stages = stages[:15]

    single_load_lane = ("LDDR" not in raw_units and "LL2M" not in raw_units
                        and any(u in raw_units for u in ("LOAD", "LOAD0", "LOAD1", "LOAD2", "LOAD3")))

    summary = {
        "picked_run": os.path.basename(picked_path),
        "runs": [os.path.basename(p) for p, _ in docs],
        "run_node_end_us": [round(x, 4) for x in ends],
        "run_latency_us": [round(x, 4) for x in lats],
        "cores": n_cores,
        "latency": {"median_us": med_us, "min_us": min_us, "max_us": max_us, "noise_us": noise_us},
        "span_us": span0,
        "core0": {"span_us": span0, "first_start_us": first_start0,
                  "unit_busy_us": unit_busy,
                  "unit_pct": pct,
                  "other_unit_busy_us": other_busy,
                  "exposed_us": exposed_us0,
                  "aae_total_us": aae_total_us0,
                  "aae_sub_us": aae_sub_us0,
                  "aae_skew_ratio": aae_skew_ratio0,
                  "idle_us": idle_us},
        "per_core": per_core,
        "ddr": {"per_core": per_core_ddr, "load_bytes": load_b, "store_bytes": store_b,
                "total_bytes_per_core": total_b, "whole_chip_total_bytes": whole_chip_total,
                "whole_chip_load_bytes": load_b * n_cores},
        "defined_bytes": args.defined_bytes,
        "min_ext_input_bytes": args.min_ext_input_bytes,
        "ddr_ratio": ddr_ratio,
        "bpc_gbps": bpc,
        "idle_gaps": [{"core": g["core"], "start_us": g0, "end_us": g1, "len_us": g2}
                      for g in per_core for g0, g1, g2 in g["gaps"]],
        "top_stages": top_stages,
        "raw_units": sorted(raw_units),
        "single_load_lane": single_load_lane,
        "chip": args.chip,
        "ddr_peak_gbps": args.ddr_peak_gbps,
    }

    def fnum(x, nd=2):
        return "na" if x is None else f"{x:.{nd}f}"

    lines = []
    lines.append("AKO PROFILE SUMMARY")
    lines.append("=" * 78)
    lines.append(f"chip={args.chip or '-'} ddr_peak_gbps={args.ddr_peak_gbps or '-'} "
                 f"cores={n_cores} runs={len(docs)} median_run={os.path.basename(picked_path)}")
    lines.append(f"latency median={med_us:.3f} us min={min_us:.3f} max={max_us:.3f} "
                 f"noise={noise_us:.3f} us")
    lines.append("")
    lines.append("PER-CORE SPAN")
    for pc in per_core:
        lines.append(f"  core{pc['core']} span={pc['span_us']:.2f} us "
                     f"first_row={pc['first_start_us']:.2f} us idle={pc['idle_us']:.2f} us")
    lines.append("")
    lines.append("UNIT BUSY, CORE 0 (union of intervals, percent of span)")
    for u in CORE_UNITS:
        lines.append(f"  {u:<6} {pct[u]:6.1f}%  ({unit_busy[u]:.2f} us)")
    if other_busy:
        lines.append("  other units: " + ", ".join(f"{u}={100.0 * t / span0:.1f}%"
                                                    for u, t in sorted(other_busy.items())))
    lines.append("  exposed (not hidden by TAE): " + ", ".join(f"{u}={exposed_us0[u]:.1f}us" for u in EXPOSED_UNITS))
    if aae_sub_us0:
        sub_s = " ".join(f"{k}={v:.1f}us" for k, v in sorted(aae_sub_us0.items()))
        lines.append(f"  AAE {n_aae}-core skew={aae_skew_ratio0:.2f}x (total={aae_total_us0:.1f}us; {sub_s})")
    lines.append(f"  idle   {100.0 * idle_us / span0 if span0 else 0.0:6.1f}%  ({idle_us:.2f} us)")
    lines.append(f"  top    {top}")
    if single_load_lane:
        lines.append("  note: this decoder reports a single LOAD lane, so LDDR is that lane's "
                     "busy time and LL2M cannot be separated (0).")
    lines.append("")
    lines.append("IDLE GAPS > %.2f us" % args.idle_gap_us)
    any_gap = False
    for pc in per_core:
        for g0, g1, g2 in pc["gaps"]:
            any_gap = True
            lines.append(f"  core{pc['core']} {g0:9.2f} -> {g1:9.2f}  {g2:6.2f} us")
    if not any_gap:
        lines.append("  none")
    lines.append("")
    lines.append("DDR")
    lines.append(f"  per-core load={load_b / MB:.3f} MB store={store_b / MB:.3f} MB "
                 f"total={total_b / MB:.3f} MB")
    lines.append(f"  whole chip total={whole_chip_total / MB:.3f} MB "
                 f"load={load_b * n_cores / MB:.3f} MB defined={args.defined_bytes} B "
                 f"DDR_RATIO={fnum(ddr_ratio, 3)}")
    lines.append(f"  load rate during LDDR busy bpc={fnum(bpc, 2)} GB/s")
    lines.append(f"  minimum external input bytes={args.min_ext_input_bytes}")
    lines.append("")
    lines.append("TOP STAGES / OPS (busy, all cores)")
    for s in top_stages:
        lines.append(f"  {s['share_pct']:6.2f}%  {s['busy_us']:9.2f} us  rows={s['rows']:<6} "
                     f"{s['stage']}")
    lines.append("")
    lines.append("END")

    text = "\n".join(lines) + "\n"
    if len(text.encode("utf-8")) > 200 * 1024:
        text = text[: 200 * 1024 - 16] + "\n[truncated]\n"
    with open(args.out_prof, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    ld_mb = load_b / MB
    st_mb = store_b / MB
    prof = (f"PROF span_us={span0:.2f} LDDR={pct['LDDR']:.0f} LL2M={pct['LL2M']:.0f} "
            f"STORE={pct['STORE']:.0f} TRANS={pct['TRANS']:.0f} TAE={pct['TAE']:.0f} "
            f"VAE={pct['VAE']:.0f} VPU={pct['VPU']:.0f} "
            f"idle={100.0 * idle_us / span0 if span0 else 0.0:.0f} top={top} "
            f"ld_mb={ld_mb:.2f}/0.00 st_mb={st_mb:.2f} bpc={fnum(bpc, 2)} "
            f"ddr_ratio={fnum(ddr_ratio, 3)}")
    print(f"LAT_US median={med_us:.3f} min={min_us:.3f} max={max_us:.3f} "
          f"runs={len(docs)} noise_us={noise_us:.3f}")
    print(prof)


if __name__ == "__main__":
    main()
