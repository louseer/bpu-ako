#!/usr/bin/env python3
"""Top-level one-command orchestrator for `bpu-hwperf-analyzer`.

Automatically chains:
  1. Optional on-board execution (`board_bench.sh` across all 15 J6P/J6H/J6M/S6P boards + live devfreq)
  2. Optional `hbdk4-perf --enable-log` decoding of 1..N `hwperf*.bin` runs
  3. Layer-1 whole-chip & multi-core analysis (`parse_hwperf_inputs.py`, + `.bc` defined bytes)
  4. Layer-2 B30 ACU 1:1 disassembly (`extract_mem_occupancy.py` on J6P, J6H, J6M & S6P; auto-degrades
     gracefully on MoE conditional sub-devices without aborting)
  5. Single-file All-in-One HTML generation (`build_unified_html.py`) + Playwright check
  6. Optional OE-bucket persistence & `hviz` static URL generation.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
HTML_DIR = os.path.abspath(os.path.join(HERE, "..", "html"))
for _p in (HERE, HTML_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_unified_html  # noqa: E402
import chip_specs  # noqa: E402
import extract_mem_occupancy as emo  # noqa: E402
import mac_efficiency_waterfall as mew  # noqa: E402
import parse_hwperf_inputs as phi  # noqa: E402


def _find_median_hwperf_log(decoded_json_path: str, search_roots: List[str], core: int = 0) -> Optional[str]:
    candidates: List[str] = []
    dec_dir = os.path.dirname(os.path.abspath(decoded_json_path))
    parent1 = os.path.dirname(dec_dir)
    parent2 = os.path.dirname(parent1)
    auto_roots = [dec_dir, parent1, os.path.join(parent2, "bench", "hwperf")]
    seen_roots = set()
    for root in auto_roots + [os.path.abspath(r) for r in search_roots if r]:
        if not root or root in seen_roots or not os.path.isdir(root):
            continue
        seen_roots.add(root)
        candidates.extend(sorted(glob.glob(os.path.join(root, f"*.core_{core}.log"))))
        candidates.extend(sorted(glob.glob(os.path.join(root, "**", f"*.core_{core}.log"), recursive=True)))
    # Deduplicate preserving order
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return None
    # Match run index r<N> if present in decoded path or parent dir (e.g. out_r3)
    base = os.path.basename(dec_dir) + "_" + os.path.basename(decoded_json_path)
    for tag in ("r1", "r2", "r3", "r4", "r5"):
        if tag in base:
            matched = [c for c in candidates if tag in c]
            if matched:
                return matched[0]
    return candidates[len(candidates) // 2]


def analyze_one_variant(
    *,
    label: str,
    display: str,
    hbm_path: str,
    out_dir: str,
    decoded_jsons: Optional[List[str]] = None,
    hwperf_bins: Optional[List[str]] = None,
    hwperf_log: Optional[str] = None,
    bc_path: Optional[str] = None,
    segtab_path: Optional[str] = None,
    seg_rules: Optional[str] = None,
    phase_rules: Optional[str] = None,
    kind: str = "auto",
    chip: Optional[str] = None,
    freq_hz: Optional[int] = None,
    board: Optional[str] = None,
    probe_live_freq: bool = False,
    hbdk4_perf_bin: str = "hbdk4-perf",
    disas_bin: Optional[str] = None,
    active_experts: Optional[str] = None,
    sim_l2m_quotas: Optional[List[float]] = None,
    unique_weight_mb: Optional[float] = None,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if freq_hz is None and probe_live_freq and board:
        live = chip_specs.probe_board_live_freq(board)
        if live:
            freq_hz = int(live["bpu_freq_hz"])

    dec_list = list(decoded_jsons or [])
    if not dec_list and hwperf_bins:
        spec_tmp = chip_specs.resolve_chip_spec(chip or "j6p", freq_hz=freq_hz, search_dir=out_dir)
        for idx, bpath in enumerate(hwperf_bins, start=1):
            sub = os.path.join(out_dir, "decoded", f"r{idx}")
            os.makedirs(sub, exist_ok=True)
            subprocess.run(
                [
                    hbdk4_perf_bin,
                    "--march", spec_tmp["march_perf"],
                    "--hwperf", bpath,
                    "--enable-log",
                    "-o", sub,
                    hbm_path,
                ],
                check=True,
            )
            dec_list.extend(sorted(glob.glob(os.path.join(sub, "*.json"))))

    if not dec_list:
        raise ValueError(f"[{label}] Supply either --decoded JSON(s) or --hwperf-bins")

    l1_payload = phi.build_l1_payload(
        hbm_key=label,
        decoded_paths=dec_list,
        chip=chip,
        freq_hz=freq_hz,
        bc_path=bc_path,
        segtab_path=segtab_path,
        seg_rules=seg_rules,
        phase_rules_py=phase_rules,
        kind=kind,
        active_experts=active_experts,
    )
    l1_out = os.path.join(out_dir, f"l1_{label}.json")
    with open(l1_out, "w", encoding="utf-8") as fh:
        json.dump(l1_payload, fh, separators=(",", ":"), ensure_ascii=False)

    # Pick the median decoded JSON file for Layer-2 1:1 ACU alignment
    median_path = l1_payload.get("median_run_path")
    if median_path and os.path.isfile(median_path):
        median_json = median_path
    else:
        median_name = l1_payload["median_run_file"]
        median_json = next((p for p in dec_list if os.path.basename(p) == median_name), dec_list[len(dec_list) // 2])

    dec_dir = os.path.dirname(os.path.abspath(median_json))
    search_roots = [out_dir, dec_dir]
    parent_dir = os.path.dirname(dec_dir)
    if (
        os.path.basename(dec_dir).startswith(("decoded", "r1", "r2", "r3", "r4", "r5"))
        and parent_dir not in ("/", "/tmp", "/var/tmp")
    ):
        search_roots.append(parent_dir)
    if hwperf_bins:
        search_roots.append(os.path.dirname(os.path.abspath(hwperf_bins[0])))
    log_path = hwperf_log or _find_median_hwperf_log(median_json, search_roots, core=0)

    l2_payload = None
    degrade_reason = None
    if disas_bin is not None:
        eff_disas = disas_bin if (os.path.isfile(disas_bin) or shutil.which(disas_bin)) else None
    else:
        eff_disas = shutil.which("hbrt4-disas")

    if not log_path or not os.path.isfile(log_path):
        degrade_reason = "未找到 .core_0.log (解码时加 --enable-log 可开启片上活区)"
    elif not eff_disas:
        degrade_reason = "当前环境无 hbrt4-disas，已无感降级为 L1 整芯片模式"
    else:
        try:
            l2_payload = emo.extract_core_occupancy(
                hbm_path=hbm_path,
                hwperf_log_path=log_path,
                perf_json_path=median_json,
                label=label,
                core=0,
                disas_bin=disas_bin or eff_disas,
                seg_rules=seg_rules,
                phase_rules_py=phase_rules,
                kind=kind,
                sim_l2m_quotas=sim_l2m_quotas,
                chip_override=l1_payload["chip_spec"]["chip_key"],
                freq_hz=l1_payload["chip_spec"]["freq_hz"],
            )
            occ_out = os.path.join(out_dir, f"occ_{label}.json")
            with open(occ_out, "w", encoding="utf-8") as fh:
                json.dump(l2_payload, fh, separators=(",", ":"), ensure_ascii=False)
        except emo.AlignmentMismatchError as exc:
            degrade_reason = f"条件分支/MoE 动态指令非 1:1 对齐，已自动降级 L1 ({exc})"
            print(f"[{label}] [AUTO-DEGRADE -> L1] {degrade_reason}", file=sys.stderr)

    eff_unique_wt_mb = (
        unique_weight_mb
        if unique_weight_mb is not None
        else l1_payload.get("unique_weight_mb")
    )
    mac_wf = mew.analyze_mac_waterfall(
        l1_payload,
        l2_payload,
        unique_weight_mb=float(eff_unique_wt_mb) if isinstance(eff_unique_wt_mb, (int, float)) else None,
    )
    wf_out = os.path.join(out_dir, f"mac_waterfall_{label}.json")
    with open(wf_out, "w", encoding="utf-8") as fh:
        json.dump(mac_wf, fh, separators=(",", ":"), ensure_ascii=False)

    bundle = {
        "key": label,
        "display": display,
        "l1": l1_payload,
        "l2": l2_payload,
        "mac_waterfall": mac_wf,
        "degrade_reason": degrade_reason,
    }
    bundle_out = os.path.join(out_dir, f"bundle_{label}.json")
    with open(bundle_out, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, separators=(",", ":"), ensure_ascii=False)
    return bundle


def build_hviz_url(oe_bucket_path: str) -> Optional[str]:
    """Convert `/horizon-bucket/OE-bucket/<subpath>` into a login-free `hviz` static URL."""
    prefix = "/horizon-bucket/OE-bucket/"
    abs_p = os.path.abspath(oe_bucket_path)
    if not abs_p.startswith(prefix):
        return None
    sub = abs_p[len(prefix) :]
    dmp_uri = f"dmpv2://OE-bucket/{sub}"
    return f"https://hviz.aidi.hobot.cc/file/static?filePath={urllib.parse.quote(dmp_uri, safe='')}"


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command BPU HWPERF & On-Chip Occupancy Analyzer (J6P + S6P)")
    ap.add_argument("--label", required=True, help="Variant key, e.g. baseline or opt_lg60")
    ap.add_argument("--display", default=None, help="Human-readable label for HTML header/switcher")
    ap.add_argument("--hbm", required=True, help="Compiled .hbm file")
    ap.add_argument("--decoded", nargs="*", default=None, help="Decoded hbdk4-perf JSON(s)")
    ap.add_argument("--hwperf-bins", nargs="*", default=None, help="Raw hwperf*.bin files to decode")
    ap.add_argument("--hwperf-log", default=None, help="Explicit .core_0.log path")
    ap.add_argument("--bc", default=None, help="Optional deployment .bc for defined-byte effective BW")
    ap.add_argument("--segtab", default=None, help="Optional precomputed segtab JSON")
    ap.add_argument("--seg-rules", default=None, help="Optional JSON segment classification rules")
    ap.add_argument("--phase-rules", default=None, help="Optional Python phase_rules.py")
    ap.add_argument("--kind", default="auto")
    ap.add_argument("--chip", default=None, help="j6p or s6p (auto-detected from perf.json if omitted)")
    ap.add_argument("--freq-hz", type=int, default=None, help="Explicit BPU clock in Hz")
    ap.add_argument("--board", default=None, help="Board IP (used when --probe-live-freq is set)")
    ap.add_argument("--probe-live-freq", action="store_true", help="Query live devfreq over SSH")
    ap.add_argument("--disas-bin", default=None, help="Path to hbrt4-disas")
    ap.add_argument("--hbdk4-perf-bin", default="hbdk4-perf")
    ap.add_argument("--active-experts", default=None, help="e.g. 8/256 for MoE decode")
    ap.add_argument("--sim-l2m-quotas", default=None,
                    help="Comma-separated L2M what-if quotas in MiB (default: 0,2,4,6,8,12,16,20,24 on J6P; 0,2,4,6,8,12 on S6P)")
    ap.add_argument("--unique-weight-mb", type=float, default=None,
                    help="Optional unique constant weight MiB in .bc for I16F weight-reread compiler-gap detection")
    ap.add_argument("--extra-bundle", action="append", default=[],
                    help="Additional bundle_<other>.json path(s) for multi-variant comparison")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-html", default=None)
    ap.add_argument("--oe-bucket-dir", default=None,
                    help="Optional /horizon-bucket/OE-bucket/users/<user>/<proj>/perf_reports dir to publish")
    ap.add_argument("--verify-playwright", action="store_true")
    args = ap.parse_args()

    quotas = [float(x.strip()) for x in args.sim_l2m_quotas.split(",") if x.strip()] if args.sim_l2m_quotas else None
    bundle = analyze_one_variant(
        label=args.label,
        display=args.display or args.label,
        hbm_path=args.hbm,
        out_dir=args.out_dir,
        decoded_jsons=args.decoded,
        hwperf_bins=args.hwperf_bins,
        hwperf_log=args.hwperf_log,
        bc_path=args.bc,
        segtab_path=args.segtab,
        seg_rules=args.seg_rules,
        phase_rules=args.phase_rules,
        kind=args.kind,
        chip=args.chip,
        freq_hz=args.freq_hz,
        board=args.board,
        probe_live_freq=args.probe_live_freq,
        hbdk4_perf_bin=args.hbdk4_perf_bin,
        disas_bin=args.disas_bin,
        active_experts=args.active_experts,
        sim_l2m_quotas=quotas,
        unique_weight_mb=args.unique_weight_mb,
    )

    variants = [bundle]
    for eb in args.extra_bundle:
        with open(eb, encoding="utf-8") as fh:
            variants.append(json.load(fh))

    # Auto-align segment color palette indices across multiple variants by shared segment name
    if len(variants) > 1:
        canonical_segs: List[str] = []
        for vr in variants:
            for src_key in ("l1", "l2"):
                part = vr.get(src_key)
                if part and part.get("seg_order"):
                    for s in part["seg_order"]:
                        if s != "other" and s not in canonical_segs:
                            canonical_segs.append(s)
        canonical_segs.append("other")
        new_idx_of = {s: i for i, s in enumerate(canonical_segs)}
        for vr in variants:
            l1p = vr.get("l1")
            if l1p:
                old_order = list(l1p["seg_order"])
                remap = {oi: new_idx_of[s] for oi, s in enumerate(old_order) if s in new_idx_of}
                l1p["seg_order"] = list(canonical_segs)
                for srow in l1p.get("segments", []):
                    srow["seg_idx"] = new_idx_of.get(srow["seg"], len(canonical_segs) - 1)
                for ev in l1p.get("events", []):
                    ev["seg"] = remap.get(ev["seg"], len(canonical_segs) - 1)
                for tw in l1p.get("tile_windows", []):
                    for ev in tw.get("events", []):
                        ev["seg"] = remap.get(ev["seg"], len(canonical_segs) - 1)
            l2p = vr.get("l2")
            if l2p:
                old_order2 = list(l2p["seg_order"])
                remap2 = {oi: new_idx_of[s] for oi, s in enumerate(old_order2) if s in new_idx_of}
                l2p["seg_order"] = list(canonical_segs)
                for srow in l2p.get("segments", []):
                    srow["seg_idx"] = new_idx_of.get(srow["seg"], len(canonical_segs) - 1)
                l2p["events"] = [
                    [ev[0], remap2.get(ev[1], len(canonical_segs) - 1), ev[2], ev[3], ev[4]]
                    for ev in l2p.get("events", [])
                ]

    html_out = args.out_html or os.path.join(args.out_dir, f"{args.label}_hwperf_all_in_one.html")
    title = args.title or f"{args.display or args.label} · BPU 四账合一硬件性能剖析报告"
    build_unified_html.generate_all_in_one_html(variants=variants, title=title, out_path=html_out)
    print(f"[{args.label}] All-in-One HTML -> {html_out} ({os.path.getsize(html_out)/1024:.1f} KB)")

    if args.verify_playwright:
        from verify_html import verify_single_html  # noqa: E402
        verify_single_html(html_out, screenshot_path=os.path.join(args.out_dir, f"{args.label}_preview.png"))

    if args.oe_bucket_dir:
        os.makedirs(args.oe_bucket_dir, exist_ok=True)
        dst_html = os.path.join(args.oe_bucket_dir, os.path.basename(html_out))
        shutil.copy2(html_out, dst_html)
        for jname in (f"bundle_{args.label}.json", f"occ_{args.label}.json", f"l1_{args.label}.json"):
            src_j = os.path.join(args.out_dir, jname)
            if os.path.isfile(src_j):
                shutil.copy2(src_j, os.path.join(args.oe_bucket_dir, jname))
        hviz = build_hviz_url(dst_html)
        if hviz:
            print(f"[{args.label}] Published to OE-bucket -> {hviz}")


if __name__ == "__main__":
    main()
