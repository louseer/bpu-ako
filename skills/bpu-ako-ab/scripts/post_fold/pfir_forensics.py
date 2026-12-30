#!/usr/bin/env python3
"""Disassembly × `bpu-hwperf-analyzer` × Post-Fold IR Forensics Planner (`pfir_forensics.py`).

Bridges hardware 2ms timeline windows (`scan_2ms_windows.py`, `decoded.json` / `occ.json`)
with static Post-Fold IR scan results (`pfir_passes.scan_post_fold_bc`) to synthesize
1–4 orthogonal Stage 3.5 `pfir_spec` candidate arms with zero hardcoded `op_idx`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
HWPERF_SCRIPTS = os.path.abspath(os.path.join(THIS_DIR, "..", "..", "..", "bpu-hwperf-analyzer", "scripts"))
for _p in (THIS_DIR, HWPERF_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pfir_ir_utils as u  # noqa: E402
import scan_2ms_windows as s2w  # noqa: E402

SCHEMA_VERSION = "ako-pfir-forensics-v1"


def synthesize_stage3p5_candidate_specs(
    *,
    window_scan: Mapping[str, Any],
    ir_scan: Mapping[str, Any],
    anchor_pass: str = u.DEFAULT_ANCHOR_PASS,
    max_lg_l1m_bytes: Optional[int] = None,
    chip_or_march: str = "j6p",
) -> List[Dict[str, Any]]:
    """Generate up to 4 orthogonal, guard-validated Stage 3.5 Post-Fold arms."""
    m1_info = ir_scan.get("pf_m1") or {}
    p7a_info = ir_scan.get("pf_p7a") or {}
    h1_info = ir_scan.get("pf_h1") or {}

    has_m1 = int(m1_info.get("trees_matched") or 0) > 0 or int(m1_info.get("dead_leaves_found") or 0) > 0
    allow_prefixes = [str(p) for p in (window_scan.get("allow_mod_prefixes") or []) if str(p).strip()]
    if not allow_prefixes and int(window_scan.get("flagged_window_count") or 0) > 0:
        allow_prefixes = [str(p) for p in (ir_scan.get("discovered_mod_prefixes") or []) if str(p).strip()]
    has_p7a = bool(allow_prefixes) and (
        int(p7a_info.get("cse_loads_merged") or 0) > 0
        or int(p7a_info.get("store_load_bypassed") or 0) > 0
    )
    has_cliffs = len(window_scan.get("zero_tops_cliffs") or []) > 0
    has_h1 = int(h1_info.get("interleaved_pairs") or 0) > 0 and (has_cliffs or int(window_scan.get("flagged_window_count") or 0) > 0)

    geom = u.get_l1m_geometry(chip_or_march)
    eff_max_l1m = int(max_lg_l1m_bytes) if max_lg_l1m_bytes is not None else geom["max_lg_l1m_bytes"]
    base = {
        **u.default_pfir_spec(chip_or_march),
        "anchor_pass": anchor_pass,
        "allow_mod_prefixes": allow_prefixes,
        "max_lg_l1m_bytes": eff_max_l1m,
    }

    arms: List[Dict[str, Any]] = []
    if has_m1:
        arms.append({
            "arm_id": "S3P5_PF_M1",
            "family": "pfir_m1_compose_dce",
            "description": "PF-M1 recursive nested DDR compose ROI fold + dead-tile store DCE",
            "pfir_spec": u.validate_pfir_spec({**base, "enable_recursive_compose_dce": True}, chip_or_march=chip_or_march),
        })
    if has_p7a:
        arms.append({
            "arm_id": "S3P5_PF_P7A",
            "family": "pfir_p7a_intra_lg",
            "description": f"PF-P7A intra-LG load CSE & store->load bypass on {len(allow_prefixes)} prefix(es)",
            "pfir_spec": u.validate_pfir_spec({**base, "enable_intra_lg_safe_cse_bypass": True}, chip_or_march=chip_or_march),
        })
    if has_h1:
        arms.append({
            "arm_id": "S3P5_PF_H1",
            "family": "pfir_h1_interleave",
            "description": "PF-H1 L1M-disjoint conv=0 VPU / pure-TAE cluster interleave",
            "pfir_spec": u.validate_pfir_spec({**base, "enable_l1m_disjoint_cluster_interleave": True}, chip_or_march=chip_or_march),
        })
    if has_m1 and has_p7a:
        arms.append({
            "arm_id": "S3P5_PF_M1_P7A",
            "family": "pfir_combo",
            "description": "Orthogonal PF-M1 nested compose DCE + PF-P7A intra-LG CSE/bypass",
            "pfir_spec": u.validate_pfir_spec({
                **base,
                "enable_recursive_compose_dce": True,
                "enable_intra_lg_safe_cse_bypass": True,
            }, chip_or_march=chip_or_march),
        })
    return arms


def run_forensics(
    *,
    post_fold_bc: Optional[str] = None,
    decoded_doc: Optional[Mapping[str, Any]] = None,
    occ_doc: Optional[Mapping[str, Any]] = None,
    ir_scan_override: Optional[Mapping[str, Any]] = None,
    window_us: float = s2w.DEFAULT_WINDOW_US,
    freq_ghz: float = s2w.DEFAULT_FREQ_GHZ,
    chip_or_march: str = "j6p",
) -> Dict[str, Any]:
    import inspect

    win_kw: Dict[str, Any] = {
        "decoded_doc": decoded_doc,
        "occ_doc": occ_doc,
        "window_us": window_us,
        "freq_ghz": freq_ghz,
    }
    if "chip" in inspect.signature(s2w.scan_timeline_windows).parameters:
        win_kw["chip"] = chip_or_march
    win_scan = s2w.scan_timeline_windows(**win_kw)
    if ir_scan_override is not None:
        ir_scan = dict(ir_scan_override)
    elif post_fold_bc and os.path.isfile(post_fold_bc):
        import pfir_passes as pfp  # noqa: E402

        ir_scan = pfp.scan_post_fold_bc(
            post_fold_bc,
            allow_mod_prefixes=(win_scan["allow_mod_prefixes"] or None),
            march=chip_or_march,
        )
    else:
        ir_scan = {"pf_m1": {}, "pf_p7a": {}, "pf_h1": {}}

    arms = synthesize_stage3p5_candidate_specs(
        window_scan=win_scan, ir_scan=ir_scan, chip_or_march=chip_or_march
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "chip_or_march": chip_or_march,
        "window_scan": win_scan,
        "ir_scan": ir_scan,
        "candidate_arms": arms,
    }


def _load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Post-Fold IR × HWPERF Disassembly Forensics")
    ap.add_argument("--post-fold-bc", default=None)
    ap.add_argument("--decoded-json", default=None)
    ap.add_argument("--occ-json", default=None)
    ap.add_argument("--window-us", type=float, default=s2w.DEFAULT_WINDOW_US)
    ap.add_argument("--freq-ghz", type=float, default=s2w.DEFAULT_FREQ_GHZ)
    ap.add_argument("--march", "--chip", dest="chip_or_march", default="j6p")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)

    rep = run_forensics(
        post_fold_bc=args.post_fold_bc,
        decoded_doc=_load_json(args.decoded_json),
        occ_doc=_load_json(args.occ_json),
        window_us=args.window_us,
        freq_ghz=args.freq_ghz,
        chip_or_march=args.chip_or_march,
    )
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
