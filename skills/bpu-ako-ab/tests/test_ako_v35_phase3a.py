#!/usr/bin/env python3
"""TDD unit tests for AKO v3.5r2 Phase 3A Slice Loop & Phase 3B Compiler Gap Packager:
  1. `hotspot_slice_loop.py` (R-11):
     - Ranks Top-K low-MAC/high-spill regions from `mac_waterfall`.
     - Searches slice-level `(layout, tiling, memory)` candidates rapidly.
     - Enforces incremental single-region whole-graph warm-cache verification (`net_gain > 2*noise_us`),
       rolling back slice winners that lose on whole-graph boundary transitions (`neg-a4242bf776d9`).
  2. `compiler_gap_packager.py` (R-08 & R-09):
     - Consumes `detected_compiler_gaps` from `mac_waterfall` and generates `hbdk_repo` `feature-flow`
       `spec.md` drafts with exact C++ anchors (`Int16ConvPatterns.cpp:218-236` Hi/Lo `ConvAddOp` `sumin`,
       `neg-b5977d1f35fb` no `reorderByTile`, `K_tile <= 512`, and `CodegenSnapshot` `replay_contract`
       fingerprint check) while keeping `## 人类工程师确认 (Human sign-off)` strictly unticked (`[ ]`).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AKO_SCRIPTS = os.path.join(SKILL_ROOT, "scripts")
if AKO_SCRIPTS not in sys.path:
    sys.path.insert(0, AKO_SCRIPTS)

import compiler_gap_packager as cgp  # noqa: E402
import hotspot_slice_loop as hsl  # noqa: E402


class TestPhase3AHotspotSliceLoopAndGapPackager(unittest.TestCase):
    def test_r11_incremental_whole_graph_verification_rolls_back_boundary_loser(self) -> None:
        hotspots = [
            {"seg": "backbone.stage3", "mod_prefix": "backbone.stage3", "loss_us": 900.0, "dominant_factor": "L_spill_recompute"},
            {"seg": "neck.fpn0", "mod_prefix": "neck.fpn0", "loss_us": 650.0, "dominant_factor": "L_tae_geom_pad"},
        ]

        # Both regions look faster on isolated slice compile/eval:
        def fake_slice_eval(mod_prefix: str, candidate_cfg: Dict[str, Any]) -> float:
            if candidate_cfg["layout"] == "Ls16WxC":
                return 320.0  # beats slice baseline 450.0 us!
            return 450.0

        # Whole-graph warm-cache board eval:
        #   - `backbone.stage3` genuinely saves -220 us on whole graph (10000 -> 9780 us) -> KEEP!
        #   - Adding `neck.fpn0` on top regresses by +110 us due to boundary TRANS (9780 -> 9890 us) -> ROLL BACK!
        def fake_whole_graph_eval(active_regions: List[Dict[str, Any]]) -> Dict[str, Any]:
            names = {r["mod_prefixes"][0] for r in active_regions}
            lat = 10000.0
            if "backbone.stage3" in names:
                lat -= 220.0
            if "neck.fpn0" in names:
                lat += 110.0
            return {"median_us": lat, "noise_us": 10.0, "diff_bytes": 0}

        res = hsl.run_hotspot_slice_loop(
            hotspots=hotspots,
            base_whole_graph_us=10000.0,
            base_noise_us=10.0,
            slice_eval_fn=fake_slice_eval,
            whole_graph_eval_fn=fake_whole_graph_eval,
            shaped_prefixes=[],
        )
        kept_prefixes = [r["mod_prefixes"][0] for r in res["accepted_regions"]]
        self.assertEqual(kept_prefixes, ["backbone.stage3"])
        self.assertEqual(res["rolled_back_regions"], ["neck.fpn0"])
        self.assertAlmostEqual(res["final_whole_graph_us"], 9780.0, places=3)

    def test_r08_r09_compiler_gap_packager_emits_unticked_feature_flow_specs(self) -> None:
        mac_waterfall = {
            "schema_version": "ako-mac-waterfall-v1",
            "detected_compiler_gaps": [
                {
                    "gap_id": "gap-seed-i16f-hilo-weight-reuse",
                    "severity": "HIGH",
                    "evidence": "ddr_ld_wt_mb=212.18 vs unique_weight_mb=107.49 (ratio=1.97x)",
                    "target_cpp": "hbdk/lib/Dialect/B30/Transforms/Int16ConvPatterns.cpp",
                },
                {
                    "gap_id": "gap-codegen-snapshot-warm-replay",
                    "severity": "MEDIUM",
                    "evidence": "Stage-2 micro-arch sweep repeated DP/tiling across 18 unchanged subgraphs",
                    "target_cpp": "hbdk/lib/Conversion/HBDKToBackend/CodegenDriver.cpp",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            pkg = cgp.package_compiler_gaps(
                mac_waterfall=mac_waterfall,
                out_dir=td,
                model_name="dit2_noise_pred",
            )
            self.assertEqual(len(pkg["specs"]), 2)
            for sp in pkg["specs"]:
                self.assertTrue(os.path.isfile(sp["spec_md_path"]))
                with open(sp["spec_md_path"], encoding="utf-8") as fh:
                    txt = fh.read()
                # Must contain unticked human sign-off section and NEVER pre-tick `[x]`!
                self.assertIn("## 人类工程师确认 (Human sign-off)", txt)
                self.assertNotIn("- [x]", txt)
                self.assertIn("- [ ]", txt)

            with open(pkg["specs"][0]["spec_md_path"], encoding="utf-8") as fh0:
                spec0 = fh0.read()
            self.assertIn("Int16ConvPatterns.cpp", spec0)
            self.assertIn("ConvAddOp", spec0)
            self.assertIn("reorderByTile", spec0)
            self.assertIn("512", spec0)

            with open(pkg["specs"][1]["spec_md_path"], encoding="utf-8") as fh1:
                spec1 = fh1.read()
            self.assertIn("replay_contract", spec1)


if __name__ == "__main__":
    unittest.main()
