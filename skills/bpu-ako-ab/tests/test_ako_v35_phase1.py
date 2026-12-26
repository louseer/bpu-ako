#!/usr/bin/env python3
"""TDD unit tests for AKO v3.5r2 Phase 1:
  1. `mac_efficiency_waterfall.py` (R-03):
     - 3-tier hardware MAC peak denominators (`si8_si8`, `si16_si8` I16F, `si16_si16` I16FW).
     - Disjoint timeline partition + Shapley `1/k` concurrency apportionment.
     - Explicit `L_pure_bubble_us` preservation under overlapping non-TAE engines.
     - Exact microsecond conservation (`ideal + sum(factors) == span_us` within 1e-6 us) for both
       1-core and 4-core (with tail skew + SYNC) workloads.
     - B30 `getKhwc()` geometry alignment alert & `gap-seed-i16f-hilo-weight-reuse` detection.
  2. `compiler_presets.py` v3.5r2 (R-02 & R-04):
     - `KNOWN_BARE_COMPILER_ENVS` scrubbed from host env and hashed into compile cache bucket.
     - `PAIRWISE_MUTEX_RULES` preventing `NATIVE_LOAD=1 + RESHAPE_PRESERVE=1`,
       `SPLIT_DISJOINT_LOAD=1 + MLP_POST_SPLIT_FUSE_QUANT=1`, and `core_num>1 + GenFusion>0`.
     - Adaptive `B2_LARGE_LG_FUSION` (`>2800` op SDPA -> `GenFusion=1` + `HOIST_MIN_COMPUTE_OPS=120`;
       `L2M=0` large BEV at `lg>=60` skips auto-generic fusion).
     - Numeric forbidden checks (`HBDK_SCHED_L1M_TIGHT_RETRY >= 2`, `MAX_LAYER_GROUP_SIZE > 100`,
       `HBDK_MIX_SOFTMAX_SPLIT_TAIL=1`) and expanded `E1_ONLY_ENV_KEYS`.
     - `probe_supported_compiler_envs` & `filter_env_for_toolchain` dropping unsupported keys cleanly.
  3. `summarize_opportunities.py`:
     - Emits `TAE-geom-pad` and `multicore-sync` opportunities when fed `mac_waterfall`.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AKO_SCRIPTS = os.path.join(SKILL_ROOT, "scripts")
HWPERF_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-hwperf-analyzer", "scripts"))
HPC_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-qat-bc-hpc-opt", "scripts"))
for _d in (AKO_SCRIPTS, HWPERF_SCRIPTS, HPC_SCRIPTS):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import compiler_presets as cp  # noqa: E402
import mac_efficiency_waterfall as mew  # noqa: E402
import summarize_opportunities as so  # noqa: E402


class TestPhase1MacEfficiencyWaterfall(unittest.TestCase):
    def test_exact_shapley_apportionment_and_pure_bubble_preservation(self) -> None:
        # TAE runs [0, 400). Idle window is [400, 1000) -> 600 us total idle.
        # Inside [400, 1000):
        #   - LOAD runs [400, 700)  (overlaps VPU on [500, 700))
        #   - VPU  runs [500, 800)  (overlaps LOAD on [500, 700))
        #   - [800, 1000) has NO active engine -> exact 200.0 us pure bubble!
        # Shapley 1/k shares:
        #   - [400, 500): LOAD alone -> +100 us LOAD
        #   - [500, 700): LOAD + VPU -> +100 us LOAD, +100 us VPU
        #   - [700, 800): VPU alone  -> +100 us VPU
        #   => LOAD=200.0, VPU=200.0, pure_bubble=200.0, sum=600.0 us!
        l1_payload = {
            "chip_spec": {"chip_key": "j6p", "freq_hz": 1_500_000_000},
            "n_cores": 1,
            "latency_us": 1000.0,
            "node_start": 0.0,
            "node_end": 1000.0,
            "units": ["LOAD", "STORE", "TAE", "VPU"],
            "seg_order": ["seg0"],
            "segments": [
                {
                    "seg": "seg0",
                    "seg_idx": 0,
                    "tae_dtype": "int8",
                    "start": 0.0,
                    "end": 1000.0,
                    "busy_total": [800.0],
                    "unit_busy_total": [{"LOAD": 300.0, "STORE": 0.0, "TAE": 400.0, "VPU": 300.0}],
                    "ops_core": [49.152 * 1e6 * 250.0],  # exact 250.0 us ideal at 49.152 TOPS
                    "ops_wholechip": 49.152 * 1e6 * 250.0,
                }
            ],
            "events": [
                {"core": 0, "unit": 2, "seg": 0, "start": 0.0, "end": 400.0, "op": "conv2d"},
                {"core": 0, "unit": 0, "seg": 0, "start": 400.0, "end": 700.0, "op": "load"},
                {"core": 0, "unit": 3, "seg": 0, "start": 500.0, "end": 800.0, "op": "softmax"},
            ],
        }
        l2_payload = {
            "summary": {
                "ddr_ld_act_mb": 25.0,
                "ddr_ld_wt_mb": 75.0,
                "ddr_ld_total_mb": 100.0,  # 25% of LOAD is activation spill -> 50 us spill
                "ddr_st_act_mb": 0.0,
                "ddr_st_total_mb": 10.0,
            }
        }

        wf = mew.analyze_mac_waterfall(l1_payload, l2_payload)
        wc = wf["whole_chip"]
        self.assertAlmostEqual(wc["span_us"], 1000.0, places=4)
        self.assertAlmostEqual(wc["ideal_mac_us"], 250.0, places=3)
        self.assertAlmostEqual(wc["pure_bubble_us"], 200.0, places=4)
        self.assertAlmostEqual(wc["exposed_breakdown_us"]["LOAD"], 200.0, places=4)
        self.assertAlmostEqual(wc["exposed_breakdown_us"]["VPU"], 200.0, places=4)
        self.assertAlmostEqual(wc["exposed_breakdown_us"]["PURE_BUBBLE"], 200.0, places=4)

        fac = wc["factors_us"]
        self.assertAlmostEqual(fac["L_tae_geom_pad"], 150.0, places=3)       # 400 - 250
        self.assertAlmostEqual(fac["L_spill_recompute"], 50.0, places=3)     # 200 * 0.25
        self.assertAlmostEqual(fac["L_exposed_non_tae_non_spill"], 550.0, places=3)  # (200-50) + 200 + 200 bubble
        self.assertAlmostEqual(fac["L_multicore_sync_skew"], 0.0, places=5)
        # Strict microsecond conservation identity
        reconstructed = wc["effective_ideal_mac_us"] + sum(fac.values())
        self.assertAlmostEqual(reconstructed, wc["span_us"], places=5)

    def test_three_tier_quant_denominators_including_i16fw_and_multicore_conservation(self) -> None:
        # 4-core 1.5 GHz J6P: per-core I16FW (si16 x si16) peak = 8.192 * 1.5 = 12.288 TOPS/core
        # Whole-chip 4-core I16FW peak = 49.152 TOPS -> 4.9152e10 ops = 1000.0 us ideal!
        peaks = mew.compute_three_tier_tops(freq_ghz=1.5, n_cores=1)
        self.assertAlmostEqual(peaks["int8"], 49.152, places=3)
        self.assertAlmostEqual(peaks["i16f"], 24.576, places=3)
        self.assertAlmostEqual(peaks["i16fw"], 12.288, places=3)

        # 4-core timeline with tail skew (core0=1200us, core1..3=1000us -> mean=1050us, tail_skew=150us)
        # and explicit SYNC unit on [800, 950)
        events = []
        for c, end_t in enumerate([1200.0, 1000.0, 1000.0, 1000.0]):
            events.append({"core": c, "unit": 0, "seg": 0, "start": 0.0, "end": 600.0, "op": "conv"})
            events.append({"core": c, "unit": 1, "seg": 0, "start": 600.0, "end": end_t, "op": "sync"})
        l1_mc = {
            "chip_spec": {"chip_key": "j6p", "freq_hz": 1_500_000_000},
            "n_cores": 4,
            "latency_us": 1200.0,
            "node_start": 0.0,
            "node_end": 1200.0,
            "units": ["TAE", "SYNC"],
            "seg_order": ["attn"],
            "segments": [
                {
                    "seg": "attn",
                    "seg_idx": 0,
                    "tae_dtype": "i16fw",
                    "start": 0.0,
                    "end": 1200.0,
                    "busy_total": [1200.0, 1000.0, 1000.0, 1000.0],
                    "unit_busy_total": [
                        {"TAE": 600.0, "SYNC": 600.0},
                        {"TAE": 600.0, "SYNC": 400.0},
                        {"TAE": 600.0, "SYNC": 400.0},
                        {"TAE": 600.0, "SYNC": 400.0},
                    ],
                    "ops_core": [12.288 * 1e6 * 400.0] * 4,  # 400.0 us ideal per core under I16FW!
                    "ops_wholechip": 12.288 * 1e6 * 400.0 * 4,
                }
            ],
            "events": events,
        }
        wf = mew.analyze_mac_waterfall(l1_mc)
        wc = wf["whole_chip"]
        self.assertAlmostEqual(wc["ideal_mac_us"], 400.0, places=3)
        # Tail skew = 1200 - 1050 = 150 us; mean SYNC exposed = (600+400+400+400)/4 = 450 us => 600 us total MC loss
        self.assertAlmostEqual(wc["factors_us"]["L_multicore_sync_skew"], 600.0, places=3)
        self.assertAlmostEqual(wc["factors_us"]["L_tae_geom_pad"], 200.0, places=3)
        self.assertAlmostEqual(
            wc["effective_ideal_mac_us"] + sum(wc["factors_us"].values()),
            wc["span_us"],
            places=5,
        )

    def test_geom_efficiency_and_i16f_reread_compiler_gap_detection(self) -> None:
        # 1x1x2035x512 token linear has H=1 -> wastes 3/4 of 4H lanes (eff <= 0.26)
        eff_bad = mew.compute_b30_conv_geom_efficiency(h=1, w=2035, k_out=512, c_in=512)
        self.assertLessEqual(eff_bad["best_eff"], 0.26)
        # Reshaped to 55x37 (55*37 == 2035): ceil(55/4)*4=56, ceil(37/16)*16=48 -> eff ~ 0.757 (3x jump!)
        eff_reshaped = mew.compute_b30_conv_geom_efficiency(h=55, w=37, k_out=512, c_in=512)
        self.assertGreater(eff_reshaped["best_eff"], 0.75)

        # Trigger I16F 2x weight reread compiler gap when actual DDR weight load / unique_weight_mb >= 1.35
        l1_min = {
            "chip_spec": {"chip_key": "j6p", "freq_hz": 1_500_000_000},
            "n_cores": 1,
            "latency_us": 5000.0,
            "units": ["TAE", "LOAD"],
            "seg_order": ["noise_pred"],
            "segments": [{
                "seg": "noise_pred", "seg_idx": 0, "tae_dtype": "i16f",
                "start": 0.0, "end": 5000.0, "busy_total": [5000.0],
                "unit_busy_total": [{"TAE": 3000.0, "LOAD": 2500.0}],
                "ops_core": [24.576 * 1e6 * 2000.0], "ops_wholechip": 24.576 * 1e6 * 2000.0,
            }],
            "events": [
                {"core": 0, "unit": 0, "seg": 0, "start": 0.0, "end": 3000.0, "op": "conv"},
                {"core": 0, "unit": 1, "seg": 0, "start": 3000.0, "end": 5000.0, "op": "load"},
            ],
        }
        l2_reread = {"summary": {"ddr_ld_wt_mb": 212.18, "ddr_ld_act_mb": 10.0, "ddr_ld_total_mb": 222.18}}
        wf = mew.analyze_mac_waterfall(l1_min, l2_reread, unique_weight_mb=107.49)
        gap_ids = [g["gap_id"] for g in wf["detected_compiler_gaps"]]
        self.assertIn("gap-seed-i16f-hilo-weight-reuse", gap_ids)


class TestPhase1CompilerPresetsV35R2(unittest.TestCase):
    def test_bare_compiler_envs_scrubbing_and_cache_hash_distinction(self) -> None:
        host = {
            "PATH": "/usr/bin",
            "CODEGEN_MAX_TILING_NUM": "99999",
            "MAX_SYNC_LAYERS": "30",
            "MIX_SOFTMAX_VAE_RATIO": "9",
        }
        child, scrubbed, viols = cp.scrub_and_apply_explicit_env(
            host,
            {"CODEGEN_MAX_TILING_NUM": "12000"},
            tier="E0",
        )
        self.assertIn("CODEGEN_MAX_TILING_NUM", scrubbed)
        self.assertIn("MAX_SYNC_LAYERS", scrubbed)
        self.assertIn("MIX_SOFTMAX_VAE_RATIO", scrubbed)
        self.assertEqual(child["CODEGEN_MAX_TILING_NUM"], "12000")
        self.assertNotIn("MAX_SYNC_LAYERS", child)
        self.assertEqual(viols, [])

        # Cache hash helper MUST distinguish bare compiler env changes (R-04)
        h1 = cp.compute_compiler_env_cache_tag({"CODEGEN_MAX_TILING_NUM": "6000"})
        h2 = cp.compute_compiler_env_cache_tag({"CODEGEN_MAX_TILING_NUM": "24000"})
        self.assertNotEqual(h1, h2)
        self.assertTrue(h1.startswith("_env"))

    def test_pairwise_mutex_and_numeric_forbidden_guards(self) -> None:
        # 1. Numeric forbidden: TIGHT_RETRY=2, MAX_LAYER_GROUP_SIZE=120, MIX_SOFTMAX_SPLIT_TAIL=1
        viols, clean = cp.validate_explicit_env(
            {
                "HBDK_SCHED_L1M_TIGHT_RETRY": "2",
                "MAX_LAYER_GROUP_SIZE": "120",
                "HBDK_MIX_SOFTMAX_SPLIT_TAIL": "1",
                "MIX_SOFTMAX_DETECT": "1",  # E1-only on E0!
                "HBDK_SCHED_L1M_TIGHT_RETRY_OK": "1",
            },
            tier="E0",
        )
        blocked_keys = {v["env"] for v in viols}
        self.assertEqual(
            blocked_keys,
            {"HBDK_SCHED_L1M_TIGHT_RETRY", "MAX_LAYER_GROUP_SIZE", "HBDK_MIX_SOFTMAX_SPLIT_TAIL", "MIX_SOFTMAX_DETECT"},
        )
        self.assertEqual(clean, {"HBDK_SCHED_L1M_TIGHT_RETRY_OK": "1"})

        # 2. Pairwise mutex resolution (R-02):
        #    NATIVE_LOAD=1 + RESHAPE_PRESERVE=1 cannot stay active in the same bundle;
        #    SPLIT_DISJOINT_LOAD=1 + MLP_POST_SPLIT_FUSE_QUANT=1 cannot stay active together;
        #    core_num=4 blocks POST_SPLIT_GENERIC_FUSION=8!
        resolved, mutex_notes = cp.resolve_pairwise_env_mutexes(
            {
                "HBDK_NATIVE_LOAD_TO_VIEW_DDR": "1",
                "HBDK_RESHAPE_PRESERVE_USER_LAYOUT": "1",
                "HBDK_SPLIT_DISJOINT_LOAD_SLICES": "1",
                "HBDK_MLP_POST_SPLIT_FUSE_QUANT": "1",
                "HBDK_POST_SPLIT_GENERIC_FUSION": "8",
            },
            core_num=4,
        )
        self.assertFalse(
            resolved.get("HBDK_NATIVE_LOAD_TO_VIEW_DDR") == "1"
            and resolved.get("HBDK_RESHAPE_PRESERVE_USER_LAYOUT") == "1"
        )
        self.assertFalse(
            resolved.get("HBDK_SPLIT_DISJOINT_LOAD_SLICES") == "1"
            and resolved.get("HBDK_MLP_POST_SPLIT_FUSE_QUANT") == "1"
        )
        self.assertNotIn("HBDK_POST_SPLIT_GENERIC_FUSION", resolved)
        self.assertEqual(len(mutex_notes), 3)

    def test_adaptive_large_lg_fusion_and_toolchain_binary_filter(self) -> None:
        # Large SDPA (>2800 ops) -> GenFusion capped at "1" + HOIST_MIN_COMPUTE_OPS="120"
        sdpa_env = cp.build_large_lg_fusion_envs(
            {"op_count": 6200, "family": "transformer_sdpa", "baseline_l2m_mb": 12.0, "core_num": 1}
        )
        self.assertEqual(sdpa_env["HBDK_POST_SPLIT_GENERIC_FUSION"], "1")
        self.assertEqual(sdpa_env["HBDK_POST_SPLIT_HOIST_MIN_COMPUTE_OPS"], "120")

        # L2M=0 >3000-op BEV at lg=60 -> skips POST_SPLIT_GENERIC_FUSION (`neg-43c019394df7`)
        bev_l2m0 = cp.build_large_lg_fusion_envs(
            {"op_count": 4500, "family": "bev_warp", "baseline_l2m_mb": 0.0, "max_layer_group_size": 60, "core_num": 1}
        )
        self.assertNotIn("HBDK_POST_SPLIT_GENERIC_FUSION", bev_l2m0)

        # Toolchain binary filter drops unknown flags cleanly
        with tempfile.TemporaryDirectory() as td:
            fake_so = os.path.join(td, "libHBDKPythonCAPI.so")
            with open(fake_so, "wb") as fh:
                fh.write(b"\x00HBDK_POST_DP_LG_COALESCE\x00DEV_B30_ENABLE_OUT_OF_ORDER_LOAD\x00CODEGEN_MAX_TILING_NUM\x00")
            probe = cp.probe_supported_compiler_envs(hbdk4_pkg_dir=td)
            self.assertTrue(probe["authoritative"])
            eff, dropped = cp.filter_env_for_toolchain(
                {
                    "HBDK_POST_DP_LG_COALESCE": "1",
                    "CODEGEN_MAX_TILING_NUM": "12000",
                    "HBDK_NONEXISTENT_FUTURE_FLAG": "1",
                },
                probe,
            )
            self.assertEqual(eff, {"HBDK_POST_DP_LG_COALESCE": "1", "CODEGEN_MAX_TILING_NUM": "12000"})
            self.assertEqual(dropped, ["HBDK_NONEXISTENT_FUTURE_FLAG"])


class TestPhase1TriageWaterfallIntegration(unittest.TestCase):
    def test_opportunities_emit_tae_geom_pad_and_multicore_sync(self) -> None:
        prof = {
            "span_us": 10000.0,
            "core0": {
                "span_us": 10000.0,
                "unit_pct": {"TAE": 65.0, "LDDR": 20.0, "STORE": 10.0},
                "unit_busy_us": {"TAE": 6500.0, "LDDR": 2000.0, "STORE": 1000.0},
                "exposed_us": {"LDDR": 800.0, "STORE": 300.0},
            },
        }
        waterfall = {
            "schema_version": "ako-mac-waterfall-v1",
            "n_cores": 4,
            "whole_chip": {
                "span_us": 10000.0,
                "ideal_mac_us": 2800.0,
                "effective_mac_util_pct": 28.0,
                "factors_us": {
                    "L_tae_geom_pad": 3700.0,
                    "L_spill_recompute": 400.0,
                    "L_exposed_non_tae_non_spill": 1200.0,
                    "L_multicore_sync_skew": 1900.0,
                },
            },
            "top_hotspots": [
                {
                    "rank": 1,
                    "seg": "dit.blocks.0",
                    "mod_prefix": "dit.blocks.0",
                    "loss_us": 950.0,
                    "dominant_factor": "L_tae_geom_pad",
                    "shape_alerts": [{"op": "hbir.linear", "shape": [1, 1, 2035, 512], "geom_eff": 0.25}],
                }
            ],
        }
        opps = so.identify_opportunities(prof_summary=prof, round_num=1, backend="qat_bc", mac_waterfall=waterfall)
        opp_types = {o["type"] for o in opps}
        self.assertIn("TAE-geom-pad", opp_types)
        self.assertIn("multicore-sync", opp_types)


if __name__ == "__main__":
    unittest.main()
