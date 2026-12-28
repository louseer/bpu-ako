#!/usr/bin/env python3
"""Comprehensive unit tests for AKO v3.4 Strategy Upgrades across all 4 modules:
  - Module 1: Compiler `explicit_env` Presets (B1/B2/B3_gated), hard-forbidden guardrails,
              host-env scrubbing, `d -> b -> c` ordering, and spill-gated `HpcContext`.
  - Module 2: Low-overhead `lg x balance` 2D micro-grid (`local` vs `aidi` Wave A + Wave B
              conditional `plan-balance-refine` trigger).
  - Module 3: `summarize_prof.py` & `summarize_opportunities.py` 6-core `AAE` skew +
              exact `exposed_us` (`unit \\ TAE`), and `l2_kb_advisor.py` card retrieval +
              executable negative guard filtering (`blocked_by_guards`).
  - Module 4: Built-in structural BEV patterns wiring + `e1_sensitivity_probe.py` integration
              into `generate_e1_branch_candidates` (`probe-e1` prune & per-branch isolation).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
EQUIV_SCRIPTS_DIR = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-qat-bc-equiv-opt", "scripts"))
for _d in (SCRIPTS_DIR, EQUIV_SCRIPTS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ako_unified_driver as aud  # noqa: E402
import compiler_presets as cp  # noqa: E402
import l2_kb_advisor as l2  # noqa: E402
import summarize_opportunities as so  # noqa: E402
import summarize_prof as sp  # noqa: E402


class TestModule1CompilerPresetsAndOrder(unittest.TestCase):
    def test_b3_conditional_sign_flip_and_l2m_gating(self) -> None:
        # Case A: warp == 0 (known) and L2M == 0 -> enables NATIVE_LOAD_TO_VIEW_DDR=1 & DEV_ENABLE_L2M_WEIGHT=0, NOT L2M_SMART_BUDGET
        sig_no_warp_l2m0 = {
            "warp_known": True,
            "warp_count": 0,
            "baseline_l2m_mb": 0.0,
            "op_count": 7200,
            "conv_count": 30,
        }
        bundle_a = cp.build_compiler_preset_envs(sig_no_warp_l2m0, preset_mode="auto", tier="E0")
        self.assertEqual(bundle_a["b3_enabled"].get("HBDK_NATIVE_LOAD_TO_VIEW_DDR"), "1")
        self.assertEqual(bundle_a["b3_enabled"].get("DEV_ENABLE_L2M_WEIGHT"), "0")
        self.assertNotIn("HBDK_L2M_SMART_BUDGET", bundle_a["b3_enabled"])
        self.assertEqual(bundle_a["b3_enabled"].get("HBDK_ELTWISE_SPLIT_BY_PERF"), "1")
        self.assertEqual(bundle_a["b3_enabled"].get("HBDK_CONV_HW_BALANCE_BROADCAST_SUMIN"), "1")

        # Case B: warp > 0 and L2M = 12 MiB -> MUST NOT enable NATIVE_LOAD_TO_VIEW_DDR=1; enables L2M_SMART_BUDGET & AAE_CACHE
        sig_warp_l2m12 = {
            "warp_known": True,
            "warp_count": 45,
            "baseline_l2m_mb": 12.0,
            "op_count": 10800,
            "conv_count": 50,
        }
        bundle_b = cp.build_compiler_preset_envs(sig_warp_l2m12, preset_mode="auto", tier="E0")
        self.assertNotIn("HBDK_NATIVE_LOAD_TO_VIEW_DDR", bundle_b["b3_enabled"])
        self.assertEqual(bundle_b["b3_enabled"].get("HBDK_L2M_SMART_BUDGET"), "1")
        self.assertEqual(bundle_b["b3_enabled"].get("DEV_B30_ENABLE_AAE_CACHE"), "1")
        self.assertNotIn("DEV_ENABLE_L2M_WEIGHT", bundle_b["b3_enabled"])

    def test_host_env_scrubbing_and_forbidden_blocks(self) -> None:
        host = {
            "PATH": "/usr/bin",
            "HBDK_STALE_FLAG": "99",
            "DEV_B30_STALE": "1",
            "MAX_LAYER_GROUP_SIZE": "12",
        }
        req = {
            "HBDK_POST_DP_LG_COALESCE": "1",
            "DEV_B30_ENABLE_VPU_PREFETCH": "1",  # forbidden
            "HBDK_COMPRESS_ENABLE": "1",         # forbidden
            "HBDK_SOFTMAX_USE_FAST_EXP": "1",    # E1-only blocked on E0
        }
        child, scrubbed, viols = cp.scrub_and_apply_explicit_env(host, req, tier="E0")
        self.assertEqual(scrubbed, ["DEV_B30_STALE", "HBDK_STALE_FLAG", "MAX_LAYER_GROUP_SIZE"])
        self.assertEqual(child["PATH"], "/usr/bin")
        self.assertEqual(child["HBDK_POST_DP_LG_COALESCE"], "1")
        self.assertNotIn("HBDK_STALE_FLAG", child)
        self.assertNotIn("DEV_B30_ENABLE_VPU_PREFETCH", child)
        self.assertNotIn("HBDK_COMPRESS_ENABLE", child)
        self.assertNotIn("HBDK_SOFTMAX_USE_FAST_EXP", child)
        self.assertEqual(len(viols), 3)

        # strict=True raises on forbidden flag
        with self.assertRaises(ValueError):
            cp.scrub_and_apply_explicit_env(host, {"HBDK_COMPRESS_ENABLE": "1"}, strict=True)

    def test_d_to_b_to_c_order_and_spill_gated_hpc(self) -> None:
        scan_doc = {
            "regime": "REGIME_1",
            "ref_hbm_info": {"l2m_mib": 0.0},
            "candidates": [
                {"prefix": "net.s1", "conv_count": 6},
                {"prefix": "net.s2", "conv_count": 6},
                {"prefix": "net.s3", "conv_count": 6},
            ],
        }
        eq_scan = {
            "live_op_counts": {"hbir.conv": 24, "hbir.add": 100},
            "e_cse": {"total_cse_eliminated": 10},
            "e_redund": {"bypassed_redundant_fqs": 2},
            "e_bev_patterns": {
                "homog_separable_1d_count": 3,
                "f16_sat_clip_count": 12,
                "layernorm_pre_transpose_count": 0,
                "concat_flatten_count": 4,
                "zero_keepalive_adds_saved": 0,
                "total_e0_pattern_hits": 19,
            },
            "e_fuse_unlocked_after_cse": {"conv1x1_group_count": 0, "linear_group_count": 0},
        }
        # Low spill occ_doc -> HPC c-layer is gated OFF by default
        low_spill_occ = {"summary": {"ddr_st_act_mb": 0.2, "l1m_peak_mb": 6.4}, "segments": []}
        steps_low = aud.generate_candidates_from_scan(
            scan_doc=scan_doc,
            base_compile_opts={"opt": 2},
            equiv_scan_doc=eq_scan,
            occ_doc=low_spill_occ,
        )
        self.assertFalse(any(s["layer"] == "c" for s in steps_low))
        # Built-in BEV E0 passes auto-activated in d-layer step
        self.assertTrue(steps_low[0]["equiv_spec"]["enable_homog_separable_1d"])
        self.assertTrue(steps_low[0]["equiv_spec"]["enable_f16_sat_clip_bypass"])
        self.assertTrue(steps_low[0]["equiv_spec"]["enable_concat_flatten"])
        self.assertFalse(steps_low[0]["equiv_spec"]["enable_layernorm_pre_transpose"])

        # High spill occ_doc -> HPC c-layer enabled, ordered AFTER b-layer (`d -> b -> c`), capped at top-2
        high_spill_occ = {"summary": {"ddr_st_act_mb": 8.5, "l1m_peak_mb": 3.8}, "segments": []}
        steps_hi = aud.generate_candidates_from_scan(
            scan_doc=scan_doc,
            base_compile_opts={"opt": 2},
            equiv_scan_doc=eq_scan,
            occ_doc=high_spill_occ,
        )
        layers = [s["layer"] for s in steps_hi]
        self.assertLess(max(i for i, x in enumerate(layers) if x == "d"), min(i for i, x in enumerate(layers) if x == "b"))
        self.assertLess(max(i for i, x in enumerate(layers) if x == "b"), min(i for i, x in enumerate(layers) if x == "c"))
        self.assertEqual(len([s for s in steps_hi if s["layer"] == "c"]), 2)


class TestModule2MicroGridAndWaveB(unittest.TestCase):
    def test_aidi_wave_a_microgrid_and_supergraph_lg28(self) -> None:
        sig_super = {"op_count": 10871, "warp_known": True, "warp_count": 45, "baseline_l2m_mb": 12.0}
        bundle = cp.build_compiler_preset_envs(sig_super, preset_mode="auto")
        wave = aud.build_aidi_microgrid_wave(
            base_equiv_spec={"enable_cse": True},
            base_recipe={"regions": []},
            preset_bundle=bundle,
            signals=sig_super,
            baseline_l2m_mb=12.0,
        )
        self.assertEqual(wave["wave"], "A")
        # 6 base arms + 1 lg=28 arm for >=10k ops
        self.assertEqual(wave["total_arms"], 7)
        lgs = {a["compile_opts_patch"]["max_layer_group_size"] for a in wave["arms"]}
        self.assertEqual(lgs, {60, 36, 28})
        bals = {a["compile_opts_patch"]["balance"] for a in wave["arms"]}
        self.assertEqual(bals, {100, 90})

    def test_wave_b_balance_refine_gating(self) -> None:
        # Case 1: gain 40us <= 2*noise (60us) -> NOT triggered
        skip_res = aud.generate_balance_refine_steps(
            base_equiv_spec={},
            base_recipe={},
            base_compile_opts={"max_layer_group_size": 60, "explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"}},
            bal100_us=30000.0,
            bal90_us=29960.0,
            noise_us=30.0,
        )
        self.assertFalse(skip_res["triggered"])
        self.assertEqual(skip_res["steps"], [])

        # Case 2: gain 500us > 2*noise (60us) -> emits 4 refine points {85, 88, 91, 92}
        trig_res = aud.generate_balance_refine_steps(
            base_equiv_spec={},
            base_recipe={},
            base_compile_opts={"max_layer_group_size": 60, "explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"}},
            bal100_us=30000.0,
            bal90_us=29500.0,
            noise_us=30.0,
            baseline_l2m_mb=0.0,
        )
        self.assertTrue(trig_res["triggered"])
        self.assertEqual([s["compile_opts_patch"]["balance"] for s in trig_res["steps"]], [85, 88, 91, 92])


class TestModule3TriageAaeExposedAndL2Advisor(unittest.TestCase):
    def test_summarize_prof_exposed_us_and_aae_6core_skew(self) -> None:
        # Exact interval subtraction unit test: [0,100) \ ([20,50) U [80,120)) = [0,20) U [50,80) => 50.0 us
        diff = sp.subtract_intervals([(0.0, 100.0)], [(20.0, 50.0), (80.0, 120.0)])
        self.assertAlmostEqual(sp.union_len(diff), 50.0, places=3)

        # Synthetic decoded hwperf JSON with skewed AAE4 (5000 us) vs AAE0..3,5 (500 us)
        decoded_doc = {
            "details": [[
                {"inst_type": "TAE", "start_time (us)": 0.0, "working_time (us)": 2000.0},
                {"inst_type": "Aae0", "start_time (us)": 0.0, "working_time (us)": 500.0},
                {"inst_type": "Aae1", "start_time (us)": 0.0, "working_time (us)": 500.0},
                {"inst_type": "Aae2", "start_time (us)": 0.0, "working_time (us)": 500.0},
                {"inst_type": "Aae3", "start_time (us)": 0.0, "working_time (us)": 500.0},
                {"inst_type": "Aae4", "start_time (us)": 0.0, "working_time (us)": 5000.0},
                {"inst_type": "Aae5", "start_time (us)": 0.0, "working_time (us)": 500.0},
                {"inst_type": "VPU", "start_time (us)": 1500.0, "working_time (us)": 1000.0},
            ]],
            "summary": {"DDR access data": {"DDR bytes per run": 10_000_000, "DDR loaded bytes per run": 7_000_000, "DDR stored bytes per run": 3_000_000}},
        }
        with tempfile.TemporaryDirectory() as td:
            dec_p = os.path.join(td, "r1.json")
            out_prof = os.path.join(td, "prof.txt")
            out_json = os.path.join(td, "prof_summary.json")
            with open(dec_p, "w", encoding="utf-8") as fh:
                json.dump(decoded_doc, fh)
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "summarize_prof.py"),
                    "--decoded", dec_p,
                    "--defined-bytes", "5000000",
                    "--out-prof", out_prof,
                    "--out-json", out_json,
                ],
                check=True,
                capture_output=True,
            )
            with open(out_json, encoding="utf-8") as fh:
                ps = json.load(fh)
            c0 = ps["core0"]
            # AAE4 runs [0, 5000), TAE runs [0, 2000) -> exposed AAE = 3000.0 us
            self.assertAlmostEqual(c0["exposed_us"]["AAE"], 3000.0, places=1)
            # VPU runs [1500, 2500), TAE [0, 2000) -> exposed VPU = 500.0 us
            self.assertAlmostEqual(c0["exposed_us"]["VPU"], 500.0, places=1)
            # Skew = 5000 / median(500,500,500,500,500,5000) = 5000 / 500 = 10.0
            self.assertAlmostEqual(c0["aae_skew_ratio"], 10.0, places=2)

            # Triage must emit high-priority `AAE-skew` opportunity
            opps = so.identify_opportunities(prof_summary=ps, decoded_doc=decoded_doc, round_num=1, backend="qat_bc")
            self.assertTrue(any(o["type"] == "AAE-skew" for o in opps))
            aae_opp = next(o for o in opps if o["type"] == "AAE-skew")
            self.assertIn("DEV_B30_DISABLE_WARP_SPLIT_AT_HW=0", aae_opp["hypothesis"])

    def test_l2_kb_advisor_retrieval_and_negative_guard_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kc = os.path.join(td, "knowledge_cards")
            os.makedirs(kc, exist_ok=True)
            idx = {
                "schema_version": "ako-knowledge-cards-index-v1",
                "families": {
                    "dt_family": {"related_families": ["transformer_sdpa"]},
                    "generic_bpu": {"related_families": []},
                },
                "models": {
                    "1204T1_dt_stage12": {"family": "dt_family", "group": "dt_stage12", "aliases": ["dt_stage12"]},
                },
                "cards": [
                    {
                        "id": "CAND-WARP-01",
                        "kind": "candidate_cards",
                        "origin": "staging_L2",
                        "title": "DEV_B30_DISABLE_WARP_SPLIT_AT_HW=0 balances 6 AAE cores",
                        "families": ["dt_family"],
                        "model_groups": ["dt_stage12"],
                        "tags": ["vpu_warp", "schedule_balance"],
                        "platforms": ["J6P"],
                        "evidence_level": "A",
                        "env_values": {"DEV_B30_DISABLE_WARP_SPLIT_AT_HW": "0"},
                        "observed_effect": "-1.24 ms",
                    },
                    {
                        "id": "neg-84992f434637",
                        "kind": "negative_patterns",
                        "origin": "staging_L2",
                        "title": "neg-native-load-view-ddr-vpu-warp-tile-blowup",
                        "families": ["dt_family"],
                        "tags": ["vpu_warp"],
                        "platforms": ["J6P"],
                        "guard_recommendation": "Disable HBDK_NATIVE_LOAD_TO_VIEW_DDR (=0) on models with b30vpu.warp",
                    },
                    {
                        "id": "neg-e8755f7443bc",
                        "kind": "negative_patterns",
                        "origin": "staging_L2",
                        "title": "neg-e1b-low-balance-l1m-saturation",
                        "families": ["dt_family"],
                        "tags": ["schedule_balance"],
                        "platforms": ["J6P"],
                        "guard_recommendation": "Never set balance < 80 on L2M=0 models",
                    },
                ],
            }
            with open(os.path.join(kc, "index.json"), "w", encoding="utf-8") as fh:
                json.dump(idx, fh)

            sig = {"warp_count": 45, "warp_known": True, "baseline_l2m_mb": 0.0, "aae_skew_ratio": 6.5}
            advice = l2.advise_from_l2_kb(
                kb_dir=td, model_name="1204T1_dt_stage12", platform="J6P", bottlenecks=["AAE-skew"], signals=sig
            )
            self.assertTrue(advice["available"])
            self.assertEqual(advice["family"], "dt_family")
            self.assertEqual(advice["positive_cards"][0]["id"], "CAND-WARP-01")

            raw_steps = [
                {
                    "step_id": 1,
                    "tier": "E0",
                    "name": "good_b1_step",
                    "compile_opts_patch": {"balance": 90, "explicit_env": {"DEV_B30_DISABLE_WARP_SPLIT_AT_HW": "0"}},
                },
                {
                    "step_id": 2,
                    "tier": "E0",
                    "name": "bad_native_load_with_warp",
                    "compile_opts_patch": {"explicit_env": {"HBDK_NATIVE_LOAD_TO_VIEW_DDR": "1"}},
                },
                {
                    "step_id": 3,
                    "tier": "E0",
                    "name": "bad_low_balance_l2m0",
                    "compile_opts_patch": {"balance": 20, "explicit_env": {"DEV_B30_DISABLE_WARP_SPLIT_AT_HW": "0"}},
                },
                {
                    "step_id": 4,
                    "tier": "E0",
                    "name": "bad_vpu_prefetch",
                    "compile_opts_patch": {"explicit_env": {"DEV_B30_ENABLE_VPU_PREFETCH": "1"}},
                },
            ]
            kept, blocked = l2.filter_steps_with_l2_guards(raw_steps, advice, signals=sig)
            self.assertEqual([s["name"] for s in kept], ["good_b1_step"])
            self.assertEqual(kept[0]["l2_supporting_cards"][0]["id"], "CAND-WARP-01")
            self.assertEqual(
                {s["name"] for s in blocked},
                {"bad_native_load_with_warp", "bad_low_balance_l2m0", "bad_vpu_prefetch"},
            )


class TestModule4E1ProbeIntegration(unittest.TestCase):
    def test_e1_branch_candidates_consume_probe_pruning_and_isolation(self) -> None:
        eq_scan = {
            "e1_opportunities": {
                "resize_conv1x1_count": 6,
                "decomposed_rmsnorm_count": 8,
                "mixed_out_fq_extra_conv_groups": 0,
                "mixed_out_fq_extra_linear_groups": 0,
                "f16_mul_roundtrip_count": 16,
            }
        }
        probe_doc = {
            "passes": {
                # Global failed, but isolation saved `dynamic` & `road_structure` while excluding toxic `god`
                "e1_commute": {
                    "global_eval": {"verdict": "PRUNE_EARLY", "min_cos": 0.9866},
                    "isolation": {
                        "safe_allow_prefixes": ["head.dynamic", "head.road_structure"],
                        "toxic_deny_prefixes": ["head.god"],
                        "combined_eval": {"min_cos": 0.9997},
                        "combined_verdict": "PASS_HIGH_CONF",
                    },
                },
                # Totally toxic across all branches -> must be PRUNED from E1 queue!
                "e1_rmsnorm": {
                    "global_eval": {"verdict": "PRUNE_EARLY", "min_cos": 0.9810},
                    "isolation": {
                        "safe_allow_prefixes": [],
                        "toxic_deny_prefixes": ["enc.0", "enc.1"],
                        "combined_eval": None,
                        "combined_verdict": "PRUNE_EARLY",
                    },
                },
                # High-confidence pass -> kept globally
                "e1_f16_mul_roundtrip": {
                    "global_eval": {"verdict": "PASS_HIGH_CONF", "min_cos": 0.99999},
                    "isolation": None,
                },
            }
        }
        steps = aud.generate_e1_branch_candidates(
            base_equiv_spec={"enable_cse": True},
            base_recipe={"regions": []},
            equiv_scan_doc=eq_scan,
            e1_probe_doc=probe_doc,
        )
        names = [s["name"] for s in steps]
        self.assertEqual(names, ["e1_resize_conv_commutation", "e1_f16_mul_roundtrip_elim"])
        comm = steps[0]
        self.assertEqual(
            comm["equiv_spec_patch"]["e1_allow_mod_prefixes_by_pass"]["e1_commute"],
            ["head.dynamic", "head.road_structure"],
        )
        self.assertEqual(
            comm["equiv_spec_patch"]["e1_deny_mod_prefixes_by_pass"]["e1_commute"],
            ["head.god"],
        )

    def test_debug_false_occ_0tops_cliff_and_warp_batch_and_adj_subprefix(self) -> None:
        # 1) Arrange: debug=False decoded_doc (`details=[[]]`) + ACU occ_doc with a 557 us 0-TOPS
        #    TAE cliff at [12676, 13233] us and 60 fragmented AAE micro-launches (total AAE < 400 us!)
        decoded_empty = {"details": [[]]}
        occ_events = [
            [2, 0, 0.0, 12676.0, 1],       # TAE busy before cliff
            [2, 0, 13233.0, 45755.0, 2],   # TAE busy after cliff
            [0, 0, 12680.0, 12980.0, 3],   # LOAD during cliff
            [5, 0, 12700.0, 13150.0, 4],   # TRANS during cliff
        ]
        for k in range(60):
            st = 12685.0 + k * 8.0
            occ_events.append([6, 0, st, st + 3.0, 100 + k])  # 60 tiny AAE launches (180 us total < 300 us!)
        occ_doc = {
            "units": ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS", "AAE"],
            "events": occ_events,
            "vpu_breakdown": [{"kernel": "Warp2dSI16", "calls": 34, "union_us": 2022.8}],
            "summary": {
                "latency_us": 45754.8,
                "l1m_avg_mb": 3.32,
                "l1m_peak_mb": 7.61,
                "ddr_st_act_mb": 144.2,
                "unit_busy_us": {
                    "LOAD": 11000.0,
                    "STORE": 3679.0,
                    "TAE": 28985.0,
                    "VAE": 21084.0,
                    "VPU": 18383.0,
                    "TRANS": 9288.0,
                    "AAE": 180.0,
                },
            },
            "segments": [],
        }

        # Act: run outer-loop triage with empty prof_summary + debug=False decoded + occ_doc
        opps = so.identify_opportunities(
            prof_summary={},
            occ_doc=occ_doc,
            decoded_doc=decoded_empty,
            backend="qat_bc",
        )
        cliff_opps = [o for o in opps if o["type"] == "TAE-cliff-0tops"]
        self.assertEqual(len(cliff_opps), 1)
        self.assertIn("12.68~13.23ms", cliff_opps[0]["location"])
        self.assertTrue(any("E-WARP-BATCH" in lv for lv in cliff_opps[0]["candidate_layers"]))

        # 2) Arrange & Act: plan-qat-bc candidate generation with seeded CSE/REDUND + E-WARP-BATCH +
        #    CONTAINS_WARP_HOIST_REQUIRED parent drilled down to pure-Conv `*.extra_encoder`
        scan_doc = {
            "regime": "REGIME_1",
            "ref_hbm_info": {"l2m_mib": 12.0},
            "top_candidates": [
                {
                    "mod_prefix": "task_bev_encoder.temporal_fusion.dynamic",
                    "eligible": True,
                    "conv2d": 7,
                    "flags": ["CONTAINS_WARP_HOIST_REQUIRED"],
                    "warp_adjacent_pure_conv_subregions": [
                        {
                            "mod_prefix": "task_bev_encoder.temporal_fusion.dynamic.extra_encoder",
                            "conv2d": 4,
                            "recommended_memory": "L1M",
                        }
                    ],
                }
            ],
        }
        eq_scan = {
            "live_op_counts": {"hbir.conv": 350, "hbir.warp": 6},
            "e_cse": {"total_cse_eliminated": 0},
            "e_redund": {"bypassed_redundant_fqs": 0},
            "e_bev_patterns": {
                "homog_separable_1d_count": 0,
                "f16_sat_clip_count": 0,
                "layernorm_pre_transpose_count": 0,
                "concat_flatten_count": 0,
                "zero_keepalive_adds_saved": 0,
                "warp_batch_fusion_count": 1,
                "warp_batch_branches_saved": 3,
                "total_e0_pattern_hits": 3,
            },
            "e_fuse_unlocked_after_cse": {"conv1x1_group_count": 0, "linear_group_count": 0},
        }
        seed_recipe = {
            "source_model_id": "prior_champ",
            "source_tier": "e0",
            "equiv_spec": {"enable_cse": True, "enable_redundancy_elim": True},
            "hpc_recipe": {"regions": []},
            "compile_opts_patch": {},
        }
        steps = aud.generate_candidates_from_scan(
            scan_doc=scan_doc,
            base_compile_opts={"opt": 2},
            equiv_scan_doc=eq_scan,
            seed_recipe_doc=seed_recipe,
            occ_doc=occ_doc,
        )
        d_warp = [s for s in steps if s["name"] == "e0_warp_batch_fusion"]
        self.assertEqual(len(d_warp), 1)
        self.assertTrue(d_warp[0]["equiv_spec"]["enable_warp_batch_fusion"])

        c_steps = [s for s in steps if s["layer"] == "c"]
        self.assertEqual(len(c_steps), 1)
        reg0 = c_steps[0]["recipe"]["regions"][0]
        self.assertEqual(reg0["prefix"], "task_bev_encoder.temporal_fusion.dynamic.extra_encoder")
        self.assertEqual(reg0["memory"], "L1M")


if __name__ == "__main__":
    unittest.main()
