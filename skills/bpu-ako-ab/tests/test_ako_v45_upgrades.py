#!/usr/bin/env python3
"""Unit tests for AKO v4.5 upgrades (PV DT R1-R5 empirical + HBDK4 source-driven)."""
from __future__ import annotations

import os
import sys
import unittest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_TESTS_DIR), "scripts")
_AIDI_SCRIPTS_DIR = os.path.expanduser("~/.claude/skills/aidi-inf-cli/scripts")
for _p in (_SCRIPTS_DIR, _AIDI_SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import aidi_queue_pool as aqp  # noqa: E402
import compiler_gap_packager as cgp  # noqa: E402
import compiler_presets as cp  # noqa: E402
import ir_knob_synthesizer as iks  # noqa: E402
import proxy_slice_screen as pss  # noqa: E402
from fabric.board_fabric import (  # noqa: E402
    compute_e1_drift_correlation,
    plan_adaptive_e1_seed_gate,
    resolve_safe_board_workdir_and_eval_plan,
)
from fabric.compile_fabric import (  # noqa: E402
    AIDI_ELASTIC_GIANT_CORES,
    AIDI_GIANT_TIER_CORES,
    AIDI_TIER_SIZES,
    CompileJobSpec,
    DEFAULT_OMP_STACKSIZE,
    DEFAULT_STACK_ULIMIT_KB,
    estimate_env_compile_multiplier,
    plan_aidi_dual_queue_wave,
)


class TestAkoV45CompilerPresetsAndInheritance(unittest.TestCase):
    def test_b15_l1m_vpu_core_rescued_for_single_core_and_soft_mutex(self) -> None:
        sig = {"core_num": 1, "op_count": 7300, "i16f_ffn_count": 24, "baseline_l2m_mb": 12.0}
        bundle = cp.build_compiler_preset_envs(sig, preset_mode="auto", tier="E0")
        self.assertEqual(bundle["b1_b2_b3"].get("HBDK_MLP_POST_SPLIT_FUSE_QUANT"), "1")
        self.assertEqual(bundle["b1_b2_b3"].get("HBDK_SPLIT_DISJOINT_LOAD_SLICES"), "1")
        self.assertEqual(bundle["b1_b2_b3"].get("HBDK_GENERIC_ADAPTIVE_L1M"), "1")
        self.assertEqual(bundle["b1_b2_b3"].get("DEV_B30_ENABLE_VPU_EXTRA_OP"), "1")
        self.assertEqual(bundle["b1_b2_b3"].get("HBDK_SPLAT_LOAD_TO_CONST_GEN"), "4096")

        # Multi-core still enforces mutex_disjoint_load_vs_mlp_fuse_quant
        resolved_mc, _ = cp.resolve_pairwise_env_mutexes(
            {"HBDK_SPLIT_DISJOINT_LOAD_SLICES": "1", "HBDK_MLP_POST_SPLIT_FUSE_QUANT": "1"},
            core_num=2,
        )
        self.assertNotIn("HBDK_SPLIT_DISJOINT_LOAD_SLICES", resolved_mc)

    def test_r5_sigsegv_triple_combo_hard_mutex_and_tight_retry_2_optin(self) -> None:
        resolved, notes = cp.resolve_pairwise_env_mutexes(
            {
                "CODEGEN_MAX_TILING_NUM": "24000",
                "HBDK_POST_DP_LG_COALESCE_MAX_OPS": "1200",
                "HBDK_POST_SPLIT_HOIST_SMALL_INPUTS": "1",
            },
            core_num=1,
        )
        self.assertNotIn("HBDK_POST_SPLIT_HOIST_SMALL_INPUTS", resolved)
        self.assertTrue(any(n["rule"] == "mutex_tiling24k_coalesce1200_hoist_segfault" for n in notes))

        # Tight retry = 2 blocked by default, permitted with explicit opt-in, >2 always blocked
        viols_def, clean_def = cp.validate_explicit_env({"HBDK_SCHED_L1M_TIGHT_RETRY": "2"}, tier="E0")
        self.assertEqual(len(viols_def), 1)
        self.assertNotIn("HBDK_SCHED_L1M_TIGHT_RETRY", clean_def)

        viols_ok, clean_ok = cp.validate_explicit_env(
            {"HBDK_SCHED_L1M_TIGHT_RETRY": "2"}, tier="E0", allow_tight_retry_2=True
        )
        self.assertEqual(viols_ok, [])
        self.assertEqual(clean_ok["HBDK_SCHED_L1M_TIGHT_RETRY"], "2")

        viols_3, _ = cp.validate_explicit_env(
            {"HBDK_SCHED_L1M_TIGHT_RETRY": "3"}, tier="E0", allow_tight_retry_2=True
        )
        self.assertEqual(len(viols_3), 1)

    def test_si16_long_q_mix_softmax_guard_and_e0_to_e1_inheritance(self) -> None:
        sig_si16 = {
            "core_num": 1,
            "op_count": 7300,
            "sdpa_pv_dtype": "si16",
            "sdpa_max_q": 2035,
            "baseline_l2m_mb": 12.0,
        }
        b = cp.build_compiler_preset_envs(sig_si16, preset_mode="e1-max-speed", tier="E1")
        self.assertTrue(b["mix_softmax_guard_blocked"])
        self.assertNotIn("MIX_SOFTMAX_DETECT", b["e1_max_speed"])

        e0_champ = {
            "HBDK_MLP_POST_SPLIT_FUSE_QUANT": "1",
            "HBDK_SPLIT_DISJOINT_LOAD_SLICES": "1",
            "HBDK_GENERIC_ADAPTIVE_L1M": "1",
            "HBDK_SCHED_L1M_TIGHT_RETRY": "2",
            "DEV_B30_ENABLE_VPU_EXTRA_OP": "1",
            "HBDK_SPLAT_LOAD_TO_CONST_GEN": "4096",
        }
        clean_e1, audit = cp.merge_e0_champion_with_e1_overlay(
            e0_champ, cp.B_E1_MIX_SOFTMAX_SDPA, core_num=1, signals=sig_si16
        )
        self.assertEqual(audit["dropped_from_e0"], [])
        self.assertTrue(audit["mix_softmax_blocked"])
        self.assertNotIn("MIX_SOFTMAX_DETECT", clean_e1)
        for k, v in e0_champ.items():
            self.assertEqual(clean_e1.get(k), v)
        self.assertEqual(clean_e1.get("HBDK_SDPA_FUSE_MASK_SUMIN"), "1")


class TestAkoV45IrKnobSynthesizer(unittest.TestCase):
    def test_pv_dt_split_k_synthesis_reproduces_1408_1376_1536(self) -> None:
        ffns = [
            *[{"mod": f"ate.blocks.{i}.ffn", "m": 2035, "k": 2048, "dtype_bytes": 2} for i in range(8)],
            *[{"mod": f"dit.blocks.{i}.ffn", "m": 240, "k": 4096, "dtype_bytes": 2} for i in range(16)],
        ]
        plan = iks.synthesize_i16f_split_k_candidates(ffns, l1m_bytes=8 * 1024 * 1024, max_fp24_chunks=3, top_k=3)
        self.assertEqual(set(plan["recommended_values"]), {1408, 1376, 1536})
        for c in plan["candidates"]:
            self.assertLessEqual(c["k_max_chunks"], 3)
            self.assertLess(c["split_k"], 2048)
            self.assertEqual(c["split_k"] % 32, 0)

    def test_sdpa_unfold_and_warp_coverage(self) -> None:
        uf = iks.synthesize_sdpa_unfold_max_q([60, 240, 960, 2035])
        self.assertIn(256, uf["recommended_thresholds"])
        self.assertNotIn(128, uf["recommended_thresholds"])

        hz = iks.detect_si16_mix_softmax_hazard([{"mod": "ate.0.attn", "q": 2035, "k": 2035, "pv_dtype": "si16"}])
        self.assertTrue(hz["block_mix_softmax"])

        wc = iks.summarize_warp_fast_coverage([4, 16, 32, 64, 64])
        self.assertEqual(wc["warp_fast_hit_c4"], 1)
        self.assertEqual(wc["warp_fast_missed_non_c4"], 4)
        self.assertTrue(wc["compiler_gap_track_b2_warp_blockc"])


class TestAkoV45ProxySliceScreen(unittest.TestCase):
    def test_discover_2block_families_scaled_cos_and_spearman(self) -> None:
        op_mods = []
        for b in range(8):
            op_mods.extend([f"encoder.ate_blocks.{b}.attn"] * 25)
        # Nested unrolled diffusion steps: 2 steps x 8 DiT blocks = 16 equivalent blocks!
        for step in range(2):
            for b in range(8):
                op_mods.extend([f"decoder.noise_pred_net.{step}.blocks.{b}.ffn"] * 30)

        fams = pss.discover_homogeneous_block_families_from_mods(op_mods, slice_blocks=2)
        self.assertEqual(len(fams), 2)
        by_tmpl = {f["canonical_template"]: f for f in fams}
        self.assertEqual(by_tmpl["encoder.ate_blocks"]["proxy_blocks"], [0, 1])
        self.assertEqual(by_tmpl["decoder.noise_pred_net.*.blocks"]["num_blocks"], 16)
        self.assertEqual(by_tmpl["decoder.noise_pred_net.*.blocks"]["proxy_blocks"], [0, 1])
        self.assertAlmostEqual(
            by_tmpl["decoder.noise_pred_net.*.blocks"]["scaled_e1_cos_floor"], 0.999875, places=6
        )

        # Fidelity classification
        self.assertEqual(
            pss.classify_knob_slice_fidelity({"HBDK_I16F_FFN_SPLIT_K_SIZE": "1536"})["fidelity_mode"],
            "high_fidelity",
        )
        self.assertEqual(
            pss.classify_knob_slice_fidelity({"HBDK_I16F_CONV_WEIGHT_REUSE": "1"})["fidelity_mode"],
            "prune_severe_only",
        )
        self.assertEqual(
            pss.classify_knob_slice_fidelity({"CODEGEN_MAX_TILING_NUM": "24000"})["fidelity_mode"],
            "whole_graph_required",
        )

        # Ranking & Spearman correlation
        base = {"ate_2blk": {"latency_us": 4000.0, "scaled_e1_cos_floor": 0.99975, "weight": 4.0}}
        cands = [
            {"label": "tok2d_e0", "changed_envs": {"HBDK_MLP_POST_SPLIT_FUSE_QUANT": "1"}, "slices": {"ate_2blk": {"latency_us": 3700.0, "min_cos": 0.99990}}},
            {"label": "splitk1536", "changed_envs": {"HBDK_I16F_FFN_SPLIT_K_SIZE": "1536"}, "slices": {"ate_2blk": {"latency_us": 3820.0, "min_cos": 0.99985}}},
            {"label": "mix_bad", "changed_envs": {"MIX_SOFTMAX_DETECT": "1"}, "slices": {"ate_2blk": {"latency_us": 4900.0, "min_cos": 0.9960}}},
        ]
        ranked = pss.rank_slice_candidates(base, cands, top_k_for_whole_graph=2, tier="E1")
        self.assertEqual([r["label"] for r in ranked["shortlist"]], ["tok2d_e0", "splitk1536"])
        self.assertEqual([r["label"] for r in ranked["pruned"]], ["mix_bad"])
        self.assertEqual(pss.compute_spearman_correlation([3700, 3820, 4000, 4900], [65.24, 65.59, 66.19, 70.39]), 1.0)


class TestAkoV45AidiAndBoardUpgrades(unittest.TestCase):
    def test_env_multiplier_and_walltime_hard_promotion_to_96c_elastic(self) -> None:
        heavy_env = {
            "HBDK_GENERIC_ADAPTIVE_L1M": "1",
            "HBDK_SCHED_L1M_TIGHT_RETRY": "2",
        }
        mult, reasons = aqp.compute_env_compile_time_multiplier(heavy_env)
        self.assertGreaterEqual(mult, 1.85)
        self.assertEqual(len(reasons), 2)
        self.assertEqual(estimate_env_compile_multiplier(heavy_env), mult)

        # Model with 180m 36C baseline * 1.89 = 340m > 252m -> forced to 110C/96C elastic!
        rec = aqp.recommend_cpu_tier_for_job("dt_stage12_r10-cand", explicit_env=heavy_env)
        self.assertEqual(rec["tier_cpu"], 110)
        self.assertTrue(rec["queue_walltime_kill_risk"])

        spec = CompileJobSpec(
            job_id="pv_r5_sk1408",
            input_path="/tmp/in.bc",
            out_dir="/tmp/out",
            march="nash-p",
            compile_opts={"explicit_env": heavy_env},
            heavy_graph=True,
            est_36c_p90_min=185.0,
            emit_pfir_inline=True,
        )
        plan = plan_aidi_dual_queue_wave([spec], elastic_free_cores=200, project_free_cores=200)
        self.assertEqual(AIDI_TIER_SIZES, (36, 55, 110))
        self.assertEqual(plan[0]["tier_cpu"], AIDI_GIANT_TIER_CORES)
        self.assertEqual(plan[0]["cpu_cores"], AIDI_ELASTIC_GIANT_CORES)
        self.assertTrue(plan[0]["clamped_by_queue_cap"])
        self.assertEqual(plan[0]["queue_pool"], "elastic")
        self.assertTrue(plan[0]["walltime_promoted"])
        self.assertTrue(plan[0]["emit_pfir_inline"])
        self.assertEqual(plan[0]["stack_ulimit_kb"], DEFAULT_STACK_ULIMIT_KB)
        self.assertEqual(plan[0]["omp_stacksize"], DEFAULT_OMP_STACKSIZE)

    def test_board_237_disk_plan_and_adaptive_5seed_drift_forensics(self) -> None:
        # On .237 if /tmp is tight (<1800 MB), fall back to /userdata/oe-skill-test, NEVER /map
        p1 = resolve_safe_board_workdir_and_eval_plan("10.64.32.237", {"/tmp": 900.0, "/userdata": 8000.0, "/map": 99999.0})
        self.assertEqual(p1["remote_workdir"], "/userdata/oe-skill-test/ako_bench")
        self.assertEqual(p1["upload_mode"], "sequential_base_delete_cand")
        self.assertTrue(p1["dedup_shared_inputs"])

        # Borderline 0.999082 triggers unseen reshuffle 404, 505
        g_border = plan_adaptive_e1_seed_gate(0.999082)
        self.assertTrue(g_border["run_unseen_reshuffle"])
        self.assertEqual(g_border["unseen_seeds"], [404, 505])

        # Near-miss 0.997862 triggers constructive drift correlation forensics
        g_miss = plan_adaptive_e1_seed_gate(0.997862)
        self.assertTrue(g_miss["run_drift_correlation"])
        dc = compute_e1_drift_correlation([0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.8, 1.8, 0.2])
        self.assertTrue(dc["constructive_interference"])
        self.assertGreater(dc["drift_cos_alignment"], 0.9)

    def test_out_of_order_load_permanently_removed_and_hard_blocked(self) -> None:
        # Per Feishu TF8Xd7WW9oopZPxyUA9cumggnAc (2026-12-30):
        # DEV_B30_ENABLE_OUT_OF_ORDER_LOAD=1 triggers BPU exception 557 (w/ view_ddr) AND standalone silent hang (all_stage1_dt).
        self.assertNotIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", cp.B1_SAFE_CORE)
        self.assertIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", cp.HARD_FORBIDDEN_ENVS)

        for mode in cp.PRESET_ALIASES:
            b = cp.build_compiler_preset_envs(
                {"core_num": 1, "op_count": 7300, "i16f_ffn_count": 24, "baseline_l2m_mb": 12.0},
                preset_mode=mode,
                tier="E1",
            )
            self.assertNotIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", b["selected_full"])

        viols, clean = cp.validate_explicit_env(
            {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1", "HBDK_POST_DP_LG_COALESCE": "1"},
            tier="E1",
        )
        self.assertEqual([v["env"] for v in viols], ["DEV_B30_ENABLE_OUT_OF_ORDER_LOAD"])
        self.assertNotIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", clean)

        # Explicit "=0" (disabled) remains allowed so callers can force-disable safely
        viols_off, clean_off = cp.validate_explicit_env({"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "0"}, tier="E0")
        self.assertEqual(viols_off, [])
        self.assertEqual(clean_off.get("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD"), "0")

        # Even if a legacy E0 champion carried OOO=1, Stage-4 merge MUST strip it!
        merged, audit = cp.merge_e0_champion_with_e1_overlay(
            {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1", "HBDK_POST_DP_LG_COALESCE": "1"},
            cp.B_E1_SAFE_SDPA,
            core_num=1,
        )
        self.assertNotIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", merged)
        self.assertIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", audit["dropped_from_e0"])

        # L2 guard rules automatically inherit HARD_BLOCK and filter_steps_with_l2_guards blocks it!
        import l2_kb_advisor as l2

        guards = l2.extract_guard_rules(None)
        ooo_rules = [r for r in guards if r.get("env_key") == "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD"]
        self.assertEqual(len(ooo_rules), 1)
        self.assertEqual(ooo_rules[0]["severity"], "HARD_BLOCK")
        kept, blocked = l2.filter_steps_with_l2_guards(
            [
                {
                    "step_id": 1,
                    "tier": "E0",
                    "compile_opts_patch": {
                        "explicit_env": {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1", "HBDK_POST_DP_LG_COALESCE": "1"}
                    },
                },
                {
                    "step_id": 2,
                    "tier": "E0",
                    "compile_opts_patch": {"explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"}},
                },
            ],
            {"guard_rules": guards, "positive_cards": []},
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(blocked), 1)
        self.assertIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", str(blocked[0]["guard_violations"]))

    def test_zero_agent_replay_strips_ooo_and_enforces_stack_and_kb_admission(self) -> None:
        import export_recipes as er
        import repro_runner as rr

        # 1. repro_runner strips DEV_B30_ENABLE_OUT_OF_ORDER_LOAD=1 by default, keeps =0, and allows opt-in audit
        clean, stripped = rr._strip_hard_forbidden_envs(
            {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1", "HBDK_POST_DP_LG_COALESCE": "1"},
            allow_forbidden_env=False,
        )
        self.assertNotIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", clean)
        self.assertEqual(clean.get("HBDK_POST_DP_LG_COALESCE"), "1")
        self.assertEqual([x["env"] for x in stripped], ["DEV_B30_ENABLE_OUT_OF_ORDER_LOAD"])

        clean_off, stripped_off = rr._strip_hard_forbidden_envs({"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "0"})
        self.assertEqual(clean_off.get("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD"), "0")
        self.assertEqual(stripped_off, [])

        clean_optin, stripped_optin = rr._strip_hard_forbidden_envs(
            {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1"}, allow_forbidden_env=True
        )
        self.assertEqual(clean_optin.get("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD"), "1")
        self.assertEqual(stripped_optin, [])

        # 2. export_recipes admission guard blocks OOO=1 by default, permits TIGHT_RETRY=2, allows audit opt-in
        with self.assertRaises(ValueError):
            er._assert_no_hard_forbidden_envs(
                {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1"}, tier="e0", model_id="m_test"
            )
        er._assert_no_hard_forbidden_envs(
            {"HBDK_SCHED_L1M_TIGHT_RETRY": "2", "HBDK_POST_DP_LG_COALESCE": "1"}, tier="e0", model_id="m_test"
        )
        er._assert_no_hard_forbidden_envs(
            {"DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1"}, tier="e0", model_id="m_test", allow_forbidden_env=True
        )

        # 3. Generated standalone .sh wrapper includes stack limit + OMP_STACKSIZE + ALLOW_FORBIDDEN_ENV
        sh = er._render_standalone_sh(
            model_id="m_test",
            tier="e0",
            backend="qat_bc",
            recipe_rel_json="assets/m_test__e0/recipe_resolved.json",
            default_python="python3",
            default_pythonpath="",
            acceptance_status="ACCEPTED",
        )
        self.assertIn("ulimit -s 65536", sh)
        self.assertIn("OMP_STACKSIZE", sh)
        self.assertIn("ALLOW_FORBIDDEN_ENV", sh)

    def test_new_compiler_gap_templates_registered(self) -> None:
        for gid in (
            "gap-i16f-ffn-per-op-splitk-l1m-guard",
            "gap-vpu-warp2d-si16-fast-blockc",
            "gap-codegen-cache-op-scoped-env-key",
        ):
            self.assertIn(gid, cgp.GAP_TEMPLATES)


if __name__ == "__main__":
    unittest.main()
