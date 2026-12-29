#!/usr/bin/env python3
"""TDD Regression Suite for AKO v3.5r2 Post-Implementation Security & Correctness Audit:
  1. [CRITICAL #1] `parse_board_eval_from_result_dict` fails closed on `COMPILED=False`,
     `CORRECT=False`, `median=na`, or non-zero nested `corr[role]["diff_bytes"]` / low `cos`.
  2. [CRITICAL #2] `filter_candidates_l1_pareto` skips 4D dominance pruning (keeping only SHA dedup)
     when static cycle metrics (`tmp7_cycles`) are absent (`0.0`), never pruning micro-grid arms by HBM file size!
  3. [HIGH #3] `bench.sh.tmpl` honors `AKO_BOARD_IP` override instead of hardcoding `plan.json` board.
  4. [HIGH #4 & #8] `compiler_presets` preserves `HBDK_PYTHON` / `HBDK_PYTHONPATH`, rejects shell-injection
     env keys (`HBDK_X='1'; ...`), and blocks non-canonical truthy values (`yes`, `2`, `01`) on forbidden envs.
  5. [HIGH #5] `DeepExploreRunner` extracts real workspace signals (`warp_count > 0`, `L2M=0`) instead of
     fabricating `warp_count=0, L2M=12`.
  6. [HIGH #6] `compiler_gap_packager` reads `evidence_metric` + `hbdk_source_anchor` emitted by
     `mac_efficiency_waterfall` without producing `N/A`.
  7. [HIGH #7] `build_deep_explore_report` escapes `<img src=x onerror=alert(1)>` in JS/HTML rendering,
     and `write_l2_negative_draft_yaml` sanitizes filenames & escapes quotes/newlines.
  8. [HIGH #9] `equiv_passes_mac_shaping` never writes unshaped prefixes into `mac_shaped_prefixes.json`.
  9. [HIGH #10] Stage-3 LOO sequentially strips multiple zero-gain / `NOOP_DEDUP` knobs without re-introducing them.
  10. [HIGH #11] `hotspot_slice_loop.CANDIDATE_SLICE_CONFIGS` uses only valid `Ls*` HpcContext layout names.
  11. [MEDIUM] `mac_efficiency_waterfall` L2 stripped-HBM fallback on multi-core does not fabricate idle cores.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AKO_SCRIPTS = os.path.join(SKILL_ROOT, "scripts")
HWPERF_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-hwperf-analyzer", "scripts"))
EQUIV_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-qat-bc-equiv-opt", "scripts"))
for _d in (AKO_SCRIPTS, HWPERF_SCRIPTS, EQUIV_SCRIPTS):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import build_deep_explore_report as bder  # noqa: E402
import check_gates as cg  # noqa: E402
import compiler_gap_packager as cgp  # noqa: E402
import compiler_presets as cp  # noqa: E402
import hotspot_slice_loop as hsl  # noqa: E402
import mac_efficiency_waterfall as mew  # noqa: E402
from deep_explore import (  # noqa: E402
    BoardEvalResult,
    CheckpointStore,
    CompileArtifact,
    DeepExploreConfig,
    DeepExploreRunner,
    MockBoardEvalBackend,
    MockCompileBackend,
    TrialSpec,
    filter_candidates_l1_pareto,
    write_l2_negative_draft_yaml,
)
from deep_explore.backends import _snapshot_and_restore_solution, _verify_benched_hbm_sha, parse_board_eval_from_result_dict  # noqa: E402


class TestAuditFixesCriticalAndHigh(unittest.TestCase):
    def test_crit1_accuracy_and_compile_gate_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Case A: nested CORR has diff_bytes=4096 and cos=0.500 -> MUST NOT become diff_bytes=0, min_cos=1.0!
            r_bad_acc = os.path.join(td, "bad_acc.txt")
            with open(r_bad_acc, "w", encoding="utf-8") as fh:
                fh.write(
                    "BENCH bench-v2 label=t1 commit=abc seed=101 build=/tmp/b\n"
                    "MOCK=False\n"
                    "COMPILED=True CORRECT=True\n"
                    "LAT_US median=800.0 min=795.0 max=805.0 runs=5 noise_us=5.0\n"
                    "CORR role=main seed=101 files=1 cos=0.500 maxabs=1.2 diff_bytes=4096\n"
                    "DDR_RATIO=1.1 IFACE_CHECK=PASS\n"
                )
            parsed_bad = cg.parse_result(r_bad_acc)
            ev = parse_board_eval_from_result_dict(parsed_bad, {}, trial_id="t1", board_ip="10.64.32.229")
            self.assertEqual(ev.diff_bytes, 4096)
            self.assertAlmostEqual(ev.min_cos, 0.500, places=4)

            # Case B: COMPILED=False, median=na -> MUST raise RuntimeError instead of median_us=0.0!
            r_fail = os.path.join(td, "compile_fail.txt")
            with open(r_fail, "w", encoding="utf-8") as fh:
                fh.write(
                    "BENCH bench-v2 label=t2 commit=abc seed=101 build=/tmp/b\n"
                    "MOCK=False\n"
                    "COMPILED=False CORRECT=False\n"
                    "LAT_US median=na min=na max=na runs=0 noise_us=na\n"
                )
            parsed_fail = cg.parse_result(r_fail)
            with self.assertRaises(RuntimeError):
                parse_board_eval_from_result_dict(parsed_fail, {}, trial_id="t2", board_ip="10.64.32.229")

    def test_crit2_pareto_does_not_prune_by_file_size_when_tmp7_absent(self) -> None:
        # When tmp7_cycles == 0.0 across compiled micro-grid arms, file size differences alone
        # MUST NOT cause Pareto pruning! Only exact SHA duplicates should be skipped.
        arts = [
            CompileArtifact("G_LG60_B100", "b_preset_full", "/tmp/1.hbm", "sha_1", 0.0, 10_000_000, 0, 0.0),
            CompileArtifact("G_LG60_B90", "b_preset_full", "/tmp/2.hbm", "sha_2", 0.0, 10_500_000, 0, 0.0),
            CompileArtifact("G_LG36_B90", "b_preset_full", "/tmp/3.hbm", "sha_3", 0.0, 11_000_000, 0, 0.0),
            CompileArtifact("G_DUP", "b_preset_full", "/tmp/4.hbm", "sha_1", 0.0, 10_000_000, 0, 0.0),
        ]
        survivors, decisions = filter_candidates_l1_pareto(arts, known_hbm_shas=set())
        surv_ids = [a.trial_id for a in survivors]
        self.assertEqual(surv_ids, ["G_LG60_B100", "G_LG60_B90", "G_LG36_B90"])
        self.assertEqual(decisions["G_DUP"], "NOOP_DEDUP")

    def test_high3_bench_sh_template_honors_ako_board_ip(self) -> None:
        tmpl_path = os.path.join(SKILL_ROOT, "templates", "bench.sh.tmpl")
        with open(tmpl_path, encoding="utf-8") as fh:
            txt = fh.read()
        self.assertIn("AKO_BOARD_IP", txt)

    def test_high4_high8_env_preserve_hbdk_python_block_injection_and_truthy_forbidden(self) -> None:
        host = {
            "PATH": "/usr/bin",
            "HBDK_PYTHON": "/opt/py/bin/python3",
            "HBDK_PYTHONPATH": "/workspace/pylib_4161",
            "HBDK_STALE_KNOB": "1",
        }
        child, scrubbed, viols = cp.scrub_and_apply_explicit_env(host, {"HBDK_POST_DP_LG_COALESCE": "1"}, tier="E0")
        self.assertEqual(child["HBDK_PYTHON"], "/opt/py/bin/python3")
        self.assertEqual(child["HBDK_PYTHONPATH"], "/workspace/pylib_4161")
        self.assertNotIn("HBDK_PYTHON", scrubbed)
        self.assertNotIn("HBDK_PYTHONPATH", scrubbed)
        self.assertIn("HBDK_STALE_KNOB", scrubbed)
        self.assertEqual(viols, [])
        self.assertEqual(cp.compute_compiler_env_cache_tag({"HBDK_PYTHONPATH": "/workspace/pylib_4161"}), "")

        # Block shell injection keys & non-canonical truthy forbidden values (`yes`, `2`, `01`)
        viols2, clean2 = cp.validate_explicit_env(
            {
                "HBDK_X='1'; touch /tmp/pwned; echo '": "2",
                "HBDK_COMPRESS_ENABLE": "yes",
                "DEV_B30_ENABLE_VPU_PREFETCH": "01",
                "DEV_B30_TRANS_AAE_SHARE_PORT": "no",
                "HBDK_POST_DP_LG_COALESCE": "1",
            },
            tier="E0",
        )
        self.assertEqual(len(viols2), 4)
        self.assertEqual(clean2, {"HBDK_POST_DP_LG_COALESCE": "1"})

    def test_high5_high10_real_workspace_signals_and_sequential_noop_loo_stripping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Stage real workspace scan showing warp_count=6 and baseline_l2m_mb=0.0!
            os.makedirs(os.path.join(td, "state"), exist_ok=True)
            os.makedirs(os.path.join(td, "solution"), exist_ok=True)
            with open(os.path.join(td, "state", "qat_scan_report.json"), "w", encoding="utf-8") as fh:
                json.dump({"op_count": 4200, "warp_count": 6, "baseline_l2m_mb": 0.0}, fh)
            with open(os.path.join(td, "solution", "compile_opts.json"), "w", encoding="utf-8") as fh:
                json.dump({"max_l2m_mb": 0.0, "balance": 100, "max_layer_group_size": 36}, fh)

            # Synthetic compile: BOTH `CODEGEN_MAX_TILING_NUM` and `DEV_B30_SET_ARBITRATION_PRIORITY`
            # are true NO-OPs if we hash without them, OR let's make TILING_12K give -300us while
            # ARB_PRIO_1 and BURST_8 are BOTH zero-gain (ARB_PRIO_1 is exact SHA NO-OP, BURST_8 is different SHA 0us gain)!
            def c_fn(spec: TrialSpec) -> CompileArtifact:
                env = dict((spec.compile_opts.get("explicit_env") or {}))
                # ARB_PRIO_1 produces exact same HBM SHA as without it (true compiler no-op!)
                env.pop("DEV_B30_SET_ARBITRATION_PRIORITY", None)
                payload = repr((sorted(spec.equiv_spec.items()), spec.compile_opts.get("balance"), sorted(env.items())))
                sha = hashlib.sha256(payload.encode()).hexdigest()[:16]
                return CompileArtifact(spec.trial_id, spec.family, f"{td}/{spec.trial_id}.hbm", sha, 5000.0, 1000, 5, 100.0)

            def b_fn(spec: TrialSpec, ip: str) -> BoardEvalResult:
                lat = 5000.0
                if int(spec.compile_opts.get("balance") or 100) == 90:
                    lat -= 500.0
                env = spec.compile_opts.get("explicit_env") or {}
                if env.get("CODEGEN_MAX_TILING_NUM") == "12000":
                    lat -= 300.0
                # Inject two useless micro-arch knobs on TILING_12K winner or test LOO directly:
                return BoardEvalResult(spec.trial_id, ip, lat, 5.0, 0, 1.0, 1.1, 45.0)

            cfg = DeepExploreConfig(workspace=td, budget_hours=0.5, max_trials=30, target_mac_pct=60.0, plateau_waves=4)
            runner = DeepExploreRunner(
                config=cfg,
                compile_backend=MockCompileBackend(c_fn),
                board_backend=MockBoardEvalBackend(spec_measure_fn=b_fn),
            )
            summary = runner.run()

            # Verify Stage-1B respected warp_count=6 & L2M=0 (NO NATIVE_LOAD_TO_VIEW_DDR=1, NO L2M_SMART_BUDGET=1!)
            s1b = [t for t in summary["trials"] if t["stage"] == "STAGE_1B_PRESETS" and t["family"] == "b_preset_full"]
            self.assertGreaterEqual(len(s1b), 1)
            s1b_env = s1b[0]["compile_opts"]["explicit_env"]
            self.assertNotIn("HBDK_NATIVE_LOAD_TO_VIEW_DDR", s1b_env)
            self.assertNotIn("HBDK_L2M_SMART_BUDGET", s1b_env)
            self.assertEqual(s1b_env.get("DEV_ENABLE_L2M_WEIGHT"), "0")

    def test_high10_loo_strips_multiple_zero_gain_and_noop_knobs_without_reintroducing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Seed a champion carrying 1 useful knob (TILING=12000 -> -300us),
            # 1 SHA-identical NOOP knob (ARB_PRIO=1), and 1 non-NOOP 0-gain E0 knob (REDUCE_SLICE=1)
            def c_fn(spec: TrialSpec) -> CompileArtifact:
                env = dict((spec.compile_opts.get("explicit_env") or {}))
                env.pop("DEV_B30_SET_ARBITRATION_PRIORITY", None)  # true SHA no-op!
                sha = hashlib.sha256(repr(sorted(env.items())).encode()).hexdigest()[:16]
                return CompileArtifact(spec.trial_id, spec.family, f"{td}/{spec.trial_id}.hbm", sha, 4000.0, 1000, 4, 50.0)

            def b_fn(spec: TrialSpec, ip: str) -> BoardEvalResult:
                env = spec.compile_opts.get("explicit_env") or {}
                lat = 4000.0 - (300.0 if env.get("CODEGEN_MAX_TILING_NUM") == "12000" else 0.0)
                return BoardEvalResult(spec.trial_id, ip, lat, 5.0, 0, 1.0, 1.1, 48.0)

            cfg = DeepExploreConfig(workspace=td, budget_hours=0.5, max_trials=20)
            runner = DeepExploreRunner(
                config=cfg,
                compile_backend=MockCompileBackend(c_fn),
                board_backend=MockBoardEvalBackend(spec_measure_fn=b_fn),
            )
            seed_champ = TrialSpec(
                trial_id="SEED_CHAMP",
                stage="STAGE_2_UCB1_MICROARCH",
                family="b4_tiling",
                tier="E0",
                parent_trial_id="BASE",
                equiv_spec={},
                hpc_recipe={"regions": []},
                compile_opts={
                    "balance": 90,
                    "max_layer_group_size": 60,
                    "explicit_env": {
                        "CODEGEN_MAX_TILING_NUM": "12000",
                        "DEV_B30_SET_ARBITRATION_PRIORITY": "1",
                        "DEV_B30_ENABLE_REDUCE_SLICE_LAYOUT": "1",
                    },
                },
            )
            art = c_fn(seed_champ)
            runner.store.upsert_trial(
                seed_champ, status="DONE", hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256,
                board_ip="10.64.32.229", board_median_us=3700.0, board_noise_us=5.0,
                diff_bytes=0, min_cos=1.0, ddr_ratio=1.1, mac_util_pct=48.0,
            )
            runner.store.set_state("champion_trial_id", "SEED_CHAMP")
            runner._run_stage3_crossover_and_loo()
            final_champ = runner._champion_row()
            final_env = final_champ["compile_opts"]["explicit_env"]
            runner.store.close()

            # Useful knob MUST stay; BOTH useless knobs MUST be stripped!
            self.assertEqual(final_env, {"CODEGEN_MAX_TILING_NUM": "12000"})

    def test_high6_high7_high11_and_medium_multicore_l2_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # #6: Producer -> Consumer compiler gap schema parity
            l1 = {
                "chip_spec": {"chip_key": "j6p", "freq_hz": 1_500_000_000},
                "n_cores": 2,
                "latency_us": 1000.0,
                "units": [],
                "segments": [],
                "events": [],  # stripped debug=False HBM!
            }
            l2 = {
                "units": ["TAE", "LOAD"],
                "summary": {"latency_us": 1000.0, "ddr_ld_wt_mb": 200.0, "ddr_ld_act_mb": 0.0, "ddr_ld_total_mb": 200.0},
                "segments": [{"seg": "all", "t_start": 0.0, "t_end": 1000.0, "busy_us": 1000.0, "unit_us": {"TAE": 800.0, "LOAD": 200.0}, "ops_g": 40.0}],
                "events": [[0, 0, 0.0, 800.0, 8], [1, 0, 800.0, 1000.0, 8]],
            }
            wf = mew.analyze_mac_waterfall(l1, l2, unique_weight_mb=100.0)
            # Stripped 2-core L2 fallback divides whole-chip 40 Gops by 2 cores -> 20 Gops/core!
            self.assertEqual(wf["n_cores"], 2)
            self.assertAlmostEqual(wf["whole_chip"]["tae_busy_us"], 800.0, places=3)
            self.assertAlmostEqual(wf["whole_chip"]["ideal_mac_us"], 20e9 / (32.768 * 1.5 * 1e6), places=2)

            pkg = cgp.package_compiler_gaps(mac_waterfall=wf, out_dir=os.path.join(td, "gaps"), model_name="m1")
            with open(pkg["specs"][0]["spec_md_path"], encoding="utf-8") as fh:
                md = fh.read()
            self.assertNotIn("N/A", md)
            self.assertIn("2.0x", md)

            # #7: Stored XSS protection in dashboard HTML + safe YAML draft escaping
            db_p = os.path.join(td, "xss.sqlite")
            st = CheckpointStore(db_p)
            xss_spec = TrialSpec(
                trial_id="T_<script>alert(1)</script>",
                stage="STAGE_0",
                family='<img src=x onerror=alert(1)>',
                tier="E0",
                parent_trial_id="ROOT",
                equiv_spec={},
                hpc_recipe={},
                compile_opts={"explicit_env": {"HBDK_A": 'val"\ninjected_key: 1'}},
            )
            st.upsert_trial(xss_spec, status="DONE", board_median_us=1000.0)
            st.set_state("champion_trial_id", xss_spec.trial_id)
            st.close()

            out_html = os.path.join(td, "xss.html")
            bder.generate_deep_explore_html(db_path=db_p, out_html=out_html)
            with open(out_html, encoding="utf-8") as fh:
                html_txt = fh.read()
            # Ensure JS defines HTML-escape helper and never injects raw unescaped innerHTML
            self.assertIn("function esc(", html_txt)
            self.assertNotIn("<script>alert(1)</script>", html_txt)

            draft_id, yaml_p = write_l2_negative_draft_yaml(
                out_dir=os.path.join(td, "drafts"),
                trial_id="../../evil_id",
                spec=xss_spec,
                regression_us=600.0,
                parent_us=1000.0,
                cand_us=1600.0,
            )
            self.assertEqual(os.path.dirname(os.path.abspath(yaml_p)), os.path.abspath(os.path.join(td, "drafts")))
            with open(yaml_p, encoding="utf-8") as fh:
                yaml_txt = fh.read()
            self.assertNotIn("\ninjected_key:", yaml_txt)

            # #11: Hotspot slice configs use only valid `Ls*` layout names
            for cfg in hsl.CANDIDATE_SLICE_CONFIGS:
                self.assertTrue(str(cfg["layout"]).startswith("Ls"), f"Invalid HpcContext layout: {cfg['layout']}")

    def test_round2_high1_high2_high3_stage4_key_mixed_tmp7_pareto_and_e0_e1_crossover_isolation(self) -> None:
        # [HIGH #2] Mixed tmp7_cycles (one arm missing 0.0, two arms having 4800 / 4900) MUST NOT prune real tradeoffs!
        mixed_arts = [
            CompileArtifact("A_MISSING_TMP7", "b_preset_full", "/tmp/a.hbm", "sha_a", 0.0, 9_000_000, 0, 0.0),
            CompileArtifact("B_REAL_CYCLES", "b_preset_full", "/tmp/b.hbm", "sha_b", 4800.0, 9_500_000, 5, 10.0),
            CompileArtifact("C_REAL_TRADEOFF", "b_preset_full", "/tmp/c.hbm", "sha_c", 4900.0, 9_200_000, 4, 10.0),
        ]
        surv, dec = filter_candidates_l1_pareto(mixed_arts, known_hbm_shas=set())
        self.assertEqual([x.trial_id for x in surv], ["A_MISSING_TMP7", "B_REAL_CYCLES", "C_REAL_TRADEOFF"])
        self.assertNotEqual(dec["C_REAL_TRADEOFF"], "PARETO_PRUNED")

        # [HIGH #3] E1 runner-up equivalence flags MUST NEVER leak into an E0-tier crossover spec!
        from deep_explore.policy_engine import build_orthogonal_crossover_spec

        e0_champ = {
            "trial_id": "E0_CHAMP",
            "tier": "E0",
            "equiv_spec": {"enable_cse": True},
            "hpc_recipe": {"regions": []},
            "compile_opts": {"explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"}},
        }
        e1_runner_up = {
            "trial_id": "E1_RU",
            "tier": "E1",
            "equiv_spec": {"allow_e1_rmsnorm_fusion": True, "allow_e1_commute": True, "enable_redundancy_elim": True},
            "compile_opts": {"explicit_env": {"MIX_SOFTMAX_DETECT": "1", "CODEGEN_MAX_TILING_NUM": "12000"}},
        }
        # Even if passed directly, E1-tier runner-ups or E1-only equiv keys must be stripped for E0 champion!
        xspec = build_orthogonal_crossover_spec(
            trial_id="XOVER_E0", champion=e0_champ, runner_ups=[e1_runner_up], core_num=1
        )
        # An E1 runner-up should be completely ignored when building an E0 crossover!
        self.assertIsNone(xspec)

        # [HIGH #1] Stage-4 E1 arm must emit canonical `allow_e1_rmsnorm_fusion` (never `enable_e1_rmsnorm`)
        with tempfile.TemporaryDirectory() as td:
            cfg = DeepExploreConfig(workspace=td, budget_hours=0.5, max_trials=30, enable_e1_stage=True)
            runner = DeepExploreRunner(
                config=cfg,
                compile_backend=MockCompileBackend(
                    lambda s: CompileArtifact(s.trial_id, s.family, f"{td}/{s.trial_id}.hbm", f"sha_{s.trial_id}", 5000.0, 1000, 2, 10.0)
                ),
                board_backend=MockBoardEvalBackend(
                    spec_measure_fn=lambda s, ip: BoardEvalResult(s.trial_id, ip, 4500.0 if s.tier == "E1" else 5000.0, 5.0, 128 if s.tier == "E1" else 0, 0.9995, 1.1, 45.0)
                ),
            )
            summary = runner.run()
            s4 = [t for t in summary["trials"] if t["stage"] == "STAGE_4_E1_OPT"]
            self.assertEqual(len(s4), 1)
            self.assertTrue(s4[0]["equiv_spec"].get("allow_e1_rmsnorm_fusion"))
            self.assertNotIn("enable_e1_rmsnorm", s4[0]["equiv_spec"])

    def test_round2_high4_high5_high8_high9_per_arm_compile_hbm_sha_and_hotspot_fail_closed(self) -> None:
        # [HIGH #8] hotspot_slice_loop MUST fail closed when `diff_bytes` is missing/None!
        res_hsl = hsl.run_hotspot_slice_loop(
            hotspots=[{"mod_prefix": "backbone.stage2", "loss_us": 300.0}],
            base_whole_graph_us=2000.0,
            base_noise_us=5.0,
            slice_eval_fn=lambda pfx, cfg: 150.0,
            whole_graph_eval_fn=lambda regs: {"median_us": 1700.0, "noise_us": 5.0},  # diff_bytes omitted!
        )
        self.assertEqual(res_hsl["accepted_regions"], [])
        self.assertEqual(res_hsl["rolled_back_regions"], ["backbone.stage2"])

        # [HIGH #4 & #9] Per-arm compile failure isolation + persisted error_message on eval/compile failure!
        with tempfile.TemporaryDirectory() as td:
            def partial_compile(specs):
                # Simulate per-arm compile where S1A_CSE_REDUND fails and S1A_FULL_EQUIV succeeds
                out = []
                for s in specs:
                    if s.trial_id == "S1A_CSE_REDUND":
                        continue
                    out.append(CompileArtifact(s.trial_id, s.family, f"{td}/{s.trial_id}.hbm", f"sha_{s.trial_id}", 4000.0, 1000, 1, 5.0))
                return out

            def flaky_board(spec: TrialSpec, ip: str) -> BoardEvalResult:
                if spec.trial_id == "S1A_FULL_EQUIV":
                    raise RuntimeError("SSH connection reset on board")
                return BoardEvalResult(spec.trial_id, ip, 5000.0, 5.0, 0, 1.0, 1.1, 40.0)

            cfg = DeepExploreConfig(workspace=td, budget_hours=0.5, max_trials=12)
            runner = DeepExploreRunner(
                config=cfg,
                compile_backend=MockCompileBackend(lambda s: (_ for _ in ()).throw(RuntimeError("bad knob")) if s.trial_id == "S1A_CSE_REDUND" else CompileArtifact(s.trial_id, s.family, f"{td}/{s.trial_id}.hbm", f"sha_{s.trial_id}", 4000.0, 1000, 1, 5.0)),
                board_backend=MockBoardEvalBackend(spec_measure_fn=flaky_board),
            )
            summary = runner.run()
            by_id = {t["trial_id"]: t for t in summary["trials"]}
            self.assertEqual(by_id["S1A_CSE_REDUND"]["status"], "COMPILE_FAILED")
            # S1A_FULL_EQUIV MUST still compile and reach BOARD_EVAL -> EVAL_FAILED (not poisoned by S1A_CSE_REDUND!)
            self.assertEqual(by_id["S1A_FULL_EQUIV"]["status"], "EVAL_FAILED")
            self.assertIn("SSH connection reset", str(by_id["S1A_FULL_EQUIV"].get("error_msg") or ""))

        # [MEDIUM] Trailing newline in env key rejected; toolchain probe filters ALL preset bundles (`b1`, `b1_b2_b3`)
        self.assertFalse(cp.is_valid_env_key_identifier("HBDK_X\n"))
        viols_ws, _ = cp.validate_explicit_env({"MIX_SOFTMAX_DETECT": "1"}, tier="e0 ")
        self.assertEqual(len(viols_ws), 1)
        bundles = cp.build_compiler_preset_envs(
            signals={"core_num": 1, "warp_known": True, "warp_count": 0, "baseline_l2m_mb": 0.0},
            preset_mode="auto",
            tier="E0",
            probe_result={"authoritative": True, "supported_envs": ["HBDK_POST_DP_LG_COALESCE"]},
        )
        self.assertEqual(list(bundles["b1"].keys()), ["HBDK_POST_DP_LG_COALESCE"])
        self.assertEqual(list(bundles["b1_b2_b3"].keys()), ["HBDK_POST_DP_LG_COALESCE"])

        # [HIGH #5 & H1 & LOW] End-to-end `cg.parse_result` -> `_verify_benched_hbm_sha` MUST catch SHA mismatch!
        with tempfile.TemporaryDirectory() as td_hbm:
            bdir = os.path.join(td_hbm, "b1")
            os.makedirs(bdir, exist_ok=True)
            with open(os.path.join(bdir, "model.hbm"), "wb") as fh:
                fh.write(b"ACTUAL_BENCHED_BYTES")
            res_txt = os.path.join(td_hbm, "result.txt")
            with open(res_txt, "w", encoding="utf-8") as fh:
                fh.write(
                    f"BENCH bench-v2 label=t_sha commit=abc seed=101 build={bdir}\n"
                    "MOCK=False\n"
                    "COMPILED=True CORRECT=True\n"
                    "LAT_US median=800.0 min=795.0 max=805.0 runs=5 noise_us=5.0\n"
                    "CORR role=main seed=101 files=1 cos=1.0 maxabs=0.0 diff_bytes=0\n"
                    "DDR_RATIO=1.1 IFACE_CHECK=PASS\n"
                )
            parsed_real = cg.parse_result(res_txt)
            self.assertEqual(parsed_real.get("build"), bdir)
            with self.assertRaises(RuntimeError):
                _verify_benched_hbm_sha(parsed_real, expected_sha="0" * 64, trial_id="T_MISMATCH")
            with self.assertRaises(RuntimeError):
                _verify_benched_hbm_sha({"build": None}, expected_sha="0" * 64, trial_id="T_MISSING_BUILD")

            sol_dir = os.path.join(td_hbm, "solution")
            with _snapshot_and_restore_solution(sol_dir):
                with open(os.path.join(sol_dir, "qat_bc_equiv_spec.json"), "w", encoding="utf-8") as fh:
                    fh.write("{}")
            self.assertFalse(os.path.exists(os.path.join(sol_dir, "qat_bc_equiv_spec.json")))

            # [H2] Workspace with `verify_convert_preflight` & `expected_max_hbtl` in baseline equiv_spec must NOT crash!
            ws_h2 = os.path.join(td_hbm, "ws_h2")
            os.makedirs(os.path.join(ws_h2, "solution"), exist_ok=True)
            with open(os.path.join(ws_h2, "solution", "qat_bc_equiv_spec.json"), "w", encoding="utf-8") as fh:
                json.dump({"enable_cse": False, "verify_convert_preflight": True, "expected_max_hbtl": 0, "custom_hook_arg": 42}, fh)
            runner_h2 = DeepExploreRunner(
                config=DeepExploreConfig(workspace=ws_h2, budget_hours=0.2, max_trials=6),
                compile_backend=MockCompileBackend(
                    lambda s: CompileArtifact(s.trial_id, s.family, f"{ws_h2}/{s.trial_id}.hbm", f"sha_{s.trial_id}", 4000.0, 1000, 1, 5.0)
                ),
                board_backend=MockBoardEvalBackend(
                    spec_measure_fn=lambda s, ip: BoardEvalResult(s.trial_id, ip, 4000.0, 5.0, 0, 1.0, 1.1, 42.0)
                ),
            )
            sum_h2 = runner_h2.run()
            self.assertGreaterEqual(sum_h2["total_trials"], 3)

    def test_b30_dma_arb_burst_deadlock_mutex_and_microarch_space(self) -> None:
        # Empirical J6P B30 core0 hang (`dt_3in1` w1_e0_maxtil12k_burst8_arb1: `TO recovery bpu core0`):
        # combining `DEV_B30_SET_ARBITRATION_PRIORITY=1` with non-default `HBDK_DEV_B30_LOAD/STORE_BURST_LEN=8`
        # deadlocks B30 DMA arbitration; `resolve_pairwise_env_mutexes` MUST strip the conflicting burst override,
        # and `B4_MICROARCH_SPACE` MUST NOT offer `"8"` burst truncation.
        self.assertNotIn("8", cp.B4_MICROARCH_SPACE.get("HBDK_DEV_B30_LOAD_BURST_LEN", ()))
        self.assertNotIn("8", cp.B4_MICROARCH_SPACE.get("HBDK_DEV_B30_STORE_BURST_LEN", ()))
        resolved, notes = cp.resolve_pairwise_env_mutexes(
            {
                "CODEGEN_MAX_TILING_NUM": "12000",
                "DEV_B30_SET_ARBITRATION_PRIORITY": "1",
                "HBDK_DEV_B30_LOAD_BURST_LEN": "8",
                "HBDK_DEV_B30_STORE_BURST_LEN": "8",
            },
            core_num=1,
        )
        self.assertNotIn("HBDK_DEV_B30_LOAD_BURST_LEN", resolved)
        self.assertNotIn("HBDK_DEV_B30_STORE_BURST_LEN", resolved)
        self.assertTrue(any(n["rule"] == "mutex_arb_priority_vs_dma_burst" for n in notes))

        # Standalone `HBDK_DEV_B30_LOAD/STORE_BURST_LEN=15` or `8` (even without `DEV_B30_SET_ARBITRATION_PRIORITY=1`)
        # triggers J6P BPU exception 557 + `arm-smmu-v3 CMD_SYNC timeout` hardware hang (`dt_stage1_r12` ta_be_019/020);
        # `validate_explicit_env` MUST block non-default burst overrides and return user-visible `violations`!
        vios, cleaned = cp.validate_explicit_env(
            {"HBDK_DEV_B30_LOAD_BURST_LEN": "15", "HBDK_DEV_B30_STORE_BURST_LEN": "8", "CODEGEN_MAX_TILING_NUM": "12000"},
            tier="E0",
        )
        self.assertEqual(cleaned, {"CODEGEN_MAX_TILING_NUM": "12000"})
        self.assertEqual({v["env"] for v in vios}, {"HBDK_DEV_B30_LOAD_BURST_LEN", "HBDK_DEV_B30_STORE_BURST_LEN"})
        self.assertTrue(all("CMD_SYNC timeout" in v["reason"] for v in vios))

        # Empirical `dt_3in1` w1_e1_hist_r11_r05mem finding (-2481.3us / -257.1MB DDR):
        # `HBDK_I16F_FFN_SPLIT_K_SIZE=2048` conflicts with `HBDK_I16F_CONV_WEIGHT_REUSE=1`;
        # `e1-max-speed` & `e1-safe` presets MUST drop `HBDK_I16F_FFN_SPLIT_K_SIZE` when weight reuse is active!
        e1_bundles = cp.build_compiler_preset_envs(
            signals={"core_num": 1, "warp_known": True, "warp_count": 4, "baseline_l2m_mb": 12.0},
            preset_mode="e1-max-speed",
            tier="E1",
        )
        self.assertEqual(e1_bundles["selected_full"].get("HBDK_I16F_CONV_WEIGHT_REUSE"), "1")
        self.assertNotIn("HBDK_I16F_FFN_SPLIT_K_SIZE", e1_bundles["selected_full"])
        self.assertNotIn("HBDK_I16F_FFN_SPLIT_K_SIZE", e1_bundles["e1_safe"])

    def test_checkpoint_store_json_fallback_when_sqlite3_c_ext_missing(self) -> None:
        # On custom Python builds lacking `_sqlite3` (e.g. `dev5090-034` `/usr/local/python3.10.12`),
        # `CheckpointStore(..., force_json_fallback=True)` MUST preserve full trial/state/recovery semantics!
        with tempfile.TemporaryDirectory() as td:
            db_p = os.path.join(td, "state", "deep.sqlite")
            with CheckpointStore(db_p, force_json_fallback=True) as st:
                self.assertEqual(st.journal_mode(), "flock-ndjson-wal")
                st.set_state("round", 2)
                spec = TrialSpec("T1", "STAGE_1B", "b1", "E0", "ROOT", {"enable_cse": True}, {}, {"balance": 90})
                st.upsert_trial(spec, status="COMPILING", hbm_sha256="abc123", board_median_us=1200.0)
                st.record_ablation("AB1", "T1", "balance", 50.0, True)
                st.record_l2_draft("D1", "T1", 400.0, "/tmp/d.yaml", "reg")

            with CheckpointStore(db_p, force_json_fallback=True) as st2:
                self.assertEqual(st2.get_state("round"), 2)
                rec = st2.recover_interrupted_trials()
                self.assertEqual(rec, ["T1"])
                row = st2.get_trial("T1")
                assert row is not None
                self.assertEqual(row["status"], "PENDING")
                self.assertEqual(row["hbm_sha256"], "abc123")
                self.assertEqual(row["board_median_us"], 1200.0)
                self.assertEqual(len(st2.list_ablations()), 1)
                self.assertEqual(len(st2.list_l2_drafts()), 1)

    def test_pv_dt_r2_audit_fixes_soft_mutex_waterfall_and_probe_cache(self) -> None:
        # 1. Soft mutex `mutex_i16f_weight_reuse_vs_ffn_split_k` MUST NOT silently strip
        #    `HBDK_I16F_FFN_SPLIT_K_SIZE` from an inherited/explicit champion stack by default,
        #    while `enforce_soft_mutexes=True` (cold-start presets) still drops it cleanly.
        champ_env = {
            "HBDK_I16F_CONV_WEIGHT_REUSE": "1",
            "HBDK_I16F_FFN_SPLIT_K_SIZE": "2048",
        }
        kept, warn_notes = cp.resolve_pairwise_env_mutexes(champ_env, core_num=1)
        self.assertEqual(kept["HBDK_I16F_FFN_SPLIT_K_SIZE"], "2048")
        self.assertEqual(kept["HBDK_I16F_CONV_WEIGHT_REUSE"], "1")
        self.assertTrue(
            any(n["rule"] == "mutex_i16f_weight_reuse_vs_ffn_split_k" and n["dropped"] is None for n in warn_notes)
        )
        dropped, drop_notes = cp.resolve_pairwise_env_mutexes(champ_env, core_num=1, enforce_soft_mutexes=True)
        self.assertNotIn("HBDK_I16F_FFN_SPLIT_K_SIZE", dropped)
        self.assertTrue(
            any(
                n["rule"] == "mutex_i16f_weight_reuse_vs_ffn_split_k"
                and n["dropped"] == "HBDK_I16F_FFN_SPLIT_K_SIZE"
                for n in drop_notes
            )
        )

        # 2. `probe_supported_compiler_envs` MUST honor `HBDK4_COMPILER_PKG_DIR` and invalidate
        #    stale cache when `pkg_dir` changes (e.g. stock venv -> internal `pylib_fb7d`).
        with tempfile.TemporaryDirectory() as td:
            pkg_a = os.path.join(td, "pkg_a")
            pkg_b = os.path.join(td, "pkg_b")
            os.makedirs(pkg_a)
            os.makedirs(pkg_b)
            with open(os.path.join(pkg_a, "liba.so"), "wb") as fh:
                fh.write(b"HBDK_ENV_ONLY_IN_A\x00")
            with open(os.path.join(pkg_b, "libb.so"), "wb") as fh:
                fh.write(b"HBDK_ENV_ONLY_IN_B\x00MIX_SOFTMAX_DETECT\x00")
            cache_p = os.path.join(td, "probe.json")
            res_a = cp.probe_supported_compiler_envs(pkg_a, cache_json=cache_p)
            self.assertIn("HBDK_ENV_ONLY_IN_A", res_a["supported_envs"])
            prev_env = os.environ.get("HBDK4_COMPILER_PKG_DIR")
            try:
                os.environ["HBDK4_COMPILER_PKG_DIR"] = pkg_b
                res_b = cp.probe_supported_compiler_envs(cache_json=cache_p)
            finally:
                if prev_env is None:
                    os.environ.pop("HBDK4_COMPILER_PKG_DIR", None)
                else:
                    os.environ["HBDK4_COMPILER_PKG_DIR"] = prev_env
            self.assertIn("HBDK_ENV_ONLY_IN_B", res_b["supported_envs"])
            self.assertIn("MIX_SOFTMAX_DETECT", res_b["supported_envs"])
            self.assertNotIn("HBDK_ENV_ONLY_IN_A", res_b["supported_envs"])

        # 3. `mac_efficiency_waterfall` MUST recognize `int16x8` / `int16x16` L1 segment dtypes
        #    and prefer high-resolution L2 ACU events over coarsened L1 UI bars (`n > 1`) on 1-core!
        self.assertEqual(mew._normalize_dtype_tier("int16x8"), "i16f")
        self.assertEqual(mew._normalize_dtype_tier("int16x16"), "i16fw")
        l1_coarsened = {
            "chip_spec": {"chip_key": "j6p", "freq_hz": 1_500_000_000},
            "n_cores": 1,
            "latency_us": 1000.0,
            "units": ["TAE", "VPU"],
            "seg_order": ["ate_i16f", "fusion_i16fw"],
            "segments": [
                {
                    "seg": "ate_i16f",
                    "seg_idx": 0,
                    "tae_dtype": "int16x8",
                    "start": 0.0,
                    "end": 1000.0,
                    "busy_total": [800.0],
                    "unit_busy_total": [{"TAE": 500.0, "VPU": 300.0}],
                    "ops_core": [24.576 * 1e6 * 200.0],
                    "ops_wholechip": 24.576 * 1e6 * 200.0,
                },
                {
                    "seg": "fusion_i16fw",
                    "seg_idx": 1,
                    "tae_dtype": "int16x16",
                    "start": 0.0,
                    "end": 1000.0,
                    "busy_total": [200.0],
                    "unit_busy_total": [{"TAE": 100.0, "VPU": 0.0}],
                    "ops_core": [12.288 * 1e6 * 50.0],
                    "ops_wholechip": 12.288 * 1e6 * 50.0,
                },
            ],
            # Coarsened L1 UI bar bridges a 400us gap (`n=50`) -> fake 900us TAE!
            "events": [
                {"core": 0, "unit": 0, "seg": 0, "start": 0.0, "end": 900.0, "n": 50, "op": "conv2d"},
            ],
        }
        l2_exact = {
            "units": ["TAE", "VPU"],
            "summary": {"latency_us": 1000.0, "ddr_ld_wt_mb": 100.0, "ddr_ld_act_mb": 0.0, "ddr_ld_total_mb": 100.0},
            "events": [
                [0, 0, 0.0, 500.0, 1],
                [1, 0, 500.0, 900.0, 1],
            ],
        }
        wf = mew.analyze_mac_waterfall(l1_coarsened, l2_exact)
        wc = wf["whole_chip"]
        self.assertEqual(wc["timeline_source"], "l2_acu")
        self.assertAlmostEqual(wc["tae_busy_us"], 500.0, places=3)
        self.assertAlmostEqual(wc["exposed_breakdown_us"]["VPU"], 400.0, places=3)
        self.assertAlmostEqual(wc["ideal_mac_us"], 250.0, places=3)
        hs_dtypes = {h["seg"]: h["tae_dtype"] for h in wf["top_hotspots"]}
        self.assertEqual(hs_dtypes["ate_i16f"], "i16f")
        self.assertEqual(hs_dtypes["fusion_i16fw"], "i16fw")


if __name__ == "__main__":
    unittest.main()
