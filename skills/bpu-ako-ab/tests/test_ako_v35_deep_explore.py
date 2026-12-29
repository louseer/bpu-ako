#!/usr/bin/env python3
"""TDD unit tests for AKO v3.5r2 Phase 2 (`deep-explore` autonomous optimization engine):
  1. `checkpoint_store.py`: SQLite WAL durability, crash recovery of inflight trials, idempotent resume.
  2. `policy_engine.py` (R-01):
     - Exact `hbm_sha256` No-Op deduplication (0s board skip).
     - 4D Pareto non-dominated filter + Family-Stratified Top-1 quota (preserves `C2 last-DT`
       static-inversion winners where `tmp7` looks worse by +15% while `sync_op_count` / `off_l1_bytes`
       improves, pruning ONLY strictly dominated non-quota arms).
     - Waterfall-weighted UCB1 arm selection, orthogonal Crossover, parallel LOO ablation,
       and automatic L2 negative-pattern draft YAML distillation.
  3. `backends.py` (R-07 & R-12):
     - AIDI worker script injects `ulimit -s 65536 || true`, `OMP_STACKSIZE=64M`, and clean env scrub.
     - Dedicated J6P board filter (`--no-shared-boards` excludes `10.64.61.25` & S6P `10.103.122.120`).
     - Grey-zone `[-3*noise_us, +1.5*noise_us]` triggers same-board `Champ -> Cand -> Champ` re-check.
  4. `runner.py` & `build_deep_explore_report.py` (R-10):
     - End-to-end Stage-Locked progression (`Stage 1A` locks `d`-layer before `Stage 1B` `b`-grid ->
       `Stage 2` UCB1 -> `Stage 3` Crossover + LOO) + single-file HTML dashboard generation.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from unittest import mock
from typing import List

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AKO_SCRIPTS = os.path.join(SKILL_ROOT, "scripts")
HWPERF_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-hwperf-analyzer", "scripts"))
for _d in (AKO_SCRIPTS, HWPERF_SCRIPTS):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from deep_explore import (  # noqa: E402
    BoardEvalResult,
    CheckpointStore,
    CompileArtifact,
    DeepExploreConfig,
    DeepExploreRunner,
    MockBoardEvalBackend,
    MockCompileBackend,
    TrialSpec,
    build_aidi_worker_script,
    filter_candidates_l1_pareto,
    select_dedicated_boards,
)
import build_deep_explore_report as bder  # noqa: E402


class TestPhase2CheckpointStoreAndBackends(unittest.TestCase):
    def test_sqlite_wal_checkpoint_resume_and_inflight_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_path = os.path.join(td, "deep_explore.sqlite")
            store = CheckpointStore(db_path)
            expected_mode = "json-atomic" if store._use_json else "wal"
            self.assertEqual(store.journal_mode().lower(), expected_mode)

            t1 = TrialSpec(
                trial_id="T001",
                stage="STAGE_1A_EQUIV",
                family="d_equiv",
                tier="E0",
                parent_trial_id="BASE",
                equiv_spec={"enable_cse": True},
                hpc_recipe={"regions": []},
                compile_opts={"balance": 100, "max_layer_group_size": 60, "explicit_env": {}},
            )
            t2 = TrialSpec(
                trial_id="T002",
                stage="STAGE_1B_PRESETS",
                family="b_preset_b1",
                tier="E0",
                parent_trial_id="T001",
                equiv_spec={"enable_cse": True},
                hpc_recipe={"regions": []},
                compile_opts={"balance": 90, "max_layer_group_size": 60, "explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"}},
            )
            store.upsert_trial(t1, status="DONE", board_median_us=4800.0, hbm_sha256="sha_t1")
            store.upsert_trial(t2, status="COMPILING")
            store.set_state("champion_trial_id", "T001")
            store.close()

            # Re-open simulating crash recovery
            store2 = CheckpointStore(db_path)
            recovered = store2.recover_interrupted_trials()
            self.assertEqual(recovered, ["T002"])
            self.assertEqual(store2.get_trial("T002")["status"], "PENDING")
            self.assertEqual(store2.get_trial("T001")["status"], "DONE")
            self.assertEqual(store2.get_state("champion_trial_id"), "T001")
            store2.close()

    def test_r07_aidi_script_injects_ulimit_stack_and_clean_env(self) -> None:
        script = build_aidi_worker_script(
            python_bin="/usr/bin/python3",
            build_cmd=["/usr/bin/python3", "solution/build.py", "--out", "build/arm1", "--label", "arm1"],
            explicit_env={"HBDK_POST_DP_LG_COALESCE": "1", "CODEGEN_MAX_TILING_NUM": "12000"},
            jobs=96,
        )
        self.assertIn("ulimit -s 65536 || true", script)
        self.assertIn("export OMP_STACKSIZE=64M", script)
        self.assertIn("CODEGEN_MAX_TILING_NUM", script)
        self.assertIn("export HBDK_POST_DP_LG_COALESCE='1'", script)

    def test_r12_dedicated_board_pool_and_grey_zone_paired_recheck(self) -> None:
        boards_strict = select_dedicated_boards(chip="j6p", allow_shared_boards=False)
        ips_strict = [b["ip"] for b in boards_strict]
        self.assertNotIn("10.64.61.25", ips_strict)       # shared board excluded!
        self.assertNotIn("10.103.122.120", ips_strict)    # S6P excluded for j6p target!
        self.assertEqual(len(ips_strict), 7)
        self.assertIn("10.64.32.237", ips_strict)
        self.assertIn("10.103.122.129", ips_strict)

        boards_shared = select_dedicated_boards(chip="j6p", allow_shared_boards=True)
        self.assertIn("10.64.61.25", [b["ip"] for b in boards_shared])

        boards_j6m = select_dedicated_boards(chip="j6m", allow_shared_boards=False)
        self.assertEqual(
            [b["ip"] for b in boards_j6m],
            ["10.64.32.91", "10.64.32.86", "10.64.32.90"],
        )

        boards_j6h = select_dedicated_boards(chip="j6h", allow_shared_boards=False)
        self.assertEqual(
            [b["ip"] for b in boards_j6h],
            ["10.103.43.130", "10.64.32.133", "10.103.43.129"],
        )
        self.assertEqual(
            [b["ip"] for b in select_dedicated_boards(chip="nash-h", allow_shared_boards=False)],
            ["10.103.43.130", "10.64.32.133", "10.103.43.129"],
        )

        # Grey-zone paired re-check: noise_us = 10.0 -> grey zone is [-30.0, +15.0] us raw gain
        call_log: List[str] = []

        def fake_measure(trial_id: str, board_ip: str) -> BoardEvalResult:
            call_log.append(f"{trial_id}@{board_ip}")
            if trial_id == "BASE":
                return BoardEvalResult(
                    trial_id=trial_id, board_ip=board_ip, median_us=1000.0, noise_us=10.0,
                    diff_bytes=0, min_cos=1.0, ddr_ratio=1.1, mac_util_pct=30.0,
                )
            # Raw gain = 1000 - 990 = +10 us inside [-30, +15] grey zone -> triggers C-X-C!
            return BoardEvalResult(
                trial_id=trial_id, board_ip=board_ip, median_us=990.0, noise_us=10.0,
                diff_bytes=0, min_cos=1.0, ddr_ratio=1.1, mac_util_pct=30.5,
            )

        backend = MockBoardEvalBackend(measure_fn=fake_measure)
        res = backend.evaluate_with_grey_zone_recheck(
            cand_trial_id="CAND_GREY",
            champ_trial_id="BASE",
            champ_median_us=1000.0,
            champ_noise_us=10.0,
            board_ip="10.64.32.229",
        )
        self.assertTrue(res.paired_recheck_used)
        # First eval + C -> X -> C on the EXACT same board IP!
        self.assertEqual(
            call_log,
            [
                "CAND_GREY@10.64.32.229",
                "BASE@10.64.32.229",
                "CAND_GREY@10.64.32.229",
                "BASE@10.64.32.229",
            ],
        )


class TestPhase2ParetoFilterAndEndToEndRunner(unittest.TestCase):
    def test_r01_hbm_sha256_dedup_4d_pareto_and_family_stratified_quota(self) -> None:
        known_shas = {"sha_champion"}
        artifacts = [
            # 1. Identical SHA to champion -> must be skipped at 0s board cost (`NOOP_DEDUP`)
            CompileArtifact(
                trial_id="A_NOOP", family="b_preset", hbm_path="/tmp/a.hbm", hbm_sha256="sha_champion",
                tmp7_cycles=1000.0, off_l1_bytes=5000, sync_op_count=20, critical_bubble_cycles=200.0,
            ),
            # 2. Fast tmp7 baseline arm in family `b_preset`
            CompileArtifact(
                trial_id="A_FAST_TMP7", family="b_preset", hbm_path="/tmp/b.hbm", hbm_sha256="sha_b",
                tmp7_cycles=950.0, off_l1_bytes=5000, sync_op_count=20, critical_bubble_cycles=200.0,
            ),
            # 3. `C2 last-DT` static-inversion winner: tmp7 looks +15% WORSE (1100 vs 950),
            #    but sync_op_count=8 (<20) and off_l1_bytes=4200 (<5000) -> 4D Pareto non-dominated!
            CompileArtifact(
                trial_id="A_STATIC_INVERSION_WINNER", family="b_multicore_sync", hbm_path="/tmp/c.hbm", hbm_sha256="sha_c",
                tmp7_cycles=1100.0, off_l1_bytes=4200, sync_op_count=8, critical_bubble_cycles=180.0,
            ),
            # 4. Strictly dominated on all 4 metrics AND same family `b_preset` as A_FAST_TMP7 -> pruned!
            CompileArtifact(
                trial_id="A_STRICTLY_DOMINATED", family="b_preset", hbm_path="/tmp/d.hbm", hbm_sha256="sha_d",
                tmp7_cycles=1200.0, off_l1_bytes=6000, sync_op_count=25, critical_bubble_cycles=300.0,
            ),
            # 5. Dominated in 4D metrics, BUT sole representative of family `c_hpc_slice` -> kept by family quota!
            CompileArtifact(
                trial_id="A_SOLE_FAMILY_QUOTA", family="c_hpc_slice", hbm_path="/tmp/e.hbm", hbm_sha256="sha_e",
                tmp7_cycles=1050.0, off_l1_bytes=5200, sync_op_count=21, critical_bubble_cycles=210.0,
            ),
        ]
        survivors, decisions = filter_candidates_l1_pareto(artifacts, known_hbm_shas=known_shas)
        surv_ids = [a.trial_id for a in survivors]
        self.assertNotIn("A_NOOP", surv_ids)
        self.assertEqual(decisions["A_NOOP"], "NOOP_DEDUP")
        self.assertIn("A_FAST_TMP7", surv_ids)
        self.assertIn("A_STATIC_INVERSION_WINNER", surv_ids)  # R-01 verified!
        self.assertIn("A_SOLE_FAMILY_QUOTA", surv_ids)        # Family quota verified!
        self.assertNotIn("A_STRICTLY_DOMINATED", surv_ids)
        self.assertEqual(decisions["A_STRICTLY_DOMINATED"], "PARETO_PRUNED")

    def test_stage_locked_progression_ucb1_crossover_loo_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Deterministic synthetic physics model:
            #   Baseline = 10000 us
            #   d-layer `enable_cse`: -600 us
            #   d-layer `enable_sibling_fusion`: -400 us
            #   b-layer `B1+B2+B3` + `lg=60, bal=90`: -900 us
            #   Stage-2 `CODEGEN_MAX_TILING_NUM=12000`: -350 us
            #   Stage-2 `CODEGEN_KEEP_PARTIAL_SIZE=65536`: +750 us REGRESSION (triggers L2 negative draft!)
            #   Stage-2 `DEV_B30_SET_ARBITRATION_PRIORITY=1`: 0 us NO-OP (different HBM sha, 0 us gain -> stripped by LOO!)
            def synth_compile(spec: TrialSpec) -> CompileArtifact:
                payload = repr((sorted(spec.equiv_spec.items()), spec.compile_opts)).encode("utf-8")
                sha = hashlib.sha256(payload).hexdigest()[:16]
                tmp7 = 10000.0
                if spec.equiv_spec.get("enable_cse"):
                    tmp7 -= 500.0
                if spec.equiv_spec.get("enable_sibling_fusion"):
                    tmp7 -= 350.0
                if int(spec.compile_opts.get("balance") or 100) == 90:
                    tmp7 -= 700.0
                env = spec.compile_opts.get("explicit_env") or {}
                if env.get("CODEGEN_MAX_TILING_NUM") == "12000":
                    tmp7 -= 300.0
                return CompileArtifact(
                    trial_id=spec.trial_id,
                    family=spec.family,
                    hbm_path=os.path.join(td, f"{spec.trial_id}.hbm"),
                    hbm_sha256=sha,
                    tmp7_cycles=tmp7,
                    off_l1_bytes=int(tmp7 * 100),
                    sync_op_count=10,
                    critical_bubble_cycles=200.0,
                )

            def synth_board(spec: TrialSpec, board_ip: str) -> BoardEvalResult:
                lat = 10000.0
                if spec.equiv_spec.get("enable_cse"):
                    lat -= 600.0
                if spec.equiv_spec.get("enable_sibling_fusion"):
                    lat -= 400.0
                if int(spec.compile_opts.get("balance") or 100) == 90:
                    lat -= 900.0
                env = spec.compile_opts.get("explicit_env") or {}
                if env.get("HBDK_POST_DP_LG_COALESCE") == "1":
                    lat -= 300.0
                if env.get("CODEGEN_MAX_TILING_NUM") == "12000":
                    lat -= 350.0
                if env.get("CODEGEN_KEEP_PARTIAL_SIZE") == "65536":
                    lat += 750.0  # > +500 us severe regression -> L2 negative draft!
                # DEV_B30_SET_ARBITRATION_PRIORITY=1 intentionally gives 0.0 us gain so LOO strips it!
                mac_pct = round(100.0 * (3200.0 / lat), 2)
                return BoardEvalResult(
                    trial_id=spec.trial_id,
                    board_ip=board_ip,
                    median_us=lat,
                    noise_us=5.0,
                    diff_bytes=0,
                    min_cos=1.0,
                    ddr_ratio=1.15,
                    mac_util_pct=mac_pct,
                    waterfall_factors_us={
                        "L_tae_geom_pad": lat * 0.35,
                        "L_spill_recompute": lat * 0.10,
                        "L_exposed_non_tae_non_spill": lat * 0.20,
                        "L_multicore_sync_skew": 0.0,
                    },
                )

            cfg = DeepExploreConfig(
                workspace=td,
                budget_hours=0.5,
                max_trials=28,
                target_mac_pct=40.0,
                plateau_waves=3,
                chip="j6p",
                allow_shared_boards=False,
                enable_e1_stage=False,
            )
            import compiler_presets as cp

            with mock.patch.object(
                cp,
                "probe_supported_compiler_envs",
                return_value={"probed": False, "supported_envs": []},
            ):
                runner = DeepExploreRunner(
                    config=cfg,
                    compile_backend=MockCompileBackend(compile_fn=synth_compile),
                    board_backend=MockBoardEvalBackend(spec_measure_fn=synth_board),
                )
                summary = runner.run()

            # 1. Verify Stage-Locked Base (R-10): every Stage 1B arm inherited Stage 1A locked equiv_spec!
            s1b_trials = [t for t in summary["trials"] if t["stage"] == "STAGE_1B_PRESETS"]
            self.assertGreaterEqual(len(s1b_trials), 2)
            for t in s1b_trials:
                self.assertTrue(t["equiv_spec"].get("enable_cse"))
                self.assertTrue(t["equiv_spec"].get("enable_sibling_fusion"))

            # 2. Verify Champion beat baseline substantially (10000 -> <= 7450 us)
            self.assertLessEqual(summary["champion"]["median_us"], 7500.0)
            self.assertGreater(summary["champion"]["mac_util_pct"], 42.0)

            # 3. Verify L2 negative draft YAML was emitted for the +750 us regression arm
            self.assertGreaterEqual(len(summary["l2_negative_drafts"]), 1)
            self.assertTrue(os.path.isfile(summary["l2_negative_drafts"][0]["yaml_path"]))

            # 4. Verify interactive HTML dashboard builds cleanly with zero missing sections
            out_html = os.path.join(td, "deep_explore_dashboard.html")
            rep_info = bder.generate_deep_explore_html(
                db_path=os.path.join(td, "state", "deep_explore.sqlite"),
                out_html=out_html,
                title="UnitTest Deep Explore",
            )
            self.assertTrue(os.path.isfile(out_html))
            self.assertGreater(rep_info["bytes"], 6000)
            with open(out_html, encoding="utf-8") as fh:
                html_txt = fh.read()
            self.assertIn("UnitTest Deep Explore", html_txt)
            self.assertIn("data-theme", html_txt)
            self.assertIn("<table", html_txt)
            self.assertEqual(rep_info["metric_warnings"], [])

            # 5. Verify zero-MAC / zero-TOPS metric integrity warning fires when mac_util_pct == 0
            zero_db = os.path.join(td, "state", "zero_metrics.sqlite")
            with CheckpointStore(zero_db) as zstore:
                zstore.upsert_trial(
                    TrialSpec(
                        trial_id="BASE",
                        stage="STAGE_0",
                        family="BASE",
                        tier="E0",
                        parent_trial_id="",
                        equiv_spec={},
                        hpc_recipe={"regions": []},
                        compile_opts={},
                    ),
                    status="DONE",
                    board_median_us=12000.0,
                    mac_util_pct=0.0,
                )
            zero_html = os.path.join(td, "zero_dashboard.html")
            zero_info = bder.generate_deep_explore_html(
                db_path=zero_db,
                out_html=zero_html,
                title="Zero MAC Warning Check",
            )
            self.assertGreaterEqual(len(zero_info["metric_warnings"]), 1)
            self.assertTrue(any("0 TOPS" in w or "0%" in w for w in zero_info["metric_warnings"]))

    def test_same_board_pinning_and_failover_rebaseline_on_board_loss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "solution"), exist_ok=True)
            os.makedirs(os.path.join(td, "state"), exist_ok=True)
            board_a = "10.64.32.229"
            board_b = "10.64.32.232"
            board_a_alive = {"ok": True}
            eval_calls = []

            def fake_compile(spec: TrialSpec) -> CompileArtifact:
                hbm_p = os.path.join(td, f"{spec.trial_id}.hbm")
                with open(hbm_p, "wb") as fh:
                    fh.write(spec.trial_id.encode("utf-8"))
                return CompileArtifact(
                    trial_id=spec.trial_id,
                    family=spec.family,
                    hbm_path=hbm_p,
                    hbm_sha256=f"sha_{spec.trial_id}",
                    tmp7_cycles=1000.0,
                    off_l1_bytes=1024,
                )

            def fake_measure(trial_id: str, ip: str) -> BoardEvalResult:
                eval_calls.append((trial_id, ip))
                if ip == board_a and not board_a_alive["ok"]:
                    raise RuntimeError(f"SSH connection timed out to {board_a}")
                # Board B runs at slightly different ambient offset (+50 us) to verify same-board rebaseline
                offset = 0.0 if ip == board_a else 50.0
                lat = (5000.0 if trial_id == "BASE" else 4600.0) + offset
                if trial_id == "S1A_CSE_REDUND":
                    board_a_alive["ok"] = False  # Simulate board A going offline right after S1A_CSE_REDUND
                    lat = 4700.0 + offset
                return BoardEvalResult(
                    trial_id=trial_id,
                    board_ip=ip,
                    median_us=lat,
                    noise_us=10.0,
                    diff_bytes=0,
                    min_cos=1.0,
                    ddr_ratio=0.35,
                    mac_util_pct=42.0,
                )

            cfg = DeepExploreConfig(
                workspace=td,
                budget_hours=1.0,
                max_trials=3,
                chip="j6p",
                core_num=1,
            )
            runner = DeepExploreRunner(
                config=cfg,
                compile_backend=MockCompileBackend(fake_compile),
                board_backend=MockBoardEvalBackend(measure_fn=fake_measure),
            )
            runner.boards = [{"ip": board_a, "chip_key": "j6p"}, {"ip": board_b, "chip_key": "j6p"}]
            summary = runner.run()

            # BASE and S1A_CSE_REDUND ran on board_a (same-board pinning, not round-robin);
            # when board_a died before S1A_FULL_EQUIV, runner failed over to board_b,
            # re-measured champion S1A_CSE_REDUND on board_b first, then measured S1A_FULL_EQUIV on board_b!
            self.assertEqual(eval_calls[0], ("BASE", board_a))
            self.assertEqual(eval_calls[1], ("S1A_CSE_REDUND", board_a))
            self.assertIn(("S1A_CSE_REDUND", board_b), eval_calls)
            self.assertIn(("S1A_FULL_EQUIV", board_b), eval_calls)
            self.assertEqual(summary["champion"]["trial_id"], "S1A_FULL_EQUIV")
            self.assertGreaterEqual(len(summary.get("board_failovers") or []), 1)


if __name__ == "__main__":
    unittest.main()
