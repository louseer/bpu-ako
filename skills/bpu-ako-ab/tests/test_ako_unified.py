#!/usr/bin/env python3
"""Unit and integration tests for unified bpu-ako-ab (15 boards, dynamic clock, qat_bc + pytorch)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def _read_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class TestAkoUnifiedBackends(unittest.TestCase):
    def test_four_boards_and_boosted_j6p_floor(self):
        import init_workspace as iw

        for ip, expected_chip in (
            ("10.64.32.229", "J6P"),
            ("10.64.32.237", "J6P"),
            ("10.103.122.129", "J6P"),
            ("10.64.32.115", "J6P"),
            ("10.64.32.232", "J6P"),
            ("10.64.61.147", "J6P"),
            ("10.68.6.101", "J6P"),
            ("10.64.61.25", "J6P"),
            ("10.103.43.130", "J6H"),
            ("10.64.32.133", "J6H"),
            ("10.103.43.129", "J6H"),
            ("10.64.32.91", "J6M"),
            ("10.64.32.86", "J6M"),
            ("10.64.32.90", "J6M"),
            ("10.103.122.120", "S6P"),
        ):
            info = iw.resolve_board_and_clock(ip, expected_chip)
            self.assertEqual(info["chip"], expected_chip)
            self.assertEqual(info["board_ip"], ip)

        j6m = iw.resolve_board_and_clock("10.64.32.91", "J6M")
        self.assertEqual(j6m["march_perf"], "nash-m")
        self.assertEqual(j6m["march_compile"], "nash_m")
        self.assertAlmostEqual(j6m["clock_ghz"], 1.5)
        self.assertAlmostEqual(j6m["ddr_peak_gbps"], 76.8)
        self.assertAlmostEqual(j6m["whole_chip_l2m_mb"], 0.0)
        # 3 TAE * 4096 MAC * 2 ops * 1.5 GHz = 36.9 TOPS; INT16 half = 18.4
        self.assertAlmostEqual(j6m["int8_tops"], 36.9, places=1)
        self.assertAlmostEqual(j6m["int16_tops"], 18.4, places=1)

        j6h = iw.resolve_board_and_clock("10.103.43.130", "J6H")
        self.assertEqual(j6h["march_perf"], "nash-h")
        self.assertEqual(j6h["march_compile"], "nash_h")
        self.assertAlmostEqual(j6h["clock_ghz"], 1.5)
        self.assertAlmostEqual(j6h["ddr_peak_gbps"], 204.0)
        self.assertAlmostEqual(j6h["whole_chip_l2m_mb"], 24.0)
        self.assertEqual(j6h["num_cores"], 3)
        self.assertAlmostEqual(j6h["l1m_per_core_mb"], 8.0)
        self.assertEqual(j6h["aae_engines_per_core"], 6)
        self.assertEqual(j6h["vae_engines_per_core"], 5)
        self.assertEqual(j6h["internal_march"], "b30h")
        self.assertEqual(j6h["bpu_arch"], "B30PA")
        # 4 TAE * 4096 MAC * 2 ops * 1.5 GHz = 49.2 TOPS; INT16 half = 24.6
        self.assertAlmostEqual(j6h["int8_tops"], 49.2, places=1)
        self.assertAlmostEqual(j6h["int16_tops"], 24.6, places=1)

        # Boosted J6P @ 1.65 GHz -> 54.1 TOPS per core
        boost = iw.resolve_board_and_clock("10.64.61.147", "J6P", freq_hz=1_650_000_000)
        self.assertAlmostEqual(boost["clock_ghz"], 1.65)
        self.assertAlmostEqual(boost["int8_tops"], 54.1, places=1)
        self.assertEqual(boost["freq_source"], "explicit")

    def test_qat_bc_workspace_lock_candidate_queue_and_mock_gate_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_runner = os.path.join(tmp, "fake_runner")
            os.makedirs(fake_runner)
            fake_bc = os.path.join(tmp, "demo_qat.bc")
            with open(fake_bc, "wb") as fh:
                fh.write(b"MLIR_FAKE_QAT_BC")

            ws = os.path.join(tmp, "exp_qat_bc")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws,
                    "--name", "demo-qat",
                    "--backend", "qat_bc",
                    "--qat-bc", fake_bc,
                    "--board", "10.68.6.101",
                    "--chip", "J6P",
                    "--freq-hz", "1650000000",
                    "--cores", "0",
                    "--runner-dir", fake_runner,
                    "--defined-bytes", "10485760",
                    "--total-macs", "1000000000",
                ],
                check=True,
            )

            plan = _read_json(os.path.join(ws, "plan.json"))
            self.assertEqual(plan["backend"], "qat_bc")
            self.assertEqual(plan["board"], "10.68.6.101")
            self.assertEqual(plan["eval_seed"], 101)
            self.assertEqual(plan["eval_seeds"], [101, 202, 303])
            self.assertEqual(plan["budget_hours"], 24)
            self.assertAlmostEqual(plan["int8_peak_tops_per_core"], 54.1, places=1)
            self.assertTrue(os.path.isfile(os.path.join(ws, "shared", "qat_source", "model_qat.bc")))
            self.assertTrue(os.path.isfile(os.path.join(ws, "solution", "qat_bc_equiv_spec.json")))
            self.assertTrue(os.path.isfile(os.path.join(ws, "solution", "bc_patch.py")))
            self.assertTrue(os.path.isfile(os.path.join(ws, "solution", "qat_bc_recipe.json")))
            self.assertTrue(plan["forbid_post_convert_bc_edit"])
            self.assertEqual(plan["levels"], ["BC_EQUIV", "BC_HPC", "B"])
            self.assertNotIn("BC_STAGE_HBO", plan["levels"])
            base_rec = _read_json(os.path.join(ws, "solution", "qat_bc_recipe.json"))
            self.assertNotIn("stage_hbo", base_rec)

            # Lock shared/ and scripts/bench.sh
            subprocess.run(
                [sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"), "--dir", ws, "--lock-shared"],
                check=True,
            )
            self.assertTrue(os.path.isfile(os.path.join(ws, "shared", "MANIFEST.sha256")))

            # Generate single-variable candidate queue from synthetic Regime 1 scan report
            scan_file = os.path.join(tmp, "scan.json")
            with open(scan_file, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "regime": "REGIME_1",
                        "candidates": [
                            {"prefix": "net.backbone.stage2", "conv_count": 6},
                            {"prefix": "net.neck.fpn", "conv_count": 10},
                        ],
                    },
                    fh,
                )
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "ako_unified_driver.py"),
                    "plan-qat-bc",
                    "--workspace", ws,
                    "--scan-json", scan_file,
                ],
                check=True,
            )
            q_doc = _read_json(os.path.join(ws, "state", "qat_bc_candidates.json"))
            e1_doc = _read_json(os.path.join(ws, "state", "qat_bc_e1_candidates.json"))
            step_names = [s["name"] for s in q_doc["steps"]]
            # Phase-1 trunk queue is strictly pure E0 ordered d -> b (presets + lg/bal micro-grid) -> c (HPC)
            self.assertEqual(len(q_doc["steps"]), 8)
            self.assertEqual(q_doc["tier"], "E0")
            self.assertTrue(all(s.get("tier") == "E0" and not s["name"].startswith("e1_") for s in q_doc["steps"]))
            layers_seq = [s["layer"] for s in q_doc["steps"]]
            self.assertLess(layers_seq.index("d"), layers_seq.index("b"))
            self.assertLess(layers_seq.index("b"), layers_seq.index("c"))
            # Phase-2 E1 queue is pre-staged separately for the post-E0 `ako/e1-opt` branch
            self.assertEqual(e1_doc["tier"], "E1")
            self.assertEqual(e1_doc["branch"], "ako/e1-opt")
            self.assertGreaterEqual(len(e1_doc["steps"]), 2)
            # Default policy: (1) NO L2M search (`lock_l2m_quota_*` absent), (2) `sweep_max_lg_60` + compiler presets present
            self.assertEqual([n for n in step_names if n.startswith("lock_l2m_quota_")], [])
            self.assertEqual([n for n in step_names if n.startswith("sweep_max_lg_")], ["sweep_max_lg_60"])
            self.assertTrue(any(n.startswith("compiler_preset_b1_") for n in step_names))
            base_opts = _read_json(os.path.join(ws, "solution", "compile_opts.json"))
            self.assertIsNone(base_opts.get("max_l2m_mb"))

            # Apply first c-layer E0 step (L1M HpcContext for <=8 convs) and verify shared/ integrity remains intact
            first_hpc_step = next(s["step_id"] for s in q_doc["steps"] if s["layer"] == "c")
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "ako_unified_driver.py"),
                    "apply-step",
                    "--workspace", ws,
                    "--step", str(first_hpc_step),
                ],
                check=True,
            )
            rec = _read_json(os.path.join(ws, "solution", "qat_bc_recipe.json"))
            self.assertEqual(len(rec["regions"]), 1)
            self.assertEqual(rec["regions"][0]["memory_space"], "L1M")
            self.assertEqual(rec["regions"][0]["in_layout"], "LsAny")
            self.assertEqual(rec["regions"][0]["out_layout"], "Ls16WxC")
            self.assertEqual(rec["regions"][0]["tiling"], [[1, 1]])

            # Verify solution/build.py template forwards v3.4/v3.6 compile flags, explicit_env scrub & compiler_remarks
            with open(os.path.join(ws, "solution", "build.py"), encoding="utf-8") as bfh:
                build_py_txt = bfh.read()
            for tok in (
                "--enable-merge-layer",
                "--disable-broadcast-const-fold",
                "--max-time-per-fc",
                "--no-debug",
                "compiler_remarks",
                "_build_clean_compile_env",
                "explicit_env",
            ):
                self.assertIn(tok, build_py_txt)

            # Run baseline and iter-1 via bench.sh --mock-board and verify outer-loop triage + check_gates.py
            env_base = dict(os.environ, AKO_MOCK_LAT_US="200.0", AKO_MOCK_SPREAD_US="1.0")
            subprocess.run(["bash", "scripts/bench.sh", "baseline", "--mock-board"], cwd=ws, env=env_base, check=True)

            # Outer-loop Round 1 opportunity identification (`ako_unified_driver.py triage`)
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "ako_unified_driver.py"),
                    "triage",
                    "--workspace", ws,
                    "--round", "1",
                    "--append-iterations",
                ],
                check=True,
            )
            opps_doc = _read_json(os.path.join(ws, "state", "opportunities_r1.json"))
            self.assertEqual(opps_doc["round"], 1)
            self.assertGreaterEqual(len(opps_doc["opportunities"]), 1)
            self.assertTrue(opps_doc["opportunities"][0]["opp_id"].startswith("O-R1-"))
            with open(os.path.join(ws, "ITERATIONS.md"), encoding="utf-8") as it_fh:
                it_txt = it_fh.read()
            self.assertIn("Opportunity Register (Round R1)", it_txt)
            self.assertIn("Negative Results & Blocked Attempts", it_txt)

            env_cand = dict(os.environ, AKO_MOCK_LAT_US="150.0", AKO_MOCK_SPREAD_US="1.0")
            subprocess.run(["bash", "scripts/bench.sh", "iter-1", "--mock-board"], cwd=ws, env=env_cand, check=True)

            verdict_json = os.path.join(tmp, "verdict.json")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(SCRIPTS_DIR, "check_gates.py"),
                    "--workspace", ws,
                    "--allow-mock",
                    "--json-out", verdict_json,
                ],
                check=True,
            )
            verdict = _read_json(verdict_json)
            self.assertEqual(verdict["verdict"], "CANDIDATE")
            self.assertEqual(verdict["gates"]["integrity"]["status"], "PASS")
            self.assertAlmostEqual(verdict["net_gain_us"], 50.0, places=2)

            # Commit sealed E0 winner on trunk, then start post-E0 isolated E1 branch (`ako/e1-opt`)
            subprocess.run(["git", "config", "user.email", "ako@test.local"], cwd=ws, check=True)
            subprocess.run(["git", "config", "user.name", "AKO Test"], cwd=ws, check=True)
            subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
            subprocess.run(["git", "commit", "-m", "feat: seal E0 winner"], cwd=ws, check=True)
            trunk_br = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ws, text=True).strip()

            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "ako_unified_driver.py"),
                    "init-e1-branch",
                    "--workspace", ws,
                ],
                check=True,
            )
            cur_br = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ws, text=True).strip()
            self.assertEqual(cur_br, "ako/e1-opt")

            # Apply E1 step 1 on `ako/e1-opt` -> mutates E1 spec only on `ako/e1-opt`, leaving trunk E0 untouched
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "ako_unified_driver.py"),
                    "apply-step",
                    "--workspace", ws,
                    "--step", "1",
                ],
                check=True,
            )
            e1_eq = _read_json(os.path.join(ws, "solution", "qat_bc_equiv_spec.json"))
            e1_meta = _read_json(os.path.join(ws, "solution", "solution_meta.json"))
            self.assertTrue(e1_eq["allow_e1_commute"])
            self.assertEqual(e1_meta["equivalence_tier"], "E1")

            # Switching back to trunk with `-f` (or inspecting trunk git tree) confirms E0 trunk stays 100% pure E0
            trunk_eq_raw = subprocess.check_output(
                ["git", "show", f"{trunk_br}:solution/qat_bc_equiv_spec.json"], cwd=ws, text=True
            )
            self.assertFalse(json.loads(trunk_eq_raw).get("allow_e1_commute", False))

            # Verify Deliverable B 8-section summary HTML generator (zero external CDN links)
            sum_html = os.path.join(tmp, "demo_ako_summary_report.html")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    os.path.join(SCRIPTS_DIR, "build_ako_summary_report.py"),
                    "--workspace", ws,
                    "--deliverable-a-href", "demo_all_in_one.html",
                    "--out-html", sum_html,
                ],
                check=True,
            )
            with open(sum_html, encoding="utf-8") as fh:
                doc_txt = fh.read()
            for sec_id in ("sec1", "sec2", "sec3", "sec4", "sec5", "sec6", "sec7", "sec8"):
                self.assertIn(f'id="{sec_id}"', doc_txt)
            self.assertIn("demo_all_in_one.html", doc_txt)
            self.assertNotIn("https://cdn.", doc_txt)

    def test_decoupled_equiv_scan_steps_and_e0_bitwise_gate(self):
        import ako_unified_driver as aud
        import check_gates as cg

        steps = aud.generate_candidates_from_scan(
            scan_doc={"regime": "REGIME_4", "candidates": []},
            base_compile_opts={"opt": 2},
            whole_chip_l2m_mb=24.0,
            allow_e1=False,
            equiv_scan_doc={
                "e_cse": {"total_cse_eliminated": 460},
                "e_redund": {"bypassed_f16_full_range_clips": 18, "hoisted_before_tile_ops": 48},
                "e_fuse_unlocked_after_cse": {"conv1x1_group_count": 0, "linear_group_count": 6},
                "e_fuse_unlocked_if_qkv_norm_isolated": {"linear_group_count": 22},
            },
        )
        self.assertEqual(steps[0]["levels"], ["BC_EQUIV"])
        self.assertTrue(steps[0]["equiv_spec"]["enable_cse"])
        self.assertFalse(steps[0]["equiv_spec"]["enable_sibling_fusion"])
        self.assertTrue(steps[0]["recipe"]["forbid_post_convert_bc_edit"])
        self.assertEqual(steps[1]["name"], "e0_sibling_projection_fusion")
        self.assertTrue(steps[1]["equiv_spec"]["enable_sibling_fusion"])
        self.assertEqual(steps[2]["name"], "e0_norm_isolated_qkv_fusion")
        self.assertFalse(steps[2]["equiv_spec"]["protect_attention_qkv"])
        # Default convergence check: single lg=60 step and zero L2M search steps
        self.assertEqual([s["name"] for s in steps if s["name"].startswith("sweep_max_lg_")], ["sweep_max_lg_60"])
        self.assertEqual([s["name"] for s in steps if s["name"].startswith("lock_l2m_quota_")], [])

        # Baseline L2M=0 forces L1M memory space; explicit allow_l2m_search=True adds L2M search step
        steps_opt_in = aud.generate_candidates_from_scan(
            scan_doc={
                "regime": "REGIME_1",
                "ref_hbm_info": {"l2m_mib": 0.0},
                "candidates": [{"prefix": "net.neck.fpn", "conv_count": 12}],
            },
            base_compile_opts={"opt": 2, "max_l2m_mb": None},
            whole_chip_l2m_mb=24.0,
            allow_l2m_search=True,
        )
        hpc_steps = [s for s in steps_opt_in if s["levels"] == ["BC_HPC"]]
        self.assertEqual(hpc_steps[0]["recipe"]["regions"][0]["memory_space"], "L1M")
        self.assertEqual(hpc_steps[0]["recipe"]["regions"][0]["in_layout"], "LsAny")
        self.assertEqual(hpc_steps[0]["recipe"]["regions"][0]["tiling"], [[1, 1]])
        self.assertEqual(
            [s["name"] for s in steps_opt_in if s["name"].startswith("lock_l2m_quota_")],
            ["lock_l2m_quota_12m"],
        )

        # Law 7 BARRIER_RISK_OVERLAP deprioritization & fine block_partition (<=8 convs)
        steps_barrier = aud.generate_candidates_from_scan(
            scan_doc={
                "regime": "REGIME_1",
                "candidates": [
                    {"mod_prefix": "net.overlap_heavy", "conv2d": 10, "flags": ["BARRIER_RISK_OVERLAP"]},
                    {"mod_prefix": "net.clean_stage", "conv2d": 6, "flags": []},
                ],
            },
            base_compile_opts={"opt": 2},
            whole_chip_l2m_mb=24.0,
        )
        hpc_b = [s for s in steps_barrier if s["levels"] == ["BC_HPC"]]
        self.assertEqual(len(hpc_b), 2)
        self.assertEqual(hpc_b[0]["recipe"]["regions"][0]["prefix"], "net.clean_stage")
        self.assertEqual(hpc_b[1]["recipe"]["regions"][1]["prefix"], "net.overlap_heavy")
        self.assertTrue(hpc_b[1]["recipe"]["regions"][1]["block_partition"])
        self.assertEqual(hpc_b[1]["recipe"]["regions"][1]["max_convs_per_block"], 8)

        base_r = {
            "seed": "101", "compiled": True, "correct": True,
            "corr": {"main": {"cos": 1.0, "maxabs": 0.0, "diff_bytes": 0}},
        }
        cand_exact = {
            "seed": "101", "compiled": True, "correct": True,
            "corr": {"main": {"cos": 1.0, "maxabs": 0.0, "diff_bytes": 0}},
        }
        cand_drift = {
            "seed": "101", "compiled": True, "correct": True,
            "corr": {"main": {"cos": 0.999999, "maxabs": 1e-6, "diff_bytes": 4}},
        }
        self.assertEqual(cg.gate_corr(base_r, cand_exact, require_e0_bitwise=True)["status"], "PASS")
        self.assertEqual(cg.gate_corr(base_r, cand_drift, require_e0_bitwise=True)["status"], "FAIL")

        # E1 gate enforces min_cos >= 0.999 AND not below non-exact baseline cos
        base_non_exact = {
            "seed": "101", "compiled": True, "correct": True,
            "corr": {"main": {"cos": 0.99980, "maxabs": 1e-3, "diff_bytes": 100}},
        }
        cand_drop_below_base = {
            "seed": "101", "compiled": True, "correct": True,
            "corr": {"main": {"cos": 0.99930, "maxabs": 2e-3, "diff_bytes": 120}},
        }
        cand_preserve_base = {
            "seed": "101", "compiled": True, "correct": True,
            "corr": {"main": {"cos": 0.99978, "maxabs": 1e-3, "diff_bytes": 110}},
        }
        self.assertEqual(cg.gate_corr(base_non_exact, cand_drop_below_base, allow_e1=True)["status"], "FAIL")
        self.assertEqual(cg.gate_corr(base_non_exact, cand_preserve_base, allow_e1=True)["status"], "PASS")

    def test_outer_loop_opportunity_triage_and_tae_gap_clusters(self):
        import summarize_opportunities as so

        prof_summary = {
            "span_us": 1000.0,
            "ddr_ratio": 1.85,
            "ddr": {"whole_chip_total_bytes": 12_500_000},
            "core0": {
                "span_us": 1000.0,
                "idle_us": 180.0,
                "unit_busy_us": {"TAE": 350.0, "LDDR": 520.0, "STORE": 210.0, "TRANS": 180.0, "VAE": 90.0, "VPU": 70.0},
                "unit_pct": {"TAE": 35.0, "LDDR": 52.0, "STORE": 21.0, "TRANS": 18.0, "VAE": 9.0, "VPU": 7.0},
            },
            "top_stages": [{"stage": "net.backbone.stage2", "busy_us": 420.0}],
        }
        occ_doc = {
            "summary": {"l1m_avg_mb": 2.9, "l1m_peak_mb": 4.4},
            "segments": [{"seg": "net.backbone.stage2", "ddr_st_act_mb": 3.6}],
        }
        decoded_doc = {
            "details": [[
                {"inst_type": "TAE", "start_time (us)": 0.0, "working_time (us)": 100.0},
                {"inst_type": "LDDR", "start_time (us)": 110.0, "working_time (us)": 190.0},
                {"inst_type": "TAE", "start_time (us)": 320.0, "working_time (us)": 150.0},
            ]]
        }
        opps = so.identify_opportunities(
            prof_summary=prof_summary, occ_doc=occ_doc, decoded_doc=decoded_doc, round_num=1, backend="qat_bc"
        )
        types = {o["type"] for o in opps}
        self.assertIn("TAE-idle", types)
        self.assertIn("memory-occupancy", types)
        self.assertIn("pipeline", types)
        tae_opp = next(o for o in opps if o["type"] == "TAE-idle")
        self.assertGreaterEqual(len(tae_opp["gap_clusters"]), 1)
        self.assertAlmostEqual(tae_opp["gap_clusters"][0]["tae_idle_us"], 220.0, places=1)


if __name__ == "__main__":
    unittest.main()
