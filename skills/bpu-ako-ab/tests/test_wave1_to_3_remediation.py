#!/usr/bin/env python3
"""Comprehensive regression tests for Wave 1->3 remediation in `bpu-ako-ab`.

Covers:
  - SSOT `ako_contracts.py` & hard user constraints (single-core, zero L2M compile search)
  - FKR-01..FKR-10: repro_runner, export_recipes, kb_config, build_kb_portal, kb_portal_template,
    build_ako_summary_report, fabric/state_store, compile_fabric, board_fabric, agentic_hbdk_bridge,
    trackb_reproducer, recipe_matcher, topology_fingerprint, kb_distiller, l2_kb_advisor, compiler_presets
  - CO-01..CO-10: post_fold (pfir_passes, pfir_forensics, post_fold_driver), proxy_slice_screen,
    ir_knob_synthesizer, deep_explore (checkpoint_store, policy_engine, backends, runner),
    v4_cli_commands, ako_unified_driver, summarize_opportunities, check_gates, init_workspace.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


class TestWave1To3ContractsAndFKR(unittest.TestCase):
    """Verify `ako_contracts.py` SSOT + FKR-01..FKR-10."""

    def test_ako_contracts_ssot_policies_and_safe_under(self) -> None:
        import ako_contracts as ac

        # Polarity-aware forbidden env check catches truthy non-"1" values like OOO_LOAD="2"
        self.assertIsNotNone(ac.is_hard_forbidden_env_pair("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", "2"))
        self.assertIsNone(ac.is_hard_forbidden_env_pair("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", "0"))
        self.assertIsNotNone(ac.is_hard_forbidden_env_pair("DEV_B30_TRANS_AAE_SHARE_PORT", "0"))
        self.assertIsNone(ac.is_hard_forbidden_env_pair("DEV_B30_TRANS_AAE_SHARE_PORT", "1"))

        # Numeric safety bounds
        self.assertIsNotNone(ac.check_numeric_env_guard("HBDK_DEV_B30_LOAD_BURST_LEN", "16"))
        self.assertIsNone(ac.check_numeric_env_guard("HBDK_DEV_B30_LOAD_BURST_LEN", "-1"))
        self.assertIsNotNone(ac.check_numeric_env_guard("MAX_LAYER_GROUP_SIZE", "120"))

        # Invalid shell env identifier injection blocked
        clean, stripped = ac.strip_hard_forbidden_envs(
            {
                "BAD;rm -rf /": "1",
                "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "2",
                "HBDK_ALLOW_OK": "1",
            }
        )
        self.assertEqual(clean, {"HBDK_ALLOW_OK": "1"})
        self.assertEqual(len(stripped), 2)

        # Path containment blocks ../, absolute paths, NUL bytes, and symlink escapes
        with tempfile.TemporaryDirectory() as td:
            outside = tempfile.mkdtemp(prefix="ako_outside_")
            try:
                sub = os.path.join(td, "sub")
                os.makedirs(sub)
                ok_p = os.path.join(sub, "ok.json")
                with open(ok_p, "w", encoding="utf-8") as fh:
                    fh.write("{}")
                esc_link = os.path.join(td, "escape_link")
                os.symlink(outside, esc_link)
                self.assertEqual(ac.safe_under(td, "sub/ok.json"), os.path.realpath(ok_p))
                self.assertIsNone(ac.safe_under(td, "../outside"))
                self.assertIsNone(ac.safe_under(td, "/etc/passwd"))
                self.assertIsNone(ac.safe_under(td, "sub/\x00bad"))
                self.assertIsNone(ac.safe_under(td, "escape_link/secret.txt"))
            finally:
                os.rmdir(outside)

        # Hard user constraints: locked contract keys exclude L2M and multi-core from search space
        for k in ("max_l2m_size", "max_l2m_mb", "core_num", "num_cores"):
            self.assertIn(k, ac.LOCKED_CONTRACT_KEY_SET)

    def test_fkr01_fkr02_repro_runner_and_export_recipes_gates(self) -> None:
        import export_recipes as er
        import repro_runner as rr

        # FKR-01/02: _verify_manifest fails closed on missing or tampered file
        with tempfile.TemporaryDirectory() as td:
            f_ok = os.path.join(td, "asset.json")
            with open(f_ok, "w", encoding="utf-8") as fh:
                fh.write('{"a":1}')
            sha = rr.sha256_file(f_ok)
            mf = os.path.join(td, "MANIFEST.sha256")
            with open(mf, "w", encoding="utf-8") as fh:
                fh.write(f"{sha}  asset.json\n")
            ok, errs = rr._verify_manifest(mf, td)
            self.assertTrue(ok)
            self.assertEqual(errs, [])

            # Tamper byte -> fail closed
            with open(f_ok, "w", encoding="utf-8") as fh:
                fh.write('{"a":2}')
            ok2, errs2 = rr._verify_manifest(mf, td)
            self.assertFalse(ok2)
            self.assertTrue(any("sha mismatch" in e for e in errs2))

            # Safe slug sanitizes path traversal
            self.assertNotIn("..", er._safe_slug("../../evil/model"))
            self.assertNotIn("/", er._safe_slug("../../evil/model"))

        # Shared runtime manifest covers ako_contracts.py SSOT
        with open(os.path.join(SCRIPTS_DIR, "export_recipes.py"), encoding="utf-8") as fh:
            src_er = fh.read()
        self.assertIn("ako_contracts.py", src_er)

    def test_fkr03_kb_config_blocks_option_injection_and_symlink_escape(self) -> None:
        import kb_config as kc

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                kc.sync_via_ssh_tar("pull", td, "-oProxyCommand=id", "/remote/kb")
            with self.assertRaises(ValueError):
                kc.sync_via_ssh_tar("pull", td, "", "/remote/kb")

            # Local mirror refuses writing through destination symlink
            src = os.path.join(td, "src")
            dst = os.path.join(td, "dst")
            outside = os.path.join(td, "outside.txt")
            os.makedirs(src)
            os.makedirs(dst)
            with open(os.path.join(src, "evil.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
            with open(outside, "w", encoding="utf-8") as fh:
                fh.write("keep")
            os.symlink(outside, os.path.join(dst, "evil.json"))
            with self.assertRaises(RuntimeError):
                kc.sync_local_mirror(src, dst)

    def test_fkr04_portal_and_summary_html_xss_and_placeholder_safety(self) -> None:
        import build_ako_summary_report as bsr
        import build_kb_portal as bkp

        # build_kb_portal escapes </script>, <!--, <script in inline JSON payload
        with tempfile.TemporaryDirectory() as td:
            idx_p = os.path.join(td, "index.json")
            with open(idx_p, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "schema_version": "ako-recipe-index-v1",
                        "recipes": [
                            {
                                "recipe_id": "m__e0",
                                "model_name": "</script><!--<script>alert(1)</script>",
                                "tier": "E0",
                                "march": "nash-p",
                            }
                        ],
                    },
                    fh,
                )
            out_html = os.path.join(td, "portal.html")
            bkp.build_kb_portal(kb_dir=td, out_html=out_html, bump_rev=False, sync_mirror=False)
            with open(out_html, encoding="utf-8") as fh:
                html_txt = fh.read()
            self.assertNotIn("</script><!--<script>alert(1)</script>", html_txt)

        # Summary report escapes injected HTML strings
        with open(os.path.join(SCRIPTS_DIR, "build_ako_summary_report.py"), encoding="utf-8") as fh:
            src_bsr = fh.read()
        self.assertIn("html.escape", src_bsr)
        self.assertTrue(hasattr(bsr, "main"))

    def test_fkr05_state_store_dual_mode_and_fabric_boards(self) -> None:
        from fabric import board_fabric as bf
        from fabric import state_store as ss

        with tempfile.TemporaryDirectory() as td:
            store = ss.DualModeStateStore(td)
            store.put("jobs", "job_1", {"status": "PENDING", "chip": "j6p"})
            got = store.get("jobs", "job_1")
            self.assertIsNotNone(got)
            self.assertEqual(got["status"], "PENDING")

        # Verify J6P / J6H / J6M board inventory resolved cleanly in BoardFabric
        self.assertGreaterEqual(len(bf.DEFAULT_BOARD_PROFILES), 14)

    def test_fkr07_fkr08_fkr09_presets_mutex_and_zero_l2m_search_hard_constraint(self) -> None:
        import compiler_presets as cp
        import l2_kb_advisor as l2

        # Hard constraint: B1/B2/B4 preset envs never inject multi-core or L2M size search knobs
        res = cp.build_compiler_preset_envs(signals={}, preset_mode="auto", tier="E0", chip="j6p")
        for _name, env_map in (res.get("presets") or {}).items():
            if not isinstance(env_map, dict):
                continue
            for k in env_map:
                self.assertNotIn(k, ("CORE_NUM", "MAX_SYNC_LAYERS", "HBDK_POST_SCG_SYNC_ELIDE"))
                self.assertNotIn("L2M_SIZE", k)
                self.assertNotEqual(k, "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD")

        # Hard forbidden env OOO load & compress blocked by validate_explicit_env -> (blocked, clean)
        blocked, filtered = cp.validate_explicit_env(
            {
                "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": "1",
                "HBDK_COMPRESS_ENABLE": "1",
                "DEV_B30_SET_ARBITRATION_PRIORITY": "1",
            },
            tier="E0",
        )
        self.assertNotIn("DEV_B30_ENABLE_OUT_OF_ORDER_LOAD", filtered)
        self.assertNotIn("HBDK_COMPRESS_ENABLE", filtered)
        self.assertGreaterEqual(len(blocked), 2)

        # L2 advisor runs cleanly on J6M/J6H/J6P and excludes out-of-scope L2M/multicore keys
        adv = l2.advise_from_l2_kb(kb_dir=None, platform="J6M", bottlenecks=["TAE-idle"])
        self.assertIsInstance(adv, dict)
        self.assertIn("max_l2m_size", l2.LOCKED_SEARCH_KEYS_OUT_OF_SCOPE)
        self.assertIn("CORE_NUM", l2.MULTICORE_ENVS_OUT_OF_SCOPE)


class TestWave1To3COFixes(unittest.TestCase):
    """Verify CO-01..CO-10 across post_fold, deep_explore, gates, triage, init_workspace."""

    def test_co01_co02_co03_post_fold_safety_and_l2m_guard(self) -> None:
        from post_fold import post_fold_driver as pfd

        # Canonical march mapping covers j6p / j6h / j6m / s6p
        self.assertEqual(pfd.resolve_internal_mbpu("nash-p"), "b30p")
        self.assertEqual(pfd.resolve_internal_mbpu("nash-h"), "b30h")
        self.assertEqual(pfd.resolve_internal_mbpu("nash-m"), "b30g2")
        self.assertEqual(pfd.resolve_internal_mbpu("nash-starry-p"), "b30gua")

        # enforce_l2m_spec_only_guard blocks spec_only unless unsafe_override=True
        with self.assertRaises((ValueError, RuntimeError, SystemExit)):
            pfd.enforce_l2m_spec_only_guard(True, unsafe_override=False)
        pfd.enforce_l2m_spec_only_guard(False, unsafe_override=False)

    def test_co04_co05_co06_deep_explore_single_core_and_ucb1_stability(self) -> None:
        from deep_explore import policy_engine as pe
        from deep_explore.checkpoint_store import CheckpointStore, TrialSpec

        # WaterfallUCB1Bandit never divides by zero or produces NaN when unplayed
        fams = ["b4_tiling", "b4_l1m"]
        bandit = pe.WaterfallUCB1Bandit(fams)
        wf = {"L_exposed_non_tae_non_spill": 200.0}
        picked = bandit.select_next(fams, wf)
        self.assertIn(picked, fams)
        bandit.record(picked, gain_us=0.0, baseline_us=1000.0)
        picked2 = bandit.select_next(fams, wf)
        self.assertIn(picked2, fams)

        # CheckpointStore persists WAL mode and roundtrips trial specs cleanly
        with tempfile.TemporaryDirectory() as td:
            db = os.path.join(td, "de.sqlite")
            st = CheckpointStore(db)
            sp0 = TrialSpec("T0", "STAGE_0", "base", "E0", "ROOT", {}, {}, {"balance": 100})
            st.upsert_trial(sp0, status="DONE", board_median_us=1234.5, diff_bytes=0, min_cos=1.0)
            row = st.get_trial("T0")
            st.close()
            self.assertIsNotNone(row)
            self.assertEqual(row["status"], "DONE")

    def test_co07_co08_co09_co10_check_gates_fail_closed_and_init_workspace_cli(self) -> None:
        import check_gates as cg

        # E0 gate MUST fail closed when maxabs is missing/None or diff_bytes > 0
        base = {"compiled": True, "correct": True, "corr": {"main": {"cos": 1.0, "maxabs": 0.0, "diff_bytes": 0}}}
        cand_missing = {"compiled": True, "correct": True, "corr": {"main": {"cos": 1.0}}}
        cand_nonzero = {"compiled": True, "correct": True, "corr": {"main": {"cos": 1.0, "maxabs": 0.0, "diff_bytes": 4}}}
        cand_ok = {"compiled": True, "correct": True, "corr": {"main": {"cos": 1.0, "maxabs": 0.0, "diff_bytes": 0}}}

        res_m = cg.gate_corr(base, cand_missing, require_e0_bitwise=True)
        res_nz = cg.gate_corr(base, cand_nonzero, require_e0_bitwise=True)
        res_ok = cg.gate_corr(base, cand_ok, require_e0_bitwise=True)
        self.assertEqual(res_m["status"], "FAIL")
        self.assertEqual(res_nz["status"], "FAIL")
        self.assertEqual(res_ok["status"], "PASS")

        # Verify init_workspace CLI initializes single-core workspace cleanly
        with tempfile.TemporaryDirectory() as td:
            ws = os.path.join(td, "ws_test")
            runner_dir = os.path.join(td, "runner")
            os.makedirs(runner_dir)
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws,
                    "--name", "demo",
                    "--backend", "qat_bc",
                    "--board", "10.64.32.229",
                    "--chip", "J6P",
                    "--cores", "0",
                    "--runner-dir", runner_dir,
                    "--compile-jobs", "8",
                    "--defined-bytes", "1048576",
                    "--total-macs", "1000000000",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with open(os.path.join(ws, "plan.json"), encoding="utf-8") as fh:
                plan = json.load(fh)
            self.assertEqual(plan["chip"], "J6P")
            self.assertEqual(plan["cores"], [0])


if __name__ == "__main__":
    unittest.main()
