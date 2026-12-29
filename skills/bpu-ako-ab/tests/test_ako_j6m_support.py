#!/usr/bin/env python3
"""Comprehensive regression & invariance tests for J6M (nash-m / b30g2 / B30GA) support in `bpu-ako-ab`."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_ROOT = os.path.dirname(TESTS_DIR)
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
POST_FOLD_DIR = os.path.join(SCRIPTS_DIR, "post_fold")
for _p in (SCRIPTS_DIR, POST_FOLD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ako_unified_driver as aud  # noqa: E402
import build_ako_summary_report as basr  # noqa: E402
import compiler_presets as cp  # noqa: E402
import init_workspace as iw  # noqa: E402
import kb_portal_template as kpt  # noqa: E402
import l2_kb_advisor as l2a  # noqa: E402
import pfir_ir_utils as pfir_u  # noqa: E402
import post_fold_driver as pf_drv  # noqa: E402
import summarize_opportunities as sopp  # noqa: E402
import summarize_prof as sprof  # noqa: E402
import v4_cli_commands as v4c  # noqa: E402
from deep_explore.backends import select_dedicated_boards  # noqa: E402
from deep_explore.runner import DeepExploreConfig, DeepExploreRunner  # noqa: E402
from fabric.board_fabric import DEFAULT_BOARD_PROFILES, BoardFabric, _norm_chip  # noqa: E402
from substrate.agentic_hbdk_bridge import (  # noqa: E402
    audit_and_plan_io_alignment,
    resolve_authorized_l2m_quota,
)
from substrate.kb_distiller import _canon_platform_list  # noqa: E402
from substrate.trackb_reproducer import INTERNAL_MARCH_MAP as TB_MARCH_MAP, extract_minimal_lit_reproducer  # noqa: E402


class TestBoardFabricJ6M(unittest.TestCase):
    def test_norm_chip_aliases(self) -> None:
        for alias in ("J6M", "j6m", "NASH-M", "nash_m", "B30G2", "b30ga", "BPU_MARCH_BPU30G2"):
            self.assertEqual(_norm_chip(alias), "J6M", msg=alias)
        for alias in ("S6P", "starry-p", "NASH-STARRY-P", "NASH_STARRY_P", "B30GUA", "BPU_MARCH_BPU30GUA"):
            self.assertEqual(_norm_chip(alias), "S6P", msg=alias)
        for alias in ("J6P", "nash-p", "NASH_P", "B30P", "B30PA", "BPU_MARCH_BPU30P"):
            self.assertEqual(_norm_chip(alias), "J6P", msg=alias)
        for alias in ("J6E", "nash-e", "NASH_E", "B30G", "BPU_MARCH_BPU30G"):
            self.assertEqual(_norm_chip(alias), "J6E", msg=alias)

    def test_j6m_boards_and_strict_selection(self) -> None:
        by_ip = {p.ip: p for p in DEFAULT_BOARD_PROFILES}
        for ip, name, prio in (
            ("10.64.32.91", "j6m-32-91", 60),
            ("10.64.32.86", "j6m-32-86", 65),
            ("10.64.32.90", "j6m-32-90", 70),
        ):
            self.assertIn(ip, by_ip)
            prof = by_ip[ip]
            self.assertEqual(prof.chip, "J6M")
            self.assertEqual(prof.name, name)
            self.assertAlmostEqual(prof.ion_gb, 1.62)
            self.assertEqual(prof.nic_mbps, 1000)
            self.assertEqual(prof.remote_workdir, "/map/oe-skill-test")
            self.assertFalse(prof.shared)
            self.assertEqual(prof.priority, prio)

        with tempfile.TemporaryDirectory() as td:
            bf = BoardFabric(state_dir=td)
            p1 = bf.select_best_board(chip="J6M")
            self.assertEqual(p1.ip, "10.64.32.91")
            p2 = bf.select_best_board(chip="b30g2", exclude_ips=["10.64.32.91"])
            self.assertEqual(p2.ip, "10.64.32.86")
            p3 = bf.select_best_board(chip="nash-m", exclude_ips=["10.64.32.91", "10.64.32.86"])
            self.assertEqual(p3.ip, "10.64.32.90")
            with self.assertRaises(RuntimeError):
                bf.select_best_board(
                    chip="J6M",
                    exclude_ips=["10.64.32.91", "10.64.32.86", "10.64.32.90"],
                )
            # J6P and S6P unaffected
            self.assertEqual(bf.select_best_board(chip="S6P").ip, "10.103.122.120")
            self.assertEqual(bf.select_best_board(chip="J6P").chip, "J6P")


class TestPostFoldAndMarchMaps(unittest.TestCase):
    def test_internal_march_maps_and_no_l2m(self) -> None:
        expected = {
            "nash-p": "b30p",
            "nash_p": "b30p",
            "nash-m": "b30g2",
            "nash_m": "b30g2",
            "nash-e": "b30g",
            "nash_e": "b30g",
            "nash-starry-p": "b30gua",
            "nash_starry_p": "b30gua",
        }
        for k, v in expected.items():
            self.assertEqual(pf_drv.INTERNAL_MARCH_MAP[k], v)
            self.assertEqual(TB_MARCH_MAP[k], v)
            self.assertEqual(pf_drv.resolve_internal_mbpu(k), v)

        for m in ("nash-m", "nash_m", "b30g2", "nash-e", "b30g"):
            args_str = pf_drv.build_b30_opt_args_str({"march": m, "max_l2m_size": 12582912})
            self.assertIn("max-l2m-size=0", args_str)
            self.assertIn("search-l2m-size=false", args_str)
            args_none = pf_drv.build_b30_opt_args_str({"march": m, "max_l2m_size": None})
            self.assertIn("max-l2m-size=0", args_none)
            self.assertIn("search-l2m-size=false", args_none)

        # J6P/S6P unchanged
        j6p_args = pf_drv.build_b30_opt_args_str({"march": "nash-p", "max_l2m_size": 12582912})
        self.assertIn("max-l2m-size=12582912", j6p_args)
        s6p_args = pf_drv.build_b30_opt_args_str({"march": "nash-starry-p", "max_l2m_size": None})
        self.assertIn("max-l2m-size=max", s6p_args)
        self.assertIn("search-l2m-size=true", s6p_args)

        with tempfile.TemporaryDirectory() as td:
            lit = extract_minimal_lit_reproducer(
                out_mlir_path=os.path.join(td, "j6m.mlir"),
                gap_id="gap-j6m",
                target_pass="hbdk-fold-ddr-compose-subview",
                march="nash-m",
            )
            self.assertEqual(lit["mbpu"], "b30g2")
            lit_e = extract_minimal_lit_reproducer(
                out_mlir_path=os.path.join(td, "j6e.mlir"),
                gap_id="gap-j6e",
                target_pass="hbdk-fold-ddr-compose-subview",
                march="nash-e",
            )
            self.assertEqual(lit_e["mbpu"], "b30g")

    def test_pfir_l1m_geometry_and_guards(self) -> None:
        # Backward-compat J6P module constants
        self.assertEqual(pfir_u.L1M_SLICE_HEIGHT, 2048)
        self.assertEqual(pfir_u.L1M_TOTAL_BLOCKS, 65536)
        self.assertEqual(pfir_u.DEFAULT_MAX_LG_L1M_BYTES, int(6.5 * 1024 * 1024))

        g_m = pfir_u.get_l1m_geometry("nash-m")
        self.assertEqual(
            g_m,
            {
                "l1m_bytes": 6 * 1024 * 1024,
                "banks": 12,
                "slice_height": 4096,
                "total_blocks": 49152,
                "max_lg_l1m_bytes": int(4.8 * 1024 * 1024),
            },
        )
        g_p = pfir_u.get_l1m_geometry("j6p")
        self.assertEqual(g_p["l1m_bytes"], 8 * 1024 * 1024)
        self.assertEqual(g_p["banks"], 32)
        self.assertEqual(g_p["total_blocks"], 65536)

        spec_m = pfir_u.validate_pfir_spec({}, chip_or_march="b30g2")
        self.assertEqual(spec_m["max_lg_l1m_bytes"], int(4.8 * 1024 * 1024))
        with self.assertRaises(pfir_u.PfirGuardError):
            pfir_u.validate_pfir_spec({"max_lg_l1m_bytes": int(6.5 * 1024 * 1024)}, chip_or_march="j6m")

        # J6P still accepts 6.5 MiB
        spec_p = pfir_u.validate_pfir_spec({"max_lg_l1m_bytes": int(6.5 * 1024 * 1024)}, chip_or_march="j6p")
        self.assertEqual(spec_p["max_lg_l1m_bytes"], int(6.5 * 1024 * 1024))

        # Block range wraps at 49,152 on J6M vs 65,536 on J6P
        ranges_m = pfir_u.allocated_info_block_ranges([1, 0, 0, 0, 0, 49140, 20], chip_or_march="j6m")
        self.assertEqual(len(ranges_m), 2)
        self.assertEqual(ranges_m[0][1], 49152)


class TestSummarizeProfAndOpportunitiesJ6M(unittest.TestCase):
    def test_summarize_prof_j6m_three_aae_engines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dec_path = os.path.join(td, "r1.json")
            out_prof = os.path.join(td, "prof.txt")
            out_json = os.path.join(td, "prof_summary.json")
            doc = {
                "summary": {
                    "performance": {"latency (us)": 1000.0},
                    "DDR access data": {"DDR bytes per run": 100000, "DDR loaded bytes per run": 60000, "DDR stored bytes per run": 40000},
                },
                "details": [[
                    {"inst_type": "AAE0", "start_time (us)": 0.0, "working_time (us)": 100.0},
                    {"inst_type": "AAE1", "start_time (us)": 0.0, "working_time (us)": 100.0},
                    {"inst_type": "AAE2", "start_time (us)": 0.0, "working_time (us)": 100.0},
                    {"inst_type": "TAE", "start_time (us)": 0.0, "working_time (us)": 500.0},
                ]],
            }
            with open(dec_path, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)

            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "summarize_prof.py"),
                    "--decoded", dec_path,
                    "--defined-bytes", "100000",
                    "--chip", "J6M",
                    "--out-prof", out_prof,
                    "--out-json", out_json,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            summary = json.load(open(out_json, encoding="utf-8"))
            self.assertEqual(sorted(summary["core0"]["aae_sub_us"].keys()), ["AAE0", "AAE1", "AAE2"])
            self.assertEqual(summary["core0"]["aae_skew_ratio"], 1.0)

            # J6P still tracks AAE0..AAE5
            out_json_p = os.path.join(td, "prof_j6p.json")
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "summarize_prof.py"),
                    "--decoded", dec_path,
                    "--defined-bytes", "100000",
                    "--chip", "J6P",
                    "--out-prof", out_prof,
                    "--out-json", out_json_p,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            summary_p = json.load(open(out_json_p, encoding="utf-8"))
            self.assertEqual(sorted(summary_p["core0"]["aae_sub_us"].keys()), [f"AAE{i}" for i in range(6)])

    def test_summarize_opportunities_dynamic_l1m_and_aae(self) -> None:
        n_aae_m, cap_m, lw_m, avg_m = sopp._resolve_chip_limits(occ_doc={"summary": {"chip_key": "j6m"}})
        self.assertEqual((n_aae_m, cap_m, lw_m, avg_m), (3, 6.0, 4.12, 2.62))
        n_aae_p, cap_p, lw_p, avg_p = sopp._resolve_chip_limits(occ_doc={"summary": {"chip_key": "j6p"}})
        self.assertEqual((n_aae_p, cap_p, lw_p, avg_p), (6, 8.0, 5.5, 3.5))

        # Balanced AAE0..AAE2 on J6M -> no false AAE-skew
        dec_m = {
            "details": [[
                {"inst_type": "AAE0", "start_time (us)": 0.0, "working_time (us)": 600.0},
                {"inst_type": "AAE1", "start_time (us)": 0.0, "working_time (us)": 600.0},
                {"inst_type": "AAE2", "start_time (us)": 0.0, "working_time (us)": 600.0},
                {"inst_type": "TAE", "start_time (us)": 0.0, "working_time (us)": 700.0},
            ]]
        }
        prof_m = {
            "chip": "J6M",
            "span_us": 1000.0,
            "ddr_ratio": 1.0,
            "core0": {"span_us": 1000.0, "unit_pct": {"TAE": 70.0, "LDDR": 10.0, "STORE": 5.0}},
        }
        occ_m = {"summary": {"chip_key": "j6m", "l1m_cap_mb": 6.0, "l1m_peak_mb": 4.5, "l1m_avg_mb": 3.0}}
        opps_m = sopp.identify_opportunities(prof_m, occ_doc=occ_m, decoded_doc=dec_m)
        types_m = {o["type"] for o in opps_m}
        self.assertNotIn("AAE-skew", types_m)
        self.assertNotIn("memory-occupancy", types_m)

        # Peak 4.5 MiB is healthy on J6M (cap 6.0, low=4.12) but triggers low-L1M on J6P (cap 8.0, low=5.5)
        prof_p = {**prof_m, "chip": "J6P"}
        occ_p = {"summary": {"chip_key": "j6p", "l1m_cap_mb": 8.0, "l1m_peak_mb": 4.5, "l1m_avg_mb": 3.0}}
        opps_p = sopp.identify_opportunities(prof_p, occ_doc=occ_p)
        self.assertIn("memory-occupancy", {o["type"] for o in opps_p})


class TestInitWorkspaceAndV4CLICommands(unittest.TestCase):
    def test_init_workspace_j6m_defaults_validation_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runner = os.path.join(td, "runner")
            perf_dir = os.path.join(td, "perf")
            os.makedirs(runner)
            os.makedirs(os.path.join(perf_dir, "scripts"))
            open(os.path.join(perf_dir, "scripts", "board_bench.sh"), "w").close()

            ws = os.path.join(td, "ws_j6m")
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws,
                    "--name", "j6m-smoke",
                    "--board", "10.64.32.91",
                    "--chip", "J6M",
                    "--runner-dir", runner,
                    "--perf-skill-dir", perf_dir,
                    "--defined-bytes", "40000000",
                    "--total-macs", "1000000000",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            plan = json.load(open(os.path.join(ws, "plan.json"), encoding="utf-8"))
            floor = json.load(open(os.path.join(ws, "shared", "floor.json"), encoding="utf-8"))
            self.assertEqual(plan["cores"], [0])
            self.assertEqual(plan["baseline_l2m_mb"], 0.0)
            self.assertEqual(plan["num_cores"], 1)
            self.assertEqual(plan["l1m_per_core_mb"], 6.0)
            self.assertEqual(plan["aae_engines_per_core"], 3)
            self.assertEqual(plan["vae_engines_per_core"], 3)
            self.assertEqual(plan["ddr_qos_per_core_gbps"], 40.0)
            self.assertEqual(plan["cmn_bus_peak_gbps"], 52.8)
            self.assertAlmostEqual(plan["mem_floor_qos_us"], 1000.0)
            self.assertAlmostEqual(plan["mem_floor_cmn_us"], 40_000_000 / 52_800.0, places=3)
            self.assertEqual(floor["num_cores"], 1)
            self.assertAlmostEqual(floor["mem_floor_qos_us"], 1000.0)

            # Reject invalid core index 1 on 1-core J6M
            bad = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", os.path.join(td, "ws_bad"),
                    "--name", "j6m-bad",
                    "--board", "10.64.32.91",
                    "--chip", "J6M",
                    "--cores", "0,1",
                    "--runner-dir", runner,
                    "--perf-skill-dir", perf_dir,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("exceeds J6M physical core count", bad.stderr)

    def test_v4_cli_auto_march_from_chip(self) -> None:
        self.assertEqual(v4c._resolve_march_for_chip("J6M", None), "nash-m")
        self.assertEqual(v4c._resolve_march_for_chip("J6M", "nash-p"), "nash-m")
        self.assertEqual(v4c._resolve_march_for_chip("S6P", None), "nash-starry-p")
        self.assertEqual(v4c._resolve_march_for_chip("S6P", "nash-p"), "nash-starry-p")
        self.assertEqual(v4c._resolve_march_for_chip("J6P", None), "nash-p")

        ns = argparse.Namespace(
            bc=None, ref_hbm=None, bc_meta_json=None, ref_meta_json=None,
            locked_l2m_bytes=None, chip="J6M", march=None, board=None,
            allow_shared_board=False, kb=None, out_json=None,
        )
        with mock.patch("builtins.print") as mp:
            v4c.cmd_v4_onboard(ns)
        out = json.loads(mp.call_args[0][0])
        self.assertEqual(out["alignment"]["l2m_audit"]["status"], "LOCKED_HARDWARE_NO_L2M")
        self.assertEqual(out["alignment"]["l2m_audit"]["authorized_l2m_bytes"], 0)
        self.assertEqual(out["selected_board"]["chip"], "J6M")


class TestDriverDeepExploreBridgeAndPresets(unittest.TestCase):
    def test_no_l2m_search_on_j6m(self) -> None:
        steps = aud.generate_candidates_from_scan(
            scan_doc={"op_count": 2000, "candidates": []},
            base_compile_opts={},
            whole_chip_l2m_mb=0.0,
            allow_l2m_search=True,
            chip="J6M",
        )
        names = [s["name"] for s in steps]
        self.assertFalse(any("l2m_quota" in n for n in names), msg=str(names))
        for s in steps:
            env = (s.get("compile_opts_patch") or {}).get("explicit_env") or {}
            self.assertNotIn("HBDK_L2M_SMART_BUDGET", env)
            self.assertNotIn("DEV_B30_ATTN_OPROJ_SPLIT", env)

    def test_deep_explore_backends_and_runner_l2m_lock(self) -> None:
        boards = select_dedicated_boards(chip="B30GA", allow_shared_boards=False)
        self.assertEqual([b["ip"] for b in boards], ["10.64.32.91", "10.64.32.86", "10.64.32.90"])
        boards_g2 = select_dedicated_boards(chip="b30g2", allow_shared_boards=False)
        self.assertEqual(len(boards_g2), 3)

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "plan.json"), "w", encoding="utf-8") as fh:
                json.dump({"chip": "J6M", "whole_chip_l2m_mb": 0.0}, fh)
            runner = DeepExploreRunner(config=DeepExploreConfig(workspace=td, chip="j6m", core_num=1))
            try:
                sigs = runner._load_workspace_signals()
                self.assertEqual(sigs["baseline_l2m_mb"], 0.0)
            finally:
                runner.store.close()

    def test_bridge_l2m_lock_for_j6m(self) -> None:
        res = resolve_authorized_l2m_quota(chip="j6m")
        self.assertEqual(res["authorized_l2m_bytes"], 0)
        self.assertEqual(res["status"], "LOCKED_HARDWARE_NO_L2M")
        res_m = resolve_authorized_l2m_quota(march="nash-m")
        self.assertEqual(res_m["authorized_l2m_bytes"], 0)
        with self.assertRaises(ValueError):
            resolve_authorized_l2m_quota(explicit_max_l2m_bytes=4096, chip="b30g2")
        audit = audit_and_plan_io_alignment(bc_meta={}, ref_hbm_meta=None, march="b30g2")
        self.assertEqual(audit["l2m_audit"]["status"], "LOCKED_HARDWARE_NO_L2M")
        # J6P backward-compat
        res_p = resolve_authorized_l2m_quota()
        self.assertIsNone(res_p["authorized_l2m_bytes"])
        self.assertEqual(res_p["status"], "LOCKED_COMPILER_DEFAULT")

    def test_kb_aliases_presets_portal_and_report(self) -> None:
        self.assertEqual(l2a._canon_platform("j6m"), "j6m")
        self.assertEqual(l2a._canon_platform("b30g2"), "j6m")
        self.assertEqual(l2a._canon_platform("b30ga"), "j6m")
        self.assertEqual(l2a._canon_platform("b30gua"), "s6p")
        self.assertEqual(l2a._canon_platform("b30g"), "j6e")

        self.assertEqual(_canon_platform_list("b30g2"), ["j6m"])
        self.assertEqual(_canon_platform_list("b30gua"), ["s6p"])
        self.assertEqual(_canon_platform_list("b30g"), ["j6e"])

        self.assertEqual(cp.J6M_LG_MICROGRID, (24, 36, 48, 60))
        filtered = cp.filter_env_for_chip(
            {
                "DEV_B30_ATTN_OPROJ_SPLIT": "1",
                "HBDK_L2M_SMART_BUDGET": "1",
                "HBDK_GENERAL_SYNC_ELIDE": "1",
                "HBDK_POST_DP_LG_COALESCE": "1",
            },
            "b30ga",
        )
        self.assertNotIn("DEV_B30_ATTN_OPROJ_SPLIT", filtered)
        self.assertNotIn("HBDK_L2M_SMART_BUDGET", filtered)
        self.assertNotIn("HBDK_GENERAL_SYNC_ELIDE", filtered)
        self.assertEqual(filtered["DEV_ENABLE_L2M_WEIGHT"], "0")
        self.assertEqual(filtered["HBDK_POST_DP_LG_COALESCE"], "1")

        bundle_m = cp.build_compiler_preset_envs(signals={"core_num": 4, "baseline_l2m_mb": 12.0}, chip="J6M")
        self.assertEqual(bundle_m["b1"]["HBDK_POST_DP_LG_COALESCE_MAX_OPS"], "480")
        self.assertEqual(bundle_m["b1"]["HBDK_POST_DP_LG_COALESCE_MAX_TILES"], "12")
        self.assertEqual(bundle_m["selected_full"]["DEV_ENABLE_L2M_WEIGHT"], "0")
        self.assertNotIn("HBDK_GENERAL_SYNC_ELIDE", bundle_m["selected_full"])

        # J6P invariance
        bundle_p = cp.build_compiler_preset_envs(signals={"core_num": 1, "baseline_l2m_mb": 12.0})
        self.assertEqual(bundle_p["b1"]["HBDK_POST_DP_LG_COALESCE_MAX_OPS"], "800")
        self.assertEqual(bundle_p["b1"]["HBDK_POST_DP_LG_COALESCE_MAX_TILES"], "16")

        # Portal dropdown includes J6M
        portal_tpl = open(os.path.join(SCRIPTS_DIR, "kb_portal_template.py"), encoding="utf-8").read()
        self.assertIn('<option value="J6M|nash-m">J6M (nash-m)</option>', portal_tpl)
        self.assertTrue(kpt is not None)

        # Report port count is dynamic (not hardcoded 29/8)
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "shared", "workloads"))
            with open(os.path.join(td, "plan.json"), "w", encoding="utf-8") as fh:
                json.dump({"exp": "m", "chip": "J6M", "march_perf": "nash-m", "cores": [0]}, fh)
            html_generic = basr.build_summary_html(td)
            self.assertNotIn("29 入 / 8 出", html_generic)
            self.assertIn("同输入/输出端口签名", html_generic)
            with open(os.path.join(td, "shared", "workloads", "iface_spec.json"), "w", encoding="utf-8") as fh:
                json.dump({"inputs": [{} for _ in range(3)], "outputs": [{} for _ in range(2)]}, fh)
            html_dyn = basr.build_summary_html(td)
            self.assertIn("同 3 入 / 2 出端口签名", html_dyn)


if __name__ == "__main__":
    unittest.main()
