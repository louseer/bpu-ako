#!/usr/bin/env python3
"""Comprehensive regression & invariance tests for J6H (nash-h / b30h / B30PA) support in `bpu-ako-ab`."""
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

import compiler_presets as cp  # noqa: E402
import init_workspace as iw  # noqa: E402
import kb_portal_template as kpt  # noqa: E402
import l2_kb_advisor as l2a  # noqa: E402
import post_fold_driver as pf_drv  # noqa: E402
import v4_cli_commands as v4c  # noqa: E402
from deep_explore.backends import select_dedicated_boards  # noqa: E402
from fabric.board_fabric import DEFAULT_BOARD_PROFILES, BoardFabric, _norm_chip  # noqa: E402
from substrate.agentic_hbdk_bridge import (  # noqa: E402
    audit_and_plan_io_alignment,
    resolve_authorized_l2m_quota,
)
from substrate.kb_distiller import _canon_platform_list  # noqa: E402
from substrate.trackb_reproducer import (  # noqa: E402
    INTERNAL_MARCH_MAP as TB_MARCH_MAP,
    extract_minimal_lit_reproducer,
)


class TestBoardFabricJ6H(unittest.TestCase):
    def test_norm_chip_aliases(self) -> None:
        for alias in ("J6H", "j6h", "NASH-H", "nash_h", "B30H", "bpu_march_bpu30h"):
            self.assertEqual(_norm_chip(alias), "J6H", msg=alias)
        for alias in ("J6P", "nash-p", "NASH_P", "B30P", "B30PA", "BPU_MARCH_BPU30P"):
            self.assertEqual(_norm_chip(alias), "J6P", msg=alias)
        for alias in ("J6M", "nash-m", "NASH_M", "B30G2", "b30ga", "BPU_MARCH_BPU30G2"):
            self.assertEqual(_norm_chip(alias), "J6M", msg=alias)
        for alias in ("S6P", "starry-p", "NASH-STARRY-P", "NASH_STARRY_P", "B30GUA", "BPU_MARCH_BPU30GUA"):
            self.assertEqual(_norm_chip(alias), "S6P", msg=alias)
        for alias in ("J6E", "nash-e", "NASH_E", "B30G", "BPU_MARCH_BPU30G"):
            self.assertEqual(_norm_chip(alias), "J6E", msg=alias)

    def test_j6h_boards_and_strict_selection(self) -> None:
        by_ip = {p.ip: p for p in DEFAULT_BOARD_PROFILES}
        for ip, name, prio in (
            ("10.103.43.130", "j6h-43-130", 52),
            ("10.64.32.133", "j6h-32-133", 54),
            ("10.103.43.129", "j6h-43-129", 56),
        ):
            self.assertIn(ip, by_ip)
            prof = by_ip[ip]
            self.assertEqual(prof.chip, "J6H")
            self.assertEqual(prof.name, name)
            self.assertAlmostEqual(prof.ion_gb, 2.0)
            self.assertEqual(prof.nic_mbps, 1000)
            self.assertEqual(prof.remote_workdir, "/map/oe-skill-test")
            self.assertFalse(prof.shared)
            self.assertEqual(prof.priority, prio)

        with tempfile.TemporaryDirectory() as td:
            bf = BoardFabric(state_dir=td)
            p1 = bf.select_best_board(chip="J6H")
            self.assertEqual(p1.ip, "10.103.43.130")
            p2 = bf.select_best_board(chip="b30h", exclude_ips=["10.103.43.130"])
            self.assertEqual(p2.ip, "10.64.32.133")
            p3 = bf.select_best_board(chip="nash-h", exclude_ips=["10.103.43.130", "10.64.32.133"])
            self.assertEqual(p3.ip, "10.103.43.129")
            with self.assertRaises(RuntimeError):
                bf.select_best_board(
                    chip="J6H",
                    exclude_ips=["10.103.43.130", "10.64.32.133", "10.103.43.129"],
                )
            # J6P / J6M / S6P unaffected
            self.assertEqual(bf.select_best_board(chip="S6P").ip, "10.103.122.120")
            self.assertEqual(bf.select_best_board(chip="J6M").ip, "10.64.32.91")
            self.assertEqual(bf.select_best_board(chip="J6P").chip, "J6P")


class TestPostFoldAndMarchMapsJ6H(unittest.TestCase):
    def test_internal_march_maps_and_l2m_enabled(self) -> None:
        for k in ("nash-h", "nash_h"):
            self.assertEqual(pf_drv.INTERNAL_MARCH_MAP[k], "b30h")
            self.assertEqual(TB_MARCH_MAP[k], "b30h")
            self.assertEqual(pf_drv.resolve_internal_mbpu(k), "b30h")

        # J6H has 24 MiB L2M: explicit quota must pass through and None means full L2M search
        args_str = pf_drv.build_b30_opt_args_str({"march": "nash-h", "max_l2m_size": 12582912})
        self.assertIn("max-l2m-size=12582912", args_str)
        self.assertIn("search-l2m-size=false", args_str)
        args_none = pf_drv.build_b30_opt_args_str({"march": "nash-h", "max_l2m_size": None})
        self.assertIn("max-l2m-size=max", args_none)
        self.assertIn("search-l2m-size=true", args_none)

        # J6M remains no-L2M
        j6m_args = pf_drv.build_b30_opt_args_str({"march": "nash-m", "max_l2m_size": 12582912})
        self.assertIn("max-l2m-size=0", j6m_args)

        with tempfile.TemporaryDirectory() as td:
            lit = extract_minimal_lit_reproducer(
                out_mlir_path=os.path.join(td, "j6h.mlir"),
                gap_id="gap-j6h",
                target_pass="hbdk-fold-ddr-compose-subview",
                march="nash-h",
            )
            self.assertEqual(lit["mbpu"], "b30h")


class TestInitWorkspaceAndV4CLIJ6H(unittest.TestCase):
    def test_init_workspace_j6h_defaults_validation_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runner = os.path.join(td, "runner")
            perf_dir = os.path.join(td, "perf")
            os.makedirs(runner)
            os.makedirs(os.path.join(perf_dir, "scripts"))
            open(os.path.join(perf_dir, "scripts", "board_bench.sh"), "w").close()

            ws = os.path.join(td, "ws_j6h")
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws,
                    "--name", "j6h-smoke",
                    "--board", "10.103.43.130",
                    "--chip", "J6H",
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
            self.assertEqual(plan["chip"], "J6H")
            self.assertEqual(plan["march_perf"], "nash-h")
            self.assertEqual(plan["march_compile"], "nash_h")
            self.assertEqual(plan["cores"], [0, 1])
            self.assertNotIn("baseline_l2m_mb", plan)
            self.assertEqual(plan["num_cores"], 3)
            self.assertEqual(plan["l1m_per_core_mb"], 8.0)
            self.assertEqual(plan["aae_engines_per_core"], 6)
            self.assertEqual(plan["vae_engines_per_core"], 5)
            self.assertEqual(plan["ddr_qos_per_core_gbps"], 51.2)
            self.assertEqual(plan["cmn_bus_peak_gbps"], 204.0)
            self.assertEqual(plan["internal_march"], "b30h")
            self.assertEqual(plan["bpu_arch"], "B30PA")
            self.assertAlmostEqual(plan["int8_peak_tops_per_core"], 49.2, places=1)
            # 2 active cores: 40 MB / (51.2 GB/s * 2) = 390.625 us; CMN: 40 MB / 204 GB/s = 196.078 us
            self.assertAlmostEqual(plan["mem_floor_qos_us"], 390.625, places=3)
            self.assertAlmostEqual(plan["mem_floor_cmn_us"], 40_000_000 / 204_000.0, places=3)
            self.assertEqual(floor["num_cores"], 3)

            # All 3 physical J6H cores accepted
            ws3 = os.path.join(td, "ws_j6h_3cores")
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws3,
                    "--name", "j6h-3cores",
                    "--board", "10.64.32.133",
                    "--chip", "J6H",
                    "--cores", "0,1,2",
                    "--runner-dir", runner,
                    "--perf-skill-dir", perf_dir,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            plan3 = json.load(open(os.path.join(ws3, "plan.json"), encoding="utf-8"))
            self.assertEqual(plan3["cores"], [0, 1, 2])

            # Reject invalid core index 3 on 3-core J6H
            bad = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", os.path.join(td, "ws_bad"),
                    "--name", "j6h-bad",
                    "--board", "10.103.43.130",
                    "--chip", "J6H",
                    "--cores", "0,1,2,3",
                    "--runner-dir", runner,
                    "--perf-skill-dir", perf_dir,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("exceeds J6H physical core count", bad.stderr)

    def test_v4_cli_auto_march_from_chip(self) -> None:
        self.assertEqual(v4c._resolve_march_for_chip("J6H", None), "nash-h")
        self.assertEqual(v4c._resolve_march_for_chip("J6H", "nash-p"), "nash-h")
        self.assertEqual(v4c._resolve_march_for_chip("nash-h", None), "nash-h")
        self.assertEqual(v4c._resolve_march_for_chip("J6M", None), "nash-m")
        self.assertEqual(v4c._resolve_march_for_chip("J6P", None), "nash-p")

        ns = argparse.Namespace(
            bc=None, ref_hbm=None, bc_meta_json=None, ref_meta_json=None,
            locked_l2m_bytes=None, chip="J6H", march=None, board=None,
            allow_shared_board=False, kb=None, out_json=None,
        )
        with mock.patch("builtins.print") as mp:
            v4c.cmd_v4_onboard(ns)
        out = json.loads(mp.call_args[0][0])
        self.assertEqual(out["alignment"]["l2m_audit"]["status"], "LOCKED_COMPILER_DEFAULT")
        self.assertIsNone(out["alignment"]["l2m_audit"]["authorized_l2m_bytes"])
        self.assertEqual(out["selected_board"]["chip"], "J6H")
        self.assertEqual(out["selected_board"]["ip"], "10.103.43.130")


class TestDriverDeepExploreBridgeAndPresetsJ6H(unittest.TestCase):
    def test_deep_explore_dedicated_boards_and_l2m_enabled(self) -> None:
        for chip in ("j6h", "nash-h", "b30h", "BPU_MARCH_BPU30H"):
            boards = select_dedicated_boards(chip=chip, allow_shared_boards=False)
            self.assertEqual(
                [b["ip"] for b in boards],
                ["10.103.43.130", "10.64.32.133", "10.103.43.129"],
                msg=chip,
            )

    def test_bridge_l2m_default_lock_is_not_hardware_no_l2m(self) -> None:
        res = resolve_authorized_l2m_quota(chip="j6h")
        self.assertEqual(res["status"], "LOCKED_COMPILER_DEFAULT")
        self.assertIsNone(res["authorized_l2m_bytes"])
        res_m = resolve_authorized_l2m_quota(march="nash-h")
        self.assertEqual(res_m["status"], "LOCKED_COMPILER_DEFAULT")
        audit = audit_and_plan_io_alignment(bc_meta={}, ref_hbm_meta=None, march="nash-h")
        self.assertEqual(audit["l2m_audit"]["status"], "LOCKED_COMPILER_DEFAULT")
        # J6M still hardware no-L2M
        self.assertEqual(resolve_authorized_l2m_quota(chip="j6m")["status"], "LOCKED_HARDWARE_NO_L2M")

    def test_kb_aliases_presets_and_portal(self) -> None:
        for alias in ("j6h", "b30h", "nash-h", "nash_h", "bpu_march_bpu30h"):
            self.assertEqual(l2a._canon_platform(alias), "j6h", msg=alias)
        for alias in ("j6h", "nash-h", "nash_h", "b30h", "bpu_march_bpu30h"):
            self.assertEqual(_canon_platform_list(alias), ["j6h"], msg=alias)
        self.assertEqual(_canon_platform_list("b30pa"), ["j6p"])
        self.assertEqual(_canon_platform_list("b30g2"), ["j6m"])

        # J6H has L2M: preset filtering must not force J6M no-L2M knobs
        filtered = cp.filter_env_for_chip(
            {
                "DEV_B30_ATTN_OPROJ_SPLIT": "1",
                "HBDK_L2M_SMART_BUDGET": "1",
                "HBDK_POST_DP_LG_COALESCE": "1",
            },
            "nash-h",
        )
        self.assertEqual(filtered["DEV_B30_ATTN_OPROJ_SPLIT"], "1")
        self.assertEqual(filtered["HBDK_L2M_SMART_BUDGET"], "1")
        self.assertEqual(filtered["HBDK_POST_DP_LG_COALESCE"], "1")
        bundle = cp.build_compiler_preset_envs(
            signals={"core_num": 3, "baseline_l2m_mb": 12.0}, chip="J6H"
        )
        self.assertEqual(bundle["b1"]["HBDK_POST_DP_LG_COALESCE_MAX_OPS"], "800")
        self.assertEqual(bundle["b1"]["HBDK_POST_DP_LG_COALESCE_MAX_TILES"], "16")

        portal_tpl = open(os.path.join(SCRIPTS_DIR, "kb_portal_template.py"), encoding="utf-8").read()
        self.assertIn('<option value="J6H|nash-h">J6H (nash-h)</option>', portal_tpl)
        self.assertTrue(kpt is not None)

    def test_init_workspace_board_lookup_resolves_three_cores(self) -> None:
        info = iw.resolve_board_and_clock("10.103.43.130", "J6H")
        self.assertEqual(info["num_cores"], 3)
        self.assertEqual(info["internal_march"], "b30h")
        self.assertEqual(info["bpu_arch"], "B30PA")
        self.assertAlmostEqual(info["ddr_peak_gbps"], 204.0)


class TestJ6HKbInheritanceMatcherAndCliDefaults(unittest.TestCase):
    def test_l2_kb_j6h_inherits_j6p_cards_and_blocks_four_core_only(self) -> None:
        j6p_card = {"card_id": "c-j6p", "platforms": ["J6P"]}
        j6h_card = {"card_id": "c-j6h", "platforms": ["J6H"]}
        j6m_card = {"card_id": "c-j6m", "platforms": ["J6M"]}
        four_core_card = {"card_id": "c-4c", "platforms": ["J6P"], "four_core_only": True}

        # J6H inherits J6P (B30PA) cards & executable guardrails, keeps J6H cards, excludes J6M & four_core_only
        self.assertTrue(l2a._platform_ok(j6p_card, "J6H"))
        self.assertTrue(l2a._platform_ok(j6p_card, "nash-h"))
        self.assertTrue(l2a._platform_ok(j6p_card, "b30h"))
        self.assertTrue(l2a._platform_ok(j6h_card, "J6H"))
        self.assertFalse(l2a._platform_ok(j6m_card, "J6H"))
        self.assertFalse(l2a._platform_ok(four_core_card, "J6H"))
        # J6P does not inherit J6H-only cards and accepts four_core_only J6P cards
        self.assertTrue(l2a._platform_ok(four_core_card, "J6P"))
        self.assertFalse(l2a._platform_ok(j6h_card, "J6P"))

        # If local global KB exists, J6H query must receive B30PA positive cards, negative patterns & guard rules
        kb_idx, _ = l2a.load_l2_kb_index()
        if kb_idx and kb_idx.get("cards"):
            adv = l2a.advise_from_l2_kb(
                platform="J6H",
                bottlenecks=["AAE-skew", "TAE-idle", "memory-occupancy"],
                signals={"warp_count": 20, "warp_known": True, "baseline_l2m_mb": 12.0},
            )
            self.assertGreater(len(adv.get("positive_cards") or []), 0)
            self.assertGreater(len(adv.get("negative_patterns") or []), 0)
            self.assertGreater(len(adv.get("guard_rules") or []), 0)

    def test_recipe_matcher_j6h_aliases_and_b30pa_cross_bin_warm_start(self) -> None:
        import recipe_matcher as rm  # noqa: E402

        for alias in ("j6h", "J6H", "nash-h", "nash_h", "b30h", "BPU_MARCH_BPU30H"):
            self.assertEqual(rm._canon_march(alias), "nash-h", msg=alias)

        base_entry = {
            "model_id": "m_j6p",
            "tier": "e0",
            "backend": "qat_bc",
            "march": "nash-p",
            "acceptance_status": "ACCEPTED",
            "mock": False,
        }
        # B30PA sibling (nash-p <-> nash-h) passes hard filter; heterologous (nash-m / nash-starry-p) rejected
        ok_cross, _ = rm._passes_hard_filters(base_entry, march="nash-h", allow_e1=False, allow_mock=False)
        self.assertTrue(ok_cross)
        ok_alias, _ = rm._passes_hard_filters(
            {**base_entry, "march": "nash-h"}, march="b30h", allow_e1=False, allow_mock=False
        )
        self.assertTrue(ok_alias)
        ok_s6p, _ = rm._passes_hard_filters(
            {**base_entry, "march": "nash-starry-p"}, march="nash-h", allow_e1=False, allow_mock=False
        )
        self.assertFalse(ok_s6p)
        ok_j6m, _ = rm._passes_hard_filters(
            {**base_entry, "march": "nash-m"}, march="nash-h", allow_e1=False, allow_mock=False
        )
        self.assertFalse(ok_j6m)

        # Ranking strictly prefers exact march match over cross-bin transfer at equal tier/score
        ranked = rm._rank_candidates([
            {
                "model_id": "m_cross", "tier": "e0", "route": "WARM_START_AKO",
                "tier_rank": rm.TIER_RANK_ORDER["WARM_START_AKO"],
                "cross_bin_march_transfer": True, "toolchain_match": True,
                "score": 0.95, "gain_pct": -15.0, "speedup_pct": 15.0, "exported_at_utc": "2026-12-29",
            },
            {
                "model_id": "m_exact", "tier": "e0", "route": "WARM_START_AKO",
                "tier_rank": rm.TIER_RANK_ORDER["WARM_START_AKO"],
                "cross_bin_march_transfer": False, "toolchain_match": True,
                "score": 0.85, "gain_pct": -8.0, "speedup_pct": 8.0, "exported_at_utc": "2026-12-29",
            },
        ])
        self.assertEqual([c["model_id"] for c in ranked], ["m_exact", "m_cross"])

        # End-to-end match_bc_against_kb: identical BC SHA across B30PA bins (nash-p -> b30h)
        # MUST downgrade STRICT_REPRO -> WARM_START_AKO so J6P HBM SHA is never reused on J6H.
        with tempfile.TemporaryDirectory() as td:
            bc_p = os.path.join(td, "sample.bc")
            with open(bc_p, "wb") as fh:
                fh.write(b"fake-bc-bytes-j6h")
            bc_sha = rm._sha256_file(bc_p)
            kb_dir = os.path.join(td, "kb")
            os.makedirs(kb_dir)
            fake_fp = {"topology_sha256": "topo123", "op_count": 10}
            fake_sig = {
                "topology_sha256": "topo123",
                "norm_mod_prefixes": ["backbone.stage0"],
                "op_3gram_top": {"hbir.conv>hbir.add>hbir.relu": 5},
                "io_quant": {"in": ["si8"], "out": ["f32"]},
            }
            with open(os.path.join(kb_dir, "index.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "recipes": [
                            {
                                **base_entry,
                                "input_bc_sha256": bc_sha,
                                "topology_sha256": "topo123",
                                "signature": fake_sig,
                                "gain_pct": -10.5,
                            }
                        ]
                    },
                    fh,
                )
            with mock.patch.object(
                rm.tfp,
                "extract_bc_profile",
                return_value={"fingerprint": fake_fp, "signature": fake_sig, "raw_mods": ["backbone.stage0"]},
            ):
                res = rm.match_bc_against_kb(bc_p, kb_path=kb_dir, march="b30h")
            self.assertEqual(res["march"], "nash-h")
            self.assertEqual(res["decision"], "WARM_START_AKO")
            self.assertTrue(res["best_match"]["cross_bin_march_transfer"])

    def test_internal_march_maps_cover_chip_and_hbm_aliases(self) -> None:
        for k in ("j6h", "b30h", "bpu_march_bpu30h", "nash-h", "nash_h"):
            self.assertEqual(pf_drv.INTERNAL_MARCH_MAP[k], "b30h", msg=k)
            self.assertEqual(TB_MARCH_MAP[k], "b30h", msg=k)
            self.assertEqual(pf_drv.resolve_internal_mbpu(k), "b30h", msg=k)

    def test_v4_explore_and_advise_kb_inherit_j6h_from_workspace_plan(self) -> None:
        import ako_unified_driver as aud  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "plan.json"), "w", encoding="utf-8") as fh:
                json.dump({"chip": "J6H", "march_perf": "nash-h", "cores": [0, 1]}, fh)

            # 1) `ako explore` without `--chip` must inherit J6H from plan.json
            captured_cfg = {}

            class _FakeRunner:
                def __init__(self, config):
                    captured_cfg["chip"] = config.chip
                    captured_cfg["core_num"] = config.core_num

                def run(self):
                    return {"db_path": os.path.join(td, "fake.db")}

            ns_exp = argparse.Namespace(
                workspace=td, compile_fabric="local", budget_hours=0.1, max_trials=1,
                target_mac_pct=50.0, plateau_waves=1, chip=None, allow_shared_boards=False,
                enable_e1_stage=False, enable_post_fold=False, jobs=4,
                out_html=os.path.join(td, "dash.html"), oe_bucket_dir=None, out_json=None,
            )
            with mock.patch("deep_explore.runner.DeepExploreRunner", _FakeRunner), \
                 mock.patch("build_deep_explore_report.generate_deep_explore_html"), \
                 mock.patch("builtins.print"):
                v4c.cmd_v4_explore(ns_exp)
            self.assertEqual(captured_cfg["chip"], "J6H")
            self.assertEqual(captured_cfg["core_num"], 2)

            # 2) `advise-kb` without `--platform` must inherit J6H from plan.json
            adv_calls = {}

            def _fake_advise(**kwargs):
                adv_calls.update(kwargs)
                return {"positive_cards": [], "negative_cards": [], "guard_rules": []}

            ns_adv = argparse.Namespace(
                workspace=td, kb=None, model="test_j6h", family=None, platform=None,
                bottlenecks="TAE-idle", warp_count=None, l2m_mb=None, top_k=5, out_json=None,
            )
            with mock.patch.object(aud._l2_advisor, "advise_from_l2_kb", side_effect=_fake_advise), \
                 mock.patch("builtins.print"):
                aud.cmd_advise_kb(ns_adv)
            self.assertEqual(adv_calls["platform"], "J6H")


if __name__ == "__main__":
    unittest.main()
