#!/usr/bin/env python3
"""Comprehensive Unit & Integration Tests for AKO v4.0 Unified Architecture (`agentic HBDK` + `ako.fabric`).

Verifies:
  1. Hard Scope Invariants:
     - Multi-core schemes (`core_num` mutations, `DEV_SPLITINFO_PATH`, SCG sync envs, `schedule-soc`)
       are strictly excluded and blocked.
     - L2M compile parameters (`max_l2m_size`, `max_l2m_mb`, `l2m_size`) are strictly locked to
       baseline contract and rejected from search space & warm-start patches.
  2. `substrate/agentic_hbdk_bridge.py`:
     - Fail-closed L2M authorization (never inferring ceiling from `modelMemoryRequirement.l2Memory`,
       never coercing `None -> 0`).
     - Static IO / NV12 `image_preprocess(SKIP, divisor=1, mean=128, std=128)` / missing output FQ plan.
     - 3-ledger (`DDR`/`L2M`/`Off-L1`) classification (`traffic_elimination` vs `tier_migration` vs
       `schedule_compaction`) + HPM `>1 us` `prev_unit -> next_unit` transition bubble matrix.
  3. `substrate/kb_distiller.py` & `trackb_reproducer.py`:
     - All 5 failure/negative classes (`COMPILE_FAILED` C++ `file:line` -> `repair_rules`,
       `EVAL_FAILED` BPU 557 `HARD_BLOCK`, `E0 diff_bytes > 0`, relative regression, LOO ablation)
       distilled into YAML with typed `guard_rule` + `index.json` merge.
     - Live-style C++ anchor verification, weight-splatted minimal `lit` `.mlir` extraction, and
       non-b35ba dual-wheel regression plan.
  4. `fabric/state_store.py`, `compile_fabric.py`, `board_fabric.py` & `checkpoint_store.py`:
     - Dual-mode (`sqlite_wal` + `flock_ndjson` with `ledger.ndjson`) concurrent updates.
     - `36C/55C` dual-queue (`elastic`+`project`) packing, VictoriaMetrics zero-false-positive zombie
       classification, cold local full-graph guard, and `/tmp/job.tar.gz.enc*` cleanup.
     - 100Mbps `.32.115` demotion on large HBMs, `.6.101` `/userdata/oe-skill-test` enforcement,
       BPU 557 circuit-breaker quarantine + mandatory `baseline/champion` re-anchoring failover.
  5. Phase 0–2 Core Fixes (`l2_kb_advisor`, `recipe_matcher`, `export_recipes`, `repro_runner`, `kb_config`, `v4_cli_commands`):
     - `DEV_B30_SET_ARBITRATION_PRIORITY=1` no longer false-positively flagged by prose regex.
     - `experimental` / `near_exact` cards excluded from `E0`.
     - Cross-family `bottleneck_profile` warm-start & `explicit_env` carry-over in `load_and_prune_seed_recipe`.
     - `/tmp` test firewall across PyTorch & QAT backends, inverted `e1 >= e0` auto-`superseded`,
       `frozen_hbdk_opt` dual-engine dry-run replay, and `kb_portal_r*.html` exclusion.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(TESTS_DIR)
SCRIPTS_DIR = os.path.join(SKILL_DIR, "scripts")
HWPERF_SCRIPTS = os.path.join(os.path.dirname(SKILL_DIR), "bpu-hwperf-analyzer", "scripts")
for _p in (SCRIPTS_DIR, HWPERF_SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import board_lock  # noqa: E402
import export_recipes as exp_rec  # noqa: E402
import kb_config  # noqa: E402
import l2_kb_advisor as l2_adv  # noqa: E402
import recipe_matcher as rm  # noqa: E402
import repro_runner  # noqa: E402
import topology_fingerprint as tfp  # noqa: E402
import v4_cli_commands as v4_cli  # noqa: E402
from deep_explore.backends import _parse_static_l1_metrics  # noqa: E402
from deep_explore.checkpoint_store import CheckpointStore, TrialSpec  # noqa: E402
from fabric.board_fabric import BoardFabric, is_fatal_board_hang_error, patch_agentic_hbdk_board_lease  # noqa: E402
from fabric.compile_fabric import (  # noqa: E402
    CompileFabric,
    CompileJobResult,
    CompileJobSpec,
    classify_aidi_job_zombie,
    cleanup_aidi_temp_archives,
    plan_aidi_dual_queue_wave,
)
from fabric.state_store import DualModeStateStore  # noqa: E402
from substrate.agentic_hbdk_bridge import (  # noqa: E402
    analyze_hpm_transition_bubbles,
    analyze_whitebox_diagnostics,
    audit_and_plan_io_alignment,
    classify_memory_ledger_delta,
    enforce_locked_compile_contract,
    parse_perf_three_ledger,
    probe_compiler_capabilities,
    resolve_authorized_l2m_quota,
)
from substrate.kb_distiller import distill_trials_to_staging, merge_distilled_cards_into_kb_index  # noqa: E402
from substrate.trackb_reproducer import (  # noqa: E402
    build_release_wheel_regression_plan,
    extract_minimal_lit_reproducer,
    verify_hbdk_cpp_anchors,
)


class TestSubstrateBridgeAndScopeLocks(unittest.TestCase):
    def test_l2m_quota_fail_closed_never_coerces_null_or_alloc(self) -> None:
        res_alloc = resolve_authorized_l2m_quota(
            ref_hbm_meta={"modelMemoryRequirement": {"l2Memory": 8388608}},
        )
        self.assertIsNone(res_alloc["authorized_l2m_bytes"])
        self.assertEqual(res_alloc["observed_l2m_allocation_only"], 8388608)
        self.assertFalse(res_alloc["searchable"])

        res_explicit = resolve_authorized_l2m_quota(explicit_max_l2m_bytes=0)
        self.assertEqual(res_explicit["authorized_l2m_bytes"], 0)
        self.assertEqual(res_explicit["status"], "LOCKED_TO_CONTRACT")
        with self.assertRaises(ValueError):
            resolve_authorized_l2m_quota(explicit_max_l2m_bytes=-1)

    def test_enforce_locked_compile_contract_blocks_l2m_and_multicore(self) -> None:
        base_opts = {"max_l2m_size": 0, "balance": 100, "explicit_env": {}}
        cand_opts = {
            "max_l2m_size": 8388608,
            "core_num": 2,
            "balance": 90,
            "explicit_env": {
                "DEV_SPLITINFO_PATH": "/tmp/split.json",
                "HBDK_POST_SCG_SYNC_ELIDE": "1",
                "HBDK_MAX_L2M_SIZE": "4194304",
                "DEV_B30_SET_ARBITRATION_PRIORITY": "1",
            },
        }
        cleaned, viols = enforce_locked_compile_contract(cand_opts, base_opts)
        self.assertGreaterEqual(len(viols), 4)
        self.assertEqual(cleaned["max_l2m_size"], 0)
        self.assertNotIn("core_num", cleaned)
        self.assertEqual(cleaned["explicit_env"], {"DEV_B30_SET_ARBITRATION_PRIORITY": "1"})

    def test_io_alignment_plans_nv12_skip_and_output_fq(self) -> None:
        bc_meta = {
            "inputs": [{"name": "img", "semantic": "ddr", "has_image_preprocess": False}],
            "outputs": [{"name": "det_out", "dtype": "fp16"}],
        }
        ref_meta = {
            "compile_args": {"max_l2m_size": 0},
            "inputs": [{"name": "img", "semantic": "pyramid_nv12", "mean_128": True}],
            "outputs": [{"name": "det_out", "dtype": "int8", "scale": 0.125, "layout": "NHWC"}],
        }
        rep = audit_and_plan_io_alignment(bc_meta=bc_meta, ref_hbm_meta=ref_meta)
        self.assertEqual(rep["status"], "NEEDS_AUTO_REPAIR")
        self.assertTrue(rep["auto_repair_spec"]["needed"])
        ops = {a["op"]: a for a in rep["auto_repair_spec"]["actions"]}
        self.assertEqual(ops["insert_nv12_convert_and_preprocess"]["image_preprocess"]["mode"], "SKIP")
        self.assertEqual(ops["insert_nv12_convert_and_preprocess"]["image_preprocess"]["mean"], [128, 128, 128])
        self.assertEqual(ops["attach_output_fake_quant_contract"]["target_dtype"], "int8")

    def test_three_ledger_distinguishes_tier_migration_from_traffic_elim(self) -> None:
        base = parse_perf_three_ledger({"summary": {"total_cycles": 100000, "ddr_bytes": 10000, "l2m_bytes": 2000}})
        tier_mig = parse_perf_three_ledger({"summary": {"total_cycles": 95000, "ddr_bytes": 6000, "l2m_bytes": 6000}})
        real_elim = parse_perf_three_ledger({"summary": {"total_cycles": 90000, "ddr_bytes": 6000, "l2m_bytes": 2000}})
        sched_comp = parse_perf_three_ledger({"summary": {"total_cycles": 88000, "ddr_bytes": 10000, "l2m_bytes": 2000}})

        self.assertEqual(classify_memory_ledger_delta(base, tier_mig)["classification"], "tier_migration")
        self.assertEqual(classify_memory_ledger_delta(base, real_elim)["classification"], "traffic_elimination")
        self.assertEqual(classify_memory_ledger_delta(base, sched_comp)["classification"], "schedule_compaction")

    def test_hpm_transition_bubbles_and_whitebox_metrics(self) -> None:
        events = [
            {"unit": "TRANS", "start_us": 0.0, "end_us": 10.0},
            {"unit": "TAE", "start_us": 5.0, "end_us": 12.0},
            {"unit": "LOAD", "start_us": 15.5, "end_us": 20.0},
            {"unit": "VPU", "start_us": 20.4, "end_us": 25.0},  # 0.4 us < 1.0 us ignored
            {"unit": "LOAD", "start_us": 28.0, "end_us": 30.0},
        ]
        bub = analyze_hpm_transition_bubbles(events)
        self.assertEqual(bub["bubble_count"], 2)
        self.assertAlmostEqual(bub["by_transition"]["TAE->LOAD"], 3.5)
        self.assertAlmostEqual(bub["by_transition"]["VPU->LOAD"], 3.0)

        with tempfile.TemporaryDirectory() as td:
            p_json = os.path.join(td, "tmp_7_perf.json")
            with open(p_json, "w", encoding="utf-8") as fh:
                json.dump({"summary": {"total_cycles": 450000, "ddr_bytes": 1200000, "l2m_bytes": 300000}}, fh)
            # Also write a fake 50MB model.hbm to prove _parse_static_l1_metrics uses perf.json, NOT file size!
            with open(os.path.join(td, "model.hbm"), "wb") as fh:
                fh.write(b"x" * 4096)
            m = _parse_static_l1_metrics(td)
            self.assertEqual(m["tmp7_cycles"], 450000.0)
            self.assertEqual(m["off_l1_bytes"], 1500000)

            wb = analyze_whitebox_diagnostics(perf_json_path=p_json, hpm_events=events, freq_ghz=1.5)
            self.assertTrue(wb["static_l1_metrics"]["counters_measured"])
            self.assertGreater(wb["static_l1_metrics"]["critical_bubble_cycles"], 0.0)

    def test_probe_compiler_capabilities_excludes_multicore(self) -> None:
        caps = probe_compiler_capabilities()
        self.assertEqual(caps["search_space_exclusions"]["multicore_schemes"], "excluded")
        self.assertEqual(caps["search_space_exclusions"]["l2m_compile_params"], "locked_to_baseline")


class TestDistillerAndTrackB(unittest.TestCase):
    def test_distill_five_failure_classes_and_merge_index(self) -> None:
        trials = [
            {"trial_id": "BASE", "status": "DONE", "tier": "E0", "board_median_us": 10000.0, "board_noise_us": 20.0, "compile_opts": {"explicit_env": {}}},
            {
                "trial_id": "T_CRASH",
                "status": "COMPILE_FAILED",
                "tier": "E0",
                "parent_trial_id": "BASE",
                "compile_opts": {"explicit_env": {"HBDK_BAD_KNOB": "1"}},
                "error_msg": "Assertion failed at CodegenChoice.cpp:241: BadLayout in tile",
            },
            {
                "trial_id": "T_HANG",
                "status": "EVAL_FAILED",
                "tier": "E0",
                "parent_trial_id": "BASE",
                "compile_opts": {"explicit_env": {"DEV_B30_HANG_KNOB": "1"}},
                "error_msg": "BPU 557 CMD_SYNC SMMU hang",
            },
            {
                "trial_id": "T_DIFF",
                "status": "DONE",
                "tier": "E0",
                "parent_trial_id": "BASE",
                "board_median_us": 9500.0,
                "diff_bytes": 128,
                "min_cos": 0.9999,
                "compile_opts": {"explicit_env": {"HBDK_NON_EXACT": "1"}},
            },
            {
                "trial_id": "T_REG",
                "status": "DONE",
                "tier": "E0",
                "parent_trial_id": "BASE",
                "board_median_us": 10800.0,
                "diff_bytes": 0,
                "min_cos": 1.0,
                "compile_opts": {"explicit_env": {"HBDK_SLOW_KNOB": "1", "HBDK_SLOW_PAIR": "1"}},
            },
        ]
        ablations = [{"knob_name": "HBDK_USELESS_KNOB", "delta_us": -2.0, "decision": "DROP"}]
        with tempfile.TemporaryDirectory() as td:
            rep = distill_trials_to_staging(
                trials=trials,
                ablations=ablations,
                staging_root=os.path.join(td, "staging"),
                model_name="bev_det",
                family="bev_warp",
                chip="s6p",
            )
            self.assertEqual(rep["repair_rules_written"], 1)
            self.assertEqual(rep["negative_cards_written"], 5)
            idx_p = os.path.join(td, "knowledge_cards", "index.json")
            added, total = merge_distilled_cards_into_kb_index(idx_p, rep)
            self.assertEqual(added, 6)
            self.assertEqual(total, 6)
            # Re-merging increments occurrences rather than duplicating
            added2, total2 = merge_distilled_cards_into_kb_index(idx_p, rep)
            self.assertEqual(added2, 0)
            self.assertEqual(total2, 6)

    def test_trackb_anchor_verify_and_lit_reproducer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cpp_file = os.path.join(td, "hbdk/lib/Transforms/HbdkFoldDdrComposeSubviewPass.cpp")
            os.makedirs(os.path.dirname(cpp_file), exist_ok=True)
            with open(cpp_file, "w", encoding="utf-8") as fh:
                fh.write("\n".join(f"// line {i}" for i in range(1, 400)))
            chk_ok = verify_hbdk_cpp_anchors(td, ["hbdk/lib/Transforms/HbdkFoldDdrComposeSubviewPass.cpp:127-364"])
            self.assertTrue(chk_ok["all_valid"])
            chk_bad = verify_hbdk_cpp_anchors(td, ["hbdk/lib/Missing.cpp:10"])
            self.assertFalse(chk_bad["all_valid"])

            lit_out = os.path.join(td, "repro.mlir")
            raw_mlir = (
                "module {\n"
                "  func.func @sub(%x: tensor<4xsi8>) -> tensor<4xsi8> {\n"
                "    %c = arith.constant dense<[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]> : tensor<14xsi8>\n"
                "    return %x : tensor<4xsi8>\n"
                "  }\n"
                "}"
            )
            lit = extract_minimal_lit_reproducer(
                out_mlir_path=lit_out,
                gap_id="gap-test",
                target_pass="hbdk-fold-ddr-compose-subview",
                march="nash-starry-p",
                source_mlir_text=raw_mlir,
            )
            self.assertEqual(lit["mbpu"], "b30gua")
            txt = open(lit_out, encoding="utf-8").read()
            self.assertIn("// RUN: hbdk-opt %s --hbdk-fold-ddr-compose-subview | FileCheck %s", txt)
            self.assertIn("dense<1>", txt)

            plan = build_release_wheel_regression_plan(gap_id="gap-test", model_name="m1")
            self.assertEqual(len(plan["steps"]), 4)
            self.assertIn("build-wheel-hbdk4-compiler", plan["steps"][1]["command"])
            self.assertNotIn("b35ba", plan["steps"][1]["command"])


class TestFabricLayer(unittest.TestCase):
    def test_dual_mode_state_store_sqlite_and_flock_ndjson(self) -> None:
        for force_flock in (False, True):
            with tempfile.TemporaryDirectory() as td:
                st = DualModeStateStore(td, force_flock_mode=force_flock)
                st.put("ns1", "k1", {"v": 1})
                updated = st.update_atomic("ns1", "k1", lambda cur: {"v": int((cur or {}).get("v", 0)) + 5})
                self.assertEqual(updated["v"], 6)
                self.assertEqual(st.get("ns1", "k1"), {"v": 6})
                self.assertEqual(list(st.list_namespace("ns1").keys()), ["k1"])
                self.assertGreaterEqual(len(st.read_ledger_events()), 2)

    def test_checkpoint_store_flock_ndjson_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_p = os.path.join(td, "deep.sqlite")
            with CheckpointStore(db_p, force_json_fallback=True) as cs:
                self.assertEqual(cs.journal_mode(), "flock-ndjson-wal")
                cs.set_state("champion_trial_id", "BASE")
                sp = TrialSpec("BASE", "S0", "base", "E0", "ROOT", {}, {}, {"balance": 100})
                cs.upsert_trial(sp, status="COMPILING")
                rec_ids = cs.recover_interrupted_trials()
                self.assertEqual(rec_ids, ["BASE"])
                self.assertEqual(cs.get_trial("BASE")["status"], "PENDING")  # type: ignore[index]
                self.assertTrue(os.path.isfile(db_p + ".ledger.ndjson"))

    def test_compile_fabric_packing_zombie_and_contract_lock(self) -> None:
        specs = [
            CompileJobSpec(f"J{i}", "/tmp/in.bc", f"/tmp/o{i}", "nash-p", {"balance": 100}, heavy_graph=(i < 3))
            for i in range(8)
        ]
        plan = plan_aidi_dual_queue_wave(specs, elastic_free_cores=180, project_free_cores=180)
        self.assertEqual(len(plan), 8)
        c55 = sum(1 for p in plan if p["cpu_cores"] == 55)
        c36 = sum(1 for p in plan if p["cpu_cores"] == 36)
        self.assertLessEqual(c55, 2)  # <= 25%
        self.assertGreaterEqual(c36, 6)  # >= 75%

        # Active C++ pass with silent stdout MUST NOT be killed as zombie
        z_active = classify_aidi_job_zombie(runtime_sec=2400, vm_cpu_util_pct=92.5, log_silent_sec=1800)
        self.assertFalse(z_active["is_true_zombie"])
        z_dead = classify_aidi_job_zombie(runtime_sec=1200, vm_cpu_util_pct=0.1, log_silent_sec=1200)
        self.assertTrue(z_dead["is_true_zombie"])

        with tempfile.TemporaryDirectory() as td:
            stale_enc = os.path.join(td, "job.tar.gz.enc.123")
            with open(stale_enc, "wb") as fh:
                fh.write(b"temp")
            old_t = time.time() - 600
            os.utime(stale_enc, (old_t, old_t))
            self.assertEqual(cleanup_aidi_temp_archives(td, min_age_sec=300), 1)

            fab = CompileFabric(
                mode="aidi",
                state_dir=os.path.join(td, "fstate"),
                runner_hook=lambda sp, meta: CompileJobResult(
                    job_id=sp.job_id, executor="aidi", ok=True, queue_name=str(meta["queue_pool"]), allocated_cores=int(meta["cpu_cores"])
                ),
            )
            bad_l2m = CompileJobSpec(
                "BAD_L2M",
                "/tmp/a.bc",
                os.path.join(td, "out1"),
                "nash-p",
                {"max_l2m_size": 4194304},
                baseline_contract_opts={"max_l2m_size": 0},
            )
            good_sp = CompileJobSpec(
                "GOOD_1",
                "/tmp/a.bc",
                os.path.join(td, "out2"),
                "nash-p",
                {"max_l2m_size": 0, "balance": 90},
                baseline_contract_opts={"max_l2m_size": 0},
            )
            results = fab.submit_batch([bad_l2m, good_sp])
            self.assertFalse(results[0].ok)
            self.assertIn("locked_contract_key_modified:max_l2m_size", results[0].error_msg)
            self.assertTrue(results[1].ok)

    def test_board_fabric_profile_ranking_and_reanchor_failover(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bf = BoardFabric(state_dir=td)
            # Large 350 MiB HBM should avoid 100 Mbps .32.115 and pick a 1000 Mbps tier-1 J6P board
            picked = bf.select_best_board(chip="J6P", hbm_size_bytes=350 * 1024 * 1024)
            self.assertEqual(picked.nic_mbps, 1000)
            self.assertFalse(picked.shared)
            self.assertEqual(bf.get_profile("10.68.6.101").remote_workdir, "/userdata/oe-skill-test/ako_bench")
            self.assertEqual(board_lock.resolve_remote_root("10.64.32.237", "/map/foo"), "/tmp")

            # Simulate BPU 557 hang on primary board -> quarantine -> re-anchor baseline+champion on backup -> eval
            call_order: list[str] = []

            def _eval(ip: str) -> dict:
                call_order.append(f"eval:{ip}")
                if ip == "10.64.61.147":
                    return {"ok": False, "error_msg": "BPU error 557 CMD_SYNC timeout"}
                return {"ok": True, "median_us": 8120.0}

            def _reanchor(ip: str) -> dict:
                call_order.append(f"reanchor:{ip}")
                return {"ok": True, "baseline_us": 8500.0, "champion_us": 8250.0}

            self.assertTrue(is_fatal_board_hang_error("BPU 557 hang"))
            outcome = bf.execute_with_failover_reanchor(
                active_board_ip="10.64.61.147",
                chip="J6P",
                hbm_size_bytes=300 * 1024 * 1024,
                eval_fn=_eval,
                reanchor_fn=_reanchor,
            )
            self.assertTrue(outcome["ok"])
            self.assertTrue(outcome["failover_occurred"])
            self.assertTrue(bf.is_quarantined("10.64.61.147"))
            # Re-anchor MUST precede retry eval on backup board!
            self.assertEqual(call_order[0], "eval:10.64.61.147")
            self.assertTrue(call_order[1].startswith("reanchor:"))
            self.assertTrue(call_order[2].startswith("eval:"))
            _ = patch_agentic_hbdk_board_lease(offline_lock_only=True)


class TestPhase0To2FixesAndUnifiedCLI(unittest.TestCase):
    def test_l2_advisor_no_false_positive_and_blocks_l2m_multicore_steps(self) -> None:
        fake_kb = {
            "cards": [
                {
                    "id": "neg-prose-safe",
                    "kind": "negative_patterns",
                    "platforms": ["j6p"],
                    "guard_recommendation": (
                        "Never set custom HBDK_DEV_B30_LOAD_BURST_LEN=16 when DEV_B30_SET_ARBITRATION_PRIORITY=1 is active."
                    ),
                },
                {
                    "id": "neg-typed-block",
                    "kind": "negative_patterns",
                    "platforms": ["j6p"],
                    "guard_rule": {
                        "rule_id": "guard_typed_bad_knob",
                        "severity": "HARD_BLOCK",
                        "kind": "env_forbidden",
                        "env_key": "HBDK_PROVEN_CRASH_KNOB",
                        "bad_values": ["1"],
                        "message": "Proven crash knob",
                    },
                },
                {
                    "id": "cand-exp-e1",
                    "kind": "candidate_cards",
                    "promotion_status": "experimental",
                    "numerical_tier": "near_exact",
                    "platforms": ["j6p"],
                    "families": ["bev_warp"],
                },
            ],
            "families": {"bev_warp": {}},
            "models": {},
        }
        self.assertFalse(l2_adv.is_card_eligible_for_tier(fake_kb["cards"][2], tier="E0"))
        self.assertTrue(l2_adv.is_card_eligible_for_tier(fake_kb["cards"][2], tier="E1"))

        rules = l2_adv.extract_guard_rules(fake_kb, platform="J6P")
        guarded_keys = {r.get("env_key") for r in rules}
        self.assertNotIn("DEV_B30_SET_ARBITRATION_PRIORITY", guarded_keys)
        self.assertIn("HBDK_PROVEN_CRASH_KNOB", guarded_keys)

        steps = [
            {"name": "ok_arb", "tier": "E0", "compile_opts_patch": {"explicit_env": {"DEV_B30_SET_ARBITRATION_PRIORITY": "1"}}},
            {"name": "bad_l2m_search", "tier": "E0", "compile_opts_patch": {"max_l2m_size": 8388608}},
            {"name": "bad_mc_search", "tier": "E0", "compile_opts_patch": {"explicit_env": {"DEV_SPLITINFO_PATH": "/tmp/s.json"}}},
            {"name": "bad_typed", "tier": "E0", "compile_opts_patch": {"explicit_env": {"HBDK_PROVEN_CRASH_KNOB": "1"}}},
        ]
        kept, blocked = l2_adv.filter_steps_with_l2_guards(steps, {"guard_rules": rules, "positive_cards": []})
        self.assertEqual([s["name"] for s in kept], ["ok_arb"])
        self.assertEqual(len(blocked), 3)

    def test_cross_family_bottleneck_matching_and_explicit_env_seed_carryover(self) -> None:
        ops_ir = [
            {"name": "hbir.conv2d", "operands": ["arg:0"], "result_types": ["tensor<1x16x32x32xf16>"], "mod": "netA.block1.conv", "attrs": {"kernel": "[1, 1]"}},
            {"name": "qnt.const_fake_quant", "operands": ["op:0:0"], "result_types": ["tensor<1x16x32x32xsi16>"], "mod": "netA.block1.fq", "attrs": {"bits": "16"}},
            {"name": "hbir.resize2d", "operands": ["op:1:0"], "result_types": ["tensor<1x16x64x64xsi16>"], "mod": "netA.block1.up", "attrs": {}},
            {"name": "hbir.conv2d", "operands": ["op:2:0"], "result_types": ["tensor<1x16x64x64xsi16>"], "mod": "netA.block1.conv2", "attrs": {"kernel": "[3, 3]"}},
        ]
        fp_a, sig_a, mods_a = tfp.build_fingerprint_and_signature_from_ops(
            inputs=[("x", "tensor<1x16x32x32xf16>")],
            outputs=[("y", "tensor<1x16x64x64xsi16>")],
            ops_ir=ops_ir,
        )
        self.assertIn("bottleneck_profile", sig_a)
        # Different codebase prefix (`modelB.layer0.*` -> mod_prefix_jaccard == 0) but identical op_3gram & bottleneck_profile
        sig_b = {
            **sig_a,
            "topology_sha256": "different_topo_sha",
            "norm_mod_prefixes": ["modelb.layer#"],
        }
        kb_entry = {
            "model_id": "champ_b",
            "tier": "e0",
            "status": "active",
            "acceptance_status": "ACCEPTED",
            "march": "nash-p",
            "backend": "qat_bc",
            "gain_pct": -12.5,
            "equiv_active_passes": {"enable_cse": True},
            "signature": sig_b,
        }
        scored = rm.score_kb_entry(kb_entry, "sha_x", fp_a, sig_a, mods_a, {"neta.block#"})
        self.assertEqual(scored["breakdown"]["mod_prefix_jaccard"], 0.0)
        self.assertGreaterEqual(scored["score"], 0.60)
        self.assertEqual(scored["route"], "WARM_START_AKO")

        # Superseded / quarantined entries must fail hard filter
        ok_sup, _ = rm._passes_hard_filters({**kb_entry, "status": "superseded"}, "nash-p", False, False)
        self.assertFalse(ok_sup)

        # Verify load_and_prune_seed_recipe carries safe `explicit_env` while stripping L2M & multi-core keys
        with tempfile.TemporaryDirectory() as td:
            ad = os.path.join(td, "assets", "champ_b__e0")
            os.makedirs(ad, exist_ok=True)
            with open(os.path.join(ad, "compile_opts.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "enable_hpc": True,
                        "max_layer_group_size": 60,
                        "balance": 90,
                        "max_l2m_size": 8388608,
                        "core_num": 2,
                        "explicit_env": {
                            "DEV_B30_SET_ARBITRATION_PRIORITY": "1",
                            "DEV_SPLITINFO_PATH": "/tmp/mc.json",
                            "DEV_B30_ENABLE_VPU_PREFETCH": "1",
                        },
                    },
                    fh,
                )
            with open(os.path.join(ad, "hpc.json"), "w", encoding="utf-8") as fh:
                json.dump({"backend": "qat_bc", "regions": []}, fh)
            rj = os.path.join(ad, "recipe_resolved.json")
            with open(rj, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "model_id": "champ_b",
                        "tier": "e0",
                        "pipeline": {
                            "stage2_hpc_and_compile": {
                                "recipe_file": "assets/champ_b__e0/hpc.json",
                                "compile_opts_file": "assets/champ_b__e0/compile_opts.json",
                            }
                        },
                    },
                    fh,
                )
            seed_bundle, _diff_rep = rm.load_and_prune_seed_recipe(rj, target_bc_path=None)
            patch = seed_bundle["compile_opts_patch"]
            self.assertNotIn("max_l2m_size", patch)
            self.assertNotIn("core_num", patch)
            self.assertEqual(patch.get("explicit_env"), {"DEV_B30_SET_ARBITRATION_PRIORITY": "1"})

    def test_kb_firewall_inverted_e1_supersede_and_portal_exclude(self) -> None:
        self.assertTrue(kb_config._is_large_sidecar("kb_portal_r19.html"))
        self.assertFalse(kb_config._is_large_sidecar("kb_portal_latest.html"))

        bad_pt = {
            "model_id": "pt-model",
            "tier": "e0",
            "backend": "pytorch",
            "acceptance_status": "ACCEPTED",
            "mock": False,
            "hbdk4_version": "4.2.15",
        }
        ok, reason = exp_rec.is_production_eligible_recipe(
            bad_pt,
            resolved_doc={"source_provenance": {"workspace_dir": "/tmp/pytest-of-user/ws_pt"}},
        )
        self.assertFalse(ok)
        self.assertIn("ephemeral", reason)

        merged = exp_rec._merge_index_entries(
            [
                {"model_id": "m_fast", "tier": "e0", "final_median_us": 31000.0, "status": "active"},
                {"model_id": "m_fast", "tier": "e1", "final_median_us": 33400.0, "status": "active"},
            ],
            [],
        )
        by_t = {r["tier"]: r for r in merged}
        self.assertEqual(by_t["e0"]["status"], "active")
        self.assertEqual(by_t["e1"]["status"], "superseded")
        self.assertEqual(by_t["e1"]["superseded_by"], "m_fast__e0")

    def test_frozen_hbdk_opt_dual_engine_dry_run_and_v4_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rt_dir = os.path.join(td, "assets", "_shared_runtime")
            ad_dir = os.path.join(td, "assets", "frozen_m__e0")
            os.makedirs(rt_dir, exist_ok=True)
            os.makedirs(ad_dir, exist_ok=True)
            dummy_bc = os.path.join(td, "in.bc")
            with open(dummy_bc, "wb") as fh:
                fh.write(b"ML\xefRdummy")

            # Write minimal runtime & asset manifests for Gate G2
            rt_dummy = os.path.join(rt_dir, "marker.txt")
            open(rt_dummy, "w", encoding="utf-8").write("ok")
            exp_rec._write_sha_manifest(rt_dir, "RUNTIME_MANIFEST.sha256")

            tc_now = repro_runner.tp.probe_toolchain(include_pytorch=False)
            rj_path = os.path.join(ad_dir, "recipe_resolved.json")
            rj_doc = {
                "schema_version": "ako-recipe-v2",
                "engine": "frozen_hbdk_opt",
                "model_id": "frozen_m",
                "tier": "e0",
                "backend": "qat_bc",
                "contract": {"march": "nash-p", "input_bc_default": dummy_bc},
                "toolchain": tc_now,
                "pipeline": {
                    "frozen_hbdk_opt": {
                        "hbdk_opt_bin": "hbdk-opt",
                        "hbdk_lld_bin": "hbdk-lld",
                        "pass_flags": ["--hbdk-fold-ddr-compose-subview"],
                        "lld_flags": ["-O2"],
                    }
                },
                "acceptance": {"acceptance_status": "ACCEPTED"},
            }
            with open(rj_path, "w", encoding="utf-8") as fh:
                json.dump(rj_doc, fh)
            exp_rec._write_sha_manifest(ad_dir, "ASSET_MANIFEST.sha256")

            with mock.patch.object(repro_runner, "RUNTIME_DIR", rt_dir):
                rc = repro_runner.main(
                    ["--recipe-json", rj_path, "--recipes-root", td, "--out-hbm", os.path.join(td, "dry.hbm"), "--dry-run"]
                )
            self.assertEqual(rc, 0)

            # Test v4 unified CLI verbs (`onboard`, `diagnose`, `kb sanitize`, `gap-trackb`)
            idx_path = os.path.join(td, "index.json")
            with open(idx_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "recipes": [
                            {"model_id": "pt-model", "tier": "e0", "acceptance_status": "ACCEPTED", "hbdk4_version": "4.2"},
                            {"model_id": "real_m", "tier": "e0", "acceptance_status": "ACCEPTED", "hbdk4_version": "4.2", "topology_sha256": "abc", "final_median_us": 100.0},
                            {"model_id": "real_m", "tier": "e1", "acceptance_status": "ACCEPTED", "hbdk4_version": "4.2", "topology_sha256": "abc", "final_median_us": 120.0},
                        ]
                    },
                    fh,
                )
            san = v4_cli.sanitize_kb_index_in_place(td)
            self.assertEqual(san["active_entries"], 1)
            self.assertEqual(len(san["quarantined"]), 1)
            self.assertEqual(len(san["superseded"]), 1)

            ako_bin = os.path.join(SCRIPTS_DIR, "ako_unified_driver.py")
            out_onb = os.path.join(td, "onboard.json")
            subprocess.run(
                [sys.executable, ako_bin, "onboard", "--chip", "J6P", "--locked-l2m-bytes", "0", "--out-json", out_onb],
                check=True,
                capture_output=True,
            )
            onb_doc = json.load(open(out_onb, encoding="utf-8"))
            self.assertEqual(onb_doc["scope_policy"]["multicore_schemes"], "excluded")
            self.assertEqual(onb_doc["scope_policy"]["l2m_compile_params"], "locked_to_baseline_contract")

            out_diag = os.path.join(td, "diag.json")
            subprocess.run(
                [sys.executable, ako_bin, "diagnose", "--chip", "J6P", "--out-json", out_diag],
                check=True,
                capture_output=True,
            )
            self.assertTrue(os.path.isfile(out_diag))

            out_gtb = os.path.join(td, "gtb_out")
            subprocess.run(
                [sys.executable, ako_bin, "gap-trackb", "--out-dir", out_gtb],
                check=True,
                capture_output=True,
            )
            self.assertTrue(os.path.isfile(os.path.join(out_gtb, "gap-seed-i16f-hilo-weight-reuse.mlir")))

            # In-process dispatch coverage for `v4_cli_commands` (`onboard`, `diagnose`, `consolidate`, `kb`, `gap-trackb`)
            p_v4 = argparse.ArgumentParser()
            sub_v4 = p_v4.add_subparsers(dest="cmd", required=True)
            v4_cli.register_v4_subcommands(sub_v4, legacy_export_fn=lambda _a: None)

            ns_onb = p_v4.parse_args(["onboard", "--chip", "J6P", "--locked-l2m-bytes", "0", "--out-json", out_onb])
            ns_onb.func(ns_onb)

            perf_stub = os.path.join(td, "perf_stub.json")
            with open(perf_stub, "w", encoding="utf-8") as fh:
                json.dump({"DDR": {"load_bytes": 1024, "store_bytes": 512}, "L2M": {"load_bytes": 256, "store_bytes": 128}}, fh)
            ns_diag = p_v4.parse_args(["diagnose", "--chip", "J6P", "--perf-json", perf_stub, "--out-json", out_diag])
            ns_diag.func(ns_diag)

            ws_cons = os.path.join(td, "ws_cons")
            os.makedirs(os.path.join(ws_cons, "state"), exist_ok=True)
            with open(os.path.join(ws_cons, "plan.json"), "w", encoding="utf-8") as fh:
                json.dump({"model_name": "cons_m", "chip": "j6p"}, fh)
            with CheckpointStore(os.path.join(ws_cons, "state", "deep_explore.sqlite")) as st_c:
                st_c.upsert_trial(
                    TrialSpec("BASE", "STAGE_0", "base", "E0", "ROOT", {}, {}, {}),
                    status="EVALUATED",
                    board_median_us=1000.0,
                    board_noise_us=5.0,
                )
                st_c.upsert_trial(
                    TrialSpec("BAD1", "STAGE_1B", "b", "E0", "BASE", {}, {}, {"explicit_env": {"DEV_B30_X": "1"}}),
                    status="COMPILE_FAILED",
                    error_msg="Assertion failed at hbdk/lib/Target/B30/CodegenChoice.cpp:210",
                )
            ns_cons = p_v4.parse_args(["consolidate", "--workspace", ws_cons, "--distill-only", "--out-json", os.path.join(td, "cons.json")])
            ns_cons.func(ns_cons)

            ns_kb = p_v4.parse_args(["kb", "status", "--kb", td, "--out-json", os.path.join(td, "kb_st.json")])
            ns_kb.func(ns_kb)
            with mock.patch.object(exp_rec, "_stage_shared_runtime", return_value="sha256:mockrt"):
                ns_kb_rt = p_v4.parse_args(["kb", "refresh-runtime", "--kb", td, "--out-json", os.path.join(td, "kb_rt.json")])
                ns_kb_rt.func(ns_kb_rt)
                rt_doc = json.load(open(os.path.join(td, "kb_rt.json"), encoding="utf-8"))
                self.assertEqual(rt_doc["runtime_digest"], "sha256:mockrt")

            ns_gtb = p_v4.parse_args(["gap-trackb", "--out-dir", os.path.join(td, "gtb_inproc"), "--out-json", os.path.join(td, "gtb.json")])
            ns_gtb.func(ns_gtb)

    def test_v4_cli_replay_uses_bundled_shared_runtime_and_scrubs_host_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exp_rec._stage_shared_runtime(
                out_dir=td,
                equiv_skill_dir=None,
                hpc_skill_dir=None,
                backend="pytorch",
            )
            ad_dir = os.path.join(td, "assets", "cli_rpl_m__e0")
            os.makedirs(ad_dir, exist_ok=True)
            dummy_bc = os.path.join(td, "in.bc")
            with open(dummy_bc, "wb") as fh:
                fh.write(b"ML\xefRdummy")

            tc_now = repro_runner.tp.probe_toolchain(include_pytorch=False)
            rj_path = os.path.join(ad_dir, "recipe_resolved.json")
            rj_doc = {
                "schema_version": "ako-recipe-v2",
                "engine": "frozen_hbdk_opt",
                "model_id": "cli_rpl_m",
                "tier": "e0",
                "backend": "qat_bc",
                "contract": {"march": "nash-p", "input_bc_default": dummy_bc},
                "toolchain": tc_now,
                "pipeline": {
                    "frozen_hbdk_opt": {
                        "hbdk_opt_bin": "hbdk-opt",
                        "hbdk_lld_bin": "hbdk-lld",
                        "pass_flags": ["--hbdk-fold-ddr-compose-subview"],
                        "lld_flags": ["-O2"],
                    }
                },
                "acceptance": {"acceptance_status": "ACCEPTED"},
            }
            with open(rj_path, "w", encoding="utf-8") as fh:
                json.dump(rj_doc, fh)
            exp_rec._write_sha_manifest(ad_dir, "ASSET_MANIFEST.sha256")
            with open(os.path.join(td, "cli_rpl_m__e0.yaml"), "w", encoding="utf-8") as fh:
                fh.write("model_id: cli_rpl_m\ntier: e0\n")

            ako_bin = os.path.join(SCRIPTS_DIR, "ako")
            polluted_env = {**os.environ, "DEV_B30_ENABLE_VPU_PREFETCH": "1", "MAX_LAYER_GROUP_SIZE": "99"}
            proc_ok = subprocess.run(
                [
                    sys.executable,
                    ako_bin,
                    "replay",
                    "--recipe",
                    os.path.join(td, "cli_rpl_m__e0.yaml"),
                    "--out-hbm",
                    os.path.join(td, "dry.hbm"),
                    "--dry-run",
                ],
                env=polluted_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)
            self.assertIn("[G1 SCRUB]", proc_ok.stderr)

            proc_strict = subprocess.run(
                [
                    sys.executable,
                    ako_bin,
                    "replay",
                    "--recipe",
                    rj_path,
                    "--out-hbm",
                    os.path.join(td, "dry2.hbm"),
                    "--dry-run",
                ],
                env={**polluted_env, "STRICT_CLEAN_ENV": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc_strict.returncode, 3)
            self.assertIn("[G1 FAIL]", proc_strict.stderr)

    def test_repro_runner_canonical_hbm_name_and_exact_compile_kwargs_order(self) -> None:
        doc_manifest = {"source_provenance": {"registration_mode": "manifest", "champion_label": "hdk_prior_recorded"}}
        doc_ws = {"source_provenance": {"workspace_dir": "/workspace/exp_a"}}
        self.assertEqual(repro_runner._canonical_scratch_hbm_name(doc_manifest), "hdk_prior_recorded.hbm")
        self.assertEqual(repro_runner._canonical_scratch_hbm_name(doc_ws), "model.hbm")

        co = {
            "opt": 2,
            "jobs": 48,
            "balance": 100,
            "debug": True,
            "enable_hpc": True,
            "max_l2m_size": 0,
            "max_time_per_fc": 0.0,
            "cache_mode": "disable",
            "cache_path": "",
            "advice": 0.0,
            "progress_bar": False,
            "input_no_padding": True,
            "output_no_padding": True,
            "enable_broadcast_const_fold": False,
            "enable_merge_layer": False,
            "explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"},
            "max_layer_group_size": 28,
        }
        ckw = repro_runner._build_exact_compile_kwargs(
            contract={"march": "nash-p", "input_no_padding": True, "output_no_padding": True},
            stage2={"opt": 2, "balance": 100, "enable_hpc": True, "max_layer_group_size": 28},
            compile_opts=co,
            jobs=48,
            cache_dir=None,
            eff_debug=True,
            eff_l2m=0,
        )
        self.assertNotIn("explicit_env", ckw)
        self.assertIs(ckw["enable_merge_layer"], False)
        self.assertIs(ckw["enable_broadcast_const_fold"], False)
        extra_order = [
            k
            for k in ckw.keys()
            if k in ("enable_hpc", "enable_broadcast_const_fold", "enable_merge_layer", "max_layer_group_size")
        ]
        self.assertEqual(
            extra_order,
            ["enable_hpc", "enable_broadcast_const_fold", "enable_merge_layer", "max_layer_group_size"],
        )

        # Verify backward-compatible cryptographic digest check when newer probe adds `libHBDKPythonCAPI.so`
        import hashlib as _hl

        legacy_files = {"_mlir_libs/_mlir.so": "sha256:111", "_mlir_libs/hbdk-lld": "sha256:222"}
        leg_raw = json.dumps({"hbdk4_version": "4.16.1", "binaries": legacy_files}, sort_keys=True, separators=(",", ":")).encode()
        exp_tc = {
            "hbdk4_version": "4.16.1",
            "toolchain_digest": f"sha256:{_hl.sha256(leg_raw).hexdigest()}",
            "binaries": {"files": legacy_files},
        }
        act_files = {**legacy_files, "_mlir_libs/libHBDKPythonCAPI.so": "sha256:333"}
        act_raw = json.dumps({"hbdk4_version": "4.16.1", "binaries": act_files}, sort_keys=True, separators=(",", ":")).encode()
        act_tc = {
            "hbdk4_version": "4.16.1",
            "toolchain_digest": f"sha256:{_hl.sha256(act_raw).hexdigest()}",
            "binaries": {"files": act_files},
        }
        ok_compat, diffs_compat = repro_runner.tp.compare_toolchains(exp_tc, act_tc)
        self.assertTrue(ok_compat, msg=str(diffs_compat))
        # Tampering with `_mlir.so` MUST still fail!
        bad_tc = {**act_tc, "binaries": {"files": {**act_files, "_mlir_libs/_mlir.so": "sha256:999"}}}
        ok_bad, _ = repro_runner.tp.compare_toolchains(exp_tc, bad_tc)
        self.assertFalse(ok_bad)


if __name__ == "__main__":
    unittest.main()
