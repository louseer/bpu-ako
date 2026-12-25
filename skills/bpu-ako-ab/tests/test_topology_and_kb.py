#!/usr/bin/env python3
"""Unit & integration tests for:
  1. 6-layer MLIR `topology_fingerprint.py` (Gate G3.5):
       - Exact match on same-topology weights-only / calibration min-max-only retrain
       - Fail-fast diagnostics on each of the 6 layers (IO, op sequence, SSA DAG edges,
         tensor shape/dtype/Mod, structural op attrs, and qnt.* schema / per-channel len)
  2. Gate G3.5 in isolated zero-agent `repro_runner.py` + `<model>__e0.sh`:
       - Weights/min-max-only MODEL_BC override -> PASS (exit 0, receipt `topology_match=True`)
       - Structural/quant-schema drift MODEL_BC override -> FAIL-FAST (exit 7, no compile invoked)
       - `ALLOW_TOPOLOGY_DRIFT=1` override -> PASS (exit 0, `topology_drift_allowed` in receipt)
  3. Multi-Recipe KB incremental `--merge` & 4-tier `recipe_matcher.py` (`match-recipe`):
       - Hard filters (`march`, `tier` E0 default vs `--allow-e1`, `ACCEPTED`, `mock`)
       - Tier 0 (`STRICT_REPRO`), Tier 1 (`RETRAIN_REPLAY`), Tier 2 (`WARM_START_AKO`),
         Tier 3 (`COLD_START_AKO`)
       - Deterministic tie-breakers (toolchain_digest match + 0.03 score margin -> higher `gain_pct`)
  4. Recipe-Seeded AKO Warm-Start (`init_workspace.py --seed-recipe` / `--recipe-kb`
     + `ako_unified_driver.py plan-qat-bc` + `apply-step`):
       - Static pruning of non-matching HPC regions & shared_nhwc_producers
       - Strict stripping of old `max_l2m_size` / `max_l2m_mb` (enforcing fresh baseline L2M lock)
       - Strict E0 purity (E1 flags stripped unless `--allow-e1-seed`)
       - Step 1 `seed_replay` + decomposition fallback steps + deduplicated incremental steps
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
TESTS_DIR = os.path.join(SKILL_ROOT, "tests")
for p in (SCRIPTS_DIR, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import ako_unified_driver as driver  # noqa: E402
import export_recipes as er  # noqa: E402
import recipe_matcher as rm  # noqa: E402
import topology_fingerprint as tfp  # noqa: E402
from test_export_recipes import (  # noqa: E402
    _read_json,
    _rmtree_force,
    _write_fake_skill_scripts,
    _write_json,
    _write_traj_result,
)


def _make_mock_bc_ir(
    *,
    in_shape: str = "tensor<1x64x32x32xf32>",
    out_shape: str = "tensor<1x64x32x32xf32>",
    weight_data: str = "dense<0.123>",
    fq_min: str = "[-1.25]",
    fq_max: str = "[1.25]",
    fq_bits: str = "8 : i64",
    conv_stride: str = "[1, 1]",
    mod_prefix_a: str = "backbone.stage2.layers.0.conv1",
    mod_prefix_b: str = "head.neck.layers.0.proj",
    extra_op: bool = False,
    rewire_dag: bool = False,
) -> dict:
    ops = [
        {
            "name": "hbir.constant",
            "operands": [],
            "result_types": ["tensor<64x1x1x64xf32>"],
            "mod": mod_prefix_a,
            "attrs": {"values": weight_data},
        },
        {
            "name": "qnt.const_fake_quant",
            "operands": ["arg:0"],
            "result_types": [in_shape],
            "mod": mod_prefix_a,
            "attrs": {
                "bits": fq_bits,
                "axis": "-1 : i64",
                "narrowRange": "false",
                "min": fq_min,
                "max": fq_max,
            },
        },
        {
            "name": "hbir.conv2d",
            "operands": ["op:1:0", "op:0:0"],
            "result_types": [out_shape],
            "mod": mod_prefix_a,
            "attrs": {"stride": conv_stride, "pad": "[0, 0, 0, 0]"},
        },
        {
            "name": "qnt.const_fake_quant",
            "operands": ["op:2:0"],
            "result_types": [out_shape],
            "mod": mod_prefix_a,
            "attrs": {
                "bits": fq_bits,
                "axis": "-1 : i64",
                "narrowRange": "false",
                "min": fq_min,
                "max": fq_max,
            },
        },
        {
            "name": "hbir.conv2d",
            "operands": ["op:3:0" if not rewire_dag else "op:1:0", "op:0:0"],
            "result_types": [out_shape],
            "mod": mod_prefix_b,
            "attrs": {"stride": "[1, 1]", "pad": "[0, 0, 0, 0]"},
        },
        {
            "name": "hbir.relu",
            "operands": ["op:4:0"],
            "result_types": [out_shape],
            "mod": mod_prefix_b,
            "attrs": {},
        },
    ]
    if extra_op:
        ops.append({
            "name": "hbir.relu",
            "operands": ["op:5:0"],
            "result_types": [out_shape],
            "mod": mod_prefix_b,
            "attrs": {},
        })
        ret_ref = "op:6:0"
    else:
        ret_ref = "op:5:0"
    ops.append({
        "name": "func.return",
        "operands": [ret_ref],
        "result_types": [],
        "mod": "",
        "attrs": {},
    })
    return {
        "__ako_mock_bc_ir__": True,
        "inputs": [["x", in_shape]],
        "outputs": [["y", out_shape]],
        "ops": ops,
    }


def _write_mock_bc(path: str, doc: dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    return path


class TestTopologyFingerprint(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ako_tfp_test_")

    def tearDown(self) -> None:
        _rmtree_force(self.tmp)

    def test_retrain_weights_and_calib_minmax_match(self) -> None:
        bc_v1 = _write_mock_bc(os.path.join(self.tmp, "v1.bc"), _make_mock_bc_ir())
        bc_v2 = _write_mock_bc(
            os.path.join(self.tmp, "v2.bc"),
            _make_mock_bc_ir(
                weight_data="dense<9.876>",
                fq_min="[-3.7712]",
                fq_max="[4.1299]",
            ),
        )
        fp1, sig1 = tfp.extract_bc_topology_and_signature(bc_v1)
        fp2, sig2 = tfp.extract_bc_topology_and_signature(bc_v2)

        ok, diffs = tfp.compare_topology_fingerprints(fp1, fp2)
        self.assertTrue(ok, f"Expected same-topology match, got diffs: {diffs}")
        self.assertEqual(diffs, [])
        self.assertEqual(fp1["topology_sha256"], fp2["topology_sha256"])
        self.assertIn("backbone.stage2.layers.*", sig1["norm_mod_prefixes"])
        self.assertEqual(sig1["qnt_bits_hist"], {"8": 2})
        self.assertEqual(sig1["topology_sha256"], sig2["topology_sha256"])

    def test_each_of_six_layers_triggers_fail_fast(self) -> None:
        base_bc = _write_mock_bc(os.path.join(self.tmp, "base.bc"), _make_mock_bc_ir())
        fp_base, _ = tfp.extract_bc_topology_and_signature(base_bc)

        cases = [
            ("Layer 1", _make_mock_bc_ir(in_shape="tensor<1x64x64x64xf32>")),
            ("Layer 2", _make_mock_bc_ir(extra_op=True)),
            ("Layer 3", _make_mock_bc_ir(rewire_dag=True)),
            ("Layer 4", _make_mock_bc_ir(mod_prefix_b="head.neck.layers.9.proj")),
            ("Layer 5", _make_mock_bc_ir(conv_stride="[2, 2]")),
            ("Layer 6", _make_mock_bc_ir(fq_bits="16 : i64")),
            ("Layer 6", _make_mock_bc_ir(fq_min="[-1.0, -2.0]", fq_max="[1.0, 2.0]")),
        ]
        for expected_layer, mutated in cases:
            mut_bc = _write_mock_bc(os.path.join(self.tmp, f"mut_{abs(hash(str(mutated)))}.bc"), mutated)
            fp_mut, _ = tfp.extract_bc_topology_and_signature(mut_bc)
            ok, diffs = tfp.compare_topology_fingerprints(fp_base, fp_mut)
            self.assertFalse(ok, f"Mutation for {expected_layer} unexpectedly passed")
            self.assertTrue(
                any(expected_layer in d for d in diffs),
                f"Expected '{expected_layer}' in diffs, got {diffs}",
            )


class TestGateG35AndKbRoutingAndWarmStart(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ako_kb_warm_test_")
        self.eq_dir, self.hpc_dir = _write_fake_skill_scripts(self.tmp)

    def tearDown(self) -> None:
        _rmtree_force(self.tmp)

    def _make_accepted_ws(
        self,
        name: str,
        bc_doc: dict,
        *,
        chip: str = "J6P",
        board: str = "10.68.6.101",
        cand_us: float = 1800.0,
        regions: list | None = None,
        shared_nhwc: list | None = None,
        compile_opts: dict | None = None,
    ) -> tuple[str, str]:
        bc_path = _write_mock_bc(os.path.join(self.tmp, f"{name}_src.bc"), bc_doc)
        fake_runner = os.path.join(self.tmp, f"runner_{name}")
        os.makedirs(fake_runner, exist_ok=True)
        ws = os.path.join(self.tmp, f"ws_{name}")

        subprocess.run(
            [
                sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                "--dir", ws, "--name", name, "--backend", "qat_bc",
                "--qat-bc", bc_path, "--board", board, "--chip", chip,
                "--freq-hz", "1500000000", "--cores", "0", "--runner-dir", fake_runner,
                "--qat-bc-equiv-skill-dir", self.eq_dir,
                "--qat-bc-skill-dir", self.hpc_dir,
                "--require-e0-bitwise",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"), "--dir", ws, "--lock-shared"],
            check=True,
            capture_output=True,
        )

        eq_p = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
        eq = _read_json(eq_p)
        eq["enable_cse"] = True
        eq["enable_redundancy_elim"] = True
        _write_json(eq_p, eq)

        if regions is not None or shared_nhwc is not None:
            rec_p = os.path.join(ws, "solution", "qat_bc_recipe.json")
            rec = _read_json(rec_p)
            if regions is not None:
                rec["regions"] = regions
            if shared_nhwc is not None:
                rec["shared_nhwc_producers"] = shared_nhwc
            _write_json(rec_p, rec)

        if compile_opts is not None:
            opts_p = os.path.join(ws, "solution", "compile_opts.json")
            opts = _read_json(opts_p)
            opts.update(compile_opts)
            _write_json(opts_p, opts)

        build_e0 = os.path.join(ws, "build", "20261224_final")
        env_build = dict(os.environ, AKO_SKILL_DIR=SKILL_ROOT)
        subprocess.run(
            [
                sys.executable, os.path.join(ws, "solution", "build.py"),
                "--plan", os.path.join(ws, "plan.json"),
                "--out", build_e0, "--label", "final", "--seed", "101",
            ],
            env=env_build,
            check=True,
            capture_output=True,
        )
        _write_traj_result(ws, "20261224_000001_baseline", "baseline", build_e0, 2000.0, cos=1.0, maxabs=0.0, diff_bytes=0, mock=False)
        _write_traj_result(ws, "20261224_000002_final", "final", build_e0, cand_us, cos=1.0, maxabs=0.0, diff_bytes=0, mock=False)

        subprocess.run(["git", "-C", ws, "config", "user.email", "ako@test.local"], check=True, capture_output=True)
        subprocess.run(["git", "-C", ws, "config", "user.name", "AKO Test"], check=True, capture_output=True)
        subprocess.run(["git", "-C", ws, "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", ws, "commit", "-m", "feat: seal E0"], check=True, capture_output=True)
        subprocess.run(["git", "-C", ws, "tag", "-f", "ako-e0-sealed"], check=True, capture_output=True)
        return ws, bc_path

    def test_gate_g35_zero_agent_retrain_pass_and_drift_fail_fast(self) -> None:
        ws, _ = self._make_accepted_ws(
            "road_head1",
            _make_mock_bc_ir(),
            regions=[{
                "name": "r1_stage2",
                "mod_prefixes": ["backbone.stage2.layers.0"],
                "in_layout": "LsAny",
                "out_layout": "Ls16WxC",
                "tiling": [[1, 1]],
                "memory": "L1M",
            }],
        )
        out_dir = os.path.join(self.tmp, "recipes_g35")
        er.export_recipes([ws], out_dir=out_dir, tier_filter="accepted")

        # Verify topology_fingerprint.py is frozen into _shared_runtime and sealed in manifest
        rt_dir = os.path.join(out_dir, "assets", "_shared_runtime")
        self.assertTrue(os.path.isfile(os.path.join(rt_dir, "topology_fingerprint.py")))
        manifest_txt = open(os.path.join(rt_dir, "RUNTIME_MANIFEST.sha256"), encoding="utf-8").read()
        self.assertIn("topology_fingerprint.py", manifest_txt)

        # Copy package to completely detached directory to verify zero-agent / zero-skill execution
        isolated_pkg = os.path.join(self.tmp, "detached_pkg")
        shutil.copytree(out_dir, isolated_pkg)
        sh_path = os.path.join(isolated_pkg, "road_head1__e0.sh")

        # Case 1: Same-topology retrain (weights + min/max changed) -> Gate G3.5 PASS (exit 0)
        bc_1221 = _write_mock_bc(
            os.path.join(self.tmp, "rh1_1221_retrain.bc"),
            _make_mock_bc_ir(weight_data="dense<4.567>", fq_min="[-2.34]", fq_max="[2.78]"),
        )
        out_retrain = os.path.join(self.tmp, "out_1221.hbm")
        env = dict(os.environ)
        env["HBDK_PYTHON"] = sys.executable
        env["MODEL_BC"] = bc_1221
        p_ok = subprocess.run([sh_path, out_retrain], env=env, capture_output=True, text=True)
        self.assertEqual(p_ok.returncode, 0, f"stderr={p_ok.stderr}\nstdout={p_ok.stdout}")
        self.assertIn("[G3.5 PASS]", p_ok.stderr)
        receipt = _read_json(os.path.splitext(out_retrain)[0] + ".repro_receipt.json")
        self.assertTrue(receipt["topology_match"])
        self.assertEqual(receipt["topology_digest_expected"], receipt["topology_digest_actual"])
        self.assertEqual(receipt["topology_diffs"], [])

        # Case 2: Topology / quant-schema drift -> Gate G3.5 FAIL-FAST (exit 7, no output HBM created)
        bc_drift = _write_mock_bc(
            os.path.join(self.tmp, "rh1_drifted.bc"),
            _make_mock_bc_ir(extra_op=True, fq_bits="16 : i64"),
        )
        out_drift = os.path.join(self.tmp, "out_drift.hbm")
        env_drift = dict(env)
        env_drift["MODEL_BC"] = bc_drift
        p_fail = subprocess.run([sh_path, out_drift], env=env_drift, capture_output=True, text=True)
        self.assertEqual(p_fail.returncode, 7, f"Expected exit 7, got {p_fail.returncode}: {p_fail.stderr}")
        self.assertIn("[G3.5 FAIL]", p_fail.stderr)
        self.assertIn("--seed-recipe", p_fail.stderr)
        self.assertFalse(os.path.exists(out_drift))

        # Case 3: Explicit ALLOW_TOPOLOGY_DRIFT=1 overrides Gate G3.5 and records warning in receipt
        env_allow = dict(env_drift)
        env_allow["ALLOW_TOPOLOGY_DRIFT"] = "1"
        p_allow = subprocess.run([sh_path, out_drift], env=env_allow, capture_output=True, text=True)
        self.assertEqual(p_allow.returncode, 0, f"stderr={p_allow.stderr}")
        self.assertIn("[G3.5 WARN]", p_allow.stderr)
        receipt_d = _read_json(os.path.splitext(out_drift)[0] + ".repro_receipt.json")
        self.assertFalse(receipt_d["topology_match"])
        self.assertIn("topology_drift_allowed", receipt_d["override_reasons"])
        self.assertGreaterEqual(len(receipt_d["topology_diffs"]), 2)

    def test_kb_incremental_merge_and_4_tier_routing_and_tie_breakers(self) -> None:
        kb_dir = os.path.join(self.tmp, "multi_kb")

        # Model A (J6P, -10.0% gain, backbone.stage2 + head.neck)
        ws_a, bc_a = self._make_accepted_ws(
            "model_alpha",
            _make_mock_bc_ir(
                mod_prefix_a="backbone.stage2.layers.0.conv1",
                mod_prefix_b="head.neck.layers.0.proj",
            ),
            cand_us=1800.0,
            regions=[{
                "name": "r1_stage2",
                "mod_prefixes": ["backbone.stage2.layers.0"],
                "in_layout": "LsAny",
                "out_layout": "Ls16WxC",
                "tiling": [[1, 1]],
                "memory": "L1M",
            }],
        )
        # Export Model A first
        idx1 = er.export_recipes([ws_a], out_dir=kb_dir, tier_filter="accepted", merge=True)
        self.assertEqual(idx1["total_recipes"], 1)

        # Model B (J6P, -15.0% gain, very similar module naming with layers.1 -> normalized match!)
        ws_b, _ = self._make_accepted_ws(
            "model_beta",
            _make_mock_bc_ir(
                mod_prefix_a="backbone.stage2.layers.1.conv1",
                mod_prefix_b="head.neck.layers.1.proj",
            ),
            cand_us=1700.0,
            regions=[{
                "name": "r1_stage2",
                "mod_prefixes": ["backbone.stage2.layers.1"],
                "in_layout": "LsAny",
                "out_layout": "Ls16WxC",
                "tiling": [[1, 1]],
                "memory": "L1M",
            }],
        )
        # Model C (S6P nash-starry-p -> must be filtered out by hard march filter for nash-p!)
        ws_c, _ = self._make_accepted_ws(
            "model_s6p_only",
            _make_mock_bc_ir(),
            chip="S6P",
            board="10.103.122.120",
            cand_us=1500.0,
        )
        # Incrementally merge B and C into existing KB (A must be preserved!)
        idx2 = er.export_recipes([ws_b, ws_c], out_dir=kb_dir, tier_filter="accepted", merge=True)
        self.assertEqual(idx2["total_recipes"], 3)
        self.assertEqual({r["model_id"] for r in idx2["recipes"]}, {"model_alpha", "model_beta", "model_s6p_only"})

        # Tier 0: STRICT_REPRO on exact bc_a
        m0 = rm.match_bc_against_kb(bc_a, kb_dir, march="nash-p")
        self.assertEqual(m0["decision"], "STRICT_REPRO")
        self.assertEqual(m0["best_match"]["model_id"], "model_alpha")
        self.assertEqual(len(m0["filtered_out"]), 1)
        self.assertEqual(m0["filtered_out"][0]["model_id"], "model_s6p_only")

        # Tier 1: RETRAIN_REPLAY on weights-only retrain of bc_a
        bc_a_retrain = _write_mock_bc(
            os.path.join(self.tmp, "alpha_retrain.bc"),
            _make_mock_bc_ir(weight_data="dense<7.77>", fq_min="[-5.0]", fq_max="[5.0]"),
        )
        m1 = rm.match_bc_against_kb(bc_a_retrain, kb_dir, march="nash-p")
        self.assertEqual(m1["decision"], "RETRAIN_REPLAY")
        self.assertEqual(m1["best_match"]["model_id"], "model_alpha")

        # Tier 2: WARM_START_AKO on structurally similar model (extra op + layers.2 -> same normalized prefixes!)
        # Both alpha and beta get identical composite similarity score, so tie-breaker picks beta (higher gain: -15% vs -10%; note gain_pct is negative -15.0 vs -10.0? Wait check sign!)
        bc_similar = _write_mock_bc(
            os.path.join(self.tmp, "gamma_similar.bc"),
            _make_mock_bc_ir(
                mod_prefix_a="backbone.stage2.layers.2.conv1",
                mod_prefix_b="head.neck.layers.2.proj",
                extra_op=True,
            ),
        )
        m2 = rm.match_bc_against_kb(bc_similar, kb_dir, march="nash-p")
        self.assertEqual(m2["decision"], "WARM_START_AKO")
        self.assertGreaterEqual(m2["best_match"]["score"], 0.60)
        # model_beta has larger speedup (-15% vs -10% latency delta), verify tie-breaker picks larger speedup!
        self.assertEqual(m2["best_match"]["model_id"], "model_beta")

        # Tier 3: COLD_START_AKO on totally unrelated transformer-only graph
        unrelated_ir = {
            "__ako_mock_bc_ir__": True,
            "inputs": [["tokens", "tensor<1x128x512xf16>"]],
            "outputs": [["logits", "tensor<1x128x512xf16>"]],
            "ops": [
                {"name": "hbir.layernorm", "operands": ["arg:0"], "result_types": ["tensor<1x128x512xf16>"], "mod": "llm.decoder.block0.ln", "attrs": {}},
                {"name": "hbir.linear", "operands": ["op:0:0"], "result_types": ["tensor<1x128x512xf16>"], "mod": "llm.decoder.block0.qkv", "attrs": {}},
                {"name": "hbir.softmax", "operands": ["op:1:0"], "result_types": ["tensor<1x128x512xf16>"], "mod": "llm.decoder.block0.attn", "attrs": {}},
                {"name": "hbir.matmul", "operands": ["op:2:0", "op:1:0"], "result_types": ["tensor<1x128x512xf16>"], "mod": "llm.decoder.block0.attn", "attrs": {}},
                {"name": "func.return", "operands": ["op:3:0"], "result_types": [], "mod": "", "attrs": {}},
            ],
        }
        bc_unrelated = _write_mock_bc(os.path.join(self.tmp, "unrelated_llm.bc"), unrelated_ir)
        m3 = rm.match_bc_against_kb(bc_unrelated, kb_dir, march="nash-p")
        self.assertEqual(m3["decision"], "COLD_START_AKO")
        self.assertIsNone(m3["best_match"])

    def test_seed_recipe_pruning_l2m_relock_and_warm_start_plan(self) -> None:
        # Export a seed recipe containing 2 HPC regions (one matches new model, one does not),
        # 2 shared_nhwc_producers (one matches, one does not), and a locked max_l2m_size=8 MiB + lg=60.
        ws_seed, _ = self._make_accepted_ws(
            "seed_parent",
            _make_mock_bc_ir(),
            regions=[
                {
                    "name": "r1_keep",
                    "mod_prefixes": ["backbone.stage2.layers.0"],
                    "in_layout": "LsAny",
                    "out_layout": "Ls16WxC",
                    "tiling": [[1, 1]],
                    "memory": "Adaptive",
                },
                {
                    "name": "r2_drop",
                    "mod_prefixes": ["obsolete_branch.decoder"],
                    "in_layout": "LsAny",
                    "out_layout": "Ls16WxC",
                    "tiling": [[1, 1]],
                    "memory": "L1M",
                },
            ],
            shared_nhwc=["backbone.stage2.layers.0", "obsolete_branch.shared"],
            compile_opts={"max_l2m_size": 8 * 1024 * 1024, "max_layer_group_size": 60, "enable_hpc": True},
        )
        kb_dir = os.path.join(self.tmp, "seed_kb")
        er.export_recipes([ws_seed], out_dir=kb_dir, tier_filter="accepted")

        # New target model shares backbone.stage2.layers.* + head.neck.layers.* (normalized)
        # while the obsolete_branch region/shared_nhwc rule must be pruned out!
        bc_new = _write_mock_bc(
            os.path.join(self.tmp, "child_model.bc"),
            _make_mock_bc_ir(
                mod_prefix_a="backbone.stage2.layers.3.conv1",
                mod_prefix_b="head.neck.layers.3.proj",
                extra_op=True,
            ),
        )
        new_ws = os.path.join(self.tmp, "ws_child")
        fake_runner_child = os.path.join(self.tmp, "runner_child")
        os.makedirs(fake_runner_child, exist_ok=True)
        init_py = os.path.join(SCRIPTS_DIR, "init_workspace.py")
        p_init = subprocess.run(
            [
                sys.executable, init_py,
                "--dir", new_ws,
                "--name", "child_model",
                "--backend", "qat_bc",
                "--qat-bc", bc_new,
                "--recipe-kb", kb_dir,
                "--board", "10.68.6.101",
                "--chip", "J6P",
                "--cores", "0",
                "--runner-dir", fake_runner_child,
                "--require-e0-bitwise",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_init.returncode, 0, f"stderr={p_init.stderr}\nstdout={p_init.stdout}")

        seed_doc = _read_json(os.path.join(new_ws, "state", "seed_recipe.json"))
        diff_doc = _read_json(os.path.join(new_ws, "state", "seed_recipe_diff.json"))
        self.assertTrue(diff_doc["l2m_relock_enforced"])
        self.assertIn("max_l2m_size", diff_doc["stripped_l2m_keys"])
        self.assertNotIn("max_l2m_size", seed_doc["compile_opts_sanitized"])
        self.assertNotIn("max_l2m_size", seed_doc["compile_opts_patch"])
        self.assertEqual(diff_doc["regions_kept"], 1)
        self.assertEqual(len(diff_doc["regions_dropped"]), 1)
        self.assertEqual(diff_doc["regions_dropped"][0]["region"], "r2_drop")
        self.assertEqual(diff_doc["shared_nhwc_kept"], 1)
        self.assertEqual(len(diff_doc["shared_nhwc_dropped"]), 1)
        self.assertTrue(seed_doc["hpc_recipe"]["forbid_post_convert_bc_edit"])

        # Generate warm-start AKO candidate queue with baseline L2M = 0 MiB on the new model
        scan_doc = {
            "regime": "REGIME_1",
            "ref_hbm_info": {"l2m_mib": 0.0},
            "candidates": [
                {"prefix": "backbone.stage2.layers.0", "conv_count": 10},  # already covered by seed -> deduplicated
                {"prefix": "head.fpn.layers.0", "conv_count": 12},         # brand new -> incremental step
            ],
        }
        equiv_scan = {
            "e_cse": {"total_cse_eliminated": 15},
            "e_redund": {"bypassed_redundant_fqs": 2},
            "e_fuse_unlocked_after_cse": {"conv1x1_group_count": 3, "linear_group_count": 0},
        }
        steps = driver.generate_candidates_from_scan(
            scan_doc=scan_doc,
            base_compile_opts={"max_l2m_mb": None},
            equiv_scan_doc=equiv_scan,
            seed_recipe_doc=seed_doc,
        )
        names = [s["name"] for s in steps]
        # Step 1 must be seed_replay
        self.assertTrue(names[0].startswith("seed_replay_seed_parent_e0"), f"Got {names}")
        self.assertEqual(steps[0]["compile_opts_patch"].get("max_layer_group_size"), 60)
        # Baseline L2M=0 on new model must downgrade seed Adaptive -> L1M and NEVER touch L2M in compile_opts_patch
        for st in steps:
            patch = st.get("compile_opts_patch") or {}
            self.assertNotIn("max_l2m_size", patch)
            self.assertNotIn("max_l2m_mb", patch)
            for reg in (st.get("recipe") or {}).get("regions") or []:
                self.assertEqual(reg["memory"], "L1M")
        # Decomposition fallbacks present right after Step 1
        self.assertTrue(any(n.startswith("seed_decomp_equiv_only_") for n in names))
        self.assertTrue(any(n.startswith("seed_decomp_equiv_hpc_") for n in names))
        # Deduplication: lg=60 already in seed -> no duplicate sweep_max_lg_60;
        # backbone.stage2.layers.0 deduplicated; new head.fpn.layers.0 added as incremental step!
        self.assertNotIn("sweep_max_lg_60", names)
        hpc_steps = [s for s in steps if s["name"].startswith("hpc_region_")]
        self.assertEqual(len(hpc_steps), 1, f"Expected exactly 1 incremental HPC step, got {names}")
        added_prefixes = [
            p
            for reg in hpc_steps[0]["recipe"]["regions"]
            for p in reg.get("mod_prefixes", [])
        ]
        self.assertIn("head.fpn.layers.0", added_prefixes)
        self.assertIn("backbone.stage2.layers.0", added_prefixes)

    def test_global_kb_resolution_and_local_mirror_sync(self) -> None:
        import kb_config as kbc

        kb_canon = os.path.join(self.tmp, "oe_canon_kb")
        ws_a, bc_a = self._make_accepted_ws(
            "global_alpha",
            _make_mock_bc_ir(),
            cand_us=1750.0,
        )
        er.export_recipes([ws_a], out_dir=kb_canon, tier_filter="accepted", merge=True)

        # Put a heavy sidecar .bc in canonical KB to verify sync skips it by default
        heavy_bc = os.path.join(kb_canon, "assets", "global_alpha__e0", "converted_snapshot.bc")
        with open(heavy_bc, "wb") as fh:
            fh.write(b"FAKE_HEAVY_BC")

        cfg_path = os.path.join(self.tmp, "ako_config.json")
        kbc.save_ako_config({"recipe_kb": kb_canon}, config_path=cfg_path)

        # 1. Config-based auto resolution
        old_env = os.environ.pop("AKO_RECIPE_KB", None)
        old_cfg_env = os.environ.get("AKO_CONFIG_PATH")
        os.environ["AKO_CONFIG_PATH"] = cfg_path
        try:
            p, src = kbc.resolve_kb_path(None, require_exists=True)
            self.assertEqual(p, os.path.abspath(kb_canon))
            self.assertEqual(src, "config:~/.ako/config.json")

            # match_bc_against_kb with kb_path=None automatically uses global KB
            res = rm.match_bc_against_kb(bc_a, kb_path=None, march="nash-p")
            self.assertEqual(res["decision"], "STRICT_REPRO")
            self.assertEqual(res["kb_source"], "config:~/.ako/config.json")

            # 2. AKO_RECIPE_KB env var overrides config.json
            kb_mirror = os.path.join(self.tmp, "container_mirror_kb")
            sync_rep = kbc.sync_local_mirror(kb_canon, kb_mirror, include_heavy_sidecars=False, delete_stale=True)
            self.assertGreater(sync_rep["copied"], 0)
            self.assertEqual(sync_rep["skipped_heavy"], 1)
            self.assertFalse(os.path.exists(os.path.join(kb_mirror, "assets", "global_alpha__e0", "converted_snapshot.bc")))
            self.assertEqual(
                kbc.sha256_file(os.path.join(kb_canon, "index.json")),
                kbc.sha256_file(os.path.join(kb_mirror, "index.json")),
            )

            os.environ["AKO_RECIPE_KB"] = kb_mirror
            p2, src2 = kbc.resolve_kb_path("auto", require_exists=True)
            self.assertEqual(p2, os.path.abspath(kb_mirror))
            self.assertEqual(src2, "env:AKO_RECIPE_KB")
        finally:
            if old_env is not None:
                os.environ["AKO_RECIPE_KB"] = old_env
            else:
                os.environ.pop("AKO_RECIPE_KB", None)
            if old_cfg_env is not None:
                os.environ["AKO_CONFIG_PATH"] = old_cfg_env
            else:
                os.environ.pop("AKO_CONFIG_PATH", None)

    def test_auto_sync_to_global_kb_and_latest_round_tag_resolution(self) -> None:
        import repro_runner as rr

        ws_r2, _ = self._make_accepted_ws("multi_round_model", _make_mock_bc_ir(), cand_us=1600.0)
        # Create an updated R2 commit + tag `ako-e0-sealed-r2` with lg=60
        opts_p = os.path.join(ws_r2, "solution", "compile_opts.json")
        opts = _read_json(opts_p)
        opts["max_layer_group_size"] = 60
        opts["note"] = "R2 winner"
        with open(opts_p, "w", encoding="utf-8") as fh:
            json.dump(opts, fh, indent=2)
        subprocess.run(["git", "add", "solution/compile_opts.json"], cwd=ws_r2, check=True)
        subprocess.run(["git", "commit", "-m", "feat: seal R2"], cwd=ws_r2, check=True)
        subprocess.run(["git", "tag", "ako-e0-sealed-r2"], cwd=ws_r2, check=True)

        # Latest sealed tag resolver must pick ako-e0-sealed-r2 over ako-e0-sealed
        self.assertEqual(er._resolve_latest_e0_sealed_tag(ws_r2), "ako-e0-sealed-r2")

        # Export to a project-local out-dir WITH bundled source .bc AND auto-sync into a separate global KB
        proj_out = os.path.join(self.tmp, "project_recipes_r2")
        global_kb = os.path.join(self.tmp, "shared_global_kb")
        os.makedirs(global_kb, exist_ok=True)
        with open(os.path.join(global_kb, "index.json"), "w", encoding="utf-8") as fh:
            json.dump({"schema_version": er.INDEX_SCHEMA_VERSION, "total_recipes": 0, "recipes": []}, fh)

        idx = er.export_recipes(
            [ws_r2],
            out_dir=proj_out,
            tier_filter="accepted",
            bundle_source_bc=True,
            sync_global_kb=True,
            global_kb_dir=global_kb,
        )
        self.assertIn("global_kb_sync", idx)
        self.assertEqual(idx["global_kb_sync"]["synced_models"], ["multi_round_model__e0"])

        # Project dir kept bundled .bc, whereas global KB stripped heavy .bc and re-sealed ASSET_MANIFEST cleanly!
        proj_bc = os.path.join(proj_out, "assets", "multi_round_model__e0", "model_qat.bc")
        glob_ad = os.path.join(global_kb, "assets", "multi_round_model__e0")
        self.assertTrue(os.path.isfile(proj_bc))
        self.assertFalse(os.path.exists(os.path.join(glob_ad, "model_qat.bc")))

        ok_g2, errs_g2 = rr._verify_manifest(os.path.join(glob_ad, "ASSET_MANIFEST.sha256"), glob_ad)
        self.assertTrue(ok_g2, f"Global KB Gate G2 manifest failed after heavy sidecar strip: {errs_g2}")

        glob_rj = _read_json(os.path.join(glob_ad, "recipe_resolved.json"))
        self.assertEqual(glob_rj["source_provenance"]["git_ref"], "ako-e0-sealed-r2")
        self.assertIsNone(glob_rj["contract"]["input_bc_bundled"])
        glob_opts = _read_json(os.path.join(glob_ad, "compile_opts.json"))
        self.assertEqual(glob_opts.get("note"), "R2 winner")
        # Auto-rebuilt interactive hviz portal HTML must also be present in global KB
        self.assertTrue(os.path.isfile(os.path.join(global_kb, "kb_portal.html")))
        self.assertEqual(idx["global_kb_sync"].get("portal_html"), os.path.join(global_kb, "kb_portal.html"))

    def test_register_recipe_from_manifest_e0_and_e1_gates_and_portal(self) -> None:
        import repro_runner as rr

        # Prepare a mock pre-convert QAT .bc, patch script, and target KB dir
        bc_path = _write_mock_bc(os.path.join(self.tmp, "manifest_model_qat.bc"), _make_mock_bc_ir())
        patch_path = os.path.join(self.tmp, "custom_bc_patch.py")
        with open(patch_path, "w", encoding="utf-8") as fh:
            fh.write("def apply_patch(m, spec=None):\n    return {'patched': True}\n")

        kb_dir = os.path.join(self.tmp, "manifest_kb")
        os.makedirs(kb_dir, exist_ok=True)
        _write_json(
            os.path.join(kb_dir, "index.json"),
            {"schema_version": er.INDEX_SCHEMA_VERSION, "total_recipes": 0, "recipes": []},
        )

        # 1. Batch manifest registering BOTH E0 and E1 for the same model with explicit_env
        batch_manifest = os.path.join(self.tmp, "batch_manifest.json")
        _write_json(
            batch_manifest,
            {
                "recipes": [
                    {
                        "model_id": "ota22_demo",
                        "tier": "e0",
                        "workspace_dir": self.tmp,
                        "qat_bc_equiv_skill_dir": self.eq_dir,
                        "qat_bc_skill_dir": self.hpc_dir,
                        "bc_patch_py": patch_path,
                        "contract": {
                            "chip": "J6P",
                            "march": "nash-p",
                            "cores": [0],
                            "input_bc": bc_path,
                            "baseline_l2m_bytes": 12582912,
                        },
                        "equiv_spec": {
                            "enable_bc_patch": True,
                            "enable_cse": True,
                            "enable_redundancy_elim": True,
                        },
                        "compile_opts": {
                            "opt": 2,
                            "balance": 100,
                            "jobs": 96,
                            "enable_hpc": True,
                            "max_layer_group_size": 60,
                            "max_l2m_size": 12582912,
                            "debug": False,
                            "input_no_padding": True,
                            "output_no_padding": True,
                        },
                        "explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"},
                        "acceptance": {
                            "board": "10.64.61.147",
                            "baseline_median_us": 59307.0,
                            "final_median_us": 53646.2,
                            "noise_us": 50.0,
                            "e0_diff_bytes": 0,
                            "expected_hbm_sha256": "a" * 64,
                            "expected_hbm_bytes": 123456,
                            "champion_label": "hdk2_tracka_r05_stack",
                        },
                    },
                    {
                        "model_id": "ota22_demo",
                        "tier": "e1",
                        "workspace_dir": self.tmp,
                        "qat_bc_equiv_skill_dir": self.eq_dir,
                        "qat_bc_skill_dir": self.hpc_dir,
                        "bc_patch_py": patch_path,
                        "contract": {
                            "chip": "J6P",
                            "march": "nash-p",
                            "cores": [0],
                            "input_bc": bc_path,
                            "baseline_l2m_bytes": 12582912,
                        },
                        "equiv_spec": {
                            "enable_bc_patch": True,
                            "enable_cse": True,
                            "allow_e1_commute": True,
                        },
                        "compile_opts": {
                            "opt": 2,
                            "balance": 100,
                            "jobs": 96,
                            "enable_hpc": True,
                            "max_layer_group_size": 60,
                            "max_l2m_size": 12582912,
                            "debug": False,
                        },
                        "explicit_env": {"HBDK_VPU_SAFE_SOFTMAX_SI8_SPLIT": "1"},
                        "acceptance": {
                            "board": "10.64.61.147",
                            "baseline_median_us": 59307.0,
                            "e0_sealed_median_us": 53646.2,
                            "final_median_us": 48690.4,
                            "noise_us": 103.2,
                            "min_cos": 0.999408,
                            "max_abs": 0.289,
                            "expected_hbm_sha256": "b" * 64,
                            "expected_hbm_bytes": 123000,
                            "champion_label": "e1_hdk_r11_preset",
                        },
                    },
                ]
            },
        )

        idx = er.register_recipe_from_manifest(
            manifest_path=batch_manifest,
            out_dir=kb_dir,
            merge=True,
            sync_global_kb=True,
            global_kb_dir=kb_dir,
        )
        self.assertEqual(idx["total_recipes"], 2)
        self.assertEqual(idx["tiers_summary"], {"e0": 1, "e1": 1})
        self.assertTrue(os.path.isfile(os.path.join(kb_dir, "ota22_demo__e0.yaml")))
        self.assertTrue(os.path.isfile(os.path.join(kb_dir, "ota22_demo__e1.yaml")))
        self.assertTrue(os.path.isfile(os.path.join(kb_dir, "kb_portal.html")))

        # Verify Gate G2 asset manifests & topology extraction on both E0 and E1
        for tier in ("e0", "e1"):
            ad = os.path.join(kb_dir, "assets", f"ota22_demo__{tier}")
            ok_g2, errs_g2 = rr._verify_manifest(os.path.join(ad, "ASSET_MANIFEST.sha256"), ad)
            self.assertTrue(ok_g2, f"{tier} Gate G2 failed: {errs_g2}")
            rj = _read_json(os.path.join(ad, "recipe_resolved.json"))
            self.assertTrue((rj["contract"].get("topology_fingerprint") or {}).get("topology_sha256"))
            self.assertTrue(rj["pipeline"]["stage2_hpc_and_compile"]["explicit_env"])

        # Portal HTML should embed both E0 and E1 with min_cos
        portal_txt = open(os.path.join(kb_dir, "kb_portal.html"), encoding="utf-8").read()
        self.assertIn("ota22_demo__e0", portal_txt)
        self.assertIn("ota22_demo__e1", portal_txt)
        self.assertIn("0.999408", portal_txt)

        # 2. Gate enforcement: E1 with min_cos < 0.999 must be rejected!
        bad_e1 = os.path.join(self.tmp, "bad_e1_manifest.json")
        _write_json(
            bad_e1,
            {
                "model_id": "bad_e1_demo",
                "tier": "e1",
                "contract": {"input_bc": bc_path},
                "acceptance": {
                    "baseline_median_us": 50000.0,
                    "final_median_us": 45000.0,
                    "noise_us": 50.0,
                    "min_cos": 0.986,
                },
            },
        )
        with self.assertRaises(RuntimeError) as ctx_e1:
            er.register_recipe_from_manifest(bad_e1, out_dir=kb_dir, sync_global_kb=False)
        self.assertIn("min_cos >= 0.999", str(ctx_e1.exception))

        # 3. Gate enforcement: E0 with non-zero diff bytes must be rejected!
        bad_e0 = os.path.join(self.tmp, "bad_e0_manifest.json")
        _write_json(
            bad_e0,
            {
                "model_id": "bad_e0_demo",
                "tier": "e0",
                "contract": {"input_bc": bc_path},
                "acceptance": {
                    "baseline_median_us": 50000.0,
                    "final_median_us": 45000.0,
                    "noise_us": 50.0,
                    "e0_diff_bytes": 12,
                },
            },
        )
        with self.assertRaises(RuntimeError) as ctx_e0:
            er.register_recipe_from_manifest(bad_e0, out_dir=kb_dir, sync_global_kb=False)
        self.assertIn("e0_diff_bytes==0", str(ctx_e0.exception))

        # 4. Gate enforcement: gain <= 2x noise must be rejected!
        bad_noise = os.path.join(self.tmp, "bad_noise_manifest.json")
        _write_json(
            bad_noise,
            {
                "model_id": "bad_noise_demo",
                "tier": "e0",
                "contract": {"input_bc": bc_path},
                "acceptance": {
                    "baseline_median_us": 50000.0,
                    "final_median_us": 49950.0,
                    "noise_us": 40.0,
                    "e0_diff_bytes": 0,
                },
            },
        )
        with self.assertRaises(RuntimeError) as ctx_n:
            er.register_recipe_from_manifest(bad_noise, out_dir=kb_dir, sync_global_kb=False)
        self.assertIn("NOISE gate FAIL", str(ctx_n.exception))


if __name__ == "__main__":
    unittest.main()
