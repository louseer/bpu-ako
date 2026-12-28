#!/usr/bin/env python3
"""Unit tests for `bpu-qat-bc-equiv-opt` (decoupled pre-convert QAT .bc equivalence optimizer)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import e1_sensitivity_probe as e1_probe  # noqa: E402
import equiv_passes_bev_patterns as ep_bev  # noqa: E402
import equiv_passes_cse_redund as ep_cse  # noqa: E402
import equiv_passes_fusion as ep_fuse  # noqa: E402
import run_qat_bc_equiv as cli_mod  # noqa: E402


class _FakeOp:
    def __init__(self, name: str):
        self.name = name


class _FakeBlock:
    def __init__(self, op_names):
        self.operations = [_FakeOp(n) for n in op_names]


class _FakeRegion:
    def __init__(self, block):
        self.blocks = [block]


class _FakeFuncOp:
    def __init__(self, block):
        self.regions = [_FakeRegion(block)]


class _FakeFunc:
    def __init__(self, op_names):
        self.op = _FakeFuncOp(_FakeBlock(op_names))


class _FakeModule:
    def __init__(self, op_names):
        self.functions = [_FakeFunc(op_names)]


class TestQatBcEquivDecoupled(unittest.TestCase):
    def test_post_convert_backend_bc_is_strictly_rejected(self):
        pre_mod = _FakeModule(["hbir.constant", "qnt.const_fake_quant", "hbir.linear", "func.return"])
        ep_cse.assert_pre_convert_qat_bc(pre_mod)

        for bad_op in ("hbdk.fusion", "b25.conv", "b30vpu.unary_eltwise", "hbtl.call"):
            post_mod = _FakeModule(["hbir.constant", bad_op, "func.return"])
            with self.assertRaisesRegex(ValueError, "Refusing post-convert backend BC"):
                ep_cse.assert_pre_convert_qat_bc(post_mod)

    def test_exact_f16_mask_folding_bit_pattern(self):
        # Verify `(mc240 - 1.0) * 65504.0` in float16 hits exact 0x0000 (+0.0) and 0xfbff (-65504.0)
        mc = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float16)
        one = np.array([1.0], dtype=np.float16)
        scale = np.array([65504.0], dtype=np.float16)
        s1 = ep_cse._eval_binary_exact_numpy("hbir.sub", mc, one, np.float16)
        self.assertIsNotNone(s1)
        s2 = ep_cse._eval_binary_exact_numpy("hbir.mul", s1, scale, np.float16)
        self.assertIsNotNone(s2)
        bits = s2.view(np.uint16)
        self.assertEqual(int(bits[0, 0]), 0x0000)
        self.assertEqual(int(bits[0, 1]), 0xFBFF)

        # Overflow to Inf must return None so non-equivalent folding is never emitted
        huge = np.array([65504.0], dtype=np.float16)
        two = np.array([2.0], dtype=np.float16)
        self.assertIsNone(ep_cse._eval_binary_exact_numpy("hbir.mul", huge, two, np.float16))

    def test_greedy_channel_chunking_for_large_linear_groups(self):
        # 8x 6144 + 1x 2048 = 51,200 channels -> 3 balanced chunks under cap=18,432
        items = [(i, f"op_{i}", None, 6144, 1024) for i in range(8)] + [(8, "op_8", None, 2048, 1024)]
        chunks = ep_fuse._chunk_sibling_items(items, lambda x: x[3], max_out_channels=18432, min_group_size=2)
        self.assertEqual([len(c) for c in chunks], [3, 3, 3])
        self.assertEqual([sum(x[3] for x in c) for c in chunks], [18432, 18432, 14336])

    def test_bc_patch_hook_loader_and_cli_parser(self):
        parser = cli_mod.build_parser()
        ns = parser.parse_args(["scan", "--bc", "demo.bc", "--max-linear-out-channels", "16384"])
        self.assertEqual(ns.cmd, "scan")
        self.assertEqual(ns.max_linear_out_channels, 16384)

        ns_e1 = parser.parse_args([
            "apply", "--bc", "in.bc", "--out-bc", "out.bc",
            "--allow-e1-commute", "--allow-e1-rmsnorm", "--allow-e1-mixed-out-fq",
        ])
        self.assertTrue(ns_e1.allow_e1_commute)
        self.assertTrue(ns_e1.allow_e1_rmsnorm)
        self.assertTrue(ns_e1.allow_e1_mixed_out_fq)

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "custom_patch.py")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("def apply_pre_convert_bc_patch(module, spec):\n    return {'rewritten': 3}\n")
            fn = cli_mod._load_patch_callable(p)
            self.assertEqual(fn(None, {}), {"rewritten": 3})

    def test_v34_homog_1d_separable_math_and_ieee754_exactness(self):
        h, w = 8, 12
        u1 = np.arange(w, dtype=np.float32)
        v1 = np.arange(h, dtype=np.float32)
        uu, vv = np.meshgrid(u1, v1)
        ones = np.ones((h, w), dtype=np.float32)
        grid3 = np.stack([uu, vv, ones], axis=0).reshape(1, 1, 3, h * w)
        grid2 = np.stack([uu, vv], axis=0).reshape(1, 2, h * w)

        sep = ep_bev.verify_separable_homography_grid(grid3, grid2, h, w)
        self.assertIsNotNone(sep)
        assert sep is not None
        x_1d, y_1d = sep
        self.assertTrue(np.array_equal(x_1d, u1))
        self.assertTrue(np.array_equal(y_1d, v1))

        # Verify exact IEEE-754 left-to-right bit equality between 2D reduce_sum and 1D separable
        rng = np.random.default_rng(101)
        t_mat = rng.standard_normal((2, 3, 3)).astype(np.float32)
        # Original: reduce_sum(T.reshape(B,3,3,1) * grid3, axis=2) -> slice(0..2) -> sub(grid2)
        prod = t_mat.reshape(2, 3, 3, 1) * grid3
        # Left-to-right sum across dim=2: ((prod[:,:,0,:] + prod[:,:,1,:]) + prod[:,:,2,:])
        rsum = (prod[:, :, 0, :] + prod[:, :, 1, :]) + prod[:, :, 2, :]
        orig = (rsum[:, :2, :] - grid2).reshape(2, 2, h, w).transpose(0, 2, 3, 1)

        xc = x_1d.reshape(1, 1, w, 1)
        yc = y_1d.reshape(1, h, 1, 1)
        outs = []
        for row, sc in ((0, xc), (1, yc)):
            h0 = t_mat[:, row:row + 1, 0:1].reshape(2, 1, 1, 1)
            h1 = t_mat[:, row:row + 1, 1:2].reshape(2, 1, 1, 1)
            h2 = t_mat[:, row:row + 1, 2:3].reshape(2, 1, 1, 1)
            outs.append(((h0 * xc + h1 * yc) + h2) - sc)
        opt = np.concatenate(outs, axis=3)
        self.assertTrue(np.array_equal(orig.view(np.uint32), opt.view(np.uint32)))

        # Non-separable grid must be rejected
        bad_g3 = grid3.copy()
        bad_g3[0, 0, 0, 5] += 1.0
        self.assertIsNone(ep_bev.verify_separable_homography_grid(bad_g3, grid2, h, w))

    def test_v34_e1_sensitivity_probe_multi_seed_and_prefix_isolation(self):
        rng = np.random.default_rng(101)
        base_out = {s: {"out_main": rng.standard_normal(256).astype(np.float32)} for s in (101, 202, 303)}
        good_out = {s: {"out_main": base_out[s]["out_main"] + 1e-4} for s in (101, 202, 303)}
        bad_out = {s: {"out_main": base_out[s]["out_main"] * 0.5 + rng.standard_normal(256).astype(np.float32) * 0.4} for s in (101, 202, 303)}

        ev_good = e1_probe.evaluate_outputs_multi_seed(base_out, good_out)
        self.assertEqual(ev_good["verdict"], "PASS_HIGH_CONF")
        self.assertGreaterEqual(ev_good["min_cos"], 0.9995)

        ev_bad = e1_probe.evaluate_outputs_multi_seed(base_out, bad_out)
        self.assertEqual(ev_bad["verdict"], "PRUNE_EARLY")
        self.assertLess(ev_bad["min_cos"], 0.999)

        # Prefix isolation: `head.dynamic` + `head.road` are safe, `head.god` is toxic
        def _mock_eval(subset):
            if "head.god" in subset:
                return {"verdict": "PRUNE_EARLY", "min_cos": 0.9866, "worst_port": "god_out", "max_abs": 0.42}
            cos = 0.9999 if len(subset) == 1 else 0.9997
            return {"verdict": "PASS_HIGH_CONF", "min_cos": cos, "worst_port": "dyn_out", "max_abs": 0.002}

        iso = e1_probe.isolate_safe_prefixes(["head.god", "head.dynamic", "head.road"], _mock_eval)
        self.assertEqual(iso["safe_allow_prefixes"], ["head.dynamic", "head.road"])
        self.assertEqual(iso["toxic_deny_prefixes"], ["head.god"])
        self.assertEqual(iso["combined_verdict"], "PASS_HIGH_CONF")

        # Verify v3.4+ CLI flags exist on run_qat_bc_equiv.py (including E-WARP-BATCH)
        parser = cli_mod.build_parser()
        ns_bev = parser.parse_args([
            "apply", "--bc", "in.bc", "--out-bc", "out.bc",
            "--enable-homog-separable-1d", "--enable-f16-sat-clip-bypass",
            "--enable-layernorm-pre-transpose", "--enable-concat-flatten",
            "--enable-zero-keepalive-reassoc", "--enable-warp-batch-fusion",
        ])
        self.assertTrue(ns_bev.enable_homog_separable_1d)
        self.assertTrue(ns_bev.enable_f16_sat_clip_bypass)
        self.assertTrue(ns_bev.enable_layernorm_pre_transpose)
        self.assertTrue(ns_bev.enable_concat_flatten)
        self.assertTrue(ns_bev.enable_zero_keepalive_reassoc)
        self.assertTrue(ns_bev.enable_warp_batch_fusion)

    def test_e_warp_batch_fusion_contiguous_verifier_and_rejections(self):
        # Arrange: B=4 road_structure pattern ([1, 128, 512, 256] sliced into 4x [1, 32, 512, 256],
        # grid [4, 512, 256, 2] sliced into 4x [1, 512, 256, 2], identical quant/warp sigs)
        f_slices = [([0, k * 32, 0, 0], [1, (k + 1) * 32, 512, 256], [1, 1, 1, 1]) for k in range(4)]
        g_slices = [([k, 0, 0, 0], [k + 1, 512, 256, 2], [1, 1, 1, 1]) for k in range(4)]
        sigs = ["ffq(q8)|gfq(q16)|ofq(q8)|w(bilinear)"] * 4

        # Act & Assert: full-source B=4 match
        meta = ep_bev.verify_contiguous_warp_batch_group(
            f_slices, g_slices, (1, 128, 512, 256), (4, 512, 256, 2), 32, 512, 256, sigs
        )
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta["B"], 4)
        self.assertEqual(meta["C"], 32)
        self.assertEqual(meta["feat_full_source"], 1)
        self.assertEqual(meta["grid_full_source"], 1)

        # Partial contiguous sub-slice (e.g. channels 32..96 out of 128, frames 1..3 out of 4) -> valid with full=0
        sub_meta = ep_bev.verify_contiguous_warp_batch_group(
            f_slices[1:3], g_slices[1:3], (1, 128, 512, 256), (4, 512, 256, 2), 32, 512, 256, sigs[:2]
        )
        self.assertIsNotNone(sub_meta)
        assert sub_meta is not None
        self.assertEqual(sub_meta["B"], 2)
        self.assertEqual(sub_meta["feat_full_source"], 0)
        self.assertEqual(sub_meta["grid_full_source"], 0)

        # Reject non-contiguous channel order (swapped frames 1 and 2)
        swapped_f = [f_slices[0], f_slices[2], f_slices[1], f_slices[3]]
        self.assertIsNone(
            ep_bev.verify_contiguous_warp_batch_group(
                swapped_f, g_slices, (1, 128, 512, 256), (4, 512, 256, 2), 32, 512, 256, sigs
            )
        )

        # Reject mismatched per-branch quant scale signature (strict E0 guard)
        bad_sigs = ["ffq(q8)|gfq(q16)|ofq(q8)|w(bilinear)"] * 3 + ["ffq(q8_alt)|gfq(q16)|ofq(q8)|w(bilinear)"]
        self.assertIsNone(
            ep_bev.verify_contiguous_warp_batch_group(
                f_slices, g_slices, (1, 128, 512, 256), (4, 512, 256, 2), 32, 512, 256, bad_sigs
            )
        )


if __name__ == "__main__":
    unittest.main()
