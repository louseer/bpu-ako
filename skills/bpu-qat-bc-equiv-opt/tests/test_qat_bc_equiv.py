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


if __name__ == "__main__":
    unittest.main()
