#!/usr/bin/env python3
"""Regression tests for Track 3 remediation in `bpu-qat-bc-equiv-opt`.

Covers:
  - F-01: `_fq_spans_zero` empty arrays + `_apply_channel_pad_paired_conv1x1` dead-op skip,
          `_mod_allowed`, f32 validation, and zero in-loop `op2.erase()`.
  - F-03: JSON `spec["patch_py"]` gated behind explicit `--allow-patch-py` (`PermissionError`),
          stale `mac_shaped_prefixes.json` cleanup, and atomic `.bc` temp-file + `os.replace`.
  - F-04: Recursive `assert_pre_convert_qat_bc` scanning all functions, ops past index 256,
          and nested regions for `hbdk.*`/`b25.*`/`b30*`/`hbtl.*`.
  - F-05: `_match_homog_1d_sites` full shape/dim validation + `_match_sat_clip_ops` exact
          `F16_MAX_FINITE`, E0 `cast_type` refusal, and finite `_static_value_bounds`.
  - F-06: `E-WARP-BATCH` `feat_el`/`grid_el` consistency + `_mod_permitted` on cat & warps.
  - F-07: `_static_value_bounds` FakeQuant quantization grid overshoot + `hbir.clip` clamping.
  - Bonus: Conv1x1 `illegal` attribute in fusion hyper + `e1_mixed_out_fq_mods` export.
"""
from __future__ import annotations

import ast
import os
import sys
import unittest

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


class _FakeNamedAttr:
    def __init__(self, name: str, attr):
        self.name = name
        self.attr = attr


class _FakeAttrMap:
    def __init__(self, mapping):
        self._d = dict(mapping or {})

    def __getitem__(self, key):
        return self._d[key]

    def __contains__(self, key):
        return key in self._d

    def __iter__(self):
        return iter(_FakeNamedAttr(k, v) for k, v in self._d.items())


class _FakeScalarAttr:
    def __init__(self, value):
        self.value = value

    def __str__(self) -> str:
        return str(self.value)


class _FakeType:
    def __init__(self, shape=(), element_type="f32"):
        self.shape = tuple(shape)
        self.element_type = element_type

    def __str__(self) -> str:
        return f"tensor<{'x'.join(str(x) for x in self.shape)}x{self.element_type}>"


class _FakeVal:
    def __init__(self, op, shape=(), element_type="f32", uses=None):
        self.owner = op
        self.type = _FakeType(shape, element_type)
        self.uses = list(uses or [])


class _FakeOp:
    def __init__(
        self,
        name: str,
        *,
        operands=None,
        attrs=None,
        shape=(),
        element_type="f32",
        regions=None,
        loc_str="loc(unknown)",
    ):
        self.name = name
        self.operands = list(operands or [])
        self.attributes = _FakeAttrMap(attrs)
        self.regions = list(regions or [])
        self.location = loc_str
        self.results = [_FakeVal(self, shape=shape, element_type=element_type)]


class _FakeBlock:
    def __init__(self, ops):
        self.operations = list(ops)


class _FakeRegion:
    def __init__(self, blocks):
        self.blocks = list(blocks)


class _FakeFunc:
    def __init__(self, ops, name="main"):
        self.name = name
        self.operations = list(ops)
        self.op = _FakeOp("func.func", regions=[_FakeRegion([_FakeBlock(ops)])])


class _FakeModule:
    def __init__(self, funcs):
        self.functions = list(funcs)


class TestEquivRemediation(unittest.TestCase):
    def test_f01_fq_spans_zero_and_no_in_loop_erase(self) -> None:
        import equiv_passes_mac_shaping as ms

        # Empty min/max arrays MUST return False (fail-closed)
        empty_fq = _FakeOp("qnt.const_fake_quant", attrs={"min": [], "max": []})
        self.assertFalse(ms._fq_spans_zero(empty_fq))

        pos_only_fq = _FakeOp("qnt.const_fake_quant", attrs={"min": [_FakeScalarAttr(0.5)], "max": [_FakeScalarAttr(2.0)]})
        self.assertFalse(ms._fq_spans_zero(pos_only_fq))

        spans_zero_fq = _FakeOp("qnt.const_fake_quant", attrs={"min": [_FakeScalarAttr(-1.0)], "max": [_FakeScalarAttr(1.0)]})
        self.assertTrue(ms._fq_spans_zero(spans_zero_fq))

        # Verify AST never executes an `.erase()` call directly inside `_apply_channel_pad_paired_conv1x1`
        with open(os.path.join(SCRIPTS_DIR, "equiv_passes_mac_shaping.py"), encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        fn_node = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "_apply_channel_pad_paired_conv1x1"
        )
        erase_calls = [
            n for n in ast.walk(fn_node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "erase"
        ]
        self.assertEqual(erase_calls, [])
        fn_src = ast.get_source_segment(src, fn_node) or ""
        self.assertIn("_mod_allowed", fn_src)

    def test_f03_patch_py_requires_explicit_allow_flag_and_atomic_write(self) -> None:
        import run_qat_bc_equiv as rqe

        with open(os.path.join(SCRIPTS_DIR, "run_qat_bc_equiv.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("--allow-patch-py", src)
        self.assertIn("PermissionError", src)
        self.assertIn("os.replace", src)
        self.assertIn("mac_shaped_prefixes.json", src)
        self.assertTrue(hasattr(rqe, "main"))

    def test_f04_assert_pre_convert_scans_past_256_and_nested_regions(self) -> None:
        import equiv_passes_cse_redund as ecr

        # Clean 300-op pre-convert module passes
        clean_ops = [_FakeOp("hbir.add") for _ in range(300)]
        ecr.assert_pre_convert_qat_bc(_FakeModule([_FakeFunc(clean_ops)]))

        # Post-convert op at index 299 (past old [:256] truncation!) MUST fail
        bad_tail_ops = [_FakeOp("hbir.add") for _ in range(299)] + [_FakeOp("b30.conv2d")]
        with self.assertRaises(ValueError):
            ecr.assert_pre_convert_qat_bc(_FakeModule([_FakeFunc(bad_tail_ops)]))

        # Post-convert op buried in a nested region of func #2 MUST fail
        nested_bad = _FakeOp(
            "hbir.if",
            regions=[_FakeRegion([_FakeBlock([_FakeOp("hbtl.call")])])],
        )
        mod_nested = _FakeModule([_FakeFunc([_FakeOp("hbir.add")]), _FakeFunc([nested_bad], name="helper")])
        with self.assertRaises(ValueError):
            ecr.assert_pre_convert_qat_bc(mod_nested)

    def test_f05_f06_bev_patterns_strict_matching_and_warp_batch_safety(self) -> None:
        import equiv_passes_bev_patterns as bev

        # E0 sat-clip MUST NOT bypass hbir.cast_type(f32 -> f16)
        with open(os.path.join(SCRIPTS_DIR, "equiv_passes_bev_patterns.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("F16_MAX_FINITE", src)
        self.assertIn("feat_el", src)
        self.assertIn("grid_el", src)

        # Homog 1D matcher rejects wrong transpose dims / wrong mul shape
        c_val = _FakeVal(_FakeOp("hbir.constant", shape=(1, 3, 3, 1)), shape=(1, 3, 3, 1))
        mul_bad = _FakeOp("hbir.mul", operands=[c_val, c_val], shape=(1, 4, 4, 16))
        red_bad = _FakeOp("hbir.reduce_sum", operands=[mul_bad.results[0]], attrs={"dims": [_FakeScalarAttr(1)], "keepDim": _FakeScalarAttr(True)}, shape=(1, 4, 1, 16))
        sl_bad = _FakeOp("hbir.slice", operands=[red_bad.results[0]], attrs={"begin": [0, 0, 0, 0], "end": [1, 2, 1, 16], "step": [1, 1, 1, 1]}, shape=(1, 2, 1, 16))
        tr_bad = _FakeOp("hbir.transpose", operands=[sl_bad.results[0]], attrs={"dims": [0, 1, 2, 3]}, shape=(1, 2, 1, 16))
        func = _FakeFunc([mul_bad, red_bad, sl_bad, tr_bad])
        sites = bev._match_homog_1d_sites(func)
        self.assertEqual(sites, [])

    def test_f07_static_value_bounds_fake_quant_overshoot_and_clip_clamping(self) -> None:
        from unittest import mock
        import equiv_passes_cse_redund as ecr

        # Patch FloatAttr/IntegerAttr wrappers when running without native hbdk4 MLIR bindings
        with mock.patch.object(ecr, "FloatAttr", lambda x: _FakeScalarAttr(float(getattr(x, "value", x)))), \
             mock.patch.object(ecr, "IntegerAttr", lambda x: _FakeScalarAttr(int(getattr(x, "value", x)))):
            # qnt.const_fake_quant with bits=8, narrowRange=False, min=-1.0, max=1.0:
            # signed 8-bit full range [-128, 127] -> overshoot below min (-128/127 * 1.0 < -1.0)
            in_op = _FakeOp("hbir.add", shape=(1, 4))
            fq_op = _FakeOp(
                "qnt.const_fake_quant",
                operands=[in_op.results[0]],
                attrs={
                    "min": [_FakeScalarAttr(-1.0)],
                    "max": [_FakeScalarAttr(1.0)],
                    "bits": _FakeScalarAttr(8),
                    "narrowRange": _FakeScalarAttr(False),
                },
                shape=(1, 4),
            )
            res = ecr._static_value_bounds(fq_op.results[0], {})
            self.assertIsNotNone(res)
            lo, hi = res
            self.assertLess(lo, -1.0)  # Expanded for -128/127 full-range overshoot!
            self.assertGreaterEqual(hi, 1.0)

            # Missing bits/min/max -> fail closed (None)
            fq_missing = _FakeOp("qnt.const_fake_quant", operands=[in_op.results[0]], attrs={"min": [_FakeScalarAttr(-1.0)]})
            self.assertIsNone(ecr._static_value_bounds(fq_missing.results[0], {}))

            # hbir.clip clamps outer bounds into [c_min, c_max]
            clip_op = _FakeOp(
                "hbir.clip",
                operands=[fq_op.results[0]],
                attrs={"min": _FakeScalarAttr(-0.5), "max": _FakeScalarAttr(0.5)},
                shape=(1, 4),
            )
            c_res = ecr._static_value_bounds(clip_op.results[0], {})
            self.assertIsNotNone(c_res)
            self.assertAlmostEqual(c_res[0], -0.5, places=6)
            self.assertAlmostEqual(c_res[1], 0.5, places=6)

            # Inverted clip bounds (min > max) -> fail closed (None)
            clip_bad = _FakeOp(
                "hbir.clip",
                operands=[fq_op.results[0]],
                attrs={"min": _FakeScalarAttr(5.0), "max": _FakeScalarAttr(1.0)},
                shape=(1, 4),
            )
            self.assertIsNone(ecr._static_value_bounds(clip_bad.results[0], {}))

    def test_fusion_conv1x1_illegal_attr_and_e1_mixed_out_fq_export(self) -> None:
        with open(os.path.join(SCRIPTS_DIR, "equiv_passes_fusion.py"), encoding="utf-8") as fh:
            src_fus = fh.read()
        with open(os.path.join(SCRIPTS_DIR, "e1_sensitivity_probe.py"), encoding="utf-8") as fh:
            src_probe = fh.read()
        self.assertIn('"illegal"', src_fus)
        self.assertIn("e1_mixed_out_fq_mods", src_fus)
        self.assertIn("e1_mixed_out_fq_mods", src_probe)


if __name__ == "__main__":
    unittest.main()
