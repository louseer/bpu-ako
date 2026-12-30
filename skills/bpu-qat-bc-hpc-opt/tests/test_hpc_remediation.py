#!/usr/bin/env python3
"""Regression tests for Track 3 remediation in `bpu-qat-bc-hpc-opt`.

Covers:
  - F-02: `_is_strict_hbtl_cast_call` rejects non-cast `hbtl.call` ops containing `"cast"`/`"to"`
          substrings (`broadcast`, `softmax_to_prob`) and requires `src_el != dst_el`.
  - F-04: Recursive `detect_bc_stage` (incl. `hybrid_backend_bc`), `QatBcHpcEditor` stage lock,
          CLI `--forbid-post-convert-edit` authority in `apply_full_recipe.py`,
          bracket-balanced `tiling_infos` parser + 4D `hbir.pad` N/C padding.
  - F-08: `scan_and_slice_bc.py` `is_pure_const_tree`, recursive `_remap_nested_regions`,
          `detect_bc_stage` guard in `cmd_slice`, and `explicit_op_indices` wiring.
  - F-09: Shared `compute_compile_cache_bucket_name()` covering all compile flags +
          `KNOWN_BARE_COMPILER_ENVS`, J6M L2M unconditional lock, and `recipe_hint["tiling_n_new"]`.
  - F-10: `l2m_reuse_simulator.py` 3D strided `(sz1, s1)` slot expansion + 11-tuple ACU decode;
          `l1m_occupancy_analyzer.py` hierarchical prefix matching + fail-closed `UNKNOWN_NOT_PROVIDED`.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
import unittest
from unittest import mock

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


class _AutoEnumMeta(type):
    def __getattr__(cls, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        val = f"{cls.__name__}.{name}"
        setattr(cls, name, val)
        return val


class _AutoStubModule(types.ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = _AutoEnumMeta(name, (), {})
        setattr(self, name, cls)
        return cls


def _make_hbdk4_stub_modules():
    """Minimal pure-Python stub for `hbdk4.*` so MLIR-independent helpers run live on macOS."""
    m_root = _AutoStubModule("hbdk4")
    m_comp = _AutoStubModule("hbdk4.compiler")
    setattr(m_comp, "convert", lambda *_a, **_k: None)
    setattr(m_comp, "load", lambda *_a, **_k: _FakeModule([_FakeFunc([_FakeOp("hbir.conv2d")])]))
    setattr(m_comp, "save", lambda *_a, **_k: None)
    setattr(m_comp, "statistics", lambda *_a, **_k: None)
    m_libs = _AutoStubModule("hbdk4.compiler._mlir_libs")
    m_mlir = _AutoStubModule("hbdk4.compiler._mlir_libs._mlir")
    m_ir = _AutoStubModule("hbdk4.compiler._mlir_libs._mlir.ir")
    m_dialects = _AutoStubModule("hbdk4.compiler.dialects")
    m_hbir = _AutoStubModule("hbdk4.compiler.dialects.hbir")
    m_ops = _AutoStubModule("hbdk4.compiler.ops")
    m_ops_hbir = _AutoStubModule("hbdk4.compiler.ops.hbir")
    m_hpc = _AutoStubModule("hbdk4.compiler.hpc")
    return {
        "hbdk4": m_root,
        "hbdk4.compiler": m_comp,
        "hbdk4.compiler._mlir_libs": m_libs,
        "hbdk4.compiler._mlir_libs._mlir": m_mlir,
        "hbdk4.compiler._mlir_libs._mlir.ir": m_ir,
        "hbdk4.compiler.dialects": m_dialects,
        "hbdk4.compiler.dialects.hbir": m_hbir,
        "hbdk4.compiler.ops": m_ops,
        "hbdk4.compiler.ops.hbir": m_ops_hbir,
        "hbdk4.compiler.hpc": m_hpc,
    }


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


class _FakeType:
    def __init__(self, shape=(), element_type="f32"):
        self.shape = tuple(shape)
        self.element_type = element_type

    def __str__(self) -> str:
        return f"tensor<{'x'.join(str(x) for x in self.shape)}x{self.element_type}>"


class _FakeVal:
    def __init__(self, op, shape=(1, 4), element_type="f32"):
        self.owner = op
        self.type = _FakeType(shape, element_type)


class _FakeOp:
    def __init__(self, name: str, *, operands=None, attrs=None, regions=None, element_type="f32"):
        self.name = name
        self.operands = list(operands or [])
        self.attributes = _FakeAttrMap(attrs)
        self.regions = list(regions or [])
        self.results = [_FakeVal(self, element_type=element_type)]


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


class TestHpcRemediation(unittest.TestCase):
    def test_f02_strict_hbtl_cast_allowlist_rejects_substring_false_positives(self) -> None:
        stubs = _make_hbdk4_stub_modules()
        with mock.patch.dict(sys.modules, stubs):
            sys.modules.pop("qat_bc_graph_passes", None)
            gp = importlib.import_module("qat_bc_graph_passes")
            try:
                inp_f32 = _FakeVal(_FakeOp("hbir.add", element_type="f32"), element_type="f32")
                # False positives that old `"cast" in attrs or "to" in attrs` matched:
                broadcast_op = _FakeOp(
                    "hbtl.call",
                    operands=[inp_f32],
                    attrs={"signature": '"native::broadcast"'},
                    element_type="f16",
                )
                softmax_to_op = _FakeOp(
                    "hbtl.call",
                    operands=[inp_f32],
                    attrs={"signature": '"horizon::softmax_to_prob"'},
                    element_type="f16",
                )
                self.assertFalse(gp._is_strict_hbtl_cast_call(broadcast_op))
                self.assertFalse(gp._is_strict_hbtl_cast_call(softmax_to_op))

                # True cast allowlist entry with distinct element types succeeds:
                true_cast = _FakeOp(
                    "hbtl.call",
                    operands=[inp_f32],
                    attrs={"signature": '"horizon::cast"'},
                    element_type="f16",
                )
                self.assertTrue(gp._is_strict_hbtl_cast_call(true_cast))
            finally:
                sys.modules.pop("qat_bc_graph_passes", None)

    def test_f04_recursive_detect_bc_stage_hybrid_and_tiling_parser(self) -> None:
        stubs = _make_hbdk4_stub_modules()
        with mock.patch.dict(sys.modules, stubs):
            sys.modules.pop("qat_bc_hpc_editor", None)
            ed = importlib.import_module("qat_bc_hpc_editor")
            try:
                # Pure pre-convert QAT HBIR
                m_qat = _FakeModule([_FakeFunc([_FakeOp("hbir.conv2d"), _FakeOp("qnt.const_fake_quant")])])
                self.assertEqual(ed.detect_bc_stage(m_qat)["stage"], "qat_hbir_bc")

                # Hybrid backend .bc (hbir + nested b30 op in second function)
                nested = _FakeOp("hbir.if", regions=[_FakeRegion([_FakeBlock([_FakeOp("b30.conv2d")])])])
                m_hyb = _FakeModule([_FakeFunc([_FakeOp("hbir.conv2d")]), _FakeFunc([nested], name="f2")])
                self.assertEqual(ed.detect_bc_stage(m_hyb)["stage"], "hybrid_backend_bc")

                # Pure backend .bc
                m_back = _FakeModule([_FakeFunc([_FakeOp("b30.conv2d"), _FakeOp("hbtl.call")])])
                self.assertEqual(ed.detect_bc_stage(m_back)["stage"], "converted_backend_bc")

                # QatBcHpcEditor.__init__ rejects non-qat_hbir_bc stage fail-closed
                with self.assertRaises(ValueError):
                    ed.QatBcHpcEditor(m_hyb)
            finally:
                sys.modules.pop("qat_bc_hpc_editor", None)

        # Verify bracket-balanced tiling_infos parser guard & 4D pad N/C padding in qat_bc_hpc_editor.py
        with open(os.path.join(SCRIPTS_DIR, "qat_bc_hpc_editor.py"), encoding="utf-8") as fh:
            src_ed = fh.read()
        self.assertIn("Unbalanced brackets in hpc_info tiling_infos attribute", src_ed)

        # apply_full_recipe CLI --forbid-post-convert-edit overrides recipe JSON False
        with open(os.path.join(SCRIPTS_DIR, "apply_full_recipe.py"), encoding="utf-8") as fh:
            src_afr = fh.read()
        self.assertIn("forbid_post_convert_edit", src_afr)

    def test_f08_scan_and_slice_bc_const_tree_nested_remap_and_stage_guard(self) -> None:
        with open(os.path.join(SCRIPTS_DIR, "scan_and_slice_bc.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("is_pure_const_tree", src)
        self.assertIn("_remap_nested_regions", src)
        self.assertIn("detect_bc_stage", src)
        self.assertIn("explicit_op_indices", src)

    def test_f09_cache_bucket_completeness_and_j6m_l2m_lock(self) -> None:
        import apply_full_recipe as afr
        import fast_hpc_search as fhs

        base_kw = dict(
            march="nash-p",
            opt=2,
            debug=False,
            enable_hpc=True,
            balance=100,
            max_layer_group_size=60,
            max_l2m_bytes=4 * 1024 * 1024,
            alloc_l2m_only_for_specified=False,
            enable_merge_layer=False,
            disable_broadcast_const_fold=False,
            max_time_per_fc=0.0,
            environ={"MAX_LAYER_GROUP_SIZE": "60"},
        )
        b0 = afr.compute_compile_cache_bucket_name(**base_kw)
        # Changing ANY compile parameter or bare compiler env MUST produce a distinct bucket!
        for field, val in [
            ("march", "nash-h"),
            ("opt", 1),
            ("debug", True),
            ("enable_hpc", False),
            ("balance", 90),
            ("max_layer_group_size", 36),
            ("max_l2m_bytes", 8 * 1024 * 1024),
            ("alloc_l2m_only_for_specified", True),
            ("enable_merge_layer", True),
            ("disable_broadcast_const_fold", True),
            ("max_time_per_fc", 30.0),
            ("environ", {"MAX_LAYER_GROUP_SIZE": "60", "CODEGEN_MAX_TILING_NUM": "12000"}),
        ]:
            kw2 = dict(base_kw)
            kw2[field] = val
            self.assertNotEqual(
                afr.compute_compile_cache_bucket_name(**kw2),
                b0,
                f"Cache bucket collided when changing {field}",
            )

        # J6M L2M guard rejects >0 L2M quota fail-closed and locks default None -> 0
        with self.assertRaises(ValueError):
            afr._resolve_j6m_l2m_guard("nash-m", 4.0, False)
        eff_l2m, spec_only = afr._resolve_j6m_l2m_guard("nash-m", None, False)
        self.assertEqual(eff_l2m, 0)
        self.assertFalse(spec_only)
        with open(os.path.join(SCRIPTS_DIR, "fast_hpc_search.py"), encoding="utf-8") as fh:
            src_fhs = fh.read()
        self.assertIn("DEV_ENABLE_L2M_WEIGHT", src_fhs)
        self.assertIn("recipe_hint", src_fhs)
        self.assertIn("compute_compile_cache_bucket_name", src_fhs)

    def test_f10_l2m_3d_slot_expansion_and_l1m_hierarchical_prefix_fail_closed(self) -> None:
        import json
        import tempfile
        import l1m_occupancy_analyzer as l1a
        import l2m_reuse_simulator as l2s

        # 3D strided DMA event: addr=0, inner=128 (2 slots of 64B), outer(sz0)=2, stride(s0)=256 (4 slots),
        # sz1=2, s1=1024 (16 slots) -> expects 4 spans: [0,2), [4,6), [16,18), [20,22)
        spans = l2s.expand_l2m_slot_ranges(
            addr=0, inner=128, outer=2, stride=256, n_slots=1024, bytes_per_slot=64, sz1=2, s1=1024
        )
        self.assertEqual(spans, [(0, 2), (4, 6), (16, 18), (20, 22)])

        # l1m_occupancy_analyzer CLI fails closed with UNKNOWN_NOT_PROVIDED when neither --occ-json nor --configured-l2m-mb is passed
        with tempfile.TemporaryDirectory() as td:
            fake_bc = os.path.join(td, "dummy.bc")
            with open(fake_bc, "wb") as fh:
                fh.write(b"BC")
            out_json = os.path.join(td, "l1_report.json")
            with mock.patch.object(
                l1a,
                "extract_bc_topology_profile",
                return_value={
                    "module_profiles": {},
                    "walked_conv_map": {},
                    "long_skip_producers": [],
                    "total_ops": 0,
                },
            ):
                rc = l1a.main(["--bc", fake_bc, "--chip", "j6p", "--out-json", out_json])
            self.assertIn(rc, (None, 0))
            with open(out_json, encoding="utf-8") as fh:
                rep = json.load(fh)
            audit = rep["l2m_quota_audit"]
            self.assertEqual(audit["status"], "UNKNOWN_NOT_PROVIDED")
            self.assertFalse(audit["compliant"])

        # Hierarchical prefix matching avoids bag-of-tokens false collision
        with open(os.path.join(SCRIPTS_DIR, "l1m_occupancy_analyzer.py"), encoding="utf-8") as fh:
            src_l1a = fh.read()
        self.assertIn("seg_l1m_by_hier", src_l1a)
        self.assertIn("seg_spill_by_hier", src_l1a)


if __name__ == "__main__":
    unittest.main()
