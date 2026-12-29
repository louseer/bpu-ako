#!/usr/bin/env python3
"""Comprehensive TDD unit tests for AKO v3.6 Stage 3.5 Post-Fold IR Deep-Explore & Zero-Agent Repro:
  1. `scan_2ms_windows.py`: C1/C2/C3 2ms window scanner (`decoded.json` + `debug=False` `occ.json` fallback).
  2. `pfir_ir_utils.py`: Guardrails (`GUARD-NO-GLOBAL-LGE-ERASE`, `GUARD-NO-BLIND-L1M-RELOC`,
     `GUARD-NO-SPEC-ONLY-L2M`, zero `op_idx`), 65536-block L1M sweep-line, and Guillotine N-D ROI geometry.
  3. `post_fold_driver.py`: Subprocess-isolated CAPI anchor `self-check` (Gate G3.8), `snapshot`, `resume`
     (verifying mandatory `parse_cl([])` reset), and `identity-verify` ELF section check.
  4. `pfir_passes.py` & `pfir_forensics.py`: Declarative `PF-M1`, `PF-P7A`, `PF-H1` IR passes on mock MLIR
     graphs (including opaque-consumer protection, L1M overwrite hazard block, and `hbdk-post-sched` rollback).
  5. `export_recipes.py` + `repro_runner.py` + `recipe_matcher.py`: Dual-track `<model>__e0` + `<model>__e0_pfir`,
     5-subprocess `--dry-run` pipeline, Gate G3.8 exit code 8 on missing anchor, toolchain-drift fallback to `e0`,
     and warm-start seed stripping of `stage3_post_fold`.
  6. `deep_explore` Stage 3.5 (`--enable-post-fold`) + `compiler_gap_packager.py` C++ gap generation.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import types
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AKO_SCRIPTS = os.path.join(SKILL_ROOT, "scripts")
POST_FOLD_DIR = os.path.join(AKO_SCRIPTS, "post_fold")
HWPERF_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-hwperf-analyzer", "scripts"))
HPC_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-qat-bc-hpc-opt", "scripts"))
for _d in (AKO_SCRIPTS, POST_FOLD_DIR, HWPERF_SCRIPTS, HPC_SCRIPTS):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import compiler_gap_packager as cgp  # noqa: E402
import export_recipes as er  # noqa: E402
import pfir_forensics as pf_for  # noqa: E402
import pfir_ir_utils as pfir_u  # noqa: E402
import pfir_passes as pf_p  # noqa: E402
import post_fold as pf_pkg  # noqa: E402
import post_fold_driver as pf_drv  # noqa: E402
import recipe_matcher as rm  # noqa: E402
import repro_runner as rr  # noqa: E402
import scan_2ms_windows as s2w  # noqa: E402
import toolchain_probe as tp  # noqa: E402
import topology_fingerprint as tfp  # noqa: E402
from deep_explore import (  # noqa: E402
    BoardEvalResult,
    CheckpointStore,
    CompileArtifact,
    DeepExploreConfig,
    DeepExploreRunner,
    MockBoardEvalBackend,
    MockCompileBackend,
    TrialSpec,
)


def _build_minimal_elf64_with_section(sec_name: str, payload: bytes) -> bytes:
    """Construct a valid minimal 64-bit little-endian ELF containing `.shstrtab` and `sec_name`."""
    shstrtab = b"\x00.shstrtab\x00" + sec_name.encode("utf-8") + b"\x00"
    name_shstr = 1
    name_target = 1 + len(b".shstrtab\x00")

    ehdr_size = 64
    off_payload = ehdr_size
    off_shstr = off_payload + len(payload)
    pad_len = (8 - (off_shstr + len(shstrtab)) % 8) % 8
    off_shdr = off_shstr + len(shstrtab) + pad_len

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        1, 0, 1, 0, 0, off_shdr, 0, ehdr_size, 0, 0, 64, 3, 1,
    )

    def _shdr(sh_name: int, sh_type: int, sh_offset: int, sh_size: int) -> bytes:
        return struct.pack("<IIQQQQIIQQ", sh_name, sh_type, 0, 0, sh_offset, sh_size, 0, 0, 1, 0)

    return (
        ehdr
        + payload
        + shstrtab
        + (b"\x00" * pad_len)
        + _shdr(0, 0, 0, 0)
        + _shdr(name_shstr, 3, off_shstr, len(shstrtab))
        + _shdr(name_target, 1, off_payload, len(payload))
    )


# ---- Mock MLIR IR Fixtures matching `pfir_passes.py` exact interfaces ----

class _FakeIntAttr:
    def __init__(self, v: int) -> None:
        self.value = int(v)


class _FakeStrAttr:
    def __init__(self, v: str) -> None:
        self.value = str(v)


class _FakeArrayAttr(list):
    def __init__(self, items: Sequence[int]) -> None:
        super().__init__(_FakeIntAttr(x) for x in items)


class _FakeNamedAttr:
    def __init__(self, name: str, attr: Any) -> None:
        self.name = name
        self.attr = attr


class _FakeAttrMap(dict):
    def __iter__(self):
        for k, v in super().items():
            yield _FakeNamedAttr(k, v)


class _FakeType:
    def __init__(
        self,
        shape: Sequence[int],
        space: int,
        alloc_info: Optional[Sequence[int]] = None,
        block_ext: Optional[Sequence[int]] = None,
    ) -> None:
        self.shape = list(shape)
        self.space = space
        self.encoding = {"allocated_info": [_FakeIntAttr(x) for x in alloc_info]} if alloc_info else None
        self._block_ext = list(block_ext) if block_ext else None

    def __str__(self) -> str:
        sh = "x".join(str(d) for d in self.shape) if self.shape else "1"
        blk = f", block=[{','.join(str(b) for b in self._block_ext)}]" if self._block_ext else ""
        return f"tensor<{sh}xsi8, space_name={self.space}{blk}>"


class _FakeUse:
    def __init__(self, owner_op: "_FakeOp") -> None:
        self.owner = owner_op


class _FakeValue:
    def __init__(self, ty: _FakeType, owner_op: Optional["_FakeOp"] = None) -> None:
        self.type = ty
        self.owner = owner_op
        self.uses: List[_FakeUse] = []

    def replace_all_uses_with(self, new_val: "_FakeValue") -> None:
        for u_item in list(self.uses):
            op = u_item.owner
            for idx, v in enumerate(op.operands):
                if v is self:
                    op.operands[idx] = new_val
                    new_val.uses.append(_FakeUse(op))
        self.uses.clear()


class _FakeOp:
    def __init__(
        self,
        name: str,
        operands: Sequence[_FakeValue],
        result_types: Sequence[_FakeType],
        attrs: Optional[Dict[str, Any]] = None,
        loc: str = '{"Mod": "decoder.layers.0.grid"}',
        regions: Optional[List["_FakeRegion"]] = None,
    ) -> None:
        self.operation = self
        self.name = name
        self.operands: List[_FakeValue] = list(operands)
        for v in self.operands:
            v.uses.append(_FakeUse(self))
        self.results: List[_FakeValue] = [_FakeValue(rt, self) for rt in result_types]
        self.attributes = _FakeAttrMap(attrs or {})
        self.location = loc
        self.regions: List[_FakeRegion] = regions or []
        self.erased = False
        self._block: Optional["_FakeBlock"] = None

    def move_before(self, target_op: "_FakeOp") -> None:
        assert self._block is not None and self._block is target_op._block
        ops = self._block.operations
        ops.remove(self)
        ops.insert(ops.index(target_op), self)

    def erase(self) -> None:
        self.erased = True
        for v in self.operands:
            v.uses = [u_it for u_it in v.uses if u_it.owner is not self]
        if self._block is not None and self in self._block.operations:
            self._block.operations.remove(self)


class _FakeBlock:
    def __init__(self, ops: Sequence[_FakeOp]) -> None:
        self.operations: List[_FakeOp] = []
        for op in ops:
            op._block = self
            self.operations.append(op)


class _FakeRegion:
    def __init__(self, block: _FakeBlock) -> None:
        self.blocks = [block]


def _wrap_in_module(ops: Sequence[_FakeOp]) -> Tuple[_FakeOp, _FakeBlock]:
    fn_blk = _FakeBlock(ops)
    fn_op = _FakeOp("func.func", [], [], attrs={"sym_name": _FakeStrAttr("main")}, regions=[_FakeRegion(fn_blk)])
    mod_blk = _FakeBlock([fn_op])
    mod_op = _FakeOp("builtin.module", [], [], regions=[_FakeRegion(mod_blk)])
    mod_op.context = "fake_ctx"  # type: ignore[attr-defined]
    return mod_op, fn_blk


class _FakeInsertionPoint:
    current_anchor: Optional[_FakeOp] = None

    def __init__(self, anchor: _FakeOp) -> None:
        self._anchor = anchor

    def __enter__(self) -> "_FakeInsertionPoint":
        _FakeInsertionPoint.current_anchor = self._anchor
        return self

    def __exit__(self, *args: Any) -> None:
        _FakeInsertionPoint.current_anchor = None


def _make_fake_ir_module() -> Any:
    def _parse_ty(ty_str: str, context: Any = None) -> _FakeType:
        _ = context
        sh_part = ty_str.split("<", 1)[1].split("xsi8", 1)[0]
        dims = [int(x) for x in sh_part.split("x")]
        return _FakeType(dims, pfir_u.MEM_DDR)

    def _create_op(
        name: str,
        results: Sequence[_FakeType],
        operands: Sequence[_FakeValue],
        attributes: Dict[str, Any],
        regions: int = 0,
        loc: str = "",
    ) -> _FakeOp:
        _ = regions
        op = _FakeOp(name, operands, results, attrs=attributes, loc=loc)
        anc = _FakeInsertionPoint.current_anchor
        if anc is not None and anc._block is not None:
            op._block = anc._block
            idx = anc._block.operations.index(anc)
            anc._block.operations.insert(idx, op)
        return op

    return types.SimpleNamespace(
        Type=types.SimpleNamespace(parse=_parse_ty),
        IntegerType=types.SimpleNamespace(get_signless=lambda w, ctx: "i64"),
        IntegerAttr=types.SimpleNamespace(get=lambda ty, val: _FakeIntAttr(val)),
        ArrayAttr=types.SimpleNamespace(get=lambda arr: arr),
        InsertionPoint=_FakeInsertionPoint,
        Operation=types.SimpleNamespace(create=_create_op),
    )


class TestScan2msWindows(unittest.TestCase):
    def test_decoded_and_debug_false_occ_fallback(self) -> None:
        decoded_doc = {
            "summary": {"total_latency_us": 4500.0},
            "details": [[
                {
                    "unit": "TAE", "begin_ts": 0, "end_ts": 1900 * 1375,
                    "workload": 200e9, "module_name": "backbone.conv0",
                },
                {
                    "unit": "VPU", "begin_ts": 2000 * 1375, "end_ts": 3600 * 1375,
                    "workload": 0.0, "module_name": "Mod=decoder.layers.0.grid_sample",
                },
                {
                    "unit": "VAE", "begin_ts": 2100 * 1375, "end_ts": 3500 * 1375,
                    "workload": 0.0, "module_name": "Mod=decoder.layers.1.grid_sample",
                },
            ]],
        }
        rep_dec = s2w.scan_timeline_windows(decoded_doc=decoded_doc, window_us=2000.0, freq_ghz=1.375)
        self.assertEqual(rep_dec["timeline_source"], "decoded_details")
        self.assertGreaterEqual(rep_dec["flagged_window_count"], 1)
        self.assertGreaterEqual(len(rep_dec["zero_tops_cliffs"]), 1)
        self.assertIn("decoder.layers", rep_dec["allow_mod_prefixes"])

        occ_doc = {
            "total_span_us": 4000.0,
            "hw_unit_intervals": [
                {"unit": "TAE", "s": 0.0, "e": 1800.0},
                {"unit": "VPU", "s": 2000.0, "e": 3600.0},
                {"unit": "LDDR", "s": 2050.0, "e": 3400.0},
            ],
            "phase_Windows": [
                {"s": 1950.0, "e": 3980.0, "phase": "head.blocks.0.attn"},
                {"s": 2000.0, "e": 3990.0, "phase": "head.blocks.1.attn"},
            ],
        }
        rep_occ = s2w.scan_timeline_windows(
            decoded_doc={"details": [[]]}, occ_doc=occ_doc, window_us=2000.0, freq_ghz=1.375
        )
        self.assertEqual(rep_occ["timeline_source"], "acu_occ_fallback")
        self.assertGreaterEqual(rep_occ["flagged_window_count"], 1)
        self.assertIn("head.blocks", rep_occ["allow_mod_prefixes"])

        with tempfile.TemporaryDirectory() as td:
            occ_p = os.path.join(td, "occ.json")
            out_p = os.path.join(td, "scan_2ms.json")
            # Also verify compact 5-tuple `events` production format from `bpu-hwperf-analyzer`
            compact_occ = {
                "summary": {"latency_us": 4000.0},
                "units": ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS", "AAE"],
                "segments": [{"seg": "all (no debug_info)", "seg_idx": 0}],
                "events": [
                    [2, 0, 0.0, 1800.0, 10],
                    [4, 0, 2000.0, 3500.0, 20],
                ],
            }
            with open(occ_p, "w", encoding="utf-8") as fh:
                json.dump(compact_occ, fh)
            rc = s2w.main(["--occ-json", occ_p, "--out-json", out_p])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_p))
            rep_compact = json.load(open(out_p, encoding="utf-8"))
            self.assertEqual(rep_compact["timeline_source"], "acu_occ_fallback")
            self.assertGreaterEqual(rep_compact["flagged_window_count"], 1)


class TestPfirIrUtilsAndGuards(unittest.TestCase):
    def test_negative_guards_and_op_idx_rejection(self) -> None:
        valid = pfir_u.validate_pfir_spec({
            "enable_recursive_compose_dce": True,
            "allow_mod_prefixes": ["head.blocks"],
        })
        self.assertEqual(valid["schema_version"], pfir_u.PFIR_SPEC_SCHEMA)
        self.assertTrue(pfir_u.has_active_pfir_pass(valid))

        with self.assertRaises(pfir_u.PfirGuardError) as cm1:
            pfir_u.validate_pfir_spec({"erase_global_layer_group_end": True})
        self.assertEqual(cm1.exception.guard_id, pfir_u.GUARD_NO_GLOBAL_LGE_ERASE)

        with self.assertRaises(pfir_u.PfirGuardError) as cm2:
            pfir_u.validate_pfir_spec({"relocate_allocated_l1m_offsets": True})
        self.assertEqual(cm2.exception.guard_id, pfir_u.GUARD_NO_BLIND_L1M_RELOC)

        with self.assertRaises(pfir_u.PfirGuardError) as cm3:
            pfir_u.validate_pfir_spec({"alloc_l2m_only_for_specified": True})
        self.assertEqual(cm3.exception.guard_id, pfir_u.GUARD_NO_SPEC_ONLY_L2M)

        with self.assertRaises(pfir_u.PfirGuardError) as cm4:
            pfir_u.validate_pfir_spec({"target_op_indices": [12, 34]})
        self.assertEqual(cm4.exception.guard_id, pfir_u.GUARD_NO_HARDCODED_OP_IDX)

    def test_l1m_block_sweepline_and_guillotine_compose_projection(self) -> None:
        # 7-tuple B30 allocated_info: [slice_factor, ..., us, uo, ubs]
        r1 = pfir_u.allocated_info_block_ranges([8, 0, 0, 0, 0, 0, 8])   # 8 blocks = 1024 B
        r2 = pfir_u.allocated_info_block_ranges([8, 0, 0, 0, 0, 8, 8])   # disjoint next 8 blocks = 1024 B
        self.assertFalse(pfir_u.block_ranges_overlap(r1, r2))

        peak = pfir_u.compute_peak_l1m_bytes_for_lifetimes([
            (0, 5, r1),
            (2, 6, r2),
        ])
        self.assertEqual(peak, 2048)

        leaf_boxes = [
            ((0, 0, 0, 0), (1, 10, 8, 16)),
            ((0, 10, 0, 0), (1, 10, 8, 16)),
            ((0, 20, 0, 0), (1, 20, 8, 16)),  # DEAD leaf!
        ]
        proj = pfir_u.project_rois_to_leaf_subtrees(
            root_shape=(1, 40, 8, 16),
            leaf_boxes=leaf_boxes,
            accessor_rois=[((0, 0, 0, 0), (1, 20, 8, 16))],
            block_shape=(1, 1, 8, 16),
        )
        self.assertIsNotNone(proj)
        assert proj is not None
        self.assertEqual(proj["dead_leaf_ids"], [2])
        self.assertEqual(proj["groups"][0]["leaf_ids"], [0, 1])
        self.assertEqual(proj["groups"][0]["plan"]["axis"], 1)


class TestPostFoldDriverSubprocessAnchor(unittest.TestCase):
    def test_cl_builders_capi_reset_and_elf_identity(self) -> None:
        self.assertEqual(pf_drv.resolve_internal_mbpu("nash-p"), "b30p")
        self.assertEqual(pf_drv.resolve_internal_mbpu("nash-starry-p"), "b30gua")
        set_args = pf_drv.build_set_args_str({"march": "nash-p", "balance": 90})
        self.assertIn("mbpu=b30p", set_args)
        self.assertIn("balance=90", set_args)

        with tempfile.TemporaryDirectory() as td:
            ref_hbm = os.path.join(td, "ref.hbm")
            cand_ok = os.path.join(td, "cand_ok.hbm")
            cand_bad = os.path.join(td, "cand_bad.hbm")
            with open(ref_hbm, "wb") as fh:
                fh.write(_build_minimal_elf64_with_section(".horizon.acu_elf", b"\x11\x22\x33\x44"))
            with open(cand_ok, "wb") as fh:
                fh.write(_build_minimal_elf64_with_section(".horizon.acu_elf", b"\x11\x22\x33\x44") + b"PAD")
            with open(cand_bad, "wb") as fh:
                fh.write(_build_minimal_elf64_with_section(".horizon.acu_elf", b"\x99\x88\x77\x66") + b"PAD")

            fake_hc = types.SimpleNamespace(
                hbm_extract_desc=lambda p: {"models": {"m": {"input_features": {"x": {}}, "output_features": {"y": {}}}}},
                load=lambda p: types.SimpleNamespace(module="fake_mod"),
                link=lambda objs, out_p: open(out_p, "wb").write(b"HBM_OK"),
            )
            fake_pm_mod = types.SimpleNamespace(
                PassManager=types.SimpleNamespace(parse=lambda s, context=None: types.SimpleNamespace(run=lambda m: None))
            )
            fake_hbm_mod = types.SimpleNamespace(Hbo=lambda p: p)
            fake_def_mod = types.SimpleNamespace(default_context="ctx")

            with mock.patch.dict(sys.modules, {
                "hbdk4": types.SimpleNamespace(compiler=fake_hc),
                "hbdk4.compiler": fake_hc,
                "hbdk4.compiler.passmanager": fake_pm_mod,
                "hbdk4.compiler.hbm": fake_hbm_mod,
                "hbdk4.compiler.utils": types.SimpleNamespace(default=fake_def_mod),
                "hbdk4.compiler.utils.default": fake_def_mod,
            }):
                rep_ok = pf_drv.verify_hbm_identity(ref_hbm, cand_ok)
                self.assertTrue(rep_ok["ok"])
                self.assertTrue(rep_ok["acu_elf_match"])
                rep_bad = pf_drv.verify_hbm_identity(ref_hbm, cand_bad)
                self.assertFalse(rep_bad["ok"])

                # Verify CLI `resume --in-bc ...` resets `parse_cl([])` right after `--start-opt-after`
                parse_calls: List[List[str]] = []
                in_bc = os.path.join(td, "snap.bc")
                open(in_bc, "wb").write(b"SNAP")
                out_hbm = os.path.join(td, "out.hbm")
                with mock.patch.object(pf_drv, "parse_cl", side_effect=lambda a: (parse_calls.append(list(a)), "lib.so")[1]):
                    rc = pf_drv.main([
                        "resume", "--in-bc", in_bc, "--out-hbm", out_hbm,
                        "--march", "nash-p", "--max-lg-size", "60", "--max-l2m-bytes", "4194304", "--no-debug",
                    ])
                    self.assertEqual(rc, pf_drv.EXIT_OK)
                    self.assertTrue(os.path.isfile(out_hbm))
                    idx_start = next(i for i, c in enumerate(parse_calls) if c and "--start-opt-after=" in c[0])
                    self.assertEqual(parse_calls[idx_start + 1], [])


class TestPfirPassesAndForensics(unittest.TestCase):
    def test_pf_m1_nested_compose_dce_and_opaque_protection(self) -> None:
        fake_ir = _make_fake_ir_module()
        fake_hc = types.SimpleNamespace(ir=fake_ir)
        with mock.patch.dict(sys.modules, {"hbdk4": types.SimpleNamespace(compiler=fake_hc), "hbdk4.compiler": fake_hc}):
            t0 = _FakeOp("b30.const", [], [_FakeType((1, 20, 8, 16), pfir_u.MEM_L1M)])
            t1 = _FakeOp("b30.const", [], [_FakeType((1, 20, 8, 16), pfir_u.MEM_L1M)])
            st0 = _FakeOp("hbdk.store", [t0.results[0]], [_FakeType((1, 20, 8, 16), pfir_u.MEM_DDR)])
            st1 = _FakeOp("hbdk.store", [t1.results[0]], [_FakeType((1, 20, 8, 16), pfir_u.MEM_DDR)])
            comp = _FakeOp(
                "hbdk.compose",
                [st0.results[0], st1.results[0]],
                [_FakeType((1, 40, 8, 16), pfir_u.MEM_DDR, block_ext=(1, 1, 8, 16))],
                attrs={"axis": _FakeIntAttr(1)},
            )
            ld = _FakeOp(
                "hbdk.load",
                [comp.results[0]],
                [_FakeType((1, 20, 8, 16), pfir_u.MEM_L1M)],
                attrs={
                    "offsets": _FakeArrayAttr([0, 0, 0, 0]),
                    "sizes": _FakeArrayAttr([1, 20, 8, 16]),
                    "strides": _FakeArrayAttr([1, 1, 1, 1]),
                },
            )
            ret = _FakeOp("func.return", [ld.results[0]], [])
            mod_op, _ = _wrap_in_module([t0, t1, st0, st1, comp, ld, ret])

            m1_res = pf_p.run_pf_m1_recursive_compose_dce(mod_op, dry_run=False)
            self.assertEqual(m1_res["trees_matched"], 1)
            self.assertEqual(m1_res["dead_leaves_found"], 1)
            self.assertTrue(st1.erased)
            self.assertFalse(st0.erased)

            # Opaque `hbdk.native_store` consumer prevents DCE
            st2a = _FakeOp("hbdk.store", [t0.results[0]], [_FakeType((1, 20, 8, 16), pfir_u.MEM_DDR)])
            st2b = _FakeOp("hbdk.store", [t1.results[0]], [_FakeType((1, 20, 8, 16), pfir_u.MEM_DDR)])
            comp2 = _FakeOp(
                "hbdk.compose", [st2a.results[0], st2b.results[0]],
                [_FakeType((1, 40, 8, 16), pfir_u.MEM_DDR)], attrs={"axis": _FakeIntAttr(1)},
            )
            opaque = _FakeOp("hbdk.native_store", [comp2.results[0]], [])
            mod_opaque, _ = _wrap_in_module([t0, t1, st2a, st2b, comp2, opaque])
            m1_opaque = pf_p.run_pf_m1_recursive_compose_dce(mod_opaque, dry_run=False)
            self.assertEqual(m1_opaque["trees_matched"], 0)
            self.assertFalse(st2b.erased)

    def test_pf_p7a_cse_bypass_and_pf_h1_interleave(self) -> None:
        # PF-P7A: duplicate `hbdk.load -> hbdk.check` + `hbdk.store -> hbdk.check` / `hbdk.load -> hbdk.check` bypass
        ddr_src = _FakeOp("b30.alloc", [], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        l1_ty_a = _FakeType((1, 8, 8, 16), pfir_u.MEM_L1M, alloc_info=[8, 0, 0, 0, 0, 0, 8])
        l1_ty_b = _FakeType((1, 8, 8, 16), pfir_u.MEM_L1M, alloc_info=[8, 0, 0, 0, 0, 8, 8])
        l1_val = _FakeOp("b30vpu.add", [], [l1_ty_a])

        ld1 = _FakeOp("hbdk.load", [ddr_src.results[0]], [l1_ty_b], attrs={"offsets": _FakeArrayAttr([0, 0, 0, 0]), "sizes": _FakeArrayAttr([1, 8, 8, 16])})
        chk1 = _FakeOp("hbdk.check", [ld1.results[0]], [l1_ty_b])
        ld2 = _FakeOp("hbdk.load", [ddr_src.results[0]], [l1_ty_b], attrs={"offsets": _FakeArrayAttr([0, 0, 0, 0]), "sizes": _FakeArrayAttr([1, 8, 8, 16])})
        chk2 = _FakeOp("hbdk.check", [ld2.results[0]], [l1_ty_b])

        st_tmp = _FakeOp("hbdk.store", [l1_val.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        chk_st = _FakeOp("hbdk.check", [st_tmp.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        ld_tmp = _FakeOp("hbdk.load", [chk_st.results[0]], [l1_ty_a], attrs={"offsets": _FakeArrayAttr([0, 0, 0, 0]), "sizes": _FakeArrayAttr([1, 8, 8, 16])})
        chk_lt = _FakeOp("hbdk.check", [ld_tmp.results[0]], [l1_ty_a])

        lge = _FakeOp("hbdk.layer_group_end", [chk1.results[0], chk2.results[0], chk_lt.results[0]], [l1_ty_a])
        mod_p7, _ = _wrap_in_module([ddr_src, l1_val, ld1, chk1, ld2, chk2, st_tmp, chk_st, ld_tmp, chk_lt, lge])

        res_p7 = pf_p.run_pf_p7a_intra_lg_cse_bypass(
            mod_p7, allow_mod_prefixes=["decoder.layers"], max_lg_l1m_bytes=pfir_u.DEFAULT_MAX_LG_L1M_BYTES, dry_run=False
        )
        self.assertEqual(res_p7["cse_loads_merged"], 1)
        self.assertEqual(res_p7["store_load_bypassed"], 1)
        self.assertTrue(ld2.erased)
        self.assertTrue(ld_tmp.erased)

        # PF-H1: Disjoint L1M `conv=0` VPU LG followed by independent pure-TAE LG + trailing return LG
        in0 = _FakeOp("b30.arg", [], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        in1 = _FakeOp("b30.arg", [], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        lge_in = _FakeOp("hbdk.layer_group_end", [in0.results[0], in1.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        vpu_op = _FakeOp("b30vpu.lut", [in0.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_L1M, alloc_info=[8, 0, 0, 0, 0, 0, 16])])
        st_vpu = _FakeOp("hbdk.store", [vpu_op.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        lge_vpu = _FakeOp("hbdk.layer_group_end", [st_vpu.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        tae_op = _FakeOp("b30.conv2d", [in1.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_L1M, alloc_info=[8, 0, 0, 0, 0, 32, 16])])
        st_tae = _FakeOp("hbdk.store", [tae_op.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        lge_tae = _FakeOp("hbdk.layer_group_end", [st_tae.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
        ret_h1 = _FakeOp("func.return", [lge_vpu.results[0], lge_tae.results[0]], [])
        mod_h1, blk_h1 = _wrap_in_module([in0, in1, lge_in, vpu_op, st_vpu, lge_vpu, tae_op, st_tae, lge_tae, ret_h1])

        res_h1 = pf_p.run_pf_h1_disjoint_cluster_interleave(mod_h1, dry_run=False)
        self.assertEqual(res_h1["interleaved_pairs"], 1)
        self.assertLess(blk_h1.operations.index(tae_op), blk_h1.operations.index(vpu_op))

        # Forensics candidate synthesis
        forensics_rep = pf_for.run_forensics(
            decoded_doc={
                "summary": {"total_latency_us": 4000.0},
                "details": [[
                    {"unit": "VPU", "begin_ts": 0, "end_ts": 1500 * 1375, "workload": 0.0, "module_name": "Mod=decoder.layers.0.grid"},
                    {"unit": "VPU", "begin_ts": 100 * 1375, "end_ts": 1400 * 1375, "workload": 0.0, "module_name": "Mod=decoder.layers.1.grid"},
                ]],
            },
            ir_scan_override={"pf_m1": {"trees_matched": 2}, "pf_p7a": {"cse_loads_merged": 3}, "pf_h1": {"interleaved_pairs": 1}},
        )
        arm_ids = [a["arm_id"] for a in forensics_rep["candidate_arms"]]
        self.assertEqual(arm_ids, ["S3P5_PF_M1", "S3P5_PF_P7A", "S3P5_PF_H1", "S3P5_PF_M1_P7A"])


class TestDualTrackExportReproAndMatcher(unittest.TestCase):
    def test_dual_track_e0_and_e0_pfir_export_g38_and_matcher_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_bc = os.path.join(td, "model_qat.bc")
            open(src_bc, "wb").write(b"SYNTH_QAT_BC")
            e0_hbm = os.path.join(td, "e0.hbm")
            pf_hbm = os.path.join(td, "e0_pfir.hbm")
            open(e0_hbm, "wb").write(b"E0_PURE_HBM")
            open(pf_hbm, "wb").write(b"E0_PFIR_HBM")

            fake_fp = {"topology_sha256": "sha256:topo_demo_123", "op_count": 42}
            fake_sig = {
                "topology_sha256": "sha256:topo_demo_123",
                "op_count": 42,
                "norm_mod_prefixes": ["backbone.*"],
                "op_3gram_top": {"hbir.conv2d>hbir.relu>hbir.conv2d": 5},
                "io_signature": {"input_ranks": [4], "output_ranks": [4]},
                "qnt_bits_hist": {"8": 10},
                "equiv_signals": {"conv1x1_count": 4},
            }
            fake_prof = {"fingerprint": fake_fp, "signature": fake_sig, "raw_mods": ["backbone.0.conv"]}

            live_tc = tp.probe_toolchain(include_pytorch=False)
            bound_tc = {**live_tc, "hbdk4_version": "4.2.15", "toolchain_digest": "sha256:bound_exact_123"}

            manifest_path = os.path.join(td, "manifest.json")
            kb_dir = os.path.join(td, "kb_out")
            manifest_doc = {
                "recipes": [
                    {
                        "model_id": "dt_3in1_demo",
                        "tier": "e0",
                        "backend": "qat_bc",
                        "contract": {"chip": "J6P", "march": "nash-p", "input_bc": src_bc, "baseline_l2m_bytes": 4194304},
                        "toolchain": bound_tc,
                        "equiv_spec": {"enable_cse": True},
                        "compile_opts": {"max_layer_group_size": 60, "balance": 90, "jobs": 16},
                        "acceptance": {
                            "board": "10.64.32.229",
                            "baseline_median_us": 13650.0,
                            "final_median_us": 13520.0,
                            "noise_us": 8.0,
                            "e0_diff_bytes": 0,
                            "min_cos": 1.0,
                            "zero_cpu_hbtl": True,
                            "expected_hbm_path": e0_hbm,
                            "mock": True,
                        },
                    },
                    {
                        "model_id": "dt_3in1_demo",
                        "tier": "e0_pfir",
                        "backend": "qat_bc",
                        "contract": {"chip": "J6P", "march": "nash-p", "input_bc": src_bc, "baseline_l2m_bytes": 4194304},
                        "toolchain": bound_tc,
                        "equiv_spec": {"enable_cse": True},
                        "compile_opts": {"max_layer_group_size": 60, "balance": 90, "jobs": 16},
                        "pfir_spec": {"enable_recursive_compose_dce": True, "allow_mod_prefixes": ["backbone"]},
                        "acceptance": {
                            "board": "10.64.32.229",
                            "baseline_median_us": 13650.0,
                            "final_median_us": 13384.3,
                            "noise_us": 8.0,
                            "e0_diff_bytes": 0,
                            "min_cos": 1.0,
                            "zero_cpu_hbtl": True,
                            "expected_hbm_path": pf_hbm,
                            "mock": True,
                        },
                    },
                ]
            }
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(manifest_doc, fh, indent=2)

            with mock.patch.object(tfp, "extract_bc_topology_and_signature", return_value=(fake_fp, fake_sig)), \
                 mock.patch.object(tfp, "extract_bc_profile", return_value=fake_prof):
                idx_doc = er.register_recipe_from_manifest(
                    manifest_path=manifest_path, out_dir=kb_dir, allow_mock=True, sync_global_kb=False
                )
                self.assertEqual(idx_doc["total_recipes"], 2)
                self.assertTrue(os.path.isfile(os.path.join(kb_dir, "dt_3in1_demo__e0.sh")))
                self.assertTrue(os.path.isfile(os.path.join(kb_dir, "dt_3in1_demo__e0_pfir.sh")))
                self.assertTrue(os.path.isfile(os.path.join(kb_dir, "assets", "_shared_runtime", "pfir", "post_fold_driver.py")))

                idx_p = os.path.join(kb_dir, "index.json")
                idx_edit = json.load(open(idx_p, encoding="utf-8"))
                for r_item in idx_edit["recipes"]:
                    r_item["acceptance_status"] = "ACCEPTED"
                    r_item["mock"] = False
                with open(idx_p, "w", encoding="utf-8") as fh:
                    json.dump(idx_edit, fh, indent=2)

                # 1. Exact toolchain match -> `e0_pfir` wins due to larger speedup (-1.95% vs -0.95%)!
                m_exact = rm.match_bc_against_kb(
                    bc_path=src_bc, kb_path=kb_dir, march="nash-p", current_toolchain_digest="sha256:bound_exact_123"
                )
                self.assertEqual(m_exact["decision"], "STRICT_REPRO")
                self.assertEqual(m_exact["best_match"]["tier"], "e0_pfir")

                # 2. Drifted toolchain -> `e0_pfir` is filtered out, seamlessly falling back to pure Pre-Convert `e0`!
                m_drift = rm.match_bc_against_kb(
                    bc_path=src_bc, kb_path=kb_dir, march="nash-p", current_toolchain_digest="sha256:upgraded_compiler_999"
                )
                self.assertEqual(m_drift["decision"], "STRICT_REPRO")
                self.assertEqual(m_drift["best_match"]["tier"], "e0")
                self.assertTrue(any(f["tier"] == "e0_pfir" for f in m_drift["filtered_out"]))

                # 3. Warm-start seed pruning strips `stage3_post_fold` so new model trunk stays pure Pre-Convert
                pf_json = os.path.join(kb_dir, "assets", "dt_3in1_demo__e0_pfir", "recipe_resolved.json")
                seed_b, seed_diff = rm.load_and_prune_seed_recipe(pf_json, target_bc_path=src_bc)
                self.assertTrue(seed_diff["stripped_stage3_post_fold"])
                self.assertTrue(seed_b["hpc_recipe"]["forbid_post_convert_bc_edit"])

                # 4. `repro_runner.py --dry-run` plans 5 isolated subprocess stages (against frozen _shared_runtime)
                frozen_rt = os.path.join(kb_dir, "assets", "_shared_runtime")
                with mock.patch.object(rr, "RUNTIME_DIR", frozen_rt):
                    rc_dry = rr.main([
                        "--recipe-json", pf_json,
                        "--recipes-root", kb_dir,
                        "--allow-toolchain-drift",
                        "--dry-run",
                    ])
                    self.assertEqual(rc_dry, rr.EXIT_OK)

                    # 5. Gate G3.8 blocks with EXIT_ANCHOR_UNSUPPORTED (8) even when `--allow-toolchain-drift` is set!
                    with mock.patch("repro_runner.subprocess.run") as mock_sub:
                        mock_sub.return_value = types.SimpleNamespace(returncode=8, stdout="", stderr="anchor missing")
                        rc_g38 = rr.main([
                            "--recipe-json", pf_json,
                            "--recipes-root", kb_dir,
                            "--out-hbm", os.path.join(td, "repro_out.hbm"),
                            "--allow-toolchain-drift",
                        ])
                        self.assertEqual(rc_g38, rr.EXIT_ANCHOR_UNSUPPORTED)


class TestStage3p5DeepExploreAndCompilerGapPackager(unittest.TestCase):
    def test_stage3p5_opt_in_loo_and_gap_packaging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "solution"), exist_ok=True)
            os.makedirs(os.path.join(td, "state"), exist_ok=True)
            with open(os.path.join(td, "plan.json"), "w", encoding="utf-8") as fh:
                json.dump({"exp": "dt_3in1_pf", "chip": "J6P", "march_perf": "nash-p", "clock_ghz": 1.375}, fh)
            with open(os.path.join(td, "state", "occ_base.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "total_span_us": 4000.0,
                    "hw_unit_intervals": [{"unit": "VPU", "s": 100.0, "e": 1950.0}],
                    "phase_Windows": [{"s": 0.0, "e": 2000.0, "phase": "decoder.layers.0.grid"}],
                }, fh)
            with open(os.path.join(td, "state", "pfir_ir_scan.json"), "w", encoding="utf-8") as fh:
                json.dump({
                    "pf_m1": {"trees_matched": 3, "dead_leaves_found": 4},
                    "pf_p7a": {"cse_loads_merged": 2, "store_load_bypassed": 1},
                    "pf_h1": {"interleaved_pairs": 0},
                }, fh)

            def _mock_compile(spec: TrialSpec) -> CompileArtifact:
                pf_tag = json.dumps(spec.pfir_spec, sort_keys=True) if spec.pfir_spec else "pre"
                if spec.pfir_spec and spec.pfir_spec.get("enable_recursive_compose_dce"):
                    sha = "sha_pf_m1_exact"
                else:
                    sha = f"sha_{spec.trial_id}_{hash(pf_tag) & 0xFFFF}"
                hbm_p = os.path.join(td, f"{spec.trial_id}.hbm")
                open(hbm_p, "wb").write(sha.encode("utf-8"))
                return CompileArtifact(
                    trial_id=spec.trial_id, family=spec.family, hbm_path=hbm_p, hbm_sha256=sha, tmp7_cycles=1000.0
                )

            def _mock_eval(spec: TrialSpec, board_ip: str) -> BoardEvalResult:
                if spec.pfir_spec and spec.pfir_spec.get("enable_recursive_compose_dce"):
                    med = 13410.0
                elif spec.equiv_spec.get("enable_cse"):
                    med = 13545.7
                else:
                    med = 13680.0
                return BoardEvalResult(
                    trial_id=spec.trial_id,
                    board_ip=board_ip,
                    median_us=med,
                    noise_us=5.0,
                    diff_bytes=0,
                    min_cos=1.0,
                    ddr_ratio=1.2,
                    mac_util_pct=42.5,
                )

            cfg = DeepExploreConfig(
                workspace=td,
                budget_hours=1.0,
                max_trials=30,
                plateau_waves=1,
                enable_post_fold=True,
                enable_e1_stage=False,
            )
            runner = DeepExploreRunner(
                config=cfg,
                compile_backend=MockCompileBackend(_mock_compile),
                board_backend=MockBoardEvalBackend(spec_measure_fn=_mock_eval),
            )
            summary = runner.run()

            self.assertEqual(summary["pre_convert_champion"]["tier"], "E0")
            self.assertAlmostEqual(summary["pre_convert_champion"]["median_us"], 13545.7)
            self.assertIsNotNone(summary["post_fold_champion"])
            self.assertEqual(summary["post_fold_champion"]["tier"], "E0_PFIR")
            self.assertAlmostEqual(summary["post_fold_champion"]["net_gain_vs_pre_convert_us"], 135.7, places=1)

            gap_out = os.path.join(td, "harness_gaps")
            manifest = cgp.package_compiler_gaps(
                mac_waterfall={"detected_compiler_gaps": []},
                out_dir=gap_out,
                model_name="dt_3in1_pf",
                deep_explore_summary=summary,
            )
            gap_ids = [s["gap_id"] for s in manifest["specs"]]
            self.assertIn("gap-b30-nested-compose-roi-dce", gap_ids)
            spec_md_txt = open(manifest["specs"][0]["spec_md_path"], encoding="utf-8").read()
            self.assertIn("HbdkFoldDdrComposeSubviewPass.cpp:127", spec_md_txt)
            self.assertIn("- [ ]", spec_md_txt)
            self.assertNotIn("- [x]", spec_md_txt)

            # Verify `compiler_gap_packager.main` CLI & JSON-fallback `CheckpointStore`
            wf_p = os.path.join(td, "wf.json")
            sum_p = os.path.join(td, "deep_sum.json")
            with open(wf_p, "w", encoding="utf-8") as fh:
                json.dump({"detected_compiler_gaps": []}, fh)
            with open(sum_p, "w", encoding="utf-8") as fh:
                json.dump(summary, fh)
            self.assertEqual(
                cgp.main(["--mac-waterfall", wf_p, "--out-dir", os.path.join(td, "cli_gaps"), "--deep-explore-summary", sum_p]),
                0,
            )

            jstore = CheckpointStore(os.path.join(td, "fallback.sqlite"), force_json_fallback=True)
            self.assertEqual(jstore.journal_mode(), "flock-ndjson-wal")
            sp_pf = TrialSpec(
                trial_id="PF_J1", stage="STAGE_3P5_POST_FOLD_TAIL", family="pf", tier="E0_PFIR",
                parent_trial_id="BASE", equiv_spec={}, hpc_recipe={}, compile_opts={},
                pfir_spec={"enable_recursive_compose_dce": True},
            )
            jstore.upsert_trial(sp_pf, status="COMPILING")
            self.assertEqual(jstore.recover_interrupted_trials(), ["PF_J1"])
            jstore.upsert_trial(sp_pf, status="DONE", hbm_sha256="sha_j1", board_median_us=100.0)
            self.assertIn("sha_j1", jstore.known_hbm_shas())
            jstore.record_ablation("a1", "PF_J1", "pfir:m1", 5.0, True)
            self.assertEqual(len(jstore.list_ablations()), 1)
            jstore.record_l2_draft("d1", "PF_J1", 600.0, "d1.yaml", "bad")
            self.assertEqual(len(jstore.list_l2_drafts()), 1)
            jstore.close()


class TestDriverAndPassCliEdgeCases(unittest.TestCase):
    def test_driver_self_check_snapshot_and_pass_cli_rollback(self) -> None:
        self.assertEqual(pf_pkg.EXIT_ANCHOR_UNSUPPORTED, 8)
        with self.assertRaises(ValueError):
            pf_drv.enforce_l2m_spec_only_guard(True, unsafe_override=False)

        with tempfile.TemporaryDirectory() as td:
            in_bc = os.path.join(td, "conv.bc")
            snap_bc = os.path.join(td, "snap.bc")
            mut_bc = os.path.join(td, "mut.bc")
            open(in_bc, "wb").write(b"CONV_BC")

            # Build fake module supporting `write_bytecode` & `verify` for `scan` + `apply` + `PF-H1` rollback
            in0 = _FakeOp("b30.arg", [], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            in1 = _FakeOp("b30.arg", [], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            lge0 = _FakeOp("hbdk.layer_group_end", [in0.results[0], in1.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            vpu = _FakeOp("b30vpu.lut", [in0.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_L1M, alloc_info=[8, 0, 0, 0, 0, 0, 16])])
            st_v = _FakeOp("hbdk.store", [vpu.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            lge1 = _FakeOp("hbdk.layer_group_end", [st_v.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            tae = _FakeOp("b30.conv2d", [in1.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_L1M, alloc_info=[8, 0, 0, 0, 0, 32, 16])])
            st_t = _FakeOp("hbdk.store", [tae.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            lge2 = _FakeOp("hbdk.layer_group_end", [st_t.results[0]], [_FakeType((1, 8, 8, 16), pfir_u.MEM_DDR)])
            ret = _FakeOp("func.return", [lge1.results[0], lge2.results[0]], [])
            mod_op, fn_blk = _wrap_in_module([in0, in1, lge0, vpu, st_v, lge1, tae, st_t, lge2, ret])
            mod_op.verify = lambda: None  # type: ignore[attr-defined]
            mod_op.write_bytecode = lambda fh: fh.write(  # type: ignore[attr-defined]
                ",".join(o.name for o in fn_blk.operations).encode("utf-8")
            )

            fake_ver = types.SimpleNamespace(VERSION="4.2.15-mock")
            fake_hc = types.SimpleNamespace(
                load=lambda p: types.SimpleNamespace(module=mod_op),
                ir=_make_fake_ir_module(),
                version=fake_ver,
            )

            class _FakePMObj:
                def run(self, m: Any) -> None:
                    _ = m

                def __str__(self) -> str:
                    return f"pm({pf_drv.DEFAULT_ANCHOR_PASS},convert-to-hbm)"

            fake_pm = types.SimpleNamespace(
                PassManager=types.SimpleNamespace(parse=lambda s, context=None: _FakePMObj())
            )
            fake_def = types.SimpleNamespace(default_context="ctx")
            fake_capi = os.path.join(td, "fake_capi.so")
            open(fake_capi, "wb").write(b"SO")

            with mock.patch.dict(sys.modules, {
                "hbdk4": types.SimpleNamespace(compiler=fake_hc),
                "hbdk4.compiler": fake_hc,
                "hbdk4.compiler.version": fake_ver,
                "hbdk4.compiler.passmanager": fake_pm,
                "hbdk4.compiler.utils": types.SimpleNamespace(default=fake_def),
                "hbdk4.compiler.utils.default": fake_def,
            }), mock.patch.object(pf_drv, "parse_cl", return_value=fake_capi):
                self.assertEqual(pf_drv.main(["self-check", "--march", "nash-p"]), pf_drv.EXIT_OK)
                meta_snap = os.path.join(td, "snap_meta.json")
                self.assertEqual(
                    pf_drv.main(["snapshot", "--in-bc", in_bc, "--out-bc", snap_bc, "--out-report", meta_snap]),
                    pf_drv.EXIT_OK,
                )
                self.assertTrue(os.path.isfile(snap_bc))
                self.assertTrue(os.path.isfile(meta_snap))

                # `pfir_passes.py scan` CLI + `pfir_forensics.py` CLI
                scan_out = os.path.join(td, "ir_scan.json")
                self.assertEqual(pf_p.main(["scan", "--in-bc", snap_bc, "--out-json", scan_out]), 0)
                for_out = os.path.join(td, "forensics.json")
                occ_p = os.path.join(td, "occ.json")
                with open(occ_p, "w", encoding="utf-8") as fh:
                    json.dump({"total_span_us": 4000.0, "hw_unit_intervals": [{"unit": "VPU", "s": 0.0, "e": 1500.0}]}, fh)
                self.assertEqual(pf_for.main(["--post-fold-bc", snap_bc, "--occ-json", occ_p, "--out-json", for_out]), 0)

                # Guard failure in `pfir_passes.py apply` CLI returns EXIT_GUARD_VIOLATION
                bad_spec_p = os.path.join(td, "bad_spec.json")
                with open(bad_spec_p, "w", encoding="utf-8") as fh:
                    json.dump({"erase_global_layer_group_end": True}, fh)
                self.assertEqual(
                    pf_p.main(["apply", "--in-bc", snap_bc, "--out-bc", mut_bc, "--spec", bad_spec_p]),
                    pf_drv.EXIT_GUARD_VIOLATION,
                )

                # `PF-H1` with simulated `hbdk-post-sched` failure triggers automatic byte-identical rollback!
                h1_spec_p = os.path.join(td, "h1_spec.json")
                with open(h1_spec_p, "w", encoding="utf-8") as fh:
                    json.dump({"enable_l1m_disjoint_cluster_interleave": True, "verify_local_post_sched": True}, fh)
                rep_out = os.path.join(td, "apply_rep.json")
                with mock.patch.object(pf_p, "_verify_post_sched_subprocess", return_value=(False, "mock sched conflict")):
                    self.assertEqual(
                        pf_p.main(["apply", "--in-bc", snap_bc, "--out-bc", mut_bc, "--spec", h1_spec_p, "--out-report", rep_out]),
                        0,
                    )
                rep_doc = json.load(open(rep_out, encoding="utf-8"))
                self.assertFalse(rep_doc["pf_h1"]["post_sched_ok"])
                self.assertIn("mock sched conflict", rep_doc["pf_h1"]["rolled_back_reason"])
                # Rolled back to pre-H1 snapshot bytes!
                self.assertEqual(open(mut_bc, "rb").read(), open(snap_bc, "rb").read())


if __name__ == "__main__":
    unittest.main()
