#!/usr/bin/env python3
"""
test_editor.py — Comprehensive regression & smoke suite for `bpu-qat-bc-hpc-opt`.

Covers:
  1. Pure-NHWC + `HpcContext` roundtrip, 0-hbtl, and exact IO parity;
  2. Already-NHWC live-in cut-points (`god-lidar` / `e2e_stage2` slice boundary bug);
  3. Dominance-safe full-model integration with `"exclude_substrings": ["activation_pre_process"]`
     and interleaved multi-branch producers (`static-common` / `maptr` dominance crash);
  4. 4D `hbir.layernorm` & `keepDim=true` `hbir.reduce_mean` NHWC rewriting + Bit-Exact simulator check
     (`e2e_stage3` / `parking-ar`);
  5. Scattered ModuleList cluster auto-splitting in `scan` / `slice` / `apply_full_recipe` (`e2e_stage3`);
  6. Forbidden Zone guardrails: `hbir.warp`, 3x3 halo tiling, SwiGLU/Linear MLP, converted backend BC rejection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import numpy as np

try:
    from hbdk4.compiler import load, save
    from hbdk4.compiler.hpc import Layout, MemorySpace

    from qat_bc_hpc_editor import (
        LAYOUT_AGNOSTIC_4D,
        HpcRegionSpec,
        QatBcHpcEditor,
        align_io_to_reference_hbm,
        choose_adaptive_hpc_memory,
        inspect_hbm_elf_payload,
        mod_prefix_hit,
        partition_into_l1m_blocks,
        scan_graph_optimization_opportunities,
    )
    from scan_and_slice_bc import method_clone
except ModuleNotFoundError:
    pass


def test_nhwc_wrap_and_roundtrip(sample_bc: str, march: str) -> None:
    ed = QatBcHpcEditor.from_file(sample_bc, safe_probe=True)
    nhwc_stats = ed.canonicalize_nhwc_4d()
    print(f"[test_nhwc_wrap_and_roundtrip] nhwc_stats={nhwc_stats}")

    ops = ed.ops
    warp_set = ed.find_warp_branch_ops(set(ops[:-1]))
    idxs = [
        i
        for i, op in enumerate(ops[:-1])
        if op not in warp_set
        and op not in ed._created_boundary_ops
        and op.name not in ("hbir.warp", "hbir.grid_sample", "hbir.softmax", "hbir.info")
    ]
    if not idxs:
        print("[test_nhwc_wrap_and_roundtrip] SKIP wrap (no spatial conv ops in sample)")
        return

    spec = HpcRegionSpec(
        name="unit_test_hpc",
        op_indices=tuple(idxs),
        in_layout=Layout.Ls16WxC,
        out_layout=Layout.Ls16WxC,
        memory=MemorySpace.L2M,
    )
    boundary = ed.wrap_region(spec)
    assert boundary.op_count > 0

    with tempfile.TemporaryDirectory() as td:
        saved = os.path.join(td, "roundtrip_qat.bc")
        ed.save(saved)
        ed2 = QatBcHpcEditor.from_file(saved)
        conv_m = ed2.convert_and_prepare(march=march, assert_zero_hbtl=True)
        ref_conv = QatBcHpcEditor.from_file(sample_bc).convert_and_prepare(march=march, assert_zero_hbtl=True)
        QatBcHpcEditor.assert_same_io_signature(ref_conv, conv_m)
        fusions = QatBcHpcEditor.inspect_fusions(conv_m)
        assert len(fusions) >= 1, "Expected >=1 hbdk.fusion after convert()"
        assert any("Ls16WxC" in f["outputLayouts"] for f in fusions), f"Missing Ls16WxC in {fusions}"

        # Reject converted BC if passed back into QatBcHpcEditor
        caught_conv = False
        try:
            QatBcHpcEditor(conv_m)
        except ValueError as exc:
            caught_conv = "converted backend BC" in str(exc)
        assert caught_conv, "Expected ValueError when passing converted BC to QatBcHpcEditor"

        # Reject explicit spatial tiling on 3x3 halo conv regions if present
        ed_halo = QatBcHpcEditor.from_file(sample_bc)
        from qat_bc_hpc_editor import has_spatial_halo_conv
        if has_spatial_halo_conv(ed_halo.ops[:-1]):
            caught_halo = False
            try:
                ed_halo.wrap_region(
                    HpcRegionSpec(
                        name="bad_halo_tile",
                        op_indices=tuple(range(len(ed_halo.ops) - 1)),
                        tiling=[(-3, 32)],
                    )
                )
            except ValueError as exc:
                caught_halo = "halo" in str(exc).lower()
            assert caught_halo, "Expected halo tiling guardrail to reject tiling=[(-3, 32)]"

        print(f"[test_nhwc_wrap_and_roundtrip] PASS ({len(fusions)} hbdk.fusion, 0 hbtl, exact IO, guards OK)")


def test_forbidden_warp_guard(warp_bc: str) -> None:
    ed = QatBcHpcEditor.from_file(warp_bc)
    ops = ed.ops
    warp_idxs = [i for i, o in enumerate(ops) if o.name == "hbir.warp"]
    assert warp_idxs, f"Expected at least one hbir.warp in {warp_bc}"

    caught = False
    try:
        ed.wrap_region(HpcRegionSpec(name="bad_warp", op_indices=tuple(warp_idxs)))
    except ValueError as exc:
        caught = "hbir.warp" in str(exc)
    assert caught, "Guard failed to reject hbir.warp inside HpcContext"

    ed2 = QatBcHpcEditor.from_file(warp_bc)
    ed2.canonicalize_nhwc_4d()
    ops2 = ed2.ops
    wset = ed2.find_warp_branch_ops(set(ops2[:-1]))
    widxs = [i for i, o in enumerate(ops2[:-1]) if o in wset]
    first_non_warp = next(i for i, o in enumerate(ops2[:-1]) if o not in wset)
    if min(widxs) > first_non_warp:
        ed2.move_branch_before(widxs, first_non_warp)
    ed2.module.module.operation.verify()
    print(f"[test_forbidden_warp_guard] PASS (rejected warp wrap & hoisted {len(widxs)} warp-branch ops)")


def test_slice_roundtrip(sample_bc: str, march: str) -> None:
    m = load(sample_bc)
    total = len(list(m.functions[0].op.regions[0].blocks[0].operations))
    begin = 0
    end = max(1, total - 1)
    sliced, meta = method_clone(m, begin, end)
    assert meta["cloned_op_count"] > 0
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "sliced.bc")
        save(sliced, sp)
        ed = QatBcHpcEditor.from_file(sp)
        ed.convert_and_prepare(march=march, assert_zero_hbtl=True)
    print(f"[test_slice_roundtrip] PASS (cloned {meta['cloned_op_count']} ops, 0 hbtl)")


def test_layernorm_bit_exact(layernorm_bc: str, march: str) -> None:
    """Verify 4D Conv + LayerNorm NHWC rewrite & HpcContext fusion is 100% Bit-Exact."""
    ref_conv = QatBcHpcEditor.from_file(layernorm_bc).convert_and_prepare(march=march, assert_zero_hbtl=True)
    ed = QatBcHpcEditor.from_file(layernorm_bc)
    st = ed.canonicalize_nhwc_4d()
    assert st.get("layernorm_permuted", 0) >= 1, f"Expected layernorm_permuted>=1, got {st}"
    ops = ed.ops
    idxs = [i for i, o in enumerate(ops[:-1]) if o not in ed._created_boundary_ops]
    ed.wrap_region(HpcRegionSpec(name="ln_test", op_indices=tuple(idxs)))
    cand_conv = ed.convert_and_prepare(march=march, assert_zero_hbtl=True)
    QatBcHpcEditor.assert_same_io_signature(ref_conv, cand_conv)

    feeds = {}
    rng = np.random.default_rng(123)
    for inp in ref_conv.functions[0].flatten_inputs:
        dt = np.dtype(inp.type.np_dtype)
        sh = tuple(getattr(inp.type, "shape", None) or inp.type.dims)
        if dt.kind == "f":
            feeds[inp.name] = rng.uniform(-1.0, 1.0, size=sh).astype(dt)
        else:
            info = np.iinfo(dt)
            feeds[inp.name] = rng.integers(info.min, info.max, size=sh, endpoint=True, dtype=dt)
    y_ref = ref_conv.functions[0].feed(feeds)
    y_cand = cand_conv.functions[0].feed(feeds)
    for k in y_ref:
        diff = int(np.count_nonzero(y_ref[k].view(np.uint8) != y_cand[k].view(np.uint8)))
        assert diff == 0, f"LayerNorm Bit-Exact mismatch on {k}: {diff} bytes"
    print(f"[test_layernorm_bit_exact] PASS (stats={st}, 0 byte diff)")


def test_full_recipe_integration(full_bc: str, recipe_json: str, march: str) -> None:
    from apply_full_recipe import main as apply_main

    with tempfile.TemporaryDirectory() as td:
        out_qat = os.path.join(td, "integrated_qat.bc")
        out_conv = os.path.join(td, "integrated_conv.bc")
        out_rep = os.path.join(td, "report.json")
        apply_main([
            "apply",
            "--bc", full_bc,
            "--recipe", recipe_json,
            "--out-qat", out_qat,
            "--out-conv", out_conv,
            "--out-report", out_rep,
            "--march", march,
        ])
        with open(out_rep, "r", encoding="utf-8") as f:
            rep = json.load(f)
        assert rep["unknown_location_boundary_ops"] == 0
        assert rep["hpc_fusion_count"] >= 1
        print(f"[test_full_recipe_integration] PASS ({rep['hpc_fusion_count']} HPC fusions, 0 hbtl, 0 unknown_loc)")


def test_adaptive_memory_and_block_partition(sample_bc: str) -> None:
    assert choose_adaptive_hpc_memory(0) == "L1M"
    assert choose_adaptive_hpc_memory(12 * 1024 * 1024) == "L2M"
    assert choose_adaptive_hpc_memory(None) == "L2M"
    assert "hbir.lut" in LAYOUT_AGNOSTIC_4D, "SegmentLUT hbir.lut must be in LAYOUT_AGNOSTIC_4D"
    assert mod_prefix_hit("backbone.mod4.0.conv", ["backbone.mod4.0"])
    assert not mod_prefix_hit("side_backbone.mod4.0.conv", ["backbone.mod4.0"])
    assert mod_prefix_hit("task.backbone.mod4.0.conv", ["backbone.mod4.0"])

    m = load(sample_bc)
    ops = list(m.functions[0].op.regions[0].blocks[0].operations)
    blocks = partition_into_l1m_blocks(list(range(len(ops) - 1)), ops, max_convs_per_block=4)
    assert len(blocks) >= 1
    for bi in range(len(blocks) - 1):
        later = {ops[k] for b_after in blocks[bi + 1 :] for k in b_after}
        for k in blocks[bi]:
            op_k = ops[k]
            for r in op_k.results:
                ext = [u.owner for u in r.uses if u.owner in later]
                if ext and "f16" not in str(r.type):
                    assert (
                        op_k.name in ("qnt.const_fake_quant", "qnt.quantize", "qnt.barrier")
                        or all(u.name in ("qnt.const_fake_quant", "qnt.quantize", "qnt.barrier") for u in ext)
                        or len(blocks) == 1
                    ), f"Unsafe unquantized edge across block {bi}->{bi+1}: {op_k.name}"
    opps = scan_graph_optimization_opportunities(m)
    assert "g1_conv1x1_group_count" in opps and "g4_resize_conv1x1_count" in opps
    print(f"[test_adaptive_memory_and_block_partition] PASS (blocks={len(blocks)}, opps_keys={len(opps)})")


def test_graph_passes_and_ref_hbm(
    g1_bc: Optional[str],
    g4_bc: Optional[str],
    ref_bc: Optional[str],
    ref_hbm: Optional[str],
    march: str,
) -> None:
    if g1_bc:
        ed_ref = QatBcHpcEditor.from_file(g1_bc)
        conv_ref = ed_ref.convert_and_prepare(march=march, assert_zero_hbtl=False)
        ed_g1 = QatBcHpcEditor.from_file(g1_bc)
        st_e0 = ed_g1.apply_e0_graph_passes()
        conv_g1 = ed_g1.convert_and_prepare(march=march, assert_zero_hbtl=False)
        QatBcHpcEditor.assert_same_io_signature(conv_ref, conv_g1)
        print(f"[test_graph_passes G1+G2] PASS stats={st_e0}")

    if g4_bc:
        ed_g4 = QatBcHpcEditor.from_file(g4_bc)
        st_e1 = ed_g4.apply_e1_graph_passes(commute_resize_conv=True)
        assert st_e1["g4_resize_conv1x1"]["commuted_count"] >= 1
        conv_g4 = ed_g4.convert_and_prepare(march=march, assert_zero_hbtl=False)
        assert conv_g4 is not None
        print(f"[test_graph_passes G4] PASS stats={st_e1}")

    if ref_bc and ref_hbm:
        from hbdk4.compiler import convert as hbdk_convert

        elf_rep = inspect_hbm_elf_payload(ref_hbm)
        assert elf_rep["total_bytes"] > 0
        cm = hbdk_convert(load(ref_bc), march)
        align_rep = align_io_to_reference_hbm(cm, ref_hbm)
        assert align_rep["exact_input_match"], f"Input contract mismatch: {align_rep}"
        assert align_rep["exact_output_match"], f"Output contract mismatch: {align_rep}"
        print(
            f"[test_ref_hbm_align] PASS graph={align_rep['graph_name']} "
            f"ver={align_rep['ref_toolkit_version']}"
        )
        # Also verify full-graph NHWC block-HPC SSA dominance when 4D constant weights sit after first_op
        ed_blk = QatBcHpcEditor.from_file(ref_bc)
        conv_cnt = sum(1 for o in ed_blk.ops if o.name in ("hbir.conv", "hbir.conv2d"))
        if 4 <= conv_cnt <= 200:
            ed_blk.canonicalize_nhwc_4d()
            ops_now = ed_blk.ops
            warp_set = ed_blk.find_warp_branch_ops(set(ops_now[:-1]))
            eligible_idxs = [
                i
                for i, op in enumerate(ops_now[:-1])
                if op not in warp_set
                and op not in ed_blk._created_boundary_ops
                and op.name not in ("hbir.warp", "hbir.grid_sample", "hbir.softmax", "hbir.info")
                and "hpc_indicator" not in op.name
            ]
            raw_blocks = partition_into_l1m_blocks(eligible_idxs, ops_now, max_convs_per_block=12)
            block_op_sets = [{ops_now[i] for i in blk} for blk in raw_blocks]
            for b_idx, b_set in enumerate(block_op_sets):
                ed_blk.wrap_region(
                    HpcRegionSpec(
                        name=f"test_blk_{b_idx}",
                        predicate=lambda _i, o, s=b_set: o in s,
                        memory=MemorySpace.L1M,
                        auto_trim_dangling_pre_process=True,
                    )
                )
            assert ed_blk.module.module.operation.verify(), "Full-graph block-HPC failed SSA dominance verify()"
            print(f"[test_full_block_hpc_dominance] PASS blocks={len(raw_blocks)}")


def test_v34_l1m_analyzer_and_streamlined_search(sample_bc: str) -> None:
    """Verify v3.4 tri-source L1M Occupancy analyzer, baseline L2M lock, warm-cache-first priming, and tiling=[(1,1)] guardrails."""
    from l1m_occupancy_analyzer import (
        audit_deployment_l2m_quota,
        classify_spill_and_prescribe,
        compute_no_halo_closed_loop_tiling,
        run_tri_source_l1m_analysis,
    )
    from fast_hpc_search import (
        build_parser as build_search_parser,
        build_pruned_candidates,
        split_warm_cache_primers,
    )
    from apply_full_recipe import build_parser as build_apply_parser
    from qat_bc_hpc_editor import is_spatial_splitting_tiling

    # 1. Halo tiling guardrail & non-splitting sentinel tiling=[(1, 1)]
    assert not is_spatial_splitting_tiling(None)
    assert not is_spatial_splitting_tiling([(1, 1)])
    assert is_spatial_splitting_tiling([(1, 2)])
    assert is_spatial_splitting_tiling([(-3, 32)])

    n_blk, st_blk = compute_no_halo_closed_loop_tiling(n_cur=16, l1m_max_mb=3.4, has_halo_conv=True)
    assert n_blk is None and st_blk == "BLOCKED_SPATIAL_HALO_CONV"
    n_ok, st_ok = compute_no_halo_closed_loop_tiling(n_cur=16, l1m_max_mb=3.4, has_halo_conv=False, target_l1m_mb=6.8)
    assert n_ok == 8 and st_ok == "OK_NO_HALO_SCALED"

    # 2. Deployment L2M quota lock audit ([12, 0, 0, 12] MiB UCP boot layout)
    q_ok = audit_deployment_l2m_quota(configured_l2m_mb=12.0, target_deploy_l2m_mb=12.0, observed_l2m_peak_mb=11.5)
    assert q_ok["compliant"] and q_ok["status"] == "MATCHED_DEPLOY_QUOTA"
    q_none = audit_deployment_l2m_quota(configured_l2m_mb=None, target_deploy_l2m_mb=12.0)
    assert not q_none["compliant"] and q_none["status"] == "MISMATCH_UNBOUNDED_NONE"
    q_mis = audit_deployment_l2m_quota(configured_l2m_mb=6.0, target_deploy_l2m_mb=12.0)
    assert not q_mis["compliant"] and q_mis["status"] == "UNDER_DEPLOY_QUOTA"

    # 3. 4-class L1M spill prescription routing (v3.4: no .hbo staging in default prescription)
    p_hard = classify_spill_and_prescribe("m.attn", 4.0, 2.0, True, False, 10)
    assert p_hard["category"] == "HARD_ZONE_OPERATOR_FUSION"
    p_skip = classify_spill_and_prescribe("m.enc", 4.2, 5.0, False, True, 120)
    assert p_skip["category"] == "LONG_SKIP_TO_L2M"
    p_tile = classify_spill_and_prescribe("m.pw", 3.4, 3.0, False, False, 15, n_cur_tiles=12)
    assert p_tile["category"] == "BYPASS_OR_NO_HALO_TILING" and p_tile["recipe_hint"]["memory"] == "L1M"
    p_short = classify_spill_and_prescribe("m.conv", 4.5, 4.0, False, True, 20)
    assert p_short["category"] == "SHORT_CHAIN_BREAK" and p_short["recipe_hint"]["memory"] == "L1M"
    assert "stage_hbo" not in p_short["action"] and "hbo" not in p_short["recipe_hint"]["lever"]

    # 4. End-to-end tri-source analyzer
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        mock_occ = os.path.join(td, "mock_occ.json")
        with open(mock_occ, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "bin_us": 50,
                    "summary": {
                        "label": "unit_test",
                        "latency_us": 1000.0,
                        "l1m_cap_mb": 8.0,
                        "l2m_cap_mb": 12.0,
                        "l1m_avg_mb": 3.8,
                        "l1m_p95_mb": 6.1,
                        "l1m_peak_mb": 7.5,
                        "l2m_avg_mb": 4.0,
                        "l2m_peak_mb": 9.0,
                    },
                    "curves": {
                        "l1m_max": [4.2, 6.9],
                        "ddr_st_act": [10.0, 5.0],
                        "l2m_max": [8.0, 9.0],
                        "l2m_ld": [12.0, 8.0],
                        "l2m_st": [6.0, 4.0],
                    },
                    "segments": [],
                },
                f,
            )
        rep = run_tri_source_l1m_analysis(
            qat_bc_path=sample_bc,
            occ_path=mock_occ,
            target_deploy_l2m_mb=12.0,
        )
        assert rep["schema_version"] == "3.2"
        assert rep["l2m_quota_audit"]["compliant"]

    # 5. CLI defaults (v3.6): decoupled --enable-graph-passes=False, baseline L2M locked, enable_hpc=True, warm_cache_first=True
    sp = build_search_parser()
    s_args = sp.parse_args(["--bc", sample_bc, "--out-dir", "/tmp/v36_test_out", "--max-l2m-mb", "12", "--sweep-lg", "60"])
    assert s_args.enable_graph_passes is False, "v3.6: algebraic passes belong to bpu-qat-bc-equiv-opt"
    assert s_args.enable_hpc is True
    assert s_args.warm_cache_first is True
    assert s_args.keep_default_lg_hpc is False
    assert s_args.enable_merge_layer is False
    assert s_args.max_time_per_fc is None
    assert s_args.l1m_prescription is None
    assert s_args.include_l2m_none is False
    assert s_args.include_l2m_spec_only is False
    assert s_args.print_l2m_search_report is False

    cands_default = build_pruned_candidates(s_args)
    assert all(not c.get("max_l2m_size_none") for c in cands_default), "Default search must not vary max_l2m_size"
    assert all(not c.get("alloc_l2m_only_for_specified") for c in cands_default), "Default search must not enable specOnly"
    # With --sweep-lg 60, manual HpcContext candidates defer onto lg=60 bucket (no duplicate default-lg 02_* bucket)
    assert not any(c["name"].startswith("02_") for c in cands_default), cands_default
    l1m_cands = [c for c in cands_default if "l1m_t11" in c["name"]]
    if l1m_cands:
        assert l1m_cands[0]["max_layer_group_size"] == 60, l1m_cands[0]
        assert l1m_cands[0]["regions"][0].get("tiling") == [(1, 1)], l1m_cands[0]
        assert l1m_cands[0]["regions"][0].get("in_layout") == "LsAny", l1m_cands[0]
        assert l1m_cands[0]["regions"][0].get("out_layout") == "Ls16WxC", l1m_cands[0]

    # Prebuilt --baseline-hbm skips 00_base compilation
    with tempfile.NamedTemporaryFile(suffix=".hbm", delete=False) as tf_base:
        tf_base.write(b"fake_hbm")
        fake_base = tf_base.name
    try:
        s_args_reuse = sp.parse_args([
            "--bc", sample_bc, "--out-dir", "/tmp/v35_test_out", "--max-l2m-mb", "12",
            "--sweep-lg", "60", "--baseline-hbm", fake_base,
        ])
        cands_reuse = build_pruned_candidates(s_args_reuse)
        assert not any(c["name"] == "00_base" for c in cands_reuse), cands_reuse
    finally:
        os.remove(fake_base)

    # Opt-in L2M spec-only flag adds candidate only when explicitly specified
    s_args_opt = sp.parse_args([
        "--bc", sample_bc, "--out-dir", "/tmp/v35_test_out", "--max-l2m-mb", "12",
        "--sweep-lg", "60", "--include-l2m-spec-only",
    ])
    cands_opt = build_pruned_candidates(s_args_opt)
    assert any(c.get("alloc_l2m_only_for_specified") for c in cands_opt)

    # 6. Warm-cache-first bucket primer splitting
    mock_tasks = [
        {"variant": {"name": "00_base", "kind": "base"}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": None, "max_l2m_bytes": 12582912},
        {"variant": {"name": "02_hpc_a", "kind": "hpc"}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": None, "max_l2m_bytes": 12582912},
        {"variant": {"name": "02b_hpc_b", "kind": "hpc"}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": None, "max_l2m_bytes": 12582912},
        {"variant": {"name": "05_e0_lg60", "kind": "base", "max_layer_group_size": 60}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": None, "max_l2m_bytes": 12582912},
        {"variant": {"name": "05c_hpc_lg60", "kind": "hpc", "max_layer_group_size": 60}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": None, "max_l2m_bytes": 12582912},
    ]
    primers, warm_rest = split_warm_cache_primers(mock_tasks)
    assert [t["variant"]["name"] for t in primers] == ["00_base", "05_e0_lg60"], primers
    assert [t["variant"]["name"] for t in warm_rest] == ["02_hpc_a", "02b_hpc_b", "05c_hpc_lg60"], warm_rest

    # 7. apply_full_recipe & scan_and_slice_bc CLI defaults: forbid post-convert edit, baseline L2M lock, loo-ablate
    ap_apply = build_apply_parser()
    a_args = ap_apply.parse_args(["apply", "--bc", sample_bc, "--recipe", "r.json", "--out-qat", "o.bc"])
    assert a_args.forbid_post_convert_edit is True
    assert a_args.enable_hpc is True
    assert a_args.enable_graph_passes is False
    assert a_args.debug is None
    assert a_args.max_l2m_size_none is False
    assert a_args.alloc_l2m_only_for_specified is False
    assert a_args.print_l2m_search_report is False
    loo_args = ap_apply.parse_args(["loo-ablate", "--bc", sample_bc, "--recipe", "r.json", "--out-dir", "/tmp/loo"])
    assert loo_args.forbid_post_convert_edit is True

    from scan_and_slice_bc import build_parser as build_scan_parser

    sl_args = build_scan_parser().parse_args(["slice", "--bc", sample_bc, "--begin", "0", "--end", "10", "--out", "s.bc"])
    assert sl_args.forbid_post_convert_edit is True

    # 8. Confirm deprecated stage_hbo_pipeline.py is removed from skill scripts
    assert not os.path.exists(os.path.join(SCRIPT_DIR, "stage_hbo_pipeline.py")), (
        "stage_hbo_pipeline.py should be removed from default skill scripts"
    )
    print("[test_v34_l1m_analyzer_and_streamlined_search] PASS (v3.5 decoupled defaults + L2M lock + lg60 bucket + baseline reuse + no .hbo)")


def test_l2m_buffer_reuse_and_marginal_quota_sim() -> None:
    """Arrange-Act-Assert unit test for per-buffer L2M load_ratio and 4M/6M/8M/12M marginal yield curve."""
    from l1m_occupancy_analyzer import audit_l2m_buffer_reuse_and_marginal_quotas

    mib = 1024 * 1024
    lat_us = 64000.0
    events = [
        # Buffer 0 at [0..4 MiB): written once (4 MiB), read 96 times (384 MiB) -> load_ratio=96.0
        {"t_s": 100.0, "t_e": 150.0, "is_w": True, "addr": 0, "inner": 4 * mib, "outer": 1, "stride": 4 * mib, "tot_b": 4 * mib, "layer": "dit.mask_scalar_mul"},
    ]
    for k in range(96):
        events.append({
            "t_s": 200.0 + k * 400.0,
            "t_e": 210.0 + k * 400.0,
            "is_w": False,
            "addr": 0,
            "inner": 4 * mib,
            "outer": 1,
            "stride": 4 * mib,
            "tot_b": 4 * mib,
            "layer": "dit.mask_scalar_mul",
        })
    # Buffer 1 at [4..6 MiB): written once (2 MiB), read 80 times (160 MiB) -> load_ratio=80.0
    events.append({
        "t_s": 120.0, "t_e": 160.0, "is_w": True, "addr": 4 * mib, "inner": 2 * mib, "outer": 1, "stride": 2 * mib, "tot_b": 2 * mib, "layer": "tf.warp_grid",
    })
    for k in range(80):
        events.append({
            "t_s": 300.0 + k * 450.0,
            "t_e": 310.0 + k * 450.0,
            "is_w": False,
            "addr": 4 * mib,
            "inner": 2 * mib,
            "outer": 1,
            "stride": 2 * mib,
            "tot_b": 2 * mib,
            "layer": "tf.warp_grid",
        })
    # Buffer 2 at [6..12 MiB): single-use pass-through (6 MiB write + 6 MiB read -> load_ratio=1.0)
    events.append({
        "t_s": 140.0, "t_e": 190.0, "is_w": True, "addr": 6 * mib, "inner": 6 * mib, "outer": 1, "stride": 6 * mib, "tot_b": 6 * mib, "layer": "bev.single_use_feat",
    })
    events.append({
        "t_s": 42000.0, "t_e": 42100.0, "is_w": False, "addr": 6 * mib, "inner": 6 * mib, "outer": 1, "stride": 6 * mib, "tot_b": 6 * mib, "layer": "bev.single_use_feat",
    })

    rep = audit_l2m_buffer_reuse_and_marginal_quotas(
        l2m_events=events,
        l2m_cap_mb=12.0,
        latency_us=lat_us,
        quotas_mb=(4.0, 6.0, 8.0, 12.0),
    )
    assert rep["n_write_lifetimes"] == 3, rep
    assert rep["load_ratio_hist"]["0.9_1.1_single_use"] == 1, rep
    assert rep["load_ratio_hist"]["ge_2.0_reuse"] == 2, rep
    assert abs(rep["total_store_mib"] - 12.0) < 1e-3, rep
    assert abs(rep["total_load_mib"] - 550.0) < 1e-3, rep

    curve_by_q = {row["quota_mb"]: row for row in rep["marginal_quota_curve_reuse"]}
    assert abs(curve_by_q[4.0]["kept_traffic_mib"] - 388.0) < 1e-2, curve_by_q[4.0]
    assert abs(curve_by_q[6.0]["kept_traffic_mib"] - 550.0) < 1e-2, curve_by_q[6.0]
    assert abs(curve_by_q[12.0]["kept_traffic_mib"] - 562.0) < 1e-2, curve_by_q[12.0]
    assert curve_by_q[6.0]["marginal_yield_gbps_per_mb"] >= 1.0, curve_by_q[6.0]
    assert curve_by_q[12.0]["marginal_yield_gbps_per_mb"] < 0.2, curve_by_q[12.0]
    assert rep["recommended_ucp_sweet_spot_mb"] == 6.0, rep
    print("[test_l2m_buffer_reuse_and_marginal_quota_sim] PASS (load_ratio + 4/6/8/12M marginal yield sweet-spot)")


def test_v34_tiling_sentinel_and_3d_token_guard(sample_bc: str, march: str) -> None:
    """Verify non-splitting `tiling=[(1, 1)]` passes halo guardrails on 3x3 conv slices and lowers cleanly."""
    from qat_bc_hpc_editor import has_spatial_halo_conv

    ed = QatBcHpcEditor.from_file(sample_bc)
    ed.canonicalize_nhwc_4d()
    ops = ed.ops
    warp_set = ed.find_warp_branch_ops(set(ops[:-1]))
    idxs = [
        i
        for i, op in enumerate(ops[:-1])
        if op not in warp_set
        and op not in ed._created_boundary_ops
        and op.name not in ("hbir.warp", "hbir.grid_sample", "hbir.softmax", "hbir.info")
    ]
    if not idxs:
        print("[test_v34_tiling_sentinel_and_3d_token_guard] SKIP (no eligible ops)")
        return

    # Non-splitting sentinel [(1, 1)] must pass even when 3x3 halo conv is present
    b = ed.wrap_region(
        HpcRegionSpec(
            name="sentinel_t11_test",
            op_indices=tuple(idxs),
            in_layout=Layout.Ls16WxC,
            out_layout=Layout.Ls16WxC,
            tiling=[(1, 1)],
            memory=MemorySpace.L1M,
        )
    )
    assert b.op_count > 0
    conv_m = ed.convert_and_prepare(march=march, assert_zero_hbtl=True)
    fusions = QatBcHpcEditor.inspect_fusions(conv_m)
    assert any("1" in f.get("tilingNum", "") for f in fusions), f"Expected tilingNum=[1] in {fusions}"

    # Real spatial splitting [(1, 2)] must still be rejected on 3x3 halo conv regions
    ed2 = QatBcHpcEditor.from_file(sample_bc)
    if has_spatial_halo_conv(ed2.ops[:-1]):
        caught = False
        try:
            ed2.wrap_region(
                HpcRegionSpec(
                    name="bad_split_12",
                    op_indices=tuple(range(len(ed2.ops) - 1)),
                    tiling=[(1, 2)],
                )
            )
        except ValueError as exc:
            caught = "halo" in str(exc).lower()
        assert caught, "Expected halo tiling guardrail to reject spatial splitting tiling=[(1, 2)]"
    # 3D token Generic HpcContext guard check (if --token3d-bc supplied)
    print(f"[test_v34_tiling_sentinel_and_3d_token_guard] PASS (tiling=[(1,1)] lowered cleanly; [(1,2)] blocked on halo)")


def test_v34_3d_token_generic_guard(token3d_bc: str) -> None:
    """Verify 3D token non-Conv regions are rejected under Generic HpcContext."""
    from qat_bc_hpc_editor import is_token_3d_generic_region, parse_mod_name

    ed = QatBcHpcEditor.from_file(token3d_bc)
    ops = ed.ops[:-1]
    ln_idxs = [i for i, o in enumerate(ops) if "attn_norm" in parse_mod_name(o) or "mlp_norm" in parse_mod_name(o)]
    assert ln_idxs, f"Expected norm ops in {token3d_bc}"
    # Select the first single norm block (rank-3 activation, rank-1 const weights)
    first_mod = parse_mod_name(ops[ln_idxs[0]])
    blk_idxs = [i for i, o in enumerate(ops) if parse_mod_name(o) == first_mod]
    assert is_token_3d_generic_region([ops[i] for i in blk_idxs]), "Expected 3D token norm block to be flagged"
    caught = False
    try:
        ed.wrap_region(HpcRegionSpec(name="bad_3d_generic", op_indices=tuple(blk_idxs)))
    except ValueError as exc:
        caught = "3d token" in str(exc).lower()
    assert caught, "Expected 3D token Generic HpcContext guardrail to raise ValueError"
    print(f"[test_v34_3d_token_generic_guard] PASS (blocked Generic wrap on 3D token region '{first_mod}')")


def test_v35_delta_fallback_loo_and_auto_warning(sample_bc: str) -> None:
    """Verify v3.5 debug=False delta hwperf-log fallback, LOO ablation planner, and MemorySpace.Auto warning."""
    import warnings as _warnings
    from apply_full_recipe import _extract_module_union, plan_loo_ablation_variants

    # 1. debug=False perf JSON (`details: []`) auto-falls back to sibling hwperf log for 7-unit busy delta
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        perf_p = os.path.join(td, "model.json")
        log_p = os.path.join(td, "r1_hwperf.core_0.log")
        with open(perf_p, "w", encoding="utf-8") as fh:
            json.dump({"perf": {"latency (us)": 100.0}, "details": []}, fh)
        with open(log_p, "w", encoding="utf-8") as fh:
            fh.write(
                "ReportJobId130 1000\n"
                "Load0Start 1000\nLoad0End 31000\n"
                "Tae0Start 11000\nTae0End 91000\n"
                "Vpu0Start 51000\nVpu0End 101000\n"
            )
        tot_us, mods, units, src = _extract_module_union(perf_p, depth=3)
        assert abs(tot_us - 100.0) < 1e-2, (tot_us, src)
        assert mods == {}
        assert "hwperf_log_fallback" in src, src
        assert abs(units["LOAD"] - 30.0) < 0.1, units
        assert abs(units["TAE"] - 80.0) < 0.1, units
        assert abs(units["VPU"] - 50.0) < 0.1, units

    # 2. LOO ablation planner
    recipe_mock = {"regions": [{"name": "bev_a"}, {"name": "bev_b"}, {"name": "head_c"}]}
    loo_vars = plan_loo_ablation_variants(recipe_mock)
    assert [v["name"] for v in loo_vars] == [
        "loo_00_all_regions",
        "loo_01_drop_bev_a",
        "loo_02_drop_bev_b",
        "loo_03_drop_head_c",
        "loo_04_drop_all_regions",
    ], loo_vars
    assert loo_vars[2]["skip_regions"] == ["bev_b"]
    assert loo_vars[-1]["skip_regions"] == ["bev_a", "bev_b", "head_c"]

    # 3. MemorySpace.Auto emits UserWarning + tiling_by_idx works
    ed = QatBcHpcEditor.from_file(sample_bc)
    ed.canonicalize_nhwc_4d()
    ops = ed.ops
    warp_set = ed.find_warp_branch_ops(set(ops[:-1]))
    idxs = [
        i for i, op in enumerate(ops[:-1])
        if op not in warp_set and op not in ed._created_boundary_ops
        and op.name not in ("hbir.warp", "hbir.grid_sample", "hbir.softmax", "hbir.info")
    ]
    if idxs:
        with _warnings.catch_warnings(record=True) as caught_w:
            _warnings.simplefilter("always")
            ed.wrap_region(
                HpcRegionSpec(
                    name="auto_warn_test",
                    op_indices=tuple(idxs),
                    tiling_by_idx={0: [(1, 1)]},
                    memory=MemorySpace.Auto,
                )
            )
        assert any("MemorySpace.Auto" in str(w.message) for w in caught_w), (
            f"Expected MemorySpace.Auto UserWarning, got {[str(w.message) for w in caught_w]}"
        )
    print("[test_v35_delta_fallback_loo_and_auto_warning] PASS (debug=False 7-unit fallback + LOO planner + Auto warning + tiling_by_idx)")


def test_v36_gap_fixes(sample_bc: str) -> None:
    """Arrange-Act-Assert regression tests for v3.6 5-gap fixes:
    1) Full 10 Layout map + fusion_type vs loc_info decoupling
    2) Compiler remark parser + fd-level capture_compile_remarks
    3) Law 7 cross-module overlap BARRIER_RISK detection in scan_and_slice_bc
    4) Opt-in --enable-merge-layer / --max-time-per-fc & L1M prescription closed-loop
    """
    from fast_hpc_search import build_parser as build_search_parser, build_pruned_candidates, _task_cache_bucket
    from apply_full_recipe import build_parser as build_apply_parser
    from qat_bc_hpc_editor import (
        SUPPORTED_FUSION_TYPES,
        build_layout_map,
        build_memory_space_map,
        capture_compile_remarks,
        parse_compile_remarks,
    )
    from scan_and_slice_bc import _load_perf_module_stats

    # 1. Full 10 Layouts + 4 MemorySpaces + fusion_type enum set
    lay_map = build_layout_map()
    for expected in ("Ls16WxC", "Ls1W", "LsAllC", "LsAllH", "LsAllW", "LsAny", "LsMvOnC", "LsNone", "LsResize", "LsSlice"):
        assert expected in lay_map, f"Missing layout {expected} in {sorted(lay_map)}"
    mem_map = build_memory_space_map()
    assert {"L1M", "L2M", "Ddr", "Auto"}.issubset(mem_map.keys())
    assert {"Generic", "MLP", "QKV_PROJECTION", "GDN_GENERIC"}.issubset(SUPPORTED_FUSION_TYPES)

    # 2. Compiler remark parser & fd-level capture (C++ stderr simulation via os.write(2, ...))
    sample_log = (
        "remark: High performance Flash Attention Detected.\n"
        "remark: High performance Flash Attention Detected.\n"
        "remark: High performance QKV Projection Detected.\n"
        "remark: MLP split: MlpUp created.\n"
        "remark: Codegen Failed in b30fusion.generic\n"
        "remark: Perf Regression (cost +12%)\n"
    )
    parsed = parse_compile_remarks(sample_log)
    assert parsed["detected_counts"]["flash_attention"] == 2, parsed
    assert parsed["detected_counts"]["qkv_projection"] == 1, parsed
    assert parsed["detected_counts"]["mlp_up"] == 1, parsed
    assert parsed["unfolded_cnt"] == 2, parsed
    assert parsed["unfold_reasons"]["codegen_failed"] == 1 and parsed["unfold_reasons"]["perf_regression"] == 1

    def _fake_cpp_compile() -> str:
        os.write(2, b"remark: High performance Scaled Dot Product Attention Detected.\n")
        os.write(2, b"remark: Tiling generic op failed\n")
        return "ok_hbm"

    res, cap = capture_compile_remarks(_fake_cpp_compile)
    assert res == "ok_hbm"
    assert cap["detected_counts"].get("sdpa") == 1, cap
    assert cap["unfold_reasons"].get("tiling_failed") == 1, cap

    # 3. Law 7 cross-module overlap ratio & hetero TAE<->VPU overlap
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        perf_p = os.path.join(td, "overlap_perf.json")
        with open(perf_p, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "details": [
                        {"start_time (us)": 0.0, "working_time (us)": 100.0, "inst_type": "TAE", "source_layer_names": ['Mod:a.b.c']},
                        {"start_time (us)": 20.0, "working_time (us)": 80.0, "inst_type": "VPU", "source_layer_names": ['Mod:x.y.z']},
                        {"start_time (us)": 150.0, "working_time (us)": 50.0, "inst_type": "TAE", "source_layer_names": ['Mod:solo.m.n']},
                    ]
                },
                fh,
            )
        tot_us, stats = _load_perf_module_stats(perf_p, depth=3)
        assert tot_us == 150.0, tot_us
        assert abs(stats["a.b.c"]["overlap_ratio"] - 0.8) < 1e-3, stats["a.b.c"]
        assert abs(stats["a.b.c"]["hetero_overlap_ratio"] - 0.8) < 1e-3, stats["a.b.c"]
        assert stats["solo.m.n"]["overlap_ratio"] == 0.0, stats["solo.m.n"]

        # 4. L1M prescription closed-loop + opt-in --enable-merge-layer & cache bucket isolation
        from l1m_occupancy_analyzer import classify_spill_and_prescribe

        rx_p = os.path.join(td, "l1m_rx.json")
        rx_no_halo = classify_spill_and_prescribe(
            mod_prefix="net.pw",
            l1m_max_mb=3.4,
            spill_mib=4.0,
            has_hard_op=False,
            has_halo_conv=False,
            max_consumer_topo_distance=20,
            n_cur_tiles=8,
            valid_doing_ops=20,
        )
        rx_short = classify_spill_and_prescribe(
            mod_prefix="net.sc",
            l1m_max_mb=3.0,
            spill_mib=4.0,
            has_hard_op=False,
            has_halo_conv=True,
            max_consumer_topo_distance=10,
            n_cur_tiles=4,
            valid_doing_ops=60,
        )
        with open(rx_p, "w", encoding="utf-8") as fh:
            json.dump({"prescriptions": [rx_no_halo, rx_short]}, fh)
        sp = build_search_parser()
        s_args = sp.parse_args([
            "--bc", sample_bc, "--out-dir", td, "--max-l2m-mb", "12", "--sweep-lg", "60",
            "--enable-merge-layer", "--max-time-per-fc", "2500", "--l1m-prescription", rx_p,
        ])
        cands = build_pruned_candidates(s_args)
        rx_cand = next((c for c in cands if c["name"] == "04b_l1m_prescription"), None)
        assert rx_cand is not None and len(rx_cand["regions"]) == 2, cands
        expected_n_new = int(rx_no_halo["recipe_hint"]["tiling_n_new"])
        assert rx_cand["regions"][0]["tiling"] == [(1, expected_n_new)] and rx_cand["regions"][0]["in_layout"] == "LsAny"
        assert rx_cand["regions"][1]["tiling"] == [(1, 1)] and rx_cand["regions"][1]["memory"] == "L1M"
        ml_cand = next((c for c in cands if c["name"].startswith("06m_merge_layer")), None)
        assert ml_cand is not None and ml_cand.get("enable_merge_layer") is True

        b_no_ml = _task_cache_bucket({"variant": {"name": "a"}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": 60, "max_l2m_bytes": 0, "enable_merge_layer": False})
        b_ml = _task_cache_bucket({"variant": {"name": "b", "enable_merge_layer": True}, "enable_hpc": True, "balance": 100, "base_max_layer_group_size": 60, "max_l2m_bytes": 0, "enable_merge_layer": False})
        assert b_no_ml != b_ml, "enable_merge_layer must isolate its compile cache bucket"

        ap_apply = build_apply_parser()
        a_ml = ap_apply.parse_args([
            "apply", "--bc", sample_bc, "--recipe", "r.json", "--out-qat", "o.bc",
            "--enable-merge-layer", "--max-time-per-fc", "1500",
        ])
        assert a_ml.enable_merge_layer is True and a_ml.max_time_per_fc == 1500.0

    print("[test_v36_gap_fixes] PASS (10 Layouts + fusion_type + fd remarks + Law7 BARRIER_RISK + L1M prescription + merge_layer)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-bc", required=True, help="Any 4D QAT slice .bc")
    ap.add_argument("--warp-bc", default=None, help="Optional QAT slice .bc containing hbir.warp")
    ap.add_argument("--layernorm-bc", default=None, help="Optional QAT slice .bc containing 4D hbir.layernorm")
    ap.add_argument("--token3d-bc", default=None, help="Optional QAT slice .bc containing 3D token norm/MLP ops")
    ap.add_argument("--full-bc", default=None, help="Optional full-model QAT .bc for recipe integration test")
    ap.add_argument("--full-recipe", default=None, help="Optional recipe JSON for --full-bc")
    ap.add_argument("--g1-bc", default=None, help="Optional QAT .bc containing sibling 1x1 conv/linear groups")
    ap.add_argument("--g4-bc", default=None, help="Optional QAT .bc containing upsampling Resize2d -> 1x1 Conv")
    ap.add_argument("--ref-bc", default=None, help="Optional full-model QAT .bc to test --ref-hbm IO alignment")
    ap.add_argument("--ref-hbm", default=None, help="Optional deployment reference .hbm matching --ref-bc")
    ap.add_argument("--march", default="nash-p")
    args = ap.parse_args()

    test_adaptive_memory_and_block_partition(args.sample_bc)
    test_nhwc_wrap_and_roundtrip(args.sample_bc, args.march)
    test_slice_roundtrip(args.sample_bc, args.march)
    if args.warp_bc:
        test_forbidden_warp_guard(args.warp_bc)
    if args.layernorm_bc:
        test_layernorm_bit_exact(args.layernorm_bc, args.march)
    if args.token3d_bc:
        test_v34_3d_token_generic_guard(args.token3d_bc)
    if args.full_bc and args.full_recipe:
        test_full_recipe_integration(args.full_bc, args.full_recipe, args.march)
    test_graph_passes_and_ref_hbm(args.g1_bc, args.g4_bc, args.ref_bc, args.ref_hbm, args.march)
    test_v34_l1m_analyzer_and_streamlined_search(args.sample_bc)
    test_l2m_buffer_reuse_and_marginal_quota_sim()
    test_v34_tiling_sentinel_and_3d_token_guard(args.sample_bc, args.march)
    test_v35_delta_fallback_loo_and_auto_warning(args.sample_bc)
    test_v36_gap_fixes(args.sample_bc)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
