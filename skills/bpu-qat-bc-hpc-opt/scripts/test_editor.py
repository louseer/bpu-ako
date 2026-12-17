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


def test_v32_l1m_analyzer_and_stage_hbo(sample_bc: str, march: str) -> None:
    """Verify v3.2 tri-source L1M Occupancy analyzer + lossless stage `.hbo` `link` pipeline."""
    from l1m_occupancy_analyzer import (
        audit_deployment_l2m_quota,
        classify_spill_and_prescribe,
        compute_no_halo_closed_loop_tiling,
        run_tri_source_l1m_analysis,
    )
    from stage_hbo_pipeline import (
        compile_and_link_stages,
        partition_full_bc_into_stages,
        scan_narrow_waist_cuts,
    )

    # 1. Halo tiling guardrail & no-halo scaling formula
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

    # 3. 4-class L1M spill prescription routing
    p_hard = classify_spill_and_prescribe("m.attn", 4.0, 2.0, True, False, 10)
    assert p_hard["category"] == "HARD_ZONE_OPERATOR_FUSION"
    p_skip = classify_spill_and_prescribe("m.enc", 4.2, 5.0, False, True, 120)
    assert p_skip["category"] == "LONG_SKIP_TO_L2M"
    p_tile = classify_spill_and_prescribe("m.pw", 3.4, 3.0, False, False, 15, n_cur_tiles=12)
    assert p_tile["category"] == "BYPASS_OR_NO_HALO_TILING" and p_tile["recipe_hint"]["memory"] == "L1M"
    p_short = classify_spill_and_prescribe("m.conv", 4.5, 4.0, False, True, 20)
    assert p_short["category"] == "SHORT_CHAIN_BREAK" and p_short["recipe_hint"]["memory"] == "L1M"

    # 4. End-to-end tri-source analyzer + lossless 2-stage `.hbo` `link` & 0-byte simulator check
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

        conv_m = QatBcHpcEditor.from_file(sample_bc).convert_and_prepare(march=march, assert_zero_hbtl=True)
        conv_bc = os.path.join(td, "sample_conv.bc")
        save(conv_m, conv_bc)

        cut_scan = scan_narrow_waist_cuts(conv_bc, min_stage_ops=2, window_ops=4, top_k=5)
        assert cut_scan["top_narrow_waist_cuts"], f"Expected >=1 safe cut on {conv_bc}"
        cut_idx = cut_scan["top_narrow_waist_cuts"][0]["cut_op_idx"]

        stage_dir = os.path.join(td, "stages")
        manifest = partition_full_bc_into_stages(
            bc_path=conv_bc,
            cut_indices=[cut_idx],
            out_dir=stage_dir,
            verify_sim=True,
            sim_seed=101,
        )
        assert manifest["stage_count"] == 2
        assert manifest["simulator_verification"]["passed"]

        orig_cwd_test = os.getcwd()
        try:
            os.chdir(td)
            rel_linked_hbm = os.path.join("hbm_rel_out", "linked_staged.hbm")
            linked_rep = compile_and_link_stages(
                manifest_path=os.path.join("stages", "wiring_manifest.json"),
                out_hbm_path=rel_linked_hbm,
                march=march,
                stage_lgs=[4, 32],
                max_l2m_mb=12.0,
                jobs=8,
            )
            linked_hbm = os.path.join(td, rel_linked_hbm)
        finally:
            os.chdir(orig_cwd_test)
        assert linked_rep["linked_graphs"] == ["stage_0", "stage_1"]
        assert all(sc.get("residual_hbtl_ops", []) == [] for sc in linked_rep["stage_compiles"])
        assert os.path.isfile(linked_hbm) and os.path.getsize(linked_hbm) > 0
    print("[test_v32_l1m_analyzer_and_stage_hbo] PASS (L1M 4-class router + 0-byte 2-stage HBO link)")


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


def test_stage_hbo_cli_and_relative_path_guard() -> None:
    """Regression test for v3.2.1/v3.2.2: relative `--out-hbm` resolution before `os.chdir` + padding/0-CPU CLI flags."""
    import inspect
    from stage_hbo_pipeline import build_parser, compile_and_link_stages

    parser = build_parser()
    parsed = parser.parse_args([
        "compile-link",
        "--manifest", "rel_dir/wiring_manifest.json",
        "--out-hbm", "hbm/v32_staged.hbm",
        "--no-input-no-padding",
        "--no-output-no-padding",
        "--allow-cpu-ops",
    ])
    assert parsed.input_no_padding is False, parsed
    assert parsed.output_no_padding is False, parsed
    assert parsed.allow_cpu_ops is True, parsed

    src = inspect.getsource(compile_and_link_stages)
    idx_abs = src.find("abs_out_hbm = os.path.abspath(out_hbm_path)")
    idx_chdir = src.find("os.chdir(scratch_link)")
    assert idx_abs != -1 and idx_chdir != -1 and idx_abs < idx_chdir, (
        "Regression: abs_out_hbm must be resolved BEFORE os.chdir(scratch_link) to prevent hbdk-lld crash!"
    )
    assert "hbdk_link(hbo_objs, abs_out_hbm)" in src, "hbdk_link must receive pre-resolved abs_out_hbm"
    print("[test_stage_hbo_cli_and_relative_path_guard] PASS (v3.2.1/v3.2.2 relative --out-hbm & padding/0-CPU flags)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-bc", required=True, help="Any 4D QAT slice .bc")
    ap.add_argument("--warp-bc", default=None, help="Optional QAT slice .bc containing hbir.warp")
    ap.add_argument("--layernorm-bc", default=None, help="Optional QAT slice .bc containing 4D hbir.layernorm")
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
    if args.full_bc and args.full_recipe:
        test_full_recipe_integration(args.full_bc, args.full_recipe, args.march)
    test_graph_passes_and_ref_hbm(args.g1_bc, args.g4_bc, args.ref_bc, args.ref_hbm, args.march)
    test_v32_l1m_analyzer_and_stage_hbo(args.sample_bc, args.march)
    test_l2m_buffer_reuse_and_marginal_quota_sim()
    test_stage_hbo_cli_and_relative_path_guard()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
