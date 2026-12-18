#!/usr/bin/env python3
"""
apply_full_recipe.py — Stage 5 boundary-clean full-model QAT .bc integration &
module-level delta comparator.

Given a full-model QAT `.bc` and a declarative JSON recipe file, this CLI:
  1. Safely probes & validates the input QAT `.bc` before mutating.
  2. Hoists shared 4D NHWC input views (and rewrites sibling `hbir.slice`
     consumers) to eliminate full-model fanout L2M/DDR Spill regressions.
  3. Automatically splits scattered ModuleList prefixes (e.g. `input_proj.0..3`
     separated by 1900 Transformer decoder ops) into independent convex clusters
     so they never collide or fail closure convexity!
  4. Applies dominance-safe subregion Pure-NHWC canonicalization (preserving
     internal `activation_pre_process` ops while trimming only dangling exit
     `activation_pre_process` ops, and supporting 4D `hbir.layernorm` /
     `keepDim=true` reductions / `hbir.tile` / graceful NCHW island fallback).
  5. Accepts both `"in_layout"` / `"out_layout"` AND shorthand `"layout"` keys
     in recipe JSONs.
  6. Verifies exact IO signature parity, 0 CPU `hbtl`, MLIR SSA dominance,
     HBM size delta reporting, and top-level `max_layer_group_size` compilation
     with host load throttling.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _merge_intervals(ivs: List[Tuple[float, float]]) -> float:
    if not ivs:
        return 0.0
    s_ivs = sorted(ivs)
    total = 0.0
    cs, ce = s_ivs[0]
    for s, e in s_ivs[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            total += ce - cs
            cs, ce = s, e
    return total + (ce - cs)


def _adaptive_compile_jobs(requested_jobs: int) -> int:
    """Throttle compile threads automatically when shared dev host CPU load is high."""
    try:
        load1, _, _ = os.getloadavg()
        cpu_cnt = os.cpu_count() or 32
        if load1 > cpu_cnt * 0.75:
            throttled = max(4, min(requested_jobs, 8))
            if throttled < requested_jobs:
                print(
                    f"[apply_full_recipe] Shared host load1={load1:.1f} (cpus={cpu_cnt}) is high; "
                    f"throttling compile jobs {requested_jobs} -> {throttled}."
                )
            return throttled
    except Exception:
        pass
    return requested_jobs


def cmd_apply(args: argparse.Namespace) -> None:
    from hbdk4.compiler import compile as hbdk_compile, load, save
    from hbdk4.compiler.hpc import Layout, MemorySpace
    from qat_bc_hpc_editor import (
        HpcRegionSpec,
        QatBcHpcEditor,
        align_io_to_reference_hbm,
        check_bc_loadable_subprocess,
        choose_adaptive_hpc_memory,
        inspect_hbm_elf_payload,
        parse_mod_name,
        partition_into_l1m_blocks,
    )

    with open(args.recipe, "r", encoding="utf-8") as f:
        recipe = json.load(f)

    ok_probe, probe_msg = check_bc_loadable_subprocess(args.bc)
    if not ok_probe:
        raise RuntimeError(f"Input BC '{args.bc}' failed safe subprocess probe: {probe_msg}")

    orig_mod = load(args.bc)
    orig_fn = orig_mod.functions[0]
    ref_qat_in = [(x.name, str(x.type)) for x in orig_fn.flatten_inputs]
    ref_qat_out = [(x.name, str(x.type)) for x in orig_fn.flatten_outputs]

    ed = QatBcHpcEditor(orig_mod)
    report: Dict[str, Any] = {
        "input_bc": os.path.abspath(args.bc),
        "recipe": os.path.abspath(args.recipe),
        "graph_passes": {},
        "shared_nhwc": [],
        "regions": [],
    }

    # 0. Optional export-free Graph Passes (G1/G2 E0, G4 E1)
    run_e0_passes = bool(args.enable_graph_passes or recipe.get("e0_graph_passes", False))
    run_e1_passes = bool(args.allow_e1 or recipe.get("e1_graph_passes", False))
    if run_e0_passes:
        report["graph_passes"]["e0"] = ed.apply_e0_graph_passes()
    if run_e1_passes:
        report["graph_passes"]["e1"] = ed.apply_e1_graph_passes(commute_resize_conv=True)

    # 1. Shared 4D NHWC input view hoisting (op_idx sorted descending)
    shared_rules = list(recipe.get("shared_nhwc_producers", []))
    idx_rules = sorted([r for r in shared_rules if "op_idx" in r], key=lambda r: int(r["op_idx"]), reverse=True)
    name_rules = [r for r in shared_rules if "op_idx" not in r]
    for sh_cfg in idx_rules + name_rules:
        ops = ed.ops
        matched_val = None
        if "op_idx" in sh_cfg:
            matched_val = ops[int(sh_cfg["op_idx"])].results[0]
        else:
            sub = sh_cfg.get("mod_contains", "")
            op_name = sh_cfg.get("op_name", "")
            for op in reversed(ops):
                if op_name and op.name != op_name:
                    continue
                if sub and sub not in parse_mod_name(op):
                    continue
                if op.results and getattr(op.results[0].type, "rank", None) == 4:
                    matched_val = op.results[0]
                    break
        if matched_val is None:
            raise ValueError(f"shared_nhwc_producers rule matched 0 4D tensors: {sh_cfg}")
        st = ed.hoist_shared_nhwc_view(
            matched_val,
            rewrite_slice_consumers=bool(sh_cfg.get("rewrite_slice_consumers", True)),
        )
        report["shared_nhwc"].append({"rule": sh_cfg, "stats": st})

    lay_map = {
        "Ls16WxC": Layout.Ls16WxC,
        "LsResize": Layout.LsResize,
        "LsSlice": Layout.LsSlice,
        "LsAny": Layout.LsAny,
        "LsAllC": Layout.LsAllC,
        "LsAllH": Layout.LsAllH,
        "LsAllW": Layout.LsAllW,
        "Ls1W": Layout.Ls1W,
        "LsMvOnC": Layout.LsMvOnC,
        "LsNone": Layout.LsNone,
    }
    mem_map = {
        "L2M": MemorySpace.L2M,
        "L1M": MemorySpace.L1M,
        "Auto": MemorySpace.Auto,
        "Ddr": MemorySpace.Ddr,
    }

    max_l2m_bytes = int(args.max_l2m_mb * 1024 * 1024) if args.max_l2m_mb is not None else None
    adaptive_mem_str = choose_adaptive_hpc_memory(max_l2m_bytes)
    skip_region_names = {s.strip() for s in (args.skip_regions or "").split(",") if s.strip()}

    # 2. Apply each subregion recipe (automatically splitting scattered clusters & oversized blocks!)
    for r_cfg in recipe.get("regions", []):
        r_name = r_cfg["name"]
        if r_name in skip_region_names:
            report.setdefault("skipped_regions", []).append(r_name)
            continue
        prefixes = tuple(r_cfg.get("mod_prefixes", ()))
        excl_subs = tuple(r_cfg.get("exclude_substrings", ()))
        excl_ops = tuple(r_cfg.get("exclude_ops", ("hbir.warp", "hbir.grid_sample", "hbir.softmax")))

        default_lay = r_cfg.get("layout", "Ls16WxC")
        in_lay = lay_map[r_cfg.get("in_layout", default_lay)]
        out_lay = lay_map[r_cfg.get("out_layout", default_lay)]
        raw_mem_str = r_cfg.get("memory", "Adaptive")
        if raw_mem_str == "Adaptive" or (raw_mem_str == "L2M" and max_l2m_bytes is not None and max_l2m_bytes <= 0):
            eff_mem_str = adaptive_mem_str
        else:
            eff_mem_str = raw_mem_str
        mem_space = mem_map[eff_mem_str]
        tiling_raw = r_cfg.get("tiling")
        tiling_spec = [tuple(pair) for pair in tiling_raw] if tiling_raw else None

        do_hoist_warp = bool(r_cfg.get("hoist_warp", True))
        select_excl_ops = (
            tuple(x for x in excl_ops if x not in ("hbir.warp", "hbir.grid_sample"))
            if do_hoist_warp
            else excl_ops
        )
        initial_idxs = ed.select_ops_by_mod_prefixes(
            prefixes,
            include_const_deps=False,
            exclude_op_names=select_excl_ops,
            exclude_substrings=excl_subs,
        )
        if not initial_idxs:
            raise ValueError(f"Region '{r_name}' matched 0 ops")

        ops_snapshot = ed.ops
        if r_cfg.get("auto_split_clusters", True):
            raw_clusters = ed.split_into_contiguous_clusters(
                initial_idxs,
                ops_snapshot,
                max_unrelated_gap=int(r_cfg.get("max_cluster_gap", 32)),
            )
        else:
            raw_clusters = [initial_idxs]

        # Optionally split oversized clusters (> max_convs_per_block) into L1M-fit sub-blocks
        if r_cfg.get("block_partition", False):
            max_cpb = int(r_cfg.get("max_convs_per_block", 12))
            expanded_clusters: List[List[int]] = []
            for cl in raw_clusters:
                expanded_clusters.extend(partition_into_l1m_blocks(cl, ops_snapshot, max_convs_per_block=max_cpb))
            raw_clusters = expanded_clusters

        cluster_op_sets = [{ops_snapshot[i] for i in cl} for cl in raw_clusters]

        for cl_idx, target_ops in enumerate(cluster_op_sets):
            sub_name = r_name if len(cluster_op_sets) == 1 else f"{r_name}_c{cl_idx}"

            if r_cfg.get("nhwc", True):
                # Track ops inside `target_ops`: canonicalize_subregion_nhwc replaces NCHW ops
                # at the same InsertionPoint with new NHWC ops carrying identical Locations!
                ops_before = set(ed.ops)
                nhwc_stats = ed.canonicalize_subregion_nhwc(
                    target_ops,
                    allow_nchw_island_fallback=bool(r_cfg.get("allow_nchw_island_fallback", True)),
                )
                ops_after = ed.ops
                surviving_orig = [o for o in ops_after if o in target_ops]
                newly_rewritten = [
                    o
                    for o in ops_after
                    if o not in ops_before and o not in ed._created_boundary_ops
                ]
                active_cluster_set = set(surviving_orig) | set(newly_rewritten)
            else:
                nhwc_stats = {}
                active_cluster_set = {o for o in ed.ops if o in target_ops}

            warp_hoisted = 0
            if r_cfg.get("hoist_warp", True):
                ops_now = ed.ops
                warp_set = ed.find_warp_branch_ops(active_cluster_set)
                if warp_set:
                    warp_idxs = [i for i, o in enumerate(ops_now) if o in warp_set]
                    first_non_warp = next(
                        (i for i, o in enumerate(ops_now) if o in active_cluster_set and o not in warp_set),
                        None,
                    )
                    if first_non_warp is not None and min(warp_idxs) > first_non_warp:
                        ed.move_branch_before(warp_idxs, first_non_warp)
                        warp_hoisted = len(warp_idxs)

            ops_now = ed.ops
            warp_set_after = ed.find_warp_branch_ops(active_cluster_set)
            excl_op_set = set(excl_ops)
            idxs_wrap = [
                i
                for i, op in enumerate(ops_now)
                if op in active_cluster_set
                and op not in warp_set_after
                and op not in ed._created_boundary_ops
                and op.name not in excl_op_set
                and "hpc_indicator" not in op.name
            ]
            if not idxs_wrap:
                continue

            spec = HpcRegionSpec(
                name=sub_name,
                op_indices=tuple(idxs_wrap),
                in_layout=in_lay,
                out_layout=out_lay,
                tiling=tiling_spec,
                memory=mem_space,
                auto_trim_dangling_pre_process=bool(r_cfg.get("auto_trim_dangling_pre_process", True)),
                allow_forbidden_ops=bool(r_cfg.get("allow_forbidden_ops", False)),
                allow_dangling_pre_process=bool(r_cfg.get("allow_dangling_pre_process", False)),
                allow_halo_tiling=bool(r_cfg.get("allow_halo_tiling", False)),
            )
            boundary = ed.wrap_region(spec)
            report["regions"].append({
                "name": sub_name,
                "parent_region": r_name,
                "cluster_index": cl_idx,
                "cluster_total": len(cluster_op_sets),
                "nhwc_stats": nhwc_stats,
                "warp_hoisted": warp_hoisted,
                "boundary": boundary.__dict__,
            })

    # 3. Audit newly created boundary ops for bare loc(unknown) pollution
    unknown_locs = sum(
        1 for op in ed._created_boundary_ops if str(op.location).strip() == "loc(unknown)"
    )
    report["unknown_location_boundary_ops"] = unknown_locs

    os.makedirs(os.path.dirname(os.path.abspath(args.out_qat)), exist_ok=True)
    ed.save(args.out_qat)
    print(f"Saved integrated QAT BC -> {args.out_qat}")

    # 4. Verify QAT IO signature parity, then convert & verify 0-hbtl
    cand_qat_in = [(x.name, str(x.type)) for x in ed.module.functions[0].flatten_inputs]
    cand_qat_out = [(x.name, str(x.type)) for x in ed.module.functions[0].flatten_outputs]
    if cand_qat_in != ref_qat_in:
        raise AssertionError(f"QAT input signature mismatch:\n  ref={ref_qat_in}\n  cand={cand_qat_in}")
    if cand_qat_out != ref_qat_out:
        raise AssertionError(f"QAT output signature mismatch:\n  ref={ref_qat_out}\n  cand={cand_qat_out}")

    use_ref_io = bool(args.ref_hbm and args.align_ref_io and os.path.isfile(args.ref_hbm))
    nv12_cfg = recipe.get("nv12_preprocess")
    do_replace_idx = bool(args.replace_index_type or recipe.get("replace_index_type", False))
    forbid_post_convert = bool(
        args.forbid_post_convert_edit
        and recipe.get("forbid_post_convert_bc_edit", True)
    )
    report["forbid_post_convert_bc_edit"] = forbid_post_convert
    if use_ref_io:
        conv_m = ed.convert_and_prepare(
            march=args.march,
            remove_io_types=(),
            assert_zero_hbtl=False,
            auto_fix_hbtl_casts=False,
            replace_index_type=do_replace_idx,
        )
        report["io_alignment"] = align_io_to_reference_hbm(
            conv_m, args.ref_hbm, nv12_preprocess=nv12_cfg
        )
        from hbdk4.compiler import statistics

        stats_c = statistics(conv_m, expand_fusion=False)
        hbtl = [k for k in stats_c[0] if "hbtl" in k.lower()]
        if hbtl and not forbid_post_convert:
            from qat_bc_hpc_editor import eliminate_converted_hbtl_casts

            report["g3_hbtl_cast_fix"] = eliminate_converted_hbtl_casts(conv_m)
            stats_c = statistics(conv_m, expand_fusion=False)
            hbtl = [k for k in stats_c[0] if "hbtl" in k.lower()]
        if hbtl:
            raise RuntimeError(
                f"Unexpected CPU hbtl ops after convert + ref IO align: {hbtl} "
                f"(post-convert BC edits forbidden={forbid_post_convert}; resolve in pre-convert QAT BC via "
                "--replace-index-type or bpu-qat-bc-equiv-opt)"
            )
    else:
        conv_m = ed.convert_and_prepare(
            march=args.march,
            auto_fix_hbtl_casts=(not forbid_post_convert),
            replace_index_type=do_replace_idx,
        )

    if args.ref_conv_bc:
        QatBcHpcEditor.assert_same_io_signature(load(args.ref_conv_bc), conv_m)
    fusions = QatBcHpcEditor.inspect_fusions(conv_m)
    hpc_fusions = [
        f
        for f in fusions
        if (f.get("inputLayouts", "[]") not in ("", "[]"))
        or (f.get("outputLayouts", "[]") not in ("", "[]"))
    ]
    report["total_hbdk_fusions"] = len(fusions)
    report["hpc_fusion_count"] = len(hpc_fusions)
    report["hpc_fusions"] = hpc_fusions

    if args.out_conv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_conv)), exist_ok=True)
        save(conv_m, args.out_conv)
        print(f"Saved converted BC      -> {args.out_conv}")

    print(
        f"Verified: IO signature exact match | 0 CPU hbtl | "
        f"{len(hpc_fusions)} HPC hbdk.fusion ({len(fusions)} total) | unknown_boundary_loc={unknown_locs}"
    )

    # 5. Optional compile (with top-level max_layer_group_size + load-aware jobs + HBM size check)
    if args.out_hbm:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_hbm)), exist_ok=True)
        eff_jobs = _adaptive_compile_jobs(args.jobs)
        ckw: Dict[str, Any] = {
            "march": args.march,
            "opt": args.opt,
            "jobs": eff_jobs,
            "balance": args.balance,
            "debug": True,
            "enable_hpc": args.enable_hpc,
        }
        if args.input_no_padding:
            ckw["input_no_padding"] = True
        if args.output_no_padding:
            ckw["output_no_padding"] = True
        if args.max_l2m_mb is None and args.ref_hbm and os.path.isfile(args.ref_hbm) and not args.max_l2m_size_none:
            from qat_bc_graph_passes import inspect_reference_hbm

            ref_info = inspect_reference_hbm(args.ref_hbm)
            args.max_l2m_mb = float(ref_info.get("l2m_mib", 0.0))
            print(f"[l2m-lock] Auto-locked --max-l2m-mb={args.max_l2m_mb:g} MiB from --ref-hbm ({args.ref_hbm})")
        if args.max_l2m_mb is not None:
            ckw["max_l2m_size"] = int(args.max_l2m_mb * 1024 * 1024)
        if args.max_layer_group_size is not None:
            ckw["max_layer_group_size"] = args.max_layer_group_size
            os.environ["MAX_LAYER_GROUP_SIZE"] = str(args.max_layer_group_size)
        else:
            os.environ.pop("MAX_LAYER_GROUP_SIZE", None)
        if args.max_l2m_size_none:
            ckw["max_l2m_size"] = None
        if args.alloc_l2m_only_for_specified:
            ckw["alloc_l2m_only_for_specified"] = True
        if args.print_l2m_search_report:
            ckw["print_l2m_search_report"] = True
        if args.cache_dir:
            eff_cache_dir = os.path.abspath(args.cache_dir)
            if eff_cache_dir.startswith("/horizon-bucket/"):
                import hashlib, tempfile
                h_tag = hashlib.sha256(eff_cache_dir.encode()).hexdigest()[:10]
                eff_cache_dir = os.path.join(tempfile.gettempdir(), f"hbdk_cache_{os.getuid()}_{h_tag}")
            lg_tag = f"lg{args.max_layer_group_size}" if args.max_layer_group_size is not None else "lgdef"
            l2m_tag = (
                "l2mNone"
                if args.max_l2m_size_none
                else (f"l2m{ckw['max_l2m_size']}" if "max_l2m_size" in ckw else "l2mdef")
            )
            if args.alloc_l2m_only_for_specified:
                l2m_tag += "_specOnly"
            eff_cache_dir = os.path.join(
                eff_cache_dir, f"ehpc_{int(bool(args.enable_hpc))}_b{args.balance}_{lg_tag}_{l2m_tag}"
            )
            os.makedirs(eff_cache_dir, exist_ok=True)
            ckw["cache_mode"] = "enable"
            ckw["cache_path"] = eff_cache_dir
        import shutil as _shutil, tempfile as _tempfile
        prev_cwd = os.getcwd()
        with _tempfile.TemporaryDirectory(prefix="hbdk_scratch_") as scratch_dir:
            scratch_hbm = os.path.join(scratch_dir, os.path.basename(args.out_hbm))
            try:
                os.chdir(scratch_dir)
                hbdk_compile(load(args.out_conv) if args.out_conv else conv_m, scratch_hbm, **ckw)
            finally:
                try:
                    os.chdir(prev_cwd)
                except Exception:
                    pass
            os.makedirs(os.path.dirname(os.path.abspath(args.out_hbm)), exist_ok=True)
            _shutil.copyfile(scratch_hbm, args.out_hbm)
        elf_info = inspect_hbm_elf_payload(args.out_hbm)
        hbm_bytes = elf_info["total_bytes"]
        report["hbm_bytes"] = hbm_bytes
        report["hbm_mib"] = round(hbm_bytes / 1048576.0, 2)
        report["acu_payload_mib"] = elf_info.get("acu_payload_mib")
        report["debug_info_mib"] = elf_info.get("debug_info_mib")
        if args.ref_hbm and os.path.isfile(args.ref_hbm):
            ref_elf = inspect_hbm_elf_payload(args.ref_hbm)
            ref_b = ref_elf["total_bytes"]
            report["ref_hbm_bytes"] = ref_b
            report["hbm_size_delta_pct"] = round(100.0 * (hbm_bytes - ref_b) / max(ref_b, 1), 2)
            if elf_info.get("acu_payload_bytes") and ref_elf.get("acu_payload_bytes"):
                report["acu_payload_delta_pct"] = round(
                    100.0 * (elf_info["acu_payload_bytes"] - ref_elf["acu_payload_bytes"]) / max(ref_elf["acu_payload_bytes"], 1),
                    2,
                )
        print(
            f"Compiled HBM            -> {args.out_hbm} "
            f"({report['hbm_mib']} MiB, acu_payload={report.get('acu_payload_mib')} MiB, kwargs={ckw})"
        )

    if args.out_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
        with open(args.out_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved integration report-> {args.out_report}")


def _extract_module_union(perf_json: str, depth: int) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    with open(perf_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    details_raw = data.get("details") or []
    details = details_raw[0] if details_raw and isinstance(details_raw[0], list) else details_raw
    all_ivs: List[Tuple[float, float]] = []
    mod_ivs: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    unit_ivs: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    for row in details:
        st = row.get("start_time (us)", row.get("start_time"))
        wt = row.get("working_time (us)")
        et = row.get("end_time")
        if st is None:
            continue
        s = float(st)
        if wt is not None:
            e = s + float(wt)
        elif et is not None:
            e = float(et)
        else:
            continue
        if e <= s:
            continue
        all_ivs.append((s, e))
        it = str(row.get("inst_type", "")).upper()
        if it:
            unit_ivs[it].append((s, e))
        names = row.get("source_layer_names") or ["<no_mod>"]
        raw_list = names if isinstance(names, list) else [str(names)]
        for layer in raw_list:
            ls = str(layer)
            m_mod = re.search(r'"Mod"\s*:\s*"([^"]+)"', ls)
            if m_mod:
                mod = m_mod.group(1)
            elif "Mod:" in ls:
                mod = ls.split("Mod:")[-1].split(",")[0].strip().strip('"')
            else:
                mod = ls.strip().strip('"')
            key = ".".join(mod.split(".")[:depth]) if mod else "<no_mod>"
            mod_ivs[key].append((s, e))
    total_us = _merge_intervals(all_ivs)
    mod_u = {k: _merge_intervals(v) for k, v in mod_ivs.items()}
    unit_u = {k: _merge_intervals(v) for k, v in unit_ivs.items()}
    return total_us, mod_u, unit_u


def cmd_delta(args: argparse.Namespace) -> None:
    """Compare two hbdk4-perf JSONs by module union latency & 7-unit busy delta."""
    b_tot, b_mod, b_unit = _extract_module_union(args.base_perf, args.depth)
    c_tot, c_mod, c_unit = _extract_module_union(args.cand_perf, args.depth)

    print(f"=== Full-Model Perf Delta (depth={args.depth}) ===")
    print(f"Total union busy: {b_tot:.2f} -> {c_tot:.2f} us ({c_tot - b_tot:+.2f} us / {100.0*(c_tot-b_tot)/max(b_tot,1e-6):+.2f}%)")

    print("\n--- Unit Busy Delta (us) ---")
    for u in sorted(set(b_unit) | set(c_unit)):
        bv, cv = b_unit.get(u, 0.0), c_unit.get(u, 0.0)
        print(f"  {u:8s}: {bv:9.2f} -> {cv:9.2f} ({cv - bv:+8.2f} us)")

    diffs = []
    for m in set(b_mod) | set(c_mod):
        bv, cv = b_mod.get(m, 0.0), c_mod.get(m, 0.0)
        diffs.append({"mod": m, "base_us": round(bv, 2), "cand_us": round(cv, 2), "delta_us": round(cv - bv, 2)})
    diffs.sort(key=lambda x: abs(x["delta_us"]), reverse=True)

    print(f"\n--- Top {args.top} Module Union Latency Deltas ---")
    for item in diffs[: args.top]:
        print(f"  {item['delta_us']:+9.2f} us  ({item['base_us']:8.2f} -> {item['cand_us']:8.2f})  {item['mod']}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {"base_total_us": b_tot, "cand_total_us": c_tot, "delta_us": round(c_tot - b_tot, 2), "module_deltas": diffs},
                f,
                indent=2,
                ensure_ascii=False,
            )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Apply multi-region HpcContext recipe to a full QAT .bc & compare perf deltas.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_app = sub.add_parser("apply", help="Apply declarative JSON recipe to a full-model QAT .bc.")
    sp_app.add_argument("--bc", required=True, help="Baseline full-model QAT .bc")
    sp_app.add_argument("--recipe", required=True, help="Declarative JSON recipe file")
    sp_app.add_argument("--out-qat", required=True, help="Output modified full-model QAT .bc")
    sp_app.add_argument("--out-conv", default=None, help="Optional converted .bc path")
    sp_app.add_argument("--ref-conv-bc", default=None, help="Optional baseline converted .bc for converted IO parity check")
    sp_app.add_argument("--out-hbm", default=None, help="Optional compiled .hbm path")
    sp_app.add_argument("--ref-hbm", default=None, help="Optional baseline .hbm path for exact IO contract alignment & HBM size delta")
    sp_app.add_argument("--align-ref-io", dest="align_ref_io", action="store_true", default=True, help="Align IO dtypes/names to --ref-hbm when provided (default: True)")
    sp_app.add_argument("--no-align-ref-io", dest="align_ref_io", action="store_false")
    sp_app.add_argument("--cache-dir", default=None, help="Optional HBDK compile cache directory (`cache_mode='enable'`)")
    sp_app.add_argument("--enable-graph-passes", action="store_true", default=False, help="Run E0 Graph Passes (G1 sibling 1x1 fusion + G2 redundant op bypass)")
    sp_app.add_argument("--allow-e1", action="store_true", default=False, help="Run E1 Graph Passes (Pass G4 Resize2d<->1x1Conv)")
    sp_app.add_argument("--replace-index-type", action="store_true", default=False, help="Run module.replace_index_tensor_type() before convert() to eliminate si64 CPU fallback")
    sp_app.add_argument("--forbid-post-convert-edit", dest="forbid_post_convert_edit", action="store_true", default=True, help="Strictly forbid editing converted backend .bc after convert() (default: True)")
    sp_app.add_argument("--allow-post-convert-edit", dest="forbid_post_convert_edit", action="store_false", help="Explicitly opt into post-convert hbtl cast repair")
    sp_app.add_argument("--skip-regions", default=None, help="Comma-separated region names to skip for Leave-One-Out marginal ablation")
    sp_app.add_argument("--out-report", default=None, help="Optional integration JSON report")
    sp_app.add_argument("--march", default="nash-p")
    sp_app.add_argument("--opt", type=int, default=2)
    sp_app.add_argument("--balance", type=int, default=100)
    sp_app.add_argument("--jobs", type=int, default=16)
    sp_app.add_argument("--input-no-padding", action="store_true", default=False)
    sp_app.add_argument("--output-no-padding", action="store_true", default=False)
    sp_app.add_argument("--max-l2m-mb", type=float, default=None, help="Baseline max_l2m_size in MiB (auto-locked to --ref-hbm by default; 0 disables L2M)")
    sp_app.add_argument("--enable-hpc", dest="enable_hpc", action="store_true", default=True)
    sp_app.add_argument("--disable-hpc", dest="enable_hpc", action="store_false")
    sp_app.add_argument("--max-layer-group-size", type=int, default=None, help="Top-level HBDK4 kwarg (recommend single value 60)")
    sp_app.add_argument("--max-l2m-size-none", action="store_true", default=False, help="Explicit opt-in only: top-level max_l2m_size=None (disabled by default to keep L2M locked to baseline)")
    sp_app.add_argument("--alloc-l2m-only-for-specified", action="store_true", default=False, help="Explicit opt-in only: pass alloc_l2m_only_for_specified=True to hbdk4.compile() (disabled by default)")
    sp_app.add_argument("--print-l2m-search-report", action="store_true", default=False, help="Explicit opt-in only: pass print_l2m_search_report=True to hbdk4.compile() (disabled by default)")
    sp_app.set_defaults(func=cmd_apply)

    sp_del = sub.add_parser("delta", help="Compare module union latency & 7-unit busy delta between two perf JSONs.")
    sp_del.add_argument("--base-perf", required=True, help="Baseline hbdk4-perf decoded JSON")
    sp_del.add_argument("--cand-perf", required=True, help="Candidate hbdk4-perf decoded JSON")
    sp_del.add_argument("--depth", type=int, default=3, help="Module dot-prefix depth (default: 3)")
    sp_del.add_argument("--top", type=int, default=20, help="Top N changed modules (default: 20)")
    sp_del.add_argument("--out-json", default=None, help="Optional JSON output")
    sp_del.set_defaults(func=cmd_delta)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
