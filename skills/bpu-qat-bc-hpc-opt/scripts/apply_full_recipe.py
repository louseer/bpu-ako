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


_J6M_MARCH_TOKENS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga"})


def _is_j6m_march(march: Optional[str]) -> bool:
    norm = (march or "").strip().lower()
    return norm in _J6M_MARCH_TOKENS or norm.startswith(("nash-m", "nash_m", "b30g2", "b30ga"))


def _resolve_j6m_l2m_guard(
    march: Optional[str],
    max_l2m_mb: Optional[float],
    ref_hbm: Optional[str],
    max_l2m_size_none: bool = False,
) -> Tuple[Optional[float], bool]:
    """Enforce `max_l2m_mb = 0.0` on J6M (no physical L2M); leave J6P/J6H/S6P unchanged."""
    if not _is_j6m_march(march):
        return max_l2m_mb, max_l2m_size_none
    if max_l2m_mb is not None and float(max_l2m_mb) > 0.0:
        raise ValueError(
            f"J6M ({march}) has no physical L2M; --max-l2m-mb={max_l2m_mb} (> 0) is invalid. Use 0."
        )
    if max_l2m_size_none:
        print(f"[j6m-guard] J6M ({march}) has no physical L2M; overriding --max-l2m-size-none -> max_l2m_size=0")
    if max_l2m_mb is None and not (ref_hbm and os.path.isfile(ref_hbm)):
        return 0.0, False
    return max_l2m_mb, False


_FLAT_ARCH_CACHE_SUBDIRS = ("b30p", "b30h", "b30g2", "b30gua", "b30g", "b25", "b25e")

_FALLBACK_BARE_COMPILER_ENVS = frozenset({
    "ALLOW_ANY_TRANS_LAYOUT",
    "CODEGEN_DP_LOG_DUMP",
    "CODEGEN_ENABLE",
    "CODEGEN_INFO_DUMP",
    "CODEGEN_INFO_PATH",
    "CODEGEN_KEEP_PARTIAL_SIZE",
    "CODEGEN_MAX_TILING_NUM",
    "COMPRESS_ENABLE",
    "CORE_NUM",
    "DEV_HBM_MERGE_BPU_ENTRY_CALLS",
    "DEV_PRINT_UTIL",
    "DEV_SPLITINFO_DUMP",
    "DEV_SPLITINFO_PATH",
    "ESTIMATION_ENABLE",
    "MAX_LAYER_GROUP_SIZE",
    "MAX_SYNC_LAYERS",
    "MIX_SOFTMAX_DETECT",
    "MIX_SOFTMAX_VAE_RATIO",
    "MIX_SOFTMAX_VPU_RATIO",
})


def _known_bare_compiler_envs() -> frozenset:
    try:
        ako_scripts = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bpu-ako-ab", "scripts")
        )
        if os.path.isdir(ako_scripts) and ako_scripts not in sys.path:
            sys.path.insert(0, ako_scripts)
        from ako_contracts import KNOWN_BARE_COMPILER_ENVS

        return frozenset(KNOWN_BARE_COMPILER_ENVS)
    except Exception:
        return _FALLBACK_BARE_COMPILER_ENVS


def compute_compile_cache_bucket_name(
    *,
    march: str,
    opt: int,
    debug: bool,
    enable_hpc: bool,
    balance: int,
    max_layer_group_size: Optional[int],
    max_l2m_bytes: Optional[int],
    max_l2m_size_none: bool = False,
    alloc_l2m_only_for_specified: bool = False,
    enable_merge_layer: Optional[bool] = False,
    disable_broadcast_const_fold: bool = False,
    max_time_per_fc: Optional[float] = None,
    environ: Optional[Dict[str, str]] = None,
) -> str:
    """Shared R-04 HBDK compile-cache bucket name used by `apply_full_recipe.py` and `fast_hpc_search.py` (F-09)."""
    import hashlib as _hb

    march_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", (march or "nash-p").strip().lower()) or "nash-p"
    lg_tag = f"lg{int(max_layer_group_size)}" if max_layer_group_size is not None else "lgdef"
    l2m_tag = (
        "l2mNone"
        if max_l2m_size_none
        else (f"l2m{int(max_l2m_bytes)}" if max_l2m_bytes is not None else "l2mdef")
    )
    if alloc_l2m_only_for_specified:
        l2m_tag += "_specOnly"
    ml_tag = "_ml1" if enable_merge_layer is True else ("_ml0" if enable_merge_layer is False else "")
    bcf_tag = "_bcf0" if disable_broadcast_const_fold else ""
    mt_tag = f"_mt{int(round(float(max_time_per_fc)))}" if max_time_per_fc is not None else ""

    bare_envs = _known_bare_compiler_envs()
    env_src = os.environ if environ is None else environ
    active_env_items = sorted(
        (k.strip(), v.strip())
        for k, v in env_src.items()
        if str(v).strip() != ""
        and (
            k in bare_envs
            or k.startswith(("HBDK_", "DEV_B30_", "DEV_B30P_", "DEV_B30G_", "DEV_ENABLE_", "DEV_DISABLE_"))
        )
    )
    env_tag = (
        "_env" + _hb.sha256(json.dumps(active_env_items, separators=(",", ":")).encode()).hexdigest()[:8]
        if active_env_items
        else ""
    )
    return (
        f"m{march_tag}_o{int(opt)}_d{int(bool(debug))}_ehpc_{int(bool(enable_hpc))}"
        f"_b{int(balance)}_{lg_tag}_{l2m_tag}{ml_tag}{bcf_tag}{mt_tag}{env_tag}"
    )


def resolve_compile_cache_dir(cache_dir: str, bucket_name: str) -> str:
    """Resolve and create the HBDK cache directory with JuiceFS redirect and flat arch-cache compatibility."""
    import hashlib as _hb
    import tempfile as _tf

    eff_cache_dir = os.path.abspath(cache_dir)
    if eff_cache_dir.startswith("/horizon-bucket/"):
        h_tag = _hb.sha256(eff_cache_dir.encode()).hexdigest()[:10]
        eff_cache_dir = os.path.join(_tf.gettempdir(), f"hbdk_cache_{os.getuid()}_{h_tag}")
    bucket_dir = os.path.join(eff_cache_dir, bucket_name)
    has_flat_arch_cache = any(
        os.path.isdir(os.path.join(eff_cache_dir, sub))
        for sub in _FLAT_ARCH_CACHE_SUBDIRS
    )
    if has_flat_arch_cache and not os.path.isdir(bucket_dir):
        os.makedirs(eff_cache_dir, exist_ok=True)
        return eff_cache_dir
    os.makedirs(bucket_dir, exist_ok=True)
    return bucket_dir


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
    from qat_bc_hpc_editor import (
        HpcRegionSpec,
        QatBcHpcEditor,
        align_io_to_reference_hbm,
        build_layout_map,
        build_memory_space_map,
        capture_compile_remarks,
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

    lay_map = build_layout_map()
    mem_map = build_memory_space_map()

    eff_max_l2m_mb, eff_max_l2m_size_none = _resolve_j6m_l2m_guard(
        args.march, args.max_l2m_mb, args.ref_hbm, getattr(args, "max_l2m_size_none", False)
    )
    args.max_l2m_mb = eff_max_l2m_mb
    args.max_l2m_size_none = eff_max_l2m_size_none
    max_l2m_bytes = int(args.max_l2m_mb * 1024 * 1024) if args.max_l2m_mb is not None else None
    adaptive_mem_str = choose_adaptive_hpc_memory(max_l2m_bytes, march=args.march)
    skip_region_names = {s.strip() for s in (args.skip_regions or "").split(",") if s.strip()}

    # R-06: Auto-exempt regions overlapping `mac_shaped_prefixes.json` (reshaped non-spatial token prefixes)
    shaped_pfxs: List[str] = list(recipe.get("mac_shaped_prefixes") or [])
    sibling_shaped = getattr(args, "mac_shaped_prefixes", None) or os.path.join(
        os.path.dirname(os.path.abspath(args.bc)), "mac_shaped_prefixes.json"
    )
    if sibling_shaped and os.path.isfile(sibling_shaped):
        with open(sibling_shaped, encoding="utf-8") as _sfh:
            shaped_pfxs.extend((json.load(_sfh) or {}).get("prefixes") or [])
    shaped_pfxs = sorted({str(p).strip() for p in shaped_pfxs if str(p).strip()})
    if shaped_pfxs:
        report["mac_shaped_prefixes_exempted"] = shaped_pfxs

    # 2. Apply each subregion recipe (automatically splitting scattered clusters & oversized blocks!)
    for r_cfg in recipe.get("regions", []):
        r_name = r_cfg["name"]
        if r_name in skip_region_names:
            report.setdefault("skipped_regions", []).append(r_name)
            continue
        prefixes = tuple(r_cfg.get("mod_prefixes", ()))
        if shaped_pfxs and any(
            rp == sp or rp.startswith(sp + ".") or sp.startswith(rp + ".")
            for rp in prefixes
            for sp in shaped_pfxs
        ):
            report.setdefault("skipped_mac_shaped_regions", []).append(r_name)
            continue
        excl_subs = tuple(r_cfg.get("exclude_substrings", ()))
        excl_ops = tuple(r_cfg.get("exclude_ops", ("hbir.warp", "hbir.grid_sample", "hbir.softmax")))

        default_lay = r_cfg.get("layout", "Ls16WxC")
        in_lay = lay_map[r_cfg.get("in_layout", default_lay)]
        out_lay = lay_map[r_cfg.get("out_layout", default_lay)]
        in_layouts_by_idx = {
            int(k): lay_map[v] for k, v in (r_cfg.get("in_layouts_by_idx") or {}).items()
        }
        out_layouts_by_idx = {
            int(k): lay_map[v] for k, v in (r_cfg.get("out_layouts_by_idx") or {}).items()
        }
        raw_mem_str = r_cfg.get("memory", r_cfg.get("memory_space", "Adaptive"))
        if raw_mem_str == "Adaptive" or (raw_mem_str == "L2M" and max_l2m_bytes is not None and max_l2m_bytes <= 0):
            eff_mem_str = adaptive_mem_str
        else:
            eff_mem_str = raw_mem_str
        mem_space = mem_map[eff_mem_str]
        memory_by_idx = {
            int(k): mem_map[adaptive_mem_str if v == "Adaptive" else v]
            for k, v in (r_cfg.get("memory_by_idx") or {}).items()
        }
        tiling_raw = r_cfg.get("tiling")
        tiling_spec = [tuple(pair) for pair in tiling_raw] if tiling_raw else None
        tiling_output_idx = int(r_cfg.get("tiling_output_idx", 0))
        tiling_by_idx_raw = r_cfg.get("tiling_by_idx") or {}
        tiling_by_idx = {
            int(k): ([tuple(pair) for pair in v] if v else None)
            for k, v in tiling_by_idx_raw.items()
        }
        fusion_type = str(r_cfg.get("fusion_type", "Generic"))
        gdn_presplit = r_cfg.get("gdn_presplit")
        gdn_merge = r_cfg.get("gdn_merge")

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
                # Track surviving + newly rewritten ops directly from `ed._last_canonicalized_ops`
                # (captured BEFORE `op.erase()` runs, eliminating C++ MLIR pointer-reuse aliasing!).
                nhwc_stats = ed.canonicalize_subregion_nhwc(
                    target_ops,
                    allow_nchw_island_fallback=bool(r_cfg.get("allow_nchw_island_fallback", True)),
                )
                ops_after_set = set(ed.ops)
                if nhwc_stats.get("skipped_non_spatial_4d_region"):
                    active_cluster_set = {o for o in ops_after_set if o in target_ops}
                else:
                    active_cluster_set = {
                        o for o in ed._last_canonicalized_ops
                        if o in ops_after_set and o not in ed._created_boundary_ops
                    }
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
                fusion_type=fusion_type,
                gdn_presplit=gdn_presplit,
                gdn_merge=gdn_merge,
                in_layout=in_lay,
                out_layout=out_lay,
                in_layouts_by_idx=in_layouts_by_idx,
                out_layouts_by_idx=out_layouts_by_idx,
                tiling=tiling_spec,
                tiling_output_idx=tiling_output_idx,
                tiling_by_idx=tiling_by_idx,
                memory=mem_space,
                memory_by_idx=memory_by_idx,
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
    # F-04: CLI `--forbid-post-convert-edit` (default True) is authoritative; recipe JSON cannot silently weaken it.
    # Only explicit CLI `--allow-post-convert-edit` (`args.forbid_post_convert_edit is False`) permits post-convert repair.
    forbid_post_convert = bool(args.forbid_post_convert_edit)
    if forbid_post_convert and recipe.get("forbid_post_convert_bc_edit") is False:
        print(
            "[post-convert-guard] Ignoring recipe['forbid_post_convert_bc_edit']=False because CLI "
            "--forbid-post-convert-edit is active (pass --allow-post-convert-edit on CLI to override)."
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
    stop_before_compile = bool(getattr(args, "stop_before_compile", False))
    if stop_before_compile and not args.out_conv:
        raise ValueError("--stop-before-compile requires --out-conv so aligned converted .bc is persisted")
    report["stopped_before_compile"] = stop_before_compile

    if args.out_hbm and not stop_before_compile:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_hbm)), exist_ok=True)
        eff_jobs = _adaptive_compile_jobs(args.jobs)
        eff_debug = _resolve_compile_debug_flag(getattr(args, "debug", None), args.ref_hbm)
        ckw: Dict[str, Any] = {
            "march": args.march,
            "opt": args.opt,
            "jobs": eff_jobs,
            "balance": args.balance,
            "debug": eff_debug,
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
        args.max_l2m_mb, args.max_l2m_size_none = _resolve_j6m_l2m_guard(
            args.march, args.max_l2m_mb, args.ref_hbm, getattr(args, "max_l2m_size_none", False)
        )
        if _is_j6m_march(args.march):
            os.environ["DEV_ENABLE_L2M_WEIGHT"] = "0"
        if args.max_l2m_mb is not None:
            ckw["max_l2m_size"] = int(args.max_l2m_mb * 1024 * 1024)
        if args.max_layer_group_size is not None:
            ckw["max_layer_group_size"] = args.max_layer_group_size
            os.environ["MAX_LAYER_GROUP_SIZE"] = str(args.max_layer_group_size)
        else:
            os.environ.pop("MAX_LAYER_GROUP_SIZE", None)
        if getattr(args, "enable_merge_layer", None) is True:
            ckw["enable_merge_layer"] = True
        elif getattr(args, "enable_merge_layer", None) is False:
            ckw["enable_merge_layer"] = False
        if getattr(args, "disable_broadcast_const_fold", False):
            ckw["enable_broadcast_const_fold"] = False
        if getattr(args, "max_time_per_fc", None) is not None:
            ckw["max_time_per_fc"] = float(args.max_time_per_fc)
        if args.max_l2m_size_none:
            ckw["max_l2m_size"] = None
        if args.alloc_l2m_only_for_specified:
            ckw["alloc_l2m_only_for_specified"] = True
        if args.print_l2m_search_report:
            ckw["print_l2m_search_report"] = True
        if args.cache_dir:
            bucket_name = compute_compile_cache_bucket_name(
                march=args.march,
                opt=args.opt,
                debug=eff_debug,
                enable_hpc=bool(args.enable_hpc),
                balance=args.balance,
                max_layer_group_size=args.max_layer_group_size,
                max_l2m_bytes=ckw.get("max_l2m_size"),
                max_l2m_size_none=bool(args.max_l2m_size_none),
                alloc_l2m_only_for_specified=bool(args.alloc_l2m_only_for_specified),
                enable_merge_layer=getattr(args, "enable_merge_layer", None),
                disable_broadcast_const_fold=bool(getattr(args, "disable_broadcast_const_fold", False)),
                max_time_per_fc=getattr(args, "max_time_per_fc", None),
            )
            eff_cache_dir = resolve_compile_cache_dir(args.cache_dir, bucket_name)
            ckw["cache_mode"] = "enable"
            ckw["cache_path"] = eff_cache_dir
        import shutil as _shutil
        import tempfile as _tempfile
        prev_cwd = os.getcwd()
        compile_log_path = os.path.splitext(os.path.abspath(args.out_hbm))[0] + "_compile.log"
        with _tempfile.TemporaryDirectory(prefix="hbdk_scratch_") as scratch_dir:
            scratch_hbm = os.path.join(scratch_dir, os.path.basename(args.out_hbm))
            try:
                os.chdir(scratch_dir)
                _, compiler_remarks = capture_compile_remarks(
                    lambda: hbdk_compile(load(args.out_conv) if args.out_conv else conv_m, scratch_hbm, **ckw),
                    log_path=compile_log_path,
                )
            finally:
                try:
                    os.chdir(prev_cwd)
                except Exception:
                    pass
            os.makedirs(os.path.dirname(os.path.abspath(args.out_hbm)), exist_ok=True)
            _shutil.copyfile(scratch_hbm, args.out_hbm)
        report["compile_log"] = compile_log_path
        report["compiler_remarks"] = compiler_remarks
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


def _resolve_compile_debug_flag(debug_arg: Optional[bool], ref_hbm_path: Optional[str]) -> bool:
    """Resolve `compile(..., debug=...)`: honor explicit flag, else match `--ref-hbm` debug presence (default True)."""
    if debug_arg is not None:
        return bool(debug_arg)
    if ref_hbm_path and os.path.isfile(ref_hbm_path):
        from qat_bc_graph_passes import inspect_hbm_elf_payload

        elf = inspect_hbm_elf_payload(ref_hbm_path)
        dbg_b = elf.get("debug_info_bytes")
        if dbg_b is not None:
            return int(dbg_b) > 0
    return True


def _extract_json_summary_latency_us(data: Dict[str, Any]) -> float:
    """Read top-level BPU latency (us) from hbdk4-perf decoded JSON even when `details` is empty (`debug=False`)."""
    perf = data.get("perf") or data
    if isinstance(perf, list) and perf:
        perf = perf[0]
    if not isinstance(perf, dict):
        return 0.0
    for key in ("latency (us)", "BPU latency (us)", "total_time (us)", "latency_us"):
        v = perf.get(key)
        if isinstance(v, (int, float)) and float(v) > 0:
            return float(v)
    for k, v in perf.items():
        if "us" in str(k).lower() and isinstance(v, (int, float)) and float(v) > 0:
            return float(v)
    return 0.0


def _auto_find_hwperf_log(perf_json: str) -> Optional[str]:
    """Locate sibling `*.log` (`hbdk4-perf --enable-log`) next to a decoded perf JSON when available."""
    import glob as _glob

    parent = os.path.dirname(os.path.abspath(perf_json))
    cands = sorted(_glob.glob(os.path.join(parent, "*.log")))
    if not cands:
        return None
    for c in cands:
        if "hwperf" in os.path.basename(c).lower() or ".core_" in os.path.basename(c).lower():
            return c
    return cands[0]


_HW_UNIT_PREFIX_MAP = (
    ("Load", "LOAD"),
    ("Store", "STORE"),
    ("Tae", "TAE"),
    ("Trans", "TRANS"),
    ("Vae", "VAE"),
    ("Vpu", "VPU"),
    ("Aae", "AAE"),
)


def _extract_units_from_hwperf_log(
    log_path: str,
    target_latency_us: Optional[float] = None,
) -> Tuple[float, Dict[str, float]]:
    """Parse raw `hbdk4-perf --enable-log` file into calibrated 7-unit union busy times (us).

    Works on both `debug=True` and `debug=False` HBMs by unwrapping 24-bit HPM counters
    and calibrating against `target_latency_us` (matching `bpu-hwperf-analyzer`).
    """
    hw_prefixes = tuple(p for p, _ in _HW_UNIT_PREFIX_MAP)
    open_start: Dict[str, int] = {}
    raw_by_eng: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    prev_raw24: Optional[int] = None
    epoch = 0
    t0: Optional[int] = None
    max_ticks = 0

    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            ev, val = parts[0], int(parts[1])
            if ev == "ReportJobId130" and t0 is None:
                t0 = val & 0xFFFFFF
                prev_raw24 = t0
                continue
            if ev == "InvalidFlag" or ev.startswith("ReportJobId") or ev.startswith("invalid("):
                continue
            r24 = val & 0xFFFFFF
            if prev_raw24 is None or t0 is None:
                t0 = r24
                prev_raw24 = r24
            backward = (prev_raw24 - r24) & 0xFFFFFF
            if 0 < backward <= 65536:
                t_abs = ((epoch - 1) if r24 > prev_raw24 else epoch) * (1 << 24) + r24
            else:
                if r24 < prev_raw24:
                    epoch += 1
                t_abs = epoch * (1 << 24) + r24
                prev_raw24 = r24
            rel_ticks = t_abs - t0
            if rel_ticks > max_ticks:
                max_ticks = rel_ticks
            if ev.endswith("Start"):
                eng = ev[:-5]
                if eng.startswith(hw_prefixes):
                    open_start[eng] = rel_ticks
            elif ev.endswith("End"):
                eng = ev[:-3]
                if eng.startswith(hw_prefixes):
                    raw_by_eng[eng].append((open_start.pop(eng, rel_ticks), rel_ticks))

    ticks_per_us = 1000.0
    if target_latency_us and target_latency_us > 0 and max_ticks > 0:
        uncal = max_ticks / ticks_per_us
        if abs(uncal - target_latency_us) / target_latency_us > 0.015:
            ticks_per_us = max_ticks / target_latency_us
    inv_scale = 1.0 / ticks_per_us

    unit_ivs: Dict[str, List[Tuple[float, float]]] = collections.defaultdict(list)
    all_ivs: List[Tuple[float, float]] = []
    for eng, ivs in raw_by_eng.items():
        u_key = next((uk for pref, uk in _HW_UNIT_PREFIX_MAP if eng.startswith(pref)), None)
        if not u_key:
            continue
        for a, b in ivs:
            sa, sb = a * inv_scale, b * inv_scale
            if sb > sa:
                unit_ivs[u_key].append((sa, sb))
                all_ivs.append((sa, sb))
    total_us = target_latency_us if (target_latency_us and target_latency_us > 0) else _merge_intervals(all_ivs)
    unit_u = {uk: round(_merge_intervals(unit_ivs.get(uk, [])), 2) for _, uk in _HW_UNIT_PREFIX_MAP}
    return round(total_us, 2), unit_u


def _extract_module_union(
    perf_json: str,
    depth: int,
    hwperf_log: Optional[str] = None,
) -> Tuple[float, Dict[str, float], Dict[str, float], str]:
    """Extract total latency, per-module union latency, 7-unit busy times, and source tag.

    Falls back automatically to `--*-hwperf-log` (or sibling `*.log`) when `details`
    is empty (e.g., `debug=False` production HBMs) so 7-unit deltas never print `0.00 us`.
    """
    with open(perf_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary_lat_us = _extract_json_summary_latency_us(data)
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

    if all_ivs:
        total_us = _merge_intervals(all_ivs)
        mod_u = {k: _merge_intervals(v) for k, v in mod_ivs.items()}
        unit_u = {k: _merge_intervals(v) for k, v in unit_ivs.items()}
        return total_us, mod_u, unit_u, "perf_json_details"

    # Fallback for debug=False HBMs where `details` is empty
    eff_log = hwperf_log if (hwperf_log and os.path.isfile(hwperf_log)) else _auto_find_hwperf_log(perf_json)
    if eff_log and os.path.isfile(eff_log):
        log_tot, log_units = _extract_units_from_hwperf_log(eff_log, target_latency_us=summary_lat_us or None)
        return log_tot, {}, log_units, f"hwperf_log_fallback:{os.path.basename(eff_log)}"

    return summary_lat_us, {}, {}, "perf_json_summary_only_no_details"


def cmd_delta(args: argparse.Namespace) -> None:
    """Compare two hbdk4-perf JSONs (with automatic raw hwperf log fallback for debug=False HBMs)."""
    b_tot, b_mod, b_unit, b_src = _extract_module_union(
        args.base_perf, args.depth, hwperf_log=getattr(args, "base_hwperf_log", None)
    )
    c_tot, c_mod, c_unit, c_src = _extract_module_union(
        args.cand_perf, args.depth, hwperf_log=getattr(args, "cand_hwperf_log", None)
    )

    print(f"=== Full-Model Perf Delta (depth={args.depth}, base_src={b_src}, cand_src={c_src}) ===")
    print(f"Total union busy: {b_tot:.2f} -> {c_tot:.2f} us ({c_tot - b_tot:+.2f} us / {100.0*(c_tot-b_tot)/max(b_tot,1e-6):+.2f}%)")

    print("\n--- Unit Busy Delta (us) ---")
    unit_deltas: Dict[str, Dict[str, float]] = {}
    for u in sorted(set(b_unit) | set(c_unit)):
        bv, cv = b_unit.get(u, 0.0), c_unit.get(u, 0.0)
        unit_deltas[u] = {"base_us": round(bv, 2), "cand_us": round(cv, 2), "delta_us": round(cv - bv, 2)}
        print(f"  {u:8s}: {bv:9.2f} -> {cv:9.2f} ({cv - bv:+8.2f} us)")

    diffs: List[Dict[str, Any]] = []
    for m in set(b_mod) | set(c_mod):
        bv, cv = b_mod.get(m, 0.0), c_mod.get(m, 0.0)
        diffs.append({"mod": m, "base_us": round(bv, 2), "cand_us": round(cv, 2), "delta_us": round(cv - bv, 2)})
    diffs.sort(key=lambda x: abs(float(x["delta_us"])), reverse=True)

    if diffs:
        print(f"\n--- Top {args.top} Module Union Latency Deltas ---")
        for item in diffs[: args.top]:
            print(f"  {item['delta_us']:+9.2f} us  ({item['base_us']:8.2f} -> {item['cand_us']:8.2f})  {item['mod']}")
    else:
        print("\n(Module-level breakdown unavailable: `details` empty in debug=False perf JSON; 7-unit busy delta recovered above.)")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "base_source": b_src,
                    "cand_source": c_src,
                    "base_total_us": b_tot,
                    "cand_total_us": c_tot,
                    "delta_us": round(c_tot - b_tot, 2),
                    "unit_deltas": unit_deltas,
                    "module_deltas": diffs,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


def plan_loo_ablation_variants(recipe: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build deterministic Leave-One-Out variant list (`full` + `drop_<region>` for each active region)."""
    regions = [str(r["name"]) for r in recipe.get("regions", []) if r.get("name")]
    variants: List[Dict[str, Any]] = [
        {"name": "loo_00_all_regions", "skip_regions": []},
    ]
    if len(regions) > 1:
        for idx, rname in enumerate(regions, 1):
            variants.append({"name": f"loo_{idx:02d}_drop_{rname}", "skip_regions": [rname]})
    if regions:
        variants.append({"name": f"loo_{len(regions) + 1:02d}_drop_all_regions", "skip_regions": list(regions)})
    return variants


def cmd_loo_ablate(args: argparse.Namespace) -> None:
    """Automate warm-cache Leave-One-Out region ablation with SHA-256 HBM deduplication."""
    import hashlib as _hashlib

    with open(args.recipe, "r", encoding="utf-8") as f:
        recipe = json.load(f)
    variants = plan_loo_ablation_variants(recipe)
    os.makedirs(args.out_dir, exist_ok=True)

    sha_to_rep: Dict[str, str] = {}
    records: List[Dict[str, Any]] = []
    print(f"=== Leave-One-Out Ablation ({len(variants)} variants on warm cache bucket) ===")
    for var in variants:
        vname = var["name"]
        skip_csv = ",".join(var["skip_regions"]) if var["skip_regions"] else None
        out_qat = os.path.join(args.out_dir, f"{vname}_qat.bc")
        out_conv = os.path.join(args.out_dir, f"{vname}_conv.bc")
        out_hbm = os.path.join(args.out_dir, f"{vname}.hbm")
        out_rep = os.path.join(args.out_dir, f"{vname}_report.json")

        sub_ns = argparse.Namespace(
            bc=args.bc,
            recipe=args.recipe,
            out_qat=out_qat,
            out_conv=out_conv,
            ref_conv_bc=None,
            out_hbm=out_hbm,
            ref_hbm=args.ref_hbm,
            align_ref_io=args.align_ref_io,
            cache_dir=args.cache_dir,
            enable_graph_passes=args.enable_graph_passes,
            allow_e1=args.allow_e1,
            replace_index_type=args.replace_index_type,
            forbid_post_convert_edit=args.forbid_post_convert_edit,
            skip_regions=skip_csv,
            out_report=out_rep,
            march=args.march,
            opt=args.opt,
            balance=args.balance,
            jobs=args.jobs,
            debug=args.debug,
            input_no_padding=args.input_no_padding,
            output_no_padding=args.output_no_padding,
            max_l2m_mb=args.max_l2m_mb,
            enable_hpc=args.enable_hpc,
            max_layer_group_size=args.max_layer_group_size,
            enable_merge_layer=args.enable_merge_layer,
            disable_broadcast_const_fold=getattr(args, "disable_broadcast_const_fold", False),
            max_time_per_fc=args.max_time_per_fc,
            max_l2m_size_none=args.max_l2m_size_none,
            alloc_l2m_only_for_specified=args.alloc_l2m_only_for_specified,
            print_l2m_search_report=args.print_l2m_search_report,
        )
        cmd_apply(sub_ns)
        h = _hashlib.sha256()
        with open(out_hbm, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        dedup_of = sha_to_rep.get(sha)
        if dedup_of is None:
            sha_to_rep[sha] = vname
        rec = {
            "name": vname,
            "skip_regions": var["skip_regions"],
            "hbm": out_hbm,
            "sha256": sha,
            "dedup_of": dedup_of,
            "report": out_rep,
        }
        records.append(rec)
        tag = f"DEDUP_OF={dedup_of}" if dedup_of else "UNIQUE"
        print(f"  [{vname:30s}] sha={sha[:12]}  {tag}")

    summary_path = os.path.join(args.out_dir, "loo_manifest.json")
    unique_hbms = [r for r in records if r["dedup_of"] is None]
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "recipe": os.path.abspath(args.recipe),
                "total_variants": len(records),
                "unique_hbm_count": len(unique_hbms),
                "variants": records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"LOO ablation manifest ({len(unique_hbms)}/{len(records)} unique HBMs) -> {summary_path}")


def _add_common_compile_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--ref-hbm", default=None, help="Optional baseline .hbm path for exact IO contract alignment, debug parity & baseline L2M lock")
    sp.add_argument("--align-ref-io", dest="align_ref_io", action="store_true", default=True, help="Align IO dtypes/names to --ref-hbm when provided (default: True)")
    sp.add_argument("--no-align-ref-io", dest="align_ref_io", action="store_false")
    sp.add_argument("--cache-dir", default=None, help="Optional HBDK compile cache directory (`cache_mode='enable'`)")
    sp.add_argument("--enable-graph-passes", action="store_true", default=False, help="Legacy opt-in: run built-in E0 Graph Passes (default: False; prefer `bpu-qat-bc-equiv-opt`)")
    sp.add_argument("--allow-e1", action="store_true", default=False, help="Legacy opt-in: run E1 Graph Passes (default: False; prefer `bpu-qat-bc-equiv-opt` post-E0 branch)")
    sp.add_argument("--replace-index-type", action="store_true", default=False, help="Run module.replace_index_tensor_type() before convert() to eliminate si64 CPU fallback")
    sp.add_argument("--forbid-post-convert-edit", dest="forbid_post_convert_edit", action="store_true", default=True, help="Strictly forbid editing converted backend .bc after convert() (default: True)")
    sp.add_argument("--allow-post-convert-edit", dest="forbid_post_convert_edit", action="store_false", help="Explicitly opt into post-convert hbtl cast repair")
    sp.add_argument("--march", default="nash-p", help="Target BPU march (nash-p / nash-h / nash-m / nash-starry-p; default: nash-p)")
    sp.add_argument("--opt", type=int, default=2)
    sp.add_argument("--balance", type=int, default=100)
    sp.add_argument("--jobs", type=int, default=16)
    sp.add_argument("--debug", dest="debug", action="store_true", default=None, help="Force hbdk4.compile(..., debug=True) (default: auto-match --ref-hbm, else True)")
    sp.add_argument("--no-debug", dest="debug", action="store_false", help="Force hbdk4.compile(..., debug=False) to match production stripped HBMs")
    sp.add_argument("--input-no-padding", action="store_true", default=False)
    sp.add_argument("--output-no-padding", action="store_true", default=False)
    sp.add_argument("--max-l2m-mb", type=float, default=None, help="Baseline max_l2m_size in MiB (auto-locked to --ref-hbm by default; 0 disables L2M)")
    sp.add_argument("--enable-hpc", dest="enable_hpc", action="store_true", default=True)
    sp.add_argument("--disable-hpc", dest="enable_hpc", action="store_false")
    sp.add_argument("--max-layer-group-size", type=int, default=None, help="Top-level HBDK4 kwarg (recommend single value 60)")
    sp.add_argument("--enable-merge-layer", dest="enable_merge_layer", action="store_true", default=None, help="Explicit opt-in: pass enable_merge_layer=True to hbdk4.compile()")
    sp.add_argument("--disable-merge-layer", dest="enable_merge_layer", action="store_false", help="Explicitly pass enable_merge_layer=False to hbdk4.compile()")
    sp.add_argument("--disable-broadcast-const-fold", action="store_true", default=False, help="Pass enable_broadcast_const_fold=False to hbdk4.compile() (avoids const-fold blowup on large broadcast grids)")
    sp.add_argument("--max-time-per-fc", type=float, default=None, help="Optional hbdk4.compile(..., max_time_per_fc=...) cap in us")
    sp.add_argument("--max-l2m-size-none", action="store_true", default=False, help="Explicit opt-in only: top-level max_l2m_size=None (disabled by default to keep L2M locked to baseline)")
    sp.add_argument("--alloc-l2m-only-for-specified", action="store_true", default=False, help="Explicit opt-in only: pass alloc_l2m_only_for_specified=True to hbdk4.compile() (disabled by default)")
    sp.add_argument("--print-l2m-search-report", action="store_true", default=False, help="Explicit opt-in only: pass print_l2m_search_report=True to hbdk4.compile() (disabled by default)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Apply multi-region HpcContext recipe to a full QAT .bc, run LOO ablation & compare perf deltas.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_app = sub.add_parser("apply", help="Apply declarative JSON recipe to a full-model QAT .bc.")
    sp_app.add_argument("--bc", required=True, help="Baseline full-model QAT .bc")
    sp_app.add_argument("--recipe", required=True, help="Declarative JSON recipe file")
    sp_app.add_argument("--out-qat", required=True, help="Output modified full-model QAT .bc")
    sp_app.add_argument("--out-conv", default=None, help="Optional converted .bc path")
    sp_app.add_argument("--ref-conv-bc", default=None, help="Optional baseline converted .bc for converted IO parity check")
    sp_app.add_argument("--out-hbm", default=None, help="Optional compiled .hbm path")
    sp_app.add_argument("--skip-regions", default=None, help="Comma-separated region names to skip for Leave-One-Out marginal ablation")
    sp_app.add_argument("--mac-shaped-prefixes", default=None, help="Optional mac_shaped_prefixes.json from E-TOKEN-2D-BALANCE (R-06)")
    sp_app.add_argument("--stop-before-compile", action="store_true", default=False, help="Stop right after HpcContext + convert() + ref IO alignment + 0-hbtl check (persists --out-conv without running hbdk4.compile)")
    sp_app.add_argument("--out-report", default=None, help="Optional integration JSON report")
    _add_common_compile_args(sp_app)
    sp_app.set_defaults(func=cmd_apply)

    sp_loo = sub.add_parser("loo-ablate", help="Warm-cache Leave-One-Out region ablation with SHA-256 HBM dedup.")
    sp_loo.add_argument("--bc", required=True, help="Baseline full-model QAT .bc")
    sp_loo.add_argument("--recipe", required=True, help="Declarative JSON recipe file")
    sp_loo.add_argument("--out-dir", required=True, help="Output directory for LOO variants and loo_manifest.json")
    _add_common_compile_args(sp_loo)
    sp_loo.set_defaults(func=cmd_loo_ablate)

    sp_del = sub.add_parser("delta", help="Compare module union latency & 7-unit busy delta (auto-falls back to hwperf log on debug=False HBMs).")
    sp_del.add_argument("--base-perf", required=True, help="Baseline hbdk4-perf decoded JSON")
    sp_del.add_argument("--cand-perf", required=True, help="Candidate hbdk4-perf decoded JSON")
    sp_del.add_argument("--base-hwperf-log", default=None, help="Optional baseline raw hbdk4-perf --enable-log file for debug=False HBM 7-unit fallback")
    sp_del.add_argument("--cand-hwperf-log", default=None, help="Optional candidate raw hbdk4-perf --enable-log file for debug=False HBM 7-unit fallback")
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
