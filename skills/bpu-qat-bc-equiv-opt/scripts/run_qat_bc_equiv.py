#!/usr/bin/env python3
"""
run_qat_bc_equiv.py — Standalone CLI for `bpu-qat-bc-equiv-opt`: Export-Free
Pre-Convert QAT HBIR (.bc) Equivalence Graph Optimizer.

Decoupled by design from `bpu-qat-bc-hpc-opt` (`HpcContext` / L1M / L2M):
  - Input:  pre-convert QAT HBIR `.bc` (`hbir.*` + `qnt.*`)
  - Output: algebraically simplified, IO-identical pre-convert QAT HBIR `.bc`
  - Hard guardrail: post-convert backend `.bc` is NEVER accepted, written, or edited.

Subcommands:
  1. `scan`:  Non-destructively report `E-CSE`, `E-REDUND`, `E-FUSE` (both raw and
              CSE-unlocked!), and opt-in `E-COMMUTE` opportunities.
  2. `apply`: Apply declarative JSON equivalence spec (`equiv_spec.json`) and/or
              model-specific `bc_patch.py` hook to produce an optimized pre-convert
              QAT `.bc`, with optional read-only `convert()` preflight checking
              0 CPU `hbtl` and Flash-SDPA fusion preservation.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def _io_signature(module) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    fn = module.functions[0]
    ins = [(x.name, str(x.type)) for x in fn.flatten_inputs]
    outs = [(x.name, str(x.type)) for x in fn.flatten_outputs]
    return ins, outs


def _count_live_ops(module) -> Dict[str, int]:
    block = module.functions[0].op.regions[0].blocks[0]
    cnt: Dict[str, int] = collections.Counter()
    for op in block.operations:
        name = str(op.name)
        if name == "func.return" or any(len(list(r.uses)) > 0 for r in op.results):
            cnt[name] += 1
    return dict(sorted(cnt.items(), key=lambda kv: -kv[1]))


def _count_converted_fusions_and_hbtl(qat_bc_path: str, march: str, replace_index_type: bool) -> Dict[str, Any]:
    """Read-only in-memory `convert()` preflight (never saves or edits post-convert BC)."""
    from hbdk4.compiler import convert, load, statistics

    m = load(qat_bc_path)
    if replace_index_type and hasattr(m, "replace_index_tensor_type"):
        m.replace_index_tensor_type()
    conv_m = convert(m, march)
    stats_top = statistics(conv_m, expand_fusion=False)[0]
    stats_flat = statistics(conv_m, expand_fusion=True)[0]
    fusion_ops = {str(k): int(v) for k, v in stats_top.items() if "fusion" in str(k).lower()}
    hbtl_ops = {str(k): int(v) for k, v in stats_flat.items() if "hbtl" in str(k).lower()}
    conv2d_count = int(stats_flat.get("b30.conv2d", stats_flat.get("b25.conv2d", 0)))
    return {
        "fusion_op_total": sum(fusion_ops.values()),
        "fusion_ops": fusion_ops,
        "conv2d_op_count": conv2d_count,
        "raw_hbtl_ops_before_io_peel": hbtl_ops,
    }


def _load_patch_callable(patch_py: str):
    spec = importlib.util.spec_from_file_location("_ako_bc_patch_mod", patch_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load patch module from {patch_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "apply_pre_convert_bc_patch", None)
    if not callable(fn):
        raise ValueError(f"{patch_py} must define callable `apply_pre_convert_bc_patch(module, spec)`")
    return fn


def cmd_scan(args: argparse.Namespace) -> None:
    from hbdk4.compiler import load
    from equiv_passes_bev_patterns import apply_bev_patterns, scan_bev_patterns
    from equiv_passes_cse_redund import (
        apply_global_cse,
        apply_redundancy_elimination,
        assert_pre_convert_qat_bc,
        scan_global_cse,
    )
    from equiv_passes_fusion import scan_fusion_and_commutation
    from equiv_passes_mac_shaping import scan_mac_shaping_opportunities

    mod = load(args.bc)
    assert_pre_convert_qat_bc(mod)
    ops_before = _count_live_ops(mod)
    cse_info = scan_global_cse(mod)
    bev_raw = scan_bev_patterns(mod)
    mac_shape_raw = scan_mac_shaping_opportunities(mod)
    fuse_raw = scan_fusion_and_commutation(
        mod,
        max_conv_out_channels=args.max_conv_out_channels,
        max_linear_out_channels=args.max_linear_out_channels,
        protect_attention_qkv=args.protect_attention_qkv,
    )

    # Simulate E-BEV-PATTERNS + E-CSE + E-REDUND on an in-memory copy to reveal unlocked sibling Linear/Conv groups
    sim_mod = load(args.bc)
    bev_sim = apply_bev_patterns(sim_mod)
    redund_sim = apply_redundancy_elimination(sim_mod)
    apply_global_cse(sim_mod)
    fuse_after_cse = scan_fusion_and_commutation(
        sim_mod,
        max_conv_out_channels=args.max_conv_out_channels,
        max_linear_out_channels=args.max_linear_out_channels,
        protect_attention_qkv=args.protect_attention_qkv,
    )
    fuse_after_cse_relaxed_qkv = scan_fusion_and_commutation(
        sim_mod,
        max_conv_out_channels=args.max_conv_out_channels,
        max_linear_out_channels=args.max_linear_out_channels,
        protect_attention_qkv=False,
    )

    report = {
        "bc_path": os.path.abspath(args.bc),
        "stage": "pre_convert_qat_hbir",
        "post_convert_bc_touched": False,
        "live_op_counts": ops_before,
        "e_cse": cse_info,
        "e_redund": redund_sim,
        "e_bev_patterns": bev_raw,
        "e_bev_patterns_sim": bev_sim,
        "e_mac_shaping": mac_shape_raw,
        "e_fuse_before_cse": fuse_raw,
        "e_fuse_unlocked_after_cse": fuse_after_cse,
        "e_fuse_unlocked_if_qkv_norm_isolated": {
            "linear_group_count": fuse_after_cse_relaxed_qkv["linear_group_count"],
            "linear_branches_saved": fuse_after_cse_relaxed_qkv["linear_branches_saved"],
            "linear_groups": fuse_after_cse_relaxed_qkv["linear_groups"],
        },
        "e1_opportunities": {
            "resize_conv1x1_count": fuse_after_cse["resize_conv1x1_count"],
            "resize_conv1x1_sites": fuse_after_cse["resize_conv1x1_sites"],
            "decomposed_rmsnorm_count": fuse_after_cse["decomposed_rmsnorm_count"],
            "decomposed_rmsnorm_sites": fuse_after_cse["decomposed_rmsnorm_sites"],
            "mixed_out_fq_extra_conv_groups": fuse_after_cse["e1_mixed_out_fq_extra_conv_groups"],
            "mixed_out_fq_extra_linear_groups": fuse_after_cse["e1_mixed_out_fq_extra_linear_groups"],
            "f16_mul_roundtrip_count": bev_raw["e1_f16_mul_roundtrip_count"],
            "f16_mul_roundtrip_mods": bev_raw["e1_f16_mul_roundtrip_mods"],
        },
    }
    print(
        f"[bpu-qat-bc-equiv-opt scan] E-CSE={cse_info['total_cse_eliminated']} ops | "
        f"E-REDUND={sum(redund_sim.values())} rewrites | "
        f"E-BEV[homog={bev_raw['homog_separable_1d_count']}, sat_clip={bev_raw['f16_sat_clip_count']}, "
        f"ln_tr={bev_raw['layernorm_pre_transpose_count']}, cat_flat={bev_raw['concat_flatten_count']}, "
        f"keepalive={bev_raw['zero_keepalive_adds_saved']}, "
        f"warp_batch={bev_raw.get('warp_batch_fusion_count', 0)}(-{bev_raw.get('warp_batch_branches_saved', 0)} warps)] | "
        f"E-FUSE Conv1x1={fuse_after_cse['conv1x1_group_count']} groups "
        f"Linear(strict)={fuse_after_cse['linear_group_count']} groups "
        f"Linear(qkv-norm-isolated)={fuse_after_cse_relaxed_qkv['linear_group_count']} groups | "
        f"E1[COMMUTE={fuse_after_cse['resize_conv1x1_count']}, "
        f"RMSNORM={fuse_after_cse['decomposed_rmsnorm_count']}, "
        f"MIXED_FQ=+{fuse_after_cse['e1_mixed_out_fq_extra_conv_groups'] + fuse_after_cse['e1_mixed_out_fq_extra_linear_groups']}, "
        f"F16_MUL_RT={bev_raw['e1_f16_mul_roundtrip_count']}]"
    )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"Saved scan report -> {args.out_json}")


def _resolve_pass_prefix_filters(spec: Dict[str, Any], pass_name: str) -> Tuple[Sequence[str], Sequence[str]]:
    allow_by = spec.get("e1_allow_mod_prefixes_by_pass") or {}
    deny_by = spec.get("e1_deny_mod_prefixes_by_pass") or {}
    allow = allow_by.get(pass_name) if pass_name in allow_by else (spec.get("e1_allow_mod_prefixes") or ())
    deny = deny_by.get(pass_name) if pass_name in deny_by else (spec.get("e1_deny_mod_prefixes") or ())
    return tuple(allow or ()), tuple(deny or ())


def cmd_apply(args: argparse.Namespace) -> None:
    from hbdk4.compiler import load, save
    from equiv_passes_bev_patterns import apply_bev_patterns
    from equiv_passes_cse_redund import (
        apply_global_cse,
        apply_redundancy_elimination,
        assert_pre_convert_qat_bc,
    )
    from equiv_passes_fusion import (
        apply_decomposed_rmsnorm_fusion,
        apply_resize_conv_commutation,
        apply_sibling_fusion,
    )

    spec: Dict[str, Any] = {}
    if args.spec:
        if not os.path.isfile(args.spec):
            raise FileNotFoundError(f"Equivalence spec file not found: {args.spec}")
        with open(args.spec, "r", encoding="utf-8") as fh:
            spec = json.load(fh)

    enable_cse = bool(args.enable_cse or spec.get("enable_cse", False))
    enable_redund = bool(args.enable_redund or spec.get("enable_redundancy_elim", False))
    enable_fusion = bool(args.enable_fusion or spec.get("enable_sibling_fusion", False))
    enable_homog_1d = bool(getattr(args, "enable_homog_separable_1d", False) or spec.get("enable_homog_separable_1d", False))
    enable_sat_clip = bool(getattr(args, "enable_f16_sat_clip_bypass", False) or spec.get("enable_f16_sat_clip_bypass", False))
    enable_ln_pre_tr = bool(getattr(args, "enable_layernorm_pre_transpose", False) or spec.get("enable_layernorm_pre_transpose", False))
    enable_cat_flat = bool(getattr(args, "enable_concat_flatten", False) or spec.get("enable_concat_flatten", False))
    enable_keepalive = bool(getattr(args, "enable_zero_keepalive_reassoc", False) or spec.get("enable_zero_keepalive_reassoc", False))
    enable_warp_batch = bool(getattr(args, "enable_warp_batch_fusion", False) or spec.get("enable_warp_batch_fusion", False))
    enable_f16_mul_rt = bool(getattr(args, "enable_f16_mul_roundtrip_elim", False) or spec.get("enable_f16_mul_roundtrip_elim", False))
    enable_tok_2d = bool(getattr(args, "enable_token_2d_balance", False) or spec.get("enable_token_2d_balance", False))
    enable_ch_pad = bool(getattr(args, "enable_channel_pad_align", False) or spec.get("enable_channel_pad_align", False))
    allow_e1_lin_shape = bool(getattr(args, "allow_e1_linear_shaping", False) or spec.get("allow_e1_linear_shaping", False))
    allow_e1_commute = bool(args.allow_e1 or args.allow_e1_commute or spec.get("allow_e1_commute", False))
    allow_e1_rmsnorm = bool(args.allow_e1_rmsnorm or spec.get("allow_e1_rmsnorm_fusion", False))
    allow_e1_mixed_fq = bool(args.allow_e1_mixed_out_fq or spec.get("allow_e1_mixed_out_fq", False))
    do_replace_idx = bool(args.replace_index_type or spec.get("replace_index_type", False))
    protect_qkv = bool(
        spec.get("protect_attention_qkv", True)
        if not args.allow_norm_isolated_qkv_fusion
        else False
    )
    max_conv_ch = int(spec.get("max_conv_out_channels", args.max_conv_out_channels))
    max_lin_ch = int(spec.get("max_linear_out_channels", args.max_linear_out_channels))

    mod = load(args.bc)
    assert_pre_convert_qat_bc(mod)
    ref_in, ref_out = _io_signature(mod)

    report: Dict[str, Any] = {
        "input_bc": os.path.abspath(args.bc),
        "output_bc": os.path.abspath(args.out_bc),
        "post_convert_bc_touched": False,
        "passes_applied": {},
    }

    # 1. Optional model-specific pre-convert QAT `.bc` hook (`solution/bc_patch.py`)
    # F-03: Never silently execute Python code referenced in declarative JSON `spec["patch_py"]`
    # without explicit CLI opt-in (`--patch-py` on argv or `--allow-patch-py`).
    cli_patch_py = args.patch_py
    spec_patch_py = spec.get("patch_py")
    allow_spec_patch_py = bool(getattr(args, "allow_patch_py", False))
    enable_patch = bool(spec.get("enable_bc_patch", True))
    if cli_patch_py:
        patch_py = cli_patch_py
    elif spec_patch_py and enable_patch:
        if not allow_spec_patch_py:
            raise PermissionError(
                f"Refusing to execute declarative spec['patch_py']={spec_patch_py!r} without explicit "
                "--allow-patch-py CLI opt-in (or pass --patch-py on argv)."
            )
        patch_py = str(spec_patch_py)
    else:
        patch_py = None
    if patch_py and enable_patch and not os.path.isfile(patch_py):
        raise FileNotFoundError(f"Configured bc_patch hook file not found: {patch_py}")
    if patch_py and os.path.isfile(patch_py) and enable_patch:
        patch_fn = _load_patch_callable(patch_py)
        patch_stats = patch_fn(mod, spec)
        assert_pre_convert_qat_bc(mod)
        mod.module.operation.verify()
        report["passes_applied"]["bc_patch"] = patch_stats or {"applied": True}

    # 1.5. Built-in reusable E0 structural BEV/DiT/Transformer passes (zero hardcoded Mod names)
    if any((enable_homog_1d, enable_sat_clip, enable_ln_pre_tr, enable_cat_flat, enable_keepalive, enable_warp_batch)):
        report["passes_applied"]["e_bev_patterns"] = apply_bev_patterns(
            mod,
            enable_homog_separable_1d=enable_homog_1d,
            enable_f16_sat_clip_bypass=enable_sat_clip,
            enable_layernorm_pre_transpose=enable_ln_pre_tr,
            enable_concat_flatten=enable_cat_flat,
            enable_zero_keepalive_reassoc=enable_keepalive,
            enable_warp_batch_fusion=enable_warp_batch,
            enable_f16_mul_roundtrip_elim=False,
        )

    # 1.6. Optional Phase 3A MAC Geometry Shaping (`E-TOKEN-2D-BALANCE` & `E-CHANNEL-PAD-ALIGN`, R-05/R-06)
    handoff_json_path = os.path.join(os.path.dirname(os.path.abspath(args.out_bc)), "mac_shaped_prefixes.json")
    if enable_tok_2d or enable_ch_pad:
        from equiv_passes_mac_shaping import apply_mac_shaping, write_mac_shaped_prefixes

        ms_allow, ms_deny = _resolve_pass_prefix_filters(spec, "e_mac_shaping")
        ms_res = apply_mac_shaping(
            mod,
            enable_token_2d_balance=enable_tok_2d,
            enable_channel_pad_align=enable_ch_pad,
            allow_e1_linear_shaping=allow_e1_lin_shape,
            allow_mod_prefixes=ms_allow,
            deny_mod_prefixes=ms_deny,
        )
        # R-06 Integrity: ONLY persist `mac_shaped_prefixes.json` from verified IR rewrites;
        # remove any stale sibling metadata from an earlier run if nothing was rewritten here.
        applied_tok_pfxs: List[str] = list(ms_res["applied_token_prefixes"])
        handoff_json: Optional[str] = None
        if applied_tok_pfxs:
            handoff_json = handoff_json_path
            write_mac_shaped_prefixes(handoff_json, applied_tok_pfxs)
        elif os.path.isfile(handoff_json_path):
            os.unlink(handoff_json_path)
        ms_res["mac_shaped_prefixes_json"] = handoff_json
        report["passes_applied"]["e_mac_shaping"] = ms_res
    elif os.path.isfile(handoff_json_path):
        os.unlink(handoff_json_path)

    # 2. Pass E-REDUND (pre-CSE algebraic cleanup + tile hoist + concat const fold)
    if enable_redund:
        report["passes_applied"]["e_redund_pre"] = apply_redundancy_elimination(
            mod,
            fold_bounded_f16_clips=bool(spec.get("fold_bounded_f16_clips", True)),
            sink_concat_const=bool(spec.get("sink_concat_const", True)),
            hoist_before_tile=bool(spec.get("hoist_before_tile", True)),
        )

    # 3. Pass E-CSE (Global Quant-Aware CSE across unrolled steps & repeated blocks)
    if enable_cse:
        report["passes_applied"]["e_cse"] = apply_global_cse(
            mod,
            exclude_op_names=tuple(spec.get("cse_exclude_ops", ())),
            exclude_mod_substrings=tuple(spec.get("cse_exclude_mod_substrings", ())),
        )

    # 4. Pass E-FUSE (Horizontal sibling 1x1 Conv & 4D-reshape-aware Linear fusion)
    if enable_fusion or allow_e1_mixed_fq:
        e1_mf_allow, e1_mf_deny = _resolve_pass_prefix_filters(spec, "e1_mixed_out_fq") if allow_e1_mixed_fq else ((), ())
        report["passes_applied"]["e_fuse"] = apply_sibling_fusion(
            mod,
            max_conv_out_channels=max_conv_ch,
            max_linear_out_channels=max_lin_ch,
            fuse_conv=bool(spec.get("fuse_conv", True)),
            fuse_linear=bool(spec.get("fuse_linear", True)),
            allow_e1_mixed_out_fq=allow_e1_mixed_fq,
            protect_attention_qkv=protect_qkv,
            allow_mod_prefixes=e1_mf_allow,
            deny_mod_prefixes=e1_mf_deny,
            march=args.march,
        )

    # 5. Post-fusion algebraic cleanup if redundancy pass is enabled
    if enable_redund and (enable_cse or enable_fusion or allow_e1_mixed_fq):
        report["passes_applied"]["e_redund_post"] = apply_redundancy_elimination(mod)

    # 6. Post-E0 Opt-In E1 Mathematical-Equivalence Passes (for dedicated E1 verification branch)
    if allow_e1_commute:
        c_allow, c_deny = _resolve_pass_prefix_filters(spec, "e1_commute")
        report["passes_applied"]["e1_commute"] = apply_resize_conv_commutation(
            mod, allow_mod_prefixes=c_allow, deny_mod_prefixes=c_deny
        )
    if allow_e1_rmsnorm:
        r_allow, r_deny = _resolve_pass_prefix_filters(spec, "e1_rmsnorm")
        report["passes_applied"]["e1_rmsnorm_fusion"] = apply_decomposed_rmsnorm_fusion(
            mod, allow_mod_prefixes=r_allow, deny_mod_prefixes=r_deny, march=args.march
        )
    if enable_f16_mul_rt:
        m_allow, m_deny = _resolve_pass_prefix_filters(spec, "e1_f16_mul_roundtrip")
        report["passes_applied"]["e1_f16_mul_roundtrip"] = apply_bev_patterns(
            mod,
            enable_homog_separable_1d=False,
            enable_f16_sat_clip_bypass=False,
            enable_layernorm_pre_transpose=False,
            enable_concat_flatten=False,
            enable_zero_keepalive_reassoc=False,
            enable_warp_batch_fusion=False,
            enable_f16_mul_roundtrip_elim=True,
            allow_mod_prefixes=m_allow,
            deny_mod_prefixes=m_deny,
        )

    # 7. Optional pre-convert `replace_index_tensor_type()` (eliminates si64 index CPU ops pre-convert!)
    if do_replace_idx:
        if not hasattr(mod, "replace_index_tensor_type"):
            raise RuntimeError("replace_index_type requested, but loaded HBIR module lacks replace_index_tensor_type()")
        mod.replace_index_tensor_type()
        report["passes_applied"]["replace_index_tensor_type"] = True

    assert_pre_convert_qat_bc(mod)
    mod.module.operation.verify()
    cand_in, cand_out = _io_signature(mod)
    if cand_in != ref_in or cand_out != ref_out:
        raise AssertionError(
            f"Pre-convert QAT IO contract changed!\n  ref_in={ref_in}\n  cand_in={cand_in}\n"
            f"  ref_out={ref_out}\n  cand_out={cand_out}"
        )

    out_dir = os.path.dirname(os.path.abspath(args.out_bc))
    os.makedirs(out_dir, exist_ok=True)
    # F-03: Write to a sibling temp file and only atomically commit `args.out_bc` after preflight passes.
    tmp_bc = os.path.join(out_dir, f".{os.path.basename(args.out_bc)}.tmp.{os.getpid()}.bc")
    try:
        save(mod, tmp_bc)
        # Optional read-only `convert()` preflight to guarantee 0 new CPU hbtl ops & fusion health
        if args.verify_convert_preflight:
            cand_pf = _count_converted_fusions_and_hbtl(tmp_bc, args.march, replace_index_type=False)
            report["convert_preflight"] = {"candidate": cand_pf}
            if args.expected_max_hbtl is not None:
                max_hbtl = int(args.expected_max_hbtl)
                got_hbtl = sum(cand_pf["raw_hbtl_ops_before_io_peel"].values())
                if got_hbtl > max_hbtl:
                    raise RuntimeError(
                        f"CPU hbtl op count exceeded in convert() preflight: "
                        f"expected <={max_hbtl}, got {got_hbtl} ({cand_pf['raw_hbtl_ops_before_io_peel']})!"
                    )
            print(
                f"[bpu-qat-bc-equiv-opt preflight] PASS: "
                f"conv2d={cand_pf['conv2d_op_count']}, "
                f"fusions={cand_pf['fusion_op_total']}, "
                f"hbtl={sum(cand_pf['raw_hbtl_ops_before_io_peel'].values())}"
            )
        os.replace(tmp_bc, args.out_bc)
        print(f"[bpu-qat-bc-equiv-opt] Saved equivalent pre-convert QAT BC -> {args.out_bc}")
    except BaseException:
        if os.path.exists(tmp_bc):
            try:
                os.unlink(tmp_bc)
            except OSError:
                pass
        raise

    if args.out_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
        with open(args.out_report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"[bpu-qat-bc-equiv-opt] Saved equivalence report -> {args.out_report}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export-free Pre-Convert QAT .bc Equivalence Graph Optimizer (decoupled from HpcContext)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_scan = sub.add_parser("scan", help="Scan pre-convert QAT .bc for equivalence pass opportunities.")
    sp_scan.add_argument("--bc", required=True, help="Pre-convert QAT .bc file")
    sp_scan.add_argument("--out-json", default=None, help="Optional JSON scan report path")
    sp_scan.add_argument("--max-conv-out-channels", type=int, default=512)
    sp_scan.add_argument("--max-linear-out-channels", type=int, default=18432)
    sp_scan.add_argument("--protect-attention-qkv", dest="protect_attention_qkv", action="store_true", default=True)
    sp_scan.add_argument("--no-protect-attention-qkv", dest="protect_attention_qkv", action="store_false")
    sp_scan.set_defaults(func=cmd_scan)

    sp_app = sub.add_parser("apply", help="Apply pre-convert QAT .bc equivalence passes.")
    sp_app.add_argument("--bc", required=True, help="Input pre-convert QAT .bc")
    sp_app.add_argument("--out-bc", required=True, help="Output pre-convert QAT .bc")
    sp_app.add_argument("--spec", default=None, help="Declarative JSON equivalence spec")
    sp_app.add_argument("--patch-py", default=None, help="Optional Python hook defining apply_pre_convert_bc_patch(module, spec)")
    sp_app.add_argument("--allow-patch-py", action="store_true", default=False, help="Explicitly allow executing declarative spec['patch_py'] Python hooks")
    sp_app.add_argument("--enable-cse", action="store_true", default=False)
    sp_app.add_argument("--enable-redund", action="store_true", default=False)
    sp_app.add_argument("--enable-fusion", action="store_true", default=False)
    sp_app.add_argument("--enable-homog-separable-1d", action="store_true", default=False, help="Enable E0 Pass E-HOMOG-1D (1D separable homography broadcast factoring)")
    sp_app.add_argument("--enable-f16-sat-clip-bypass", action="store_true", default=False, help="Enable E0 Pass E-SAT-CLIP (bypass f16 +-65504 clips on add/sub/mul)")
    sp_app.add_argument("--enable-layernorm-pre-transpose", action="store_true", default=False, help="Enable E0 Pass E-LN-PRE-TR (hoist param-free layernorm before invariant-axis transpose)")
    sp_app.add_argument("--enable-concat-flatten", action="store_true", default=False, help="Enable E0 Pass E-CAT-FLATTEN (flatten single-use same-axis nested concats)")
    sp_app.add_argument("--enable-zero-keepalive-reassoc", action="store_true", default=False, help="Enable E0 Pass E-ZERO-KEEPALIVE (reassociate *0.0 keepalive add chains)")
    sp_app.add_argument("--enable-warp-batch-fusion", action="store_true", default=False, help="Enable E0 Pass E-WARP-BATCH (batch contiguous multi-frame hbir.warp sibling slices into a single B-frame warp)")
    sp_app.add_argument("--enable-f16-mul-roundtrip-elim", action="store_true", default=False, help="Enable opt-in Pass E-POSTNORM-F16 (fold f16->f32->mul->f16 -> native f16 mul)")
    sp_app.add_argument("--enable-token-2d-balance", action="store_true", default=False, help="Enable E0 Pass E-TOKEN-2D-BALANCE (2D spatial factorization for [B,1,N,C] token convs and E0-safe 3D linears)")
    sp_app.add_argument("--enable-channel-pad-align", action="store_true", default=False, help="Enable E0 Pass E-CHANNEL-PAD-ALIGN (K32 zero-slice paired channel alignment)")
    sp_app.add_argument("--allow-e1-linear-shaping", action="store_true", default=False, help="Allow E1 3D hbir.linear exact 0-pad Token-2D shaping on residual ConvAdd (sumin) sites")
    sp_app.add_argument("--allow-norm-isolated-qkv-fusion", action="store_true", default=False)
    sp_app.add_argument("--allow-e1", action="store_true", default=False, help="Alias for --allow-e1-commute")
    sp_app.add_argument("--allow-e1-commute", action="store_true", default=False, help="Enable E1 Pass E1-COMMUTE (Resize2d <-> 1x1 Conv)")
    sp_app.add_argument("--allow-e1-rmsnorm", action="store_true", default=False, help="Enable E1 Pass E1-RMSNORM (decomposed RMSNorm -> hbir.rms_norm)")
    sp_app.add_argument("--allow-e1-mixed-out-fq", action="store_true", default=False, help="Enable E1 Pass E1-MIXED-FUSE (sibling fusion across distinct out_fq scales)")
    sp_app.add_argument("--replace-index-type", action="store_true", default=False)
    sp_app.add_argument("--max-conv-out-channels", type=int, default=512)
    sp_app.add_argument("--max-linear-out-channels", type=int, default=18432)
    sp_app.add_argument("--verify-convert-preflight", action="store_true", default=False)
    sp_app.add_argument("--expected-max-hbtl", type=int, default=0, help="Maximum allowed hbtl CPU ops in convert() preflight")
    sp_app.add_argument("--march", default="nash-p", help="Target BPU march (nash-p / nash-h / nash-m / nash-starry-p; default: nash-p)")
    sp_app.add_argument("--out-report", default=None)
    sp_app.set_defaults(func=cmd_apply)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
