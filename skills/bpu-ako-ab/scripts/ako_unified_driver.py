#!/usr/bin/env python3
"""Unified AKO Orchestrator bridging `bpu-ako-ab`, decoupled `bpu-qat-bc-equiv-opt` (`BC_EQUIV`),
decoupled `bpu-qat-bc-hpc-opt` (`BC_HPC`), and `bpu-hwperf-analyzer`.

Subcommands:
  1. `plan-qat-bc`:
       Reads an AKO `qat_bc` workspace (`plan.json`, `shared/qat_source/model_qat.bc`, baseline
       `perf.json` + optional `occ.json` from `bpu-hwperf-analyzer`), runs BOTH:
         - `bpu-qat-bc-equiv-opt` (`scan`: pre-convert E-CSE / E-REDUND / E-FUSE / E-COMMUTE)
         - `bpu-qat-bc-hpc-opt` (`scan`: Regime 1-4 L1M/L2M HpcContext candidates)
       and emits a strict single-variable-per-iteration queue in `state/qat_bc_candidates.json`.
  2. `apply-step`:
       Writes candidate step `K` from `state/qat_bc_candidates.json` into decoupled
       `solution/qat_bc_equiv_spec.json`, `solution/qat_bc_recipe.json`,
       `solution/compile_opts.json`, and `solution/solution_meta.json` (never touching
       read-only `shared/` or `scripts/bench.sh`, and keeping `forbid_post_convert_bc_edit=True`).
  3. `report`:
       Locates the baseline and best/final build directories in the AKO workspace and invokes
       `bpu-hwperf-analyzer/scripts/run_hwperf_analyzer.py` to produce ONE zero-dependency
       All-in-One multi-variant comparison HTML (plus optional OE-bucket + hviz URL).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


def _parse_build_from_result(result_txt: str) -> Optional[str]:
    with open(result_txt, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("BENCH "):
                m = re.search(r"\bbuild=(\S+)", line)
                if m and m.group(1) != "none":
                    return m.group(1)
    return None


def _infer_baseline_l2m_mb(scan_doc: Dict[str, Any], base_compile_opts: Dict[str, Any]) -> Optional[float]:
    if base_compile_opts.get("max_l2m_mb") is not None:
        return float(base_compile_opts["max_l2m_mb"])
    if base_compile_opts.get("max_l2m_size") is not None:
        return float(base_compile_opts["max_l2m_size"]) / (1024.0 * 1024.0)
    ref_info = scan_doc.get("ref_hbm_info") or scan_doc.get("ref_hbm") or {}
    if isinstance(ref_info, dict) and ref_info.get("l2m_mib") is not None:
        return float(ref_info["l2m_mib"])
    return None


def generate_candidates_from_scan(
    scan_doc: Dict[str, Any],
    base_compile_opts: Dict[str, Any],
    whole_chip_l2m_mb: float = 24.0,
    allow_e1: bool = False,
    equiv_scan_doc: Optional[Dict[str, Any]] = None,
    allow_l2m_search: bool = False,
    sweep_lgs: Tuple[int, ...] = (60,),
) -> List[Dict[str, Any]]:
    """Translate decoupled `bpu-qat-bc-equiv-opt` + `bpu-qat-bc-hpc-opt` scan reports into
    strict single-variable AKO iteration steps (`BC_EQUIV -> BC_HPC -> B`).

    Default search-space policy:
      1. L2M search is DISABLED by default (`allow_l2m_search=False`); `max_l2m_size` / `max_l2m_mb`
         stays strictly identical to the baseline model (`compile_opts.json` / `ref_deploy.hbm`).
      2. `max_layer_group_size` search evaluates ONLY `lg=60` (`sweep_lgs=(60,)`) by default.
    """
    regime_raw = str(scan_doc.get("regime") or scan_doc.get("recommended_regime") or "REGIME_1")
    candidates_raw = scan_doc.get("candidates") or scan_doc.get("top_modules") or []
    baseline_l2m_mb = _infer_baseline_l2m_mb(scan_doc, base_compile_opts)

    steps: List[Dict[str, Any]] = []
    cur_equiv: Dict[str, Any] = {
        "enable_bc_patch": False,
        "enable_redundancy_elim": True,
        "enable_cse": True,
        "enable_sibling_fusion": False,
        "fuse_conv": True,
        "fuse_linear": True,
        "protect_attention_qkv": True,
        "max_conv_out_channels": 512,
        "max_linear_out_channels": 18432,
        "allow_e1_commute": False,
        "allow_e1_rmsnorm_fusion": False,
        "allow_e1_mixed_out_fq": False,
        "replace_index_type": True,
        "cse_exclude_ops": [],
        "cse_exclude_mod_substrings": [],
    }
    cur_recipe: Dict[str, Any] = {
        "backend": "qat_bc",
        "forbid_post_convert_bc_edit": True,
        "replace_index_type": True,
        "shared_nhwc_producers": [],
        "regions": [],
        "skip_regions": [],
    }

    if equiv_scan_doc is not None:
        cse_cnt = int((equiv_scan_doc.get("e_cse") or {}).get("total_cse_eliminated") or 0)
        red_cnt = sum(int(v) for v in (equiv_scan_doc.get("e_redund") or {}).values())
        steps.append({
            "step_id": len(steps) + 1,
            "name": "e0_cse_and_redundancy_elim",
            "levels": ["BC_EQUIV"],
            "target_metric": "span_us",
            "hypothesis": (
                f"Apply pre-convert E0 equivalence passes E-REDUND ({red_cnt} rewrites: bounded f16 clip / "
                f"concat const fold / tile hoist) + E-CSE ({cse_cnt} duplicate ops across steps/blocks)"
            ),
            "equiv_spec": copy.deepcopy(cur_equiv),
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": {},
        })

        fuse_after = equiv_scan_doc.get("e_fuse_unlocked_after_cse") or {}
        strict_groups = int(fuse_after.get("conv1x1_group_count") or 0) + int(fuse_after.get("linear_group_count") or 0)
        if strict_groups > 0:
            cur_equiv = copy.deepcopy(cur_equiv)
            cur_equiv["enable_sibling_fusion"] = True
            steps.append({
                "step_id": len(steps) + 1,
                "name": "e0_sibling_projection_fusion",
                "levels": ["BC_EQUIV"],
                "target_metric": "ld_mb",
                "hypothesis": (
                    f"Enable E-FUSE horizontal sibling Conv1x1/4D-reshape-Linear fusion "
                    f"({strict_groups} E0 groups unlocked after CSE)"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {},
            })

        qkv_iso = equiv_scan_doc.get("e_fuse_unlocked_if_qkv_norm_isolated") or {}
        if int(qkv_iso.get("linear_group_count") or 0) > int(fuse_after.get("linear_group_count") or 0):
            eq_qkv = copy.deepcopy(cur_equiv)
            eq_qkv["enable_sibling_fusion"] = True
            eq_qkv["protect_attention_qkv"] = False
            steps.append({
                "step_id": len(steps) + 1,
                "name": "e0_norm_isolated_qkv_fusion",
                "levels": ["BC_EQUIV"],
                "target_metric": "tae_busy_us",
                "hypothesis": (
                    f"Extend E-FUSE to LayerNorm-isolated Attention Q/KV projections "
                    f"({qkv_iso.get('linear_group_count')} total Linear groups, preflight-verified SDPA count)"
                ),
                "equiv_spec": eq_qkv,
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {},
            })
    else:
        cur_equiv["enable_sibling_fusion"] = True
        steps.append({
            "step_id": 1,
            "name": "e0_pre_convert_equiv_passes",
            "levels": ["BC_EQUIV"],
            "target_metric": "span_us",
            "hypothesis": "Apply decoupled pre-convert E0 equivalence passes (E-REDUND + E-CSE + E-FUSE via bpu-qat-bc-equiv-opt)",
            "equiv_spec": copy.deepcopy(cur_equiv),
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": {},
        })

    # Regime 1 (`BC_HPC`): Add top Conv spill/transpose blocks one region per iteration.
    # Sync with `bpu-qat-bc-hpc-opt` v3.6:
    #   1) Deprioritize `BARRIER_RISK_OVERLAP` candidates (Law 7) and auto-enable fine-grained
    #      `block_partition` when high cross-module overlap is detected;
    #   2) Bind `in_layout="LsAny"`, `out_layout="Ls16WxC"`, and non-splitting `tiling=[[1, 1]]`
    #      so HBDK4 genuinely activates `b30fusion.generic` + Tier-1 L1M/L2M differentiation
    #      without redundant entry `trans_layout` or 3x3 halo tiling explosions;
    #   3) Respect baseline L2M lock: if baseline has L2M disabled (`<= 0`), force `L1M`.
    if "4" not in regime_raw and "2" not in regime_raw:
        ordered_cands = sorted(
            candidates_raw,
            key=lambda m: ("BARRIER_RISK_OVERLAP" in (m.get("flags") or []),),
        )
        added_regions: List[Dict[str, Any]] = []
        for idx, mod in enumerate(ordered_cands[:4]):
            prefix = mod.get("prefix") or mod.get("mod_prefix") or mod.get("module") or mod.get("name")
            if not prefix:
                continue
            conv_cnt = int(mod.get("conv_count") or mod.get("conv2d") or mod.get("eligible_convs") or 4)
            if conv_cnt <= 0:
                continue
            flags = list(mod.get("flags") or [])
            has_barrier_risk = "BARRIER_RISK_OVERLAP" in flags
            if conv_cnt <= 8 or (baseline_l2m_mb is not None and baseline_l2m_mb <= 0.0):
                mem_space = "L1M"
            else:
                mem_space = "Adaptive"
            reg_entry: Dict[str, Any] = {
                "name": f"r{idx+1}_{prefix.split('.')[-1]}",
                "mod_prefixes": [prefix],
                "prefix": prefix,
                "in_layout": "LsAny",
                "out_layout": "Ls16WxC",
                "layout": "Ls16WxC",
                "tiling": [[1, 1]],
                "memory": mem_space,
                "memory_space": mem_space,
            }
            if has_barrier_risk or conv_cnt > 16:
                reg_entry["block_partition"] = True
                reg_entry["max_convs_per_block"] = 8 if has_barrier_risk else 12
            added_regions = added_regions + [reg_entry]
            rec_i = copy.deepcopy(cur_recipe)
            rec_i["regions"] = copy.deepcopy(added_regions)
            barrier_note = " [BARRIER_RISK_OVERLAP: fine block_partition<=8]" if has_barrier_risk else ""
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"hpc_region_{reg_entry['name']}_{mem_space}",
                "levels": ["BC_HPC"],
                "target_metric": "st_mb",
                "hypothesis": (
                    f"Wrap {prefix} ({conv_cnt} convs) in Pure-NHWC HpcContext "
                    f"({mem_space}, in=LsAny, out=Ls16WxC, tiling=[[1,1]], baseline L2M locked) "
                    f"to activate on-chip residency and cut DDR activation spill{barrier_note}"
                ),
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": rec_i,
                "compile_opts_patch": {},
            })
        cur_recipe["regions"] = copy.deepcopy(added_regions)

    # Compiler schedule sweep (`B`: single value `lg=60` by default to avoid cold-cache blowup)
    for lg in sweep_lgs:
        if base_compile_opts.get("max_layer_group_size") == lg:
            continue
        steps.append({
            "step_id": len(steps) + 1,
            "name": f"sweep_max_lg_{lg}",
            "levels": ["B"],
            "target_metric": "ld_mb",
            "hypothesis": f"Tune compiler max_layer_group_size={lg} (single-point sweet spot, keeping L2M identical to baseline)",
            "equiv_spec": copy.deepcopy(cur_equiv),
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": {"max_layer_group_size": lg},
        })

    # Opt-in L2M quota search (DISABLED by default; L2M stays identical to baseline unless user explicitly requests L2M search)
    if allow_l2m_search:
        sweet_l2m = 8.0 if whole_chip_l2m_mb <= 12.0 else 12.0
        if baseline_l2m_mb != sweet_l2m:
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"lock_l2m_quota_{int(sweet_l2m)}m",
                "levels": ["B"],
                "target_metric": "LL2M",
                "hypothesis": f"Explicit opt-in L2M quota search {sweet_l2m:.0f} MiB (chip total {whole_chip_l2m_mb:.0f} MiB)",
                "equiv_spec": copy.deepcopy(cur_equiv),
                "recipe": copy.deepcopy(cur_recipe),
                "compile_opts_patch": {"max_l2m_mb": sweet_l2m},
            })

    # NOTE: High-priority E0 trunk NEVER mixes E1 candidates by default.
    # Only if a caller explicitly calls `generate_candidates_from_scan(..., allow_e1=True)` in legacy Python API
    # do we append E1 at the very end; CLI `plan-qat-bc` always isolates E1 into `state/qat_bc_e1_candidates.json`
    # for the post-E0 independent verification branch (`init-e1-branch` -> `ako/e1-opt`).
    for st in steps:
        st.setdefault("tier", "E0")

    if allow_e1:
        for e1_st in generate_e1_branch_candidates(
            base_equiv_spec=cur_equiv,
            base_recipe=cur_recipe,
            equiv_scan_doc=equiv_scan_doc,
        ):
            st_copy = copy.deepcopy(e1_st)
            st_copy["step_id"] = len(steps) + 1
            steps.append(st_copy)

    return steps


def generate_e1_branch_candidates(
    base_equiv_spec: Dict[str, Any],
    base_recipe: Dict[str, Any],
    equiv_scan_doc: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Generate post-E0 single-variable E1 mathematical-equivalence candidates for the
    independent `ako/e1-opt` verification branch. Each step carries `equiv_spec_patch` so
    consecutive E1 iterations stack cleanly on top of whichever prior E1 step won.
    """
    e1_info = (equiv_scan_doc or {}).get("e1_opportunities") or {}
    fuse_after = (equiv_scan_doc or {}).get("e_fuse_unlocked_after_cse") or {}
    raw_commute = (
        e1_info["resize_conv1x1_count"]
        if "resize_conv1x1_count" in e1_info
        else (fuse_after.get("resize_conv1x1_count") if equiv_scan_doc is not None else 1)
    )
    commute_cnt = int(raw_commute or 0)
    raw_rmsnorm = (
        e1_info["decomposed_rmsnorm_count"]
        if "decomposed_rmsnorm_count" in e1_info
        else (fuse_after.get("decomposed_rmsnorm_count") if equiv_scan_doc is not None else 1)
    )
    rmsnorm_cnt = int(raw_rmsnorm or 0)
    mixed_fq_cnt = int(e1_info.get("mixed_out_fq_extra_conv_groups") or 0) + int(
        e1_info.get("mixed_out_fq_extra_linear_groups") or 0
    )

    e1_steps: List[Dict[str, Any]] = []
    running_eq = copy.deepcopy(base_equiv_spec)

    if commute_cnt > 0:
        running_eq = copy.deepcopy(running_eq)
        running_eq["allow_e1_commute"] = True
        e1_steps.append({
            "step_id": len(e1_steps) + 1,
            "tier": "E1",
            "branch": "ako/e1-opt",
            "name": "e1_resize_conv_commutation",
            "levels": ["BC_EQUIV_E1"],
            "target_metric": "tae_busy_us",
            "hypothesis": (
                f"[Post-E0 E1 Branch] Enable Pass E1-COMMUTE ({commute_cnt} Resize2d <-> 1x1 Conv sites: "
                f"-75% 1x1 MACs & -50% upsample/transpose channels, gated by cos >= 0.999 & net gain vs E0 best)"
            ),
            "equiv_spec_patch": {"allow_e1_commute": True},
            "equiv_spec": copy.deepcopy(running_eq),
            "recipe": copy.deepcopy(base_recipe),
            "compile_opts_patch": {},
        })

    if rmsnorm_cnt > 0:
        running_eq = copy.deepcopy(running_eq)
        running_eq["allow_e1_rmsnorm_fusion"] = True
        e1_steps.append({
            "step_id": len(e1_steps) + 1,
            "tier": "E1",
            "branch": "ako/e1-opt",
            "name": "e1_decomposed_rmsnorm_fusion",
            "levels": ["BC_EQUIV_E1"],
            "target_metric": "vpu_busy_us",
            "hypothesis": (
                f"[Post-E0 E1 Branch] Enable Pass E1-RMSNORM ({rmsnorm_cnt} unrolled x*rsqrt(mean(x^2)+eps) "
                f"subgraphs folded into native hbir.rms_norm -> b30vpu.rmsnorm_head, gated by cos >= 0.999)"
            ),
            "equiv_spec_patch": {"allow_e1_rmsnorm_fusion": True},
            "equiv_spec": copy.deepcopy(running_eq),
            "recipe": copy.deepcopy(base_recipe),
            "compile_opts_patch": {},
        })

    if mixed_fq_cnt > 0 or equiv_scan_doc is None:
        running_eq = copy.deepcopy(running_eq)
        running_eq["enable_sibling_fusion"] = True
        running_eq["allow_e1_mixed_out_fq"] = True
        e1_steps.append({
            "step_id": len(e1_steps) + 1,
            "tier": "E1",
            "branch": "ako/e1-opt",
            "name": "e1_mixed_out_fq_sibling_fusion",
            "levels": ["BC_EQUIV_E1"],
            "target_metric": "ld_mb",
            "hypothesis": (
                f"[Post-E0 E1 Branch] Enable Pass E1-MIXED-FUSE (horizontal sibling Conv1x1/Linear fusion "
                f"across distinct output FakeQuant scales, preserving per-branch slice -> out_fq)"
            ),
            "equiv_spec_patch": {"enable_sibling_fusion": True, "allow_e1_mixed_out_fq": True},
            "equiv_spec": copy.deepcopy(running_eq),
            "recipe": copy.deepcopy(base_recipe),
            "compile_opts_patch": {},
        })

    return e1_steps


def cmd_plan_qat_bc(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    plan = json.load(open(os.path.join(ws, "plan.json"), encoding="utf-8"))
    base_opts = json.load(open(os.path.join(ws, "solution", "compile_opts.json"), encoding="utf-8"))
    qat_skill = os.path.expanduser(plan.get("qat_bc_skill_dir") or "~/.claude/skills/bpu-qat-bc-hpc-opt")
    equiv_skill = os.path.expanduser(plan.get("qat_bc_equiv_skill_dir") or "~/.claude/skills/bpu-qat-bc-equiv-opt")
    scan_py = os.path.join(qat_skill, "scripts", "scan_and_slice_bc.py")
    equiv_py = os.path.join(equiv_skill, "scripts", "run_qat_bc_equiv.py")

    equiv_scan_doc: Optional[Dict[str, Any]] = None
    if args.equiv_scan_json and os.path.isfile(args.equiv_scan_json):
        equiv_scan_doc = json.load(open(args.equiv_scan_json, encoding="utf-8"))

    scan_json = args.scan_json
    if not scan_json:
        src_bc = os.path.join(ws, "shared", "qat_source", "model_qat.bc")
        if not os.path.isfile(src_bc):
            raise SystemExit(f"Missing {src_bc} and no --scan-json provided")
        if equiv_scan_doc is None and os.path.isfile(equiv_py):
            equiv_json = os.path.join(ws, "state", "qat_equiv_scan_report.json")
            subprocess.run([sys.executable, equiv_py, "scan", "--bc", src_bc, "--out-json", equiv_json], check=True)
            equiv_scan_doc = json.load(open(equiv_json, encoding="utf-8"))
        scan_json = os.path.join(ws, "state", "qat_scan_report.json")
        cmd = [sys.executable, scan_py, "scan", "--bc", src_bc, "--out-json", scan_json]
        ref_hbm = os.path.join(ws, "shared", "qat_source", "ref_deploy.hbm")
        if os.path.isfile(ref_hbm):
            cmd.extend(["--ref-hbm", ref_hbm])
        if args.perf_json:
            cmd.extend(["--perf-json", args.perf_json])
        if args.occ_json:
            cmd.extend(["--mem-payload", args.occ_json])
        subprocess.run(cmd, check=True)
    elif equiv_scan_doc is None:
        default_eq = os.path.join(ws, "state", "qat_equiv_scan_report.json")
        if os.path.isfile(default_eq):
            equiv_scan_doc = json.load(open(default_eq, encoding="utf-8"))

    sweep_lgs = tuple(int(x.strip()) for x in str(args.sweep_lg).split(",") if x.strip())
    scan_doc = json.load(open(scan_json, encoding="utf-8"))
    # Phase 1 (Trunk): High-priority E0 ONLY (`allow_e1=False`)
    e0_steps = generate_candidates_from_scan(
        scan_doc=scan_doc,
        base_compile_opts=base_opts,
        whole_chip_l2m_mb=float(plan.get("whole_chip_l2m_mb") or 24.0),
        allow_e1=False,
        equiv_scan_doc=equiv_scan_doc,
        allow_l2m_search=bool(args.allow_l2m_search),
        sweep_lgs=sweep_lgs,
    )
    out_q = args.out or os.path.join(ws, "state", "qat_bc_candidates.json")
    os.makedirs(os.path.dirname(out_q), exist_ok=True)
    with open(out_q, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "workspace": ws,
                "phase": "PHASE_1_E0_HIGH_PRIORITY",
                "tier": "E0",
                "scan_source": scan_json,
                "steps": e0_steps,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Generated {len(e0_steps)} Phase-1 (High-Priority E0) QAT-BC AKO steps -> {out_q}")

    # Phase 2 (Post-E0 Independent Branch): Pre-stage E1 queue in separate file `state/qat_bc_e1_candidates.json`
    if not args.no_e1_branch:
        seed_eq = e0_steps[-1]["equiv_spec"] if e0_steps else {}
        seed_rec = e0_steps[-1]["recipe"] if e0_steps else {"backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": []}
        e1_steps = generate_e1_branch_candidates(
            base_equiv_spec=seed_eq,
            base_recipe=seed_rec,
            equiv_scan_doc=equiv_scan_doc,
        )
        out_e1 = args.out_e1 or os.path.join(ws, "state", "qat_bc_e1_candidates.json")
        with open(out_e1, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "workspace": ws,
                    "phase": "PHASE_2_POST_E0_INDEPENDENT_E1_BRANCH",
                    "tier": "E1",
                    "branch": "ako/e1-opt",
                    "requires_e0_sealed_first": True,
                    "scan_source": scan_json,
                    "steps": e1_steps,
                },
                fh,
                indent=2,
                ensure_ascii=False,
            )
        print(
            f"Pre-staged {len(e1_steps)} Phase-2 (Post-E0 Independent E1 Branch) steps -> {out_e1} "
            f"(run `init-e1-branch` after sealing E0 winner)"
        )


def _current_git_branch(ws: str) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def cmd_init_e1_branch(args: argparse.Namespace) -> None:
    """Seal the current high-priority E0 winner on the trunk and switch to an isolated
    Git branch (`ako/e1-opt`) for post-E0 E1 mathematical-equivalence iterations.
    """
    ws = os.path.abspath(args.workspace)
    base_ref = args.base_ref or "HEAD"
    branch_name = args.branch or "ako/e1-opt"

    rev = subprocess.run(
        ["git", "rev-parse", "--verify", base_ref],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    if rev.returncode != 0:
        raise SystemExit(
            f"Cannot resolve E0 anchor commit '{base_ref}' in {ws}; commit your sealed E0 winner before starting the E1 branch."
        )
    e0_sha = rev.stdout.strip()

    subprocess.run(["git", "tag", "-f", "ako-e0-sealed", e0_sha], cwd=ws, check=True)
    target_ws = ws
    if getattr(args, "worktree_dir", None):
        target_ws = os.path.abspath(args.worktree_dir)
        subprocess.run(["git", "worktree", "add", "-B", branch_name, target_ws, e0_sha], cwd=ws, check=True)
        # Carry untracked heavy shared/ fixtures (.bin, .npy, qat_source) and state/ helpers via symlinks
        for root_dir, _, files in os.walk(os.path.join(ws, "shared")):
            rel_root = os.path.relpath(root_dir, ws)
            dst_root = os.path.join(target_ws, rel_root)
            os.makedirs(dst_root, exist_ok=True)
            for fn in files:
                src_f = os.path.join(root_dir, fn)
                dst_f = os.path.join(dst_root, fn)
                if not os.path.exists(dst_f):
                    os.symlink(src_f, dst_f)
        for rel in ("state/prebuilt", "state/tools", "state/e0"):
            src_p = os.path.join(ws, rel)
            dst_p = os.path.join(target_ws, rel)
            if os.path.exists(src_p) and not os.path.exists(dst_p):
                os.makedirs(os.path.dirname(dst_p), exist_ok=True)
                os.symlink(src_p, dst_p)
    else:
        sol_dir = os.path.join(ws, "solution")
        if os.path.isdir(sol_dir):
            os.chmod(sol_dir, 0o755)
            for fn in os.listdir(sol_dir):
                fp = os.path.join(sol_dir, fn)
                if os.path.isfile(fp):
                    os.chmod(fp, 0o755 if fn == "build.py" or fn.endswith(".sh") else 0o644)
        subprocess.run(["git", "checkout", "-B", branch_name, e0_sha], cwd=ws, check=True)

    equiv_path = os.path.join(target_ws, "solution", "qat_bc_equiv_spec.json")
    rec_path = os.path.join(target_ws, "solution", "qat_bc_recipe.json")
    meta_path = os.path.join(target_ws, "solution", "solution_meta.json")

    base_equiv = json.load(open(equiv_path, encoding="utf-8")) if os.path.isfile(equiv_path) else {}
    base_rec = json.load(open(rec_path, encoding="utf-8")) if os.path.isfile(rec_path) else {
        "backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": []
    }
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}

    equiv_scan_doc: Optional[Dict[str, Any]] = None
    eq_scan_path = (
        args.equiv_scan_json
        or os.path.join(target_ws, "state", "qat_equiv_scan_report.json")
        or os.path.join(ws, "state", "qat_equiv_scan_report.json")
    )
    if os.path.isfile(eq_scan_path):
        equiv_scan_doc = json.load(open(eq_scan_path, encoding="utf-8"))

    e1_steps = generate_e1_branch_candidates(
        base_equiv_spec=base_equiv,
        base_recipe=base_rec,
        equiv_scan_doc=equiv_scan_doc,
    )
    out_e1 = args.out or os.path.join(target_ws, "state", "qat_bc_e1_candidates.json")
    os.makedirs(os.path.dirname(out_e1), exist_ok=True)
    with open(out_e1, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "workspace": target_ws,
                "e0_trunk_workspace": ws,
                "phase": "PHASE_2_POST_E0_INDEPENDENT_E1_BRANCH",
                "tier": "E1",
                "branch": branch_name,
                "e0_anchor_commit": e0_sha,
                "steps": e1_steps,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )

    new_meta = dict(meta)
    new_meta["equivalence_tier"] = "E1"
    new_meta["branch"] = branch_name
    new_meta["e0_anchor_commit"] = e0_sha
    new_meta["notes"] = f"Initialized independent post-E0 E1 branch {branch_name} from E0 anchor {e0_sha[:10]}"
    if os.path.isfile(meta_path):
        os.chmod(meta_path, 0o644)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2, ensure_ascii=False)

    print(
        f"Switched to independent E1 branch '{branch_name}' at {target_ws} anchored at E0 commit {e0_sha[:10]} "
        f"(tag: ako-e0-sealed) with {len(e1_steps)} E1 steps -> {out_e1}"
    )


def cmd_apply_step(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    meta_path = os.path.join(ws, "solution", "solution_meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}

    tier = args.tier
    if tier == "auto":
        cur_br = _current_git_branch(ws)
        if str(meta.get("equivalence_tier") or "").upper() == "E1" or cur_br.startswith(("ako/e1", "e1-")):
            tier = "E1"
        else:
            tier = "E0"

    default_q = (
        os.path.join(ws, "state", "qat_bc_e1_candidates.json")
        if tier == "E1"
        else os.path.join(ws, "state", "qat_bc_candidates.json")
    )
    q_path = args.queue or default_q
    doc = json.load(open(q_path, encoding="utf-8"))
    step = next((s for s in doc["steps"] if int(s["step_id"]) == int(args.step)), None)
    if step is None:
        raise SystemExit(f"Step {args.step} not found in {q_path}")

    step_tier = str(step.get("tier") or tier).upper()
    equiv_path = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
    rec_path = os.path.join(ws, "solution", "qat_bc_recipe.json")
    opts_path = os.path.join(ws, "solution", "compile_opts.json")

    opts = json.load(open(opts_path, encoding="utf-8"))
    new_opts = dict(opts)
    new_opts.update(step.get("compile_opts_patch") or {})

    new_meta = dict(meta)
    new_meta["iter"] = int(args.step)
    new_meta["equivalence_tier"] = step_tier
    new_meta["levels"] = list(step.get("levels") or ["BC_EQUIV"])
    new_meta["notes"] = step.get("hypothesis", "")

    if "equiv_spec_patch" in step and os.path.isfile(equiv_path):
        cur_eq = json.load(open(equiv_path, encoding="utf-8"))
        new_eq = dict(cur_eq)
        new_eq.update(step["equiv_spec_patch"] or {})
        with open(equiv_path, "w", encoding="utf-8") as fh:
            json.dump(new_eq, fh, indent=2, ensure_ascii=False)
    elif "equiv_spec" in step:
        with open(equiv_path, "w", encoding="utf-8") as fh:
            json.dump(step["equiv_spec"], fh, indent=2, ensure_ascii=False)

    if "recipe" in step:
        with open(rec_path, "w", encoding="utf-8") as fh:
            json.dump(step["recipe"], fh, indent=2, ensure_ascii=False)
    with open(opts_path, "w", encoding="utf-8") as fh:
        json.dump(new_opts, fh, indent=2, ensure_ascii=False)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2, ensure_ascii=False)
    print(f"Applied {step_tier} step {args.step} ({step['name']}) to {ws}/solution/")


def _collect_variant_args(build_dir: str) -> Tuple[str, List[str], Optional[str], Optional[str]]:
    hbm = os.path.join(build_dir, "model.hbm")
    dec = sorted(glob.glob(os.path.join(build_dir, "decoded", "**", "*.json"), recursive=True))
    logs = sorted(glob.glob(os.path.join(build_dir, "**", "*.core_0.log"), recursive=True))
    bc = os.path.join(build_dir, "model_convert.bc")
    return hbm, dec, (logs[len(logs) // 2] if logs else None), (bc if os.path.isfile(bc) else None)


def cmd_report(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    plan = json.load(open(os.path.join(ws, "plan.json"), encoding="utf-8"))
    perf_skill = os.path.expanduser(plan.get("perf_skill_dir") or "~/.claude/skills/bpu-hwperf-analyzer")
    runner_py = os.path.join(perf_skill, "scripts", "run_hwperf_analyzer.py")
    if not os.path.isfile(runner_py):
        raise SystemExit(f"run_hwperf_analyzer.py not found at {runner_py}")

    traj_dirs = sorted(glob.glob(os.path.join(ws, "trajectory", "*")))
    base_build = args.base_build
    final_build = args.final_build
    if not base_build:
        for td in traj_dirs:
            if td.endswith("_baseline") and os.path.isfile(os.path.join(td, "result.txt")):
                base_build = _parse_build_from_result(os.path.join(td, "result.txt"))
                break
    if not final_build:
        for td in reversed(traj_dirs):
            if os.path.basename(td).endswith(("_final", "_best")) or "iter-" in os.path.basename(td):
                rp = os.path.join(td, "result.txt")
                if os.path.isfile(rp):
                    final_build = _parse_build_from_result(rp)
                    if final_build:
                        break
    if not base_build or not final_build:
        raise SystemExit("Could not auto-locate baseline and final build directories; pass --base-build and --final-build")

    rep_dir = args.out_dir or os.path.join(ws, "perf_report_unified")
    os.makedirs(rep_dir, exist_ok=True)

    b_hbm, b_dec, b_log, b_bc = _collect_variant_args(base_build)
    cmd_base = [
        sys.executable, runner_py,
        "--label", "baseline", "--display", f"{plan['exp']} · Baseline",
        "--hbm", b_hbm, "--decoded", *b_dec,
        "--out-dir", os.path.join(rep_dir, "base"),
    ]
    if b_log:
        cmd_base.extend(["--hwperf-log", b_log])
    if b_bc:
        cmd_base.extend(["--bc", b_bc])
    subprocess.run(cmd_base, check=True)

    extra_bundles = [os.path.join(rep_dir, "base", "bundle_baseline.json")]
    if args.e0_build:
        e0_hbm, e0_dec, e0_log, e0_bc = _collect_variant_args(args.e0_build)
        cmd_e0 = [
            sys.executable, runner_py,
            "--label", "e0_winner", "--display", f"{plan['exp']} · E0 Sealed Winner (0-byte)",
            "--hbm", e0_hbm, "--decoded", *e0_dec,
            "--out-dir", os.path.join(rep_dir, "e0_winner"),
        ]
        if e0_log:
            cmd_e0.extend(["--hwperf-log", e0_log])
        if e0_bc:
            cmd_e0.extend(["--bc", e0_bc])
        subprocess.run(cmd_e0, check=True)
        extra_bundles.append(os.path.join(rep_dir, "e0_winner", "bundle_e0_winner.json"))

    f_hbm, f_dec, f_log, f_bc = _collect_variant_args(final_build)
    out_html = args.out_html or os.path.join(rep_dir, f"{plan['exp']}_ako_ab_all_in_one.html")
    cmd_fin = [
        sys.executable, runner_py,
        "--label", "final", "--display", f"{plan['exp']} · Optimized Final",
        "--hbm", f_hbm, "--decoded", *f_dec,
        "--out-dir", os.path.join(rep_dir, "final"),
        "--out-html", out_html,
        "--title", f"{plan['exp']} · AKO 多变体四账合一剖析报告",
    ]
    for eb in extra_bundles:
        cmd_fin.extend(["--extra-bundle", eb])
    if f_log:
        cmd_fin.extend(["--hwperf-log", f_log])
    if f_bc:
        cmd_fin.extend(["--bc", f_bc])
    if args.oe_bucket_dir:
        cmd_fin.extend(["--oe-bucket-dir", args.oe_bucket_dir])
    if args.verify_playwright:
        cmd_fin.append("--verify-playwright")
    subprocess.run(cmd_fin, check=True)

    # Deliverable B: 8-Section AKO Summary & Retrospective HTML Report (cross-linked with Deliverable A)
    if not getattr(args, "no_summary_html", False):
        summary_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_ako_summary_report.py")
        out_summary = getattr(args, "out_summary_html", None) or os.path.join(
            rep_dir, f"{plan['exp']}_ako_summary_report.html"
        )
        deliv_a_href = os.path.basename(out_html)
        if args.oe_bucket_dir and args.oe_bucket_dir.startswith("/horizon-bucket/"):
            rel_oe = args.oe_bucket_dir[len("/horizon-bucket/"):]
            deliv_a_href = f"https://hviz.aidi.hobot.cc/file/static?filePath=dmpv2://{rel_oe}/{os.path.basename(out_html)}"
        cmd_sum = [
            sys.executable,
            summary_py,
            "--workspace", ws,
            "--deliverable-a-href", deliv_a_href,
            "--out-html", out_summary,
        ]
        if getattr(args, "e1_workspace", None):
            cmd_sum.extend(["--e1-workspace", args.e1_workspace])
        if args.oe_bucket_dir:
            cmd_sum.extend(["--oe-bucket-dir", args.oe_bucket_dir])
            if args.oe_bucket_dir.startswith("/horizon-bucket/"):
                cmd_sum.extend(["--oe-prefix-uri", f"dmpv2://{args.oe_bucket_dir[len('/horizon-bucket/'):]}"])
        subprocess.run(cmd_sum, check=True)


def run_self_test() -> None:
    scan_l2m0 = {
        "regime": "REGIME_1_SPILL_OR_TRANSPOSE_4D_CONV",
        "ref_hbm_info": {"l2m_mib": 0.0},
        "candidates": [{"prefix": "backbone.stage3", "conv_count": 12}],
    }
    equiv_scan = {
        "e_cse": {"total_cse_eliminated": 42},
        "e_redund": {"bypassed_redundant_fqs": 5},
        "e_fuse_unlocked_after_cse": {"conv1x1_group_count": 0, "linear_group_count": 6},
        "e_fuse_unlocked_if_qkv_norm_isolated": {"linear_group_count": 6},
        "e1_opportunities": {
            "resize_conv1x1_count": 3,
            "decomposed_rmsnorm_count": 16,
            "mixed_out_fq_extra_conv_groups": 0,
            "mixed_out_fq_extra_linear_groups": 0,
        },
    }
    # 1. Default Phase-1 (High-Priority E0): NO E1 steps, NO L2M search, ONLY lg=60 search
    steps_default = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_l2m_mb": None},
        equiv_scan_doc=equiv_scan,
    )
    names = [s["name"] for s in steps_default]
    assert all(s.get("tier") == "E0" for s in steps_default), f"Found non-E0 step in E0 trunk: {steps_default}"
    assert not any(n.startswith("e1_") for n in names), f"Unexpected E1 step in E0 trunk: {names}"
    assert not any("l2m" in n.lower() for n in names), f"Unexpected L2M search step in default mode: {names}"
    lg_steps = [s for s in steps_default if s["name"].startswith("sweep_max_lg_")]
    assert [s["name"] for s in lg_steps] == ["sweep_max_lg_60"], f"Expected only sweep_max_lg_60, got {lg_steps}"
    for s in steps_default:
        patch = s.get("compile_opts_patch") or {}
        assert "max_l2m_mb" not in patch and "max_l2m_size" not in patch, f"Mutated L2M in default mode: {s}"
        for reg in s["recipe"].get("regions", []):
            assert reg["memory"] == "L1M", f"Expected L1M under baseline L2M=0, got {reg}"

    # 2. Phase-2 (Post-E0 Independent E1 Branch): generated cleanly after E0 winner
    e1_steps = generate_e1_branch_candidates(
        base_equiv_spec=steps_default[-1]["equiv_spec"],
        base_recipe=steps_default[-1]["recipe"],
        equiv_scan_doc=equiv_scan,
    )
    assert [s["name"] for s in e1_steps] == [
        "e1_resize_conv_commutation",
        "e1_decomposed_rmsnorm_fusion",
    ]
    assert all(s["tier"] == "E1" and s["branch"] == "ako/e1-opt" for s in e1_steps)

    # 3. When baseline already has max_layer_group_size=60, 0 extra lg sweep steps are emitted
    steps_already_lg60 = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_layer_group_size": 60, "max_l2m_size": 0},
        equiv_scan_doc=equiv_scan,
    )
    assert not any(s["name"].startswith("sweep_max_lg_") for s in steps_already_lg60)

    # 4. Explicit opt-in `--allow-l2m-search` enables L2M quota candidate
    steps_optin_l2m = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_l2m_mb": None},
        equiv_scan_doc=equiv_scan,
        allow_l2m_search=True,
    )
    assert any(s["name"] == "lock_l2m_quota_12m" for s in steps_optin_l2m)
    print("SELF_TEST=PASS (Phase-1 E0 priority + Phase-2 isolated E1 branch + baseline L2M lock + single lg=60)")


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_test()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser(
        "plan-qat-bc",
        help="Generate Phase-1 (high-priority E0) trunk queue + Phase-2 (post-E0 isolated E1 branch) queue",
    )
    p_plan.add_argument("--workspace", default=".")
    p_plan.add_argument("--scan-json", default=None, help="Precomputed hpc scan_report.json (runs scan_and_slice_bc if omitted)")
    p_plan.add_argument("--equiv-scan-json", default=None, help="Optional precomputed equiv_scan.json from bpu-qat-bc-equiv-opt")
    p_plan.add_argument("--perf-json", default=None)
    p_plan.add_argument("--occ-json", default=None)
    p_plan.add_argument("--allow-e1", action="store_true", help="Kept for backward compatibility; E1 is always isolated in state/qat_bc_e1_candidates.json")
    p_plan.add_argument("--no-e1-branch", action="store_true", default=False, help="Skip generating post-E0 E1 branch queue")
    p_plan.add_argument(
        "--allow-l2m-search",
        action="store_true",
        default=False,
        help="Opt-in L2M quota search (disabled by default; L2M stays identical to baseline)",
    )
    p_plan.add_argument(
        "--sweep-lg",
        default="60",
        help="Comma-separated max_layer_group_size candidates to search (default: '60' single value)",
    )
    p_plan.add_argument("--out", default=None, help="Output path for Phase-1 E0 candidate queue")
    p_plan.add_argument("--out-e1", default=None, help="Output path for Phase-2 E1 branch candidate queue")
    p_plan.set_defaults(func=cmd_plan_qat_bc)

    p_e1 = sub.add_parser(
        "init-e1-branch",
        help="Tag current sealed E0 winner (`ako-e0-sealed`) and switch to independent Git branch `ako/e1-opt`",
    )
    p_e1.add_argument("--workspace", default=".")
    p_e1.add_argument("--base-ref", default="HEAD", help="Git ref/commit of sealed E0 winner (default: HEAD)")
    p_e1.add_argument("--branch", default="ako/e1-opt", help="Independent Git branch name for E1 iterations")
    p_e1.add_argument(
        "--worktree-dir",
        default=None,
        help="Optional separate Git worktree directory for `ako/e1-opt` so the sealed E0 workspace stays untouched",
    )
    p_e1.add_argument("--equiv-scan-json", default=None)
    p_e1.add_argument("--out", default=None)
    p_e1.set_defaults(func=cmd_init_e1_branch)

    p_app = sub.add_parser("apply-step", help="Write step K from E0 trunk or E1 branch candidate queue into solution/")
    p_app.add_argument("--workspace", default=".")
    p_app.add_argument("--queue", default=None)
    p_app.add_argument("--tier", choices=("auto", "E0", "E1"), default="auto")
    p_app.add_argument("--step", type=int, required=True)
    p_app.set_defaults(func=cmd_apply_step)

    p_rep = sub.add_parser(
        "report",
        help="Build cross-linked Deliverable A (All-in-One HWPERF HTML) + Deliverable B (8-section AKO Summary HTML)",
    )
    p_rep.add_argument("--workspace", default=".")
    p_rep.add_argument("--e1-workspace", default=None, help="Optional `ako/e1-opt` branch worktree directory to merge into Deliverable B")
    p_rep.add_argument("--base-build", default=None)
    p_rep.add_argument("--e0-build", default=None, help="Optional E0 sealed winner build dir when reporting from E1 branch")
    p_rep.add_argument("--final-build", default=None)
    p_rep.add_argument("--out-dir", default=None)
    p_rep.add_argument("--out-html", default=None)
    p_rep.add_argument("--out-summary-html", default=None, help="Output path for Deliverable B 8-section summary HTML")
    p_rep.add_argument("--no-summary-html", action="store_true", default=False, help="Skip generating Deliverable B summary HTML")
    p_rep.add_argument("--oe-bucket-dir", default=None)
    p_rep.add_argument("--verify-playwright", action="store_true")
    p_rep.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
