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
        "stage_hbo": {"enabled": False, "stage_lgs": [], "no_input_no_padding": False, "no_output_no_padding": False},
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
    # Respect baseline L2M setting: if baseline has L2M disabled (`<= 0`), never emit L2M regions;
    # otherwise use L1M for <=8 convs and Adaptive (which follows baseline L2M) for larger blocks.
    if "4" not in regime_raw and "2" not in regime_raw:
        added_regions: List[Dict[str, Any]] = []
        for idx, mod in enumerate(candidates_raw[:4]):
            prefix = mod.get("prefix") or mod.get("module") or mod.get("name")
            if not prefix:
                continue
            conv_cnt = int(mod.get("conv_count") or mod.get("eligible_convs") or 4)
            if conv_cnt <= 0:
                continue
            if conv_cnt <= 8 or (baseline_l2m_mb is not None and baseline_l2m_mb <= 0.0):
                mem_space = "L1M"
            else:
                mem_space = "Adaptive"
            reg_entry = {
                "name": f"r{idx+1}_{prefix.split('.')[-1]}",
                "mod_prefixes": [prefix],
                "prefix": prefix,
                "layout": "Ls16WxC",
                "memory": mem_space,
                "memory_space": mem_space,
            }
            added_regions = added_regions + [reg_entry]
            rec_i = copy.deepcopy(cur_recipe)
            rec_i["regions"] = copy.deepcopy(added_regions)
            steps.append({
                "step_id": len(steps) + 1,
                "name": f"hpc_region_{reg_entry['name']}_{mem_space}",
                "levels": ["BC_HPC"],
                "target_metric": "st_mb",
                "hypothesis": f"Wrap {prefix} ({conv_cnt} convs) in Pure-NHWC HpcContext ({mem_space}, inheriting baseline L2M) to cut DDR activation spill",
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

    # Optional E1 mathematical-equivalence pass (`E-COMMUTE`: Resize2d <-> 1x1 Conv in `bpu-qat-bc-equiv-opt`)
    if allow_e1:
        eq_e1 = copy.deepcopy(cur_equiv)
        eq_e1["allow_e1_commute"] = True
        steps.append({
            "step_id": len(steps) + 1,
            "name": "e1_resize_conv_commutation",
            "levels": ["BC_EQUIV"],
            "target_metric": "TAE",
            "hypothesis": "Enable E1 Pass E-COMMUTE (Resize2d <-> 1x1 Conv low-res commutation via bpu-qat-bc-equiv-opt, gated by cos >= 0.999)",
            "equiv_spec": eq_e1,
            "recipe": copy.deepcopy(cur_recipe),
            "compile_opts_patch": {},
        })

    return steps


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

    sweep_lgs = tuple(int(x.strip()) for x in str(args.sweep_lg).split(",") if x.strip())
    scan_doc = json.load(open(scan_json, encoding="utf-8"))
    steps = generate_candidates_from_scan(
        scan_doc=scan_doc,
        base_compile_opts=base_opts,
        whole_chip_l2m_mb=float(plan.get("whole_chip_l2m_mb") or 24.0),
        allow_e1=args.allow_e1,
        equiv_scan_doc=equiv_scan_doc,
        allow_l2m_search=bool(args.allow_l2m_search),
        sweep_lgs=sweep_lgs,
    )
    out_q = args.out or os.path.join(ws, "state", "qat_bc_candidates.json")
    os.makedirs(os.path.dirname(out_q), exist_ok=True)
    with open(out_q, "w", encoding="utf-8") as fh:
        json.dump({"workspace": ws, "scan_source": scan_json, "steps": steps}, fh, indent=2, ensure_ascii=False)
    print(f"Generated {len(steps)} single-variable QAT-BC AKO steps -> {out_q}")


def cmd_apply_step(args: argparse.Namespace) -> None:
    ws = os.path.abspath(args.workspace)
    q_path = args.queue or os.path.join(ws, "state", "qat_bc_candidates.json")
    doc = json.load(open(q_path, encoding="utf-8"))
    step = next((s for s in doc["steps"] if int(s["step_id"]) == int(args.step)), None)
    if step is None:
        raise SystemExit(f"Step {args.step} not found in {q_path}")

    equiv_path = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
    rec_path = os.path.join(ws, "solution", "qat_bc_recipe.json")
    opts_path = os.path.join(ws, "solution", "compile_opts.json")
    meta_path = os.path.join(ws, "solution", "solution_meta.json")

    opts = json.load(open(opts_path, encoding="utf-8"))
    new_opts = dict(opts)
    new_opts.update(step.get("compile_opts_patch") or {})

    meta = json.load(open(meta_path, encoding="utf-8"))
    new_meta = dict(meta)
    new_meta["iter"] = int(args.step)
    new_meta["levels"] = list(step.get("levels") or ["BC_EQUIV"])
    new_meta["notes"] = step.get("hypothesis", "")

    if "equiv_spec" in step:
        with open(equiv_path, "w", encoding="utf-8") as fh:
            json.dump(step["equiv_spec"], fh, indent=2, ensure_ascii=False)
    with open(rec_path, "w", encoding="utf-8") as fh:
        json.dump(step["recipe"], fh, indent=2, ensure_ascii=False)
    with open(opts_path, "w", encoding="utf-8") as fh:
        json.dump(new_opts, fh, indent=2, ensure_ascii=False)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(new_meta, fh, indent=2, ensure_ascii=False)
    print(f"Applied step {args.step} ({step['name']}) to {ws}/solution/")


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

    f_hbm, f_dec, f_log, f_bc = _collect_variant_args(final_build)
    out_html = args.out_html or os.path.join(rep_dir, f"{plan['exp']}_ako_ab_all_in_one.html")
    cmd_fin = [
        sys.executable, runner_py,
        "--label", "final", "--display", f"{plan['exp']} · Optimized Final",
        "--hbm", f_hbm, "--decoded", *f_dec,
        "--extra-bundle", os.path.join(rep_dir, "base", "bundle_baseline.json"),
        "--out-dir", os.path.join(rep_dir, "final"),
        "--out-html", out_html,
        "--title", f"{plan['exp']} · AKO Baseline vs Final 四账合一剖析报告",
    ]
    if f_log:
        cmd_fin.extend(["--hwperf-log", f_log])
    if f_bc:
        cmd_fin.extend(["--bc", f_bc])
    if args.oe_bucket_dir:
        cmd_fin.extend(["--oe-bucket-dir", args.oe_bucket_dir])
    if args.verify_playwright:
        cmd_fin.append("--verify-playwright")
    subprocess.run(cmd_fin, check=True)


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
    }
    # 1. Default policy: NO L2M search, ONLY lg=60 search, and L1M-only regions when baseline L2M == 0
    steps_default = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_l2m_mb": None},
        equiv_scan_doc=equiv_scan,
    )
    names = [s["name"] for s in steps_default]
    assert not any("l2m" in n.lower() for n in names), f"Unexpected L2M search step in default mode: {names}"
    lg_steps = [s for s in steps_default if s["name"].startswith("sweep_max_lg_")]
    assert [s["name"] for s in lg_steps] == ["sweep_max_lg_60"], f"Expected only sweep_max_lg_60, got {lg_steps}"
    for s in steps_default:
        patch = s.get("compile_opts_patch") or {}
        assert "max_l2m_mb" not in patch and "max_l2m_size" not in patch, f"Mutated L2M in default mode: {s}"
        for reg in s["recipe"].get("regions", []):
            assert reg["memory"] == "L1M", f"Expected L1M under baseline L2M=0, got {reg}"

    # 2. When baseline already has max_layer_group_size=60, 0 extra lg sweep steps are emitted
    steps_already_lg60 = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_layer_group_size": 60, "max_l2m_size": 0},
        equiv_scan_doc=equiv_scan,
    )
    assert not any(s["name"].startswith("sweep_max_lg_") for s in steps_already_lg60)

    # 3. Explicit opt-in `--allow-l2m-search` enables L2M quota candidate
    steps_optin_l2m = generate_candidates_from_scan(
        scan_doc=scan_l2m0,
        base_compile_opts={"max_l2m_mb": None},
        equiv_scan_doc=equiv_scan,
        allow_l2m_search=True,
    )
    assert any(s["name"] == "lock_l2m_quota_12m" for s in steps_optin_l2m)
    print("SELF_TEST=PASS (default: L2M locked to baseline, single-point lg=60 search)")


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_test()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan-qat-bc", help="Generate single-variable QAT-BC AKO steps from equiv_scan + hpc_scan + occ.json")
    p_plan.add_argument("--workspace", default=".")
    p_plan.add_argument("--scan-json", default=None, help="Precomputed hpc scan_report.json (runs scan_and_slice_bc if omitted)")
    p_plan.add_argument("--equiv-scan-json", default=None, help="Optional precomputed equiv_scan.json from bpu-qat-bc-equiv-opt")
    p_plan.add_argument("--perf-json", default=None)
    p_plan.add_argument("--occ-json", default=None)
    p_plan.add_argument("--allow-e1", action="store_true")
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
    p_plan.add_argument("--out", default=None)
    p_plan.set_defaults(func=cmd_plan_qat_bc)

    p_app = sub.add_parser("apply-step", help="Write step K from candidate queue into solution/")
    p_app.add_argument("--workspace", default=".")
    p_app.add_argument("--queue", default=None)
    p_app.add_argument("--step", type=int, required=True)
    p_app.set_defaults(func=cmd_apply_step)

    p_rep = sub.add_parser("report", help="Build unified single-file Baseline vs Final All-in-One HTML via bpu-hwperf-analyzer")
    p_rep.add_argument("--workspace", default=".")
    p_rep.add_argument("--base-build", default=None)
    p_rep.add_argument("--final-build", default=None)
    p_rep.add_argument("--out-dir", default=None)
    p_rep.add_argument("--out-html", default=None)
    p_rep.add_argument("--oe-bucket-dir", default=None)
    p_rep.add_argument("--verify-playwright", action="store_true")
    p_rep.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
