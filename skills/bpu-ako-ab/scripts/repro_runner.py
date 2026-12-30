#!/usr/bin/env python3
"""Zero-Agent, Zero-Skill-Dependency Deterministic Recipe Reproducer (`_shared_runtime/repro_runner.py`).

Bundled directly into `<out_dir>/assets/_shared_runtime/` by `export_recipes.py` and invoked
by the standalone `<model>__<tier>.sh` wrapper. Requires ONLY the target Python environment
with `hbdk4` installed (zero Claude / Agent / `~/.claude/skills` dependency).

Enforces Fail-Closed Gates:
  - G2 (exit 4):   Verify `RUNTIME_MANIFEST.sha256` + asset config integrity before execution.
  - G3 (exit 5):   Probe active `hbdk4` toolchain digest vs bound recipe `toolchain_digest`.
  - G3.5 (exit 7): On `MODEL_BC` override / SHA drift, verify 6-layer MLIR topology & quant-schema
                   fingerprint BEFORE compiling (passes weights/min-max-only retrains silently;
                   fails fast on structural/quant-schema drift unless `ALLOW_TOPOLOGY_DRIFT=1`).
  - G4 (exit 6):   In Strict Repro mode, assert `sha256(out.hbm) == expected_hbm_sha256`.
  - G5:            In Override mode (`MODEL_BC` / `REF_HBM` / `ALLOW_TOOLCHAIN_DRIFT=1` /
                   `ALLOW_TOPOLOGY_DRIFT=1`), write structured `repro_receipt.json` flagging
                   `requires_board_revalidation: true`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

RUNTIME_DIR = os.path.dirname(os.path.abspath(__file__))
if RUNTIME_DIR not in sys.path:
    sys.path.insert(0, RUNTIME_DIR)

import toolchain_probe as tp  # noqa: E402
import topology_fingerprint as tfp  # noqa: E402

EXIT_OK = 0
EXIT_RUNTIME_INTEGRITY = 4
EXIT_TOOLCHAIN_DRIFT = 5
EXIT_SHA_MISMATCH = 6
EXIT_TOPOLOGY_DRIFT = 7
EXIT_ANCHOR_UNSUPPORTED = 8
EXIT_CONFIG_ERROR = 2

DEFAULT_STACK_LIMIT_BYTES = 64 * 1024 * 1024  # 64 MiB (equivalent to `ulimit -s 65536`)
DEFAULT_OMP_STACKSIZE = "64M"

# Self-contained mirror of `compiler_presets.HARD_FORBIDDEN_ENVS` (zero skill-dir dependency).
# Default behavior during zero-agent replay: strip any matching forbidden env, log [G1.5 SAFETY-STRIP],
# record in `repro_receipt.json`, and relax Gate G4 old HBM SHA check (`requires_board_revalidation=True`)
# unless the caller explicitly sets `--allow-forbidden-env` / `ALLOW_FORBIDDEN_ENV=1`.
_HARD_FORBIDDEN_ENVS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": (
        ("1", "true", "on", "yes"),
        "neg-fillback-b30-ooo-load-hang (Feishu TF8Xd7WW9oopZPxyUA9cumggnAc): BPU 557 / silent hang",
    ),
    "COMPRESS_ENABLE": (("1", "true", "on"), "L2 negative: B30P severe regression"),
    "HBDK_VPU_PREFETCH": (("1", "true", "on"), "L2 negative: VPU prefetch regression"),
    "HBDK_VPU_PRELOAD": (("1", "true", "on"), "L2 negative: VPU preload regression"),
    "DEV_B30_TRANS_AAE_SHARE_PORT": (("0", "false", "off"), "L2 negative: disables TRANS/AAE port sharing"),
    "HBDK_FORCE_F32_SOFTMAX": (("1", "true", "on"), "L2 negative: severe latency blowup"),
}


def _raise_stack_limit_best_effort() -> Tuple[int, str]:
    """Raise RLIMIT_STACK toward 64 MiB (`ulimit -s 65536`) & set `OMP_STACKSIZE=64M` for large-LG safety."""
    os.environ.setdefault("OMP_STACKSIZE", DEFAULT_OMP_STACKSIZE)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        target = DEFAULT_STACK_LIMIT_BYTES
        if hard != resource.RLIM_INFINITY:
            target = min(target, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_STACK, (target, hard))
            soft = target
        return int(soft), os.environ.get("OMP_STACKSIZE", DEFAULT_OMP_STACKSIZE)
    except Exception:
        return -1, os.environ.get("OMP_STACKSIZE", DEFAULT_OMP_STACKSIZE)


def _strip_hard_forbidden_envs(
    explicit_env: Dict[str, Any],
    *,
    allow_forbidden_env: bool = False,
) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """Strip hard-forbidden compiler envs (e.g. `DEV_B30_ENABLE_OUT_OF_ORDER_LOAD=1`) unless opted in."""
    clean: Dict[str, str] = {}
    stripped: List[Dict[str, str]] = []
    for raw_k, raw_v in explicit_env.items():
        k = str(raw_k).strip()
        v = str(raw_v).strip()
        rule = _HARD_FORBIDDEN_ENVS.get(k)
        if rule is not None and not allow_forbidden_env:
            bad_vals, reason = rule
            if v.lower() in bad_vals:
                stripped.append({"env": k, "value": v, "reason": reason})
                continue
        clean[k] = v
    return clean, stripped


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest(manifest_path: str, base_dir: str) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not os.path.isfile(manifest_path):
        return False, [f"missing manifest: {manifest_path}"]
    with open(manifest_path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                errors.append(f"malformed manifest line: {line}")
                continue
            exp_sha, rel_path = parts[0], parts[1].lstrip("*")
            full = os.path.join(base_dir, rel_path)
            if not os.path.isfile(full):
                errors.append(f"missing file: {rel_path}")
                continue
            act_sha = sha256_file(full)
            if act_sha != exp_sha:
                errors.append(f"sha mismatch for {rel_path}: expected={exp_sha[:12]} actual={act_sha[:12]}")
    return len(errors) == 0, errors


def _resolve_rel(recipes_root: str, maybe_rel: Optional[str]) -> Optional[str]:
    if not maybe_rel:
        return None
    if os.path.isabs(maybe_rel):
        return maybe_rel
    return os.path.abspath(os.path.join(recipes_root, maybe_rel))


def _has_active_equiv_stage(equiv_spec: Dict[str, Any]) -> bool:
    return any(
        bool(equiv_spec.get(k))
        for k in (
            "enable_bc_patch",
            "enable_redundancy_elim",
            "enable_cse",
            "enable_sibling_fusion",
            "enable_homog_separable_1d",
            "enable_f16_sat_clip_bypass",
            "enable_layernorm_pre_transpose",
            "enable_concat_flatten",
            "enable_zero_keepalive_reassoc",
            "enable_warp_batch_fusion",
            "enable_f16_mul_roundtrip_elim",
            "enable_token_2d_balance",
            "enable_channel_pad_align",
            "allow_e1_commute",
            "allow_e1_rmsnorm_fusion",
            "allow_e1_mixed_out_fq",
            "allow_e1_linear_shaping",
        )
    )


_ALLOWED_HBDK_COMPILE_KEYS = frozenset(
    {
        "opt",
        "jobs",
        "max_time_per_fc",
        "debug",
        "progress_bar",
        "advice",
        "balance",
        "input_no_padding",
        "output_no_padding",
        "max_l2m_size",
        "cache_mode",
        "cache_path",
        "enable_hpc",
        "enable_broadcast_const_fold",
        "enable_merge_layer",
        "max_layer_group_size",
        "alloc_l2m_only_for_specified",
        "print_l2m_search_report",
    }
)


def _canonical_scratch_hbm_name(recipe_doc: Dict[str, Any]) -> str:
    """Return canonical HBM basename embedded into ELF `.strtab` STT_FILE during sealing."""
    sp = recipe_doc.get("source_provenance") or {}
    champ = str(sp.get("champion_label") or "").strip()
    if champ:
        return champ if champ.lower().endswith(".hbm") else f"{champ}.hbm"
    return "model.hbm"


def _build_exact_compile_kwargs(
    contract: Dict[str, Any],
    stage2: Dict[str, Any],
    compile_opts: Dict[str, Any],
    jobs: int,
    cache_dir: Optional[str],
    eff_debug: bool,
    eff_l2m: Optional[int],
) -> Dict[str, Any]:
    """Build `hbdk4.compiler.compile` kwargs preserving `compile_opts.json` extra-key insertion order."""
    ckw: Dict[str, Any] = {"march": str(contract.get("march") or "nash-p")}
    for k, v in compile_opts.items():
        if k in _ALLOWED_HBDK_COMPILE_KEYS and v is not None:
            ckw[k] = v

    ckw["opt"] = int(stage2.get("opt", compile_opts.get("opt", 2)))
    ckw["jobs"] = int(jobs)
    ckw["balance"] = int(stage2.get("balance", compile_opts.get("balance", 100)))
    ckw["debug"] = bool(eff_debug)
    if "enable_hpc" not in ckw or stage2.get("enable_hpc") is not None:
        ckw["enable_hpc"] = bool(stage2.get("enable_hpc", compile_opts.get("enable_hpc", True)))
    if contract.get("input_no_padding") or compile_opts.get("input_no_padding"):
        ckw["input_no_padding"] = True
    if contract.get("output_no_padding") or compile_opts.get("output_no_padding"):
        ckw["output_no_padding"] = True
    if eff_l2m is not None:
        ckw["max_l2m_size"] = int(eff_l2m)

    lg = stage2.get("max_layer_group_size", compile_opts.get("max_layer_group_size"))
    if lg is not None:
        ckw["max_layer_group_size"] = int(lg)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        ckw["cache_mode"] = "enable"
        ckw["cache_path"] = os.path.abspath(cache_dir)
    return ckw


def _is_already_converted_backend_bc(bc_path: str) -> bool:
    """Detect whether `bc_path` is already a post-convert backend BC (`b30`/`hbdk`, no `hbir`)."""
    try:
        from hbdk4.compiler import load  # type: ignore

        mod = load(bc_path)
        dialects = set()
        for fn in mod.functions:
            for op in fn.operations:
                op_t = str(getattr(op, "type", "") or getattr(op, "name", ""))
                if "." in op_t:
                    dialects.add(op_t.split(".", 1)[0])
                if len(dialects) >= 6:
                    break
        return ("hbir" not in dialects) and bool(dialects & {"b30", "b30vpu", "b25", "hbdk"})
    except Exception:
        return False


def _run_snapshot_compile(
    snapshot_bc: str,
    out_hbm: str,
    recipe_doc: Dict[str, Any],
    compile_opts: Dict[str, Any],
    jobs: int,
    cache_dir: Optional[str],
    ref_hbm: Optional[str] = None,
) -> None:
    contract = recipe_doc.get("contract") or {}
    stage2 = (recipe_doc.get("pipeline") or {}).get("stage2_hpc_and_compile") or {}
    eff_debug = contract.get("debug_info")
    if eff_debug is None:
        eff_debug = True
    eff_l2m = contract.get("baseline_l2m_bytes")
    if ref_hbm and os.path.isfile(ref_hbm) and (contract.get("debug_info") is None or eff_l2m is None):
        hpc_dir = os.path.join(RUNTIME_DIR, "hpc")
        if hpc_dir not in sys.path:
            sys.path.insert(0, hpc_dir)
        try:
            from qat_bc_graph_passes import inspect_reference_hbm  # type: ignore

            ref_info = inspect_reference_hbm(ref_hbm)
            if contract.get("debug_info") is None and ref_info.get("has_debug_info") is not None:
                eff_debug = bool(ref_info["has_debug_info"])
            if eff_l2m is None and ref_info.get("max_l2m_bytes") is not None:
                eff_l2m = int(ref_info["max_l2m_bytes"])
        except Exception:
            pass

    ckw = _build_exact_compile_kwargs(
        contract=contract,
        stage2=stage2,
        compile_opts=compile_opts,
        jobs=int(jobs),
        cache_dir=cache_dir,
        eff_debug=bool(eff_debug),
        eff_l2m=eff_l2m,
    )
    child_env = dict(os.environ)
    if "max_layer_group_size" in ckw:
        child_env["MAX_LAYER_GROUP_SIZE"] = str(int(ckw["max_layer_group_size"]))

    # Run `hbdk4.compiler.compile` in a fresh subprocess so C++ `EnvVarSetup` static constructor
    # captures `explicit_env` (parent process already imported `hbdk4` during `probe_toolchain`).
    canon_name = _canonical_scratch_hbm_name(recipe_doc)
    child_code = (
        "import json, sys; "
        "from hbdk4.compiler import compile as hb_compile, load; "
        "cfg = json.load(open(sys.argv[1], encoding='utf-8')); "
        "hb_compile(load(cfg['bc']), cfg['out'], **cfg['ckw'])"
    )
    with tempfile.TemporaryDirectory(prefix="ako_repro_snap_") as scratch:
        scratch_hbm = os.path.join(scratch, canon_name)
        cfg_json = os.path.join(scratch, "_snap_compile_cfg.json")
        with open(cfg_json, "w", encoding="utf-8") as fh:
            json.dump({"bc": os.path.abspath(snapshot_bc), "out": scratch_hbm, "ckw": ckw}, fh)
        subprocess.run([sys.executable, "-c", child_code, cfg_json], cwd=scratch, env=child_env, check=True)
        os.makedirs(os.path.dirname(os.path.abspath(out_hbm)), exist_ok=True)
        shutil.copyfile(scratch_hbm, out_hbm)


def _run_qat_bc_full(
    recipes_root: str,
    recipe_doc: Dict[str, Any],
    src_bc: str,
    ref_hbm: Optional[str],
    out_hbm: str,
    work_dir: str,
    jobs: int,
    cache_dir: Optional[str],
    dry_run: bool,
) -> List[List[str]]:
    pipeline = recipe_doc.get("pipeline") or {}
    stage1 = pipeline.get("stage1_equiv") or {}
    stage2 = pipeline.get("stage2_hpc_and_compile") or {}
    stage3_pf = pipeline.get("stage3_post_fold") or {}
    pf_enabled = bool(stage3_pf.get("enabled"))
    contract = recipe_doc.get("contract") or {}

    equiv_spec_path = _resolve_rel(recipes_root, stage1.get("spec_file"))
    hpc_recipe_path = _resolve_rel(recipes_root, stage2.get("recipe_file"))
    compile_opts_path = _resolve_rel(recipes_root, stage2.get("compile_opts_file"))
    patch_py_path = _resolve_rel(recipes_root, stage1.get("patch_py"))

    if not hpc_recipe_path or not os.path.isfile(hpc_recipe_path):
        raise RuntimeError(f"Missing bundled hpc_recipe.json: {hpc_recipe_path}")
    if not compile_opts_path or not os.path.isfile(compile_opts_path):
        raise RuntimeError(f"Missing bundled compile_opts.json: {compile_opts_path}")

    equiv_spec = json.load(open(equiv_spec_path, encoding="utf-8")) if (equiv_spec_path and os.path.isfile(equiv_spec_path)) else {}
    hpc_recipe = json.load(open(hpc_recipe_path, encoding="utf-8"))
    compile_opts = json.load(open(compile_opts_path, encoding="utf-8"))

    has_stage1 = bool(stage1.get("enabled") and _has_active_equiv_stage(equiv_spec))
    has_hpc_regions = bool(hpc_recipe.get("regions"))
    should_probe_backend_bc = not dry_run or (os.path.isfile(src_bc) and os.path.getsize(src_bc) <= 16 * 1024 * 1024)
    if not pf_enabled and not has_stage1 and not has_hpc_regions and should_probe_backend_bc and _is_already_converted_backend_bc(src_bc):
        if not dry_run:
            _run_snapshot_compile(src_bc, out_hbm, recipe_doc, compile_opts, jobs, cache_dir, ref_hbm=ref_hbm)
        return [[f"hbdk4.compiler.compile({src_bc} -> {out_hbm})"]]

    equiv_cli = os.path.join(RUNTIME_DIR, "equiv", "run_qat_bc_equiv.py")
    hpc_cli = os.path.join(RUNTIME_DIR, "hpc", "apply_full_recipe.py")
    march = str(contract.get("march") or "nash-p")

    planned_cmds: List[List[str]] = []
    stage1_bc = src_bc

    if has_stage1:
        if not os.path.isfile(equiv_cli):
            raise RuntimeError(f"Missing frozen equiv runtime script: {equiv_cli}")
        if not equiv_spec_path or not os.path.isfile(equiv_spec_path):
            raise RuntimeError(f"Missing bundled equiv_spec.json: {equiv_spec_path}")
        stage1_bc = os.path.join(work_dir, "model_equiv_qat.bc")
        cmd_eq: List[str] = [
            sys.executable,
            equiv_cli,
            "apply",
            "--bc", src_bc,
            "--out-bc", stage1_bc,
            "--spec", equiv_spec_path,
            "--march", march,
            "--out-report", os.path.join(work_dir, "qat_equiv_report.json"),
        ]
        if equiv_spec.get("verify_convert_preflight"):
            cmd_eq.append("--verify-convert-preflight")
            if equiv_spec.get("expected_max_hbtl") is not None:
                cmd_eq.extend(["--expected-max-hbtl", str(int(equiv_spec["expected_max_hbtl"]))])
        if patch_py_path and os.path.isfile(patch_py_path) and equiv_spec.get("enable_bc_patch"):
            cmd_eq.extend(["--patch-py", patch_py_path])
        planned_cmds.append(cmd_eq)

    if not os.path.isfile(hpc_cli):
        raise RuntimeError(f"Missing frozen hpc runtime script: {hpc_cli}")

    conv_bc_path = os.path.join(work_dir, "model_convert.bc")
    stage_hbm = os.path.join(work_dir, _canonical_scratch_hbm_name(recipe_doc))
    is_manifest_mode = not pf_enabled and (recipe_doc.get("source_provenance") or {}).get("registration_mode") == "manifest"
    opt_val = int(stage2.get("opt", compile_opts.get("opt", 2)))
    bal_val = int(stage2.get("balance", compile_opts.get("balance", 100)))
    cmd_hpc = [
        sys.executable,
        hpc_cli,
        "apply",
        "--bc", stage1_bc,
        "--recipe", hpc_recipe_path,
        "--out-qat", os.path.join(work_dir, "model_opt_qat.bc"),
        "--out-conv", conv_bc_path,
        "--out-hbm", stage_hbm,
        "--out-report", os.path.join(work_dir, "qat_apply_report.json"),
        "--march", march,
        "--opt", str(opt_val),
        "--balance", str(bal_val),
        "--jobs", str(int(jobs)),
        "--forbid-post-convert-edit",
    ]
    if pf_enabled or is_manifest_mode:
        cmd_hpc.append("--stop-before-compile")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cmd_hpc.extend(["--cache-dir", os.path.abspath(cache_dir)])
    if ref_hbm and os.path.isfile(ref_hbm):
        cmd_hpc.extend(["--ref-hbm", ref_hbm])
    if hpc_recipe.get("replace_index_type") or equiv_spec.get("replace_index_type"):
        cmd_hpc.append("--replace-index-type")
    skip_regs = hpc_recipe.get("skip_regions") or []
    if skip_regs:
        cmd_hpc.extend(["--skip-regions", ",".join(str(r) for r in skip_regs)])
    eff_enable_hpc = stage2.get("enable_hpc", compile_opts.get("enable_hpc")) is not False
    if not eff_enable_hpc:
        cmd_hpc.append("--disable-hpc")
    else:
        cmd_hpc.append("--enable-hpc")
    lg = stage2.get("max_layer_group_size", compile_opts.get("max_layer_group_size"))
    if lg is not None:
        cmd_hpc.extend(["--max-layer-group-size", str(int(lg))])
    dbg = contract.get("debug_info")
    if dbg is True:
        cmd_hpc.append("--debug")
    elif dbg is False:
        cmd_hpc.append("--no-debug")
    if compile_opts.get("enable_merge_layer") is True:
        cmd_hpc.append("--enable-merge-layer")
    elif compile_opts.get("enable_merge_layer") is False:
        cmd_hpc.append("--disable-merge-layer")
    if compile_opts.get("enable_broadcast_const_fold") is False:
        cmd_hpc.append("--disable-broadcast-const-fold")
    if compile_opts.get("max_time_per_fc") is not None:
        cmd_hpc.extend(["--max-time-per-fc", str(float(compile_opts["max_time_per_fc"]))])
    eff_l2m_bytes: Optional[int] = None
    if contract.get("baseline_l2m_bytes") is not None:
        eff_l2m_bytes = int(contract["baseline_l2m_bytes"])
        cmd_hpc.extend(["--max-l2m-mb", str(float(eff_l2m_bytes) / (1024.0 * 1024.0))])
    elif compile_opts.get("max_l2m_mb") is not None:
        eff_l2m_bytes = int(float(compile_opts["max_l2m_mb"]) * 1024.0 * 1024.0)
        cmd_hpc.extend(["--max-l2m-mb", str(float(compile_opts["max_l2m_mb"]))])
    if compile_opts.get("alloc_l2m_only_for_specified"):
        cmd_hpc.append("--alloc-l2m-only-for-specified")
    if compile_opts.get("print_l2m_search_report"):
        cmd_hpc.append("--print-l2m-search-report")
    if contract.get("input_no_padding") or compile_opts.get("input_no_padding"):
        cmd_hpc.append("--input-no-padding")
    if contract.get("output_no_padding") or compile_opts.get("output_no_padding"):
        cmd_hpc.append("--output-no-padding")
    planned_cmds.append(cmd_hpc)

    if pf_enabled:
        pf_driver = os.path.join(RUNTIME_DIR, "pfir", "post_fold_driver.py")
        pf_passes = os.path.join(RUNTIME_DIR, "pfir", "pfir_passes.py")
        pf_spec_path = _resolve_rel(recipes_root, stage3_pf.get("spec_file"))
        if not os.path.isfile(pf_driver) or not os.path.isfile(pf_passes):
            raise RuntimeError(f"Missing frozen pfir runtime scripts under {os.path.join(RUNTIME_DIR, 'pfir')}")
        if not pf_spec_path or not os.path.isfile(pf_spec_path):
            raise RuntimeError(f"Missing bundled pfir_spec.json: {pf_spec_path}")
        anchor_pass = str(stage3_pf.get("anchor_pass") or "hbdk-fold-ddr-compose-subview")
        snap_pf_bc = os.path.join(work_dir, "post_fold_snapshot.bc")
        mut_pf_bc = os.path.join(work_dir, "post_fold_mutated.bc")

        common_pf_flags: List[str] = [
            "--march", march,
            "--opt", str(opt_val),
            "--balance", str(bal_val),
            "--jobs", str(int(jobs)),
            "--anchor-pass", anchor_pass,
        ]
        if eff_l2m_bytes is not None:
            common_pf_flags.extend(["--max-l2m-bytes", str(int(eff_l2m_bytes))])
        if lg is not None:
            common_pf_flags.extend(["--max-lg-size", str(int(lg))])
        common_pf_flags.append("--enable-hpc" if eff_enable_hpc else "--disable-hpc")
        if dbg is False:
            common_pf_flags.append("--no-debug")
        else:
            common_pf_flags.append("--debug")
        if cache_dir:
            common_pf_flags.extend(["--cache-dir", os.path.abspath(cache_dir)])

        cmd_snap = [
            sys.executable,
            pf_driver,
            "snapshot",
            "--in-bc", conv_bc_path,
            "--out-bc", snap_pf_bc,
            *common_pf_flags,
            "--out-report", os.path.join(work_dir, "pfir_snapshot_report.json"),
        ]
        cmd_mut = [
            sys.executable,
            pf_passes,
            "apply",
            "--in-bc", snap_pf_bc,
            "--out-bc", mut_pf_bc,
            "--spec", pf_spec_path,
            "--march", march,
            "--out-report", os.path.join(work_dir, "pfir_apply_report.json"),
        ]
        cmd_res = [
            sys.executable,
            pf_driver,
            "resume",
            "--in-bc", mut_pf_bc,
            "--out-hbm", stage_hbm,
            *common_pf_flags,
            "--out-report", os.path.join(work_dir, "pfir_resume_report.json"),
        ]
        planned_cmds.extend([cmd_snap, cmd_mut, cmd_res])

    if not dry_run:
        for cmd in planned_cmds:
            subprocess.run(cmd, check=True)
        if is_manifest_mode:
            _run_snapshot_compile(conv_bc_path, out_hbm, recipe_doc, compile_opts, jobs, cache_dir, ref_hbm=ref_hbm)
        elif os.path.isfile(stage_hbm):
            os.makedirs(os.path.dirname(os.path.abspath(out_hbm)), exist_ok=True)
            shutil.copyfile(stage_hbm, out_hbm)
    if is_manifest_mode:
        return [*planned_cmds, [f"hbdk4.compiler.compile({conv_bc_path} -> {out_hbm})"]]
    return planned_cmds


def _run_frozen_hbdk_opt_repro(
    recipes_root: str,
    recipe_doc: Dict[str, Any],
    src_bc: str,
    out_hbm: str,
    work_dir: str,
    dry_run: bool,
) -> List[List[str]]:
    """AKO v4.0 (`ako-recipe-v2`) dual-engine replay for `hbdk-opt -> hbdk-lld` frozen pipelines."""
    pipeline = recipe_doc.get("pipeline") or {}
    frozen = pipeline.get("frozen_hbdk_opt") or {}
    contract = recipe_doc.get("contract") or {}
    march = str(contract.get("march") or "nash-p")
    hbdk_opt_bin = str(frozen.get("hbdk_opt_bin") or shutil.which("hbdk-opt") or "hbdk-opt")
    hbdk_lld_bin = str(frozen.get("hbdk_lld_bin") or shutil.which("hbdk-lld") or "hbdk-lld")
    pass_flags = [str(f) for f in (frozen.get("pass_flags") or [])]
    lld_flags = [str(f) for f in (frozen.get("lld_flags") or [])]

    opt_out_bc = os.path.join(work_dir, "frozen_opt_out.bc")
    cmd_opt = [hbdk_opt_bin, src_bc, *pass_flags, "-o", opt_out_bc]
    cmd_lld = [hbdk_lld_bin, opt_out_bc, "-m", march, *lld_flags, "-o", out_hbm]
    cmds = [cmd_opt, cmd_lld]
    if not dry_run:
        os.makedirs(os.path.dirname(os.path.abspath(out_hbm)), exist_ok=True)
        for cmd in cmds:
            subprocess.run(cmd, check=True)
    return cmds


def _filter_drifted_explicit_env(explicit_env: Dict[str, Any]) -> Dict[str, str]:
    """Under ALLOW_TOOLCHAIN_DRIFT=1, drop env keys unrecognized by the active CAPI `_get_env_var_list`."""
    clean = {str(k): str(v) for k, v in explicit_env.items()}
    try:
        from hbdk4.compiler._mlir_libs import _hbdk as _hbdk_capi  # type: ignore

        if hasattr(_hbdk_capi, "_get_env_var_list"):
            supported = set()
            for item in _hbdk_capi._get_env_var_list() or ():
                if isinstance(item, str):
                    supported.add(item)
                elif isinstance(item, dict) and item.get("name"):
                    supported.add(str(item["name"]))
                elif hasattr(item, "name"):
                    supported.add(str(getattr(item, "name")))
            if supported:
                dropped = sorted(k for k in clean if k not in supported)
                if dropped:
                    print(
                        f"[G3.2 DRIFT-FILTER] Stripped unsupported env keys for active hbdk4: {dropped}",
                        file=sys.stderr,
                    )
                return {k: v for k, v in clean.items() if k in supported}
    except Exception:
        pass
    return clean


def _run_pytorch_repro(
    recipes_root: str,
    recipe_doc: Dict[str, Any],
    out_hbm: str,
    work_dir: str,
    dry_run: bool,
) -> List[List[str]]:
    pt = (recipe_doc.get("pipeline") or {}).get("pytorch") or {}
    build_py = _resolve_rel(recipes_root, pt.get("build_py"))
    plan_json = _resolve_rel(recipes_root, pt.get("plan_json"))
    if not build_py or not os.path.isfile(build_py):
        raise RuntimeError(f"Missing bundled PyTorch build.py: {build_py}")

    # Stage an isolated pseudo-workspace layout matching solution/build.py expectations
    stage_root = os.path.join(work_dir, "pt_stage")
    sol_dir = os.path.join(stage_root, "solution")
    sh_wl_dir = os.path.join(stage_root, "shared", "workloads")
    os.makedirs(sol_dir, exist_ok=True)
    os.makedirs(sh_wl_dir, exist_ok=True)
    for key, dst_name in (
        ("build_py", "build.py"),
        ("model_patch_py", "model_patch.py"),
        ("compile_opts_file", "compile_opts.json"),
    ):
        src = _resolve_rel(recipes_root, pt.get(key))
        if src and os.path.isfile(src):
            shutil.copy2(src, os.path.join(sol_dir, dst_name))
    if plan_json and os.path.isfile(plan_json):
        shutil.copy2(plan_json, os.path.join(stage_root, "plan.json"))
    iface_src = _resolve_rel(recipes_root, pt.get("iface_spec_json"))
    if iface_src and os.path.isfile(iface_src):
        shutil.copy2(iface_src, os.path.join(sh_wl_dir, "iface_spec.json"))

    pt_out = os.path.join(work_dir, "pt_build_out")
    cmd = [
        sys.executable,
        os.path.join(sol_dir, "build.py"),
        "--plan", os.path.join(stage_root, "plan.json"),
        "--out", pt_out,
        "--label", "repro",
        "--seed", str(int((recipe_doc.get("acceptance") or {}).get("eval_seeds", [101])[0])),
    ]
    if not dry_run:
        subprocess.run(cmd, check=True)
        built_hbm = os.path.join(pt_out, "model.hbm")
        if not os.path.isfile(built_hbm):
            raise RuntimeError(f"PyTorch build.py did not emit {built_hbm}")
        os.makedirs(os.path.dirname(os.path.abspath(out_hbm)), exist_ok=True)
        shutil.copyfile(built_hbm, out_hbm)
    return [cmd]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-agent deterministic AKO recipe runner")
    ap.add_argument("--recipe-json", required=True, help="Path to assets/<model>__<tier>/recipe_resolved.json")
    ap.add_argument("--recipes-root", required=True, help="Root directory of exported recipes/")
    ap.add_argument("--out-hbm", default=None, help="Output .hbm file path (required unless --dry-run)")
    ap.add_argument("--model-bc", default=None, help="Override input pre-convert QAT .bc path")
    ap.add_argument("--ref-hbm", default=None, help="Override reference .hbm path ('none' disables)")
    ap.add_argument("--repro-mode", choices=("full", "snapshot"), default="full")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--allow-toolchain-drift", action="store_true", default=False)
    ap.add_argument("--allow-topology-drift", action="store_true", default=False)
    ap.add_argument(
        "--allow-forbidden-env",
        action="store_true",
        default=False,
        help="Audit-only override: retain hard-forbidden envs (e.g. DEV_B30_ENABLE_OUT_OF_ORDER_LOAD=1) from legacy recipes.",
    )
    ap.add_argument("--dry-run", action="store_true", default=False)
    args = ap.parse_args(argv)

    t0 = time.time()
    allow_forbidden_env = bool(
        args.allow_forbidden_env or str(os.environ.get("ALLOW_FORBIDDEN_ENV", "")).strip().lower() in ("1", "true", "yes")
    )
    stack_limit_bytes, omp_stacksize = _raise_stack_limit_best_effort()
    recipes_root = os.path.abspath(args.recipes_root)
    recipe_json_path = os.path.abspath(args.recipe_json)
    if not os.path.isfile(recipe_json_path):
        print(f"[G2 FAIL] Recipe JSON missing: {recipe_json_path}", file=sys.stderr)
        return EXIT_RUNTIME_INTEGRITY

    recipe_doc = json.load(open(recipe_json_path, encoding="utf-8"))
    backend = str(recipe_doc.get("backend") or "qat_bc")
    tier = str(recipe_doc.get("tier") or "e0")
    acceptance = recipe_doc.get("acceptance") or {}
    if acceptance.get("acceptance_status") == "UNVERIFIED_DRAFT":
        print(
            f"[WARN] Recipe {recipe_doc.get('model_id')}__{tier} is marked UNVERIFIED_DRAFT (not board-accepted).",
            file=sys.stderr,
        )

    # Gate G2: Verify frozen runtime & recipe asset manifests
    rt_ok, rt_errs = _verify_manifest(os.path.join(RUNTIME_DIR, "RUNTIME_MANIFEST.sha256"), RUNTIME_DIR)
    asset_dir = os.path.dirname(recipe_json_path)
    as_ok, as_errs = _verify_manifest(os.path.join(asset_dir, "ASSET_MANIFEST.sha256"), asset_dir)
    if not rt_ok or not as_ok:
        print("[G2 FAIL] Runtime or recipe asset integrity verification failed:", file=sys.stderr)
        for err in rt_errs + as_errs:
            print(f"  - {err}", file=sys.stderr)
        return EXIT_RUNTIME_INTEGRITY

    # Gate G3: Probe active toolchain & compare against bound fingerprint
    expected_tc = recipe_doc.get("toolchain") or {}
    actual_tc = tp.probe_toolchain(include_pytorch=(backend == "pytorch"))
    tc_match, tc_diffs = tp.compare_toolchains(expected_tc, actual_tc)
    if not tc_match and not args.allow_toolchain_drift:
        print("[G3 FAIL] Toolchain fingerprint mismatch (pass ALLOW_TOOLCHAIN_DRIFT=1 to override):", file=sys.stderr)
        for d in tc_diffs:
            print(f"  - {d}", file=sys.stderr)
        return EXIT_TOOLCHAIN_DRIFT

    contract = recipe_doc.get("contract") or {}
    stage2 = (recipe_doc.get("pipeline") or {}).get("stage2_hpc_and_compile") or {}
    stage3_pf = (recipe_doc.get("pipeline") or {}).get("stage3_post_fold") or {}
    eff_jobs = int(args.jobs or stage2.get("jobs_default") or 16)

    # Gate G3.8: Subprocess-isolated Post-Fold CAPI & Anchor Pass self-check (even if ALLOW_TOOLCHAIN_DRIFT=1!)
    if bool(stage3_pf.get("enabled")) and not args.dry_run:
        pf_driver = os.path.join(RUNTIME_DIR, "pfir", "post_fold_driver.py")
        anchor_pass = str(stage3_pf.get("anchor_pass") or "hbdk-fold-ddr-compose-subview")
        march_str = str(contract.get("march") or "nash-p")
        fallback_sh = os.path.join(recipes_root, f"{recipe_doc.get('model_id')}__e0.sh")
        if not os.path.isfile(pf_driver):
            print(f"[G3.8 FAIL] Missing frozen pfir runtime driver: {pf_driver}", file=sys.stderr)
            return EXIT_RUNTIME_INTEGRITY
        sc_proc = subprocess.run(
            [sys.executable, pf_driver, "self-check", "--march", march_str, "--anchor-pass", anchor_pass],
            capture_output=True,
            text=True,
        )
        if sc_proc.returncode != 0:
            print(
                f"[G3.8 FAIL] Post-Fold IR anchor '{anchor_pass}' or hbdkParseCLOptions CAPI is unsupported "
                f"in the active hbdk4 toolchain (exit={sc_proc.returncode}):",
                file=sys.stderr,
            )
            if sc_proc.stdout.strip():
                print(f"  stdout: {sc_proc.stdout.strip()}", file=sys.stderr)
            if sc_proc.stderr.strip():
                print(f"  stderr: {sc_proc.stderr.strip()}", file=sys.stderr)
            print(
                f"  Fallback: run the pure Pre-Convert E0 champion script instead:\n"
                f"    {fallback_sh} {args.out_hbm or './out/model.hbm'}",
                file=sys.stderr,
            )
            return EXIT_ANCHOR_UNSUPPORTED

    # Resolve input .bc and ref .hbm (and detect Override Mode)
    override_reasons: List[str] = []
    if not tc_match:
        override_reasons.append("toolchain_drift")

    default_bc = _resolve_rel(recipes_root, contract.get("input_bc_bundled")) or contract.get("input_bc_default")
    src_bc = os.path.abspath(os.path.expanduser(args.model_bc)) if args.model_bc else default_bc
    if args.model_bc:
        override_reasons.append("model_bc_override")

    default_ref = _resolve_rel(recipes_root, contract.get("ref_hbm_bundled")) or contract.get("ref_hbm_default")
    if args.ref_hbm is not None:
        ref_hbm = None if args.ref_hbm.lower() == "none" else os.path.abspath(os.path.expanduser(args.ref_hbm))
        override_reasons.append("ref_hbm_override")
    else:
        ref_hbm = default_ref

    # Input SHA drift check even if path stayed unchanged
    bc_sha_changed = False
    if backend == "qat_bc" and src_bc and os.path.isfile(src_bc):
        exp_in_sha = contract.get("input_bc_sha256")
        act_in_sha = sha256_file(src_bc)
        if exp_in_sha and act_in_sha != exp_in_sha:
            bc_sha_changed = True
            if "model_bc_override" not in override_reasons:
                override_reasons.append("input_bc_sha_changed")

    # Gate G3.5: Pre-compile 6-layer MLIR Topology & Quant-Schema Guard on MODEL_BC override / SHA drift
    expected_topo_fp = contract.get("topology_fingerprint")
    topology_match: Optional[bool] = None
    topology_digest_expected: Optional[str] = (expected_topo_fp or {}).get("topology_sha256")
    topology_digest_actual: Optional[str] = None
    topology_diffs: List[str] = []

    if backend == "qat_bc" and expected_topo_fp and src_bc and os.path.isfile(src_bc):
        if "model_bc_override" in override_reasons or bc_sha_changed:
            try:
                actual_topo_fp, _ = tfp.extract_bc_topology_and_signature(src_bc)
                topology_digest_actual = actual_topo_fp.get("topology_sha256")
                topology_match, topology_diffs = tfp.compare_topology_fingerprints(expected_topo_fp, actual_topo_fp)
            except Exception as exc:
                topology_match = False
                topology_diffs = [f"failed to extract actual topology_fingerprint: {exc}"]

            if topology_match:
                print(
                    f"[G3.5 PASS] Same-topology & same-quant-schema verified "
                    f"(topology_sha256={str(topology_digest_actual or '')[:23]}...; weights/calibration-only retrain).",
                    file=sys.stderr,
                )
            else:
                if not args.allow_topology_drift:
                    print("[G3.5 FAIL] Input QAT .bc topology or quant schema drifted from recipe!", file=sys.stderr)
                    for d in topology_diffs:
                        print(f"  - {d}", file=sys.stderr)
                    print(
                        "  Recommended: start a recipe-seeded AKO warm-start workspace instead of blind replay:\n"
                        f"    init_workspace.py --backend qat_bc --qat-bc {src_bc} --seed-recipe {recipe_json_path}\n"
                        "  Or force replay (at your own risk) with ALLOW_TOPOLOGY_DRIFT=1.",
                        file=sys.stderr,
                    )
                    return EXIT_TOPOLOGY_DRIFT
                override_reasons.append("topology_drift_allowed")
                print(
                    f"[G3.5 WARN] Topology/quant drift overridden via ALLOW_TOPOLOGY_DRIFT=1: {topology_diffs}",
                    file=sys.stderr,
                )
        else:
            # Strict identical input_bc_sha256 implies identical topology
            topology_match = True
            topology_digest_actual = topology_digest_expected

    eff_mode = args.repro_mode
    snapshot_bc = _resolve_rel(recipes_root, (recipe_doc.get("pipeline") or {}).get("converted_snapshot_bc"))
    if eff_mode == "snapshot":
        if bool(stage3_pf.get("enabled")):
            print("[INFO] stage3_post_fold is enabled; forcing REPRO_MODE=full to run isolated Post-Fold passes.", file=sys.stderr)
            eff_mode = "full"
        elif "model_bc_override" in override_reasons or "input_bc_sha_changed" in override_reasons:
            print("[INFO] Input MODEL_BC changed; forcing REPRO_MODE=full instead of snapshot.", file=sys.stderr)
            eff_mode = "full"
        elif not snapshot_bc or not os.path.isfile(snapshot_bc):
            print("[CONFIG FAIL] REPRO_MODE=snapshot requested but converted_snapshot.bc was not bundled.", file=sys.stderr)
            return EXIT_CONFIG_ERROR

    is_override = len(override_reasons) > 0
    if is_override:
        print(
            f"[OVERRIDE_MODE] Active overrides={override_reasons}. "
            f"Strict expected_hbm_sha256 equality check is relaxed; board revalidation is required.",
            file=sys.stderr,
        )

    # Scrub bare & prefixed compiler knobs in-process before injecting recipe `explicit_env` (R-04)
    _bare_scrub = {
        "ALLOW_ANY_TRANS_LAYOUT", "CODEGEN_DP_LOG_DUMP", "CODEGEN_ENABLE", "CODEGEN_INFO_DUMP",
        "CODEGEN_INFO_PATH", "CODEGEN_KEEP_PARTIAL_SIZE", "CODEGEN_MAX_TILING_NUM", "COMPRESS_ENABLE",
        "CORE_NUM", "DEV_HBM_MERGE_BPU_ENTRY_CALLS", "DEV_PRINT_UTIL", "DEV_SPLITINFO_DUMP",
        "DEV_SPLITINFO_PATH", "ESTIMATION_ENABLE", "MAX_LAYER_GROUP_SIZE", "MAX_SYNC_LAYERS",
        "MIX_SOFTMAX_DETECT", "MIX_SOFTMAX_VAE_RATIO", "MIX_SOFTMAX_VPU_RATIO",
    }
    for _ek in list(os.environ.keys()):
        if _ek in ("HBDK_PYTHON", "HBDK_PYTHONPATH"):
            continue
        if _ek in _bare_scrub or _ek.startswith(("HBDK_", "DEV_B30_", "DEV_B30P_", "DEV_B30G_", "DEV_ENABLE_", "DEV_DISABLE_")):
            os.environ.pop(_ek, None)
    raw_explicit_env = stage2.get("explicit_env") or ((recipe_doc.get("pipeline") or {}).get("frozen_hbdk_opt") or {}).get("explicit_env") or {}
    drifted_env = (
        _filter_drifted_explicit_env(raw_explicit_env)
        if ("toolchain_drift" in override_reasons and raw_explicit_env)
        else {str(k): str(v) for k, v in raw_explicit_env.items()}
    )
    explicit_env, stripped_forbidden_envs = _strip_hard_forbidden_envs(
        drifted_env,
        allow_forbidden_env=allow_forbidden_env,
    )
    if stripped_forbidden_envs:
        if "forbidden_env_stripped" not in override_reasons:
            override_reasons.append("forbidden_env_stripped")
        is_override = True
        print(
            f"[G1.5 SAFETY-STRIP] Stripped {len(stripped_forbidden_envs)} hard-forbidden env(s) from recipe explicit_env "
            f"(pass ALLOW_FORBIDDEN_ENV=1 ONLY for legacy SHA audit):",
            file=sys.stderr,
        )
        for item in stripped_forbidden_envs:
            print(f"  - {item['env']}={item['value']}: {item['reason']}", file=sys.stderr)
    for k, v in explicit_env.items():
        os.environ[str(k)] = str(v)

    if not args.dry_run and not args.out_hbm:
        print("[CONFIG FAIL] --out-hbm is required unless --dry-run is set.", file=sys.stderr)
        return EXIT_CONFIG_ERROR

    out_hbm = os.path.abspath(args.out_hbm) if args.out_hbm else os.path.abspath("./dry_run_model.hbm")
    tmp_ctx = None
    if args.work_dir:
        work_dir = os.path.abspath(args.work_dir)
        os.makedirs(work_dir, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ako_repro_work_")
        work_dir = tmp_ctx.name

    engine = str(recipe_doc.get("engine") or "python_hbdk4")
    try:
        if engine == "frozen_hbdk_opt":
            if not src_bc or not os.path.isfile(src_bc):
                print(f"[CONFIG FAIL] Input IR/BC not found for frozen_hbdk_opt: {src_bc}", file=sys.stderr)
                return EXIT_CONFIG_ERROR
            cmds = _run_frozen_hbdk_opt_repro(
                recipes_root=recipes_root,
                recipe_doc=recipe_doc,
                src_bc=src_bc,
                out_hbm=out_hbm,
                work_dir=work_dir,
                dry_run=args.dry_run,
            )
        elif backend == "qat_bc":
            if eff_mode == "full":
                if not src_bc or not os.path.isfile(src_bc):
                    print(f"[CONFIG FAIL] Input QAT .bc not found: {src_bc}", file=sys.stderr)
                    return EXIT_CONFIG_ERROR
                cmds = _run_qat_bc_full(
                    recipes_root=recipes_root,
                    recipe_doc=recipe_doc,
                    src_bc=src_bc,
                    ref_hbm=ref_hbm,
                    out_hbm=out_hbm,
                    work_dir=work_dir,
                    jobs=eff_jobs,
                    cache_dir=args.cache_dir,
                    dry_run=args.dry_run,
                )
            else:
                assert snapshot_bc is not None
                cmds = [[f"hbdk4.compiler.compile({snapshot_bc} -> {out_hbm})"]]
                if not args.dry_run:
                    compile_opts_path = _resolve_rel(recipes_root, stage2.get("compile_opts_file"))
                    compile_opts = json.load(open(compile_opts_path, encoding="utf-8")) if compile_opts_path else {}
                    _run_snapshot_compile(snapshot_bc, out_hbm, recipe_doc, compile_opts, eff_jobs, args.cache_dir, ref_hbm=ref_hbm)
        elif backend == "pytorch":
            cmds = _run_pytorch_repro(recipes_root, recipe_doc, out_hbm, work_dir, args.dry_run)
        else:
            print(f"[CONFIG FAIL] Unsupported backend: {backend}", file=sys.stderr)
            return EXIT_CONFIG_ERROR

        if args.dry_run:
            summary = {
                "dry_run": True,
                "model_id": recipe_doc.get("model_id"),
                "tier": tier,
                "backend": backend,
                "repro_mode": eff_mode,
                "override_mode": is_override,
                "override_reasons": override_reasons,
                "stripped_forbidden_envs": stripped_forbidden_envs,
                "stack_limit_bytes": stack_limit_bytes,
                "omp_stacksize": omp_stacksize,
                "toolchain_match": tc_match,
                "toolchain_diffs": tc_diffs,
                "topology_match": topology_match,
                "topology_digest_expected": topology_digest_expected,
                "topology_digest_actual": topology_digest_actual,
                "topology_diffs": topology_diffs,
                "src_bc": src_bc,
                "ref_hbm": ref_hbm,
                "expected_hbm_sha256": acceptance.get("expected_hbm_sha256"),
                "planned_commands": cmds,
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return EXIT_OK

        if not os.path.isfile(out_hbm):
            print(f"[ERROR] Compilation completed but output HBM missing: {out_hbm}", file=sys.stderr)
            return EXIT_CONFIG_ERROR

        out_sha = sha256_file(out_hbm)
        out_bytes = os.path.getsize(out_hbm)
        exp_sha = acceptance.get("expected_hbm_sha256")
        sha_matched = bool(exp_sha and out_sha == exp_sha)

        # Gate G4: Strict deterministic SHA check when not in override mode
        if not is_override and exp_sha and not sha_matched:
            print(
                f"[G4 FAIL] Output HBM SHA-256 mismatch under Strict Repro!\n"
                f"  expected: {exp_sha} ({acceptance.get('expected_hbm_bytes')} bytes)\n"
                f"  actual:   {out_sha} ({out_bytes} bytes)",
                file=sys.stderr,
            )
            return EXIT_SHA_MISMATCH

        # Gate G5: Write structured receipt next to out_hbm
        receipt = {
            "model_id": recipe_doc.get("model_id"),
            "tier": tier,
            "backend": backend,
            "repro_mode": eff_mode,
            "override_mode": is_override,
            "override_reasons": override_reasons,
            "stripped_forbidden_envs": stripped_forbidden_envs,
            "stack_limit_bytes": stack_limit_bytes,
            "omp_stacksize": omp_stacksize,
            "requires_board_revalidation": is_override,
            "revalidation_gate": (
                "E0: 3-Seed (101,202,303) 0-Byte Bit-Exact + 5-run hwperf"
                if tier in ("e0", "e0_pfir")
                else "E1: 3-Seed min_cos >= 0.999 + 5-run hwperf"
            ),
            "toolchain_match": tc_match,
            "toolchain_digest_expected": expected_tc.get("toolchain_digest"),
            "toolchain_digest_actual": actual_tc.get("toolchain_digest"),
            "topology_match": topology_match,
            "topology_digest_expected": topology_digest_expected,
            "topology_digest_actual": topology_digest_actual,
            "topology_diffs": topology_diffs,
            "output_hbm": out_hbm,
            "output_hbm_sha256": out_sha,
            "output_hbm_bytes": out_bytes,
            "expected_hbm_sha256": exp_sha,
            "sha256_exact_match": sha_matched,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        receipt_path = os.path.splitext(out_hbm)[0] + ".repro_receipt.json"
        with open(receipt_path, "w", encoding="utf-8") as fh:
            json.dump(receipt, fh, indent=2, ensure_ascii=False)

        verdict_tag = "EXACT_MATCH" if sha_matched else ("OVERRIDE_BUILT" if is_override else "BUILT_NO_REF_SHA")
        print(f"REPRO_VERIFY={verdict_tag} hbm={out_hbm} sha256={out_sha[:16]} bytes={out_bytes} receipt={receipt_path}")
        if is_override:
            print(f"[REVALIDATE] requires_board_revalidation=True ({receipt['revalidation_gate']})")
        return EXIT_OK
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
