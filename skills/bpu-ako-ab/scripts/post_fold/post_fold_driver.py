#!/usr/bin/env python3
"""Process-Isolated HBDK4 CAPI Anchor Pass Driver (`post_fold_driver.py`).

Snapshots MLIR `ModuleOp` right AFTER `hbdk-fold-ddr-compose-subview` and resumes
backend compilation (`b30-opt` tail + `convert-to-hbm` + `hbdk.link`) to `.hbm`.

Critical C++ `HbdkPassManager` Invariants:
  1. `--stop-opt-after` and `--start-opt-after` hit counters are process-global statics
     in `libHBDKPythonCAPI.so`; EVERY anchored `PassManager` parse/run MUST execute in a
     fresh OS subprocess (`run_isolated_subcommand`).
  2. `--start-opt-after` MUST be cleared via `parse_cl([])` immediately after parsing
     `b30-opt` and BEFORE parsing `convert-to-hbm`.
  3. Enforces `GUARD-NO-SPEC-ONLY-L2M` (`alloc_l2m_only_for_specified` is forbidden by
     default because it disables native multi-producer L2M subtree promotion).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

DEFAULT_ANCHOR_PASS = "hbdk-fold-ddr-compose-subview"
EXIT_OK = 0
EXIT_GUARD_VIOLATION = 2
EXIT_ANCHOR_UNSUPPORTED = 8

INTERNAL_MARCH_MAP: Dict[str, str] = {
    "j6p": "b30p",
    "b30p": "b30p",
    "b30pa": "b30p",
    "bpu_march_bpu30p": "b30p",
    "nash-p": "b30p",
    "nash_p": "b30p",
    "j6h": "b30h",
    "b30h": "b30h",
    "bpu_march_bpu30h": "b30h",
    "nash-h": "b30h",
    "nash_h": "b30h",
    "j6m": "b30g2",
    "b30g2": "b30g2",
    "b30ga": "b30g2",
    "bpu_march_bpu30g2": "b30g2",
    "nash-m": "b30g2",
    "nash_m": "b30g2",
    "j6e": "b30g",
    "b30g": "b30g",
    "bpu_march_bpu30g": "b30g",
    "nash-e": "b30g",
    "nash_e": "b30g",
    "s6p": "b30gua",
    "starry-p": "b30gua",
    "b30gua": "b30gua",
    "bpu_march_bpu30gua": "b30gua",
    "nash-starry-p": "b30gua",
    "nash_starry_p": "b30gua",
}

_NO_L2M_MARCH_KEYS = frozenset({"nash-m", "nash_m", "j6m", "b30g2", "b30ga", "bpu_march_bpu30g2", "nash-e", "nash_e", "j6e", "b30g", "bpu_march_bpu30g"})

DEFAULT_COMPILE_KW: Dict[str, Any] = {
    "march": "nash-p",
    "opt": 2,
    "jobs": 16,
    "max_time_per_fc": 0.0,
    "debug": False,
    "progress_bar": False,
    "advice": 0.0,
    "balance": 100,
    "input_no_padding": True,
    "output_no_padding": True,
    "cache_mode": "disable",
    "cache_path": "",
    "max_l2m_size": 12582912,
    "core_num": 1,
    "enable_hpc": True,
    "enable_opt_info_dump": True,
    "enable_broadcast_const_fold": True,
    "enable_merge_layer": False,
}

_CAPI_HANDLE: Any = None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_internal_mbpu(march: str) -> str:
    key = str(march or "nash-p").strip().lower()
    return INTERNAL_MARCH_MAP.get(key, key)


def _is_no_l2m_march(march: str) -> bool:
    key = str(march or "").strip().lower()
    return key in _NO_L2M_MARCH_KEYS or resolve_internal_mbpu(key) in ("b30g2", "b30g")


def enforce_l2m_spec_only_guard(allow_spec_only: bool, unsafe_override: bool = False) -> None:
    """Enforce `GUARD-NO-SPEC-ONLY-L2M` unless explicitly overridden for ablation."""
    if allow_spec_only and not unsafe_override:
        raise ValueError(
            "GUARD-NO-SPEC-ONLY-L2M: alloc_l2m_only_for_specified=True is blocked in Post-Fold "
            "pipeline because it disables native hbdk-promote-l2m subtree promotion (-57% gain loss)."
        )


def _load_capi_lib() -> Tuple[Any, str]:
    import ctypes
    import hbdk4.compiler as hc  # type: ignore

    hc_file = str(getattr(hc, "__file__", "") or "")
    libpath = os.path.join(os.path.dirname(hc_file), "_mlir_libs", "libHBDKPythonCAPI.so")
    if not os.path.isfile(libpath):
        raise FileNotFoundError(f"libHBDKPythonCAPI.so not found at {libpath}")
    lib = ctypes.CDLL(libpath)
    if not hasattr(lib, "hbdkParseCLOptions"):
        raise AttributeError(f"Symbol hbdkParseCLOptions missing in {libpath}")
    lib.hbdkParseCLOptions.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.hbdkParseCLOptions.restype = None
    return lib, libpath


def parse_cl(args: Sequence[str]) -> str:
    import ctypes

    global _CAPI_HANDLE
    if _CAPI_HANDLE is None:
        _CAPI_HANDLE = _load_capi_lib()
    lib, libpath = _CAPI_HANDLE
    argv = ["hbdk", *[str(a) for a in args]]
    arr = (ctypes.c_char_p * len(argv))(*[a.encode("utf-8") for a in argv])
    lib.hbdkParseCLOptions(len(argv), arr)
    return libpath


def build_set_args_str(kw: Mapping[str, Any]) -> str:
    mbpu = resolve_internal_mbpu(str(kw.get("march", "nash-p")))
    parts = [
        f"mbpu={mbpu}",
        f"progressbar={'true' if kw.get('progress_bar') else 'false'}",
        f"advice={float(kw.get('advice', 0.0)):.6f}",
        f"balance={int(kw.get('balance', 100))}",
        f"input-no-padding={'true' if kw.get('input_no_padding', True) else 'false'}",
        f"output-no-padding={'true' if kw.get('output_no_padding', True) else 'false'}",
    ]
    cm = str(kw.get("cache_mode") or "disable")
    parts.append(f"cache-mode={cm}")
    if cm != "disable" and kw.get("cache_path"):
        parts.append(f"cache-path={kw['cache_path']}")
    return " ".join(parts)


def build_b30_opt_args_str(kw: Mapping[str, Any]) -> str:
    parts = [
        f"O={int(kw.get('opt', 2))}",
        f"j={int(kw.get('jobs', 16))}",
        "interpret=0",
        f"core-num={int(kw.get('core_num', 1))}",
        f"max-time-per-fc={float(kw.get('max_time_per_fc', 0.0)):.6f}",
    ]
    if _is_no_l2m_march(str(kw.get("march", "nash-p"))):
        parts.extend(["max-l2m-size=0", "search-l2m-size=false"])
    elif kw.get("max_l2m_size") is not None:
        parts.extend([f"max-l2m-size={int(kw['max_l2m_size'])}", "search-l2m-size=false"])
    else:
        parts.extend(["max-l2m-size=max", "search-l2m-size=true"])
    parts.extend([
        f"print-l2m-search-report={'true' if kw.get('print_l2m_search_report') else 'false'}",
        f"l2m-alloc-for-specified-only={'true' if kw.get('alloc_l2m_only_for_specified') else 'false'}",
        f"l2m-search-step={int(kw.get('l2m_search_step', 0))}",
        f"enable-hpc={'true' if kw.get('enable_hpc', True) else 'false'}",
        f"enable-opt-info-dump={'true' if kw.get('enable_opt_info_dump', True) else 'false'}",
        f"enable-broadcast-const-fold={'true' if kw.get('enable_broadcast_const_fold', True) else 'false'}",
        f"enable-merge-layer={'true' if kw.get('enable_merge_layer') else 'false'}",
        "gen-hbm=true",
    ])
    return " ".join(parts)


def _build_hbm_gen_obj_str(kw: Mapping[str, Any], hbo_path: str) -> str:
    opts_doc: Dict[str, Any] = {
        "march": kw["march"],
        "opt": int(kw["opt"]),
        "jobs": int(kw["jobs"]),
        "max_time_per_fc": float(kw["max_time_per_fc"]),
        "debug": bool(kw["debug"]),
        "progress_bar": bool(kw["progress_bar"]),
        "advice": float(kw["advice"]),
        "balance": int(kw["balance"]),
        "input_no_padding": bool(kw["input_no_padding"]),
        "output_no_padding": bool(kw["output_no_padding"]),
        "max_l2m_size": 0 if _is_no_l2m_march(str(kw.get("march", "nash-p"))) else (
            int(kw["max_l2m_size"]) if kw.get("max_l2m_size") is not None else None
        ),
        "enable_hpc": bool(kw["enable_hpc"]),
    }
    if kw.get("max_layer_group_size") is not None:
        opts_doc["max_layer_group_size"] = int(kw["max_layer_group_size"])
    b64 = base64.b64encode(json.dumps(opts_doc).encode("utf-8")).decode("ascii")
    dbg_s = "true" if kw.get("debug") else "false"
    return f"hbm-gen-obj{{prefix-name={hbo_path} enable-asm=false enable-obj=false debug-info={dbg_s} compile-options={b64}}}"


def _build_kw_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    enforce_l2m_spec_only_guard(
        bool(getattr(args, "alloc_l2m_only_for_specified", False)),
        bool(getattr(args, "unsafe_allow_spec_only_l2m", False)),
    )
    kw = dict(DEFAULT_COMPILE_KW)
    kw["march"] = str(args.march or "nash-p")
    kw["opt"] = int(args.opt)
    kw["balance"] = int(args.balance)
    kw["jobs"] = int(args.jobs)
    kw["core_num"] = int(args.core_num)
    kw["max_l2m_size"] = 0 if _is_no_l2m_march(kw["march"]) else (
        int(args.max_l2m_size) if args.max_l2m_size is not None else None
    )
    kw["enable_hpc"] = not bool(args.disable_hpc)
    kw["debug"] = bool(getattr(args, "debug", False))
    kw["input_no_padding"] = not bool(args.allow_input_padding)
    kw["output_no_padding"] = not bool(args.allow_output_padding)
    kw["enable_merge_layer"] = bool(args.enable_merge_layer)
    kw["alloc_l2m_only_for_specified"] = bool(getattr(args, "alloc_l2m_only_for_specified", False))
    if args.max_layer_group_size is not None:
        kw["max_layer_group_size"] = int(args.max_layer_group_size)
    if getattr(args, "cache_dir", ""):
        kw["cache_mode"] = "enable"
        kw["cache_path"] = os.path.abspath(str(args.cache_dir))
    return kw


def _inproc_self_check(march: str, anchor_pass: str) -> Dict[str, Any]:
    """Gate G3.8 probe inside a fresh process: verify CAPI symbol & anchor pass existence."""
    from hbdk4.compiler import version as hver  # type: ignore
    from hbdk4.compiler.passmanager import PassManager  # type: ignore
    from hbdk4.compiler.utils.default import default_context  # type: ignore

    mbpu = resolve_internal_mbpu(march)
    libpath = parse_cl([f"--mbpu={mbpu}"])
    full_pm = str(PassManager.parse("builtin.module(b30-opt{})", context=default_context))
    if anchor_pass not in full_pm:
        parse_cl([])
        raise RuntimeError(f"Anchor pass '{anchor_pass}' not present in active b30-opt pipeline")

    parse_cl([f"--stop-opt-after={anchor_pass}"])
    stop_pm = str(PassManager.parse("builtin.module(b30-opt{})", context=default_context))
    parse_cl([])
    if anchor_pass not in stop_pm:
        raise RuntimeError(f"--stop-opt-after={anchor_pass} did not retain anchor pass in pipeline")

    return {
        "gate": "G3.8_PASS",
        "hbdk_version": getattr(hver, "VERSION", "unknown"),
        "capi_lib": libpath,
        "capi_sha256": sha256_file(libpath),
        "anchor_pass": anchor_pass,
        "march": march,
        "mbpu": mbpu,
        "stop_pass_count": len(stop_pm.split(",")),
        "full_pass_count": len(full_pm.split(",")),
    }


def _extract_elf_section_sha256(hbm_bytes: bytes, section_substr: str) -> Optional[str]:
    """Locate an embedded ELF64 inside `.hbm` or its sections, else fallback to full SHA-256."""
    idx = hbm_bytes.find(section_substr.encode("ascii"))
    if idx < 0:
        return None
    if len(hbm_bytes) >= 64 and hbm_bytes[:4] == b"\x7fELF" and hbm_bytes[4] == 2:
        e_shoff = struct.unpack_from("<Q", hbm_bytes, 40)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", hbm_bytes, 58)
        if e_shoff and e_shnum and e_shstrndx < e_shnum:
            shstr_off = e_shoff + e_shstrndx * e_shentsize
            str_offset, str_size = struct.unpack_from("<QQ", hbm_bytes, shstr_off + 24)
            shstr = hbm_bytes[str_offset : str_offset + str_size]
            for i in range(e_shnum):
                soff = e_shoff + i * e_shentsize
                sh_name = struct.unpack_from("<I", hbm_bytes, soff)[0]
                end_n = shstr.find(b"\x00", sh_name)
                name = shstr[sh_name:end_n].decode("ascii", errors="ignore")
                if section_substr in name:
                    sec_off, sec_sz = struct.unpack_from("<QQ", hbm_bytes, soff + 24)
                    return hashlib.sha256(hbm_bytes[sec_off : sec_off + sec_sz]).hexdigest()
    return hashlib.sha256(hbm_bytes).hexdigest()


def verify_hbm_identity(ref_hbm: str, cand_hbm: str) -> Dict[str, Any]:
    """Verify port signature and `.horizon.acu_elf` code equivalence between two HBMs."""
    import hbdk4.compiler as hc  # type: ignore

    ref_desc = list(hc.hbm_extract_desc(ref_hbm)["models"].values())[0]
    cand_desc = list(hc.hbm_extract_desc(cand_hbm)["models"].values())[0]
    ref_in = sorted((ref_desc.get("input_features") or {}).keys())
    cand_in = sorted((cand_desc.get("input_features") or {}).keys())
    ref_out = sorted((ref_desc.get("output_features") or {}).keys())
    cand_out = sorted((cand_desc.get("output_features") or {}).keys())
    ports_match = (ref_in == cand_in) and (ref_out == cand_out)

    with open(ref_hbm, "rb") as f1, open(cand_hbm, "rb") as f2:
        b_ref, b_cand = f1.read(), f2.read()
    acu_ref = _extract_elf_section_sha256(b_ref, ".horizon.acu_elf")
    acu_cand = _extract_elf_section_sha256(b_cand, ".horizon.acu_elf")
    acu_match = (acu_ref is not None) and (acu_ref == acu_cand)
    full_match = hashlib.sha256(b_ref).hexdigest() == hashlib.sha256(b_cand).hexdigest()
    return {
        "ok": bool(ports_match and (acu_match or full_match)),
        "ports_match": ports_match,
        "acu_elf_match": acu_match,
        "full_sha_match": full_match,
        "acu_ref_sha256": acu_ref,
        "acu_cand_sha256": acu_cand,
        "n_inputs": len(cand_in),
        "n_outputs": len(cand_out),
    }


def _cmd_self_check(args: argparse.Namespace) -> int:
    try:
        res = _inproc_self_check(args.march, args.anchor_pass)
    except Exception as exc:
        print(f"[G3.8 FAIL] Post-Fold CAPI/Anchor self-check failed: {exc}", file=sys.stderr)
        return EXIT_ANCHOR_UNSUPPORTED
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return EXIT_OK


def _cmd_snapshot(args: argparse.Namespace) -> int:
    try:
        kw = _build_kw_from_args(args)
    except ValueError as exc:
        print(f"[PFIR GUARD] {exc}", file=sys.stderr)
        return EXIT_GUARD_VIOLATION

    if kw.get("max_layer_group_size") is not None:
        os.environ["MAX_LAYER_GROUP_SIZE"] = str(int(kw["max_layer_group_size"]))

    import hbdk4.compiler as hc  # type: ignore
    from hbdk4.compiler.passmanager import PassManager  # type: ignore
    from hbdk4.compiler.utils.default import default_context  # type: ignore

    t0 = time.time()
    m = hc.load(args.input_bc)
    mbpu = resolve_internal_mbpu(kw["march"])
    parse_cl([f"--mbpu={mbpu}"])
    PassManager.parse("builtin.module(b30-opt{})", context=default_context)
    parse_cl([f"--stop-opt-after={args.anchor_pass}"])
    pipe = (
        f"builtin.module(hbdk-set-args{{{build_set_args_str(kw)}}}, "
        f"hbir-model-check{{check-target=true}}, "
        f"b30-opt{{{build_b30_opt_args_str(kw)}}})"
    )
    pm = PassManager.parse(pipe, context=default_context)
    parse_cl([])

    out_abs = os.path.abspath(args.out_bc)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    scratch_base = args.scratch_dir or os.path.dirname(out_abs)
    os.makedirs(scratch_base, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ako_pfir_snap_", dir=scratch_base) as scratch:
        prev_cwd = os.getcwd()
        os.chdir(scratch)
        try:
            pm.run(m.module)
        finally:
            os.chdir(prev_cwd)

    with open(out_abs, "wb") as fh:
        m.module.write_bytecode(fh)
        fh.flush()
        os.fsync(fh.fileno())

    meta = {
        "mode": "snapshot",
        "anchor_pass": args.anchor_pass,
        "input_bc_sha256": sha256_file(args.input_bc),
        "out_bc": out_abs,
        "out_bc_sha256": sha256_file(out_abs),
        "elapsed_s": round(time.time() - t0, 3),
    }
    if args.meta_out:
        with open(args.meta_out, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, ensure_ascii=False)
    print(json.dumps(meta, ensure_ascii=False))
    return EXIT_OK


def _cmd_resume(args: argparse.Namespace) -> int:
    try:
        kw = _build_kw_from_args(args)
    except ValueError as exc:
        print(f"[PFIR GUARD] {exc}", file=sys.stderr)
        return EXIT_GUARD_VIOLATION

    if kw.get("max_layer_group_size") is not None:
        os.environ["MAX_LAYER_GROUP_SIZE"] = str(int(kw["max_layer_group_size"]))

    import hbdk4.compiler as hc  # type: ignore
    from hbdk4.compiler.hbm import Hbo  # type: ignore
    from hbdk4.compiler.passmanager import PassManager  # type: ignore
    from hbdk4.compiler.utils.default import default_context  # type: ignore

    t0 = time.time()
    m = hc.load(args.snap_bc)
    mbpu = resolve_internal_mbpu(kw["march"])
    parse_cl([f"--mbpu={mbpu}"])
    PassManager.parse("builtin.module(b30-opt{})", context=default_context)
    parse_cl([f"--start-opt-after={args.anchor_pass}"])
    pm1 = PassManager.parse(f"builtin.module(b30-opt{{{build_b30_opt_args_str(kw)}}})", context=default_context)
    parse_cl([])

    out_abs = os.path.abspath(args.out_hbm)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    scratch_base = args.scratch_dir or os.path.dirname(out_abs)
    os.makedirs(scratch_base, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ako_pfir_res_", dir=scratch_base) as scratch:
        hbo_path = os.path.join(scratch, "resumed.hbo")
        pm2_str = (
            f"builtin.module(convert-to-hbm, {_build_hbm_gen_obj_str(kw, hbo_path)}, "
            f"hbdk-finish-progressbar{{target=100}})"
        )
        pm2 = PassManager.parse(pm2_str, context=default_context)
        prev_cwd = os.getcwd()
        os.chdir(scratch)
        try:
            pm1.run(m.module)
            pm2.run(m.module)
            hc.link([Hbo(hbo_path)], out_abs)
        finally:
            os.chdir(prev_cwd)

    if args.ports_json and os.path.isfile(args.ports_json):
        expected = json.load(open(args.ports_json, encoding="utf-8"))
        desc = list(hc.hbm_extract_desc(out_abs)["models"].values())[0]
        got_in = sorted((desc.get("input_features") or {}).keys())
        got_out = sorted((desc.get("output_features") or {}).keys())
        if got_in != sorted(expected.get("inputs") or []) or got_out != sorted(expected.get("outputs") or []):
            raise RuntimeError(f"Resumed HBM port signature mismatch against {args.ports_json}")

    meta = {
        "mode": "resume",
        "anchor_pass": args.anchor_pass,
        "snap_bc_sha256": sha256_file(args.snap_bc),
        "out_hbm": out_abs,
        "out_hbm_sha256": sha256_file(out_abs),
        "elapsed_s": round(time.time() - t0, 3),
    }
    if args.meta_out:
        with open(args.meta_out, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, ensure_ascii=False)
    print(json.dumps(meta, ensure_ascii=False))
    return EXIT_OK


def _cmd_identity_verify(args: argparse.Namespace) -> int:
    rep = verify_hbm_identity(args.ref_hbm, args.cand_hbm)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return EXIT_OK if rep["ok"] else EXIT_ANCHOR_UNSUPPORTED


def run_isolated_subcommand(
    subcmd_args: Sequence[str],
    *,
    python_bin: Optional[str] = None,
    extra_env: Optional[Mapping[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a `post_fold_driver.py` command in a fresh OS subprocess."""
    exe = python_bin or sys.executable
    env = dict(os.environ)
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return subprocess.run(
        [exe, os.path.abspath(__file__), *subcmd_args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _add_common_compile_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--anchor-pass", default=DEFAULT_ANCHOR_PASS)
    sp.add_argument("--march", default="nash-p")
    sp.add_argument("--opt", type=int, default=2)
    sp.add_argument("--balance", type=int, default=100)
    sp.add_argument("--jobs", type=int, default=16)
    sp.add_argument("--core-num", type=int, default=1)
    sp.add_argument("--max-l2m-size", "--max-l2m-bytes", dest="max_l2m_size", type=int, default=12582912)
    sp.add_argument("--max-layer-group-size", "--max-lg-size", dest="max_layer_group_size", type=int, default=None)
    sp.add_argument("--enable-hpc", dest="disable_hpc", action="store_false", default=False)
    sp.add_argument("--disable-hpc", dest="disable_hpc", action="store_true")
    sp.add_argument("--debug", dest="debug", action="store_true", default=False)
    sp.add_argument("--no-debug", dest="debug", action="store_false")
    sp.add_argument("--cache-dir", default="")
    sp.add_argument("--enable-merge-layer", action="store_true")
    sp.add_argument("--allow-input-padding", action="store_true")
    sp.add_argument("--allow-output-padding", action="store_true")
    sp.add_argument("--alloc-l2m-only-for-specified", action="store_true")
    sp.add_argument("--unsafe-allow-spec-only-l2m", action="store_true")
    sp.add_argument("--scratch-dir", default="")
    sp.add_argument("--meta-out", "--out-report", dest="meta_out", default="")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Process-isolated HBDK4 post-fold anchor driver")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_chk = sub.add_parser("self-check", help="Gate G3.8 CAPI & anchor pass probe")
    sp_chk.add_argument("--march", default="nash-p")
    sp_chk.add_argument("--anchor-pass", default=DEFAULT_ANCHOR_PASS)
    sp_chk.set_defaults(func=_cmd_self_check)

    sp_snap = sub.add_parser("snapshot", help="Run b30-opt up to anchor pass and dump .bc")
    sp_snap.add_argument("--input-bc", "--in-bc", dest="input_bc", required=True)
    sp_snap.add_argument("--out-bc", required=True)
    _add_common_compile_flags(sp_snap)
    sp_snap.set_defaults(func=_cmd_snapshot)

    sp_res = sub.add_parser("resume", help="Resume b30-opt after anchor pass and link .hbm")
    sp_res.add_argument("--snap-bc", "--in-bc", dest="snap_bc", required=True)
    sp_res.add_argument("--out-hbm", required=True)
    sp_res.add_argument("--ports-json", default="")
    _add_common_compile_flags(sp_res)
    sp_res.set_defaults(func=_cmd_resume)

    sp_id = sub.add_parser("identity-verify", help="Verify zero-edit resume matches reference HBM")
    sp_id.add_argument("--ref-hbm", required=True)
    sp_id.add_argument("--cand-hbm", required=True)
    sp_id.set_defaults(func=_cmd_identity_verify)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
