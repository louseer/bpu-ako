#!/usr/bin/env python3
"""Deterministic Python / hbdk4 toolchain fingerprint probe.

Standard library only (Python 3.10+). Designed to be imported by:
  - AKO workspace `solution/build.py` (to record toolchain provenance in `build.json`)
  - `export_recipes.py` (to lock compiler version & binary hashes into `<model>__<tier>.yaml`)
  - Exported `_shared_runtime/repro_runner.py` (to enforce Fail-Closed Gate G3 at zero-agent replay time)

The computed `toolchain_digest` hashes only version + sorted relative binary digests (not the
machine-local installation prefix), so identical `hbdk4` builds installed at different paths
produce the exact same `toolchain_digest`, while any compiler upgrade or `.so` change is detected.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple


_BINARY_NAME_PREFIXES = (
    "hbdk-opt",
    "hbdk-lld",
    "hbdk4-perf",
    "libhbdk",
    "_mlir",
)
_MAX_SCAN_DEPTH = 3


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_relevant_binary(filename: str) -> bool:
    if filename in ("hbdk-opt", "hbdk-lld", "hbdk4-perf"):
        return True
    low = filename.lower()
    if low.endswith((".so", ".dylib")) or ".so." in low:
        return any(low.startswith(p) for p in _BINARY_NAME_PREFIXES)
    return False


def _collect_binaries_under(root: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    if not root or not os.path.isdir(root):
        return found
    root_abs = os.path.abspath(root)
    base_depth = root_abs.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root_abs):
        cur_depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        if cur_depth >= _MAX_SCAN_DEPTH:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "tests", "include"))
        for fn in sorted(filenames):
            if not _is_relevant_binary(fn):
                continue
            full = os.path.join(dirpath, fn)
            if not os.path.isfile(full):
                continue
            rel = os.path.relpath(full, root_abs).replace(os.sep, "/")
            found[rel] = f"sha256:{sha256_file(full)}"
    return dict(sorted(found.items()))


def _detect_hbdk4_info() -> Tuple[Optional[str], Optional[str], Dict[str, str]]:
    hbdk4_ver: Optional[str] = None
    compiler_root: Optional[str] = None
    binaries: Dict[str, str] = {}

    try:
        import hbdk4  # type: ignore

        try:
            import hbdk4.compiler as _hc  # type: ignore

            hc_file = getattr(_hc, "__file__", None)
            if isinstance(hc_file, str) and hc_file:
                compiler_root = os.path.dirname(os.path.abspath(hc_file))
            # Prefer `hbdk4.compiler.version.VERSION` (authoritative even when PYTHONPATH overrides site-packages)
            ver_mod = getattr(_hc, "version", None)
            if ver_mod is None:
                try:
                    import hbdk4.compiler.version as ver_mod  # type: ignore
                except Exception:
                    ver_mod = None
            hc_ver = getattr(ver_mod, "VERSION", None) if ver_mod is not None else None
            if isinstance(hc_ver, str) and hc_ver.strip():
                hbdk4_ver = hc_ver.strip()
        except Exception:
            pass
        hbdk_file = getattr(hbdk4, "__file__", None)
        if not compiler_root and isinstance(hbdk_file, str) and hbdk_file:
            compiler_root = os.path.dirname(os.path.abspath(hbdk_file))
        if not compiler_root:
            hbdk_paths = getattr(hbdk4, "__path__", None)
            if hbdk_paths:
                for p_entry in hbdk_paths:
                    cand_comp = os.path.join(str(p_entry), "compiler")
                    if os.path.isdir(cand_comp):
                        compiler_root = os.path.abspath(cand_comp)
                        break
        if not hbdk4_ver:
            top_ver = getattr(hbdk4, "__version__", None)
            if isinstance(top_ver, str) and top_ver.strip():
                hbdk4_ver = top_ver.strip()
    except Exception:
        pass

    # Fallback: read dist-info METADATA next to compiler_root before falling back to global importlib.metadata
    if not hbdk4_ver and compiler_root:
        site_dir = os.path.dirname(os.path.dirname(compiler_root))
        if os.path.isdir(site_dir):
            for entry in sorted(os.listdir(site_dir)):
                if entry.startswith("hbdk4_compiler") and entry.endswith(".dist-info"):
                    meta_p = os.path.join(site_dir, entry, "METADATA")
                    if os.path.isfile(meta_p):
                        try:
                            with open(meta_p, encoding="utf-8", errors="replace") as fh:
                                for line in fh:
                                    if line.startswith("Version:"):
                                        hbdk4_ver = line.split(":", 1)[1].strip()
                                        break
                        except OSError:
                            pass
                    if hbdk4_ver:
                        break

    if not hbdk4_ver:
        for pkg in ("hbdk4-compiler-internal", "hbdk4-compiler", "hbdk4_compiler", "hbdk4"):
            try:
                hbdk4_ver = importlib.metadata.version(pkg)
                break
            except Exception:
                continue

    if compiler_root:
        binaries = _collect_binaries_under(compiler_root)

    # Also capture standalone hbdk-opt / hbdk-lld on PATH if absent from package tree
    for tool in ("hbdk-opt", "hbdk-lld"):
        if not any(os.path.basename(k) == tool for k in binaries):
            resolved = shutil.which(tool)
            if resolved and os.path.isfile(resolved):
                binaries[f"PATH/{tool}"] = f"sha256:{sha256_file(resolved)}"

    return hbdk4_ver, compiler_root, dict(sorted(binaries.items()))


def _detect_optional_pkg_version(module_name: str, dist_names: Tuple[str, ...]) -> Optional[str]:
    try:
        mod = __import__(module_name)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        pass
    for dist in dist_names:
        try:
            return importlib.metadata.version(dist)
        except Exception:
            continue
    return None


def probe_toolchain(include_pytorch: bool = False) -> Dict[str, Any]:
    """Probe active Python + hbdk4 compiler environment and compute `toolchain_digest`."""
    hbdk4_ver, compiler_root, binaries = _detect_hbdk4_info()

    hbdk_opt_sha = next((v for k, v in binaries.items() if os.path.basename(k) == "hbdk-opt"), None)
    hbdk_lld_sha = next((v for k, v in binaries.items() if os.path.basename(k) == "hbdk-lld"), None)
    mlir_core_sha = next(
        (v for k, v in binaries.items() if os.path.basename(k).startswith("_mlir") and (".so" in k or ".dylib" in k)),
        None,
    )

    extra_pkgs: Dict[str, Optional[str]] = {}
    if include_pytorch:
        extra_pkgs["torch"] = _detect_optional_pkg_version("torch", ("torch",))
        extra_pkgs["horizon_plugin_pytorch"] = _detect_optional_pkg_version(
            "horizon_plugin_pytorch", ("horizon-plugin-pytorch", "horizon_plugin_pytorch")
        )

    digest_payload: Dict[str, Any] = {
        "hbdk4_version": hbdk4_ver or "unavailable",
        "binaries": binaries,
    }
    if include_pytorch:
        digest_payload["pytorch_stack"] = extra_pkgs

    raw_bytes = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    toolchain_digest = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"

    info: Dict[str, Any] = {
        "python_executable": os.path.abspath(sys.executable),
        "python_version": platform.python_version(),
        "hbdk4_available": hbdk4_ver is not None or compiler_root is not None,
        "hbdk4_version": hbdk4_ver,
        "hbdk4_compiler_root": compiler_root,
        "hbdk4_pythonpath_entry": (
            os.path.dirname(os.path.dirname(compiler_root))
            if compiler_root and os.path.basename(compiler_root) == "compiler"
            else None
        ),
        "toolchain_digest": toolchain_digest,
        "binaries": {
            "hbdk_opt_sha256": hbdk_opt_sha,
            "hbdk_lld_sha256": hbdk_lld_sha,
            "mlir_core_so_sha256": mlir_core_sha,
            "all_count": len(binaries),
            "files": binaries,
        },
    }
    if include_pytorch:
        info["pytorch_stack"] = extra_pkgs
    return info


_EXPANDED_PROBE_ONLY_BASENAMES = frozenset({"libHBDKPythonCAPI.so", "libHBDKPythonCAPI.dylib"})


def compare_toolchains(expected: Dict[str, Any], actual: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Compare bound `expected` toolchain fingerprint against live `actual` fingerprint."""
    diffs: List[str] = []
    exp_dig = expected.get("toolchain_digest")
    act_dig = actual.get("toolchain_digest")
    if exp_dig and act_dig and exp_dig == act_dig:
        return True, []

    if expected.get("hbdk4_version") != actual.get("hbdk4_version"):
        diffs.append(
            f"hbdk4_version: expected={expected.get('hbdk4_version')} actual={actual.get('hbdk4_version')}"
        )

    exp_files = (expected.get("binaries") or {}).get("files") or {}
    act_files = (actual.get("binaries") or {}).get("files") or {}

    # Backward-compatible digest check for v3.5 recipes exported before `libHBDKPythonCAPI.so` was added
    if not diffs and exp_files and set(exp_files).issubset(act_files):
        extra_keys = set(act_files) - set(exp_files)
        if extra_keys and all(os.path.basename(k) in _EXPANDED_PROBE_ONLY_BASENAMES for k in extra_keys):
            if all(exp_files[k] == act_files[k] for k in exp_files):
                projected: Dict[str, Any] = {
                    "hbdk4_version": actual.get("hbdk4_version") or "unavailable",
                    "binaries": {k: act_files[k] for k in sorted(exp_files)},
                }
                if "pytorch_stack" in expected and "pytorch_stack" in actual:
                    projected["pytorch_stack"] = actual["pytorch_stack"]
                proj_raw = json.dumps(projected, sort_keys=True, separators=(",", ":")).encode("utf-8")
                proj_dig = f"sha256:{hashlib.sha256(proj_raw).hexdigest()}"
                if exp_dig == proj_dig:
                    return True, []

    for k in sorted(set(exp_files) | set(act_files)):
        if exp_files.get(k) != act_files.get(k):
            diffs.append(f"binary[{k}]: expected={exp_files.get(k)} actual={act_files.get(k)}")

    if not diffs and exp_dig != act_dig:
        diffs.append(f"toolchain_digest: expected={exp_dig} actual={act_dig}")
    return len(diffs) == 0, diffs


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Probe active Python + hbdk4 compiler toolchain fingerprint")
    ap.add_argument("--include-pytorch", action="store_true", help="Also probe torch and horizon_plugin_pytorch")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    data = probe_toolchain(include_pytorch=args.include_pytorch)
    txt = json.dumps(data, indent=2, sort_keys=True)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
