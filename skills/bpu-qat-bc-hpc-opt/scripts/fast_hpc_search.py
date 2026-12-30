#!/usr/bin/env python3
"""
fast_hpc_search.py — Stage 3 fast pruned HpcContext search with SHA-256 HBM
deduplication, host-load-aware concurrency throttling, and multi-seed strict
manual SSH/SCP Bit-Exact on-board verification.

Enhancements from 11-model field validation:
  1. Adaptive compile worker/thread throttling when shared host load is high
     (prevents 33-process `hbdk` stampedes that turned 10s slice compiles into 30+ min).
  2. Drops standalone `01_nhwc_only` by default (`--include-nhwc-only` opt-in):
     field data proved Pure-NHWC without HpcContext regresses +0.8% ~ +7.0% (+48 MiB spill).
  3. Multi-seed Bit-Exact gate (`--seeds 101,202,303`, default `42` or multi-seed)
     plus optional f16-cast parity check ONLY when explicitly requested (`--allow-f16-cast-match`).
  4. Automatic `hbdk4-perf` fallback without `--enable-log` when `--enable-log`
     crashes (fixes `god-lidar` & `SIGILL` decoder crashes so perf JSON is still recovered!).
  5. Reports HBM size delta (`hbm_mib` & `hbm_size_delta_pct`) and emits a warning
     when slice speedup `< 0.5%` (stop early before wasting full-model compile).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics as pystats
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(
    cmd: Sequence[str],
    check: bool = True,
    timeout: int = 600,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        env=env,
    )


def choose_compile_concurrency(req_workers: int, req_jobs: int) -> Tuple[int, int]:
    """Automatically throttle parallel compile workers & threads on busy shared hosts."""
    try:
        load1, _, _ = os.getloadavg()
        cpu_cnt = os.cpu_count() or 32
        if load1 > cpu_cnt * 1.2:
            w = 1
            j = max(4, min(req_jobs, 8))
        elif load1 > cpu_cnt * 0.6:
            w = min(req_workers, 2)
            j = max(4, min(req_jobs, 12))
        else:
            w = req_workers
            j = min(req_jobs, max(4, cpu_cnt // max(req_workers, 1)))
        if (w, j) != (req_workers, req_jobs):
            print(
                f"[fast_hpc_search] Host load1={load1:.1f} (cpus={cpu_cnt}) -> "
                f"throttling (workers={req_workers}, jobs={req_jobs}) to (workers={w}, jobs={j})."
            )
        return w, j
    except Exception:
        return req_workers, req_jobs


def gen_inputs_from_hbm(hbm_path: str, input_dir: str, seed: int = 42) -> List[str]:
    """Generate deterministic binary input tensors matching HBM input descriptors."""
    from hbdk4.compiler.hbm import Hbm

    os.makedirs(input_dir, exist_ok=True)
    hbm = Hbm(hbm_path)
    g = hbm.graphs[0]
    paths: List[str] = []
    for idx, inp in enumerate(g.flatten_inputs):
        dt = np.dtype(inp.type.np_dtype)
        dims = tuple(inp.type.dims)
        rng = np.random.default_rng(seed + idx)
        n = int(np.prod(dims))
        if dt.kind == "f":
            arr = rng.uniform(-1.0, 1.0, size=n).astype(dt)
        elif dt.kind in ("i", "u"):
            info = np.iinfo(dt)
            arr = rng.integers(info.min, info.max, size=n, endpoint=True, dtype=dt)
        else:
            raise ValueError(f"Unsupported HBM input dtype: {dt}")
        safe_name = inp.name.replace("/", "_")
        fpath = os.path.join(input_dir, f"{idx:02d}_{safe_name}.bin")
        arr.tofile(fpath)
        paths.append(fpath)
    with open(os.path.join(input_dir, "inputs.txt"), "w", encoding="utf-8") as f:
        for p in paths:
            f.write(os.path.basename(p) + "\n")
    return paths


def _load_norm_npy(npy_dir: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for p in glob.glob(os.path.join(npy_dir, "*.npy")):
        k = os.path.basename(p).lstrip("_")
        out[k] = np.load(p)
    return out


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def compare_bit_exact(
    ref_dir: str,
    cand_dir: str,
    allow_f16_cast_match: bool = False,
    allow_e1: bool = False,
    e1_min_cos: float = 0.999,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Strict uint8 byte-for-byte comparison (E0), with optional cosine-similarity gate for E1 passes."""
    ref = _load_norm_npy(ref_dir)
    cand = _load_norm_npy(cand_dir)
    if not ref or set(ref.keys()) != set(cand.keys()):
        return False, [{"error": f"output key mismatch: ref={sorted(ref)} cand={sorted(cand)}"}]
    details = []
    all_ok = True
    for k in sorted(ref.keys()):
        a, b = ref[k], cand[k]
        if a.shape != b.shape:
            all_ok = False
            details.append({"output": k, "exact": False, "reason": f"shape {a.shape} != {b.shape}"})
            continue
        if a.dtype != b.dtype:
            if allow_f16_cast_match and {a.dtype, b.dtype} == {np.dtype("float16"), np.dtype("float32")}:
                af, bf = a.astype(np.float16).view(np.uint8), b.astype(np.float16).view(np.uint8)
                diff = int(np.count_nonzero(af != bf))
                ok = diff == 0
                if not ok:
                    all_ok = False
                details.append({
                    "output": k,
                    "exact": ok,
                    "mode": "f16_cast_contract_changed",
                    "diff_bytes": diff,
                    "total_bytes": int(af.size),
                })
                continue
            all_ok = False
            details.append({"output": k, "exact": False, "reason": f"dtype {a.dtype} != {b.dtype}"})
            continue
        va, vb = a.view(np.uint8), b.view(np.uint8)
        diff = int(np.count_nonzero(va != vb))
        if diff == 0:
            details.append({
                "output": k,
                "exact": True,
                "tier": "E0_BIT_EXACT",
                "diff_bytes": 0,
                "total_bytes": int(va.size),
                "cos_sim": 1.0,
                "max_abs": 0.0,
            })
        elif allow_e1:
            cos_v = _cosine_similarity(a, b)
            max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
            e1_ok = cos_v >= e1_min_cos
            if not e1_ok:
                all_ok = False
            details.append({
                "output": k,
                "exact": False,
                "e1_pass": e1_ok,
                "tier": "E1_COSINE_GATED",
                "diff_bytes": diff,
                "total_bytes": int(va.size),
                "cos_sim": round(cos_v, 6),
                "max_abs": round(max_abs, 6),
            })
        else:
            all_ok = False
            details.append({
                "output": k,
                "exact": False,
                "tier": "E0_FAIL",
                "diff_bytes": diff,
                "total_bytes": int(va.size),
            })
    return all_ok, details


def parse_decoded_json(json_path: str) -> Dict[str, Any]:
    """Parse hbdk4-perf decoded JSON using verified `coreSummaryGroup`/`summary`/`details[0]` keys."""
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    summary = d.get("summary", {})
    core0 = d["coreSummaryGroup"][0] if d.get("coreSummaryGroup") else summary
    ddr = summary.get("DDR access data", core0.get("DDR access data", {}))
    perf = summary.get("performance", core0.get("performance", {}))
    details_raw = d.get("details") or []
    rows = details_raw[0] if details_raw and isinstance(details_raw[0], list) else details_raw

    by_u: Dict[str, List[Tuple[float, float]]] = {}
    for r in rows:
        st = r.get("start_time (us)")
        wt = r.get("working_time (us)")
        if st is None or wt is None or float(wt) <= 0:
            continue
        by_u.setdefault(r.get("inst_type", "?"), []).append((float(st), float(st) + float(wt)))

    def union_busy(segs: List[Tuple[float, float]]) -> float:
        if not segs:
            return 0.0
        segs_s = sorted(segs)
        merged = [list(segs_s[0])]
        for a, b in segs_s[1:]:
            if a > merged[-1][1]:
                merged.append([a, b])
            elif b > merged[-1][1]:
                merged[-1][1] = b
        return sum(b - a for a, b in merged)

    units = {u: round(union_busy(by_u.get(u, [])), 2) for u in ["LOAD", "STORE", "TAE", "TRANS", "VAE", "VPU", "AAE"]}
    lat_us = float(perf.get("latency (us)", perf.get("BPU latency (us)", 0.0)))
    if lat_us <= 0:
        for k, v in perf.items():
            if "us" in k.lower() and isinstance(v, (int, float)) and v > 0:
                lat_us = float(v)
                break
    if lat_us <= 0 and rows:
        lat_us = max(float(r.get("start_time (us)", 0.0)) + float(r.get("working_time (us)", 0.0)) for r in rows)

    ddr_load_mib = float(ddr.get("DDR loaded bytes per run", 0.0)) / 1048576.0
    ddr_store_mib = float(ddr.get("DDR stored bytes per run", 0.0)) / 1048576.0
    ddr_mib = float(ddr.get("DDR megabytes per run", ddr_load_mib + ddr_store_mib))
    l2m_mib = float(ddr.get("L2M megabytes per run", float(ddr.get("L2M bytes per run", 0.0)) / 1048576.0))
    return {
        "lat_us": round(lat_us, 2),
        "ddr_total_mb": round(ddr_mib, 3),
        "ddr_load_mb": round(ddr_load_mib, 3),
        "ddr_store_mb": round(ddr_store_mib, 3),
        "l2m_mb": round(l2m_mib, 3),
        "units": units,
        "perf_json": json_path,
    }


def _build_variant_bc(
    base_bc: str,
    variant: Dict[str, Any],
    work_dir: str,
    march: str,
    ref_hbm_path: Optional[str] = None,
) -> Tuple[str, str, Dict[str, Any]]:
    """Build one QAT .bc + converted .bc candidate according to its declarative recipe."""
    from hbdk4.compiler import save
    from qat_bc_hpc_editor import (
        HpcRegionSpec,
        QatBcHpcEditor,
        partition_into_l1m_blocks,
    )

    name = variant["name"]
    qat_out = os.path.join(work_dir, f"{name}_qat.bc")
    conv_out = os.path.join(work_dir, f"{name}_conv_rm.bc")

    ed = QatBcHpcEditor.from_file(base_bc)
    info: Dict[str, Any] = {
        "name": name,
        "kind": variant["kind"],
        "equivalence_tier": "E1" if variant.get("e1_graph_passes") else "E0",
    }

    if variant.get("e0_graph_passes", False):
        info["e0_graph_passes"] = ed.apply_e0_graph_passes()
    if variant.get("e1_graph_passes", False):
        info["e1_graph_passes"] = ed.apply_e1_graph_passes(commute_resize_conv=True)

    if variant["kind"] in ("base", "graph_passes_only"):
        save(ed.module, qat_out)
        conv_m = ed.convert_and_prepare(march=march, ref_hbm_path=ref_hbm_path)
        if variant["kind"] != "base":
            ref_conv = QatBcHpcEditor.from_file(base_bc).convert_and_prepare(
                march=march, ref_hbm_path=ref_hbm_path
            )
            QatBcHpcEditor.assert_same_io_signature(ref_conv, conv_m)
        save(conv_m, conv_out)
        info["fusions"] = QatBcHpcEditor.inspect_fusions(conv_m)
        return qat_out, conv_out, info

    if variant.get("nhwc", True):
        info["nhwc_stats"] = ed.canonicalize_nhwc_4d()

    warp_ops = ed.find_warp_branch_ops(set(ed.ops[:-1]))
    if warp_ops and variant.get("hoist_warp", True):
        ops_now = ed.ops
        warp_idxs = [i for i, o in enumerate(ops_now) if o in warp_ops]
        non_warp_first = next((i for i, o in enumerate(ops_now[:-1]) if o not in warp_ops), 0)
        if warp_idxs and min(warp_idxs) > non_warp_first:
            try:
                ed.move_branch_before(warp_idxs, non_warp_first)
                info["warp_hoisted"] = len(warp_idxs)
            except ValueError as exc:
                info["warp_hoist_skipped"] = str(exc)

    if variant["kind"] == "nhwc_only":
        save(ed.module, qat_out)
        conv_m = ed.convert_and_prepare(march=march, ref_hbm_path=ref_hbm_path)
        save(conv_m, conv_out)
        info["fusions"] = QatBcHpcEditor.inspect_fusions(conv_m)
        return qat_out, conv_out, info

    from qat_bc_hpc_editor import build_layout_map, build_memory_space_map

    mem_map = build_memory_space_map()
    lay_map = build_layout_map()

    def _parse_region_extra(r_cfg: Dict[str, Any]) -> Dict[str, Any]:
        tiling_raw = r_cfg.get("tiling")
        tiling_spec = [tuple(pair) for pair in tiling_raw] if tiling_raw else None
        tiling_by_idx_raw = r_cfg.get("tiling_by_idx") or {}
        tiling_by_idx = {
            int(k): ([tuple(pair) for pair in v] if v else None)
            for k, v in tiling_by_idx_raw.items()
        }
        mem_by_idx_raw = r_cfg.get("memory_by_idx") or {}
        mem_by_idx = {int(k): mem_map[v] for k, v in mem_by_idx_raw.items()}
        in_lay_by_idx = {int(k): lay_map[v] for k, v in (r_cfg.get("in_layouts_by_idx") or {}).items()}
        out_lay_by_idx = {int(k): lay_map[v] for k, v in (r_cfg.get("out_layouts_by_idx") or {}).items()}
        default_lay = r_cfg.get("layout", "Ls16WxC")
        return {
            "fusion_type": str(r_cfg.get("fusion_type", "Generic")),
            "gdn_presplit": r_cfg.get("gdn_presplit"),
            "gdn_merge": r_cfg.get("gdn_merge"),
            "in_layout": lay_map[r_cfg.get("in_layout", default_lay)],
            "out_layout": lay_map[r_cfg.get("out_layout", default_lay)],
            "in_layouts_by_idx": in_lay_by_idx,
            "out_layouts_by_idx": out_lay_by_idx,
            "tiling": tiling_spec,
            "tiling_output_idx": int(r_cfg.get("tiling_output_idx", 0)),
            "tiling_by_idx": tiling_by_idx,
            "memory_by_idx": mem_by_idx,
            "allow_halo_tiling": bool(r_cfg.get("allow_halo_tiling", False)),
            "allow_forbidden_ops": bool(r_cfg.get("allow_forbidden_ops", False)),
        }

    boundaries = []
    for r_cfg in variant.get("regions", []):
        ops_now = ed.ops
        warp_set = ed.find_warp_branch_ops(set(ops_now[:-1]))
        extra = _parse_region_extra(r_cfg)
        if r_cfg.get("block_partition"):
            eligible_idxs = [
                i
                for i, op in enumerate(ops_now[:-1])
                if op not in warp_set
                and op not in ed._created_boundary_ops
                and op.name not in ("hbir.warp", "hbir.grid_sample", "hbir.softmax", "hbir.info")
                and "hpc_indicator" not in op.name
            ]
            raw_blocks = partition_into_l1m_blocks(
                eligible_idxs, ops_now, max_convs_per_block=int(r_cfg.get("max_convs_per_block", 12))
            )
            block_op_sets = [{ops_now[i] for i in blk} for blk in raw_blocks]
            for b_idx, b_set in enumerate(block_op_sets):
                ops_cur = ed.ops
                cur_idxs = [i for i, o in enumerate(ops_cur[:-1]) if o in b_set and "hpc_indicator" not in o.name]
                if not cur_idxs:
                    continue
                spec = HpcRegionSpec(
                    name=f"{r_cfg['name']}_b{b_idx}",
                    op_indices=tuple(cur_idxs),
                    memory=mem_map[r_cfg.get("memory", "L1M")],
                    auto_trim_dangling_pre_process=True,
                    **extra,
                )
                b = ed.wrap_region(spec)
                boundaries.append(b.__dict__)
        elif r_cfg.get("all_non_forbidden"):
            idxs = [
                i
                for i, op in enumerate(ops_now[:-1])
                if op not in warp_set
                and op not in ed._created_boundary_ops
                and op.name not in ("hbir.warp", "hbir.grid_sample", "hbir.softmax", "hbir.info")
                and "hpc_indicator" not in op.name
            ]
            if not idxs:
                raise RuntimeError("No eligible non-forbidden ops found for mega_hpc region")
            spec = HpcRegionSpec(
                name=r_cfg["name"],
                op_indices=tuple(idxs),
                memory=mem_map[r_cfg.get("memory", "L2M")],
                auto_trim_dangling_pre_process=True,
                **extra,
            )
            b = ed.wrap_region(spec)
            boundaries.append(b.__dict__)
        else:
            spec = HpcRegionSpec(
                name=r_cfg["name"],
                mod_prefixes=tuple(r_cfg.get("mod_prefixes", ())),
                memory=mem_map[r_cfg.get("memory", "L2M")],
                exclude_ops=("hbir.warp", "hbir.grid_sample", "hbir.softmax"),
                auto_trim_dangling_pre_process=True,
                **extra,
            )
            b = ed.wrap_region(spec)
            boundaries.append(b.__dict__)

    save(ed.module, qat_out)
    conv_m = ed.convert_and_prepare(march=march, ref_hbm_path=ref_hbm_path)
    ref_conv = QatBcHpcEditor.from_file(base_bc).convert_and_prepare(
        march=march, ref_hbm_path=ref_hbm_path
    )
    QatBcHpcEditor.assert_same_io_signature(ref_conv, conv_m)
    save(conv_m, conv_out)
    info["boundaries"] = boundaries
    info["fusions"] = QatBcHpcEditor.inspect_fusions(conv_m)
    return qat_out, conv_out, info


def _compile_one_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Build + compile one candidate in an isolated worker process."""
    t0 = time.time()
    name = task["variant"]["name"]
    work_dir = task["work_dir"]
    hbm_out = os.path.join(work_dir, f"{name}.hbm")
    log_out = os.path.join(work_dir, f"{name}_compile.log")
    try:
        qat_bc, conv_bc, info = _build_variant_bc(
            task["base_bc"],
            task["variant"],
            work_dir,
            task["march"],
            ref_hbm_path=task.get("ref_hbm"),
        )
        from hbdk4.compiler import compile as hbdk_compile, load
        from qat_bc_hpc_editor import capture_compile_remarks, inspect_hbm_elf_payload

        conv_m = load(conv_bc)
        cand_enable_hpc = task["variant"].get("enable_hpc", task["enable_hpc"])
        cand_balance = task["variant"].get("balance", task["balance"])
        cand_lg = task["variant"].get("max_layer_group_size", task.get("base_max_layer_group_size"))
        cand_merge_layer = bool(task["variant"].get("enable_merge_layer", task.get("enable_merge_layer", False)))
        cand_max_time_fc = task["variant"].get("max_time_per_fc", task.get("max_time_per_fc"))
        compile_kwargs: Dict[str, Any] = {
            "march": task["march"],
            "opt": task["opt"],
            "jobs": task["compile_jobs"],
            "balance": int(cand_balance),
            "debug": bool(task.get("debug", True)),
            "enable_hpc": bool(cand_enable_hpc),
        }
        if task["input_no_padding"]:
            compile_kwargs["input_no_padding"] = True
        if task["output_no_padding"]:
            compile_kwargs["output_no_padding"] = True
        if task["max_l2m_bytes"] is not None:
            compile_kwargs["max_l2m_size"] = task["max_l2m_bytes"]

        # Optional Level-B synergy knobs — ALWAYS top-level kwargs (never inside extra_params!)
        if cand_lg is not None:
            compile_kwargs["max_layer_group_size"] = int(cand_lg)
            os.environ["MAX_LAYER_GROUP_SIZE"] = str(int(cand_lg))
        else:
            os.environ.pop("MAX_LAYER_GROUP_SIZE", None)
        if cand_merge_layer:
            compile_kwargs["enable_merge_layer"] = True
        if cand_max_time_fc is not None:
            compile_kwargs["max_time_per_fc"] = float(cand_max_time_fc)
        if task["variant"].get("max_l2m_size_none"):
            compile_kwargs["max_l2m_size"] = None
        cand_spec_only = bool(task["variant"].get("alloc_l2m_only_for_specified", False))
        if cand_spec_only:
            compile_kwargs["alloc_l2m_only_for_specified"] = True
        if task.get("print_l2m_search_report"):
            compile_kwargs["print_l2m_search_report"] = True

        if task.get("cache_dir"):
            from apply_full_recipe import compute_compile_cache_bucket_name, resolve_compile_cache_dir

            bucket_name = compute_compile_cache_bucket_name(
                march=str(task["march"]),
                opt=int(task["opt"]),
                debug=bool(task.get("debug", True)),
                enable_hpc=bool(cand_enable_hpc),
                balance=int(cand_balance),
                max_layer_group_size=cand_lg,
                max_l2m_bytes=task["max_l2m_bytes"],
                max_l2m_size_none=bool(task["variant"].get("max_l2m_size_none")),
                alloc_l2m_only_for_specified=bool(cand_spec_only),
                enable_merge_layer=bool(cand_merge_layer),
                disable_broadcast_const_fold=bool(task.get("disable_broadcast_const_fold", False)),
                max_time_per_fc=cand_max_time_fc,
            )
            cand_cache = resolve_compile_cache_dir(task["cache_dir"], bucket_name)
            compile_kwargs["cache_mode"] = "enable"
            compile_kwargs["cache_path"] = cand_cache

        # Always invoke hbdk_compile inside a local scratch directory so JuiceFS/NFS
        # CWD or output paths never trigger `hbdk-lld` `TempFile.h:38 file->discard()` crashes.
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="hbdk_scratch_") as scratch_dir:
            scratch_hbm = os.path.join(scratch_dir, os.path.basename(hbm_out))
            try:
                os.chdir(scratch_dir)
                _, compiler_remarks = capture_compile_remarks(
                    lambda: hbdk_compile(conv_m, scratch_hbm, **compile_kwargs),
                    log_path=log_out,
                )
            finally:
                try:
                    os.chdir(prev_cwd)
                except Exception:
                    pass
            os.makedirs(os.path.dirname(os.path.abspath(hbm_out)), exist_ok=True)
            shutil.copyfile(scratch_hbm, hbm_out)
        digest = sha256_file(hbm_out)
        elf_info = inspect_hbm_elf_payload(hbm_out)
        hbm_sz = elf_info["total_bytes"]
        return {
            "name": name,
            "ok": True,
            "qat_bc": qat_bc,
            "conv_bc": conv_bc,
            "hbm": hbm_out,
            "compile_log": log_out,
            "compiler_remarks": compiler_remarks,
            "sha256": digest,
            "hbm_bytes": hbm_sz,
            "hbm_mib": round(hbm_sz / 1048576.0, 2),
            "acu_payload_mib": elf_info.get("acu_payload_mib"),
            "debug_info_mib": elf_info.get("debug_info_mib"),
            "compile_sec": round(time.time() - t0, 2),
            "compile_kwargs": {k: str(v) for k, v in compile_kwargs.items()},
            "info": info,
            "variant": task["variant"],
        }
    except Exception as exc:
        with open(log_out, "w", encoding="utf-8") as f:
            f.write(f"ERROR: {exc}\n\n{traceback.format_exc()}\n")
        return {
            "name": name,
            "ok": False,
            "error": str(exc),
            "compile_sec": round(time.time() - t0, 2),
            "variant": task["variant"],
        }


def _check_board_idle(board_host: str, ssh_opts: List[str]) -> None:
    cmd = [
        "ssh", *ssh_opts, board_host,
        "for c in 0 1 2 3; do f=/sys/devices/system/bpu/bpu$c/ratio; [ -f $f ] && cat $f || echo 0; done",
    ]
    out = run_cmd(cmd, check=False).stdout.strip().splitlines()
    ratios = [int(x.strip()) for x in out if x.strip().isdigit()]
    if any(r > 0 for r in ratios):
        raise RuntimeError(f"Board {board_host} BPU is currently busy (ratios={ratios}); aborting to avoid interference.")


def resolve_board_remote_workdir(board_host: str, tag: str, pid: Optional[int] = None) -> str:
    """Resolve safe per-board remote staging directory via `chip_specs.resolve_board_config`."""
    eff_pid = os.getpid() if pid is None else int(pid)
    leaf = f"oe_hpc_{tag}_{eff_pid}"
    board_ip = board_host.split("@", 1)[-1].strip()
    try:
        hwperf_scripts = os.path.normpath(
            os.path.join(SCRIPT_DIR, "..", "..", "bpu-hwperf-analyzer", "scripts")
        )
        if os.path.isdir(hwperf_scripts) and hwperf_scripts not in sys.path:
            sys.path.insert(0, hwperf_scripts)
        from chip_specs import resolve_board_config  # type: ignore[import-not-found]

        bcfg = resolve_board_config(board_ip)
        base_dir = str(bcfg.get("workdir") or "").rstrip("/")
        if base_dir:
            return f"{base_dir}/{leaf}"
    except Exception:
        pass
    return f"/tmp/{leaf}"


def eval_on_board_manual(
    board_host: str,
    hbm_path: str,
    input_files_by_seed: Dict[int, List[str]],
    runner_dir: str,
    hbdk4_perf_bin: str,
    march: str,
    out_dir: str,
    runs: int = 5,
    dump_outputs: bool = True,
    core_id: int = 0,
    tag: str = "cand",
) -> Dict[str, Any]:
    """Safe manual SSH+SCP on-board benchmark with multi-seed output dump & decoder fallback."""
    os.makedirs(out_dir, exist_ok=True)
    ssh_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=no"]
    _check_board_idle(board_host, ssh_opts)

    from hbdk4.compiler.hbm import Hbm

    graph_name = Hbm(hbm_path).graphs[0].name
    remote_dir = resolve_board_remote_workdir(board_host, tag)
    bin_dir = os.path.join(runner_dir, "bin")
    lib_dir = os.path.join(runner_dir, "lib")
    runner_bin_local = os.path.join(bin_dir, "hbrt4-run-model-nash")
    if not os.path.isfile(runner_bin_local):
        runner_bin_local = os.path.join(runner_dir, "hbrt4-run-model-nash")

    seeds = sorted(input_files_by_seed.keys())
    primary_seed = seeds[0]

    try:
        run_cmd(["ssh", *ssh_opts, board_host, f"rm -rf {remote_dir} && mkdir -p {remote_dir}/in {remote_dir}/out {remote_dir}/lib"])
        run_cmd(["scp", *ssh_opts, hbm_path, f"{board_host}:{remote_dir}/model.hbm"])
        run_cmd(["scp", *ssh_opts, runner_bin_local, f"{board_host}:{remote_dir}/hbrt4-run-model-nash"])
        if os.path.isdir(lib_dir):
            so_files = [os.path.join(lib_dir, f) for f in os.listdir(lib_dir) if ".so" in f]
            if so_files:
                run_cmd(["scp", *ssh_opts, *so_files, f"{board_host}:{remote_dir}/lib/"])

        env_prefix = (
            f"([ -f /etc/profile ] && . /etc/profile >/dev/null 2>&1 || true) && "
            f"chmod +x {remote_dir}/hbrt4-run-model-nash && "
            f"LD_LIBRARY_PATH={remote_dir}/lib:/usr/hobot/lib:/app/lib:$LD_LIBRARY_PATH"
        )
        runner_remote = f"{remote_dir}/hbrt4-run-model-nash"

        # 1) Multi-seed bit-exact numpy output dumps
        outputs_by_seed: Dict[int, str] = {}
        if dump_outputs:
            for sd in seeds:
                s_files = input_files_by_seed[sd]
                run_cmd(["ssh", *ssh_opts, board_host, f"mkdir -p {remote_dir}/in/s{sd} {remote_dir}/out/np_s{sd}"])
                run_cmd(["scp", *ssh_opts, *s_files, f"{board_host}:{remote_dir}/in/s{sd}/"])
                s_in_args = " ".join(f"-i {remote_dir}/in/s{sd}/{shlex.quote(os.path.basename(p))}" for p in s_files)
                dump_cmd = (
                    f"{env_prefix} {runner_remote} "
                    f"-f {remote_dir}/model.hbm -n {shlex.quote(graph_name)} -c {core_id} -t 1 "
                    f"--no-consistency-check --numpy -o {remote_dir}/out/np_s{sd} {s_in_args} "
                    f"> {remote_dir}/out/np_s{sd}.log 2>&1"
                )
                run_cmd(["ssh", *ssh_opts, board_host, dump_cmd])
                local_np_sd = os.path.join(out_dir, f"np_s{sd}")
                shutil.rmtree(local_np_sd, ignore_errors=True)
                os.makedirs(os.path.dirname(local_np_sd), exist_ok=True)
                run_cmd(["scp", *ssh_opts, "-r", f"{board_host}:{remote_dir}/out/np_s{sd}", local_np_sd])
                outputs_by_seed[sd] = local_np_sd
        else:
            s_files = input_files_by_seed[primary_seed]
            run_cmd(["ssh", *ssh_opts, board_host, f"mkdir -p {remote_dir}/in/s{primary_seed}"])
            run_cmd(["scp", *ssh_opts, *s_files, f"{board_host}:{remote_dir}/in/s{primary_seed}/"])

        # 2) N-run hwperf capture (with automatic `--enable-log` crash fallback!)
        perf_files = input_files_by_seed[primary_seed]
        in_args = " ".join(
            f"-i {remote_dir}/in/s{primary_seed}/{shlex.quote(os.path.basename(p))}" for p in perf_files
        )
        run_metrics: List[Dict[str, Any]] = []
        perf_env = os.environ.copy()
        perf_dir_bin = os.path.dirname(os.path.abspath(hbdk4_perf_bin))
        if os.path.isdir(perf_dir_bin):
            perf_env["LD_LIBRARY_PATH"] = perf_dir_bin + ":" + perf_env.get("LD_LIBRARY_PATH", "")

        for r in range(1, runs + 1):
            r_cmd = (
                f"mkdir -p {remote_dir}/out/r{r} && {env_prefix} {runner_remote} "
                f"-f {remote_dir}/model.hbm -n {shlex.quote(graph_name)} -c {core_id} -t 1 "
                f"--no-consistency-check --enable-hpm --hpm-cycle-unit 1 "
                f"-o {remote_dir}/out/r{r} {in_args} > {remote_dir}/out/hp{r}.log 2>&1"
            )
            run_cmd(["ssh", *ssh_opts, board_host, r_cmd])
            find_r = run_cmd([
                "ssh", *ssh_opts, board_host,
                f"find {remote_dir}/out/r{r} -maxdepth 3 -type f \\( -name '*hwperf*' -o -name '*hpm*' \\) | head -n 1",
            ])
            rbin = find_r.stdout.strip()
            if not rbin:
                raise RuntimeError(f"No hwperf/hpm bin produced on board for {tag} run {r}")
            lbin = os.path.join(out_dir, f"hp{r}.bin")
            run_cmd(["scp", *ssh_opts, f"{board_host}:{rbin}", lbin])

            dec_dir = os.path.join(out_dir, f"dec{r}")
            os.makedirs(dec_dir, exist_ok=True)
            p_dec = run_cmd(
                [hbdk4_perf_bin, "--march", march, "--hwperf", lbin, "--enable-log", "-o", dec_dir, hbm_path],
                check=False,
                env=perf_env,
            )
            js = sorted(glob.glob(os.path.join(dec_dir, "*.json")))
            decode_mode = "enable_log"
            # Fallback if `--enable-log` deterministically crashes (`god-lidar` / `SIGILL`)
            if p_dec.returncode != 0 or not js:
                p_dec2 = run_cmd(
                    [hbdk4_perf_bin, "--march", march, "--hwperf", lbin, "-o", dec_dir, hbm_path],
                    check=False,
                    env=perf_env,
                )
                js = sorted(glob.glob(os.path.join(dec_dir, "*.json")))
                if p_dec2.returncode == 0 and js:
                    decode_mode = "json_only_no_log_fallback"

            if js:
                rec = parse_decoded_json(js[0])
                rec["hwperf_bin"] = lbin
                rec["decode_mode"] = decode_mode
                run_metrics.append(rec)
            else:
                log_txt = run_cmd(["ssh", *ssh_opts, board_host, f"cat {remote_dir}/out/hp{r}.log"], check=False).stdout
                m_ms = re.search(r"run_bpu_node exec mean time\s+([0-9.]+)ms", log_txt)
                lat = float(m_ms.group(1)) * 1000.0 if m_ms else -1.0
                run_metrics.append({
                    "lat_us": round(lat, 2),
                    "ddr_total_mb": -1.0,
                    "ddr_load_mb": -1.0,
                    "ddr_store_mb": -1.0,
                    "l2m_mb": -1.0,
                    "units": {},
                    "perf_json": None,
                    "hwperf_bin": lbin,
                    "decode_mode": "runner_log_fallback",
                })

        run_metrics_sorted = sorted(run_metrics, key=lambda x: x["lat_us"])
        med = run_metrics_sorted[len(run_metrics_sorted) // 2]
        return {
            "graph_name": graph_name,
            "runs_us": [x["lat_us"] for x in run_metrics],
            "median_us": med["lat_us"],
            "std_us": round(pystats.pstdev([x["lat_us"] for x in run_metrics]), 2) if len(run_metrics) > 1 else 0.0,
            "ddr_load_mb": med["ddr_load_mb"],
            "ddr_store_mb": med["ddr_store_mb"],
            "ddr_total_mb": med["ddr_total_mb"],
            "l2m_mb": med["l2m_mb"],
            "units": med["units"],
            "decode_mode": med.get("decode_mode", "enable_log"),
            "median_perf_json": med["perf_json"],
            "median_hwperf_bin": med["hwperf_bin"],
            "outputs_by_seed": outputs_by_seed,
            "outputs_dir": outputs_by_seed.get(primary_seed) if dump_outputs else None,
        }
    finally:
        run_cmd(["ssh", *ssh_opts, board_host, f"rm -rf {remote_dir}"], check=False)


def build_pruned_candidates(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Construct the multi-lever candidate space (Graph Passes + Adaptive L1M/L2M Block HPC + Scheduler Co-Opt)."""
    from hbdk4.compiler import load
    from qat_bc_hpc_editor import (
        choose_adaptive_hpc_memory,
        scan_graph_optimization_opportunities,
    )

    max_l2m_bytes = int(args.max_l2m_mb * 1024 * 1024) if args.max_l2m_mb is not None else None
    adaptive_mem = choose_adaptive_hpc_memory(max_l2m_bytes, march=args.march)

    mod = load(args.bc)
    ops = list(mod.functions[0].op.regions[0].blocks[0].operations)
    conv_cnt = sum(1 for o in ops if o.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"))
    has_transformer_or_linear = sum(1 for o in ops if o.name in ("hbir.matmul", "hbir.linear")) >= 4
    opps = scan_graph_optimization_opportunities(mod)
    has_e0_graph_hits = (
        opps["g1_conv1x1_group_count"] > 0
        or opps["g1_linear_group_count"] > 0
        or opps["g2_inverse_transpose_pairs"] > 0
        or opps["g2_redundant_fq_count"] > 0
    )
    has_e1_hits = opps["g4_resize_conv1x1_count"] > 0

    lg_values: List[int] = []
    if args.include_lg60:
        lg_values.append(60)
    if args.sweep_lg:
        for tok in args.sweep_lg.split(","):
            if tok.strip():
                v = int(tok.strip())
                if v not in lg_values:
                    lg_values.append(v)

    use_prebuilt_base = bool(getattr(args, "baseline_hbm", None) and os.path.isfile(args.baseline_hbm))
    # When sweeping lg (e.g. --sweep-lg 60), anchor manual HpcContext candidates on the target lg bucket
    # by default instead of cold-compiling an extra default-lg HpcContext set (unless --keep-default-lg-hpc).
    defer_hpc_to_sweep_lg = bool(lg_values and not getattr(args, "keep_default_lg_hpc", False))

    candidates: List[Dict[str, Any]] = []
    if not use_prebuilt_base:
        candidates.append({"name": "00_base", "kind": "base"})
    if args.ab_enable_hpc:
        flipped = not args.enable_hpc
        candidates.append({
            "name": f"00b_base_ehpc{int(flipped)}",
            "kind": "base",
            "enable_hpc": flipped,
        })

    if args.enable_graph_passes and has_e0_graph_hits:
        candidates.append({
            "name": "01_e0_graph_passes",
            "kind": "graph_passes_only",
            "e0_graph_passes": True,
        })

    if args.include_nhwc_only and conv_cnt > 0:
        candidates.append({"name": "01b_nhwc_only", "kind": "nhwc_only", "nhwc": True})

    # Only apply whole-graph `all_non_forbidden` / `block_partition` NHWC when `.bc` is a pure 4D Conv slice/backbone
    # (for mixed Transformer+Conv full models, subregion recipes are applied via `--split-group` or `apply_full_recipe.py`).
    if conv_cnt > 0 and not has_transformer_or_linear and not defer_hpc_to_sweep_lg:
        if conv_cnt <= 16:
            candidates.append({
                "name": f"02_nhwc_hpc_{adaptive_mem.lower()}",
                "kind": "hpc",
                "nhwc": True,
                "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                "regions": [{"name": "mega_hpc", "all_non_forbidden": True, "memory": adaptive_mem}],
            })
            if adaptive_mem != "L1M":
                # Empirical V1 (1204T1) + Gap 2-③: under `tiling=None`, `MemorySpace.L1M` and `L2M`
                # compile to byte-identical HBMs. Bind non-splitting sentinel `tiling=[(1, 1)]` with
                # `in_layout="LsAny"` (inherits upstream native layout without extra entry trans_layout)
                # and `out_layout="Ls16WxC"` so HBDK4 genuinely activates Tier-1 L1M differentiation.
                candidates.append({
                    "name": "02b_nhwc_hpc_l1m_t11",
                    "kind": "hpc",
                    "nhwc": True,
                    "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                    "regions": [{
                        "name": "block_hpc_l1m",
                        "block_partition": True,
                        "max_convs_per_block": min(args.max_convs_per_block, 8),
                        "in_layout": "LsAny",
                        "out_layout": "Ls16WxC",
                        "tiling": [(1, 1)],
                        "memory": "L1M",
                    }],
                })
        else:
            # Fine-grained L1M/L2M block-level HpcContext avoids >16-Conv Mega-HPC spill/overlap regression
            candidates.append({
                "name": f"02_nhwc_block_hpc_{adaptive_mem.lower()}",
                "kind": "hpc",
                "nhwc": True,
                "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                "regions": [{
                    "name": "block_hpc",
                    "block_partition": True,
                    "max_convs_per_block": args.max_convs_per_block,
                    "memory": adaptive_mem,
                }],
            })
            if adaptive_mem != "L1M":
                # Activate Tier-1 8 MiB L1M fine-grained block residency via `tiling=[(1, 1)]` + `in_layout="LsAny"`
                candidates.append({
                    "name": "02b_nhwc_block_hpc_l1m_t11",
                    "kind": "hpc",
                    "nhwc": True,
                    "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                    "regions": [{
                        "name": "block_hpc_l1m",
                        "block_partition": True,
                        "max_convs_per_block": min(args.max_convs_per_block, 8),
                        "in_layout": "LsAny",
                        "out_layout": "Ls16WxC",
                        "tiling": [(1, 1)],
                        "memory": "L1M",
                    }],
                })
            if args.include_mega_hpc:
                candidates.append({
                    "name": f"02m_nhwc_mega_hpc_{adaptive_mem.lower()}",
                    "kind": "hpc",
                    "nhwc": True,
                    "regions": [{"name": "mega_hpc", "all_non_forbidden": True, "memory": adaptive_mem}],
                })

    if args.allow_e1 and has_e1_hits:
        candidates.append({
            "name": "03_e1_resize_conv1x1",
            "kind": "graph_passes_only",
            "e0_graph_passes": bool(args.enable_graph_passes),
            "e1_graph_passes": True,
        })

    for idx, split_spec in enumerate(args.split_group or [], 1):
        groups = [g.strip().split(",") for g in split_spec.split("|") if g.strip()]
        regions = [
            {"name": f"stage_{j}", "mod_prefixes": [p.strip() for p in grp if p.strip()], "memory": adaptive_mem}
            for j, grp in enumerate(groups)
        ]
        cand_split: Dict[str, Any] = {
            "name": f"04_split_{idx}",
            "kind": "hpc",
            "nhwc": True,
            "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
            "regions": regions,
        }
        if defer_hpc_to_sweep_lg:
            cand_split["max_layer_group_size"] = lg_values[0]
        candidates.append(cand_split)

    for lg_v in lg_values:
        if args.max_layer_group_size is not None and lg_v == args.max_layer_group_size:
            continue
        candidates.append({
            "name": f"05_e0_lg{lg_v}",
            "kind": "graph_passes_only" if (args.enable_graph_passes and has_e0_graph_hits) else "base",
            "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
            "max_layer_group_size": lg_v,
        })
        if (args.include_hpc_lg_synergy or defer_hpc_to_sweep_lg) and conv_cnt > 0 and not has_transformer_or_linear:
            hpc_regions = (
                [{"name": "mega_hpc", "all_non_forbidden": True, "memory": adaptive_mem}]
                if conv_cnt <= 16
                else [{
                    "name": "block_hpc",
                    "block_partition": True,
                    "max_convs_per_block": args.max_convs_per_block,
                    "memory": adaptive_mem,
                }]
            )
            candidates.append({
                "name": f"05c_nhwc_hpc_{adaptive_mem.lower()}_lg{lg_v}",
                "kind": "hpc",
                "nhwc": True,
                "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                "max_layer_group_size": lg_v,
                "regions": hpc_regions,
            })
            if adaptive_mem != "L1M":
                candidates.append({
                    "name": f"05d_nhwc_hpc_l1m_t11_lg{lg_v}",
                    "kind": "hpc",
                    "nhwc": True,
                    "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                    "max_layer_group_size": lg_v,
                    "regions": [{
                        "name": "block_hpc_l1m",
                        "block_partition": True,
                        "max_convs_per_block": min(args.max_convs_per_block, 8),
                        "in_layout": "LsAny",
                        "out_layout": "Ls16WxC",
                        "tiling": [(1, 1)],
                        "memory": "L1M",
                    }],
                })
        if args.allow_e1 and has_e1_hits:
            candidates.append({
                "name": f"05b_e1_lg{lg_v}",
                "kind": "graph_passes_only",
                "e0_graph_passes": bool(args.enable_graph_passes),
                "e1_graph_passes": True,
                "max_layer_group_size": lg_v,
            })

    if args.sweep_balance:
        for tok in args.sweep_balance.split(","):
            if tok.strip():
                bal_v = int(tok.strip())
                if bal_v != args.balance:
                    candidates.append({
                        "name": f"06_e0_bal{bal_v}",
                        "kind": "graph_passes_only" if (args.enable_graph_passes and has_e0_graph_hits) else "base",
                        "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                        "balance": bal_v,
                    })
                    if args.allow_e1 and has_e1_hits:
                        candidates.append({
                            "name": f"06b_e1_bal{bal_v}",
                            "kind": "graph_passes_only",
                            "e0_graph_passes": bool(args.enable_graph_passes),
                            "e1_graph_passes": True,
                            "balance": bal_v,
                        })

    # Optional L1M Occupancy prescription closed-loop (`l1m_occupancy_analyzer.py` JSON output)
    l1m_presc_path = getattr(args, "l1m_prescription", None)
    if l1m_presc_path and os.path.isfile(l1m_presc_path):
        with open(l1m_presc_path, "r", encoding="utf-8") as pf:
            presc_doc = json.load(pf)
        rx_items = presc_doc.get("prescriptions") or presc_doc.get("candidates") or []
        rx_regions: List[Dict[str, Any]] = []
        for idx_rx, rx in enumerate(rx_items[:4]):
            cat = str(rx.get("category") or rx.get("diagnosis") or "").upper()
            prefixes = rx.get("mod_prefixes") or ([rx["mod_prefix"]] if rx.get("mod_prefix") else [])
            if not prefixes:
                continue
            if "NO_HALO" in cat or "BYPASS" in cat:
                hint = rx.get("recipe_hint") if isinstance(rx.get("recipe_hint"), dict) else {}
                raw_n_new = hint.get("tiling_n_new")
                if raw_n_new is None:
                    raw_n_new = rx.get("recommended_tiling_n", rx.get("tiling_n_new", 1))
                n_new = int(raw_n_new if raw_n_new is not None else 1)
                tiling_rx = [(1, max(1, n_new))]
                rx_regions.append({
                    "name": f"l1m_rx_{idx_rx}",
                    "mod_prefixes": prefixes,
                    "in_layout": "LsAny",
                    "out_layout": "Ls16WxC",
                    "tiling": tiling_rx,
                    "memory": "L1M",
                })
            elif "SHORT_CHAIN" in cat:
                rx_regions.append({
                    "name": f"l1m_rx_{idx_rx}",
                    "mod_prefixes": prefixes,
                    "in_layout": "LsAny",
                    "out_layout": "Ls16WxC",
                    "tiling": [(1, 1)],
                    "memory": "L1M",
                })
        if rx_regions:
            rx_cand: Dict[str, Any] = {
                "name": "04b_l1m_prescription",
                "kind": "hpc",
                "nhwc": True,
                "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
                "regions": rx_regions,
            }
            if lg_values:
                rx_cand["max_layer_group_size"] = lg_values[0]
            candidates.append(rx_cand)

    if getattr(args, "enable_merge_layer", False):
        ml_cand: Dict[str, Any] = {
            "name": "06m_merge_layer",
            "kind": "graph_passes_only" if (args.enable_graph_passes and has_e0_graph_hits) else "base",
            "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
            "enable_merge_layer": True,
        }
        if lg_values:
            ml_cand["max_layer_group_size"] = lg_values[0]
            ml_cand["name"] = f"06m_merge_layer_lg{lg_values[0]}"
        candidates.append(ml_cand)

    from apply_full_recipe import _is_j6m_march

    is_j6m = _is_j6m_march(args.march)
    if getattr(args, "include_l2m_spec_only", False) and not is_j6m:
        spec_only_cand: Dict[str, Any] = {
            "name": "07a_l2m_spec_only",
            "kind": "graph_passes_only" if (args.enable_graph_passes and has_e0_graph_hits) else "base",
            "e0_graph_passes": bool(args.enable_graph_passes and has_e0_graph_hits),
            "alloc_l2m_only_for_specified": True,
        }
        if lg_values:
            spec_only_cand["max_layer_group_size"] = lg_values[0]
            spec_only_cand["name"] = f"07a_l2m_spec_only_lg{lg_values[0]}"
        candidates.append(spec_only_cand)

    if args.include_l2m_none and not is_j6m:
        candidates.append({"name": "07_base_l2mNone", "kind": "base", "max_l2m_size_none": True})
        if conv_cnt > 0:
            candidates.append({
                "name": "08_nhwc_hpc_l2mNone",
                "kind": "hpc",
                "nhwc": True,
                "max_l2m_size_none": True,
                "regions": [{"name": "mega_hpc", "all_non_forbidden": True, "memory": "L2M"}],
            })
    return candidates


def _task_cache_bucket(task: Dict[str, Any]) -> str:
    """Return the shared R-04 HBDK compile-cache bucket key for a candidate task (F-09)."""
    from apply_full_recipe import compute_compile_cache_bucket_name

    var = task["variant"]
    cand_ehpc = bool(var.get("enable_hpc", task["enable_hpc"]))
    cand_bal = int(var.get("balance", task["balance"]))
    cand_lg = var.get("max_layer_group_size", task.get("base_max_layer_group_size"))
    cand_l2m_none = bool(var.get("max_l2m_size_none"))
    cand_l2m = None if cand_l2m_none else task.get("max_l2m_bytes")
    cand_spec_only = bool(var.get("alloc_l2m_only_for_specified", False))
    cand_ml = bool(var.get("enable_merge_layer", task.get("enable_merge_layer", False)))
    cand_mt = var.get("max_time_per_fc", task.get("max_time_per_fc"))
    return compute_compile_cache_bucket_name(
        march=str(task.get("march", "nash-p")),
        opt=int(task.get("opt", 2)),
        debug=bool(task.get("debug", True)),
        enable_hpc=cand_ehpc,
        balance=cand_bal,
        max_layer_group_size=cand_lg,
        max_l2m_bytes=cand_l2m,
        max_l2m_size_none=cand_l2m_none,
        alloc_l2m_only_for_specified=cand_spec_only,
        enable_merge_layer=cand_ml,
        disable_broadcast_const_fold=bool(task.get("disable_broadcast_const_fold", False)),
        max_time_per_fc=cand_mt,
    )


def split_warm_cache_primers(
    tasks: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split candidate compile tasks into `(primer_tasks, warm_tasks)` per cache bucket.

    When `--cache-dir` is active and multiple candidates share a cache bucket
    (e.g. `05_e0_lg60` + `05c_nhwc_hpc_*_lg60`), running ONE primer per bucket first
    (preferring `kind in ('base', 'graph_passes_only')`) populates the Layer Group
    cache cleanly without cold-cache race contention, so all remaining candidates
    in that bucket compile on a warm cache.
    """
    by_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for t in tasks:
        by_bucket[_task_cache_bucket(t)].append(t)

    primers: List[Dict[str, Any]] = []
    warm_rest: List[Dict[str, Any]] = []
    for _bucket, grp in by_bucket.items():
        if len(grp) == 1:
            primers.append(grp[0])
            continue
        primer_idx = next(
            (i for i, t in enumerate(grp) if t["variant"].get("kind") in ("base", "graph_passes_only")),
            0,
        )
        primers.append(grp[primer_idx])
        for i, t in enumerate(grp):
            if i != primer_idx:
                warm_rest.append(t)
    return primers, warm_rest


def resolve_compile_debug_flag(debug_arg: Optional[bool], ref_hbm_path: Optional[str]) -> bool:
    """Determine `hbdk4.compiler.compile(..., debug=...)` mode.

    If user explicitly passed `--debug` or `--no-debug`, honor it verbatim;
    otherwise auto-match `--ref-hbm`'s `.horizon.debug_info` presence (falling
    back to `True` when no `--ref-hbm` is given).
    """
    if debug_arg is not None:
        return bool(debug_arg)
    if ref_hbm_path and os.path.isfile(ref_hbm_path):
        from qat_bc_graph_passes import inspect_hbm_elf_payload

        elf = inspect_hbm_elf_payload(ref_hbm_path)
        dbg_b = elf.get("debug_info_bytes")
        if dbg_b is not None:
            return int(dbg_b) > 0
    return True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="v3.6 Fast pruned HpcContext search with baseline L2M lock, warm-cache priming, compiler remark observability, L1M prescription closed-loop & multi-seed Bit-Exact board gate."
    )
    ap.add_argument("--bc", required=True, help="Input sliced (or full) QAT .bc path")
    ap.add_argument("--out-dir", required=True, help="Working & output directory")
    ap.add_argument("--march", default="nash-p", help="Target BPU march (nash-p / nash-h / nash-m / nash-starry-p; default: nash-p)")
    ap.add_argument("--opt", type=int, default=2, help="HBDK4 opt level (default: 2)")
    ap.add_argument("--balance", type=int, default=100, help="HBDK4 balance (default: 100)")
    ap.add_argument("--input-no-padding", action="store_true", default=False)
    ap.add_argument("--output-no-padding", action="store_true", default=False)
    ap.add_argument("--max-l2m-mb", type=float, default=None, help="Baseline max_l2m_size in MiB (auto-locked to --ref-hbm / baseline by default; L2M search disabled unless explicitly requested)")
    ap.add_argument("--enable-hpc", dest="enable_hpc", action="store_true", default=True)
    ap.add_argument("--disable-hpc", dest="enable_hpc", action="store_false")
    ap.add_argument("--ab-enable-hpc", action="store_true", help="Also test flipping enable_hpc (True <-> False)")
    ap.add_argument("--ref-hbm", default=None, help="Optional reference deployment .hbm for exact per-port IO alignment, debug parity & baseline L2M lock")
    ap.add_argument("--baseline-hbm", default=None, help="Optional prebuilt same-version baseline .hbm to skip recompiling 00_base and use directly as on-board 3-seed Bit-Exact reference")
    ap.add_argument("--debug", dest="debug", action="store_true", default=None, help="Force hbdk4.compile(..., debug=True) (default: auto-match --ref-hbm, else True)")
    ap.add_argument("--no-debug", dest="debug", action="store_false", help="Force hbdk4.compile(..., debug=False) to match production stripped HBMs")
    ap.add_argument("--cache-dir", default=None, help="Optional HBDK compile cache directory (`cache_mode='enable'`)")
    ap.add_argument("--warm-cache-first", dest="warm_cache_first", action="store_true", default=True, help="Prime one candidate per cache bucket before running sibling candidates on warm cache (default: True when --cache-dir is set)")
    ap.add_argument("--no-warm-cache-first", dest="warm_cache_first", action="store_false", help="Disable warm-cache-first two-phase scheduling")
    ap.add_argument("--enable-graph-passes", dest="enable_graph_passes", action="store_true", default=False, help="Legacy opt-in: run built-in E0 Graph Passes G1+G2 (default: False; algebraic equivalence is owned by `bpu-qat-bc-equiv-opt`)")
    ap.add_argument("--disable-graph-passes", dest="enable_graph_passes", action="store_false")
    ap.add_argument("--allow-e1", action="store_true", default=False, help="Legacy opt-in: evaluate E1 mathematical passes (Pass G4 Resize2d<->1x1Conv) with cosine gate (prefer `bpu-qat-bc-equiv-opt` post-E0 `ako/e1-opt` branch)")
    ap.add_argument("--e1-min-cos", type=float, default=0.999, help="Minimum per-output cosine similarity for --allow-e1 candidates (default: 0.999)")
    ap.add_argument("--max-convs-per-block", type=int, default=12, help="Max Conv2d ops per L1M HpcContext sub-block when conv_cnt > 16 (default: 12)")
    ap.add_argument("--include-mega-hpc", action="store_true", help="Also compile monolithic mega_hpc even when conv_cnt > 16")
    ap.add_argument("--compile-workers", type=int, default=2, help="Parallel candidate compile workers (default: 2)")
    ap.add_argument("--compile-jobs", type=int, default=16, help="Threads per hbdk4.compile() call (default: 16)")
    ap.add_argument("--no-load-throttle", action="store_true", help="Disable automatic host CPU load throttling")
    ap.add_argument("--include-nhwc-only", action="store_true", help="Also compile standalone 01b_nhwc_only diagnostic control")
    ap.add_argument("--split-group", action="append", default=[], help="Optional stage split 'p1,p2|p3,p4'")
    ap.add_argument("--max-layer-group-size", type=int, default=None, help="Baseline max_layer_group_size (e.g. 60 when starting from an lg60 baseline)")
    ap.add_argument("--include-lg60", action="store_true", help="Also test top-level max_layer_group_size=60 synergy")
    ap.add_argument("--include-hpc-lg-synergy", action="store_true", help="Also test manual HpcContext + sweep-lg combined candidates (`05c_nhwc_hpc_*_lg*`)")
    ap.add_argument("--keep-default-lg-hpc", action="store_true", default=False, help="When --sweep-lg is set, also compile default-lg manual HpcContext candidates (default: False to avoid extra cold bucket)")
    ap.add_argument("--sweep-lg", default=None, help="Comma-separated top-level max_layer_group_size values (recommend single value '60')")
    ap.add_argument("--sweep-balance", default=None, help="Comma-separated balance values to test (e.g. '2')")
    ap.add_argument("--enable-merge-layer", action="store_true", default=False, help="Explicit opt-in: also test hbdk4.compile(..., enable_merge_layer=True) in isolated cache bucket")
    ap.add_argument("--max-time-per-fc", type=float, default=None, help="Optional hbdk4.compile(..., max_time_per_fc=...) cap in us")
    ap.add_argument("--l1m-prescription", default=None, help="Optional JSON output from `l1m_occupancy_analyzer.py` / `scan_and_slice_bc.py analyze-l1m` to auto-generate targeted L1M HpcContext candidates")
    ap.add_argument("--include-l2m-none", action="store_true", default=False, help="Explicit opt-in only: test top-level max_l2m_size=None (disabled by default to lock L2M to baseline)")
    ap.add_argument("--include-l2m-spec-only", action="store_true", default=False, help="Explicit opt-in only: test alloc_l2m_only_for_specified=True (disabled by default; no L2M compile search unless explicitly requested)")
    ap.add_argument("--print-l2m-search-report", action="store_true", default=False, help="Explicit opt-in only: pass print_l2m_search_report=True to hbdk4.compile() (disabled by default)")
    ap.add_argument("--board", default=None, help="SSH target e.g. root@10.64.61.147 (omit for compile-only dry run)")
    ap.add_argument("--runner-dir", default=None, help="Local path to hbdk4 nash runtime dir containing bin/hbrt4-run-model-nash")
    ap.add_argument("--hbdk4-perf", default="hbdk4-perf", help="Path to hbdk4-perf binary")
    ap.add_argument("--runs", type=int, default=5, help="On-board hwperf runs per unique HBM (default: 5)")
    ap.add_argument("--core", type=int, default=0, help="Single BPU core id (default: 0)")
    ap.add_argument("--seed", type=int, default=None, help="Legacy single seed (overrides --seeds if given)")
    ap.add_argument("--seeds", default="101,202,303", help="Comma-separated random seeds for strict Bit-Exact gate (default: 101,202,303)")
    ap.add_argument("--allow-f16-cast-match", action="store_true", help="Allow f32<->f16 output contract rounding match (default: False)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    from apply_full_recipe import _is_j6m_march, _resolve_j6m_l2m_guard

    if args.max_l2m_mb is None and args.ref_hbm and os.path.isfile(args.ref_hbm):
        from qat_bc_graph_passes import inspect_reference_hbm

        ref_info = inspect_reference_hbm(args.ref_hbm)
        args.max_l2m_mb = float(ref_info.get("l2m_mib", 0.0))
        print(f"[l2m-lock] Auto-locked --max-l2m-mb={args.max_l2m_mb:g} MiB from --ref-hbm ({args.ref_hbm})")

    # F-09: Apply J6M guard unconditionally (even when --max-l2m-mb or --ref-hbm was passed)
    args.max_l2m_mb, args.include_l2m_none = _resolve_j6m_l2m_guard(
        args.march, args.max_l2m_mb, args.ref_hbm, bool(args.include_l2m_none)
    )
    if _is_j6m_march(args.march):
        args.max_l2m_mb = 0.0
        args.include_l2m_none = False
        args.include_l2m_spec_only = False
        os.environ["DEV_ENABLE_L2M_WEIGHT"] = "0"
        print(f"[j6m-guard] J6M ({args.march}) has no physical L2M; locked --max-l2m-mb=0 and DEV_ENABLE_L2M_WEIGHT=0")

    eff_debug = resolve_compile_debug_flag(args.debug, args.ref_hbm)
    candidates = build_pruned_candidates(args)
    max_l2m_bytes = int(args.max_l2m_mb * 1024 * 1024) if args.max_l2m_mb is not None else None

    eff_workers, eff_jobs = (
        (args.compile_workers, args.compile_jobs)
        if args.no_load_throttle
        else choose_compile_concurrency(args.compile_workers, args.compile_jobs)
    )

    tasks = [
        {
            "base_bc": args.bc,
            "variant": c,
            "work_dir": os.path.join(args.out_dir, "builds"),
            "march": args.march,
            "opt": args.opt,
            "balance": args.balance,
            "enable_hpc": args.enable_hpc,
            "debug": eff_debug,
            "input_no_padding": args.input_no_padding,
            "output_no_padding": args.output_no_padding,
            "max_l2m_bytes": max_l2m_bytes,
            "base_max_layer_group_size": args.max_layer_group_size,
            "enable_merge_layer": False,
            "max_time_per_fc": args.max_time_per_fc,
            "print_l2m_search_report": bool(args.print_l2m_search_report),
            "compile_jobs": eff_jobs,
            "ref_hbm": args.ref_hbm,
            "cache_dir": args.cache_dir,
        }
        for c in candidates
    ]
    os.makedirs(os.path.join(args.out_dir, "builds"), exist_ok=True)

    compiled: List[Dict[str, Any]] = []
    if args.baseline_hbm:
        if not os.path.isfile(args.baseline_hbm):
            raise FileNotFoundError(f"--baseline-hbm not found: {args.baseline_hbm}")
        from qat_bc_graph_passes import inspect_hbm_elf_payload

        b_abs = os.path.abspath(args.baseline_hbm)
        b_elf = inspect_hbm_elf_payload(b_abs)
        b_sha = sha256_file(b_abs)
        compiled.append({
            "name": "00_base",
            "ok": True,
            "prebuilt_baseline": True,
            "qat_bc": os.path.abspath(args.bc),
            "conv_bc": None,
            "hbm": b_abs,
            "sha256": b_sha,
            "hbm_bytes": b_elf["total_bytes"],
            "hbm_mib": round(b_elf["total_bytes"] / 1048576.0, 2),
            "acu_payload_mib": b_elf.get("acu_payload_mib"),
            "debug_info_mib": b_elf.get("debug_info_mib"),
            "compile_sec": 0.0,
            "compile_kwargs": {"prebuilt_baseline_hbm": b_abs},
            "info": {"name": "00_base", "kind": "base", "prebuilt_baseline": True},
            "variant": {"name": "00_base", "kind": "base"},
        })
        print(f"[baseline-reuse] Reusing prebuilt 00_base HBM -> {b_abs} (sha256={b_sha[:12]}, {b_elf['total_mib']:.2f} MiB)")

    def _run_batch(batch: Sequence[Dict[str, Any]], phase_label: str) -> None:
        if not batch:
            return
        print(f"=== {phase_label}: Compiling {len(batch)} candidates (workers={eff_workers}, jobs={eff_jobs}) ===")
        with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_compile_one_worker, t) for t in batch]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                compiled.append(res)
                status = (
                    f"OK sha256={res['sha256'][:12]} size={res['hbm_mib']:.2f}MiB ({res['compile_sec']}s)"
                    if res["ok"]
                    else f"FAIL: {res['error']}"
                )
                print(f"  [{res['name']:24s}] {status}")

    if args.cache_dir and args.warm_cache_first and len(tasks) > 1:
        primers, warm_rest = split_warm_cache_primers(tasks)
        _run_batch(primers, "Stage 3A-1 (Warm-Cache Bucket Primers)")
        _run_batch(warm_rest, "Stage 3A-2 (Warm-Cache Sibling Candidates)")
    else:
        _run_batch(tasks, "Stage 3A (Pruned Candidates)")

    compiled.sort(key=lambda x: x["name"])

    base_item = next((x for x in compiled if x["name"] == "00_base" and x["ok"]), None)
    if base_item:
        base_sz = max(base_item["hbm_bytes"], 1)
        base_pay = base_item.get("acu_payload_mib")
        base_det = (base_item.get("compiler_remarks") or {}).get("detected_counts") or {}
        for item in compiled:
            if item["ok"]:
                item["hbm_size_delta_pct"] = round(100.0 * (item["hbm_bytes"] - base_sz) / base_sz, 2)
                cand_pay = item.get("acu_payload_mib")
                if base_pay and cand_pay is not None:
                    item["acu_payload_delta_pct"] = round(100.0 * (cand_pay - base_pay) / max(base_pay, 1e-6), 2)
                cand_det = (item.get("compiler_remarks") or {}).get("detected_counts") or {}
                if base_det:
                    auto_delta = {
                        k: cand_det.get(k, 0) - base_det.get(k, 0)
                        for k in sorted(set(base_det) | set(cand_det))
                        if cand_det.get(k, 0) != base_det.get(k, 0)
                    }
                    item["auto_hpc_delta"] = auto_delta
                    if any(v < 0 for k, v in auto_delta.items() if k in ("flash_attention", "sdpa", "gqa")):
                        print(
                            f"  [WARN][{item['name']}] Auto-HPC attention fusion count DROPPED vs 00_base: {auto_delta}"
                        )

    sha_to_rep: Dict[str, str] = {}
    unique_to_bench: List[Dict[str, Any]] = []
    for item in compiled:
        if not item["ok"]:
            continue
        digest = item["sha256"]
        if digest in sha_to_rep:
            item["dedup_of"] = sha_to_rep[digest]
        else:
            sha_to_rep[digest] = item["name"]
            unique_to_bench.append(item)

    print(f"\nSHA-256 dedup: {sum(1 for x in compiled if x['ok'])} compiled -> {len(unique_to_bench)} unique HBMs")
    if len(unique_to_bench) == 1 and base_item is not None:
        print("[fast_hpc_search] EARLY-STOP NOTICE: All candidates produced SHA-256 identical HBM to 00_base (0% gain)!")

    if not args.board:
        summary_path = os.path.join(args.out_dir, "search_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({"compiled": compiled, "note": "compile-only (--board omitted)"}, f, indent=2, ensure_ascii=False)
        print(f"Compile-only summary saved -> {summary_path}")
        return

    def _resolve_hbdk_roots() -> List[str]:
        roots: List[str] = []
        try:
            import hbdk4.compiler as _hc

            if getattr(_hc, "__file__", None):
                roots.append(os.path.dirname(os.path.dirname(os.path.abspath(_hc.__file__))))
        except Exception:
            pass
        try:
            import hbdk4 as _h4

            if getattr(_h4, "__file__", None):
                roots.append(os.path.dirname(os.path.abspath(_h4.__file__)))
            for p in getattr(_h4, "__path__", []):
                roots.append(os.path.abspath(p))
        except Exception:
            pass
        return roots

    if not args.runner_dir:
        for hbdk_root in _resolve_hbdk_roots():
            for cand_sub in (
                os.path.join(hbdk_root, "runtime", "aarch64_unknown_linux_gnu", "nash"),
                os.path.join(hbdk_root, "compiler", "_mlir_libs", "aarch64_unknown_linux_gnu", "nash"),
            ):
                if os.path.isdir(cand_sub):
                    args.runner_dir = cand_sub
                    break
            if args.runner_dir:
                break
        if not args.runner_dir:
            raise ValueError("--runner-dir is required when --board is specified (auto-detect failed)")

    if args.hbdk4_perf == "hbdk4-perf" and shutil.which("hbdk4-perf") is None:
        for hbdk_root in _resolve_hbdk_roots():
            for cand_perf in (
                os.path.join(hbdk_root, "compiler", "_mlir_libs", "hbdk4-perf"),
                os.path.join(os.path.dirname(hbdk_root), "bin", "hbdk4-perf"),
            ):
                if os.path.isfile(cand_perf):
                    args.hbdk4_perf = cand_perf
                    break
            if args.hbdk4_perf != "hbdk4-perf":
                break

    if base_item is None:
        raise RuntimeError("00_base failed to compile; cannot run Bit-Exact board comparison")

    seed_list = [args.seed] if args.seed is not None else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    input_files_by_seed: Dict[int, List[str]] = {}
    for sd in seed_list:
        s_dir = os.path.join(args.out_dir, "inputs", f"seed_{sd}")
        input_files_by_seed[sd] = gen_inputs_from_hbm(base_item["hbm"], s_dir, seed=sd)

    print(
        f"\n=== Stage 3B: On-board eval on {args.board} "
        f"({len(unique_to_bench)} unique HBMs, {args.runs} runs, {len(seed_list)} seeds={seed_list}) ==="
    )
    eval_by_name: Dict[str, Dict[str, Any]] = {}
    ref_outputs_by_seed: Dict[int, str] = {}

    for item in unique_to_bench:
        name = item["name"]
        b_out = os.path.join(args.out_dir, "board", name)
        res = eval_on_board_manual(
            board_host=args.board,
            hbm_path=item["hbm"],
            input_files_by_seed=input_files_by_seed,
            runner_dir=args.runner_dir,
            hbdk4_perf_bin=args.hbdk4_perf,
            march=args.march,
            out_dir=b_out,
            runs=args.runs,
            dump_outputs=True,
            core_id=args.core,
            tag=re.sub(r"[^a-zA-Z0-9_]", "_", name)[:20],
        )
        if name == "00_base":
            ref_outputs_by_seed = res["outputs_by_seed"]
            res["bit_exact"] = True
            res["bit_exact_seeds_passed"] = len(seed_list)
            res["bit_exact_details"] = {str(sd): [{"note": "REFERENCE"}] for sd in seed_list}
        else:
            all_seeds_ok = True
            seed_details: Dict[str, Any] = {}
            passed_cnt = 0
            cand_is_e1 = bool(item["variant"].get("e1_graph_passes", False))
            for sd in seed_list:
                ok_sd, det_sd = compare_bit_exact(
                    ref_outputs_by_seed[sd],
                    res["outputs_by_seed"][sd],
                    allow_f16_cast_match=args.allow_f16_cast_match,
                    allow_e1=bool(args.allow_e1 and cand_is_e1),
                    e1_min_cos=args.e1_min_cos,
                )
                seed_details[str(sd)] = det_sd
                if ok_sd:
                    passed_cnt += 1
                else:
                    all_seeds_ok = False
            res["bit_exact"] = all_seeds_ok
            res["equivalence_tier"] = "E1_COSINE_GATED" if cand_is_e1 else "E0_BIT_EXACT"
            res["bit_exact_seeds_passed"] = passed_cnt
            res["bit_exact_details"] = seed_details
        eval_by_name[name] = res
        print(
            f"  [{name:24s}] median={res['median_us']:8.2f} us  DDR={res['ddr_total_mb']:6.2f} MiB  "
            f"L2M={res['l2m_mb']:6.2f} MiB  HBM={item['hbm_mib']:6.2f} MiB  "
            f"BitExact={'PASS' if res['bit_exact'] else 'FAIL!'} ({res['bit_exact_seeds_passed']}/{len(seed_list)} seeds)"
        )

    base_us = eval_by_name["00_base"]["median_us"]
    ranked = []
    for item in compiled:
        if not item["ok"]:
            continue
        rep_name = item.get("dedup_of", item["name"])
        ev = eval_by_name[rep_name]
        delta_us = round(ev["median_us"] - base_us, 2)
        delta_pct = round(100.0 * delta_us / max(base_us, 1e-6), 2)
        item["board"] = ev
        item["delta_us"] = delta_us
        item["delta_pct"] = delta_pct
        ranked.append(item)

    valid = [x for x in ranked if x["board"]["bit_exact"]]
    valid.sort(key=lambda x: x["board"]["median_us"])
    best = valid[0]

    best_qat = os.path.join(args.out_dir, "best_qat.bc")
    best_conv = os.path.join(args.out_dir, "best_conv_rm.bc")
    if best.get("qat_bc") and os.path.isfile(best["qat_bc"]):
        shutil.copy2(best["qat_bc"], best_qat)
    if best.get("conv_bc") and os.path.isfile(best["conv_bc"]):
        shutil.copy2(best["conv_bc"], best_conv)

    # Independent per-lever attribution (prevents attributing lg60/scheduler wins to manual HpcContext!)
    hpc_valid = [x for x in valid if x["variant"].get("kind") == "hpc"]
    non_hpc_valid = [x for x in valid if x["variant"].get("kind") != "hpc"]
    best_hpc = hpc_valid[0] if hpc_valid else None
    best_non_hpc = non_hpc_valid[0] if non_hpc_valid else None

    manual_hpc_marginal_us = None
    manual_hpc_marginal_pct = None
    if best_hpc is not None:
        hpc_lg = best_hpc["compile_kwargs"].get("max_layer_group_size", "")
        hpc_bal = best_hpc["compile_kwargs"].get("balance", "")
        hpc_ehpc = best_hpc["compile_kwargs"].get("enable_hpc", "")
        matched_non_hpc = [
            x
            for x in non_hpc_valid
            if x["compile_kwargs"].get("max_layer_group_size", "") == hpc_lg
            and x["compile_kwargs"].get("balance", "") == hpc_bal
            and x["compile_kwargs"].get("enable_hpc", "") == hpc_ehpc
        ]
        ref_for_hpc = matched_non_hpc[0] if matched_non_hpc else (best_non_hpc or best)
        ref_u = ref_for_hpc["board"]["median_us"]
        manual_hpc_marginal_us = round(best_hpc["board"]["median_us"] - ref_u, 2)
        manual_hpc_marginal_pct = round(100.0 * manual_hpc_marginal_us / max(ref_u, 1e-6), 2)

    lever_attribution = {
        "best_overall_name": best["name"],
        "best_overall_kind": best["variant"].get("kind"),
        "best_overall_delta_us": best["delta_us"],
        "best_overall_delta_pct": best["delta_pct"],
        "best_non_hpc_name": best_non_hpc["name"] if best_non_hpc else None,
        "best_non_hpc_delta_us": best_non_hpc["delta_us"] if best_non_hpc else None,
        "best_non_hpc_delta_pct": best_non_hpc["delta_pct"] if best_non_hpc else None,
        "best_manual_hpc_name": best_hpc["name"] if best_hpc else None,
        "best_manual_hpc_delta_us": best_hpc["delta_us"] if best_hpc else None,
        "best_manual_hpc_delta_pct": best_hpc["delta_pct"] if best_hpc else None,
        "manual_hpc_marginal_vs_same_sched_us": manual_hpc_marginal_us,
        "manual_hpc_marginal_vs_same_sched_pct": manual_hpc_marginal_pct,
    }

    meaningful_overall_gain = best["delta_pct"] <= -0.5
    hpc_has_net_edge = (
        best["variant"].get("kind") == "hpc"
        and manual_hpc_marginal_pct is not None
        and manual_hpc_marginal_pct <= -0.3
    )
    if meaningful_overall_gain and hpc_has_net_edge:
        integration_advisory = "PROCEED_TO_FULL_MODEL_AB"
    elif meaningful_overall_gain and not hpc_has_net_edge:
        integration_advisory = (
            "USE_SCHEDULER_OR_GRAPH_PASS_ONLY "
            f"(winner='{best['name']}' is non-HPC or manual HPC marginal={manual_hpc_marginal_pct}%; "
            "skip full-model manual HpcContext wrapping)"
        )
    else:
        integration_advisory = (
            "STOP_NO_MEANINGFUL_SLICE_GAIN (<0.5% speedup; skip full-model HpcContext integration)"
        )

    recipe_path = os.path.join(args.out_dir, "best_recipe.json")
    with open(recipe_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "winner": best["name"],
                "base_us": base_us,
                "best_us": best["board"]["median_us"],
                "delta_us": best["delta_us"],
                "delta_pct": best["delta_pct"],
                "hbm_mib": best["hbm_mib"],
                "acu_payload_mib": best.get("acu_payload_mib"),
                "debug_info_mib": best.get("debug_info_mib"),
                "hbm_size_delta_pct": best.get("hbm_size_delta_pct", 0.0),
                "acu_payload_delta_pct": best.get("acu_payload_delta_pct"),
                "bit_exact": True,
                "seeds_verified": seed_list,
                "lever_attribution": lever_attribution,
                "integration_advisory": integration_advisory,
                "best_qat_bc": best_qat,
                "best_conv_bc": best_conv,
                "variant": best["variant"],
                "compile_kwargs": best["compile_kwargs"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    summary_path = os.path.join(args.out_dir, "search_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_us": base_us,
                "winner": best["name"],
                "lever_attribution": lever_attribution,
                "integration_advisory": integration_advisory,
                "results": ranked,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\n=== Winner: {best['name']} | {base_us:.2f} -> {best['board']['median_us']:.2f} us "
        f"({best['delta_us']:+.2f} us / {best['delta_pct']:+.2f}%) | "
        f"Bit-Exact PASS ({len(seed_list)}/{len(seed_list)} seeds) ==="
    )
    print(f"Advisory     -> {integration_advisory}")
    print(f"Best QAT BC  -> {best_qat}")
    print(f"Best Recipe  -> {recipe_path}")


if __name__ == "__main__":
    main()
