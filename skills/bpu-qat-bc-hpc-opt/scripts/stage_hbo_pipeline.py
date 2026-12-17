#!/usr/bin/env python3
"""
stage_hbo_pipeline.py — v3.2.2 Full-Graph Topological Min-Cut Stage Partitioning,
Heterogeneous `.hbo` Compilation, `hbdk-lld` (`link`) Multi-Graph `.hbm` Packing,
and Single-Core Serial Board Benchmark + 3-Seed Bit-Exact Verification.

Changelog (v3.2 -> v3.2.2):
  - v3.2.1 Fix: Resolve `abs_out_hbm`, `abs_manifest`, `abs_ref_hbm`, and per-stage `bc_path`
    to absolute paths BEFORE `os.chdir(scratch_dir / scratch_link)` so relative `--out-hbm`
    paths (e.g. `hbm/v32_staged.hbm`) never resolve inside `/tmp/hbdk_lld_*` and crash `hbdk-lld`.
  - v3.2.2 Hardening:
      (a) Add `--no-input-no-padding` / `--no-output-no-padding` flags on `compile-link` so
          padded reference models preserve boundary tensor padding contracts;
      (b) Enforce a pre-compile per-stage `0-CPU hbtl` gate (`statistics(mod, expand_fusion=False)`)
          before launching multi-minute `b30-opt` (override only via `--allow-cpu-ops`), preventing
          pathological 1s+ CPU fallback stages;
      (c) Clarify multi-graph container semantics and per-stage pure BPU `hwperf` accounting.

Architectural Facts Verified on HBDK 4.14.4 (`nash-p` / J6P):
  1. `hbdk4.compiler.compile(m, "stage_i.hbo", ..., max_layer_group_size=lg_i)`
     compiles each stage with its own independent `max_layer_group_size`, `balance`,
     `enable_hpc`, and `max_l2m_size`;
  2. `hbdk4.compiler.link([hbo_0, ..., hbo_{K-1}], "packed.hbm")` invokes `hbdk-lld`
     to pack `K` independent entry graphs (`['stage_0', ..., 'stage_{K-1}']`) into a
     single `.hbm` container. It does NOT perform cross-`.hbo` `func.call` symbol
     relocation or stitch arbitrary partial `slice` subgraphs back into a monolithic
     whole-model graph;
  3. Therefore, solving the fixed global `lg` limitation via `.hbo` + `link` requires
     **Full-Graph Lossless Topological Stage Partitioning** (`stage_0 -> ... -> stage_{K-1}`
     covering 100% of compute ops and 100% of original model inputs/outputs), paired with
     a wiring manifest (`wiring_manifest.json`) so single-core (`core 0`) serial execution
     routes raw inputs and inter-stage DDR tensors across stages with 0-byte drift while
     time-multiplexing the core's `8 MiB` L1M and locked deployment L2M fallback quota.

Subcommands:
  - `find-cuts`: Scan a QAT or converted `.bc` for narrow-waist (min-cut) topological
    cut points with zero `qnt.const_fake_quant -> compute` breakage (`fq_to_compute == 0`),
    distinguishing true inter-stage activations from already-done model outputs;
  - `partition`: Losslessly partition a full-graph QAT or converted `.bc` at specified
    cut indices into `stage_0.bc .. stage_{K-1}.bc` + `wiring_manifest.json` (optional
    `--verify-sim` runs 0-byte Bit-Exact serial simulator check against the full `.bc`);
  - `compile-link`: Compile each stage `.bc` to `.hbo` with per-stage heterogeneous
    `max_layer_group_size` / `balance` / `enable_hpc` (strictly locking `max_l2m_size`
    to `--ref-hbm` or `--max-l2m-mb`) and link all `.hbo`s into a single `.hbm`;
  - `bench-staged`: Benchmark a linked multi-stage `.hbm` serially on a single BPU core
    (`core 0`) via manual SSH+SCP (`RemoteBPU` strictly forbidden), verifying 3-Seed
    (`101,202,303`) 0-byte Bit-Exact parity on all final model outputs against a
    single-graph reference `.hbm` and summing per-stage `5x hwperf` median latencies
    and DDR/L2M traffic.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import statistics as pystats
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

MIB = 1024 * 1024
CONST_OP_NAMES = frozenset({"hbir.constant", "hbdk.constant"})
QUANT_OP_NAMES = frozenset({"qnt.const_fake_quant", "qnt.quantize", "qnt.barrier"})
COMPUTE_SINK_OPS = frozenset({
    "hbir.conv",
    "hbir.conv2d",
    "hbir.convtranspose",
    "hbir.matmul",
    "hbir.linear",
    "b30.conv2d",
})


def _tensor_effective_bytes(val: Any) -> Tuple[int, int, str]:
    """Return `(effective_bytes, raw_bytes, effective_dtype_tag)` for an MLIR tensor Value."""
    from hbdk4.compiler._mlir_libs._mlir.ir import IntegerAttr, Operation, RankedTensorType

    ty = val.type
    if not isinstance(ty, RankedTensorType):
        return 0, 0, str(ty)
    numel = 1
    for d in ty.shape:
        if d > 0:
            numel *= int(d)
    et_s = str(ty.element_type).lower()
    if "f32" in et_s or "i32" in et_s:
        raw_bpe = 4
    elif "f16" in et_s or "bf16" in et_s or "i16" in et_s:
        raw_bpe = 2
    elif "i64" in et_s or "f64" in et_s:
        raw_bpe = 8
    else:
        raw_bpe = 1
    raw_bytes = numel * raw_bpe

    ow = val.owner
    if isinstance(ow, Operation) and ow.name == "qnt.const_fake_quant":
        bits = IntegerAttr(ow.attributes["bits"]).value if "bits" in ow.attributes else 8
        eff_bpe = max(1, int(bits) // 8)
        return numel * eff_bpe, raw_bytes, f"si{bits}(fq)"
    return raw_bytes, raw_bytes, et_s


def _collect_op_external_inputs(op: Any, top_set: Set[Any], top_block: Any) -> List[Any]:
    """Recursively collect all top-block Values consumed by `op` or nested at any depth inside `op.regions`."""
    used: List[Any] = []

    def _walk(cur: Any) -> None:
        for v in cur.operands:
            if v.owner in top_set or v.owner == top_block:
                used.append(v)
        for reg in cur.regions:
            for blk in reg.blocks:
                for sub in blk.operations:
                    _walk(sub)

    _walk(op)
    return used


def _top_owner_of_use(use_owner: Any, top_set: Set[Any]) -> Optional[Any]:
    cur = use_owner
    while cur is not None and cur not in top_set:
        cur = getattr(cur, "parent", None)
    return cur


def _is_pure_const_op(op: Any, top_set: Set[Any], top_block: Any, memo: Dict[Any, bool]) -> bool:
    if op in memo:
        return memo[op]
    if op.name in CONST_OP_NAMES:
        memo[op] = True
        return True
    if op.name in ("qnt.const_fake_quant", "hbir.transpose", "hbir.cast_type", "hbir.reshape", "hbdk.transpose", "hbdk.reshape"):
        ext_vals = _collect_op_external_inputs(op, top_set, top_block)
        if not ext_vals:
            memo[op] = False
            return False
        ok = True
        for v in ext_vals:
            if v.owner == top_block or v.owner not in top_set:
                ok = False
                break
            if not _is_pure_const_op(v.owner, top_set, top_block, memo):
                ok = False
                break
        memo[op] = ok
        return ok
    memo[op] = False
    return False


def scan_narrow_waist_cuts(
    bc_path: str,
    min_stage_ops: int = 120,
    window_ops: int = 400,
    top_k: int = 15,
) -> Dict[str, Any]:
    """Scan a QAT or converted `.bc` for narrow-waist topological cut points."""
    from hbdk4.compiler import load
    from qat_bc_graph_passes import parse_track_source_info

    mod = load(bc_path)
    fn = mod.functions[0]
    top_block = fn.op.regions[0].blocks[0]
    ops = list(top_block.operations)
    top_set = set(ops)
    ret_op = ops[-1]
    n_non_ret = len(ops) - 1
    if n_non_ret < max(4, min_stage_ops * 2):
        min_stage_ops = max(1, n_non_ret // 4)
        window_ops = max(4, n_non_ret // 4)

    pos_of = {op: idx for idx, op in enumerate(ops)}
    const_memo: Dict[Any, bool] = {}
    is_const = [_is_pure_const_op(o, top_set, top_block, const_memo) for o in ops]
    non_const_prefix = [0] * (n_non_ret + 1)
    for idx in range(n_non_ret):
        non_const_prefix[idx + 1] = non_const_prefix[idx] + (0 if is_const[idx] else 1)
    total_non_const = non_const_prefix[n_non_ret]
    min_non_const_per_stage = max(1, min(min_stage_ops, total_non_const // 2))

    # Precompute producer index, last non-return consumer index, whether used by func.return,
    # and whether cutting between producer and consumer severs `fq -> compute`
    val_spans: List[Tuple[int, int, bool, int, int, bool, str]] = []
    for idx, op in enumerate(ops[:-1]):
        if is_const[idx]:
            continue
        for r in op.results:
            max_non_ret_u = -1
            used_by_ret = False
            fq_to_compute_max_u = -1
            for u in r.uses:
                top_u = _top_owner_of_use(u.owner, top_set)
                if top_u is None:
                    continue
                if top_u == ret_op:
                    used_by_ret = True
                else:
                    u_idx = pos_of[top_u]
                    max_non_ret_u = max(max_non_ret_u, u_idx)
                    if op.name in QUANT_OP_NAMES and top_u.name in COMPUTE_SINK_OPS:
                        fq_to_compute_max_u = max(fq_to_compute_max_u, u_idx)
            eff_b, raw_b, dt_tag = _tensor_effective_bytes(r)
            val_spans.append((idx, max_non_ret_u, used_by_ret, eff_b, raw_b, fq_to_compute_max_u, dt_tag))

    mod_names = [parse_track_source_info(o)["mod"] for o in ops]
    candidates: List[Dict[str, Any]] = []

    lo_cut = max(1, min_stage_ops)
    hi_cut = max(lo_cut + 1, n_non_ret - min_stage_ops + 1)

    for cut in range(lo_cut, hi_cut):
        if is_const[cut]:
            continue
        left_non_const = non_const_prefix[cut]
        right_non_const = total_non_const - left_non_const
        if left_non_const < min_non_const_per_stage or right_non_const < min_non_const_per_stage:
            continue
        inter_cnt = 0
        inter_eff_b = 0
        inter_raw_b = 0
        done_out_cnt = 0
        done_out_eff_b = 0
        fq_break_cnt = 0

        for p_idx, max_u, is_ret, eff_b, raw_b, fq_u, _ in val_spans:
            if p_idx >= cut:
                continue
            if max_u >= cut:
                inter_cnt += 1
                inter_eff_b += eff_b
                inter_raw_b += raw_b
                if fq_u >= cut:
                    fq_break_cnt += 1
            elif is_ret:
                done_out_cnt += 1
                done_out_eff_b += eff_b

        if fq_break_cnt > 0:
            continue

        left_mod = next((mod_names[k] for k in range(cut - 1, -1, -1) if mod_names[k]), "")
        right_mod = next((mod_names[k] for k in range(cut, n_non_ret) if mod_names[k]), "")
        mod_boundary = (".".join(left_mod.split(".")[:3]) != ".".join(right_mod.split(".")[:3]))

        candidates.append({
            "cut_op_idx": cut,
            "left_mod": left_mod,
            "right_mod": right_mod,
            "is_module_boundary": mod_boundary,
            "inter_stage_tensor_count": inter_cnt,
            "inter_stage_eff_mib": round(inter_eff_b / float(MIB), 3),
            "inter_stage_raw_mib": round(inter_raw_b / float(MIB), 3),
            "done_model_output_count": done_out_cnt,
            "done_model_output_mib": round(done_out_eff_b / float(MIB), 3),
            "fq_to_compute_breaks": fq_break_cnt,
        })

    # Deduplicate by picking best cut per window + top module-boundary minima
    by_window: Dict[int, Dict[str, Any]] = {}
    for c in candidates:
        w = c["cut_op_idx"] // max(1, window_ops)
        cur = by_window.get(w)
        key_c = (c["inter_stage_eff_mib"], 0 if c["is_module_boundary"] else 1, c["inter_stage_tensor_count"])
        if cur is None:
            by_window[w] = c
        else:
            key_cur = (cur["inter_stage_eff_mib"], 0 if cur["is_module_boundary"] else 1, cur["inter_stage_tensor_count"])
            if key_c < key_cur:
                by_window[w] = c

    ranked = sorted(
        by_window.values(),
        key=lambda x: (x["inter_stage_eff_mib"], 0 if x["is_module_boundary"] else 1, x["inter_stage_tensor_count"]),
    )[:top_k]

    return {
        "bc_path": bc_path,
        "total_ops": len(ops),
        "non_return_ops": n_non_ret,
        "safe_cut_candidates_evaluated": len(candidates),
        "top_narrow_waist_cuts": ranked,
    }


def partition_full_bc_into_stages(
    bc_path: str,
    cut_indices: Sequence[int],
    out_dir: str,
    stage_prefix: str = "stage",
    verify_sim: bool = False,
    sim_seed: int = 101,
) -> Dict[str, Any]:
    """Losslessly partition a full QAT or converted `.bc` into `K` sequential stage `.bc` files
    plus a `wiring_manifest.json` describing exact external input/output and inter-stage routing.
    """
    from hbdk4.compiler import ir, load, save
    from hbdk4.compiler.overlay import Module as OverlayModule

    bc_path = os.path.abspath(bc_path)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    mod = load(bc_path)
    fn = mod.functions[0]
    top_block = fn.op.regions[0].blocks[0]
    ops = list(top_block.operations)
    top_set = set(ops)
    ret_op = ops[-1]
    n_non_ret = len(ops) - 1

    cuts = sorted(set(int(c) for c in cut_indices))
    for c in cuts:
        if c <= 0 or c >= n_non_ret:
            raise ValueError(f"Invalid cut index {c} for non_return_ops={n_non_ret}")

    boundaries = [0] + cuts + [n_non_ret]
    const_memo: Dict[Any, bool] = {}
    is_const_op = {o: _is_pure_const_op(o, top_set, top_block, const_memo) for o in ops[:-1]}

    # Map original block arguments & return operands to named ports
    orig_in_ports = []
    arg_to_model_in: Dict[Any, str] = {}
    for idx, inp in enumerate(fn.flatten_inputs):
        arg_val = top_block.arguments[idx]
        arg_to_model_in[arg_val] = inp.name
        orig_in_ports.append({
            "idx": idx,
            "name": inp.name,
            "dtype": str(np.dtype(inp.type.np_dtype)),
            "shape": [int(d) for d in inp.type.shape],
        })

    orig_out_ports = []
    val_to_model_outs: Dict[Any, List[str]] = {}
    for idx, outp in enumerate(fn.flatten_outputs):
        rval = ret_op.operands[idx]
        val_to_model_outs.setdefault(rval, []).append(outp.name)
        orig_out_ports.append({
            "idx": idx,
            "name": outp.name,
            "dtype": str(np.dtype(outp.type.np_dtype)),
            "shape": [int(d) for d in outp.type.shape],
        })

    # Pre-assign every non-const op to exactly one stage so no compute op is duplicated or dropped
    stage_core_sets: List[Set[Any]] = []
    for k in range(len(boundaries) - 1):
        b0, e0 = boundaries[k], boundaries[k + 1]
        core = {ops[i] for i in range(b0, e0) if not is_const_op[ops[i]]}
        if not core:
            raise ValueError(f"Stage {k} [{b0}, {e0}) contains 0 non-constant compute ops")
        stage_core_sets.append(core)

    def _rewrite_cloned_operands(cloned_op: Any, vmap: Dict[Any, Any]) -> None:
        for i_op, opnd in enumerate(list(cloned_op.operands)):
            if opnd in vmap:
                cloned_op.operands[i_op] = vmap[opnd]
        for reg in cloned_op.regions:
            for blk in reg.blocks:
                for sub in blk.operations:
                    _rewrite_cloned_operands(sub, vmap)

    # Track where each intermediate Value is produced: `(stage_idx, out_port_name)`
    produced_wire: Dict[Any, str] = {arg_v: f"model_in:{p_name}" for arg_v, p_name in arg_to_model_in.items()}
    emitted_model_outputs: Dict[str, str] = {}
    stage_manifests: List[Dict[str, Any]] = []
    stage_modules: List[Any] = []

    for si in range(len(stage_core_sets)):
        core_set = stage_core_sets[si]
        later_core_union: Set[Any] = set()
        for sj in range(si + 1, len(stage_core_sets)):
            later_core_union.update(stage_core_sets[sj])

        sel = set(core_set)
        # Pull pure constant producer trees needed by this stage
        changed = True
        while changed:
            changed = False
            for o in list(sel):
                for v in _collect_op_external_inputs(o, top_set, top_block):
                    ow = v.owner
                    if ow in top_set and ow not in sel and is_const_op.get(ow, False):
                        sel.add(ow)
                        changed = True

        ordered = [o for o in ops[:-1] if o in sel]

        live_ins: List[Any] = []
        seen_in: Set[Any] = set()
        for o in ordered:
            for v in _collect_op_external_inputs(o, top_set, top_block):
                if v.owner in sel:
                    continue
                if v not in seen_in:
                    seen_in.add(v)
                    live_ins.append(v)

        live_outs: List[Any] = []
        seen_out: Set[Any] = set()
        for o in ordered:
            if o not in core_set:
                continue
            for r in o.results:
                need_later = False
                need_ret = r in val_to_model_outs
                for u in r.uses:
                    top_u = _top_owner_of_use(u.owner, top_set)
                    if top_u in later_core_union:
                        need_later = True
                        break
                if (need_later or need_ret) and r not in seen_out:
                    seen_out.add(r)
                    live_outs.append(r)

        # Handle pass-through model outputs that originated strictly from model inputs (if last stage)
        if si == len(stage_core_sets) - 1:
            for out_meta in orig_out_ports:
                rval = ret_op.operands[out_meta["idx"]]
                if out_meta["name"] not in emitted_model_outputs and rval not in seen_out:
                    if rval not in seen_in and rval.owner not in sel:
                        seen_in.add(rval)
                        live_ins.append(rval)
                    seen_out.add(rval)
                    live_outs.append(rval)

        stage_name = f"{stage_prefix}_{si}"
        ctx = mod.module.context
        with ctx, ir.Location.unknown():
            nm = ir.Module.create()
            for na in mod.module.operation.attributes:
                if na.name not in ("hbdk.func_internal_desc", "hbdk.func_desc", "hbdk.func_tree_info"):
                    nm.operation.attributes[na.name] = na.attr
            in_tys = [v.type for v in live_ins]
            out_tys = [v.type for v in live_outs]
            fty = ir.FunctionType.get(in_tys, out_tys)
            with ir.InsertionPoint(nm.body):
                nfn = ir.Operation.create(
                    "func.func",
                    attributes={
                        "sym_name": ir.StringAttr.get(stage_name),
                        "function_type": ir.TypeAttr.get(fty),
                    },
                    regions=1,
                )
                ent = ir.Block.create_at_start(nfn.regions[0], in_tys)
                vmap: Dict[Any, Any] = {orig: arg for orig, arg in zip(live_ins, ent.arguments)}
                with ir.InsertionPoint(ent):
                    for o in ordered:
                        cl = o.clone()
                        _rewrite_cloned_operands(cl, vmap)
                        for old_r, new_r in zip(o.results, cl.results):
                            vmap[old_r] = new_r
                    ir.Operation.create("func.return", operands=[vmap[v] for v in live_outs])

        nm.operation.verify()
        om = OverlayModule(nm)

        in_bindings: List[Dict[str, Any]] = []
        for k, (v, arg_p) in enumerate(zip(live_ins, om.functions[0].flatten_inputs)):
            pname = f"s{si}_in_{k}"
            arg_p.name = pname
            if v not in produced_wire:
                raise RuntimeError(f"Stage {si} input #{k} ({v.type}) has no upstream wire producer")
            in_bindings.append({
                "port_idx": k,
                "port_name": pname,
                "source": produced_wire[v],
                "dtype": str(np.dtype(arg_p.type.np_dtype)),
                "shape": [int(d) for d in arg_p.type.shape],
            })

        out_bindings: List[Dict[str, Any]] = []
        inter_stage_mib = 0.0
        for k, (v, out_p) in enumerate(zip(live_outs, om.functions[0].flatten_outputs)):
            pname = f"s{si}_out_{k}"
            out_p.name = pname
            wire_id = f"wire:{stage_name}:{pname}"
            produced_wire[v] = wire_id
            m_outs = [mname for mname in val_to_model_outs.get(v, []) if mname not in emitted_model_outputs]
            for mname in m_outs:
                emitted_model_outputs[mname] = wire_id
            nbytes = int(np.prod(out_p.type.shape)) * np.dtype(out_p.type.np_dtype).itemsize
            is_inter = any(
                _top_owner_of_use(u.owner, top_set) in later_core_union for u in v.uses
            )
            if is_inter:
                inter_stage_mib += nbytes / float(MIB)
            out_bindings.append({
                "port_idx": k,
                "port_name": pname,
                "wire_id": wire_id,
                "feeds_later_stage": is_inter,
                "final_model_outputs": m_outs,
                "dtype": str(np.dtype(out_p.type.np_dtype)),
                "shape": [int(d) for d in out_p.type.shape],
                "bytes": nbytes,
            })

        bc_out_path = os.path.join(out_dir, f"{stage_name}.bc")
        save(om, bc_out_path)
        stage_modules.append(om)
        stage_manifests.append({
            "stage_idx": si,
            "stage_name": stage_name,
            "bc_path": bc_out_path,
            "op_range": [boundaries[si], boundaries[si + 1]],
            "compute_op_count": len(core_set),
            "cloned_total_op_count": len(ordered),
            "inter_stage_out_mib": round(inter_stage_mib, 3),
            "inputs": in_bindings,
            "outputs": out_bindings,
        })

    missing_outs = [p["name"] for p in orig_out_ports if p["name"] not in emitted_model_outputs]
    if missing_outs:
        raise RuntimeError(f"Partitioning missed final model outputs: {missing_outs}")

    sim_report: Optional[Dict[str, Any]] = None
    if verify_sim:
        rng = np.random.default_rng(sim_seed)
        model_in_arrays: Dict[str, np.ndarray] = {}
        for p in orig_in_ports:
            dt = np.dtype(p["dtype"])
            sh = tuple(p["shape"])
            if dt.kind == "f":
                model_in_arrays[p["name"]] = rng.uniform(-1.0, 1.0, size=sh).astype(dt)
            else:
                info = np.iinfo(dt)
                model_in_arrays[p["name"]] = rng.integers(info.min, info.max, size=sh, endpoint=True, dtype=dt)

        ref_out = fn.feed(model_in_arrays)
        wire_store: Dict[str, np.ndarray] = {f"model_in:{k}": v for k, v in model_in_arrays.items()}
        for sm, s_mod in zip(stage_manifests, stage_modules):
            s_fn = s_mod.functions[0]
            s_feeds = {ib["port_name"]: wire_store[ib["source"]] for ib in sm["inputs"]}
            s_res = s_fn.feed(s_feeds)
            for ob in sm["outputs"]:
                wire_store[ob["wire_id"]] = s_res[ob["port_name"]]

        port_diffs: Dict[str, int] = {}
        for p in orig_out_ports:
            oname = p["name"]
            w_arr = wire_store[emitted_model_outputs[oname]]
            r_arr = ref_out[oname]
            diff = int(np.count_nonzero(r_arr.view(np.uint8) != w_arr.view(np.uint8)))
            port_diffs[oname] = diff
            if diff != 0:
                raise RuntimeError(f"Simulator Bit-Exact check FAILED on output {oname}: diff_bytes={diff}")
        sim_report = {"seed": sim_seed, "passed": True, "port_diff_bytes": port_diffs}

    manifest = {
        "schema_version": "3.2",
        "source_bc": bc_path,
        "cut_indices": cuts,
        "stage_count": len(stage_manifests),
        "model_inputs": orig_in_ports,
        "model_outputs": orig_out_ports,
        "final_output_wires": emitted_model_outputs,
        "stages": stage_manifests,
        "simulator_verification": sim_report,
    }
    manifest_path = os.path.join(out_dir, "wiring_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def compile_and_link_stages(
    manifest_path: str,
    out_hbm_path: str,
    march: str = "nash-p",
    stage_lgs: Optional[Sequence[Optional[int]]] = None,
    stage_balances: Optional[Sequence[int]] = None,
    stage_enable_hpc: Optional[Sequence[bool]] = None,
    ref_hbm_path: Optional[str] = None,
    max_l2m_mb: Optional[float] = None,
    opt: int = 2,
    jobs: int = 16,
    debug: bool = True,
    input_no_padding: bool = True,
    output_no_padding: bool = True,
    enable_opt_info_dump: bool = True,
    allow_cpu_ops: bool = False,
) -> Dict[str, Any]:
    """Compile each stage `.bc` into `.hbo` with per-stage heterogeneous schedule parameters
    (strictly locking `max_l2m_size` to deployment quota) and `link` into a single `.hbm`.
    """
    from hbdk4.compiler import (
        compile as hbdk_compile,
        convert as hbdk_convert,
        link as hbdk_link,
        load,
        statistics as hbdk_statistics,
    )
    from hbdk4.compiler.hbm import Hbo
    from qat_bc_graph_passes import eliminate_converted_hbtl_casts, inspect_reference_hbm
    from qat_bc_hpc_editor import detect_bc_stage

    abs_manifest = os.path.abspath(manifest_path)
    abs_out_hbm = os.path.abspath(out_hbm_path)
    abs_ref_hbm = os.path.abspath(ref_hbm_path) if ref_hbm_path else None
    manifest_dir = os.path.dirname(abs_manifest)

    with open(abs_manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if max_l2m_mb is None and abs_ref_hbm and os.path.isfile(abs_ref_hbm):
        ref_info = inspect_reference_hbm(abs_ref_hbm)
        max_l2m_mb = float(ref_info.get("l2m_mib", 12.0))
    eff_l2m_bytes = int(round((max_l2m_mb if max_l2m_mb is not None else 12.0) * MIB))

    stages = manifest["stages"]
    n_stages = len(stages)
    out_dir = os.path.dirname(abs_out_hbm)
    os.makedirs(out_dir, exist_ok=True)

    hbo_objs: List[Any] = []
    stage_compile_records: List[Dict[str, Any]] = []

    for idx, sm in enumerate(stages):
        s_name = sm["stage_name"]
        raw_s_bc = sm["bc_path"]
        if os.path.isabs(raw_s_bc) or os.path.isfile(raw_s_bc):
            s_bc = os.path.abspath(raw_s_bc)
        else:
            s_bc = os.path.abspath(os.path.join(manifest_dir, os.path.basename(raw_s_bc)))
        lg_val = stage_lgs[idx] if (stage_lgs and idx < len(stage_lgs)) else None
        bal_val = stage_balances[idx] if (stage_balances and idx < len(stage_balances)) else 100
        ehpc_val = stage_enable_hpc[idx] if (stage_enable_hpc and idx < len(stage_enable_hpc)) else True

        mod = load(s_bc)
        stage_kind = detect_bc_stage(mod).get("stage")
        if stage_kind != "converted_backend_bc":
            fn0 = mod.functions[0]
            if hasattr(fn0, "replace_index_tensor_type"):
                fn0.replace_index_tensor_type()
            mod = hbdk_convert(mod, march)
            eliminate_converted_hbtl_casts(mod)

        stats = hbdk_statistics(mod, expand_fusion=False)
        op_hist = stats[0] if isinstance(stats, (tuple, list)) and stats else (stats if isinstance(stats, dict) else {})
        residual_hbtl = sorted(k for k in op_hist if "hbtl" in str(k).lower())
        if residual_hbtl:
            eliminate_converted_hbtl_casts(mod)
            stats = hbdk_statistics(mod, expand_fusion=False)
            op_hist = stats[0] if isinstance(stats, (tuple, list)) and stats else (stats if isinstance(stats, dict) else {})
            residual_hbtl = sorted(k for k in op_hist if "hbtl" in str(k).lower())
        if residual_hbtl and not allow_cpu_ops:
            raise RuntimeError(
                f"[compile-link] Stage {s_name} failed 0-CPU gate before compile: residual CPU hbtl ops={residual_hbtl}. "
                f"Pick another narrow-waist cut or pass --allow-cpu-ops only for diagnostics."
            )

        hbo_path = os.path.join(out_dir, f"{s_name}.hbo")
        codegen_dst = os.path.join(out_dir, f"{s_name}.codegen.json")
        ckw: Dict[str, Any] = {
            "march": march,
            "opt": opt,
            "jobs": jobs,
            "debug": debug,
            "balance": bal_val,
            "input_no_padding": input_no_padding,
            "output_no_padding": output_no_padding,
            "max_l2m_size": eff_l2m_bytes,
            "enable_hpc": ehpc_val,
        }
        if lg_val is not None and lg_val > 0:
            ckw["max_layer_group_size"] = int(lg_val)
        if enable_opt_info_dump:
            ckw["enable_opt_info_dump"] = True

        # Isolate CWD in local /tmp so `model-codegen-info.json` and `acu_merger_*.elf` never collide or hit JuiceFS
        scratch_dir = tempfile.mkdtemp(prefix=f"hbdk_hbo_{s_name}_", dir="/tmp")
        orig_cwd = os.getcwd()
        orig_lg_env = os.environ.get("MAX_LAYER_GROUP_SIZE")
        t0 = time.time()
        try:
            if lg_val is not None and lg_val > 0:
                os.environ["MAX_LAYER_GROUP_SIZE"] = str(int(lg_val))
            else:
                os.environ.pop("MAX_LAYER_GROUP_SIZE", None)
            os.chdir(scratch_dir)
            hbdk_compile(mod, hbo_path, **ckw)
            cg_tmp = os.path.join(scratch_dir, "model-codegen-info.json")
            if os.path.isfile(cg_tmp):
                shutil.copy2(cg_tmp, codegen_dst)
        finally:
            os.chdir(orig_cwd)
            if orig_lg_env is None:
                os.environ.pop("MAX_LAYER_GROUP_SIZE", None)
            else:
                os.environ["MAX_LAYER_GROUP_SIZE"] = orig_lg_env
            shutil.rmtree(scratch_dir, ignore_errors=True)

        elapsed_s = round(time.time() - t0, 2)
        hbo_objs.append(Hbo(hbo_path))
        stage_compile_records.append({
            "stage_idx": idx,
            "stage_name": s_name,
            "hbo_path": hbo_path,
            "hbo_bytes": os.path.getsize(hbo_path),
            "codegen_json": codegen_dst if os.path.isfile(codegen_dst) else None,
            "compile_sec": elapsed_s,
            "residual_hbtl_ops": residual_hbtl,
            "compile_kwargs": {k: (str(v) if k == "march" else v) for k, v in ckw.items()},
        })
        print(
            f"[compile-link] ({idx + 1}/{n_stages}) {s_name} -> {os.path.basename(hbo_path)} "
            f"(lg={lg_val or 'default'}, l2m={eff_l2m_bytes // MIB}MiB, hbtl={len(residual_hbtl)}, {elapsed_s:.1f}s)",
            flush=True,
        )

    t_link = time.time()
    scratch_link = tempfile.mkdtemp(prefix="hbdk_lld_", dir="/tmp")
    orig_cwd = os.getcwd()
    try:
        os.chdir(scratch_link)
        linked_hbm = hbdk_link(hbo_objs, abs_out_hbm)
    finally:
        os.chdir(orig_cwd)
        shutil.rmtree(scratch_link, ignore_errors=True)

    link_sec = round(time.time() - t_link, 2)
    graph_names = [g.name for g in linked_hbm.graphs]
    manifest["schema_version"] = "3.2.2"
    manifest["linked_hbm"] = abs_out_hbm
    manifest["linked_graphs"] = graph_names
    manifest["locked_l2m_bytes"] = eff_l2m_bytes
    manifest["stage_compiles"] = stage_compile_records
    manifest["link_sec"] = link_sec

    updated_manifest = os.path.join(out_dir, "staged_hbm_manifest.json")
    with open(updated_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(
        f"[compile-link] Linked {len(hbo_objs)} HBOs -> {abs_out_hbm} "
        f"(graphs={graph_names}, {os.path.getsize(abs_out_hbm) / float(MIB):.2f} MiB, link={link_sec:.2f}s)",
        flush=True,
    )
    return manifest


def bench_staged_hbm_on_board(
    manifest_path: str,
    staged_hbm_path: str,
    board_host: str,
    out_dir: str,
    ref_hbm_path: Optional[str] = None,
    runner_dir: Optional[str] = None,
    hbdk4_perf_bin: Optional[str] = None,
    march: str = "nash-p",
    core_id: int = 0,
    runs: int = 5,
    seeds: Sequence[int] = (101, 202, 303),
) -> Dict[str, Any]:
    """Execute a linked multi-stage `.hbm` serially on single core (`core 0`) via manual SSH+SCP,
    routing raw inputs + inter-stage binary buffers on board, verifying 3-Seed 0-byte Bit-Exactness
    against `ref_hbm_path` (if provided), and decoding per-stage `5x hwperf` metrics.
    """
    from fast_hpc_search import _check_board_idle, gen_inputs_from_hbm, parse_decoded_json, run_cmd
    import hbdk4.compiler as _hc

    manifest_path = os.path.abspath(manifest_path)
    staged_hbm_path = os.path.abspath(staged_hbm_path)
    out_dir = os.path.abspath(out_dir)
    ref_hbm_path = os.path.abspath(ref_hbm_path) if ref_hbm_path else None
    os.makedirs(out_dir, exist_ok=True)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    hbdk_root = os.path.dirname(os.path.dirname(os.path.abspath(_hc.__file__)))
    if not runner_dir:
        runner_dir = os.path.join(hbdk_root, "runtime", "aarch64_unknown_linux_gnu", "nash")
    if not hbdk4_perf_bin:
        hbdk4_perf_bin = os.path.join(hbdk_root, "compiler", "_mlir_libs", "hbdk4-perf")

    ssh_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=no"]
    target = board_host if "@" in board_host else f"root@{board_host}"
    _check_board_idle(target, ssh_opts)

    # Use `/userdata/oe-skill-test` on 10.68.6.101 if present, else `/tmp`
    remote_base = "/userdata/oe-skill-test" if "10.68.6.101" in target else "/tmp"
    remote_dir = f"{remote_base}/oe_staged_{os.getpid()}_{int(time.time())}"

    runner_bin_local = os.path.join(runner_dir, "bin", "hbrt4-run-model-nash")
    if not os.path.isfile(runner_bin_local):
        runner_bin_local = os.path.join(runner_dir, "hbrt4-run-model-nash")
    lib_dir = os.path.join(runner_dir, "lib")

    # Generate deterministic raw binary inputs per seed matching `model_inputs`
    seed_input_map: Dict[int, Dict[str, str]] = {}
    if ref_hbm_path and os.path.isfile(ref_hbm_path):
        from hbdk4.compiler.hbm import Hbm

        ref_g = Hbm(ref_hbm_path).graphs[0]
        for sd in seeds:
            s_dir = os.path.join(out_dir, "inputs", f"seed_{sd}")
            files = gen_inputs_from_hbm(ref_hbm_path, s_dir, seed=sd)
            seed_input_map[sd] = {inp.name: fp for inp, fp in zip(ref_g.flatten_inputs, files)}
    else:
        for sd in seeds:
            s_dir = os.path.join(out_dir, "inputs", f"seed_{sd}")
            os.makedirs(s_dir, exist_ok=True)
            mp: Dict[str, str] = {}
            for idx, p in enumerate(manifest["model_inputs"]):
                dt = np.dtype(p["dtype"])
                dims = tuple(p["shape"])
                rng = np.random.default_rng(sd + idx)
                n = int(np.prod(dims))
                if dt.kind == "f":
                    arr = rng.uniform(-1.0, 1.0, size=n).astype(dt)
                else:
                    info = np.iinfo(dt)
                    arr = rng.integers(info.min, info.max, size=n, endpoint=True, dtype=dt)
                fp = os.path.join(s_dir, f"{idx:02d}_{p['name'].replace('/', '_')}.bin")
                arr.tofile(fp)
                mp[p["name"]] = fp
            seed_input_map[sd] = mp

    primary_seed = int(seeds[0])
    perf_env = os.environ.copy()
    perf_lib = os.path.dirname(os.path.abspath(hbdk4_perf_bin))
    if os.path.isdir(perf_lib):
        perf_env["LD_LIBRARY_PATH"] = perf_lib + ":" + perf_env.get("LD_LIBRARY_PATH", "")

    try:
        run_cmd(["ssh", *ssh_opts, target, f"rm -rf {remote_dir} && mkdir -p {remote_dir}/bin {remote_dir}/lib {remote_dir}/seeds {remote_dir}/out"])
        run_cmd(["scp", *ssh_opts, runner_bin_local, f"{target}:{remote_dir}/bin/hbrt4-run-model-nash"])
        if os.path.isdir(lib_dir):
            so_files = [os.path.join(lib_dir, f) for f in os.listdir(lib_dir) if ".so" in f]
            if so_files:
                run_cmd(["scp", *ssh_opts, *so_files, f"{target}:{remote_dir}/lib/"])
        run_cmd(["scp", *ssh_opts, staged_hbm_path, f"{target}:{remote_dir}/staged.hbm"])
        if ref_hbm_path and os.path.isfile(ref_hbm_path):
            run_cmd(["scp", *ssh_opts, ref_hbm_path, f"{target}:{remote_dir}/ref.hbm"])

        env_prefix = (
            f"chmod +x {remote_dir}/bin/hbrt4-run-model-nash && "
            f"export LD_LIBRARY_PATH={remote_dir}/lib:/usr/hobot/lib:/app/lib:$LD_LIBRARY_PATH"
        )
        r_bin = f"{remote_dir}/bin/hbrt4-run-model-nash"

        # Upload seed inputs
        for sd in seeds:
            run_cmd(["ssh", *ssh_opts, target, f"mkdir -p {remote_dir}/seeds/s{sd}"])
            run_cmd(["scp", *ssh_opts, *list(seed_input_map[sd].values()), f"{target}:{remote_dir}/seeds/s{sd}/"])

        def _remote_path_for_wire(wire_src: str, sd: int) -> str:
            if wire_src.startswith("model_in:"):
                in_name = wire_src.split("model_in:", 1)[1]
                bname = os.path.basename(seed_input_map[sd][in_name])
                return f"{remote_dir}/seeds/s{sd}/{shlex.quote(bname)}"
            _, s_nm, p_nm = wire_src.split(":", 2)
            return f"{remote_dir}/out/s{sd}/{s_nm}/{p_nm}.bin"

        # 1) Multi-seed serial execution of staged.hbm (+ ref.hbm if provided) for 0-byte Bit-Exact verification
        bit_exact_by_seed: Dict[int, Dict[str, int]] = {}
        all_seeds_exact = True

        for sd in seeds:
            # Execute stage_0 -> stage_1 -> ... -> stage_{K-1} serially on `core_id`
            stage_cmds = [env_prefix]
            for sm in manifest["stages"]:
                s_nm = sm["stage_name"]
                in_args = " ".join(f"-i {_remote_path_for_wire(ib['source'], sd)}" for ib in sm["inputs"])
                stage_cmds.append(
                    f"mkdir -p {remote_dir}/out/s{sd}/{s_nm} && "
                    f"{r_bin} -f {remote_dir}/staged.hbm -n {shlex.quote(s_nm)} -c {core_id} -t 1 "
                    f"--no-consistency-check -o {remote_dir}/out/s{sd}/{s_nm} {in_args} "
                    f"> {remote_dir}/out/s{sd}_{s_nm}.log 2>&1"
                )
            run_cmd(["ssh", *ssh_opts, target, " && ".join(stage_cmds)])

            if ref_hbm_path and os.path.isfile(ref_hbm_path):
                from hbdk4.compiler.hbm import Hbm

                ref_g_name = Hbm(ref_hbm_path).graphs[0].name
                ref_in_args = " ".join(
                    f"-i {remote_dir}/seeds/s{sd}/{shlex.quote(os.path.basename(seed_input_map[sd][p.name]))}"
                    for p in Hbm(ref_hbm_path).graphs[0].flatten_inputs
                )
                ref_cmd = (
                    f"{env_prefix} && mkdir -p {remote_dir}/out/ref_s{sd} && "
                    f"{r_bin} -f {remote_dir}/ref.hbm -n {shlex.quote(ref_g_name)} -c {core_id} -t 1 "
                    f"--no-consistency-check -o {remote_dir}/out/ref_s{sd} {ref_in_args} "
                    f"> {remote_dir}/out/ref_s{sd}.log 2>&1"
                )
                run_cmd(["ssh", *ssh_opts, target, ref_cmd])

                local_ver_dir = os.path.join(out_dir, "verify", f"seed_{sd}")
                os.makedirs(os.path.join(local_ver_dir, "staged"), exist_ok=True)
                os.makedirs(os.path.join(local_ver_dir, "ref"), exist_ok=True)
                port_diffs: Dict[str, int] = {}
                for out_p in manifest["model_outputs"]:
                    oname = out_p["name"]
                    w_src = manifest["final_output_wires"][oname]
                    r_staged_bin = _remote_path_for_wire(w_src, sd)
                    r_ref_bin = f"{remote_dir}/out/ref_s{sd}/{oname}.bin"
                    l_st = os.path.join(local_ver_dir, "staged", f"{oname}.bin")
                    l_rf = os.path.join(local_ver_dir, "ref", f"{oname}.bin")
                    run_cmd(["scp", *ssh_opts, f"{target}:{r_staged_bin}", l_st])
                    run_cmd(["scp", *ssh_opts, f"{target}:{r_ref_bin}", l_rf])
                    b_st = np.fromfile(l_st, dtype=np.uint8)
                    b_rf = np.fromfile(l_rf, dtype=np.uint8)
                    diff = int(np.count_nonzero(b_st != b_rf)) if b_st.size == b_rf.size else abs(int(b_st.size - b_rf.size)) + 1
                    port_diffs[oname] = diff
                    if diff != 0:
                        all_seeds_exact = False
                bit_exact_by_seed[int(sd)] = port_diffs

        # 2) Per-stage `runs x hwperf` on primary_seed (single core `core_id`)
        stage_perf_summaries: List[Dict[str, Any]] = []
        for sm in manifest["stages"]:
            s_nm = sm["stage_name"]
            in_args = " ".join(f"-i {_remote_path_for_wire(ib['source'], primary_seed)}" for ib in sm["inputs"])
            s_out_dir = os.path.join(out_dir, "perf", s_nm)
            os.makedirs(s_out_dir, exist_ok=True)
            s_runs: List[Dict[str, Any]] = []

            for r in range(1, runs + 1):
                hp_cmd = (
                    f"{env_prefix} && rm -rf {remote_dir}/out/hp_{s_nm}_{r} && mkdir -p {remote_dir}/out/hp_{s_nm}_{r} && "
                    f"{r_bin} -f {remote_dir}/staged.hbm -n {shlex.quote(s_nm)} -c {core_id} -t 1 "
                    f"--no-consistency-check --enable-hpm --hpm-cycle-unit 2 "
                    f"-o {remote_dir}/out/hp_{s_nm}_{r} {in_args} > {remote_dir}/out/hp_{s_nm}_{r}.log 2>&1"
                )
                run_cmd(["ssh", *ssh_opts, target, hp_cmd])
                rbin = run_cmd([
                    "ssh", *ssh_opts, target,
                    f"find {remote_dir}/out/hp_{s_nm}_{r} -maxdepth 3 -type f \\( -name '*hwperf*' -o -name '*hpm*' \\) | head -n 1",
                ]).stdout.strip()
                lbin = os.path.join(s_out_dir, f"hp{r}.bin")
                run_cmd(["scp", *ssh_opts, f"{target}:{rbin}", lbin])

                dec_dir = os.path.join(s_out_dir, f"dec{r}")
                os.makedirs(dec_dir, exist_ok=True)
                p_dec = run_cmd(
                    [hbdk4_perf_bin, "--march", march, "-n", s_nm, "--hwperf", lbin, "--enable-log", "-o", dec_dir, staged_hbm_path],
                    check=False,
                    env=perf_env,
                )
                js = sorted(glob.glob(os.path.join(dec_dir, f"*{s_nm}*.json"))) or sorted(glob.glob(os.path.join(dec_dir, "*.json")))
                if p_dec.returncode != 0 or not js:
                    run_cmd(
                        [hbdk4_perf_bin, "--march", march, "-n", s_nm, "--hwperf", lbin, "-o", dec_dir, staged_hbm_path],
                        check=False,
                        env=perf_env,
                    )
                    js = sorted(glob.glob(os.path.join(dec_dir, f"*{s_nm}*.json"))) or sorted(glob.glob(os.path.join(dec_dir, "*.json")))
                rec = parse_decoded_json(js[0])
                s_runs.append(rec)

            s_sorted = sorted(s_runs, key=lambda x: x["lat_us"])
            med = s_sorted[len(s_sorted) // 2]
            stage_perf_summaries.append({
                "stage_name": s_nm,
                "runs_us": [x["lat_us"] for x in s_runs],
                "median_us": med["lat_us"],
                "std_us": round(pystats.pstdev([x["lat_us"] for x in s_runs]), 2) if len(s_runs) > 1 else 0.0,
                "ddr_load_mb": med["ddr_load_mb"],
                "ddr_store_mb": med["ddr_store_mb"],
                "ddr_total_mb": med["ddr_total_mb"],
                "l2m_mb": med["l2m_mb"],
                "units": med["units"],
                "median_perf_json": med["perf_json"],
            })
    finally:
        run_cmd(["ssh", *ssh_opts, target, f"rm -rf {remote_dir}"], check=False)

    sum_median_us = round(sum(s["median_us"] for s in stage_perf_summaries), 2)
    sum_ddr_mb = round(sum(max(0.0, s["ddr_total_mb"]) for s in stage_perf_summaries), 2)
    sum_ddr_st_mb = round(sum(max(0.0, s["ddr_store_mb"]) for s in stage_perf_summaries), 2)
    sum_l2m_mb = round(sum(max(0.0, s["l2m_mb"]) for s in stage_perf_summaries), 2)

    bench_report = {
        "schema_version": "3.2",
        "board": target,
        "core_id": core_id,
        "execution_mode": "single_core_serial",
        "staged_hbm": staged_hbm_path,
        "ref_hbm": ref_hbm_path,
        "runs": runs,
        "seeds": [int(s) for s in seeds],
        "bit_exact_all_seeds": all_seeds_exact if ref_hbm_path else None,
        "bit_exact_by_seed": bit_exact_by_seed,
        "serial_total_bpu_median_us": sum_median_us,
        "serial_total_bpu_median_ms": round(sum_median_us / 1000.0, 4),
        "serial_total_ddr_mb": sum_ddr_mb,
        "serial_total_ddr_store_mb": sum_ddr_st_mb,
        "serial_total_l2m_mb": sum_l2m_mb,
        "stages": stage_perf_summaries,
    }
    rep_path = os.path.join(out_dir, "staged_bench_summary.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(bench_report, f, indent=2, ensure_ascii=False)
    print(
        f"[bench-staged] Core {core_id} serial sum = {sum_median_us:.2f} us ({sum_median_us / 1000.0:.4f} ms) | "
        f"DDR={sum_ddr_mb:.2f} MiB | L2M={sum_l2m_mb:.2f} MiB | Bit-Exact={bench_report['bit_exact_all_seeds']}",
        flush=True,
    )
    return bench_report


def _cmd_find_cuts(args: argparse.Namespace) -> None:
    rep = scan_narrow_waist_cuts(
        bc_path=args.bc,
        min_stage_ops=args.min_stage_ops,
        window_ops=args.window_ops,
        top_k=args.top,
    )
    print(
        f"=== Narrow-Waist Topological Cut Scan ({rep['non_return_ops']} ops, "
        f"{rep['safe_cut_candidates_evaluated']} quant-safe cuts) ==="
    )
    for idx, c in enumerate(rep["top_narrow_waist_cuts"], 1):
        print(
            f"  {idx:2d}. @op {c['cut_op_idx']:5d} | inter_stage={c['inter_stage_tensor_count']:2d} tensors "
            f"({c['inter_stage_eff_mib']:6.2f} MiB eff) | done_out={c['done_model_output_count']:2d} "
            f"({c['done_model_output_mib']:6.2f} MiB) | mod_boundary={str(c['is_module_boundary']):5s} | "
            f"{c['left_mod'][:34]} -> {c['right_mod'][:34]}"
        )
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"Saved cut report -> {args.out_json}")


def _cmd_partition(args: argparse.Namespace) -> None:
    cuts = [int(x.strip()) for x in args.cuts.split(",") if x.strip()]
    manifest = partition_full_bc_into_stages(
        bc_path=args.bc,
        cut_indices=cuts,
        out_dir=args.out_dir,
        stage_prefix=args.stage_prefix,
        verify_sim=args.verify_sim,
    )
    print(f"=== Partitioned into {manifest['stage_count']} Lossless Stages -> {args.out_dir} ===")
    for sm in manifest["stages"]:
        print(
            f"  {sm['stage_name']}: ops={sm['op_range']} (compute={sm['compute_op_count']}) | "
            f"in={len(sm['inputs'])} | out={len(sm['outputs'])} (inter_stage={sm['inter_stage_out_mib']:.2f} MiB)"
        )
    if manifest["simulator_verification"]:
        print(f"Simulator Verification: {manifest['simulator_verification']}")


def _cmd_compile_link(args: argparse.Namespace) -> None:
    lgs: Optional[List[Optional[int]]] = None
    if args.stage_lgs:
        lgs = [None if x.strip().lower() in ("def", "default", "none", "0") else int(x.strip()) for x in args.stage_lgs.split(",")]
    bals: Optional[List[int]] = None
    if args.stage_balances:
        bals = [int(x.strip()) for x in args.stage_balances.split(",") if x.strip()]
    compile_and_link_stages(
        manifest_path=args.manifest,
        out_hbm_path=args.out_hbm,
        march=args.march,
        stage_lgs=lgs,
        stage_balances=bals,
        ref_hbm_path=args.ref_hbm,
        max_l2m_mb=args.max_l2m_mb,
        opt=args.opt,
        jobs=args.jobs,
        debug=args.debug,
        input_no_padding=args.input_no_padding,
        output_no_padding=args.output_no_padding,
        allow_cpu_ops=args.allow_cpu_ops,
    )


def _cmd_bench_staged(args: argparse.Namespace) -> None:
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    bench_staged_hbm_on_board(
        manifest_path=args.manifest,
        staged_hbm_path=args.hbm,
        board_host=args.board,
        out_dir=args.out_dir,
        ref_hbm_path=args.ref_hbm,
        runner_dir=args.runner_dir,
        hbdk4_perf_bin=args.hbdk4_perf,
        march=args.march,
        core_id=args.core,
        runs=args.runs,
        seeds=seeds,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="v3.2 Full-Graph Topological Stage Partition + Heterogeneous .hbo Compile + hbdk-lld Link Pipeline."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_fc = sub.add_parser("find-cuts", help="Scan narrow-waist quant-safe cut points on QAT or converted .bc.")
    sp_fc.add_argument("--bc", required=True)
    sp_fc.add_argument("--min-stage-ops", type=int, default=120)
    sp_fc.add_argument("--window-ops", type=int, default=400)
    sp_fc.add_argument("--top", type=int, default=15)
    sp_fc.add_argument("--out-json", default=None)
    sp_fc.set_defaults(func=_cmd_find_cuts)

    sp_pt = sub.add_parser("partition", help="Losslessly split full .bc into sequential stage_0..stage_{K-1} .bc files.")
    sp_pt.add_argument("--bc", required=True)
    sp_pt.add_argument("--cuts", required=True, help="Comma-separated topological op cut indices, e.g. 4052,6833")
    sp_pt.add_argument("--out-dir", required=True)
    sp_pt.add_argument("--stage-prefix", default="stage")
    sp_pt.add_argument("--verify-sim", action="store_true", help="Run serial BC simulator 0-byte Bit-Exact check")
    sp_pt.set_defaults(func=_cmd_partition)

    sp_cl = sub.add_parser("compile-link", help="Compile stages with heterogeneous lg to .hbo and link into one .hbm.")
    sp_cl.add_argument("--manifest", required=True, help="Path to wiring_manifest.json from `partition`")
    sp_cl.add_argument("--out-hbm", required=True, help="Output linked .hbm path")
    sp_cl.add_argument("--stage-lgs", default=None, help="Comma-separated per-stage max_layer_group_size, e.g. 21,60,84 (use 'default' for opt=2 default)")
    sp_cl.add_argument("--stage-balances", default=None, help="Optional comma-separated per-stage balance values")
    sp_cl.add_argument("--ref-hbm", default=None, help="Optional reference .hbm to auto-lock deployment L2M quota")
    sp_cl.add_argument("--max-l2m-mb", type=float, default=None, help="Explicit L2M fallback quota in MiB (overrides --ref-hbm)")
    sp_cl.add_argument("--march", default="nash-p")
    sp_cl.add_argument("--opt", type=int, default=2)
    sp_cl.add_argument("--jobs", type=int, default=16)
    sp_cl.add_argument("--debug", dest="debug", action="store_true", default=True)
    sp_cl.add_argument("--no-debug", dest="debug", action="store_false")
    sp_cl.add_argument("--input-no-padding", dest="input_no_padding", action="store_true", default=True)
    sp_cl.add_argument("--no-input-no-padding", dest="input_no_padding", action="store_false",
                       help="Keep hardware alignment padding on stage inputs (match padded single-graph reference HBM)")
    sp_cl.add_argument("--output-no-padding", dest="output_no_padding", action="store_true", default=True)
    sp_cl.add_argument("--no-output-no-padding", dest="output_no_padding", action="store_false",
                       help="Keep hardware alignment padding on stage outputs (match padded single-graph reference HBM)")
    sp_cl.add_argument("--allow-cpu-ops", action="store_true", default=False,
                       help="Bypass pre-compile 0-CPU hbtl gate (diagnostics only; never for production candidates)")
    sp_cl.set_defaults(func=_cmd_compile_link)

    sp_bs = sub.add_parser("bench-staged", help="Benchmark linked multi-stage .hbm serially on single BPU core.")
    sp_bs.add_argument("--manifest", required=True, help="Path to wiring_manifest.json or staged_hbm_manifest.json")
    sp_bs.add_argument("--hbm", required=True, help="Linked multi-stage .hbm path")
    sp_bs.add_argument("--ref-hbm", default=None, help="Optional single-graph reference .hbm for 3-Seed 0-byte Bit-Exact check")
    sp_bs.add_argument("--board", required=True, help="Target board host or root@IP")
    sp_bs.add_argument("--out-dir", required=True)
    sp_bs.add_argument("--runner-dir", default=None)
    sp_bs.add_argument("--hbdk4-perf", default=None)
    sp_bs.add_argument("--march", default="nash-p")
    sp_bs.add_argument("--core", type=int, default=0)
    sp_bs.add_argument("--runs", type=int, default=5)
    sp_bs.add_argument("--seeds", default="101,202,303")
    sp_bs.set_defaults(func=_cmd_bench_staged)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
