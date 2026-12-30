#!/usr/bin/env python3
"""
qat_bc_graph_passes.py — Export-free QAT HBIR (.bc) algebraic graph passes,
reference HBM per-port IO contract alignment, adaptive L1M/L2M block-level
partitioning, and post-convert 0-CPU repair for Horizon BPU (J6P / nash-p).

Why this module exists (distilled from 11 production models):
  On HBDK 4.14+, `b30-opt` already folds simple single-chain 4D NCHW<->NHWC
  transposes, so naive Mega-HPC layout wrapping alone yields 0% gain (or
  regresses when `max_l2m_size=0` / region > 24 Convs / boundary IO contracts
  mismatch). Real export-free speedups on QAT `.bc` come from five orthogonal
  mechanisms implemented here:

    1. Reference HBM Per-Port IO Contract Alignment (`align_io_to_reference_hbm`):
       Matches every input/output port by name against the deployment reference
       `.hbm`, erasing unused dead inputs, peeling only the Quantize/Dequantize/
       Cast ops needed to hit exact `(dtype, shape)` per port, and preserving
       `float32` outputs (`god-lidar` `occupancy_velocity`, `maptr`, `others_head`).
    2. Pass G1 (E0 Bit-Exact by default): Horizontal fusion of sibling `1x1`
       `hbir.conv` and `hbir.linear` branches sharing an input activation
       (`fuse_sibling_1x1_convs_and_linears`, `-326 us` Head TAE on `e2e_stage2`).
    3. Pass G2 (E0 Bit-Exact): Elimination of cancelling inverse `hbir.transpose`
       pairs, idempotent back-to-back `qnt.const_fake_quant` ops, and identity
       `hbir.reshape` ops (`eliminate_redundant_transposes_and_fq`).
    4. Pass G3 (E0 Bit-Exact): Post-convert replacement of residual CPU
       `hbtl.call` integer/float casts with BPU `b30vpu.unary_eltwise(CAST_TYPE)`
       (`eliminate_converted_hbtl_casts`, `-130 us` & 0-CPU on `others_head`).
    5. Pass G4 (E1 Mathematical Equivalence, opt-in `--allow-e1`): Commuting
       upsampling `hbir.resize2d -> 1x1 hbir.conv(C_out <= C_in)` so the `1x1`
       projection executes at low resolution (`commute_resize2d_and_1x1_conv`,
       75%+ MAC reduction, `-155.8 us` on `static-common`).
"""

from __future__ import annotations

import collections
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from hbdk4.compiler._mlir_libs._mlir.ir import (
    ArrayAttr,
    F32Type,
    InsertionPoint,
    IntegerAttr,
    IntegerType,
    Operation,
    RankedTensorType,
    StringAttr,
    Value,
)
from hbdk4.compiler.ops import hbir

NCHW_TO_NHWC_DIMS = [0, 2, 3, 1]
NHWC_TO_NCHW_DIMS = [0, 3, 1, 2]
CONV_WEIGHT_TRANSPOSE_DIMS = ([0, 2, 3, 1], [0, 3, 2, 1])

DEFAULT_MAX_CONVS_PER_BLOCK = 12
DEFAULT_MAX_FUSED_OUT_CHANNELS = 512
DEFAULT_MAX_FUSED_LINEAR_OUT_CHANNELS = 18432
MIN_SIBLING_BRANCHES = 2


@dataclass(frozen=True)
class PortContract:
    """Descriptor of a single input or output tensor port in a reference HBM."""

    name: str
    dtype: str
    shape: Tuple[int, ...]


_BACKEND_OP_PREFIXES = ("hbdk.", "b25.", "b30", "hbtl.")


def _iter_all_ops_recursive(root_op: Any):
    """Yield every MLIR operation across all nested regions and blocks (no truncation)."""
    stack = [root_op]
    while stack:
        cur = stack.pop()
        for reg in getattr(cur, "regions", ()) or ():
            for blk in getattr(reg, "blocks", ()) or ():
                for child in getattr(blk, "operations", ()) or ():
                    yield child
                    if getattr(child, "regions", None):
                        stack.append(child)


def assert_pre_convert_qat_bc(module: Any) -> None:
    """Reject post-convert or hybrid backend `.bc` IR (`hbdk.*`, `b25.*`, `b30*`, `hbtl.*`) across all functions & regions."""
    backend_ops: List[str] = []
    funcs = list(getattr(module, "functions", ()) or ())
    if funcs:
        for fn in funcs:
            fn_op = getattr(fn, "op", fn)
            for op in _iter_all_ops_recursive(fn_op):
                nm = str(getattr(op, "name", "") or "")
                if nm.startswith(_BACKEND_OP_PREFIXES):
                    backend_ops.append(nm)
                    if len(backend_ops) >= 4:
                        break
            if len(backend_ops) >= 4:
                break
    else:
        top_op = getattr(getattr(module, "module", module), "operation", module)
        for op in _iter_all_ops_recursive(top_op):
            nm = str(getattr(op, "name", "") or "")
            if nm.startswith(_BACKEND_OP_PREFIXES):
                backend_ops.append(nm)
                if len(backend_ops) >= 4:
                    break
    if backend_ops:
        raise ValueError(
            f"Refusing post-convert/hybrid backend BC (found {backend_ops[:4]}); "
            "bpu-qat-bc-hpc-opt strictly transforms pre-convert QAT HBIR (.bc) only."
        )


def _parse_mod_from_loc(op: Operation) -> str:
    import re

    loc_s = str(op.location)
    m = re.search(r'"Mod"\s*:\s*"([^"]+)"', loc_s)
    if m:
        return m.group(1)
    m2 = re.search(r'layerName\s*=\s*"([^"]+)"', loc_s)
    return m2.group(1) if m2 else ""


def parse_track_source_info(op: Operation) -> Dict[str, Any]:
    """Extract `#hbdk.track` (`Mod`, `OP`) and `#hbdk.source_info` (`layerName`, `layerId`)."""
    import re

    loc_s = str(op.location)
    m_mod = re.search(r'"Mod"\s*:\s*"([^"]+)"', loc_s)
    m_op = re.search(r'"OP"\s*:\s*"([^"]+)"', loc_s)
    m_lname = re.search(r'layerName\s*=\s*"([^"]+)"', loc_s)
    m_lid = re.search(r"layerId\s*=\s*(-?\d+)", loc_s)
    return {
        "mod": m_mod.group(1) if m_mod else (m_lname.group(1) if m_lname else ""),
        "op_tag": m_op.group(1) if m_op else "",
        "layer_name": m_lname.group(1) if m_lname else "",
        "layer_id": int(m_lid.group(1)) if m_lid else None,
    }


def _int_list_attr(op: Operation, key: str) -> List[int]:
    return [IntegerAttr(a).value for a in op.attributes[key]]


def _fq_signature(op: Operation) -> Tuple[str, ...]:
    """Canonical hashable signature for `qnt.const_fake_quant` attributes."""
    attrs = {na.name: str(na.attr) for na in op.attributes}
    return (
        attrs.get("bits", ""),
        attrs.get("min", ""),
        attrs.get("max", ""),
        attrs.get("narrowRange", ""),
        attrs.get("axis", ""),
        attrs.get("dtype", ""),
    )


def _is_pure_const_val(val: Value, memo: Dict[Value, bool]) -> bool:
    """Return True if `val` is computed solely from `hbir.constant` and static transforms."""
    if val in memo:
        return memo[val]
    owner = val.owner
    if not isinstance(owner, Operation):
        memo[val] = False
        return False
    if owner.name == "hbir.constant":
        memo[val] = True
        return True
    if owner.name in ("qnt.const_fake_quant", "hbir.transpose", "hbir.cast_type", "hbir.reshape"):
        if len(owner.operands) == 0:
            memo[val] = False
            return False
        res = all(_is_pure_const_val(o, memo) for o in owner.operands)
        memo[val] = res
        return res
    memo[val] = False
    return False


def _is_scalar_fq(op: Operation) -> bool:
    return op.name == "qnt.const_fake_quant" and "axis" not in {na.name for na in op.attributes}


def _is_channel0_weight_fq(op: Operation) -> bool:
    if op.name != "qnt.const_fake_quant":
        return False
    attrs = {na.name: na.attr for na in op.attributes}
    if "axis" not in attrs:
        return True
    return IntegerAttr(attrs["axis"]).value == 0


def _hoist_const_chain_before(val: Value, anchor_op: Operation, pos_of: Dict[Operation, int]) -> None:
    """Ensure the pure constant chain producing `val` appears before `anchor_op` in block order."""
    anchor_pos = pos_of[anchor_op]
    chain: List[Operation] = []
    visited: Set[Operation] = set()

    def _collect(v: Value) -> None:
        ow = v.owner
        if not isinstance(ow, Operation) or ow in visited:
            return
        if pos_of.get(ow, -1) < anchor_pos:
            return
        visited.add(ow)
        for operand in ow.operands:
            _collect(operand)
        chain.append(ow)

    _collect(val)
    for cop in chain:
        cop.move_before(anchor_op)
        pos_of[cop] = anchor_pos - 1


def _extract_constant_f32_1d(op: Operation, expected_len: int) -> Optional[np.ndarray]:
    """Extract a 1D float32 numpy vector from an `hbir.constant` op."""
    if op.name != "hbir.constant" or "values" not in {na.name for na in op.attributes}:
        return None
    try:
        arr = np.array(op.attributes["values"]).astype(np.float32).ravel()
    except Exception:
        return None
    if arr.size != expected_len:
        return None
    return arr


# ---------------------------------------------------------------------------
# 1. Reference HBM Inspection & Per-Port IO Contract Alignment
# ---------------------------------------------------------------------------
def inspect_reference_hbm(ref_hbm_path: str) -> Dict[str, Any]:
    """Inspect a deployment reference `.hbm` for toolkit version, graph name, and IO contracts."""
    from hbdk4.compiler.hbm import Hbm

    hbm = Hbm(ref_hbm_path)
    graph = hbm.graphs[0]
    inputs = [
        PortContract(
            name=x.name,
            dtype=str(np.dtype(x.type.np_dtype)),
            shape=tuple(int(d) for d in x.type.dims),
        )
        for x in graph.flatten_inputs
    ]
    outputs = [
        PortContract(
            name=x.name,
            dtype=str(np.dtype(x.type.np_dtype)),
            shape=tuple(int(d) for d in x.type.dims),
        )
        for x in graph.flatten_outputs
    ]

    in_names = {p.name for p in inputs}
    nv12_pairs: List[str] = []
    for p in inputs:
        if p.name.endswith("_y") and (p.name[:-2] + "_uv") in in_names and p.dtype == "uint8":
            nv12_pairs.append(p.name[:-2])

    # Extract compiled deployment L2M quota (`region_6000`) & DDR scratch (`region_5000`)
    l2m_bytes = 0
    ddr_temp_bytes = 0
    for node in getattr(graph, "nodes", []):
        for ms in getattr(node, "memspaces", []):
            usage_s = str(getattr(ms, "usage", ""))
            if "Temporary" not in usage_s:
                continue
            ms_name = str(getattr(ms, "name", ""))
            ms_size = int(getattr(ms, "size", 0) or 0)
            if ms_name.startswith("region_6"):
                l2m_bytes = max(l2m_bytes, ms_size)
            elif ms_name.startswith("region_5"):
                ddr_temp_bytes = max(ddr_temp_bytes, ms_size)

    return {
        "hbm_path": ref_hbm_path,
        "toolkit_version": str(getattr(hbm, "toolkit_version", "unknown")),
        "graph_name": graph.name,
        "inputs": [p.__dict__ for p in inputs],
        "outputs": [p.__dict__ for p in outputs],
        "nv12_pyramid_bases": nv12_pairs,
        "l2m_bytes": l2m_bytes,
        "l2m_mib": round(l2m_bytes / 1048576.0, 3),
        "ddr_temp_bytes": ddr_temp_bytes,
        "ddr_temp_mib": round(ddr_temp_bytes / 1048576.0, 3),
    }


def _parse_elf64_sections_bytes(buf: bytes) -> Dict[str, Tuple[int, int]]:
    """Parse ELF64 little-endian section headers -> `{section_name: (offset, size)}`."""
    if len(buf) < 64 or buf[:4] != b"\x7fELF" or buf[4] != 2 or buf[5] != 1:
        return {}
    e_shoff = struct.unpack_from("<Q", buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return {}
    if e_shoff + e_shentsize * e_shnum > len(buf):
        return {}
    str_hdr_off = e_shoff + e_shstrndx * e_shentsize
    sh_str_off, sh_str_sz = struct.unpack_from("<QQ", buf, str_hdr_off + 24)
    strtab = buf[sh_str_off : sh_str_off + sh_str_sz]
    sections: Dict[str, Tuple[int, int]] = {}
    for idx in range(e_shnum):
        sh = e_shoff + idx * e_shentsize
        sh_name = struct.unpack_from("<I", buf, sh)[0]
        sh_offset, sh_size = struct.unpack_from("<QQ", buf, sh + 24)
        end = strtab.find(b"\x00", sh_name)
        name = strtab[sh_name : (end if end != -1 else len(strtab))].decode("utf-8", errors="replace")
        if name:
            sections[name] = (int(sh_offset), int(sh_size))
    return sections


def inspect_hbm_elf_payload(hbm_path: str) -> Dict[str, Any]:
    """Extract true runtime ACU payload (`.text + .rodata`) vs non-loaded `.horizon.debug_info` bytes.

    Prevents mistaking a `-25%` `.horizon.debug_info` symbol reduction under `debug=True`
    for an actual runtime instruction/weight reduction (`e2e_dt_3in1` `bev_encoder.dynamic`).
    """
    total_bytes = os.path.getsize(hbm_path)
    out: Dict[str, Any] = {
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / 1048576.0, 3),
        "acu_text_bytes": None,
        "acu_rodata_bytes": None,
        "acu_payload_bytes": None,
        "acu_payload_mib": None,
        "debug_info_bytes": None,
        "debug_info_mib": None,
    }
    try:
        with open(hbm_path, "rb") as fh:
            raw = fh.read()
        outer = _parse_elf64_sections_bytes(raw)
        if ".horizon.acu_elf" not in outer:
            return out
        acu_off, acu_sz = outer[".horizon.acu_elf"]
        inner = _parse_elf64_sections_bytes(raw[acu_off : acu_off + acu_sz])
        txt_b = inner.get(".text", (0, 0))[1]
        rod_b = inner.get(".rodata", (0, 0))[1]
        dbg_b = inner.get(".horizon.debug_info", (0, 0))[1]
        payload_b = txt_b + rod_b
        out.update({
            "acu_text_bytes": txt_b,
            "acu_rodata_bytes": rod_b,
            "acu_payload_bytes": payload_b,
            "acu_payload_mib": round(payload_b / 1048576.0, 3),
            "debug_info_bytes": dbg_b,
            "debug_info_mib": round(dbg_b / 1048576.0, 3),
        })
    except Exception:
        pass
    return out


def align_io_to_reference_hbm(
    conv_m,
    ref_hbm_path: str,
    nv12_preprocess: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Align a converted backend Module's IO names, dtypes, shapes, and graph `sym_name`
    to match `ref_hbm_path` port-by-port without clobbering `float32` output contracts.

    Args:
        conv_m: Converted HBDK overlay Module (returned by `hbdk4.compiler.convert()`).
        ref_hbm_path: Path to the reference deployment `.hbm`.
        nv12_preprocess: Optional dict `{"input_name": ..., "mode": "yuvbt601full2rgb",
            "divisor": 255, "mean": [...], "std": [...], "is_signed": False}` if a
            pre-convert NV12 pyramid injection was not already applied.
    """
    from hbdk4.compiler.hbm import Hbm

    fn = conv_m.functions[0]
    ref_hbm = Hbm(ref_hbm_path)
    ref_g = ref_hbm.graphs[0]

    ref_in: Dict[str, Tuple[np.dtype, Tuple[int, ...]]] = {
        x.name: (np.dtype(x.type.np_dtype), tuple(int(d) for d in x.type.dims))
        for x in ref_g.flatten_inputs
    }
    ref_out: Dict[str, Tuple[np.dtype, Tuple[int, ...]]] = {
        x.name: (np.dtype(x.type.np_dtype), tuple(int(d) for d in x.type.dims))
        for x in ref_g.flatten_outputs
    }

    erased_dead_inputs: List[str] = []
    peeled_inputs: List[Dict[str, Any]] = []
    peeled_outputs: List[Dict[str, Any]] = []

    # Step 1: Erase unused dead block arguments absent from reference HBM (back-to-front)
    for idx in range(len(fn.flatten_inputs) - 1, -1, -1):
        inp = fn.flatten_inputs[idx]
        if inp.name not in ref_in and len(list(inp.value.uses)) == 0:
            dead_name = inp.name
            ok, _ = inp.erase()
            if ok:
                erased_dead_inputs.append(dead_name)

    # Step 2: Optional NV12 pyramid preprocess if explicitly configured
    if nv12_preprocess:
        target_in_name = nv12_preprocess.get("input_name")
        for idx in range(len(fn.flatten_inputs)):
            inp = fn.flatten_inputs[idx]
            if inp.name == target_in_name:
                inp.insert_image_preprocess(
                    mode=nv12_preprocess.get("mode", "yuvbt601full2rgb"),
                    divisor=nv12_preprocess.get("divisor", 255),
                    mean=list(nv12_preprocess.get("mean", [0.0, 0.0, 0.0])),
                    std=list(nv12_preprocess.get("std", [1.0, 1.0, 1.0])),
                    is_signed=bool(nv12_preprocess.get("is_signed", False)),
                    bit_width=int(nv12_preprocess.get("bit_width", 8)),
                )
                break

    # Step 3: Peel input attached Quantize/Cast ops until (dtype, shape) matches ref_hbm
    max_peel_steps = 6
    for idx in range(len(fn.flatten_inputs)):
        orig_name = fn.flatten_inputs[idx].name
        target = ref_in.get(orig_name)
        if target is None:
            continue
        for step in range(max_peel_steps):
            inp = fn.flatten_inputs[idx]
            cur = (np.dtype(inp.type.np_dtype), tuple(int(d) for d in inp.type.shape))
            if cur == target:
                inp.name = orig_name
                break
            ok, msg = inp.remove_attached_op()
            fn.flatten_inputs[idx].name = orig_name
            peeled_inputs.append({
                "port": orig_name,
                "step": step,
                "from": f"{cur[0]}:{cur[1]}",
                "ok": bool(ok),
                "msg": str(msg or ""),
            })
            if not ok:
                break

    # Step 4: Peel output attached Dequantize/Cast ops until (dtype, shape) matches ref_hbm
    for idx in range(len(fn.flatten_outputs)):
        orig_name = fn.flatten_outputs[idx].name
        target = ref_out.get(orig_name)
        if target is None:
            continue
        for step in range(max_peel_steps):
            outp = fn.flatten_outputs[idx]
            cur = (np.dtype(outp.type.np_dtype), tuple(int(d) for d in outp.type.shape))
            if cur == target:
                outp.name = orig_name
                break
            ok, msg = outp.remove_attached_op()
            fn.flatten_outputs[idx].name = orig_name
            peeled_outputs.append({
                "port": orig_name,
                "step": step,
                "from": f"{cur[0]}:{cur[1]}",
                "ok": bool(ok),
                "msg": str(msg or ""),
            })
            if not ok:
                break

    # Step 5: Sync function sym_name to reference graph name
    with conv_m.module.context:
        fn.op.attributes["sym_name"] = StringAttr.get(ref_g.name)

    conv_m.module.operation.verify()

    final_in = [
        (x.name, str(np.dtype(x.type.np_dtype)), tuple(int(d) for d in x.type.shape))
        for x in fn.flatten_inputs
    ]
    expected_in = [
        (x.name, str(np.dtype(x.type.np_dtype)), tuple(int(d) for d in x.type.dims))
        for x in ref_g.flatten_inputs
    ]
    final_out = [
        (x.name, str(np.dtype(x.type.np_dtype)), tuple(int(d) for d in x.type.shape))
        for x in fn.flatten_outputs
    ]
    expected_out = [
        (x.name, str(np.dtype(x.type.np_dtype)), tuple(int(d) for d in x.type.dims))
        for x in ref_g.flatten_outputs
    ]

    return {
        "ref_hbm": ref_hbm_path,
        "ref_toolkit_version": str(getattr(ref_hbm, "toolkit_version", "unknown")),
        "graph_name": ref_g.name,
        "erased_dead_inputs": erased_dead_inputs,
        "peeled_inputs": peeled_inputs,
        "peeled_outputs": peeled_outputs,
        "exact_input_match": final_in == expected_in,
        "exact_output_match": final_out == expected_out,
        "final_inputs": [{"name": n, "dtype": d, "shape": list(s)} for n, d, s in final_in],
        "final_outputs": [{"name": n, "dtype": d, "shape": list(s)} for n, d, s in final_out],
    }


# ---------------------------------------------------------------------------
# 2. Adaptive MemorySpace & Fine-Grained L1M Block Partitioning
# ---------------------------------------------------------------------------
_J6M_MARCH_TOKENS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga"})


def _is_j6m_march(march: Optional[str]) -> bool:
    norm = (march or "").strip().lower()
    return norm in _J6M_MARCH_TOKENS or norm.startswith(("nash-m", "nash_m", "b30g2", "b30ga"))


def choose_adaptive_hpc_memory(
    max_l2m_bytes: Optional[int],
    march: Optional[str] = None,
    whole_chip_l2m_mb: Optional[float] = None,
) -> str:
    """Select effective HpcInfo MemorySpace string given `max_l2m_size` / chip constraint.

    Under `max_l2m_size == 0` (standard OTA2.2 multi-model deployment) or on J6M
    (`nash-m` / `b30g2`, which has no physical L2M), binding `MemorySpace.L2M` is
    invalid/ignored by `b30-opt`; `MemorySpace.L1M` keeps intermediate tiles resident
    in on-chip L1M SRAM (`god-lidar` `lidar_neck.blocks`: `-22.9 us`).
    """
    if whole_chip_l2m_mb is not None and float(whole_chip_l2m_mb) <= 0.0:
        return "L1M"
    if march is not None and _is_j6m_march(march):
        return "L1M"
    if max_l2m_bytes is not None and max_l2m_bytes <= 0:
        return "L1M"
    return "L2M"


def _is_safe_quantized_cross_edge(val: Value, prod_op: Operation, ext_users: Sequence[Operation]) -> bool:
    """Return True if `val` can cross an `hbir.fusion` / `hbdk.fusion` block boundary
    without breaking downstream HBDK `convert()` fixed-point scale propagation.

    Fixes `e2e_dt_3in1` `bev_encoder.god` `convert()` crash (`native::Conv2dNHWCNoBias`
    weight/input type mismatch) caused by splitting `qnt.const_fake_quant -> [relu /
    pad / 6D pixel_shuffle] -> hbir.conv` across two `HpcContext` blocks.
    """
    ty_s = str(val.type).lower()
    if any(tok in ty_s for tok in ("f16", "si8", "ui8", "si16", "ui16", "si32", "ui32", "si64", "i1", "!qnt.")):
        return True
    qnt_ops = {"qnt.const_fake_quant", "qnt.quantize", "qnt.barrier"}
    if prod_op.name in qnt_ops:
        return True
    if all(u.name in qnt_ops for u in ext_users):
        return True
    return False


def _has_unquantized_cross_boundary_edge(
    left_idxs: Sequence[int],
    right_ops_set: Set[Operation],
    ops: Sequence[Operation],
) -> bool:
    """Check whether any op in `left_idxs` feeds `right_ops_set` via an unquantized f32 edge."""
    for idx in left_idxs:
        prod_op = ops[idx]
        for res in prod_op.results:
            ext_users = [u.owner for u in res.uses if u.owner in right_ops_set]
            if ext_users and not _is_safe_quantized_cross_edge(res, prod_op, ext_users):
                return True
    return False


def partition_into_l1m_blocks(
    op_indices: Sequence[int],
    ops: Sequence[Operation],
    max_convs_per_block: int = DEFAULT_MAX_CONVS_PER_BLOCK,
    enforce_quant_safe_boundaries: bool = True,
) -> List[List[int]]:
    """Split a large 4D Conv region (e.g. 56-109 Convs) into L1M-friendly sub-blocks.

    Avoids Mega-HPC anti-patterns where forcing 50+ Convs into a single `HpcContext`
    causes L1M eviction and breaks async DMA/TAE overlap (`god-lidar` `bev_encoder`
    `+48.6 us` regression). Filters out pure constant ops (`wrap_region` hoists each
    block's exact constant chain automatically), groups by PyTorch sub-block dot-prefix,
    caps each sub-block at `max_convs_per_block` convolutions, and enforces quantized
    cross-block edge safety so `qnt.const_fake_quant -> [pad/relu/6D pixel_shuffle] -> conv`
    chains are never severed across `hbdk.fusion` boundaries.
    """
    if not op_indices:
        return []
    memo_const: Dict[Value, bool] = {}
    conv_names = {"hbir.conv", "hbir.conv2d", "hbir.convtranspose"}
    sorted_idxs = [
        i
        for i in sorted(op_indices)
        if not (len(ops[i].results) == 1 and _is_pure_const_val(ops[i].results[0], memo_const))
    ]
    if not sorted_idxs:
        return []
    total_convs = sum(1 for i in sorted_idxs if ops[i].name in conv_names)
    if total_convs <= max_convs_per_block:
        return [sorted_idxs]

    raw_blocks: List[List[int]] = []
    cur_block: List[int] = []
    cur_convs = 0
    prev_subkey: Optional[str] = None

    for idx in sorted_idxs:
        op = ops[idx]
        mod = _parse_mod_from_loc(op)
        parts = mod.split(".") if mod else []
        subkey = ".".join(parts[: min(len(parts), 5)]) if parts else ""
        is_conv = op.name in conv_names

        boundary_change = (
            prev_subkey is not None
            and subkey != ""
            and subkey != prev_subkey
            and cur_convs >= max(4, max_convs_per_block // 2)
        )
        cap_reached = cur_convs >= max_convs_per_block and is_conv

        if cur_block and (boundary_change or cap_reached):
            raw_blocks.append(cur_block)
            cur_block = []
            cur_convs = 0

        cur_block.append(idx)
        if is_conv:
            cur_convs += 1
        if subkey:
            prev_subkey = subkey

    if cur_block:
        if raw_blocks and sum(1 for i in cur_block if ops[i].name in conv_names) < 2:
            raw_blocks[-1].extend(cur_block)
        else:
            raw_blocks.append(cur_block)

    if not enforce_quant_safe_boundaries or len(raw_blocks) <= 1:
        return raw_blocks

    # Post-pass: peel back or merge cuts that sever `qnt.const_fake_quant -> [pad/relu/pixel_shuffle] -> conv`
    safe_blocks: List[List[int]] = []
    for bi, blk in enumerate(raw_blocks):
        if not safe_blocks:
            safe_blocks.append(list(blk))
            continue
        prev = safe_blocks[-1]
        later_ops = {ops[k] for b_after in raw_blocks[bi:] for k in b_after}
        peeled: List[int] = []
        max_peel = min(20, max(0, len(prev) - 4))
        while (
            len(peeled) < max_peel
            and sum(1 for k in prev if ops[k].name in conv_names) >= 2
            and _has_unquantized_cross_boundary_edge(prev, later_ops | {ops[k] for k in peeled}, ops)
        ):
            cand_idx = prev[-1]
            if ops[cand_idx].name in conv_names and sum(1 for k in prev if ops[k].name in conv_names) <= 2:
                break
            peeled.append(prev.pop())

        if _has_unquantized_cross_boundary_edge(prev, later_ops | {ops[k] for k in peeled}, ops):
            prev.extend(reversed(peeled))
            prev.extend(blk)
        else:
            peeled.reverse()
            safe_blocks.append(peeled + list(blk))

    return safe_blocks


# ---------------------------------------------------------------------------
# 3. Read-Only Opportunity Scanner (G1 / G2 / G4) for `scan_and_slice_bc.py`
# ---------------------------------------------------------------------------
def _unwrap_shared_input(val: Value) -> Tuple[Value, Tuple[Any, ...], Value]:
    """Trace upstream through single-input NCHW->NHWC transpose and scalar `const_fake_quant`.

    Returns `(root_val, adapter_signature, immediate_nhwc_or_linear_input_val)`.
    """
    chain: List[Any] = []
    cur = val
    for _ in range(4):
        ow = cur.owner
        if not isinstance(ow, Operation):
            break
        if ow.name == "hbir.transpose" and len(ow.operands) == 1:
            dims = _int_list_attr(ow, "dims")
            if dims == NCHW_TO_NHWC_DIMS:
                chain.append(("tr_nchw2nhwc",))
                cur = ow.operands[0]
                continue
        if _is_scalar_fq(ow) and len(ow.operands) == 1:
            chain.append(("fq", _fq_signature(ow)))
            cur = ow.operands[0]
            continue
        break
    return cur, tuple(chain), val


def _extract_conv1x1_weight_fq(conv_op: Operation) -> Optional[Tuple[Value, int, int, Tuple[str, ...]]]:
    """Verify `w_const -> w_fq (axis=0) -> w_tr ([0,2,3,1] or [0,3,2,1])` feeding a 1x1 `hbir.conv`.

    Returns `(wfq_val_oihw, out_ch, in_ch, wfq_quant_hyperparams)` if eligible.
    """
    if conv_op.name != "hbir.conv" or len(conv_op.operands) not in (2, 3):
        return None
    attrs = {na.name: str(na.attr) for na in conv_op.attributes}
    if (
        "true" not in attrs.get("channelLast", "true").lower()
        or _int_list_attr(conv_op, "stride") != [1, 1]
        or _int_list_attr(conv_op, "pad") != [0, 0, 0, 0]
        or _int_list_attr(conv_op, "dilation") != [1, 1]
        or IntegerAttr(conv_op.attributes["groupNum"]).value != 1
    ):
        return None

    w_val = conv_op.operands[1]
    w_ty = w_val.type
    if not isinstance(w_ty, RankedTensorType) or w_ty.rank != 4:
        return None
    w_sh = list(w_ty.shape)
    if w_sh[1] != 1 or w_sh[2] != 1:
        return None

    w_tr = w_val.owner
    if not isinstance(w_tr, Operation) or w_tr.name != "hbir.transpose":
        return None
    if _int_list_attr(w_tr, "dims") not in CONV_WEIGHT_TRANSPOSE_DIMS:
        return None

    wfq_val = w_tr.operands[0]
    wfq_op = wfq_val.owner
    if not isinstance(wfq_op, Operation) or not _is_channel0_weight_fq(wfq_op):
        return None
    wfq_sh = list(wfq_val.type.shape)
    if wfq_sh != [w_sh[0], w_sh[3], 1, 1]:
        return None
    w_const = wfq_op.operands[0].owner
    if not isinstance(w_const, Operation) or w_const.name != "hbir.constant":
        return None

    if len(conv_op.operands) == 3:
        b_op = conv_op.operands[2].owner
        if not isinstance(b_op, Operation) or _extract_constant_f32_1d(b_op, w_sh[0]) is None:
            return None

    wfq_attrs = {na.name: str(na.attr) for na in wfq_op.attributes}
    hyper = (wfq_attrs.get("bits", ""), wfq_attrs.get("narrowRange", ""), wfq_attrs.get("dtype", ""))
    return wfq_val, w_sh[0], w_sh[3], hyper


def _extract_linear_weight_fq(lin_op: Operation) -> Optional[Tuple[Value, int, int, Tuple[str, ...]]]:
    """Verify `w_const -> w_fq (axis=0) [-> optional 4D-to-2D hbir.reshape]` feeding `hbir.linear`."""
    if lin_op.name != "hbir.linear" or len(lin_op.operands) not in (2, 3):
        return None
    in_ty = lin_op.operands[0].type
    w_val = lin_op.operands[1]
    w_ty = w_val.type
    if not (isinstance(in_ty, RankedTensorType) and isinstance(w_ty, RankedTensorType)):
        return None
    if in_ty.rank < 2 or w_ty.rank != 2:
        return None
    out_ch, in_ch = list(w_ty.shape)

    w_owner = w_val.owner
    wfq_op: Optional[Operation] = None
    weight_rank_tag = "2d"
    if isinstance(w_owner, Operation) and _is_channel0_weight_fq(w_owner):
        wfq_op = w_owner
    elif (
        isinstance(w_owner, Operation)
        and w_owner.name == "hbir.reshape"
        and len(w_owner.operands) == 1
        and isinstance(w_owner.operands[0].owner, Operation)
        and _is_channel0_weight_fq(w_owner.operands[0].owner)
    ):
        cand_fq = w_owner.operands[0].owner
        fq_ty = cand_fq.results[0].type
        if isinstance(fq_ty, RankedTensorType) and list(fq_ty.shape) == [out_ch, in_ch, 1, 1]:
            wfq_op = cand_fq
            weight_rank_tag = "4d_reshape"

    if wfq_op is None:
        return None
    w_const = wfq_op.operands[0].owner
    if not isinstance(w_const, Operation) or w_const.name != "hbir.constant":
        return None
    if len(lin_op.operands) == 3:
        b_op = lin_op.operands[2].owner
        if not isinstance(b_op, Operation) or _extract_constant_f32_1d(b_op, out_ch) is None:
            return None
    wfq_attrs = {str(na.name): str(na.attr) for na in wfq_op.attributes}
    hyper = (
        weight_rank_tag,
        wfq_attrs.get("bits", ""),
        wfq_attrs.get("narrowRange", ""),
        wfq_attrs.get("dtype", ""),
        wfq_attrs.get("illegal", ""),
    )
    return w_val, out_ch, in_ch, hyper


def _chunk_sibling_items(
    items: Sequence[Any],
    out_ch_getter,
    max_out_channels: int,
    min_group_size: int = MIN_SIBLING_BRANCHES,
) -> List[List[Any]]:
    """Greedily partition sibling branches into chunks with `sum(out_c) <= max_out_channels`."""
    chunks: List[List[Any]] = []
    cur: List[Any] = []
    cur_c = 0
    for it in items:
        oc = int(out_ch_getter(it))
        if oc > max_out_channels:
            if len(cur) >= min_group_size:
                chunks.append(cur)
            cur = []
            cur_c = 0
            continue
        if cur and cur_c + oc > max_out_channels:
            if len(cur) >= min_group_size:
                chunks.append(cur)
            cur = [it]
            cur_c = oc
        else:
            cur.append(it)
            cur_c += oc
    if len(cur) >= min_group_size:
        chunks.append(cur)
    return chunks


def _build_static_fused_linear_weight(
    items: Sequence[Tuple[int, Operation, Value, int, int]],
    total_c: int,
    in_ch: int,
    f32_ty,
) -> Optional[Value]:
    """Synthesize a single static `hbir.constant -> qnt.const_fake_quant(axis=0) [-> hbir.reshape]`
    weight chain for fused `hbir.linear` branches, avoiding runtime `hbir.concat`.
    """
    w_arrays: List[np.ndarray] = []
    min_attrs: List[Any] = []
    max_attrs: List[Any] = []
    first_wfq: Optional[Operation] = None
    first_reshape: Optional[Operation] = None
    is_4d: Optional[bool] = None

    for _, _, w_val, out_c, _ in items:
        w_ow = w_val.owner
        if not isinstance(w_ow, Operation):
            return None
        if w_ow.name == "hbir.reshape":
            cur_4d = True
            if first_reshape is None:
                first_reshape = w_ow
            wfq_op = w_ow.operands[0].owner
        else:
            cur_4d = False
            wfq_op = w_ow
        if is_4d is None:
            is_4d = cur_4d
        elif is_4d != cur_4d:
            return None
        if not isinstance(wfq_op, Operation) or wfq_op.name != "qnt.const_fake_quant":
            return None
        if first_wfq is None:
            first_wfq = wfq_op
        w_const = wfq_op.operands[0].owner
        if not isinstance(w_const, Operation) or w_const.name != "hbir.constant":
            return None
        try:
            arr = np.array(w_const.attributes["values"], dtype=np.float32)
            mns = list(wfq_op.attributes["min"])
            mxs = list(wfq_op.attributes["max"])
        except Exception:
            return None
        expected_sh = [out_c, in_ch, 1, 1] if cur_4d else [out_c, in_ch]
        if list(arr.shape) != expected_sh:
            return None
        if len(mns) == 1:
            mns = mns * out_c
        if len(mxs) == 1:
            mxs = mxs * out_c
        if len(mns) != out_c or len(mxs) != out_c:
            return None
        w_arrays.append(arr)
        min_attrs.extend(mns)
        max_attrs.extend(mxs)

    if first_wfq is None or is_4d is None:
        return None

    w_cat_np = np.ascontiguousarray(np.concatenate(w_arrays, axis=0), dtype=np.float32)
    w_const_new = hbir.constant(w_cat_np)
    w_const_val = getattr(w_const_new, "value", w_const_new)

    i64_ty = IntegerType.get_signless(64)
    wfq_attrs = {str(na.name): na.attr for na in first_wfq.attributes}
    wfq_attrs["axis"] = IntegerAttr.get(i64_ty, 0)
    wfq_attrs["min"] = ArrayAttr.get(min_attrs)
    wfq_attrs["max"] = ArrayAttr.get(max_attrs)
    wfq_shape = [total_c, in_ch, 1, 1] if is_4d else [total_c, in_ch]
    wfq_new = Operation.create(
        "qnt.const_fake_quant",
        results=[RankedTensorType.get(wfq_shape, f32_ty)],
        operands=[w_const_val],
        attributes=wfq_attrs,
        loc=first_wfq.location,
    )
    if not is_4d:
        return wfq_new.results[0]

    r_attrs = {str(na.name): na.attr for na in first_reshape.attributes} if first_reshape is not None else {}
    r_attrs["shape"] = ArrayAttr.get([IntegerAttr.get(i64_ty, total_c), IntegerAttr.get(i64_ty, in_ch)])
    r_new = Operation.create(
        "hbir.reshape",
        results=[RankedTensorType.get([total_c, in_ch], f32_ty)],
        operands=[wfq_new.results[0]],
        attributes=r_attrs,
        loc=(first_reshape or first_wfq).location,
    )
    return r_new.results[0]


def _classify_branch_output_quant(op: Operation) -> Tuple[str, Optional[Tuple[str, ...]]]:
    """Classify whether a Conv/Linear output is fused with an integer activation `const_fake_quant`.

    Why this matters for strict E0 Bit-Exactness:
      - Branches without a trailing `qnt.const_fake_quant` (feeding `func.return`,
        `hbir.cast_type(f16)`, float ops) OR branches sharing the EXACT SAME trailing
        scalar `qnt.const_fake_quant` signature fuse with 100% 0-byte Bit-Exactness (E0).
      - Branches with DIFFERENT trailing `qnt.const_fake_quant` scales would shift
        per-branch TAE int32->int8 requantization to f16 + VPU quantize (±1 LSB -> E1).
    """
    res = op.results[0]
    uses = list(res.uses)
    if len(uses) == 1 and uses[0].owner.name == "hbir.transpose":
        tr_op = uses[0].owner
        if _int_list_attr(tr_op, "dims") == NHWC_TO_NCHW_DIMS:
            uses = list(tr_op.results[0].uses)

    fq_sigs = {_fq_signature(u.owner) for u in uses if _is_scalar_fq(u.owner)}
    if not fq_sigs:
        return "no_out_fq", None
    if len(fq_sigs) == 1 and all(_is_scalar_fq(u.owner) for u in uses):
        return "single_out_fq", next(iter(fq_sigs))
    return "mixed_out_fq", None


def _feeds_decomposed_sdpa(lin_op: Operation, protect_attention_qkv: bool = True) -> bool:
    """Protect Q/K/V projections directly feeding decomposed Attention SDPA so HBDK Flash-SDPA stays intact.

    When `protect_attention_qkv=False`, allows fusing projections separated from SDPA by
    intermediate normalization (`hbir.layernorm`) + RoPE arithmetic (e.g. DiT `to_q` + `to_kv`),
    while still blocking projections directly feeding `hbir.matmul` / `hbir.softmax`.
    """
    frontier = [lin_op]
    visited: Set[Operation] = set()
    for _ in range(5):
        nxt: List[Operation] = []
        for cur in frontier:
            for r in cur.results:
                for u in r.uses:
                    ow = u.owner
                    if ow in visited:
                        continue
                    visited.add(ow)
                    if ow.name in ("hbir.matmul", "hbir.softmax"):
                        return True
                    if not protect_attention_qkv and ow.name == "hbir.layernorm":
                        continue
                    if protect_attention_qkv and (
                        "attn" in _parse_mod_from_loc(ow).lower()
                        or "attention" in _parse_mod_from_loc(ow).lower()
                    ):
                        if ow.name in ("hbir.reshape", "hbir.transpose"):
                            return True
                    nxt.append(ow)
        frontier = nxt
    return False


def _match_resize2d_to_conv1x1(conv_op: Operation, pos_of: Dict[Operation, int]) -> Optional[Dict[str, Any]]:
    """Match an upsampling `hbir.resize2d -> (optional transpose+fq+transpose) -> 1x1 hbir.conv` site."""
    w_info = _extract_conv1x1_weight_fq(conv_op)
    if w_info is None:
        return None
    _, out_ch, in_ch, _ = w_info
    if out_ch > in_ch:
        return None

    cur_val = conv_op.operands[0]
    mid_fq_op: Optional[Operation] = None
    visited_inter: List[Operation] = []

    for _ in range(4):
        ow = cur_val.owner
        if not isinstance(ow, Operation) or len(list(cur_val.uses)) != 1:
            return None
        if ow.name == "hbir.resize2d":
            in_sh = list(ow.operands[0].type.shape)
            out_sh = list(ow.results[0].type.shape)
            if len(in_sh) != 4 or len(out_sh) != 4:
                return None
            in_hw = in_sh[1] * in_sh[2]
            out_hw = out_sh[1] * out_sh[2]
            if out_hw <= in_hw:
                return None
            # Verify no intermediate op has external consumers
            if any(len(list(iop.results[0].uses)) != 1 for iop in visited_inter):
                return None
            mac_ratio = (in_hw / max(out_hw, 1))
            return {
                "resize_op": ow,
                "resize_idx": pos_of.get(ow, -1),
                "conv_op": conv_op,
                "conv_idx": pos_of.get(conv_op, -1),
                "mid_fq_op": mid_fq_op,
                "in_hw": [in_sh[1], in_sh[2]],
                "out_hw": [out_sh[1], out_sh[2]],
                "in_ch": in_ch,
                "out_ch": out_ch,
                "mac_saving_pct": round(100.0 * (1.0 - mac_ratio), 1),
                "mod": _parse_mod_from_loc(conv_op) or _parse_mod_from_loc(ow),
            }
        if ow.name == "hbir.transpose" and len(ow.operands) == 1:
            dims = _int_list_attr(ow, "dims")
            if dims in (NCHW_TO_NHWC_DIMS, NHWC_TO_NCHW_DIMS):
                visited_inter.append(ow)
                cur_val = ow.operands[0]
                continue
        if _is_scalar_fq(ow) and len(ow.operands) == 1 and mid_fq_op is None:
            mid_fq_op = ow
            visited_inter.append(ow)
            cur_val = ow.operands[0]
            continue
        return None
    return None


def scan_graph_optimization_opportunities(
    module,
    max_conv_out_channels: int = DEFAULT_MAX_FUSED_OUT_CHANNELS,
    max_linear_out_channels: int = DEFAULT_MAX_FUSED_LINEAR_OUT_CHANNELS,
    protect_attention_qkv: bool = True,
) -> Dict[str, Any]:
    """Non-destructively scan a pre-convert QAT HBIR `.bc` for local layout/projection hints.
    Note: Standalone algebraic equivalence passes now live in `bpu-qat-bc-equiv-opt`.
    """
    ops = list(module.functions[0].op.regions[0].blocks[0].operations)
    pos_of = {op: i for i, op in enumerate(ops)}

    conv_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, int]]] = collections.defaultdict(list)
    lin_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, int]]] = collections.defaultdict(list)
    g2_inverse_transposes = 0
    g2_redundant_fqs = 0
    g2_identity_reshapes = 0
    g2_f16_full_range_clips = 0
    g4_sites: List[Dict[str, Any]] = []

    for idx, op in enumerate(ops):
        # G1 Conv1x1 check
        c_info = _extract_conv1x1_weight_fq(op)
        if c_info is not None:
            _, out_ch, in_ch, hyper = c_info
            root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
            okind, osig = _classify_branch_output_quant(op)
            if okind != "mixed_out_fq":
                key = (root_val, ipath, in_ch, hyper, okind, osig)
                conv_buckets[key].append((idx, op, out_ch))

        # G1 Linear check (supporting 4D->2D reshape weights)
        l_info = _extract_linear_weight_fq(op)
        if l_info is not None and not _feeds_decomposed_sdpa(op, protect_attention_qkv=protect_attention_qkv):
            _, out_ch, in_ch, hyper = l_info
            root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
            okind, osig = _classify_branch_output_quant(op)
            if okind != "mixed_out_fq":
                key = (root_val, ipath, in_ch, hyper, okind, osig)
                lin_buckets[key].append((idx, op, out_ch))

        # G2 / G2+ Redundant Transpose / FakeQuant / Reshape / f16 full-range Clip checks
        if op.name == "hbir.transpose" and len(op.operands) == 1:
            up = op.operands[0].owner
            if isinstance(up, Operation) and up.name == "hbir.transpose" and len(up.operands) == 1:
                d1 = _int_list_attr(up, "dims")
                d2 = _int_list_attr(op, "dims")
                if len(d1) == len(d2) and [d1[d] for d in d2] == list(range(len(d1))):
                    g2_inverse_transposes += 1
        elif op.name == "qnt.const_fake_quant" and len(op.operands) == 1:
            up = op.operands[0].owner
            if isinstance(up, Operation) and up.name == "qnt.const_fake_quant":
                if _fq_signature(op) == _fq_signature(up):
                    g2_redundant_fqs += 1
        elif op.name == "hbir.reshape" and len(op.operands) == 1 and op.results:
            if op.operands[0].type == op.results[0].type:
                g2_identity_reshapes += 1
        elif op.name == "hbir.clip" and len(op.operands) == 1 and "xf16>" in str(op.operands[0].type):
            attrs_s = {str(na.name): str(na.attr) for na in op.attributes}
            if "-6.5504" in attrs_s.get("min", "") and "6.5504" in attrs_s.get("max", ""):
                g2_f16_full_range_clips += 1

        # G4 Resize2d -> Conv1x1 check
        site = _match_resize2d_to_conv1x1(op, pos_of)
        if site is not None:
            g4_sites.append({
                "resize_idx": site["resize_idx"],
                "conv_idx": site["conv_idx"],
                "in_hw": site["in_hw"],
                "out_hw": site["out_hw"],
                "in_ch": site["in_ch"],
                "out_ch": site["out_ch"],
                "mac_saving_pct": site["mac_saving_pct"],
                "mod": site["mod"],
            })

    g1_conv_groups = []
    for raw_items in conv_buckets.values():
        for items in _chunk_sibling_items(raw_items, lambda x: x[2], max_conv_out_channels):
            sample_op = items[0][1]
            g1_conv_groups.append({
                "branch_count": len(items),
                "op_indices": [x[0] for x in items],
                "out_channels": [x[2] for x in items],
                "total_out_ch": sum(x[2] for x in items),
                "input_shape": list(sample_op.operands[0].type.shape),
                "mod_sample": _parse_mod_from_loc(sample_op),
            })

    g1_linear_groups = []
    for raw_items in lin_buckets.values():
        for items in _chunk_sibling_items(raw_items, lambda x: x[2], max_linear_out_channels):
            sample_op = items[0][1]
            g1_linear_groups.append({
                "branch_count": len(items),
                "op_indices": [x[0] for x in items],
                "out_channels": [x[2] for x in items],
                "total_out_ch": sum(x[2] for x in items),
                "input_shape": list(sample_op.operands[0].type.shape),
                "mod_sample": _parse_mod_from_loc(sample_op),
            })

    return {
        "g1_conv1x1_group_count": len(g1_conv_groups),
        "g1_conv1x1_branches_saved": sum(g["branch_count"] - 1 for g in g1_conv_groups),
        "g1_conv1x1_groups": g1_conv_groups,
        "g1_linear_group_count": len(g1_linear_groups),
        "g1_linear_branches_saved": sum(g["branch_count"] - 1 for g in g1_linear_groups),
        "g1_linear_groups": g1_linear_groups,
        "g2_inverse_transpose_pairs": g2_inverse_transposes,
        "g2_redundant_fq_count": g2_redundant_fqs,
        "g2_identity_reshape_count": g2_identity_reshapes,
        "g2_f16_full_range_clip_count": g2_f16_full_range_clips,
        "g4_resize_conv1x1_count": len(g4_sites),
        "g4_resize_conv1x1_sites": g4_sites,
    }


# ---------------------------------------------------------------------------
# 4. Pass G1 (E0 Bit-Exact): Fuse Sibling 1x1 Convs & Linears
# ---------------------------------------------------------------------------
def fuse_sibling_1x1_convs_and_linears(
    module,
    min_group_size: int = MIN_SIBLING_BRANCHES,
    max_total_out_channels: int = DEFAULT_MAX_FUSED_OUT_CHANNELS,
    max_linear_out_channels: int = DEFAULT_MAX_FUSED_LINEAR_OUT_CHANNELS,
    fuse_conv: bool = True,
    fuse_linear: bool = True,
    allow_e1_mixed_out_fq: bool = False,
    protect_attention_qkv: bool = True,
) -> Dict[str, Any]:
    """Horizontally fuse sibling `1x1 hbir.conv` and `hbir.linear` branches sharing an input.

    Safety & Dominance Invariants:
      - By default (`allow_e1_mixed_out_fq=False`), ONLY fuses branches that either
        have no immediate output activation `const_fake_quant` OR share the exact
        same scalar output `const_fake_quant`, guaranteeing 100% E0 Bit-Exactness.
      - Synthesizes single static `hbir.constant -> qnt.const_fake_quant(axis=0) [-> hbir.reshape]`
        weights for `hbir.linear` fusions so no runtime `hbir.concat` is emitted.
      - Greedily chunks large sibling sets to `max_total_out_channels` / `max_linear_out_channels`
        instead of dropping the whole bucket.
    """
    assert_pre_convert_qat_bc(module)
    fn = module.functions[0]
    block = fn.op.regions[0].blocks[0]
    ops = list(block.operations)
    ret_op = ops[-1]
    if ret_op.name != "func.return":
        raise RuntimeError(f"Expected func.return terminator, got {ret_op.name}")

    conv_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, Value, int, int]]] = collections.defaultdict(list)
    lin_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, Value, int, int]]] = collections.defaultdict(list)

    for idx, op in enumerate(ops[:-1]):
        if all(len(list(r.uses)) == 0 for r in op.results):
            continue
        if fuse_conv:
            c_info = _extract_conv1x1_weight_fq(op)
            if c_info is not None:
                wfq_val, out_ch, in_ch, hyper = c_info
                root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
                okind, osig = _classify_branch_output_quant(op)
                if okind != "mixed_out_fq":
                    quant_bucket = ("e1_any",) if allow_e1_mixed_out_fq else (okind, osig)
                    key = (root_val, ipath, in_ch, hyper, quant_bucket)
                    conv_buckets[key].append((idx, op, wfq_val, out_ch, in_ch))

        if fuse_linear:
            l_info = _extract_linear_weight_fq(op)
            if l_info is not None and not _feeds_decomposed_sdpa(op, protect_attention_qkv=protect_attention_qkv):
                wfq_val, out_ch, in_ch, hyper = l_info
                root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
                okind, osig = _classify_branch_output_quant(op)
                if okind != "mixed_out_fq":
                    quant_bucket = ("e1_any",) if allow_e1_mixed_out_fq else (okind, osig)
                    key = (root_val, ipath, in_ch, hyper, quant_bucket)
                    lin_buckets[key].append((idx, op, wfq_val, out_ch, in_ch))

    fused_conv_groups = 0
    fused_conv_branches = 0
    fused_linear_groups = 0
    fused_linear_branches = 0
    pos_of = {op: i for i, op in enumerate(block.operations)}

    ctx = module.module.context
    with ctx:
        f32 = F32Type.get()

        # Execute 1x1 Conv horizontal fusions at `first_op` (dominating all branch consumers!)
        for raw_items in conv_buckets.values():
            for items in _chunk_sibling_items(raw_items, lambda x: x[3], max_total_out_channels, min_group_size):
                total_c = sum(x[3] for x in items)
                first_op = items[0][1]
                in_nhwc = first_op.operands[0]
                in_sh = list(in_nhwc.type.shape)
                n_dim, h_dim, w_dim, in_ch = in_sh
                wfq_vals = [x[2] for x in items]
                for wv in wfq_vals:
                    _hoist_const_chain_before(wv, first_op, pos_of)

                has_any_bias = any(len(x[1].operands) == 3 for x in items)
                bias_parts: List[np.ndarray] = []
                if has_any_bias:
                    for _, cop, _, out_c, _ in items:
                        if len(cop.operands) == 3:
                            b_arr = _extract_constant_f32_1d(cop.operands[2].owner, out_c)
                            bias_parts.append(b_arr if b_arr is not None else np.zeros(out_c, dtype=np.float32))
                        else:
                            bias_parts.append(np.zeros(out_c, dtype=np.float32))

                with first_op.location, InsertionPoint(first_op):
                    wf_cat = hbir.concat(
                        wfq_vals,
                        dim=0,
                        output_type=RankedTensorType.get([total_c, in_ch, 1, 1], f32),
                    )
                    wf_tr = hbir.transpose(wf_cat, [0, 2, 3, 1])
                    bias_val = hbir.constant(np.concatenate(bias_parts, axis=0)) if has_any_bias else None
                    conv_kwargs: Dict[str, Any] = {
                        "stride": (1, 1),
                        "pad": (0, 0, 0, 0),
                        "dilation": (1, 1),
                        "output_type": RankedTensorType.get([n_dim, h_dim, w_dim, total_c], f32),
                    }
                    if bias_val is not None:
                        conv_kwargs["bias"] = bias_val
                    fused_out = hbir.conv(in_nhwc, wf_tr, **conv_kwargs)

                    c_offset = 0
                    for _, cop, _, out_c, _ in items:
                        c_next = c_offset + out_c
                        sl_nhwc = hbir.slice(
                            fused_out,
                            [0, 0, 0, c_offset],
                            [n_dim, h_dim, w_dim, c_next],
                            [1, 1, 1, 1],
                            output_type=RankedTensorType.get([n_dim, h_dim, w_dim, out_c], f32),
                        )
                        sl_val = getattr(sl_nhwc, "value", sl_nhwc)
                        uses = list(cop.results[0].uses)
                        if (
                            len(uses) == 1
                            and uses[0].owner.name == "hbir.transpose"
                            and _int_list_attr(uses[0].owner, "dims") == NHWC_TO_NCHW_DIMS
                        ):
                            old_tr = uses[0].owner
                            sl_nchw = hbir.transpose(
                                sl_nhwc,
                                [0, 3, 1, 2],
                                output_type=RankedTensorType.get([n_dim, out_c, h_dim, w_dim], f32),
                            )
                            old_tr.results[0].replace_all_uses_with(getattr(sl_nchw, "value", sl_nchw))
                        else:
                            cop.results[0].replace_all_uses_with(sl_val)
                        c_offset = c_next

                fused_conv_groups += 1
                fused_conv_branches += len(items)

        # Execute Linear horizontal fusions
        for raw_items in lin_buckets.values():
            for items in _chunk_sibling_items(raw_items, lambda x: x[3], max_linear_out_channels, min_group_size):
                total_c = sum(x[3] for x in items)
                first_op = items[0][1]
                in_val = first_op.operands[0]
                in_sh = list(in_val.type.shape)
                rank = len(in_sh)
                in_ch = in_sh[-1]
                wfq_vals = [x[2] for x in items]
                for wv in wfq_vals:
                    _hoist_const_chain_before(wv, first_op, pos_of)

                has_any_bias = any(len(x[1].operands) == 3 for x in items)
                bias_parts = []
                if has_any_bias:
                    for _, lop, _, out_c, _ in items:
                        if len(lop.operands) == 3:
                            b_arr = _extract_constant_f32_1d(lop.operands[2].owner, out_c)
                            bias_parts.append(b_arr if b_arr is not None else np.zeros(out_c, dtype=np.float32))
                        else:
                            bias_parts.append(np.zeros(out_c, dtype=np.float32))

                with first_op.location, InsertionPoint(first_op):
                    static_w = _build_static_fused_linear_weight(items, total_c, in_ch, f32)
                    if static_w is not None:
                        wf_cat = static_w
                    else:
                        wf_cat = hbir.concat(
                            wfq_vals,
                            dim=0,
                            output_type=RankedTensorType.get([total_c, in_ch], f32),
                        )
                    fused_sh = list(in_sh[:-1]) + [total_c]
                    if has_any_bias:
                        bias_val = hbir.constant(np.concatenate(bias_parts, axis=0))
                        fused_lin = hbir.linear(
                            in_val,
                            wf_cat,
                            bias=bias_val,
                            output_type=RankedTensorType.get(fused_sh, f32),
                        )
                    else:
                        fused_lin = hbir.linear(
                            in_val,
                            wf_cat,
                            output_type=RankedTensorType.get(fused_sh, f32),
                        )

                    c_offset = 0
                    prefix_zeros = [0] * (rank - 1)
                    prefix_ends = list(in_sh[:-1])
                    steps_ones = [1] * rank
                    for _, lop, _, out_c, _ in items:
                        c_next = c_offset + out_c
                        sl = hbir.slice(
                            fused_lin,
                            prefix_zeros + [c_offset],
                            prefix_ends + [c_next],
                            steps_ones,
                            output_type=RankedTensorType.get(prefix_ends + [out_c], f32),
                        )
                        lop.results[0].replace_all_uses_with(getattr(sl, "value", sl))
                        c_offset = c_next

                fused_linear_groups += 1
                fused_linear_branches += len(items)

    module.module.operation.verify()
    return {
        "fused_conv1x1_groups": fused_conv_groups,
        "fused_conv1x1_branches": fused_conv_branches,
        "fused_linear_groups": fused_linear_groups,
        "fused_linear_branches": fused_linear_branches,
    }


# ---------------------------------------------------------------------------
# 5. Pass G2 (E0 Bit-Exact): Eliminate Cancelling Transposes & Redundant FQ
# ---------------------------------------------------------------------------
def eliminate_redundant_transposes_and_fq(module) -> Dict[str, int]:
    """Bypass inverse `hbir.transpose` pairs, duplicate `qnt.const_fake_quant` ops,
    and no-op `hbir.reshape` ops without calling `op.erase()` on live overlay ops.
    """
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]
    bypassed_transposes = 0
    bypassed_fqs = 0
    bypassed_reshapes = 0

    changed = True
    while changed:
        changed = False
        for op in list(block.operations):
            if not op.results or len(list(op.results[0].uses)) == 0:
                continue
            if op.name == "hbir.transpose" and len(op.operands) == 1:
                up = op.operands[0].owner
                if isinstance(up, Operation) and up.name == "hbir.transpose" and len(up.operands) == 1:
                    d1 = _int_list_attr(up, "dims")
                    d2 = _int_list_attr(op, "dims")
                    if (
                        len(d1) == len(d2)
                        and [d1[d] for d in d2] == list(range(len(d1)))
                        and up.operands[0].type == op.results[0].type
                    ):
                        op.results[0].replace_all_uses_with(up.operands[0])
                        bypassed_transposes += 1
                        changed = True
            elif op.name == "qnt.const_fake_quant" and len(op.operands) == 1:
                up = op.operands[0].owner
                if isinstance(up, Operation) and up.name == "qnt.const_fake_quant":
                    if _fq_signature(op) == _fq_signature(up) and up.results[0].type == op.results[0].type:
                        op.results[0].replace_all_uses_with(up.results[0])
                        bypassed_fqs += 1
                        changed = True
            elif op.name == "hbir.reshape" and len(op.operands) == 1:
                if op.operands[0].type == op.results[0].type:
                    op.results[0].replace_all_uses_with(op.operands[0])
                    bypassed_reshapes += 1
                    changed = True

    module.module.operation.verify()
    return {
        "bypassed_inverse_transposes": bypassed_transposes,
        "bypassed_redundant_fqs": bypassed_fqs,
        "bypassed_identity_reshapes": bypassed_reshapes,
    }


_ALLOWED_HBTL_CAST_SIGNATURES = frozenset({
    "cast",
    "cast_type",
    "hbir::cast",
    "hbir::cast_type",
    "native::cast",
    "native::cast_type",
    "hbdk::cast",
    "hbdk::cast_type",
    "quant::cast",
    "quant::cast_type",
    "tensor::cast",
})


def _is_strict_hbtl_cast_call(call_op: Any) -> bool:
    """Strict allowlist check for `hbtl.call` pure dtype-cast ops (never bare `'to'` substring — F-02)."""
    attr_map: Dict[str, str] = {}
    for na in getattr(call_op, "attributes", ()) or ():
        name = str(getattr(na, "name", "") or "").strip()
        raw_val = str(getattr(na, "attr", "") or "").strip()
        cleaned = raw_val.strip().strip('"').strip("'").lstrip("@").strip()
        if '"' in raw_val:
            parts = raw_val.split('"')
            if len(parts) >= 2:
                cleaned = parts[1].strip().lstrip("@")
        attr_map[name.lower()] = cleaned.lower()

    for key in ("signature", "op_name", "opname", "callee", "kernel", "name", "func"):
        val = attr_map.get(key)
        if not val:
            continue
        base = val.split("(")[0].split("<")[0].strip()
        if base in _ALLOWED_HBTL_CAST_SIGNATURES:
            return True
        if "::" in base and base.split("::")[-1] in ("cast", "cast_type"):
            return True
    return False


def _create_vpu_cast_like(
    template: Any,
    template_attrs: Dict[str, Any],
    operand: Any,
    out_ty: Any,
    loc: Any,
    insert_before: Any,
) -> Any:
    """Instantiate a `b30vpu.unary_eltwise` CAST_TYPE op preserving template region structure (F-02)."""
    tmpl_regions = list(getattr(template, "regions", ()) or ())
    n_regions = len(tmpl_regions)
    for reg in tmpl_regions:
        if list(getattr(reg, "blocks", ()) or ()):
            raise ValueError(
                "Template b30vpu.unary_eltwise has a non-empty region; refusing unsafe post-convert cast synthesis."
            )
    with loc, InsertionPoint(insert_before):
        return Operation.create(
            "b30vpu.unary_eltwise",
            results=[out_ty],
            operands=[operand],
            attributes=dict(template_attrs),
            regions=n_regions,
        )


# ---------------------------------------------------------------------------
# 6. Pass G3 (E0 Bit-Exact): Replace Converted CPU `hbtl.call` Casts with VPU
# ---------------------------------------------------------------------------
def eliminate_converted_hbtl_casts(conv_m) -> Dict[str, int]:
    """Replace residual post-convert CPU `hbtl.call` numeric casts (e.g. `si16 -> si64 -> f32`
    on `others_head` or `f32 -> si32` on `parking-ar`) with BPU `b30vpu.unary_eltwise(CAST_TYPE)`.
    """
    body = conv_m.module.body.operations[0].regions[0].blocks[0]
    template: Optional[Operation] = None
    for op in body.operations:
        if str(op.name) == "b30vpu.unary_eltwise":
            attrs = {na.name: str(na.attr) for na in op.attributes}
            if "CAST_TYPE" in attrs.get("mode", ""):
                template = op
                break

    if template is None:
        return {"replaced_hbtl_cast_chains": 0, "replaced_single_hbtl_casts": 0}

    template_attrs = {na.name: na.attr for na in template.attributes}
    supported_scalars = {"si8", "ui8", "si16", "ui16", "si32", "f16", "f32"}
    replaced_chains = 0
    replaced_single = 0

    with conv_m.module.context:
        # First fold 2-hop CPU cast chains (e.g. si16 -> si64 -> f32)
        while True:
            progressed = False
            for op in list(body.operations):
                if str(op.name) != "hbtl.call" or len(op.operands) != 1 or len(op.results) != 1:
                    continue
                if not _is_strict_hbtl_cast_call(op):
                    continue
                in_ty = op.operands[0].type
                mid_ty = op.results[0].type
                if not (isinstance(in_ty, RankedTensorType) and isinstance(mid_ty, RankedTensorType)):
                    continue
                if list(in_ty.shape) != list(mid_ty.shape):
                    continue
                uses = [u.owner for u in op.results[0].uses]
                if len(uses) != 1 or str(uses[0].name) != "hbtl.call":
                    continue
                op2 = uses[0]
                if len(op2.operands) != 1 or len(op2.results) != 1:
                    continue
                if not _is_strict_hbtl_cast_call(op2):
                    continue
                out_ty = op2.results[0].type
                if not isinstance(out_ty, RankedTensorType) or list(out_ty.shape) != list(in_ty.shape):
                    continue
                src_el = str(in_ty.element_type)
                dst_el = str(out_ty.element_type)
                if src_el in supported_scalars and dst_el in supported_scalars and src_el != dst_el:
                    vpu_cast = _create_vpu_cast_like(
                        template, template_attrs, op.operands[0], out_ty, op2.location, op2
                    )
                    for u in list(op2.results[0].uses):
                        u.owner.operands[u.operand_number] = vpu_cast.results[0]
                    op2.erase()
                    op.erase()
                    replaced_chains += 1
                    progressed = True
                    break
            if not progressed:
                break

        # Next fold remaining single-hop CPU casts with identical tensor shape
        while True:
            progressed = False
            for op in list(body.operations):
                if str(op.name) != "hbtl.call" or len(op.operands) != 1 or len(op.results) != 1:
                    continue
                if not _is_strict_hbtl_cast_call(op):
                    continue
                in_ty = op.operands[0].type
                out_ty = op.results[0].type
                if not (isinstance(in_ty, RankedTensorType) and isinstance(out_ty, RankedTensorType)):
                    continue
                if list(in_ty.shape) != list(out_ty.shape):
                    continue
                src_el = str(in_ty.element_type)
                dst_el = str(out_ty.element_type)
                if src_el in supported_scalars and dst_el in supported_scalars and src_el != dst_el:
                    vpu_cast = _create_vpu_cast_like(
                        template, template_attrs, op.operands[0], out_ty, op.location, op
                    )
                    for u in list(op.results[0].uses):
                        u.owner.operands[u.operand_number] = vpu_cast.results[0]
                    op.erase()
                    replaced_single += 1
                    progressed = True
                    break
            if not progressed:
                break

    conv_m.module.operation.verify()
    return {
        "replaced_hbtl_cast_chains": replaced_chains,
        "replaced_single_hbtl_casts": replaced_single,
    }


# ---------------------------------------------------------------------------
# 7. Pass G4 (E1 Opt-In): Commute Upsampling `Resize2d -> 1x1 Conv`
# ---------------------------------------------------------------------------
def commute_resize2d_and_1x1_conv(module, max_sites: Optional[int] = None) -> Dict[str, Any]:
    """Move `1x1 hbir.conv(C_out <= C_in)` BEFORE upsampling `hbir.resize2d`.

    Mathematical Equivalence (E1):
      Bilinear/nearest interpolation is an affine convex combination of spatial
      pixels (`sum_k alpha_k = 1`). Because a `1x1` conv `y = W x + b` is affine
      across channels per pixel, `W (sum_k alpha_k x_k) + b == sum_k alpha_k (W x_k + b)`
      identically in real arithmetic, while cutting Conv MACs & VPU resize channels
      by `75%+` (e.g. `-155.8 us / -2.78%` on `static-common`). Fixed-point
      rounding order changes slightly (`cos >= 0.9999`), so this pass is gated behind
      explicit `--allow-e1`.
    """
    assert_pre_convert_qat_bc(module)
    fn = module.functions[0]
    block = fn.op.regions[0].blocks[0]
    ops = list(block.operations)
    pos_of = {op: i for i, op in enumerate(ops)}

    matched_sites: List[Dict[str, Any]] = []
    for op in ops[:-1]:
        site = _match_resize2d_to_conv1x1(op, pos_of)
        if site is not None:
            matched_sites.append(site)
            if max_sites is not None and len(matched_sites) >= max_sites:
                break

    rewritten: List[Dict[str, Any]] = []
    ctx = module.module.context
    with ctx:
        for site in matched_sites:
            resize_op: Operation = site["resize_op"]
            conv_op: Operation = site["conv_op"]
            mid_fq_op: Optional[Operation] = site["mid_fq_op"]

            low_nhwc = resize_op.operands[0]
            low_sh = list(low_nhwc.type.shape)
            high_sh = list(resize_op.results[0].type.shape)
            elem_ty = low_nhwc.type.element_type
            n_dim, h_in, w_in, c_in = low_sh
            _, h_out, w_out, _ = high_sh
            c_out = site["out_ch"]

            # Detect downstream NCHW transpose + scalar out_fq OR f16 cast_type so
            # b30.resize2d runs natively on BPU (si8/si16/f16) and never falls back to CPU f32!
            conv_uses = list(conv_op.results[0].uses)
            post_tr_op: Optional[Operation] = None
            post_fq_op: Optional[Operation] = None
            post_f16_cast_op: Optional[Operation] = None
            if (
                len(conv_uses) == 1
                and conv_uses[0].owner.name == "hbir.transpose"
                and _int_list_attr(conv_uses[0].owner, "dims") == NHWC_TO_NCHW_DIMS
            ):
                tr_cand: Operation = conv_uses[0].owner
                post_tr_op = tr_cand
                tr_uses = list(tr_cand.results[0].uses)
                if len(tr_uses) == 1 and _is_scalar_fq(tr_uses[0].owner):
                    post_fq_op = tr_uses[0].owner
                elif (
                    len(tr_uses) == 1
                    and tr_uses[0].owner.name == "hbir.cast_type"
                    and str(tr_uses[0].owner.results[0].type.element_type) == "f16"
                ):
                    post_f16_cast_op = tr_uses[0].owner

            # Skip pure-f32 sites with neither out_fq nor f16 cast (would trigger CPU Resize2dBilinearNHWC)
            if post_fq_op is None and post_f16_cast_op is None:
                continue

            with conv_op.location, InsertionPoint(conv_op):
                cur_low = low_nhwc
                if mid_fq_op is not None:
                    fq_in_op = Operation.create(
                        "qnt.const_fake_quant",
                        results=[RankedTensorType.get([n_dim, h_in, w_in, c_in], elem_ty)],
                        operands=[cur_low],
                        attributes={na.name: na.attr for na in mid_fq_op.attributes},
                        loc=mid_fq_op.location,
                    )
                    cur_low = fq_in_op.results[0]

                conv_operands = [cur_low] + list(conv_op.operands[1:])
                low_conv_op = Operation.create(
                    "hbir.conv",
                    results=[RankedTensorType.get([n_dim, h_in, w_in, c_out], elem_ty)],
                    operands=conv_operands,
                    attributes={na.name: na.attr for na in conv_op.attributes},
                    loc=conv_op.location,
                )
                after_low_conv = low_conv_op.results[0]
                resize_elem_ty = elem_ty

                if post_fq_op is not None:
                    low_out_fq = Operation.create(
                        "qnt.const_fake_quant",
                        results=[RankedTensorType.get([n_dim, h_in, w_in, c_out], elem_ty)],
                        operands=[after_low_conv],
                        attributes={na.name: na.attr for na in post_fq_op.attributes},
                        loc=post_fq_op.location,
                    )
                    after_low_conv = low_out_fq.results[0]
                elif post_f16_cast_op is not None:
                    f16_ty = post_f16_cast_op.results[0].type.element_type
                    low_cast_f16 = Operation.create(
                        "hbir.cast_type",
                        results=[RankedTensorType.get([n_dim, h_in, w_in, c_out], f16_ty)],
                        operands=[after_low_conv],
                        attributes={na.name: na.attr for na in post_f16_cast_op.attributes},
                        loc=post_f16_cast_op.location,
                    )
                    after_low_conv = low_cast_f16.results[0]
                    resize_elem_ty = f16_ty

                high_resize_op = Operation.create(
                    "hbir.resize2d",
                    results=[RankedTensorType.get([n_dim, h_out, w_out, c_out], resize_elem_ty)],
                    operands=[after_low_conv],
                    attributes={na.name: na.attr for na in resize_op.attributes},
                    loc=resize_op.location,
                )

                if post_tr_op is not None:
                    high_nchw_tr = Operation.create(
                        "hbir.transpose",
                        results=[RankedTensorType.get([n_dim, c_out, h_out, w_out], resize_elem_ty)],
                        operands=[high_resize_op.results[0]],
                        attributes={na.name: na.attr for na in post_tr_op.attributes},
                        loc=post_tr_op.location,
                    )
                    if post_fq_op is not None:
                        high_out_fq = Operation.create(
                            "qnt.const_fake_quant",
                            results=[RankedTensorType.get([n_dim, c_out, h_out, w_out], elem_ty)],
                            operands=[high_nchw_tr.results[0]],
                            attributes={na.name: na.attr for na in post_fq_op.attributes},
                            loc=post_fq_op.location,
                        )
                        post_fq_op.results[0].replace_all_uses_with(high_out_fq.results[0])
                    elif post_f16_cast_op is not None:
                        post_f16_cast_op.results[0].replace_all_uses_with(high_nchw_tr.results[0])
                    else:
                        post_tr_op.results[0].replace_all_uses_with(high_nchw_tr.results[0])
                else:
                    conv_op.results[0].replace_all_uses_with(high_resize_op.results[0])

            rewritten.append({
                "resize_idx": site["resize_idx"],
                "conv_idx": site["conv_idx"],
                "in_hw": site["in_hw"],
                "out_hw": site["out_hw"],
                "in_ch": c_in,
                "out_ch": c_out,
                "mac_saving_pct": site["mac_saving_pct"],
                "mod": site["mod"],
            })

    module.module.operation.verify()
    return {
        "commuted_count": len(rewritten),
        "sites": rewritten,
    }
