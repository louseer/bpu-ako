#!/usr/bin/env python3
"""
equiv_passes_fusion.py — Pre-convert QAT HBIR (.bc) Sibling Projection Fusion
(`E-FUSE`, E0 Bit-Exact) and Opt-In `Resize2d <-> 1x1 Conv` Commutation
(`E-COMMUTE`, E1) for `bpu-qat-bc-equiv-opt`.

Hard Boundary:
  Operates EXCLUSIVELY on pre-convert QAT HBIR (`hbir.*` + `qnt.*`) BEFORE
  `hbdk4.compiler.convert()`. Post-convert backend `.bc` is NEVER accepted or modified.
  Zero coupling to `HpcContext` / `Layout` / `MemorySpace`.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from hbdk4.compiler._mlir_libs._mlir.ir import (
        ArrayAttr,
        F32Type,
        InsertionPoint,
        IntegerAttr,
        IntegerType,
        Operation,
        RankedTensorType,
        Value,
    )
    from hbdk4.compiler.ops import hbir
except ModuleNotFoundError:  # Allow offline unit tests on hosts without hbdk4
    ArrayAttr: Any = object
    F32Type: Any = object
    InsertionPoint: Any = object
    IntegerAttr: Any = object
    IntegerType: Any = object
    Operation: Any = object
    RankedTensorType: Any = object
    Value: Any = object
    hbir: Any = None

from equiv_passes_cse_redund import (
    _fq_signature,
    _int_list,
    assert_pre_convert_qat_bc,
    parse_mod_from_loc,
)

NCHW_TO_NHWC_DIMS = [0, 2, 3, 1]
NHWC_TO_NCHW_DIMS = [0, 3, 1, 2]
CONV_WEIGHT_TRANSPOSE_DIMS = ([0, 2, 3, 1], [0, 3, 2, 1])

DEFAULT_MAX_CONV_OUT_CHANNELS = 512
DEFAULT_MAX_LINEAR_OUT_CHANNELS = 18432
MIN_SIBLING_BRANCHES = 2


def _is_scalar_fq(op: Operation) -> bool:
    return str(op.name) == "qnt.const_fake_quant" and "axis" not in {str(na.name) for na in op.attributes}


def _is_channel0_weight_fq(op: Operation) -> bool:
    if str(op.name) != "qnt.const_fake_quant":
        return False
    attrs = {str(na.name): na.attr for na in op.attributes}
    if "axis" not in attrs:
        return True
    return IntegerAttr(attrs["axis"]).value == 0


def _hoist_const_chain_before(val: Value, anchor_op: Operation, pos_of: Dict[Operation, int]) -> None:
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
    if str(op.name) != "hbir.constant" or "values" not in {str(na.name) for na in op.attributes}:
        return None
    try:
        arr = np.array(op.attributes["values"]).astype(np.float32).ravel()
    except Exception:
        return None
    return arr if arr.size == expected_len else None


def _unwrap_shared_input(val: Value) -> Tuple[Value, Tuple[Any, ...], Value]:
    chain: List[Any] = []
    cur = val
    for _ in range(4):
        ow = cur.owner
        if not isinstance(ow, Operation):
            break
        if str(ow.name) == "hbir.transpose" and len(ow.operands) == 1:
            if _int_list(ow, "dims") == NCHW_TO_NHWC_DIMS:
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
    if str(conv_op.name) != "hbir.conv" or len(conv_op.operands) not in (2, 3):
        return None
    attrs = {str(na.name): str(na.attr) for na in conv_op.attributes}
    if (
        "true" not in attrs.get("channelLast", "true").lower()
        or _int_list(conv_op, "stride") != [1, 1]
        or _int_list(conv_op, "pad") != [0, 0, 0, 0]
        or _int_list(conv_op, "dilation") != [1, 1]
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
    if not isinstance(w_tr, Operation) or str(w_tr.name) != "hbir.transpose":
        return None
    if _int_list(w_tr, "dims") not in CONV_WEIGHT_TRANSPOSE_DIMS:
        return None

    wfq_val = w_tr.operands[0]
    wfq_op = wfq_val.owner
    if not isinstance(wfq_op, Operation) or not _is_channel0_weight_fq(wfq_op):
        return None
    if list(wfq_val.type.shape) != [w_sh[0], w_sh[3], 1, 1]:
        return None
    w_const = wfq_op.operands[0].owner
    if not isinstance(w_const, Operation) or str(w_const.name) != "hbir.constant":
        return None

    if len(conv_op.operands) == 3:
        b_op = conv_op.operands[2].owner
        if not isinstance(b_op, Operation) or _extract_constant_f32_1d(b_op, w_sh[0]) is None:
            return None

    wfq_attrs = {str(na.name): str(na.attr) for na in wfq_op.attributes}
    hyper = (
        wfq_attrs.get("bits", ""),
        wfq_attrs.get("narrowRange", ""),
        wfq_attrs.get("dtype", ""),
        wfq_attrs.get("illegal", ""),
    )
    return wfq_val, w_sh[0], w_sh[3], hyper


def _extract_linear_weight_fq(lin_op: Operation) -> Optional[Tuple[Value, int, int, Tuple[str, ...]]]:
    """Match `w_const -> w_fq(axis=0) [-> 4D-to-2D hbir.reshape] -> hbir.linear`."""
    if str(lin_op.name) != "hbir.linear" or len(lin_op.operands) not in (2, 3):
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
        and str(w_owner.name) == "hbir.reshape"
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
    if not isinstance(w_const, Operation) or str(w_const.name) != "hbir.constant":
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
    chunks: List[List[Any]] = []
    cur: List[Any] = []
    cur_c = 0
    for it in items:
        oc = int(out_ch_getter(it))
        if oc > max_out_channels:
            if len(cur) >= min_group_size:
                chunks.append(cur)
            cur, cur_c = [], 0
            continue
        if cur and cur_c + oc > max_out_channels:
            if len(cur) >= min_group_size:
                chunks.append(cur)
            cur, cur_c = [it], oc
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
        if str(w_ow.name) == "hbir.reshape":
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
        if not isinstance(wfq_op, Operation) or str(wfq_op.name) != "qnt.const_fake_quant":
            return None
        if first_wfq is None:
            first_wfq = wfq_op
        w_const = wfq_op.operands[0].owner
        if not isinstance(w_const, Operation) or str(w_const.name) != "hbir.constant":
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
    res = op.results[0]
    uses = list(res.uses)
    if len(uses) == 1 and str(uses[0].owner.name) == "hbir.transpose":
        tr_op = uses[0].owner
        if _int_list(tr_op, "dims") == NHWC_TO_NCHW_DIMS:
            uses = list(tr_op.results[0].uses)

    fq_sigs = {_fq_signature(u.owner) for u in uses if _is_scalar_fq(u.owner)}
    if not fq_sigs:
        return "no_out_fq", None
    if len(fq_sigs) == 1 and all(_is_scalar_fq(u.owner) for u in uses):
        return "single_out_fq", next(iter(fq_sigs))
    return "mixed_out_fq", None


def _feeds_decomposed_sdpa(lin_op: Operation, protect_attention_qkv: bool = True) -> bool:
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
                    if str(ow.name) in ("hbir.matmul", "hbir.softmax"):
                        return True
                    if not protect_attention_qkv and str(ow.name) == "hbir.layernorm":
                        continue
                    if protect_attention_qkv and (
                        "attn" in parse_mod_from_loc(ow).lower()
                        or "attention" in parse_mod_from_loc(ow).lower()
                    ):
                        if str(ow.name) in ("hbir.reshape", "hbir.transpose"):
                            return True
                    nxt.append(ow)
        frontier = nxt
    return False


def _extract_positive_scalar_const(op: Operation) -> Optional[float]:
    cur = op
    for _ in range(4):
        if not isinstance(cur, Operation):
            return None
        if str(cur.name) in ("hbir.reshape", "hbir.cast_type", "qnt.barrier") and len(cur.operands) == 1:
            cur = cur.operands[0].owner
            continue
        break
    if not isinstance(cur, Operation) or str(cur.name) != "hbir.constant":
        return None
    if "values" not in {str(na.name) for na in cur.attributes}:
        return None
    try:
        arr = np.array(cur.attributes["values"]).astype(np.float64).ravel()
    except Exception:
        return None
    if arr.size != 1:
        return None
    val = float(arr[0])
    if not np.isfinite(val) or val <= 0.0 or val > 1e-2:
        return None
    return val


def _unwrap_cast_barrier(val: Value) -> Value:
    cur = val
    for _ in range(3):
        ow = cur.owner
        if isinstance(ow, Operation) and str(ow.name) in ("qnt.barrier", "hbir.cast_type") and len(ow.operands) == 1:
            cur = ow.operands[0]
            continue
        break
    return cur


def _match_decomposed_rmsnorm(mul_op: Operation, pos_of: Dict[Operation, int]) -> Optional[Dict[str, Any]]:
    """Match hand-unrolled RMSNorm: `x * rsqrt(reduce_mean(x * x, dims=[rank-1], keepDim=true) + eps)`
    (with or without intermediate f16->f32->f16 casts & `qnt.barrier` around `out_mul`).
    """
    if str(mul_op.name) != "hbir.mul" or len(mul_op.operands) != 2:
        return None
    replace_op = mul_op
    out_ty = mul_op.results[0].type
    if not hasattr(out_ty, "shape"):
        return None
    out_sh = list(out_ty.shape)
    rank = len(out_sh)
    if rank < 2:
        return None

    u0 = _unwrap_cast_barrier(mul_op.operands[0])
    u1 = _unwrap_cast_barrier(mul_op.operands[1])
    if isinstance(u0.owner, Operation) and str(u0.owner.name) == "hbir.rsqrt":
        rsqrt_val, x_val = u0, u1
    elif isinstance(u1.owner, Operation) and str(u1.owner.name) == "hbir.rsqrt":
        rsqrt_val, x_val = u1, u0
    else:
        return None

    if list(x_val.type.shape) != out_sh:
        return None
    if str(x_val.type.element_type) != str(out_ty.element_type):
        uses = list(mul_op.results[0].uses)
        if (
            len(uses) == 1
            and str(uses[0].owner.name) == "hbir.cast_type"
            and len(uses[0].owner.results) == 1
            and str(uses[0].owner.results[0].type.element_type) == str(x_val.type.element_type)
        ):
            replace_op = uses[0].owner
            out_ty = replace_op.results[0].type
        else:
            return None

    if all(len(list(r.uses)) == 0 for r in replace_op.results):
        return None

    rsqrt_op = rsqrt_val.owner
    if len(rsqrt_op.operands) != 1:
        return None

    add_val = rsqrt_op.operands[0]
    add_op = add_val.owner
    if not isinstance(add_op, Operation) or str(add_op.name) != "hbir.add" or len(list(add_val.uses)) != 1:
        return None
    if len(add_op.operands) != 2:
        return None

    eps0 = _extract_positive_scalar_const(add_op.operands[0].owner)
    eps1 = _extract_positive_scalar_const(add_op.operands[1].owner)
    if eps0 is not None:
        eps, mean_val = eps0, add_op.operands[1]
    elif eps1 is not None:
        eps, mean_val = eps1, add_op.operands[0]
    else:
        return None

    mean_op = mean_val.owner
    if not isinstance(mean_op, Operation) or str(mean_op.name) != "hbir.reduce_mean" or len(list(mean_val.uses)) != 1:
        return None
    mean_attrs = {str(na.name): str(na.attr) for na in mean_op.attributes}
    if "true" not in mean_attrs.get("keepDim", "").lower():
        return None
    dims = _int_list(mean_op, "dims")
    if dims not in ([rank - 1], [-1]):
        return None

    sq_val = mean_op.operands[0]
    sq_op = sq_val.owner
    if not isinstance(sq_op, Operation) or str(sq_op.name) != "hbir.mul":
        return None
    if len(sq_op.operands) != 2 or sq_op.operands[0] != x_val or sq_op.operands[1] != x_val:
        return None

    return {
        "out_mul_op": mul_op,
        "replace_op": replace_op,
        "out_mul_idx": pos_of.get(mul_op, -1),
        "x_val": x_val,
        "shape": out_sh,
        "norm_dim": rank - 1,
        "eps": eps,
        "dtype": str(out_ty.element_type),
        "mod": parse_mod_from_loc(mul_op) or parse_mod_from_loc(rsqrt_op),
    }


def _mod_allowed(
    mod: str,
    allow_mod_prefixes: Sequence[str] = (),
    deny_mod_prefixes: Sequence[str] = (),
) -> bool:
    allow_pfxs = tuple(str(p).strip() for p in allow_mod_prefixes if str(p).strip())
    deny_pfxs = tuple(str(p).strip() for p in deny_mod_prefixes if str(p).strip())
    if allow_pfxs and not any(mod.startswith(p) or p in mod for p in allow_pfxs):
        return False
    if deny_pfxs and any(mod.startswith(p) or p in mod for p in deny_pfxs):
        return False
    return True


_J6M_MARCH_TOKENS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga"})


def get_march_fusion_warnings(
    march: Optional[str],
    *,
    enable_rmsnorm: bool = False,
    enable_mixed_out_fq: bool = False,
) -> List[str]:
    """Emit architecture-specific cautions for opt-in E1 fusions on J6M/B30GA.

    J6H (nash-h / b30h) shares the B30PA FP24/FP16-VAE + 2x(2EE) VPU pipeline with J6P
    and therefore emits no J6M-only hardware warnings.
    """
    norm = str(march or "").strip().lower()
    is_j6m = norm in _J6M_MARCH_TOKENS or norm.startswith(("nash-m", "nash_m", "b30g2", "b30ga"))
    if not is_j6m:
        return []
    warnings: List[str] = []
    if enable_rmsnorm:
        warnings.append(
            "J6M (B30GA) lacks FP24/FP16-VAE hardware path and has 2 VPU x 1 EE/core: "
            "verify E1-RMSNORM cosine and on-board latency on J6M before accepting."
        )
    if enable_mixed_out_fq:
        warnings.append(
            "J6M (B30GA) lacks FP24/FP16-VAE hardware path: verify E1-MIXED-FUSE requantization "
            "accuracy (3-Seed min_cos >= 0.999) and on-board latency on J6M before accepting."
        )
    return warnings


def apply_decomposed_rmsnorm_fusion(
    module,
    max_sites: Optional[int] = None,
    allow_mod_prefixes: Sequence[str] = (),
    deny_mod_prefixes: Sequence[str] = (),
    march: Optional[str] = None,
) -> Dict[str, Any]:
    """Pass `E1-RMSNORM` (E1 Opt-In): Fold `x * rsqrt(mean(x^2) + eps)` into native `hbir.rms_norm`."""
    assert_pre_convert_qat_bc(module)
    if hbir is None or not hasattr(hbir, "rms_norm"):
        return {"fused_rmsnorm_count": 0, "sites": [], "skipped_reason": "hbir.rms_norm unavailable"}

    block = module.functions[0].op.regions[0].blocks[0]
    ops = list(block.operations)
    pos_of = {op: i for i, op in enumerate(ops)}
    matched: List[Dict[str, Any]] = []
    for op in ops[:-1]:
        if all(len(list(r.uses)) == 0 for r in op.results):
            continue
        site = _match_decomposed_rmsnorm(op, pos_of)
        if site is not None and _mod_allowed(str(site.get("mod") or ""), allow_mod_prefixes, deny_mod_prefixes):
            matched.append(site)
            if max_sites is not None and len(matched) >= max_sites:
                break

    rewritten: List[Dict[str, Any]] = []
    with module.module.context:
        for site in matched:
            out_mul_op: Operation = site["out_mul_op"]
            replace_op: Operation = site["replace_op"]
            x_val: Value = site["x_val"]
            with out_mul_op.location, InsertionPoint(replace_op):
                fused = hbir.rms_norm(
                    x_val,
                    [int(site["norm_dim"])],
                    float(site["eps"]),
                    output_type=replace_op.results[0].type,
                )
                replace_op.results[0].replace_all_uses_with(getattr(fused, "value", fused))
            rewritten.append({
                "out_mul_idx": site["out_mul_idx"],
                "shape": site["shape"],
                "norm_dim": site["norm_dim"],
                "eps": site["eps"],
                "dtype": site["dtype"],
                "mod": site["mod"],
            })

    module.module.operation.verify()
    res: Dict[str, Any] = {"fused_rmsnorm_count": len(rewritten), "sites": rewritten}
    m_warns = get_march_fusion_warnings(march, enable_rmsnorm=True)
    if m_warns:
        res["march_warnings"] = m_warns
    return res


def _match_resize2d_to_conv1x1(conv_op: Operation, pos_of: Dict[Operation, int]) -> Optional[Dict[str, Any]]:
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
        if str(ow.name) == "hbir.resize2d":
            in_sh = list(ow.operands[0].type.shape)
            out_sh = list(ow.results[0].type.shape)
            if len(in_sh) != 4 or len(out_sh) != 4:
                return None
            in_hw = in_sh[1] * in_sh[2]
            out_hw = out_sh[1] * out_sh[2]
            if out_hw <= in_hw:
                return None
            if any(len(list(iop.results[0].uses)) != 1 for iop in visited_inter):
                return None
            mac_ratio = in_hw / max(out_hw, 1)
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
                "mod": parse_mod_from_loc(conv_op) or parse_mod_from_loc(ow),
            }
        if str(ow.name) == "hbir.transpose" and len(ow.operands) == 1:
            if _int_list(ow, "dims") in (NCHW_TO_NHWC_DIMS, NHWC_TO_NCHW_DIMS):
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


def scan_fusion_and_commutation(
    module,
    max_conv_out_channels: int = DEFAULT_MAX_CONV_OUT_CHANNELS,
    max_linear_out_channels: int = DEFAULT_MAX_LINEAR_OUT_CHANNELS,
    protect_attention_qkv: bool = True,
) -> Dict[str, Any]:
    """Read-only scan for `E-FUSE` sibling Conv1x1/Linear fusions & `E-COMMUTE` Resize2d<->Conv1x1."""
    assert_pre_convert_qat_bc(module)
    ops = list(module.functions[0].op.regions[0].blocks[0].operations)
    pos_of = {op: i for i, op in enumerate(ops)}

    conv_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, int]]] = collections.defaultdict(list)
    lin_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, int]]] = collections.defaultdict(list)
    conv_e1_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, int]]] = collections.defaultdict(list)
    lin_e1_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, int]]] = collections.defaultdict(list)
    commute_sites: List[Dict[str, Any]] = []
    rmsnorm_sites: List[Dict[str, Any]] = []

    for idx, op in enumerate(ops):
        if all(len(list(r.uses)) == 0 for r in op.results):
            continue
        c_info = _extract_conv1x1_weight_fq(op)
        if c_info is not None:
            _, out_ch, in_ch, hyper = c_info
            root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
            okind, osig = _classify_branch_output_quant(op)
            if okind != "mixed_out_fq":
                conv_buckets[(root_val, ipath, in_ch, hyper, okind, osig)].append((idx, op, out_ch))
                conv_e1_buckets[(root_val, ipath, in_ch, hyper)].append((idx, op, out_ch))

        l_info = _extract_linear_weight_fq(op)
        if l_info is not None and not _feeds_decomposed_sdpa(op, protect_attention_qkv=protect_attention_qkv):
            _, out_ch, in_ch, hyper = l_info
            root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
            okind, osig = _classify_branch_output_quant(op)
            if okind != "mixed_out_fq":
                lin_buckets[(root_val, ipath, in_ch, hyper, okind, osig)].append((idx, op, out_ch))
                lin_e1_buckets[(root_val, ipath, in_ch, hyper)].append((idx, op, out_ch))

        site = _match_resize2d_to_conv1x1(op, pos_of)
        if site is not None:
            commute_sites.append({
                "resize_idx": site["resize_idx"],
                "conv_idx": site["conv_idx"],
                "in_hw": site["in_hw"],
                "out_hw": site["out_hw"],
                "in_ch": site["in_ch"],
                "out_ch": site["out_ch"],
                "mac_saving_pct": site["mac_saving_pct"],
                "mod": site["mod"],
            })

        rms_site = _match_decomposed_rmsnorm(op, pos_of)
        if rms_site is not None:
            rmsnorm_sites.append({
                "out_mul_idx": rms_site["out_mul_idx"],
                "shape": rms_site["shape"],
                "norm_dim": rms_site["norm_dim"],
                "eps": rms_site["eps"],
                "dtype": rms_site["dtype"],
                "mod": rms_site["mod"],
            })

    conv_groups = []
    for raw_items in conv_buckets.values():
        for items in _chunk_sibling_items(raw_items, lambda x: x[2], max_conv_out_channels):
            sample_op = items[0][1]
            conv_groups.append({
                "branch_count": len(items),
                "op_indices": [x[0] for x in items],
                "out_channels": [x[2] for x in items],
                "total_out_ch": sum(x[2] for x in items),
                "input_shape": list(sample_op.operands[0].type.shape),
                "mod_sample": parse_mod_from_loc(sample_op),
            })

    linear_groups = []
    for raw_items in lin_buckets.values():
        for items in _chunk_sibling_items(raw_items, lambda x: x[2], max_linear_out_channels):
            sample_op = items[0][1]
            linear_groups.append({
                "branch_count": len(items),
                "op_indices": [x[0] for x in items],
                "out_channels": [x[2] for x in items],
                "total_out_ch": sum(x[2] for x in items),
                "input_shape": list(sample_op.operands[0].type.shape),
                "mod_sample": parse_mod_from_loc(sample_op),
            })

    e1_conv_chunks = [
        items
        for raw_items in conv_e1_buckets.values()
        for items in _chunk_sibling_items(raw_items, lambda x: x[2], max_conv_out_channels)
    ]
    e1_lin_chunks = [
        items
        for raw_items in lin_e1_buckets.values()
        for items in _chunk_sibling_items(raw_items, lambda x: x[2], max_linear_out_channels)
    ]
    e1_conv_group_total = len(e1_conv_chunks)
    e1_lin_group_total = len(e1_lin_chunks)
    e1_mixed_mods = sorted({
        parse_mod_from_loc(items[0][1])
        for items in (e1_conv_chunks + e1_lin_chunks)
        if parse_mod_from_loc(items[0][1])
    })

    return {
        "conv1x1_group_count": len(conv_groups),
        "conv1x1_branches_saved": sum(g["branch_count"] - 1 for g in conv_groups),
        "conv1x1_groups": conv_groups,
        "linear_group_count": len(linear_groups),
        "linear_branches_saved": sum(g["branch_count"] - 1 for g in linear_groups),
        "linear_groups": linear_groups,
        "resize_conv1x1_count": len(commute_sites),
        "resize_conv1x1_sites": commute_sites,
        "decomposed_rmsnorm_count": len(rmsnorm_sites),
        "decomposed_rmsnorm_sites": rmsnorm_sites,
        "e1_mixed_out_fq_extra_conv_groups": max(0, e1_conv_group_total - len(conv_groups)),
        "e1_mixed_out_fq_extra_linear_groups": max(0, e1_lin_group_total - len(linear_groups)),
        "e1_mixed_out_fq_mods": e1_mixed_mods,
    }


def apply_sibling_fusion(
    module,
    min_group_size: int = MIN_SIBLING_BRANCHES,
    max_conv_out_channels: int = DEFAULT_MAX_CONV_OUT_CHANNELS,
    max_linear_out_channels: int = DEFAULT_MAX_LINEAR_OUT_CHANNELS,
    fuse_conv: bool = True,
    fuse_linear: bool = True,
    allow_e1_mixed_out_fq: bool = False,
    protect_attention_qkv: bool = True,
    allow_mod_prefixes: Sequence[str] = (),
    deny_mod_prefixes: Sequence[str] = (),
    march: Optional[str] = None,
) -> Dict[str, Any]:
    """Pass `E-FUSE` (E0 Bit-Exact by default): Horizontally fuse sibling `1x1 hbir.conv`
    and `hbir.linear` branches sharing an input activation & input FakeQuant.
    """
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]
    ops = list(block.operations)
    if str(ops[-1].name) != "func.return":
        raise RuntimeError(f"Expected func.return terminator, got {ops[-1].name}")

    conv_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, Value, int, int]]] = collections.defaultdict(list)
    lin_buckets: Dict[Tuple[Any, ...], List[Tuple[int, Operation, Value, int, int]]] = collections.defaultdict(list)

    for idx, op in enumerate(ops[:-1]):
        if all(len(list(r.uses)) == 0 for r in op.results):
            continue
        if (allow_mod_prefixes or deny_mod_prefixes) and not _mod_allowed(
            parse_mod_from_loc(op), allow_mod_prefixes, deny_mod_prefixes
        ):
            continue
        if fuse_conv:
            c_info = _extract_conv1x1_weight_fq(op)
            if c_info is not None:
                wfq_val, out_ch, in_ch, hyper = c_info
                root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
                okind, osig = _classify_branch_output_quant(op)
                if okind != "mixed_out_fq":
                    quant_bucket = ("e1_any",) if allow_e1_mixed_out_fq else (okind, osig)
                    conv_buckets[(root_val, ipath, in_ch, hyper, quant_bucket)].append((idx, op, wfq_val, out_ch, in_ch))

        if fuse_linear:
            l_info = _extract_linear_weight_fq(op)
            if l_info is not None and not _feeds_decomposed_sdpa(op, protect_attention_qkv=protect_attention_qkv):
                wfq_val, out_ch, in_ch, hyper = l_info
                root_val, ipath, _ = _unwrap_shared_input(op.operands[0])
                okind, osig = _classify_branch_output_quant(op)
                if okind != "mixed_out_fq":
                    quant_bucket = ("e1_any",) if allow_e1_mixed_out_fq else (okind, osig)
                    lin_buckets[(root_val, ipath, in_ch, hyper, quant_bucket)].append((idx, op, wfq_val, out_ch, in_ch))

    fused_conv_groups = 0
    fused_conv_branches = 0
    fused_linear_groups = 0
    fused_linear_branches = 0
    pos_of = {op: i for i, op in enumerate(block.operations)}

    with module.module.context:
        f32 = F32Type.get()

        for raw_items in conv_buckets.values():
            for items in _chunk_sibling_items(raw_items, lambda x: x[3], max_conv_out_channels, min_group_size):
                total_c = sum(x[3] for x in items)
                first_op = items[0][1]
                in_nhwc = first_op.operands[0]
                n_dim, h_dim, w_dim, in_ch = list(in_nhwc.type.shape)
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

                w_elem_ty = wfq_vals[0].type.element_type
                if any(str(wv.type.element_type) != str(w_elem_ty) for wv in wfq_vals):
                    continue
                with first_op.location, InsertionPoint(first_op):
                    wf_cat = hbir.concat(
                        wfq_vals,
                        dim=0,
                        output_type=RankedTensorType.get([total_c, in_ch, 1, 1], w_elem_ty),
                    )
                    wf_tr = hbir.transpose(wf_cat, [0, 2, 3, 1])
                    bias_val = hbir.constant(np.concatenate(bias_parts, axis=0)) if has_any_bias else None
                    out_elem_ty = first_op.results[0].type.element_type
                    conv_kwargs: Dict[str, Any] = {
                        "stride": (1, 1),
                        "pad": (0, 0, 0, 0),
                        "dilation": (1, 1),
                        "output_type": RankedTensorType.get([n_dim, h_dim, w_dim, total_c], out_elem_ty),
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
                            and str(uses[0].owner.name) == "hbir.transpose"
                            and _int_list(uses[0].owner, "dims") == NHWC_TO_NCHW_DIMS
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
                    wf_cat = (
                        static_w
                        if static_w is not None
                        else hbir.concat(wfq_vals, dim=0, output_type=RankedTensorType.get([total_c, in_ch], f32))
                    )
                    fused_sh = list(in_sh[:-1]) + [total_c]
                    if has_any_bias:
                        bias_val = hbir.constant(np.concatenate(bias_parts, axis=0))
                        fused_lin = hbir.linear(
                            in_val, wf_cat, bias=bias_val, output_type=RankedTensorType.get(fused_sh, f32)
                        )
                    else:
                        fused_lin = hbir.linear(in_val, wf_cat, output_type=RankedTensorType.get(fused_sh, f32))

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
    res: Dict[str, Any] = {
        "fused_conv1x1_groups": fused_conv_groups,
        "fused_conv1x1_branches": fused_conv_branches,
        "fused_linear_groups": fused_linear_groups,
        "fused_linear_branches": fused_linear_branches,
    }
    if allow_e1_mixed_out_fq:
        m_warns = get_march_fusion_warnings(march, enable_mixed_out_fq=True)
        if m_warns:
            res["march_warnings"] = m_warns
    return res


def apply_resize_conv_commutation(
    module,
    max_sites: Optional[int] = None,
    allow_mod_prefixes: Sequence[str] = (),
    deny_mod_prefixes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Pass `E-COMMUTE` (E1 Opt-In): Move `1x1 hbir.conv(C_out <= C_in)` before upsampling `hbir.resize2d`."""
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]
    ops = list(block.operations)
    pos_of = {op: i for i, op in enumerate(ops)}

    matched_sites: List[Dict[str, Any]] = []
    for op in ops[:-1]:
        site = _match_resize2d_to_conv1x1(op, pos_of)
        if site is not None and _mod_allowed(str(site.get("mod") or ""), allow_mod_prefixes, deny_mod_prefixes):
            matched_sites.append(site)
            if max_sites is not None and len(matched_sites) >= max_sites:
                break

    rewritten: List[Dict[str, Any]] = []
    with module.module.context:
        for site in matched_sites:
            resize_op: Operation = site["resize_op"]
            conv_op: Operation = site["conv_op"]
            mid_fq_op: Optional[Operation] = site["mid_fq_op"]

            low_nhwc = resize_op.operands[0]
            n_dim, h_in, w_in, c_in = list(low_nhwc.type.shape)
            _, h_out, w_out, _ = list(resize_op.results[0].type.shape)
            elem_ty = low_nhwc.type.element_type
            c_out = site["out_ch"]

            conv_uses = list(conv_op.results[0].uses)
            post_tr_op: Optional[Operation] = None
            post_fq_op: Optional[Operation] = None
            post_f16_cast_op: Optional[Operation] = None
            if (
                len(conv_uses) == 1
                and str(conv_uses[0].owner.name) == "hbir.transpose"
                and _int_list(conv_uses[0].owner, "dims") == NHWC_TO_NCHW_DIMS
            ):
                tr_cand: Operation = conv_uses[0].owner
                post_tr_op = tr_cand
                tr_uses = list(tr_cand.results[0].uses)
                if len(tr_uses) == 1 and _is_scalar_fq(tr_uses[0].owner):
                    post_fq_op = tr_uses[0].owner
                elif (
                    len(tr_uses) == 1
                    and str(tr_uses[0].owner.name) == "hbir.cast_type"
                    and str(tr_uses[0].owner.results[0].type.element_type) == "f16"
                ):
                    post_f16_cast_op = tr_uses[0].owner

            if post_fq_op is None and post_f16_cast_op is None:
                continue

            with conv_op.location, InsertionPoint(conv_op):
                cur_low = low_nhwc
                if mid_fq_op is not None:
                    fq_in_op = Operation.create(
                        "qnt.const_fake_quant",
                        results=[RankedTensorType.get([n_dim, h_in, w_in, c_in], elem_ty)],
                        operands=[cur_low],
                        attributes={str(na.name): na.attr for na in mid_fq_op.attributes},
                        loc=mid_fq_op.location,
                    )
                    cur_low = fq_in_op.results[0]

                low_conv_op = Operation.create(
                    "hbir.conv",
                    results=[RankedTensorType.get([n_dim, h_in, w_in, c_out], elem_ty)],
                    operands=[cur_low] + list(conv_op.operands[1:]),
                    attributes={str(na.name): na.attr for na in conv_op.attributes},
                    loc=conv_op.location,
                )
                after_low_conv = low_conv_op.results[0]
                resize_elem_ty = elem_ty

                if post_fq_op is not None:
                    low_out_fq = Operation.create(
                        "qnt.const_fake_quant",
                        results=[RankedTensorType.get([n_dim, h_in, w_in, c_out], elem_ty)],
                        operands=[after_low_conv],
                        attributes={str(na.name): na.attr for na in post_fq_op.attributes},
                        loc=post_fq_op.location,
                    )
                    after_low_conv = low_out_fq.results[0]
                elif post_f16_cast_op is not None:
                    f16_ty = post_f16_cast_op.results[0].type.element_type
                    low_cast_f16 = Operation.create(
                        "hbir.cast_type",
                        results=[RankedTensorType.get([n_dim, h_in, w_in, c_out], f16_ty)],
                        operands=[after_low_conv],
                        attributes={str(na.name): na.attr for na in post_f16_cast_op.attributes},
                        loc=post_f16_cast_op.location,
                    )
                    after_low_conv = low_cast_f16.results[0]
                    resize_elem_ty = f16_ty

                high_resize_op = Operation.create(
                    "hbir.resize2d",
                    results=[RankedTensorType.get([n_dim, h_out, w_out, c_out], resize_elem_ty)],
                    operands=[after_low_conv],
                    attributes={str(na.name): na.attr for na in resize_op.attributes},
                    loc=resize_op.location,
                )

                if post_tr_op is not None:
                    high_nchw_tr = Operation.create(
                        "hbir.transpose",
                        results=[RankedTensorType.get([n_dim, c_out, h_out, w_out], resize_elem_ty)],
                        operands=[high_resize_op.results[0]],
                        attributes={str(na.name): na.attr for na in post_tr_op.attributes},
                        loc=post_tr_op.location,
                    )
                    if post_fq_op is not None:
                        high_out_fq = Operation.create(
                            "qnt.const_fake_quant",
                            results=[RankedTensorType.get([n_dim, c_out, h_out, w_out], elem_ty)],
                            operands=[high_nchw_tr.results[0]],
                            attributes={str(na.name): na.attr for na in post_fq_op.attributes},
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
    return {"commuted_count": len(rewritten), "sites": rewritten}
