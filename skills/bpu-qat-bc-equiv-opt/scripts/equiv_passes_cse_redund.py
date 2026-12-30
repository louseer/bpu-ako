#!/usr/bin/env python3
"""
equiv_passes_cse_redund.py — Pre-convert QAT HBIR (.bc) E0 Bit-Exact CSE &
Algebraic Redundancy Elimination passes for `bpu-qat-bc-equiv-opt`.

Hard Boundary:
  Operates EXCLUSIVELY on pre-convert QAT HBIR (`hbir.*` + `qnt.*`) BEFORE
  `hbdk4.compiler.convert()`. Post-convert backend `.bc` is NEVER accepted or modified.
  Zero coupling to `HpcContext` / `Layout` / `MemorySpace`.
"""

from __future__ import annotations

import collections
import hashlib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from hbdk4.compiler._mlir_libs._mlir.ir import (
        ArrayAttr,
        DenseElementsAttr,
        FloatAttr,
        InsertionPoint,
        IntegerAttr,
        Operation,
        RankedTensorType,
        Value,
    )
    from hbdk4.compiler.ops import hbir
except ModuleNotFoundError:  # Allow offline unit tests on hosts without hbdk4
    ArrayAttr: Any = object
    DenseElementsAttr: Any = object
    FloatAttr: Any = object
    InsertionPoint: Any = object
    IntegerAttr: Any = object
    Operation: Any = object
    RankedTensorType: Any = object
    Value: Any = object
    hbir: Any = None

F16_MAX_FINITE = 65504.0

PURE_CSE_EXCLUDED_OPS = frozenset({
    "hbir.constant",
    "hbir.custom",
    "hbir.fusion",
    "hbir.print",
    "func.return",
})

UNARY_HOISTABLE_OVER_TILE = frozenset({
    "hbir.cast_type",
    "hbir.clip",
    "hbir.relu",
    "hbir.abs",
    "hbir.neg",
})

BINARY_HOISTABLE_OVER_TILE = frozenset({
    "hbir.add",
    "hbir.sub",
    "hbir.mul",
})


def parse_mod_from_loc(op: Operation) -> str:
    loc_s = str(op.location)
    m = re.search(r'"Mod"\s*:\s*"([^"]+)"', loc_s)
    if m:
        return m.group(1)
    m2 = re.search(r'layerName\s*=\s*"([^"]+)"', loc_s)
    return m2.group(1) if m2 else ""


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


def assert_pre_convert_qat_bc(module) -> None:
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
            f"Refusing post-convert backend BC (found {backend_ops[:4]}); "
            "bpu-qat-bc-equiv-opt strictly transforms pre-convert QAT HBIR (.bc) only."
        )


def _int_list(op: Operation, key: str) -> List[int]:
    return [IntegerAttr(a).value for a in op.attributes[key]]


def _float_attr(op: Operation, key: str) -> Optional[float]:
    if key not in {str(na.name) for na in op.attributes}:
        return None
    try:
        return float(FloatAttr(op.attributes[key]).value)
    except Exception:
        return None


def _fq_signature(op: Operation) -> Tuple[str, ...]:
    attrs = {str(na.name): str(na.attr) for na in op.attributes}
    if "min" in attrs and isinstance(op.attributes["min"], ArrayAttr) and len(op.attributes["min"]) > 16:
        mn_s = hashlib.sha256("|".join(str(x) for x in op.attributes["min"]).encode()).hexdigest()
        mx_s = hashlib.sha256("|".join(str(x) for x in op.attributes["max"]).encode()).hexdigest()
    else:
        mn_s = attrs.get("min", "")
        mx_s = attrs.get("max", "")
    return (
        attrs.get("bits", ""),
        mn_s,
        mx_s,
        attrs.get("narrowRange", ""),
        attrs.get("axis", ""),
        attrs.get("dtype", ""),
        attrs.get("illegal", ""),
    )


def _extract_const_array(op: Operation) -> Optional[np.ndarray]:
    if getattr(op, "name", "") != "hbir.constant":
        return None
    for na in op.attributes:
        if str(na.name) == "values":
            try:
                arr = np.array(na.attr)
                if arr.dtype != object:
                    return arr
            except Exception:
                return None
    return None


def _const_tree_key(
    val: Value, memo: Dict[Value, Optional[Tuple[Any, ...]]]
) -> Optional[Tuple[Any, ...]]:
    """Return a deterministic content signature if `val` is a pure compile-time constant
    tree (`hbir.constant` and static transforms/FakeQuants thereof), else `None`.

    Why we hash constant trees instead of CSE-merging pure constant ops across distant
    modules: pure constant chains fold to zero runtime BPU instructions during `convert()`,
    whereas sharing a single `reshape(constant)` across distant modules can trigger a
    constant-sinking dominance bug inside HBDK's `hbir-legalize` pass. Hashing the constant
    tree lets `E-CSE` still deduplicate every dynamic op (e.g. cross-step `to_k_c` / `to_v_c`
    Linears, `kc_norm`, LUTs, Masks) whose weight/bias constant chains have identical values!
    """
    if val in memo:
        return memo[val]
    ow = val.owner
    if not isinstance(ow, Operation):
        memo[val] = None
        return None
    name = str(ow.name)
    if name == "hbir.constant":
        arr = _extract_const_array(ow)
        if arr is None:
            memo[val] = None
            return None
        digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        key: Optional[Tuple[Any, ...]] = ("CONST", str(val.type), str(arr.dtype), tuple(arr.shape), digest)
        memo[val] = key
        return key
    if not (name.startswith("hbir.") or name.startswith("qnt.")) or len(ow.operands) == 0:
        memo[val] = None
        return None
    if name in PURE_CSE_EXCLUDED_OPS or "hpc_indicator" in name:
        memo[val] = None
        return None
    child_keys: List[Tuple[Any, ...]] = []
    for child in ow.operands:
        ck = _const_tree_key(child, memo)
        if ck is None:
            memo[val] = None
            return None
        child_keys.append(ck)
    res_idx = list(ow.results).index(val)
    raw_sig = repr((name, res_idx, str(val.type), _attr_semantic_signature(ow), tuple(child_keys)))
    key = ("CONST_TREE", str(val.type), hashlib.sha256(raw_sig.encode("utf-8")).hexdigest())
    memo[val] = key
    return key


def _attr_semantic_signature(op: Operation) -> Tuple[Tuple[Any, ...], ...]:
    """Collision-free semantic signature for all attributes of `op` (excluding `layerId`)."""
    items: List[Tuple[Any, ...]] = []
    for na in op.attributes:
        name_s = str(na.name)
        if name_s == "layerId":
            continue
        if isinstance(na.attr, ArrayAttr):
            elems = tuple(str(x) for x in na.attr)
            if len(elems) > 32:
                digest = hashlib.sha256("|".join(elems).encode("utf-8")).hexdigest()
                items.append((name_s, "ARRAY_HASH", len(elems), digest))
            else:
                items.append((name_s, "ARRAY", elems))
            continue
        try:
            arr = np.array(na.attr)
            if arr.dtype != object:
                digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
                items.append((name_s, "DENSE", str(arr.dtype), tuple(arr.shape), digest))
                continue
        except Exception:
            pass
        items.append((name_s, "ATTR", str(na.attr)))
    items.sort(key=lambda x: x[0])
    return tuple(items)


def _is_pure_qat_cse_op(
    op: Operation,
    exclude_ops: Set[str],
    exclude_mod_subs: Tuple[str, ...],
) -> bool:
    name = str(op.name)
    if not (name.startswith("hbir.") or name.startswith("qnt.")):
        return False
    if name in PURE_CSE_EXCLUDED_OPS or name in exclude_ops:
        return False
    if "hpc_indicator" in name or "random" in name or "stateful" in name:
        return False
    if len(op.results) == 0:
        return False
    for reg in op.regions:
        if len(list(reg.blocks)) > 0:
            return False
    if exclude_mod_subs:
        mod = parse_mod_from_loc(op)
        if any(sub in mod for sub in exclude_mod_subs):
            return False
    return True


def scan_global_cse(
    module,
    exclude_op_names: Sequence[str] = (),
    exclude_mod_substrings: Sequence[str] = (),
) -> Dict[str, Any]:
    """Read-only scan of duplicate pre-convert QAT ops eliminable by `E-CSE`."""
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]
    ops = list(block.operations)
    excl_ops = set(exclude_op_names)
    excl_subs = tuple(exclude_mod_substrings)

    block_args = {arg: idx for idx, arg in enumerate(block.arguments)}
    op_ids = {op: idx for idx, op in enumerate(ops)}
    const_memo: Dict[Value, Optional[Tuple[Any, ...]]] = {}
    canon: Dict[Tuple[Any, ...], Operation] = {}
    val_remap: Dict[Value, Value] = {}
    by_op: Dict[str, int] = collections.Counter()

    for op in ops:
        if not _is_pure_qat_cse_op(op, excl_ops, excl_subs):
            continue
        if len(op.operands) == 0:
            continue
        op_keys: List[Tuple[Any, ...]] = []
        has_dynamic_operand = False
        valid = True
        for v in op.operands:
            v_eff = val_remap.get(v, v)
            if v_eff in block_args:
                op_keys.append(("BARG", block_args[v_eff]))
                has_dynamic_operand = True
                continue
            ck = _const_tree_key(v_eff, const_memo)
            if ck is not None:
                op_keys.append(ck)
                continue
            ow = v_eff.owner
            if not isinstance(ow, Operation):
                valid = False
                break
            has_dynamic_operand = True
            op_keys.append(("VAL", op_ids[ow], list(ow.results).index(v_eff)))
        if not valid or not has_dynamic_operand:
            continue
        sig = (
            str(op.name),
            tuple(op_keys),
            _attr_semantic_signature(op),
            tuple(str(r.type) for r in op.results),
        )
        if sig in canon:
            rep = canon[sig]
            for r_old, r_new in zip(op.results, rep.results):
                val_remap[r_old] = r_new
            by_op[str(op.name)] += 1
        else:
            canon[sig] = op

    return {
        "total_cse_eliminated": int(sum(by_op.values())),
        "by_op": dict(sorted(by_op.items(), key=lambda kv: -kv[1])),
    }


def apply_global_cse(
    module,
    exclude_op_names: Sequence[str] = (),
    exclude_mod_substrings: Sequence[str] = (),
) -> Dict[str, Any]:
    """Pass `E-CSE` (E0 Bit-Exact): Iterative Quant-Aware Global CSE on pre-convert QAT HBIR."""
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]
    excl_ops = set(exclude_op_names)
    excl_subs = tuple(exclude_mod_substrings)

    block_args = {arg: idx for idx, arg in enumerate(block.arguments)}
    by_op: Dict[str, int] = collections.Counter()

    while True:
        progressed = False
        ops = list(block.operations)
        op_ids = {op: idx for idx, op in enumerate(ops)}
        const_memo: Dict[Value, Optional[Tuple[Any, ...]]] = {}
        canon: Dict[Tuple[Any, ...], Operation] = {}

        for op in ops:
            if not _is_pure_qat_cse_op(op, excl_ops, excl_subs):
                continue
            if len(op.operands) == 0 or all(len(list(r.uses)) == 0 for r in op.results):
                continue
            op_keys: List[Tuple[Any, ...]] = []
            has_dynamic_operand = False
            valid = True
            for v in op.operands:
                if v in block_args:
                    op_keys.append(("BARG", block_args[v]))
                    has_dynamic_operand = True
                    continue
                ck = _const_tree_key(v, const_memo)
                if ck is not None:
                    op_keys.append(ck)
                    continue
                ow = v.owner
                if not isinstance(ow, Operation):
                    valid = False
                    break
                has_dynamic_operand = True
                op_keys.append(("VAL", op_ids[ow], list(ow.results).index(v)))
            if not valid or not has_dynamic_operand:
                continue

            sig = (
                str(op.name),
                tuple(op_keys),
                _attr_semantic_signature(op),
                tuple(str(r.type) for r in op.results),
            )
            if sig in canon:
                rep = canon[sig]
                for r_old, r_new in zip(op.results, rep.results):
                    r_old.replace_all_uses_with(r_new)
                by_op[str(op.name)] += 1
                progressed = True
            else:
                canon[sig] = op

        if not progressed:
            break

    module.module.operation.verify()
    return {
        "total_eliminated": int(sum(by_op.values())),
        "by_op": dict(sorted(by_op.items(), key=lambda kv: -kv[1])),
    }


def _static_value_bounds(
    val: Value,
    memo: Dict[Value, Optional[Tuple[float, float]]],
    depth: int = 0,
) -> Optional[Tuple[float, float]]:
    """Conservative static interval analyzer `[lo, hi]` proving absence of NaN / ±Inf."""
    if val in memo:
        return memo[val]
    if depth > 16:
        return None

    ty = val.type
    if isinstance(ty, RankedTensorType):
        el = str(ty.element_type).lower()
        if el == "i1":
            memo[val] = (0.0, 1.0)
            return (0.0, 1.0)
        if el == "ui8":
            memo[val] = (0.0, 255.0)
            return (0.0, 255.0)
        if el == "si8":
            memo[val] = (-128.0, 127.0)
            return (-128.0, 127.0)
        if el == "si16":
            memo[val] = (-32768.0, 32767.0)
            return (-32768.0, 32767.0)

    ow = val.owner
    if not isinstance(ow, Operation):
        memo[val] = None
        return None

    name = str(ow.name)
    res: Optional[Tuple[float, float]] = None

    if name == "hbir.constant":
        arr = _extract_const_array(ow)
        if arr is not None and arr.size > 0:
            lo, hi = float(np.min(arr)), float(np.max(arr))
            if math.isfinite(lo) and math.isfinite(hi):
                res = (lo, hi)
    elif name == "qnt.const_fake_quant":
        try:
            attr_names = {str(na.name) for na in ow.attributes}
            if "min" not in attr_names or "max" not in attr_names or "bits" not in attr_names:
                res = None
            else:
                mn = [float(FloatAttr(x).value) for x in ow.attributes["min"]]
                mx = [float(FloatAttr(x).value) for x in ow.attributes["max"]]
                bits_attr = ow.attributes["bits"]
                bits = int(getattr(bits_attr, "value", IntegerAttr(bits_attr).value))
                if "narrowRange" in attr_names:
                    nr_attr = ow.attributes["narrowRange"]
                    narrow = bool(getattr(nr_attr, "value", str(nr_attr).strip().lower() in ("true", "1")))
                else:
                    narrow = False
                if mn and mx and len(mn) == len(mx) and 2 <= bits <= 32:
                    q_pos = (1 << (bits - 1)) - 1
                    q_neg = -q_pos if narrow else -(1 << (bits - 1))
                    q_span = max(1, (1 << bits) - (2 if narrow else 1))
                    lo_list: List[float] = []
                    hi_list: List[float] = []
                    for lo_i, hi_i in zip(mn, mx):
                        if not (math.isfinite(lo_i) and math.isfinite(hi_i)) or lo_i > hi_i:
                            lo_list = []
                            break
                        # Account for quantized grid overshoot (e.g. full-range int8 narrowRange=False: -128/127 * max)
                        step = abs(hi_i - lo_i) / float(q_span)
                        eff_lo = lo_i - step
                        eff_hi = hi_i + step
                        if lo_i < 0.0 and hi_i > 0.0:
                            scale_sym = max(abs(lo_i), abs(hi_i)) / float(max(1, q_pos))
                            eff_lo = min(eff_lo, float(q_neg) * scale_sym)
                            eff_hi = max(eff_hi, float(q_pos) * scale_sym)
                        lo_list.append(eff_lo)
                        hi_list.append(eff_hi)
                    if lo_list and hi_list:
                        lo, hi = min(lo_list), max(hi_list)
                        if math.isfinite(lo) and math.isfinite(hi):
                            res = (lo, hi)
        except Exception:
            res = None
    elif name in ("hbir.cast_type", "hbir.reshape", "hbir.transpose", "hbir.tile", "hbir.slice"):
        if len(ow.operands) >= 1:
            res = _static_value_bounds(ow.operands[0], memo, depth + 1)
    elif name == "hbir.clip" and len(ow.operands) == 1:
        c_min = _float_attr(ow, "min")
        c_max = _float_attr(ow, "max")
        up_b = _static_value_bounds(ow.operands[0], memo, depth + 1)
        if c_min is not None and c_max is not None and math.isfinite(c_min) and math.isfinite(c_max) and c_min <= c_max:
            if up_b is not None:
                lo = min(max(up_b[0], c_min), c_max)
                hi = min(max(up_b[1], c_min), c_max)
                res = (lo, hi)
            else:
                res = (c_min, c_max)
    elif name == "hbir.relu" and len(ow.operands) == 1:
        up_b = _static_value_bounds(ow.operands[0], memo, depth + 1)
        if up_b is not None:
            res = (max(0.0, up_b[0]), max(0.0, up_b[1]))
    elif name == "hbir.concat" and len(ow.operands) >= 1:
        sub_b = [_static_value_bounds(o, memo, depth + 1) for o in ow.operands]
        if all(b is not None for b in sub_b):
            res = (min(b[0] for b in sub_b if b), max(b[1] for b in sub_b if b))
    elif name in ("hbir.add", "hbir.sub", "hbir.mul") and len(ow.operands) == 2:
        b0 = _static_value_bounds(ow.operands[0], memo, depth + 1)
        b1 = _static_value_bounds(ow.operands[1], memo, depth + 1)
        if b0 is not None and b1 is not None:
            if name == "hbir.add":
                lo, hi = b0[0] + b1[0], b0[1] + b1[1]
            elif name == "hbir.sub":
                lo, hi = b0[0] - b1[1], b0[1] - b1[0]
            else:
                prods = [b0[0] * b1[0], b0[0] * b1[1], b0[1] * b1[0], b0[1] * b1[1]]
                lo, hi = min(prods), max(prods)
            if math.isfinite(lo) and math.isfinite(hi):
                res = (lo, hi)

    memo[val] = res
    return res


def _eval_binary_exact_numpy(op_name: str, a: np.ndarray, b: np.ndarray, np_dtype: Any) -> Optional[np.ndarray]:
    a_c = a.astype(np_dtype, copy=False)
    b_c = b.astype(np_dtype, copy=False)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if op_name == "hbir.add":
            out = np.add(a_c, b_c, dtype=np_dtype)
        elif op_name == "hbir.sub":
            out = np.subtract(a_c, b_c, dtype=np_dtype)
        elif op_name == "hbir.mul":
            out = np.multiply(a_c, b_c, dtype=np_dtype)
        else:
            return None
    return out if np.all(np.isfinite(out)) else None


def _mlir_elem_to_np_dtype(elem_str: str) -> Optional[Any]:
    s = elem_str.lower()
    if s == "f16":
        return np.float16
    if s == "f32":
        return np.float32
    return None


def _sink_scalar_binary_into_const_concat(block, ctx) -> int:
    """Push `binary_op(concat(const_part, dyn_part), scalar_const)` into branches so
    the constant half folds at compile time and the dynamic half meets `hbir.tile`.
    """
    sunk = 0
    for op in list(block.operations):
        if str(op.name) not in BINARY_HOISTABLE_OVER_TILE or len(op.operands) != 2 or not op.results:
            continue
        if len(list(op.results[0].uses)) == 0:
            continue
        out_ty = op.results[0].type
        if not isinstance(out_ty, RankedTensorType):
            continue
        np_dt = _mlir_elem_to_np_dtype(str(out_ty.element_type))
        if np_dt is None:
            continue

        lhs, rhs = op.operands[0], op.operands[1]
        cat_op: Optional[Operation] = None
        scalar_arr: Optional[np.ndarray] = None
        scalar_val: Optional[Value] = None
        cat_on_lhs = True

        if isinstance(lhs.owner, Operation) and str(lhs.owner.name) == "hbir.concat" and len(list(lhs.uses)) == 1:
            r_arr = _extract_const_array(rhs.owner) if isinstance(rhs.owner, Operation) else None
            r_ty = rhs.type
            if (
                r_arr is not None
                and r_arr.size == 1
                and isinstance(r_ty, RankedTensorType)
                and r_ty.element_type == out_ty.element_type
                and all(int(d) == 1 for d in r_ty.shape)
                and r_ty.rank in (1, out_ty.rank)
            ):
                cat_op, scalar_arr, scalar_val, cat_on_lhs = lhs.owner, r_arr, rhs, True
        elif isinstance(rhs.owner, Operation) and str(rhs.owner.name) == "hbir.concat" and len(list(rhs.uses)) == 1:
            l_arr = _extract_const_array(lhs.owner) if isinstance(lhs.owner, Operation) else None
            l_ty = lhs.type
            if (
                l_arr is not None
                and l_arr.size == 1
                and isinstance(l_ty, RankedTensorType)
                and l_ty.element_type == out_ty.element_type
                and all(int(d) == 1 for d in l_ty.shape)
                and l_ty.rank in (1, out_ty.rank)
            ):
                cat_op, scalar_arr, scalar_val, cat_on_lhs = rhs.owner, l_arr, lhs, False

        if cat_op is None or scalar_arr is None or scalar_val is None:
            continue
        if not any(isinstance(inp.owner, Operation) and _extract_const_array(inp.owner) is not None for inp in cat_op.operands):
            continue

        new_branches: List[Value] = []
        possible = True
        with ctx, op.location, InsertionPoint(op):
            for br in cat_op.operands:
                br_ty = br.type
                if not isinstance(br_ty, RankedTensorType) or br_ty.element_type != out_ty.element_type:
                    possible = False
                    break
                br_const = _extract_const_array(br.owner) if isinstance(br.owner, Operation) else None
                if br_const is not None:
                    folded = (
                        _eval_binary_exact_numpy(str(op.name), br_const, scalar_arr, np_dt)
                        if cat_on_lhs
                        else _eval_binary_exact_numpy(str(op.name), scalar_arr, br_const, np_dt)
                    )
                    if folded is None:
                        possible = False
                        break
                    folded_arr = np.ascontiguousarray(folded.reshape(list(br_ty.shape)).astype(np_dt))
                    if np_dt == np.float16:
                        # hbdk4 `hbir.constant(fp16_arr)` returns an f32 result type on an f16 DenseElementsAttr
                        # which fails MLIR verify; construct via DenseElementsAttr so attr & result stay f16.
                        c_attr = DenseElementsAttr.get(folded_arr)
                        c_op = Operation.create(
                            "hbir.constant",
                            results=[c_attr.type],
                            operands=[],
                            attributes={"values": c_attr},
                            loc=op.location,
                        )
                        new_branches.append(c_op.results[0])
                    else:
                        c_new = hbir.constant(folded_arr)
                        new_branches.append(getattr(c_new, "value", c_new))
                else:
                    ops_pair = [br, scalar_val] if cat_on_lhs else [scalar_val, br]
                    sub_op = Operation.create(
                        str(op.name),
                        results=[br_ty],
                        operands=ops_pair,
                        attributes={str(na.name): na.attr for na in op.attributes},
                        loc=op.location,
                    )
                    new_branches.append(sub_op.results[0])

            if possible and len(new_branches) == len(cat_op.operands):
                new_cat = Operation.create(
                    "hbir.concat",
                    results=[out_ty],
                    operands=new_branches,
                    attributes={str(na.name): na.attr for na in cat_op.attributes},
                    loc=cat_op.location,
                )
                op.results[0].replace_all_uses_with(new_cat.results[0])
                sunk += 1
    return sunk


def _hoist_elementwise_before_tile(block, ctx) -> int:
    """Rewrite `u_op(hbir.tile(x, repeat))` -> `hbir.tile(u_op(x), repeat)` when `tile`
    has a single consumer and `repeat` expands tensor volume (> 1x).
    """
    hoisted = 0
    for op in list(block.operations):
        if not op.results or len(list(op.results[0].uses)) == 0:
            continue
        name = str(op.name)
        out_ty = op.results[0].type
        if not isinstance(out_ty, RankedTensorType):
            continue

        if name in UNARY_HOISTABLE_OVER_TILE and len(op.operands) == 1:
            t_op = op.operands[0].owner
            if not isinstance(t_op, Operation) or str(t_op.name) != "hbir.tile" or len(list(t_op.results[0].uses)) != 1:
                continue
            attr_names = {str(na.name) for na in t_op.attributes}
            rep_key = "repeat" if "repeat" in attr_names else ("repeats" if "repeats" in attr_names else None)
            if rep_key is None:
                continue
            repeats = _int_list(t_op, rep_key)
            if math.prod(repeats) <= 1:
                continue
            small_in = t_op.operands[0]
            small_ty = small_in.type
            if not isinstance(small_ty, RankedTensorType) or small_ty.rank != out_ty.rank:
                continue
            small_out_ty = RankedTensorType.get(list(small_ty.shape), out_ty.element_type)
            with ctx, op.location, InsertionPoint(op):
                small_u = Operation.create(
                    name,
                    results=[small_out_ty],
                    operands=[small_in],
                    attributes={str(na.name): na.attr for na in op.attributes},
                    loc=op.location,
                )
                new_tile = Operation.create(
                    "hbir.tile",
                    results=[out_ty],
                    operands=[small_u.results[0]],
                    attributes={str(na.name): na.attr for na in t_op.attributes},
                    loc=t_op.location,
                )
            op.results[0].replace_all_uses_with(new_tile.results[0])
            hoisted += 1

        elif name in BINARY_HOISTABLE_OVER_TILE and len(op.operands) == 2:
            lhs, rhs = op.operands[0], op.operands[1]
            t_op = None
            other_val = None
            tile_on_lhs = True
            if isinstance(lhs.owner, Operation) and str(lhs.owner.name) == "hbir.tile" and len(list(lhs.uses)) == 1:
                t_op, other_val, tile_on_lhs = lhs.owner, rhs, True
            elif isinstance(rhs.owner, Operation) and str(rhs.owner.name) == "hbir.tile" and len(list(rhs.uses)) == 1:
                t_op, other_val, tile_on_lhs = rhs.owner, lhs, False
            if t_op is None or other_val is None:
                continue
            attr_names = {str(na.name) for na in t_op.attributes}
            rep_key = "repeat" if "repeat" in attr_names else ("repeats" if "repeats" in attr_names else None)
            if rep_key is None:
                continue
            repeats = _int_list(t_op, rep_key)
            if math.prod(repeats) <= 1:
                continue
            small_in = t_op.operands[0]
            small_ty = small_in.type
            other_ty = other_val.type
            if not (isinstance(small_ty, RankedTensorType) and isinstance(other_ty, RankedTensorType)):
                continue
            if small_ty.element_type != out_ty.element_type or other_ty.element_type != out_ty.element_type:
                continue
            other_sh = list(other_ty.shape)
            valid_bcast = (other_ty.rank == 1 and other_sh == [1]) or (
                other_ty.rank == small_ty.rank
                and all(
                    (other_sh[d] == 1 if repeats[d] > 1 else other_sh[d] in (1, small_ty.shape[d]))
                    for d in range(small_ty.rank)
                )
            )
            if not valid_bcast:
                continue

            small_out_ty = RankedTensorType.get(list(small_ty.shape), out_ty.element_type)
            pair = [small_in, other_val] if tile_on_lhs else [other_val, small_in]
            with ctx, op.location, InsertionPoint(op):
                small_b = Operation.create(
                    name,
                    results=[small_out_ty],
                    operands=pair,
                    attributes={str(na.name): na.attr for na in op.attributes},
                    loc=op.location,
                )
                new_tile = Operation.create(
                    "hbir.tile",
                    results=[out_ty],
                    operands=[small_b.results[0]],
                    attributes={str(na.name): na.attr for na in t_op.attributes},
                    loc=t_op.location,
                )
            op.results[0].replace_all_uses_with(new_tile.results[0])
            hoisted += 1
    return hoisted


def apply_redundancy_elimination(
    module,
    fold_bounded_f16_clips: bool = True,
    sink_concat_const: bool = True,
    hoist_before_tile: bool = True,
) -> Dict[str, int]:
    """Pass `E-REDUND` (E0 Bit-Exact): Eliminate cancelling transposes, duplicate FQs,
    identity reshapes/casts, proven-bounded `f16 clip(-65504, +65504)`, sink scalar
    arithmetic into `concat(const, dyn)`, and hoist elementwise ops before `hbir.tile`.
    """
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]
    ctx = module.module.context

    bypassed_transposes = 0
    bypassed_fqs = 0
    bypassed_reshapes = 0
    bypassed_casts = 0
    bypassed_f16_clips = 0
    sunk_concat_ops = 0
    hoisted_tile_ops = 0

    for _ in range(10):
        progressed = False
        bounds_memo: Dict[Value, Optional[Tuple[float, float]]] = {}

        for op in list(block.operations):
            if not op.results or len(list(op.results[0].uses)) == 0:
                continue
            name = str(op.name)
            if name == "hbir.transpose" and len(op.operands) == 1:
                up = op.operands[0].owner
                if isinstance(up, Operation) and str(up.name) == "hbir.transpose" and len(up.operands) == 1:
                    d1 = _int_list(up, "dims")
                    d2 = _int_list(op, "dims")
                    if (
                        len(d1) == len(d2)
                        and [d1[d] for d in d2] == list(range(len(d1)))
                        and up.operands[0].type == op.results[0].type
                    ):
                        op.results[0].replace_all_uses_with(up.operands[0])
                        bypassed_transposes += 1
                        progressed = True
            elif name == "qnt.const_fake_quant" and len(op.operands) == 1:
                up = op.operands[0].owner
                if isinstance(up, Operation) and str(up.name) == "qnt.const_fake_quant":
                    if _fq_signature(op) == _fq_signature(up) and up.results[0].type == op.results[0].type:
                        op.results[0].replace_all_uses_with(up.results[0])
                        bypassed_fqs += 1
                        progressed = True
            elif name == "hbir.reshape" and len(op.operands) == 1:
                if op.operands[0].type == op.results[0].type:
                    op.results[0].replace_all_uses_with(op.operands[0])
                    bypassed_reshapes += 1
                    progressed = True
            elif name == "hbir.cast_type" and len(op.operands) == 1:
                if op.operands[0].type == op.results[0].type:
                    op.results[0].replace_all_uses_with(op.operands[0])
                    bypassed_casts += 1
                    progressed = True
            elif fold_bounded_f16_clips and name == "hbir.clip" and len(op.operands) == 1:
                in_ty = op.operands[0].type
                out_ty = op.results[0].type
                if (
                    isinstance(in_ty, RankedTensorType)
                    and in_ty == out_ty
                    and str(in_ty.element_type).lower() == "f16"
                ):
                    c_min = _float_attr(op, "min")
                    c_max = _float_attr(op, "max")
                    if c_min is not None and c_max is not None and c_min <= -F16_MAX_FINITE and c_max >= F16_MAX_FINITE:
                        b = _static_value_bounds(op.operands[0], bounds_memo)
                        if b is not None and b[0] >= -F16_MAX_FINITE and b[1] <= F16_MAX_FINITE:
                            op.results[0].replace_all_uses_with(op.operands[0])
                            bypassed_f16_clips += 1
                            progressed = True

        if sink_concat_const:
            s_cnt = _sink_scalar_binary_into_const_concat(block, ctx)
            if s_cnt > 0:
                sunk_concat_ops += s_cnt
                progressed = True

        if hoist_before_tile:
            h_cnt = _hoist_elementwise_before_tile(block, ctx)
            if h_cnt > 0:
                hoisted_tile_ops += h_cnt
                progressed = True

        if not progressed:
            break

    module.module.operation.verify()
    return {
        "bypassed_inverse_transposes": bypassed_transposes,
        "bypassed_redundant_fqs": bypassed_fqs,
        "bypassed_identity_reshapes": bypassed_reshapes,
        "bypassed_identity_casts": bypassed_casts,
        "bypassed_f16_full_range_clips": bypassed_f16_clips,
        "sunk_concat_const_ops": sunk_concat_ops,
        "hoisted_before_tile_ops": hoisted_tile_ops,
    }
