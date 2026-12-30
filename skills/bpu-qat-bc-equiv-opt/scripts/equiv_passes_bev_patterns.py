#!/usr/bin/env python3
"""
equiv_passes_bev_patterns.py — AKO v3.4 Built-In Reusable Pre-Convert QAT HBIR Passes.

Extracted from empirical `bc_patch.py` patterns verified 0-Byte Bit-Exact across BEV / DiT /
Transformer QAT `.bc` models (`e2e_dt_3in1`, `1204T1_dt_3in1`, `1204T1_dt_stage12`,
`1204T1_dt_stage3`, `1215A1_dt_3in1`). Every pass here is 100% PURE STRUCTURAL — ZERO
hardcoded module (`Mod`) names — and strictly operates on pre-convert QAT HBIR (`hbir.*` +
`qnt.*`), NEVER touching post-convert backend `.bc`.

Built-in E0 Passes (0-Byte Bit-Exact, IEEE-754 verified):
  1. `E-HOMOG-1D` (`enable_homog_separable_1d`):
     Separable 1D homography broadcast factoring:
       `mul(reshape(T[B,3,3] -> [B,3,3,1]), const_grid3[1,1,3,H*W])`
       `-> reduce_sum -> slice -> sub(const_grid2[1,2,H*W]) -> reshape([B,2,H,W]) -> transpose([B,H,W,2])`
     Verified mathematically separable (`u(y,x)=u(x), v(y,x)=v(y), w=1`) and rewritten using
     exact left-to-right IEEE-754 order `(((h0*u) + (h1*v)) + h2) - coord` with ZERO 4D slice.
  2. `E-SAT-CLIP` (`enable_f16_sat_clip_bypass`):
     Bypass `hbir.clip(min <= -65504.0, max >= +65504.0)` on `f16` tensors produced by
     `hbir.add`/`hbir.sub`/`hbir.mul` (directly or via `hbir.cast_type(f32->f16)`), exploiting
     B30P saturating `f16` hardware semantics (no Inf produced by `FADD`/`FSUB`/`FMUL`).
  3. `E-LN-PRE-TR` (`enable_layernorm_pre_transpose`):
     Hoist parameter-free `hbir.layernorm(dims=[d])` before a single-use `hbir.transpose(perm)`
     whenever `perm[d] == d` (normalized axis invariant under permutation), shrinking f16
     transpose volume and letting quantize sink across transpose.
  4. `E-CAT-FLATTEN` (`enable_concat_flatten`):
     Recursively flatten single-use same-axis nested `hbir.concat` chains.
  5. `E-ZERO-KEEPALIVE` (`enable_zero_keepalive_reassoc`):
     Reassociate chained `((X + s0) + s1) + s2` where `s_i` are tiny/broadcast `0.0`-mul
     keep-alive placeholders (`numel(s_i) << numel(X)`) into `X + ((s0 + s1) + s2)`, removing
     redundant full-tensor `X` VAE passes while preserving input liveness and exact bit value.
  6. `E-WARP-BATCH` (`enable_warp_batch_fusion`):
     Pure-E0 multi-frame `hbir.warp` batch fusion: detects `B >= 2` sibling single-frame
     `hbir.warp([1, H, W, C], [1, H, W, 2])` chains concatenated along `dim=1` (`[1, *, H, W]`),
     where the `B` feature inputs are contiguous channel slices `[k*C : (k+1)*C]` of a common
     `[1, >=B*C, H, W]` source tensor, the `B` grid inputs are contiguous batch slices `[k : k+1]`
     of a common `[>=B, H, W, 2]` grid tensor, and all `B` branches share identical `feat_fq`,
     `grid_fq`, `out_fq`, and `hbir.warp` interpolation/expansion attributes. Rewrites the `B`
     fragmented single-frame warps into a single batched `hbir.warp([B, H, W, C], [B, H, W, 2])`
     with foldable `hbir.reshape` entry/exit, eliminating `B-1` warp launches, upstream duplicate
     activation copies, and `0-TOPS` TAE scheduling cliffs (`-352 us` / `-33.8 MB` on `dt_3in1`).

Built-in Opt-In E1-Eligible Pass (scanned by default, OFF on E0 trunk unless opted in):
  7. `E-POSTNORM-F16` (`enable_f16_mul_roundtrip_elim`):
     Fold `cast_type(f16->f32)` + `hbir.mul(f32)` + `cast_type(f32->f16)` -> native `hbir.mul(f16)`.
     Bit-exact on some subgraphs (`post_mod_norm_attn.out_mul`) and E1-safe on others; therefore
     kept opt-in (`False` by default on E0 trunk, auto-surfaced in `scan` & E1 probe).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from equiv_passes_cse_redund import (
    _int_list,
    assert_pre_convert_qat_bc,
    parse_mod_from_loc,
)

try:
    from hbdk4.compiler._mlir_libs._mlir.ir import (
        ArrayAttr,
        BoolAttr,
        FloatAttr,
        InsertionPoint,
        IntegerAttr,
        IntegerType,
        Operation,
        RankedTensorType,
        Value,
    )
    from hbdk4.compiler.dialects import hbir as hbir_dialect
    from hbdk4.compiler.ops import hbir
except ImportError:  # allow pure-Python unit tests without hbdk4 installed
    ArrayAttr = BoolAttr = FloatAttr = InsertionPoint = IntegerAttr = IntegerType = Operation = RankedTensorType = Value = Any  # type: ignore
    hbir_dialect = None  # type: ignore
    hbir = None  # type: ignore

F16_MAX_FINITE = 65504.0
KEEPALIVE_MIN_LARGE_ELEMS = 65536
KEEPALIVE_MAX_RATIO = 0.05


def _val_of(x: Any) -> Any:
    if hasattr(x, "results") and len(x.results) > 0:
        return x.results[0]
    return getattr(x, "value", x)


def _attr_map(op: Any) -> Dict[str, Any]:
    return {str(na.name): na.attr for na in op.attributes}


def _const_array_f32(val: Any) -> Optional[np.ndarray]:
    op = getattr(val, "owner", None)
    if op is None or str(getattr(op, "name", "")) != "hbir.constant":
        return None
    for na in op.attributes:
        if str(na.name) == "values":
            try:
                return np.array(na.attr, dtype=np.float32)
            except Exception:
                return None
    return None


def _numel(ty: Any) -> int:
    if not hasattr(ty, "shape"):
        return 0
    n = 1
    for d in ty.shape:
        n *= int(d)
    return n


def _unwrap_barrier_fwd(val: Any) -> Any:
    uses = list(val.uses)
    if len(uses) == 1 and str(uses[0].owner.name) == "qnt.barrier":
        return uses[0].owner.results[0]
    return val


def _single_consumer(val: Any, expected_name: str) -> Optional[Any]:
    val = _unwrap_barrier_fwd(val)
    uses = list(val.uses)
    if len(uses) != 1:
        return None
    op = uses[0].owner
    return op if str(op.name) == expected_name else None


def _dce(block: Any) -> int:
    total = 0
    for _ in range(25):
        removed = 0
        for op in reversed(list(block.operations)):
            if str(op.name) == "func.return":
                continue
            if len(op.results) > 0 and all(len(list(r.uses)) == 0 for r in op.results):
                op.erase()
                removed += 1
        total += removed
        if removed == 0:
            break
    return total


# ---------------------------------------------------------------------------
# Pure-NumPy mathematical helper (also directly unit-testable without hbdk4)
# ---------------------------------------------------------------------------
def verify_separable_homography_grid(
    grid3: Optional[np.ndarray],
    grid2: Optional[np.ndarray],
    h: int,
    w: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Verify that `grid3[1,1,3,H*W]` and `grid2[1,2,H*W]` represent an exact 1D-separable
    homogeneous coordinate grid `(u(x), v(y), 1)` matching subtraction baseline `(u(x), v(y))`.

    Returns `(u_1d[W], v_1d[H])` as contiguous float32 arrays, or `None` if not separable.
    """
    if grid3 is None or grid2 is None or h <= 0 or w <= 0:
        return None
    if grid3.shape != (1, 1, 3, h * w) or grid2.shape != (1, 2, h * w):
        return None
    g3 = grid3.astype(np.float32, copy=False).reshape(3, h, w)
    g2 = grid2.astype(np.float32, copy=False).reshape(2, h, w)
    if not bool(np.all(g3[2] == 1.0)):
        return None
    if not (bool(np.all(g3[0] == g3[0, 0:1, :])) and bool(np.all(g3[1] == g3[1, :, 0:1]))):
        return None
    if not (bool(np.array_equal(g2[0], g3[0])) and bool(np.array_equal(g2[1], g3[1]))):
        return None
    return (
        np.ascontiguousarray(g3[0, 0, :], dtype=np.float32),
        np.ascontiguousarray(g3[1, :, 0], dtype=np.float32),
    )


def _match_homog_1d_sites(block: Any) -> List[Dict[str, Any]]:
    sites: List[Dict[str, Any]] = []
    for op in list(block.operations):
        if str(op.name) != "hbir.reshape" or len(op.operands) != 1 or len(op.results) != 1:
            continue
        in_ty = op.operands[0].type
        out_ty = op.results[0].type
        if not (hasattr(in_ty, "shape") and hasattr(out_ty, "shape")):
            continue
        in_sh = [int(d) for d in in_ty.shape]
        out_sh = [int(d) for d in out_ty.shape]
        if len(in_sh) != 3 or in_sh[1:] != [3, 3]:
            continue
        if len(out_sh) != 4 or out_sh[1:] != [3, 3, 1]:
            continue
        if "xf32>" not in str(in_ty):
            continue
        b_dim = in_sh[0]

        mul_op = _single_consumer(op.results[0], "hbir.mul")
        if mul_op is None or len(mul_op.operands) != 2:
            continue
        other_idx = 1 if mul_op.operands[0] == op.results[0] else 0
        grid3 = _const_array_f32(mul_op.operands[other_idx])
        red_op = _single_consumer(mul_op.results[0], "hbir.reduce_sum")
        if red_op is None:
            continue
        sl_op = _single_consumer(red_op.results[0], "hbir.slice")
        if sl_op is None:
            continue
        sub_op = _single_consumer(sl_op.results[0], "hbir.sub")
        if sub_op is None or len(sub_op.operands) != 2:
            continue
        grid2 = _const_array_f32(sub_op.operands[1])
        res4_op = _single_consumer(sub_op.results[0], "hbir.reshape")
        if res4_op is None:
            continue
        r4_sh = [int(d) for d in res4_op.results[0].type.shape]
        if len(r4_sh) != 4 or r4_sh[0] != b_dim or r4_sh[1] != 2:
            continue
        h_dim, w_dim = r4_sh[2], r4_sh[3]
        hw_dim = h_dim * w_dim

        # Strict structural validation of reduce_sum (axis=2), slice (rows 0..1), and transpose ([0,2,3,1]) (F-05)
        mul_sh = _static_shape_of(mul_op.results[0])
        if mul_sh is None or list(mul_sh) != [b_dim, 3, 3, hw_dim]:
            continue
        red_dims_raw = _int_list(red_op, "dims")
        red_dims_norm = [d + 4 if d < 0 else d for d in red_dims_raw]
        if red_dims_norm != [2]:
            continue
        red_attrs = _attr_map(red_op)
        kd_attr = red_attrs.get("keepDim") if "keepDim" in red_attrs else red_attrs.get("keep_dim")
        keep_dim = bool(getattr(kd_attr, "value", str(kd_attr).strip().lower() in ("true", "1"))) if kd_attr is not None else False
        red_sh = _static_shape_of(red_op.results[0])
        expected_red_sh = [b_dim, 3, 1, hw_dim] if keep_dim else [b_dim, 3, hw_dim]
        if red_sh is None or list(red_sh) != expected_red_sh:
            continue
        sl_begin = _int_list(sl_op, "begin")
        sl_end = _int_list(sl_op, "end")
        sl_step = _int_list(sl_op, "step")
        expected_begin = [0] * len(expected_red_sh)
        expected_end = list(expected_red_sh)
        expected_end[1] = 2
        expected_step = [1] * len(expected_red_sh)
        if sl_begin != expected_begin or sl_end != expected_end or sl_step != expected_step:
            continue
        sl_sh = _static_shape_of(sl_op.results[0])
        if sl_sh is None or list(sl_sh) != expected_end:
            continue

        tr_op = _single_consumer(res4_op.results[0], "hbir.transpose")
        if tr_op is None:
            continue
        if _int_list(tr_op, "dims") != [0, 2, 3, 1]:
            continue
        if [int(d) for d in tr_op.results[0].type.shape] != [b_dim, h_dim, w_dim, 2]:
            continue
        sep = verify_separable_homography_grid(grid3, grid2, h_dim, w_dim)
        if sep is None:
            continue
        sites.append({
            "B": b_dim,
            "H": h_dim,
            "W": w_dim,
            "homog_val": op.operands[0],
            "anchor_op": tr_op,
            "x_1d": sep[0],
            "y_1d": sep[1],
            "mod": parse_mod_from_loc(tr_op) or parse_mod_from_loc(op),
        })
    return sites


def _match_sat_clip_ops(block: Any) -> List[Any]:
    """Match E0-proven redundant `f16` `hbir.clip(-65504, 65504)` ops.

    Because IEEE-754 `f32->f16` casts and unchecked `f16` `add`/`sub`/`mul` can overflow to
    `+-Inf` (where `clip(-65504, 65504)` changes `+-Inf` -> `+-65504`), E0 bypass is permitted
    ONLY when static interval analysis proves the input stays strictly within `[-65504, +65504]`.
    """
    from equiv_passes_cse_redund import _static_value_bounds

    matched: List[Any] = []
    bounds_memo: Dict[Any, Any] = {}
    for op in list(block.operations):
        if str(op.name) != "hbir.clip" or len(op.operands) != 1 or len(op.results) != 1:
            continue
        in_ty = str(op.operands[0].type)
        out_ty = str(op.results[0].type)
        if "xf16>" not in in_ty or in_ty != out_ty:
            continue
        attrs = _attr_map(op)
        if "min" not in attrs or "max" not in attrs:
            continue
        try:
            mn = float(FloatAttr(attrs["min"]).value)
            mx = float(FloatAttr(attrs["max"]).value)
        except Exception:
            continue
        # Require exact full-f16 bounds without +1e-3 tolerance (F-05)
        if not (mn <= -F16_MAX_FINITE and mx >= F16_MAX_FINITE):
            continue
        prod = op.operands[0].owner
        pname = str(getattr(prod, "name", ""))
        # Never bypass hbir.cast_type(f32->f16) or unproven f16 arithmetic under E0 (could overflow to +-Inf)
        if pname not in ("hbir.add", "hbir.sub", "hbir.mul"):
            continue
        in_bounds = _static_value_bounds(op.operands[0], bounds_memo)
        if in_bounds is None or in_bounds[0] < mn or in_bounds[1] > mx:
            continue
        matched.append(op)
    return matched


def _match_ln_pre_transpose_pairs(block: Any) -> List[Tuple[Any, Any]]:
    pairs: List[Tuple[Any, Any]] = []
    for op in list(block.operations):
        if str(op.name) != "hbir.layernorm" or len(op.operands) != 1 or len(op.results) != 1:
            continue
        ln_dims = _int_list(op, "dims")
        if len(ln_dims) != 1:
            continue
        d = ln_dims[0]
        tr = op.operands[0].owner
        if str(getattr(tr, "name", "")) != "hbir.transpose" or len(tr.operands) != 1:
            continue
        if len(list(tr.results[0].uses)) != 1:
            continue
        perm = _int_list(tr, "dims")
        rank = len(perm)
        norm_d = d + rank if d < 0 else d
        if norm_d < 0 or norm_d >= rank or perm[norm_d] != norm_d:
            continue
        # Only hoist when transpose is non-trivial
        if perm == list(range(rank)):
            continue
        pairs.append((op, tr))
    return pairs


def _match_concat_flatten_ops(block: Any) -> int:
    count = 0
    for op in list(block.operations):
        if str(op.name) != "hbir.concat":
            continue
        attrs = _attr_map(op)
        if "dim" not in attrs:
            continue
        try:
            dim = int(IntegerAttr(attrs["dim"]).value)
        except Exception:
            continue
        for operand in op.operands:
            ow = operand.owner
            if (
                str(getattr(ow, "name", "")) == "hbir.concat"
                and len(list(ow.results[0].uses)) == 1
                and "dim" in _attr_map(ow)
                and int(IntegerAttr(_attr_map(ow)["dim"]).value) == dim
            ):
                count += 1
                break
    return count


def _is_zero_keepalive_term(val: Any, large_numel: int) -> bool:
    """Detect a small/broadcast zero-keepalive tensor (e.g. `mul(x, 0.0)` or reshape/cast of it)."""
    if _numel(val.type) > int(large_numel * KEEPALIVE_MAX_RATIO):
        return False
    cur = val
    for _ in range(5):
        ow = getattr(cur, "owner", None)
        if ow is None:
            return False
        nm = str(getattr(ow, "name", ""))
        if nm == "hbir.mul" and len(ow.operands) == 2:
            for side in ow.operands:
                arr = _const_array_f32(side)
                if arr is not None and arr.size > 0 and bool(np.all(arr == 0.0)):
                    return True
            return False
        if nm in ("hbir.reshape", "hbir.cast_type", "hbir.slice", "qnt.barrier") and len(ow.operands) >= 1:
            cur = ow.operands[0]
            continue
        return False
    return False


def _match_zero_keepalive_chains(block: Any) -> List[List[Any]]:
    """Find maximal single-use chains `((X + s0) + s1) ... + s_{k-1}` (k >= 2) where `X` is a
    large tensor (`>= 65536` elems) and every `s_i` is a tiny `* 0.0` keepalive broadcast."""
    chains: List[List[Any]] = []
    visited: set = set()
    for op in list(block.operations):
        if op in visited or str(op.name) != "hbir.add" or len(op.operands) != 2 or len(op.results) != 1:
            continue
        out_n = _numel(op.results[0].type)
        if out_n < KEEPALIVE_MIN_LARGE_ELEMS:
            continue
        # Only start at the tail of a chain (whose consumer is NOT another matching keepalive add)
        uses = list(op.results[0].uses)
        if (
            len(uses) == 1
            and str(uses[0].owner.name) == "hbir.add"
            and _numel(uses[0].owner.results[0].type) == out_n
        ):
            nxt = uses[0].owner
            other = nxt.operands[1] if nxt.operands[0] == op.results[0] else nxt.operands[0]
            if _is_zero_keepalive_term(other, out_n):
                continue

        # Walk backward collecting contiguous keepalive adds
        chain_rev: List[Any] = []
        cur = op
        while str(getattr(cur, "name", "")) == "hbir.add" and len(cur.operands) == 2:
            if _numel(cur.results[0].type) != out_n:
                break
            a, b = cur.operands[0], cur.operands[1]
            if _numel(a.type) == out_n and _is_zero_keepalive_term(b, out_n):
                base_val, small_val = a, b
            elif _numel(b.type) == out_n and _is_zero_keepalive_term(a, out_n):
                base_val, small_val = b, a
            else:
                break
            chain_rev.append((cur, base_val, small_val))
            prev_op = getattr(base_val, "owner", None)
            if prev_op is None or len(list(base_val.uses)) != 1:
                break
            cur = prev_op

        if len(chain_rev) >= 2:
            chain_fwd = list(reversed(chain_rev))
            for item in chain_fwd:
                visited.add(item[0])
            chains.append(chain_fwd)
    return chains


def _match_f16_mul_roundtrip_sites(block: Any) -> List[Tuple[Any, Any, Any, Any]]:
    """Find `cast_type(f16->f32)` + `hbir.mul(f32)` + single-use `cast_type(f32->f16)`."""
    sites: List[Tuple[Any, Any, Any, Any]] = []

    def _unwrap_f16_cast(v: Any) -> Optional[Any]:
        ow = getattr(v, "owner", None)
        if ow is not None and str(getattr(ow, "name", "")) == "qnt.barrier" and len(ow.operands) == 1:
            v = ow.operands[0]
            ow = getattr(v, "owner", None)
        if ow is not None and str(getattr(ow, "name", "")) == "hbir.cast_type" and len(ow.operands) == 1:
            src = ow.operands[0]
            if "xf16>" in str(src.type) and "xf32>" in str(v.type):
                return src
        return None

    for op in list(block.operations):
        if str(op.name) != "hbir.mul" or len(op.operands) != 2 or len(op.results) != 1:
            continue
        if "xf32>" not in str(op.results[0].type):
            continue
        a = _unwrap_f16_cast(op.operands[0])
        b = _unwrap_f16_cast(op.operands[1])
        if a is None or b is None:
            continue
        uses = list(op.results[0].uses)
        if len(uses) != 1:
            continue
        c_out = uses[0].owner
        if str(getattr(c_out, "name", "")) != "hbir.cast_type" or "xf16>" not in str(c_out.results[0].type):
            continue
        sites.append((op, a, b, c_out))
    return sites


# ---------------------------------------------------------------------------
# Pass 6: `E-WARP-BATCH` (Pure-E0 0-Byte Bit-Exact Multi-Frame `hbir.warp` Batching)
# ---------------------------------------------------------------------------
def verify_contiguous_warp_batch_group(
    feat_slices: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[int]]],
    grid_slices: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[int]]],
    feat_src_shape: Sequence[int],
    grid_src_shape: Sequence[int],
    branch_c: int,
    h: int,
    w: int,
    quant_and_warp_sigs: Sequence[str],
) -> Optional[Dict[str, int]]:
    """Pure-Python verifier (directly unit-testable without `hbdk4`) proving that `B >= 2`
    sibling single-frame `hbir.warp([1, H, W, C], [1, H, W, 2])` branches are 100% 0-Byte
    Bit-Exact equivalent to a single batched `hbir.warp([B, H, W, C], [B, H, W, 2])`.

    Exact E0 algebraic invariants checked:
      1. `B >= 2` branches, all sharing identical `feat_fq`, `grid_fq`, `out_fq`, and `warp`
         attributes (`len(set(quant_and_warp_sigs)) == 1`, per-tensor scale/bits).
      2. Common feature source has shape `[1, C_total, H, W]` and branch `k` slices contiguous
         channels `[c0 + k*C : c0 + (k+1)*C]` with unit step `[1, 1, 1, 1]`.
      3. Common grid source has shape `[B_total, H, W, 2]` and branch `k` slices contiguous
         batch frames `[g0 + k : g0 + k + 1]` with unit step `[1, 1, 1, 1]`.
    """
    b = len(feat_slices)
    if b < 2 or len(grid_slices) != b or len(quant_and_warp_sigs) != b:
        return None
    if branch_c <= 0 or h <= 0 or w <= 0:
        return None
    if len(set(quant_and_warp_sigs)) != 1:
        return None
    if len(feat_src_shape) != 4 or int(feat_src_shape[0]) != 1:
        return None
    if int(feat_src_shape[2]) != h or int(feat_src_shape[3]) != w:
        return None
    if len(grid_src_shape) != 4 or int(grid_src_shape[1]) != h or int(grid_src_shape[2]) != w or int(grid_src_shape[3]) != 2:
        return None

    c_start0: Optional[int] = None
    g_start0: Optional[int] = None
    for k in range(b):
        fb, fe, fs = [int(x) for x in feat_slices[k][0]], [int(x) for x in feat_slices[k][1]], [int(x) for x in feat_slices[k][2]]
        gb, ge, gs = [int(x) for x in grid_slices[k][0]], [int(x) for x in grid_slices[k][1]], [int(x) for x in grid_slices[k][2]]
        if len(fb) != 4 or len(fe) != 4 or fs != [1, 1, 1, 1]:
            return None
        if len(gb) != 4 or len(ge) != 4 or gs != [1, 1, 1, 1]:
            return None
        if fb[0] != 0 or fe[0] != 1 or fb[2] != 0 or fe[2] != h or fb[3] != 0 or fe[3] != w:
            return None
        if gb[1] != 0 or ge[1] != h or gb[2] != 0 or ge[2] != w or gb[3] != 0 or ge[3] != 2:
            return None
        if c_start0 is None or g_start0 is None:
            c_start0 = fb[1]
            g_start0 = gb[0]
        if fb[1] != c_start0 + k * branch_c or fe[1] != c_start0 + (k + 1) * branch_c:
            return None
        if gb[0] != g_start0 + k or ge[0] != g_start0 + k + 1:
            return None

    assert c_start0 is not None and g_start0 is not None
    c_end = c_start0 + b * branch_c
    g_end = g_start0 + b
    if c_start0 < 0 or c_end > int(feat_src_shape[1]):
        return None
    if g_start0 < 0 or g_end > int(grid_src_shape[0]):
        return None

    return {
        "B": b,
        "C": branch_c,
        "H": h,
        "W": w,
        "feat_c_begin": c_start0,
        "feat_c_end": c_end,
        "feat_full_source": int(c_start0 == 0 and c_end == int(feat_src_shape[1])),
        "grid_b_begin": g_start0,
        "grid_b_end": g_end,
        "grid_full_source": int(g_start0 == 0 and g_end == int(grid_src_shape[0])),
    }


def _static_shape_of(val: Any) -> Optional[Tuple[int, ...]]:
    ty = getattr(val, "type", None)
    if ty is not None and hasattr(ty, "shape"):
        try:
            sh = tuple(int(d) for d in ty.shape)
            return sh if all(d > 0 for d in sh) else None
        except Exception:
            return None
    return None


def _unwrap_barrier_bwd(val: Any) -> Any:
    ow = getattr(val, "owner", None)
    if ow is not None and str(getattr(ow, "name", "")) == "qnt.barrier" and len(ow.operands) == 1:
        return ow.operands[0]
    return val


def _canonical_attr_sig(op: Any, ignore_keys: Sequence[str] = ("_xq_info",)) -> str:
    ig = set(ignore_keys)
    items = sorted((str(na.name), str(na.attr)) for na in op.attributes if str(na.name) not in ig)
    return "|".join(f"{k}={v}" for k, v in items)


def _match_single_frame_warp_branch(val: Any) -> Optional[Dict[str, Any]]:
    v = _unwrap_barrier_bwd(val)
    out_fq = getattr(v, "owner", None)
    if out_fq is None or str(getattr(out_fq, "name", "")) != "qnt.const_fake_quant" or len(out_fq.operands) != 1:
        return None
    if "axis" in _attr_map(out_fq):  # per-channel axis quant not allowed across reshaped batch/channel
        return None
    out_tr = getattr(_unwrap_barrier_bwd(out_fq.operands[0]), "owner", None)
    if out_tr is None or str(getattr(out_tr, "name", "")) != "hbir.transpose" or len(out_tr.operands) != 1:
        return None
    if _int_list(out_tr, "dims") != [0, 3, 1, 2]:
        return None
    warp = getattr(_unwrap_barrier_bwd(out_tr.operands[0]), "owner", None)
    if warp is None or str(getattr(warp, "name", "")) != "hbir.warp" or len(warp.operands) != 2:
        return None
    in_tr = getattr(_unwrap_barrier_bwd(warp.operands[0]), "owner", None)
    grid_fq = getattr(_unwrap_barrier_bwd(warp.operands[1]), "owner", None)
    if in_tr is None or str(getattr(in_tr, "name", "")) != "hbir.transpose" or len(in_tr.operands) != 1:
        return None
    if _int_list(in_tr, "dims") != [0, 2, 3, 1]:
        return None
    if grid_fq is None or str(getattr(grid_fq, "name", "")) != "qnt.const_fake_quant" or len(grid_fq.operands) != 1:
        return None
    if "axis" in _attr_map(grid_fq):
        return None
    feat_fq = getattr(_unwrap_barrier_bwd(in_tr.operands[0]), "owner", None)
    grid_slice = getattr(_unwrap_barrier_bwd(grid_fq.operands[0]), "owner", None)
    if feat_fq is None or str(getattr(feat_fq, "name", "")) != "qnt.const_fake_quant" or len(feat_fq.operands) != 1:
        return None
    if "axis" in _attr_map(feat_fq):
        return None
    if grid_slice is None or str(getattr(grid_slice, "name", "")) != "hbir.slice" or len(grid_slice.operands) < 1:
        return None
    feat_slice = getattr(_unwrap_barrier_bwd(feat_fq.operands[0]), "owner", None)
    if feat_slice is None or str(getattr(feat_slice, "name", "")) != "hbir.slice" or len(feat_slice.operands) < 1:
        return None

    w_sh = _static_shape_of(warp.results[0])
    g_sh = _static_shape_of(grid_fq.results[0])
    if w_sh is None or g_sh is None or len(w_sh) != 4 or len(g_sh) != 4:
        return None
    if w_sh[0] != 1 or g_sh[0] != 1 or g_sh[3] != 2 or w_sh[1] != g_sh[1] or w_sh[2] != g_sh[2]:
        return None

    # Verify element-type consistency along feature chain and grid chain separately (F-06)
    feat_el = str(feat_slice.results[0].type.element_type)
    grid_el = str(grid_slice.results[0].type.element_type)
    if any(str(x.results[0].type.element_type) != feat_el for x in (feat_fq, in_tr, warp, out_tr, out_fq)):
        return None
    if str(grid_fq.results[0].type.element_type) != grid_el:
        return None

    feat_fq_sig = _canonical_attr_sig(feat_fq)
    out_fq_sig = _canonical_attr_sig(out_fq)
    grid_fq_sig = _canonical_attr_sig(grid_fq)
    warp_sig = _canonical_attr_sig(warp)
    sig = f"fel({feat_el})|gel({grid_el})|ffq({feat_fq_sig})|gfq({grid_fq_sig})|ofq({out_fq_sig})|w({warp_sig})"
    return {
        "feat_slice": feat_slice,
        "feat_fq": feat_fq,
        "in_tr": in_tr,
        "grid_slice": grid_slice,
        "grid_fq": grid_fq,
        "warp": warp,
        "out_tr": out_tr,
        "out_fq": out_fq,
        "H": w_sh[1],
        "W": w_sh[2],
        "C": w_sh[3],
        "sig": sig,
    }


def _match_warp_batch_sites(block: Any) -> List[Dict[str, Any]]:
    """Scan `hbir.concat(dim=1)` ops for contiguous siblingruns of `B >= 2` single-frame
    `hbir.warp` chains slicing a common `[1, *, H, W]` feature tensor and `[*, H, W, 2]` grid."""
    sites: List[Dict[str, Any]] = []
    for op in list(block.operations):
        if str(op.name) != "hbir.concat" or len(op.operands) < 2 or len(op.results) != 1:
            continue
        if len(list(op.results[0].uses)) == 0:
            continue
        attrs = _attr_map(op)
        if "dim" not in attrs:
            continue
        try:
            dim = int(IntegerAttr(attrs["dim"]).value)
        except Exception:
            continue
        if dim != 1:
            continue
        out_sh = _static_shape_of(op.results[0])
        if out_sh is None or len(out_sh) != 4 or out_sh[0] != 1:
            continue

        n_ops = len(op.operands)
        parsed = [_match_single_frame_warp_branch(op.operands[i]) for i in range(n_ops)]
        i = 0
        runs_in_concat: List[Dict[str, Any]] = []
        while i < n_ops:
            br0 = parsed[i]
            if br0 is None:
                i += 1
                continue
            feat_src = _unwrap_barrier_bwd(br0["feat_slice"].operands[0])
            grid_src = _unwrap_barrier_bwd(br0["grid_slice"].operands[0])
            feat_src_sh = _static_shape_of(feat_src)
            grid_src_sh = _static_shape_of(grid_src)
            if feat_src_sh is None or grid_src_sh is None:
                i += 1
                continue

            j = i + 1
            while j < n_ops and parsed[j] is not None:
                brj = parsed[j]
                assert brj is not None
                if (
                    _unwrap_barrier_bwd(brj["feat_slice"].operands[0]) != feat_src
                    or _unwrap_barrier_bwd(brj["grid_slice"].operands[0]) != grid_src
                    or brj["C"] != br0["C"]
                    or brj["H"] != br0["H"]
                    or brj["W"] != br0["W"]
                    or brj["sig"] != br0["sig"]
                ):
                    break
                j += 1

            if j - i >= 2:
                run_brs = [parsed[k] for k in range(i, j)]
                f_slices = [
                    (_int_list(b["feat_slice"], "begin"), _int_list(b["feat_slice"], "end"), _int_list(b["feat_slice"], "step"))
                    for b in run_brs
                    if b is not None
                ]
                g_slices = [
                    (_int_list(b["grid_slice"], "begin"), _int_list(b["grid_slice"], "end"), _int_list(b["grid_slice"], "step"))
                    for b in run_brs
                    if b is not None
                ]
                sigs = [b["sig"] for b in run_brs if b is not None]
                meta = verify_contiguous_warp_batch_group(
                    f_slices, g_slices, feat_src_sh, grid_src_sh, br0["C"], br0["H"], br0["W"], sigs
                )
                if meta is not None:
                    runs_in_concat.append({
                        "start_operand_idx": i,
                        "end_operand_idx": j,
                        "branches": run_brs,
                        "feat_src": feat_src,
                        "grid_src": grid_src,
                        "meta": meta,
                    })
                    i = j
                    continue
            i += 1

        if runs_in_concat:
            mod = (
                parse_mod_from_loc(runs_in_concat[0]["branches"][0]["warp"])
                or parse_mod_from_loc(op)
            )
            sites.append({
                "concat_op": op,
                "runs": runs_in_concat,
                "mod": mod,
            })
    return sites


# ---------------------------------------------------------------------------
# Public Scan & Apply Entrypoints
# ---------------------------------------------------------------------------
def scan_bev_patterns(module) -> Dict[str, Any]:
    """Read-only structural scan for all AKO v3.4 built-in reusable pre-convert QAT passes."""
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]

    homog_sites = _match_homog_1d_sites(block)
    sat_clips = _match_sat_clip_ops(block)
    ln_tr_pairs = _match_ln_pre_transpose_pairs(block)
    cat_flat_cnt = _match_concat_flatten_ops(block)
    keepalive_chains = _match_zero_keepalive_chains(block)
    warp_batch_sites = _match_warp_batch_sites(block)
    f16_mul_sites = _match_f16_mul_roundtrip_sites(block)

    warp_branches_saved = sum(
        sum(int(r["meta"]["B"]) - 1 for r in s["runs"])
        for s in warp_batch_sites
    )
    total_e0 = (
        len(homog_sites)
        + len(sat_clips)
        + len(ln_tr_pairs)
        + cat_flat_cnt
        + sum(len(ch) - 1 for ch in keepalive_chains)
        + warp_branches_saved
    )

    return {
        "homog_separable_1d_count": len(homog_sites),
        "homog_separable_1d_sites": [
            {"B": s["B"], "H": s["H"], "W": s["W"], "mod": s["mod"]} for s in homog_sites
        ],
        "f16_sat_clip_count": len(sat_clips),
        "layernorm_pre_transpose_count": len(ln_tr_pairs),
        "concat_flatten_count": cat_flat_cnt,
        "zero_keepalive_chain_count": len(keepalive_chains),
        "zero_keepalive_adds_saved": sum(len(ch) - 1 for ch in keepalive_chains),
        "warp_batch_fusion_count": len(warp_batch_sites),
        "warp_batch_branches_saved": warp_branches_saved,
        "warp_batch_fusion_sites": [
            {
                "mod": s["mod"],
                "runs": [dict(r["meta"]) for r in s["runs"]],
            }
            for s in warp_batch_sites
        ],
        "total_e0_pattern_hits": total_e0,
        "e1_f16_mul_roundtrip_count": len(f16_mul_sites),
        "e1_f16_mul_roundtrip_mods": sorted({parse_mod_from_loc(s[0]) for s in f16_mul_sites if parse_mod_from_loc(s[0])})[:20],
    }


def apply_bev_patterns(
    module,
    *,
    enable_homog_separable_1d: bool = True,
    enable_f16_sat_clip_bypass: bool = True,
    enable_layernorm_pre_transpose: bool = True,
    enable_concat_flatten: bool = True,
    enable_zero_keepalive_reassoc: bool = True,
    enable_warp_batch_fusion: bool = True,
    enable_f16_mul_roundtrip_elim: bool = False,
    allow_mod_prefixes: Sequence[str] = (),
    deny_mod_prefixes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Apply selected AKO v3.4 structural pre-convert QAT `.bc` equivalence passes."""
    assert_pre_convert_qat_bc(module)
    block = module.functions[0].op.regions[0].blocks[0]

    allow_pfxs = tuple(str(p).strip() for p in allow_mod_prefixes if str(p).strip())
    deny_pfxs = tuple(str(p).strip() for p in deny_mod_prefixes if str(p).strip())

    def _mod_permitted(op: Any) -> bool:
        mod = parse_mod_from_loc(op)
        if allow_pfxs and not any(mod.startswith(p) or p in mod for p in allow_pfxs):
            return False
        if deny_pfxs and any(mod.startswith(p) or p in mod for p in deny_pfxs):
            return False
        return True

    stats: Dict[str, Any] = {
        "homog_separable_1d": 0,
        "f16_sat_clip_bypass": 0,
        "layernorm_pre_transpose": 0,
        "concat_flatten": 0,
        "zero_keepalive_adds_saved": 0,
        "warp_batch_fusion_groups": 0,
        "warp_batch_branches_saved": 0,
        "f16_mul_roundtrip_elim": 0,
        "dce_erased": 0,
    }

    with module.module.context:
        # 1. E-HOMOG-1D (exact IEEE-754 left-to-right order, split-channel, 0 4D slice)
        if enable_homog_separable_1d:
            for s in _match_homog_1d_sites(block):
                tr_op = s["anchor_op"]
                if not _mod_permitted(tr_op):
                    continue
                b_dim, h_dim, w_dim = s["B"], s["H"], s["W"]
                hv = s["homog_val"]
                with tr_op.location, InsertionPoint(tr_op):
                    x_c = hbir.constant(s["x_1d"].reshape(1, 1, w_dim, 1))
                    y_c = hbir.constant(s["y_1d"].reshape(1, h_dim, 1, 1))
                    outs = []
                    for row, sub_c in ((0, x_c), (1, y_c)):
                        h0 = hbir.reshape(hbir.slice(hv, [0, row, 0], [b_dim, row + 1, 1], [1, 1, 1]), [b_dim, 1, 1, 1])
                        h1 = hbir.reshape(hbir.slice(hv, [0, row, 1], [b_dim, row + 1, 2], [1, 1, 1]), [b_dim, 1, 1, 1])
                        h2 = hbir.reshape(hbir.slice(hv, [0, row, 2], [b_dim, row + 1, 3], [1, 1, 1]), [b_dim, 1, 1, 1])
                        tx = hbir.mul(h0, x_c)
                        ty = hbir.mul(h1, y_c)
                        s01 = hbir.add(tx, ty)
                        s012 = hbir.add(s01, h2)
                        outs.append(hbir.sub(s012, sub_c))
                    out = hbir.concat(outs, dim=3)
                    tr_op.results[0].replace_all_uses_with(_val_of(out))
                stats["homog_separable_1d"] += 1

        # 2. E-SAT-CLIP
        if enable_f16_sat_clip_bypass:
            for clip_op in _match_sat_clip_ops(block):
                if not _mod_permitted(clip_op):
                    continue
                clip_op.results[0].replace_all_uses_with(clip_op.operands[0])
                stats["f16_sat_clip_bypass"] += 1

        # 3. E-LN-PRE-TR
        if enable_layernorm_pre_transpose and hbir_dialect is not None:
            for ln_op, tr_op in _match_ln_pre_transpose_pairs(block):
                if not _mod_permitted(ln_op):
                    continue
                in_val = tr_op.operands[0]
                ln_attrs = _attr_map(ln_op)
                tr_attrs = _attr_map(tr_op)
                with InsertionPoint(ln_op):
                    new_ln = hbir_dialect.layernorm(
                        in_val.type,
                        in_val,
                        dims=ln_attrs["dims"],
                        eps=ln_attrs["eps"],
                        stash_type=ln_attrs["stash_type"],
                        loc=ln_op.location,
                    )
                    new_tr = hbir_dialect.transpose(
                        ln_op.results[0].type,
                        _val_of(new_ln),
                        dims=tr_attrs["dims"],
                        loc=tr_op.location,
                    )
                ln_op.results[0].replace_all_uses_with(_val_of(new_tr))
                stats["layernorm_pre_transpose"] += 1

        # 4. E-CAT-FLATTEN (fixed-point until no single-use same-axis nested concats remain)
        if enable_concat_flatten:
            changed = True
            while changed:
                changed = False
                for op in list(block.operations):
                    if str(op.name) != "hbir.concat" or not _mod_permitted(op):
                        continue
                    # Skip already-dead concats left behind before final DCE so the fixed-point
                    # loop never re-flattens an orphaned outer concat forever!
                    if len(list(op.results[0].uses)) == 0:
                        continue
                    attrs = _attr_map(op)
                    if "dim" not in attrs:
                        continue
                    dim = int(IntegerAttr(attrs["dim"]).value)
                    new_ins: List[Any] = []
                    did = False
                    for operand in op.operands:
                        ow = operand.owner
                        if (
                            str(getattr(ow, "name", "")) == "hbir.concat"
                            and len(list(ow.results[0].uses)) == 1
                            and "dim" in _attr_map(ow)
                            and int(IntegerAttr(_attr_map(ow)["dim"]).value) == dim
                        ):
                            new_ins.extend(list(ow.operands))
                            did = True
                        else:
                            new_ins.append(operand)
                    if did:
                        with op.location, InsertionPoint(op):
                            nc = hbir.concat(new_ins, dim=dim, output_type=op.results[0].type)
                        op.results[0].replace_all_uses_with(_val_of(nc))
                        op.erase()
                        stats["concat_flatten"] += 1
                        changed = True

        # 5. E-ZERO-KEEPALIVE
        if enable_zero_keepalive_reassoc:
            for chain in _match_zero_keepalive_chains(block):
                tail_op = chain[-1][0]
                if not _mod_permitted(tail_op):
                    continue
                base_val = chain[0][1]
                smalls = [item[2] for item in chain]
                with tail_op.location, InsertionPoint(tail_op):
                    acc = smalls[0]
                    for s_val in smalls[1:]:
                        acc = _val_of(hbir.add(acc, s_val))
                    new_add = hbir.add(base_val, acc, output_type=tail_op.results[0].type)
                tail_op.results[0].replace_all_uses_with(_val_of(new_add))
                stats["zero_keepalive_adds_saved"] += len(chain) - 1

        # 6. E-WARP-BATCH (pure-E0 0-Byte multi-frame `hbir.warp` batch fusion)
        if enable_warp_batch_fusion:
            ctx = module.module.context
            i64_ty = IntegerType.get_signless(64, ctx)

            def _i64_arr(vals: Sequence[int]) -> Any:
                return ArrayAttr.get([IntegerAttr.get(i64_ty, int(v)) for v in vals], ctx)

            reshape_proto = next(
                (o for o in block.operations if str(o.name) == "hbir.reshape" and "foldable" in _attr_map(o)),
                None,
            )
            foldable_attr = (
                reshape_proto.attributes["foldable"]
                if reshape_proto is not None
                else BoolAttr.get(True, ctx)
            )

            for site in _match_warp_batch_sites(block):
                cat_op = site["concat_op"]
                all_branches = [b for run in site["runs"] for b in run["branches"]]
                if not _mod_permitted(cat_op) or not all(_mod_permitted(b["warp"]) for b in all_branches):
                    continue
                cat_elem_ty = cat_op.results[0].type.element_type

                new_cat_operands = list(cat_op.operands)
                # Replace runs from right to left so operand indices stay valid
                for run in reversed(site["runs"]):
                    s_idx = int(run["start_operand_idx"])
                    e_idx = int(run["end_operand_idx"])
                    meta = run["meta"]
                    b_dim = int(meta["B"])
                    c_dim = int(meta["C"])
                    h_dim = int(meta["H"])
                    w_dim = int(meta["W"])
                    br0 = run["branches"][0]
                    feat_val = run["feat_src"]
                    grid_val = run["grid_src"]
                    feat_elem_ty = feat_val.type.element_type
                    grid_elem_ty = grid_val.type.element_type
                    if str(feat_elem_ty) != str(cat_elem_ty):
                        continue

                    def _rt_feat(sh: Sequence[int]) -> Any:
                        return RankedTensorType.get([int(x) for x in sh], feat_elem_ty)

                    def _rt_grid(sh: Sequence[int]) -> Any:
                        return RankedTensorType.get([int(x) for x in sh], grid_elem_ty)

                    with InsertionPoint(cat_op):
                        if not meta["feat_full_source"]:
                            cb, ce = int(meta["feat_c_begin"]), int(meta["feat_c_end"])
                            f_sl = Operation.create(
                                "hbir.slice",
                                results=[_rt_feat([1, b_dim * c_dim, h_dim, w_dim])],
                                operands=[feat_val],
                                attributes={
                                    "begin": _i64_arr([0, cb, 0, 0]),
                                    "end": _i64_arr([1, ce, h_dim, w_dim]),
                                    "step": _i64_arr([1, 1, 1, 1]),
                                    "foldable": foldable_attr,
                                },
                                loc=br0["feat_slice"].location,
                            )
                            feat_val = f_sl.results[0]

                        if not meta["grid_full_source"]:
                            gb, ge = int(meta["grid_b_begin"]), int(meta["grid_b_end"])
                            g_sl = Operation.create(
                                "hbir.slice",
                                results=[_rt_grid([b_dim, h_dim, w_dim, 2])],
                                operands=[grid_val],
                                attributes={
                                    "begin": _i64_arr([gb, 0, 0, 0]),
                                    "end": _i64_arr([ge, h_dim, w_dim, 2]),
                                    "step": _i64_arr([1, 1, 1, 1]),
                                    "foldable": foldable_attr,
                                },
                                loc=br0["grid_slice"].location,
                            )
                            grid_val = g_sl.results[0]

                        feat_qnt = Operation.create(
                            "qnt.const_fake_quant",
                            results=[feat_val.type],
                            operands=[feat_val],
                            attributes=_attr_map(br0["feat_fq"]),
                            loc=br0["feat_fq"].location,
                        )
                        feat_res = Operation.create(
                            "hbir.reshape",
                            results=[_rt_feat([b_dim, c_dim, h_dim, w_dim])],
                            operands=[feat_qnt.results[0]],
                            attributes={
                                "shape": _i64_arr([b_dim, c_dim, h_dim, w_dim]),
                                "foldable": foldable_attr,
                            },
                            loc=br0["feat_slice"].location,
                        )
                        feat_tr = Operation.create(
                            "hbir.transpose",
                            results=[_rt_feat([b_dim, h_dim, w_dim, c_dim])],
                            operands=[feat_res.results[0]],
                            attributes=_attr_map(br0["in_tr"]),
                            loc=br0["in_tr"].location,
                        )
                        grid_qnt = Operation.create(
                            "qnt.const_fake_quant",
                            results=[grid_val.type],
                            operands=[grid_val],
                            attributes=_attr_map(br0["grid_fq"]),
                            loc=br0["grid_fq"].location,
                        )
                        warp_batched = Operation.create(
                            "hbir.warp",
                            results=[_rt_feat([b_dim, h_dim, w_dim, c_dim])],
                            operands=[feat_tr.results[0], grid_qnt.results[0]],
                            attributes=_attr_map(br0["warp"]),
                            loc=br0["warp"].location,
                        )
                        out_tr = Operation.create(
                            "hbir.transpose",
                            results=[_rt_feat([b_dim, c_dim, h_dim, w_dim])],
                            operands=[warp_batched.results[0]],
                            attributes=_attr_map(br0["out_tr"]),
                            loc=br0["out_tr"].location,
                        )
                        out_res = Operation.create(
                            "hbir.reshape",
                            results=[_rt_feat([1, b_dim * c_dim, h_dim, w_dim])],
                            operands=[out_tr.results[0]],
                            attributes={
                                "shape": _i64_arr([1, b_dim * c_dim, h_dim, w_dim]),
                                "foldable": foldable_attr,
                            },
                            loc=br0["out_fq"].location,
                        )
                        out_qnt = Operation.create(
                            "qnt.const_fake_quant",
                            results=[_rt_feat([1, b_dim * c_dim, h_dim, w_dim])],
                            operands=[out_res.results[0]],
                            attributes=_attr_map(br0["out_fq"]),
                            loc=br0["out_fq"].location,
                        )

                    new_cat_operands[s_idx:e_idx] = [out_qnt.results[0]]
                    stats["warp_batch_fusion_groups"] += 1
                    stats["warp_batch_branches_saved"] += b_dim - 1

                if len(new_cat_operands) == 1:
                    # Preserve outer concat `_xq_info` if any before bypassing 1-input concat
                    cat_attrs = _attr_map(cat_op)
                    if "_xq_info" in cat_attrs:
                        with InsertionPoint(cat_op):
                            new_cat = Operation.create(
                                "hbir.concat",
                                results=[cat_op.results[0].type],
                                operands=new_cat_operands,
                                attributes=cat_attrs,
                                loc=cat_op.location,
                            )
                        cat_op.results[0].replace_all_uses_with(new_cat.results[0])
                    else:
                        cat_op.results[0].replace_all_uses_with(new_cat_operands[0])
                else:
                    with InsertionPoint(cat_op):
                        new_cat = Operation.create(
                            "hbir.concat",
                            results=[cat_op.results[0].type],
                            operands=new_cat_operands,
                            attributes=_attr_map(cat_op),
                            loc=cat_op.location,
                        )
                    cat_op.results[0].replace_all_uses_with(new_cat.results[0])

        # 7. E-POSTNORM-F16 (opt-in; OFF on E0 trunk by default)
        if enable_f16_mul_roundtrip_elim:
            for mul_op, a_val, b_val, cast_out in _match_f16_mul_roundtrip_sites(block):
                if not _mod_permitted(mul_op):
                    continue
                with mul_op.location, InsertionPoint(mul_op):
                    new_mul = hbir.mul(a_val, b_val, output_type=cast_out.results[0].type)
                cast_out.results[0].replace_all_uses_with(_val_of(new_mul))
                stats["f16_mul_roundtrip_elim"] += 1

        stats["dce_erased"] = _dce(block)

    module.module.operation.verify()
    return stats
