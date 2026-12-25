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

Built-in Opt-In E1-Eligible Pass (scanned by default, OFF on E0 trunk unless opted in):
  6. `E-POSTNORM-F16` (`enable_f16_mul_roundtrip_elim`):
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
        FloatAttr,
        InsertionPoint,
        IntegerAttr,
        Operation,
        RankedTensorType,
        Value,
    )
    from hbdk4.compiler.dialects import hbir as hbir_dialect
    from hbdk4.compiler.ops import hbir
except ImportError:  # allow pure-Python unit tests without hbdk4 installed
    FloatAttr = InsertionPoint = IntegerAttr = Operation = RankedTensorType = Value = Any  # type: ignore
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
        tr_op = _single_consumer(res4_op.results[0], "hbir.transpose")
        if tr_op is None:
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
    matched: List[Any] = []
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
        if not (mn <= -F16_MAX_FINITE + 1e-3 and mx >= F16_MAX_FINITE - 1e-3):
            continue
        prod = op.operands[0].owner
        pname = str(getattr(prod, "name", ""))
        # Accept direct f16 add/sub/mul OR cast_type(f32->f16) fed by add/sub/mul
        if pname == "hbir.cast_type" and len(prod.operands) == 1:
            prod = prod.operands[0].owner
            pname = str(getattr(prod, "name", ""))
        if pname not in ("hbir.add", "hbir.sub", "hbir.mul"):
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
    f16_mul_sites = _match_f16_mul_roundtrip_sites(block)

    total_e0 = (
        len(homog_sites)
        + len(sat_clips)
        + len(ln_tr_pairs)
        + cat_flat_cnt
        + sum(len(ch) - 1 for ch in keepalive_chains)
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

        # 6. E-POSTNORM-F16 (opt-in; OFF on E0 trunk by default)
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
