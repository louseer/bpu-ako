#!/usr/bin/env python3
"""AKO v3.5r2 Phase 3A Safe MAC Geometry Shaping Passes (`bpu-qat-bc-equiv-opt`).

Implements strictly E0 0-Byte Bit-Exact pre-convert QAT HBIR geometry alignment passes
respecting verified R-05 and R-06 contracts:
  1. `E-TOKEN-2D-BALANCE` (`apply_mac_shaping(..., enable_token_2d_balance=True)`):
     - Reshapes `[B, 1, N, C]` 1x1 `hbir.conv` token chains into exact 2D `[B, h2d, w2d, C]`
       (`h2d >= 4, w2d >= 16`) with exit `hbir.reshape` back to `[B, 1, N, K_out]`.
     - Derives `applied_token_prefixes` EXCLUSIVELY from ops actually mutated in the IR
       (never trusting caller-supplied unshaped prefix lists for R-06 `HpcContext` exemption).
  2. `E-CHANNEL-PAD-ALIGN` (`apply_mac_shaping(..., enable_channel_pad_align=True)`):
     - Aligns `K_out` to B30 `32K` tile multiples under three hard R-05 safety invariants:
       (a) Skips any op feeding a residual `hbir.add` (`sumin` `ConvAdd` hardware fusion hazard);
       (b) Skips `groupNum > 1` (depthwise / grouped convolutions — fails closed if unknown);
       (c) Caps dtype-aware static weight byte growth to `<= 32 KiB` AND pad ratio `<= 20%`.
     - Rewrites paired `1x1 hbir.conv` chains via **Paired Zero-Slice** (`W1` output zero-rows +
       `b1` zero-pad + `W2` input zero-cols) with zero runtime `hbir.slice`.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from hbdk4.compiler._mlir_libs._mlir.ir import (
        ArrayAttr,
        InsertionPoint,
        IntegerAttr,
        Operation,
        RankedTensorType,
    )
    from hbdk4.compiler.ops import hbir
except ModuleNotFoundError:
    ArrayAttr: Any = object
    InsertionPoint: Any = object
    IntegerAttr: Any = object
    Operation: Any = object
    RankedTensorType: Any = object
    hbir: Any = None

B30_H_TILE = 4
B30_W_TILE = 16
B30_C_TILE = 8
B30_K_TILE = 32
_J6M_MARCH_TOKENS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2"})
_J6H_MARCH_TOKENS = frozenset({"j6h", "nash-h", "nash_h", "b30h", "bpu_march_bpu30h"})
_S6P_MARCH_TOKENS = frozenset({"s6p", "nash-starry-p", "nash_starry_p", "starry-p", "b30gua", "bpu_march_bpu30gua"})


def resolve_b30_mac_topology(march: Optional[str] = None) -> Dict[str, Any]:
    """Return B30 per-core MAC/VPU/memory topology metadata for J6P, J6H, J6M, or S6P."""
    norm = str(march or "").strip().lower()
    if norm in _J6M_MARCH_TOKENS or norm.startswith(("nash-m", "nash_m", "b30g2", "b30ga")):
        return {
            "chip_key": "j6m",
            "num_cores": 1,
            "tae_engines_per_core": 3,
            "vpu_ees_per_instance": 1,
            "has_fp24_vae": False,
            "l1m_per_core_mb": 6.0,
            "whole_chip_l2m_mb": 0.0,
            "tile_h": B30_H_TILE,
            "tile_w": B30_W_TILE,
            "tile_c": B30_C_TILE,
            "tile_k": B30_K_TILE,
        }
    if norm in _J6H_MARCH_TOKENS or norm.startswith(("nash-h", "nash_h", "b30h")):
        return {
            "chip_key": "j6h",
            "num_cores": 3,
            "tae_engines_per_core": 4,
            "vpu_ees_per_instance": 2,
            "has_fp24_vae": True,
            "l1m_per_core_mb": 8.0,
            "whole_chip_l2m_mb": 24.0,
            "tile_h": B30_H_TILE,
            "tile_w": B30_W_TILE,
            "tile_c": B30_C_TILE,
            "tile_k": B30_K_TILE,
        }
    if norm in _S6P_MARCH_TOKENS or norm.startswith(("nash-starry-p", "nash_starry_p", "b30gua")):
        return {
            "chip_key": "s6p",
            "num_cores": 4,
            "tae_engines_per_core": 4,
            "vpu_ees_per_instance": 2,
            "has_fp24_vae": True,
            "l1m_per_core_mb": 8.0,
            "whole_chip_l2m_mb": 12.0,
            "tile_h": B30_H_TILE,
            "tile_w": B30_W_TILE,
            "tile_c": B30_C_TILE,
            "tile_k": B30_K_TILE,
        }
    return {
        "chip_key": "j6p",
        "num_cores": 4,
        "tae_engines_per_core": 4,
        "vpu_ees_per_instance": 2,
        "has_fp24_vae": True,
        "l1m_per_core_mb": 8.0,
        "whole_chip_l2m_mb": 24.0,
        "tile_h": B30_H_TILE,
        "tile_w": B30_W_TILE,
        "tile_c": B30_C_TILE,
        "tile_k": B30_K_TILE,
    }
MAX_WEIGHT_GROWTH_BYTES = 32 * 1024
MAX_CHANNEL_PAD_RATIO = 0.20
DEFAULT_MAX_TOKEN_PAD_RATIO = 0.02
MIN_GEOM_EFF_GAIN = 0.20
UNKNOWN_GROUP_FAIL_CLOSED = 9999


def _ceil_align(val: int, align: int) -> int:
    v = max(1, int(val))
    return ((v + align - 1) // align) * align


def compute_b30_geom_eff(h: int, w: int, k_out: int, c_in: int) -> float:
    """Evaluate B30 `4H×16W×8C×32K` MAC lane fill."""
    hi, wi, ki, ci = max(1, int(h)), max(1, int(w)), max(1, int(k_out)), max(1, int(c_in))
    return (
        (hi / _ceil_align(hi, B30_H_TILE))
        * (wi / _ceil_align(wi, B30_W_TILE))
        * (ci / _ceil_align(ci, B30_C_TILE))
        * (ki / _ceil_align(ki, B30_K_TILE))
    )


def plan_token_2d_factorization(
    token_len: int,
    *,
    c_in: int = 512,
    k_out: int = 512,
    max_pad_ratio: float = DEFAULT_MAX_TOKEN_PAD_RATIO,
    require_w16_aligned: bool = False,
) -> Optional[Dict[str, Any]]:
    """Find best `(h2d, w2d)` 2D spatial factorization for `1 x token_len` within `max_pad_ratio`.

    When `require_w16_aligned=True` (default for IR scans & rewrites on B30 `Ls16WxC`), only
    candidates with `w2d % B30_W_TILE == 0` (`w2d % 16 == 0`) are accepted so boundary `hbir.reshape`
    ops never trigger `Ls16WxC <-> LsLinear` hardware `TRANS` or L2M spill regressions.
    """
    n = int(token_len)
    if n < 32:
        return None
    before_eff = compute_b30_geom_eff(1, n, k_out, c_in)
    max_n = int(math.floor(n * (1.0 + max(0.0, float(max_pad_ratio)))))

    exact_best: Optional[Dict[str, Any]] = None
    padded_best: Optional[Dict[str, Any]] = None

    for cand_n in range(n, max_n + 1):
        pad_tokens = cand_n - n
        pad_ratio = pad_tokens / float(n)
        lim = int(math.isqrt(cand_n))
        for f1 in range(4, lim + 1):
            if cand_n % f1 != 0:
                continue
            f2 = cand_n // f1
            for h2d, w2d in ((f1, f2), (f2, f1)):
                if h2d < B30_H_TILE or w2d < B30_W_TILE:
                    continue
                if require_w16_aligned and (w2d % B30_W_TILE != 0):
                    continue
                after_eff = compute_b30_geom_eff(h2d, w2d, k_out, c_in) * (n / float(cand_n))
                if after_eff < before_eff + MIN_GEOM_EFF_GAIN:
                    continue
                entry = {
                    "orig_tokens": n,
                    "padded_tokens": cand_n,
                    "pad_tokens": pad_tokens,
                    "pad_ratio": round(pad_ratio, 6),
                    "h2d": h2d,
                    "w2d": w2d,
                    "geom_eff_before": round(before_eff, 4),
                    "geom_eff_after": round(after_eff, 4),
                }
                if pad_tokens == 0:
                    if exact_best is None or after_eff > exact_best["geom_eff_after"]:
                        exact_best = entry
                else:
                    if padded_best is None or after_eff > padded_best["geom_eff_after"]:
                        padded_best = entry

    if exact_best is not None and exact_best["geom_eff_after"] >= 0.70:
        return exact_best
    if exact_best is not None and padded_best is None:
        return exact_best
    if padded_best is not None and (exact_best is None or padded_best["geom_eff_after"] > exact_best["geom_eff_after"] + 0.15):
        return padded_best
    return exact_best


def evaluate_channel_pad_candidate(
    *,
    k_out: int,
    c_in: int,
    kh: int = 1,
    kw: int = 1,
    group: int = 1,
    weight_elem_bytes: int = 1,
    feeds_residual_add: bool = False,
    single_consumer_kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Check all R-05 safety invariants for `K_out -> ceil(K_out/32)*32` zero-padding."""
    if int(group) > 1:
        return {"accepted": False, "reject_reason": "grouped_conv_unsupported"}
    if feeds_residual_add:
        return {"accepted": False, "reject_reason": "feeds_residual_sumin_add"}

    ko = int(k_out)
    padded_ko = _ceil_align(ko, B30_K_TILE)
    pad_ch = padded_ko - ko
    if pad_ch == 0:
        return {"accepted": False, "reject_reason": "already_k32_aligned"}

    pad_ratio = pad_ch / float(max(ko, 1))
    growth_bytes = pad_ch * int(c_in) * int(kh) * int(kw) * max(1, int(weight_elem_bytes))
    if growth_bytes > MAX_WEIGHT_GROWTH_BYTES or pad_ratio > MAX_CHANNEL_PAD_RATIO:
        return {
            "accepted": False,
            "reject_reason": "weight_growth_exceeds_cap",
            "growth_bytes": growth_bytes,
            "pad_ratio": round(pad_ratio, 4),
        }

    cons = str(single_consumer_kind or "").lower()
    mode = (
        "PAIRED_ZERO_SLICE"
        if cons in ("hbir.conv1x1", "hbir.linear", "conv1x1", "linear")
        else "TRAILING_SLICE_GUARDED"
    )
    return {
        "accepted": True,
        "mode": mode,
        "orig_k_out": ko,
        "padded_k_out": padded_ko,
        "pad_channels": pad_ch,
        "pad_ratio": round(pad_ratio, 4),
        "growth_bytes": growth_bytes,
    }


def pad_paired_conv1x1_weights(
    w1: np.ndarray,
    b1: Optional[np.ndarray],
    w2: np.ndarray,
    *,
    padded_k: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Zero-pad producer `W1[K1, C0]`/`b1[K1, ...]` rows and consumer `W2[K2, K1]` columns (`0-Byte Bit-Exact`)."""
    k1 = w1.shape[0]
    pad = int(padded_k) - k1
    if pad <= 0:
        return w1.copy(), (b1.copy() if b1 is not None else None), w2.copy()

    w1_pad_spec = [(0, pad)] + [(0, 0)] * (w1.ndim - 1)
    w1_out = np.pad(w1, w1_pad_spec, mode="constant", constant_values=0)

    b1_out: Optional[np.ndarray] = None
    if b1 is not None:
        b1_pad_spec = [(0, pad)] + [(0, 0)] * (b1.ndim - 1)
        b1_out = np.pad(b1, b1_pad_spec, mode="constant", constant_values=0)

    in_axis = 1 if w2.shape[1] == k1 else (w2.ndim - 1)
    w2_pad_spec = [(0, pad if ax == in_axis else 0) for ax in range(w2.ndim)]
    w2_out = np.pad(w2, w2_pad_spec, mode="constant", constant_values=0)
    return w1_out, b1_out, w2_out


def write_mac_shaped_prefixes(out_json: str, prefixes: Sequence[str]) -> str:
    """Persist reshaped token module prefixes so `bpu-qat-bc-hpc-opt` exempts them (`R-06`)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    clean = sorted({str(p).strip() for p in prefixes if str(p).strip()})
    payload = {"schema_version": "ako-mac-shaped-prefixes-v1", "prefixes": clean}
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return os.path.abspath(out_json)


def load_mac_shaped_prefixes(path: Optional[str]) -> List[str]:
    if not path or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if isinstance(doc, dict):
        return [str(x).strip() for x in (doc.get("prefixes") or []) if str(x).strip()]
    return []


def filter_hpc_regions_for_shaped_prefixes(
    regions: Sequence[Mapping[str, Any]],
    shaped_prefixes: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Exempt any `HpcContext` region whose `mod_prefixes` overlap `mac_shaped_prefixes` (`R-06`)."""
    shaped = tuple(str(s).strip() for s in shaped_prefixes if str(s).strip())
    if not shaped:
        return [dict(r) for r in regions], []

    kept: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for r in regions:
        r_pfxs = tuple(str(p).strip() for p in (r.get("mod_prefixes") or ()))
        hit = any(
            rp == sp or rp.startswith(sp + ".") or sp.startswith(rp + ".")
            for rp in r_pfxs
            for sp in shaped
        )
        if hit:
            skipped.append(str(r.get("name") or ",".join(r_pfxs)))
        else:
            kept.append(dict(r))
    return kept, skipped


def _extract_group_num(op: Any) -> int:
    """Extract HBIR `groupNum` (or `group`), failing closed (`9999`) if unreadable."""
    attrs = getattr(op, "attributes", None)
    if attrs is None:
        return UNKNOWN_GROUP_FAIL_CLOSED
    raw = None
    if isinstance(attrs, Mapping):
        raw = attrs.get("groupNum", attrs.get("group"))
    else:
        try:
            if "groupNum" in attrs:
                raw = attrs["groupNum"]
            elif "group" in attrs:
                raw = attrs["group"]
            else:
                for na in attrs:
                    if str(getattr(na, "name", "")) in ("groupNum", "group"):
                        raw = getattr(na, "attr", None)
                        break
        except Exception:
            return UNKNOWN_GROUP_FAIL_CLOSED
    if raw is None:
        return 1
    if hasattr(raw, "value"):
        return int(raw.value)
    try:
        return int(IntegerAttr(raw).value)
    except Exception:
        return UNKNOWN_GROUP_FAIL_CLOSED


def _infer_weight_elem_bytes(op: Any) -> int:
    """Infer quantized weight element byte width (`1` for int8, `2` for i16/f16, `4` for f32)."""
    if len(getattr(op, "operands", ())) < 2:
        return 1
    w_val = op.operands[1]
    elem_str = str(getattr(getattr(w_val, "type", None), "element_type", "")).lower()
    if "16" in elem_str:
        return 2
    ow = getattr(w_val, "owner", None)
    for _ in range(3):
        if ow is None:
            break
        if str(getattr(ow, "name", "")) == "qnt.const_fake_quant":
            for na in getattr(ow, "attributes", ()):
                k = str(getattr(na, "name", ""))
                v = str(getattr(na, "attr", "")).lower()
                if (k == "bits" and "16" in v) or (k == "dtype" and "16" in v):
                    return 2
            return 1
        ops_in = getattr(ow, "operands", ())
        ow = getattr(ops_in[0], "owner", None) if ops_in else None
    return 1


def scan_mac_shaping_opportunities(module: Any, march: Optional[str] = None) -> Dict[str, Any]:
    """Non-destructively scan a pre-convert QAT HBIR module for Token-2D & K32 channel pad sites."""
    from equiv_passes_cse_redund import parse_mod_from_loc

    fn = module.functions[0]
    block = fn.op.regions[0].blocks[0]
    token_sites: List[Dict[str, Any]] = []
    channel_sites: List[Dict[str, Any]] = []

    for op in block.operations:
        name = str(op.name)
        if name not in ("hbir.conv", "hbir.conv2d", "hbir.linear") or len(op.results) == 0:
            continue
        res_ty = op.results[0].type
        shape = [int(d) for d in (getattr(res_ty, "shape", ()) or ())]
        mod_name = parse_mod_from_loc(op)
        if len(shape) == 4 and shape[1] == 1 and shape[2] >= 64:
            in_sh4 = [int(d) for d in (getattr(op.operands[0].type, "shape", ()) or ())]
            c_in4 = in_sh4[-1] if in_sh4 else shape[3]
            plan = plan_token_2d_factorization(shape[2], c_in=c_in4, k_out=shape[3], require_w16_aligned=True)
            if plan is not None:
                token_sites.append({"mod": mod_name, "op": name, "shape": shape, "plan": plan})
        elif len(shape) == 3 and name == "hbir.linear":
            is_w_maj = shape[1] >= 64
            is_h_maj = shape[1] == 1 and shape[0] >= 64
            if is_w_maj or is_h_maj:
                in_sh3 = [int(d) for d in (getattr(op.operands[0].type, "shape", ()) or ())]
                c_in3 = in_sh3[-1] if in_sh3 else shape[-1]
                tok_n = shape[1] if is_w_maj else shape[0]
                plan = plan_token_2d_factorization(
                    tok_n, c_in=c_in3, k_out=shape[-1], max_pad_ratio=0.0, require_w16_aligned=True
                )
                if plan is not None:
                    e0_safe = _linear_3d_is_e0_safe(op, int(plan["pad_tokens"]))
                    token_sites.append({"mod": mod_name, "op": name, "shape": shape, "e0_safe": e0_safe, "plan": plan})

        if name in ("hbir.conv", "hbir.conv2d") and len(shape) == 4:
            k_out = shape[-1]
            if k_out % B30_K_TILE != 0:
                uses = list(op.results[0].uses)
                feeds_add = any("add" in str(u.owner.name) for u in uses)
                grp = _extract_group_num(op)
                in_sh = [int(d) for d in (getattr(op.operands[0].type, "shape", ()) or ())]
                c_in = in_sh[-1] if in_sh else k_out
                w_sh = [int(d) for d in (getattr(op.operands[1].type, "shape", (1, 1, 1, 1)) or (1, 1, 1, 1))]
                kh = w_sh[1] if len(w_sh) == 4 else 1
                kw = w_sh[2] if len(w_sh) == 4 else 1
                elem_b = _infer_weight_elem_bytes(op)
                cons_kind = (
                    "hbir.conv1x1"
                    if (len(uses) == 1 and str(uses[0].owner.name) in ("hbir.conv", "hbir.linear"))
                    else None
                )
                ev = evaluate_channel_pad_candidate(
                    k_out=k_out,
                    c_in=c_in,
                    kh=kh,
                    kw=kw,
                    group=grp,
                    weight_elem_bytes=elem_b,
                    feeds_residual_add=feeds_add,
                    single_consumer_kind=cons_kind,
                )
                if ev.get("accepted"):
                    channel_sites.append({"mod": mod_name, "op": name, **ev})

    result: Dict[str, Any] = {
        "token_2d_balance_count": len(token_sites),
        "token_2d_sites": token_sites[:20],
        "channel_pad_align_count": len(channel_sites),
        "channel_pad_sites": channel_sites[:20],
    }
    if march is not None:
        result["chip_topology"] = resolve_b30_mac_topology(march)
    return result


def _val_of(x: Any) -> Any:
    if hasattr(x, "results") and len(x.results) > 0:
        return x.results[0]
    return getattr(x, "value", x)


def _erase_dead_ops(block: Any, max_rounds: int = 16) -> int:
    """Iteratively erase dead operations (except `func.return`) left behind after IR rewrites."""
    total = 0
    for _ in range(max_rounds):
        removed = 0
        for op in reversed(list(block.operations)):
            if str(getattr(op, "name", "")) == "func.return":
                continue
            results = getattr(op, "results", ())
            if len(results) > 0 and all(len(list(r.uses)) == 0 for r in results):
                op.erase()
                removed += 1
        total += removed
        if removed == 0:
            break
    return total


def _fq_spans_zero(fq_op: Any) -> bool:
    """Verify `min <= 0.0 <= max` across all channels so zero-padded weights quantize to exact 0."""
    try:
        mns = [float(getattr(x, "value", float(str(x).split(":")[0]))) for x in fq_op.attributes["min"]]
        mxs = [float(getattr(x, "value", float(str(x).split(":")[0]))) for x in fq_op.attributes["max"]]
        return bool(mns) and bool(mxs) and all(lo <= 0.0 for lo in mns) and all(hi >= 0.0 for hi in mxs)
    except Exception:
        return False


def _mod_allowed(mod_name: str, allow: Sequence[str], deny: Sequence[str]) -> bool:
    if any(mod_name == d or mod_name.startswith(d + ".") for d in deny if d):
        return False
    if not allow:
        return True
    return any(mod_name == a or mod_name.startswith(a + ".") for a in allow if a)


MAX_CONVADD_RESIDUAL_HOPS: int = 4

_TRANSPARENT_RESIDUAL_OPS: Set[str] = {
    "hbir.cast_type",
    "hbir.reshape",
    "hbir.transpose",
    "qnt.const_fake_quant",
    "qnt.barrier",
}


def _reaches_residual_add(op: Any, max_hops: int = MAX_CONVADD_RESIDUAL_HOPS) -> bool:
    """Return True if `op`'s output reaches an `hbir.add` within `max_hops` unary layout/cast/quant ops
    (which `hbdk4.compiler.convert()` fuses into `b30.conv2d` `sumin`, so inserting an exit `reshape`
    would split `ConvAdd` into `Conv + FADD` and introduce 1-ULP rounding drift)."""
    frontier = [op]
    visited: Set[int] = {id(op)}
    for _ in range(max_hops):
        nxt: List[Any] = []
        for cur in frontier:
            for r in getattr(cur, "results", ()):
                for u in getattr(r, "uses", ()):
                    ow = getattr(u, "owner", None)
                    if ow is None or id(ow) in visited:
                        continue
                    visited.add(id(ow))
                    ow_name = str(getattr(ow, "name", ""))
                    if ow_name == "hbir.add":
                        return True
                    if ow_name in _TRANSPARENT_RESIDUAL_OPS:
                        nxt.append(ow)
        if not nxt:
            break
        frontier = nxt
    return False


def _linear_3d_is_e0_safe(op: Any, pad_tokens: int) -> bool:
    """3D `hbir.linear` -> 4D `[B, h2d, w2d, C]` is strictly 0-byte E0-exact iff `pad_tokens == 0`
    and its output does not feed a fusible `ConvAdd` (`sumin`) `hbir.add` within `MAX_CONVADD_RESIDUAL_HOPS`."""
    if pad_tokens != 0:
        return False
    return not _reaches_residual_add(op, max_hops=MAX_CONVADD_RESIDUAL_HOPS)


def _apply_token_2d_conv_balance(
    module: Any,
    allow_pfxs: Sequence[str],
    deny_pfxs: Sequence[str],
    max_pad_ratio: float = DEFAULT_MAX_TOKEN_PAD_RATIO,
    *,
    allow_e1_linear_shaping: bool = False,
) -> Tuple[int, List[str]]:
    """Rewrite NHWC `[B, 1, N, C]` 1x1 `hbir.conv` and 3D `[B, N, C]` / `[N, 1, C]` `hbir.linear` ops into 2D `[B, h2d, w2d, C]`.

    3D `hbir.linear` always enforces exact zero-padding factorization (`pad_tokens == 0`) so `convert()`
    cleanly lowers `hbir.linear` to `b30.conv2d` with 0 CPU `hbtl` fallback. In default E0 mode
    (`allow_e1_linear_shaping=False`), 3D `hbir.linear` rewrites are further restricted to sites that
    do not reach a residual `hbir.add` (`sumin` `ConvAdd` fusion) within `MAX_CONVADD_RESIDUAL_HOPS`
    (verified 0-byte bit-exact). In E1 mode (`allow_e1_linear_shaping=True`), residual-branch 3D
    `hbir.linear` sites are also shaped.
    """
    if hbir is None:
        return 0, []
    from equiv_passes_cse_redund import _int_list, parse_mod_from_loc

    block = module.functions[0].op.regions[0].blocks[0]
    rewritten = 0
    shaped_mods: Set[str] = set()

    with module.module.context:
        for op in list(block.operations):
            op_name = str(op.name)
            if op_name == "hbir.conv" and len(op.results) > 0 and len(op.operands) >= 2:
                attrs_s = {str(na.name): str(na.attr) for na in op.attributes}
                if "true" not in attrs_s.get("channelLast", "true").lower() or _extract_group_num(op) != 1:
                    continue
                mod_name = parse_mod_from_loc(op)
                if not _mod_allowed(mod_name, allow_pfxs, deny_pfxs):
                    continue
                out_ty = op.results[0].type
                in_ty = op.operands[0].type
                w_ty = op.operands[1].type
                out_sh = [int(d) for d in out_ty.shape]
                in_sh = [int(d) for d in in_ty.shape]
                w_sh = [int(d) for d in w_ty.shape]
                if len(out_sh) != 4 or len(in_sh) != 4 or out_sh[1] != 1 or in_sh[1] != 1:
                    continue
                if len(w_sh) != 4 or w_sh[1] != 1 or w_sh[2] != 1:
                    continue
                if _int_list(op, "stride") != [1, 1] or _int_list(op, "pad") != [0, 0, 0, 0]:
                    continue
                plan = plan_token_2d_factorization(
                    out_sh[2], c_in=in_sh[3], k_out=out_sh[3], max_pad_ratio=max_pad_ratio, require_w16_aligned=True
                )
                if plan is None:
                    continue

                b_dim, orig_n = out_sh[0], out_sh[2]
                pad_tok, padded_n = int(plan["pad_tokens"]), int(plan["padded_tokens"])
                h2d, w2d = int(plan["h2d"]), int(plan["w2d"])
                c_in, k_out = in_sh[3], out_sh[3]
                elem_ty = out_ty.element_type

                with op.location, InsertionPoint(op):
                    act_in = op.operands[0]
                    if pad_tok > 0:
                        z_const = _val_of(hbir.constant(np.zeros((b_dim, 1, pad_tok, c_in), dtype=np.float32)))
                        if str(in_ty.element_type) != "f32":
                            z_const = _val_of(
                                hbir.cast_type(z_const, output_type=RankedTensorType.get([b_dim, 1, pad_tok, c_in], in_ty.element_type))
                            )
                        act_in = _val_of(
                            hbir.concat([act_in, z_const], dim=2, output_type=RankedTensorType.get([b_dim, 1, padded_n, c_in], in_ty.element_type))
                        )
                    in_2d = _val_of(
                        hbir.reshape(act_in, (b_dim, h2d, w2d, c_in), output_type=RankedTensorType.get([b_dim, h2d, w2d, c_in], in_ty.element_type))
                    )
                    conv_2d = Operation.create(
                        "hbir.conv",
                        results=[RankedTensorType.get([b_dim, h2d, w2d, k_out], elem_ty)],
                        operands=[in_2d] + list(op.operands[1:]),
                        attributes={str(na.name): na.attr for na in op.attributes},
                        loc=op.location,
                    )
                    out_val = _val_of(
                        hbir.reshape(conv_2d.results[0], (b_dim, 1, padded_n, k_out), output_type=RankedTensorType.get([b_dim, 1, padded_n, k_out], elem_ty))
                    )
                    if pad_tok > 0:
                        out_val = _val_of(
                            hbir.slice(out_val, [0, 0, 0, 0], [b_dim, 1, orig_n, k_out], [1, 1, 1, 1], output_type=out_ty)
                        )
                    op.results[0].replace_all_uses_with(out_val)
                    op.erase()
                    rewritten += 1
                    if mod_name:
                        shaped_mods.add(mod_name)

            elif op_name == "hbir.linear" and len(op.results) == 1 and len(op.operands) >= 2:
                mod_name = parse_mod_from_loc(op)
                if not _mod_allowed(mod_name, allow_pfxs, deny_pfxs):
                    continue
                out_ty = op.results[0].type
                in_ty = op.operands[0].type
                out_sh = [int(d) for d in out_ty.shape]
                in_sh = [int(d) for d in in_ty.shape]
                if len(out_sh) != 3 or len(in_sh) != 3 or out_sh[0] != in_sh[0] or out_sh[1] != in_sh[1]:
                    continue
                is_w_major = out_sh[0] >= 1 and out_sh[1] >= 64
                is_h_major = out_sh[1] == 1 and out_sh[0] >= 64
                if not (is_w_major or is_h_major):
                    continue

                # 3D `hbir.linear` MUST always use exact zero-padding factorization (`max_pad_ratio=0.0`),
                # because inserting a pre-reshape `hbir.concat` breaks `convert()` lowering to `b30.conv2d`
                # and leaves a CPU `hbtl.call: native::Linear` fallback.
                if is_w_major:
                    b_dim, orig_n, tok_axis = out_sh[0], out_sh[1], 1
                else:
                    b_dim, orig_n, tok_axis = 1, out_sh[0], 0

                plan = plan_token_2d_factorization(
                    orig_n, c_in=in_sh[2], k_out=out_sh[2], max_pad_ratio=0.0, require_w16_aligned=True
                )
                if plan is None:
                    continue
                pad_tok, padded_n = int(plan["pad_tokens"]), int(plan["padded_tokens"])
                if not allow_e1_linear_shaping and not _linear_3d_is_e0_safe(op, pad_tok):
                    continue

                h2d, w2d = int(plan["h2d"]), int(plan["w2d"])
                c_in, k_out = in_sh[2], out_sh[2]
                elem_ty = out_ty.element_type

                with op.location, InsertionPoint(op):
                    act_in = op.operands[0]
                    in_2d = _val_of(
                        hbir.reshape(act_in, (b_dim, h2d, w2d, c_in), output_type=RankedTensorType.get([b_dim, h2d, w2d, c_in], in_ty.element_type))
                    )
                    lin_2d = Operation.create(
                        "hbir.linear",
                        results=[RankedTensorType.get([b_dim, h2d, w2d, k_out], elem_ty)],
                        operands=[in_2d] + list(op.operands[1:]),
                        attributes={str(na.name): na.attr for na in op.attributes},
                        loc=op.location,
                    )
                    orig_out_sh = (b_dim, orig_n, k_out) if tok_axis == 1 else (orig_n, 1, k_out)
                    out_val = _val_of(
                        hbir.reshape(lin_2d.results[0], orig_out_sh, output_type=out_ty)
                    )
                    op.results[0].replace_all_uses_with(out_val)
                    op.erase()
                    rewritten += 1
                    if mod_name:
                        shaped_mods.add(mod_name)

    if rewritten > 0:
        _erase_dead_ops(block)
    return rewritten, sorted(shaped_mods)


def _apply_channel_pad_paired_conv1x1(
    module: Any,
    allow_pfxs: Sequence[str],
    deny_pfxs: Sequence[str],
) -> int:
    """Apply R-05 Paired Zero-Slice `K_out -> ceil(K_out/32)*32` on static `1x1 hbir.conv -> 1x1 hbir.conv`."""
    if hbir is None:
        return 0
    from equiv_passes_cse_redund import parse_mod_from_loc
    from equiv_passes_fusion import _extract_constant_f32_1d, _extract_conv1x1_weight_fq, _is_scalar_fq

    block = module.functions[0].op.regions[0].blocks[0]
    rewritten = 0

    with module.module.context:
        for op in list(block.operations):
            if len(getattr(op, "results", ())) == 0 or str(op.name) != "hbir.conv":
                continue
            if all(len(list(r.uses)) == 0 for r in op.results):
                continue
            mod_name = parse_mod_from_loc(op)
            if not _mod_allowed(mod_name, allow_pfxs, deny_pfxs):
                continue
            c1_info = _extract_conv1x1_weight_fq(op)
            if c1_info is None:
                continue
            wfq1_val, k1, c0, _ = c1_info
            if k1 % B30_K_TILE == 0:
                continue

            mid_ops: List[Any] = []
            cur_val = op.results[0]
            ok_chain = True
            for _ in range(3):
                uses = list(cur_val.uses)
                if len(uses) != 1:
                    ok_chain = False
                    break
                nxt = uses[0].owner
                nm = str(nxt.name)
                if nm == "hbir.relu" or (_is_scalar_fq(nxt) and len(nxt.operands) == 1 and _fq_spans_zero(nxt)):
                    if not _mod_allowed(parse_mod_from_loc(nxt), allow_pfxs, deny_pfxs):
                        ok_chain = False
                        break
                    mid_ops.append(nxt)
                    cur_val = nxt.results[0]
                    continue
                break
            uses_end = list(cur_val.uses)
            if not ok_chain or len(uses_end) != 1 or uses_end[0].operand_number != 0:
                continue
            op2 = uses_end[0].owner
            if not _mod_allowed(parse_mod_from_loc(op2), allow_pfxs, deny_pfxs):
                continue
            c2_info = _extract_conv1x1_weight_fq(op2)
            if c2_info is None or c2_info[2] != k1:
                continue
            wfq2_val, k2, _, _ = c2_info
            wfq1_op, wfq2_op = wfq1_val.owner, wfq2_val.owner
            if not (_fq_spans_zero(wfq1_op) and _fq_spans_zero(wfq2_op)):
                continue

            # Preserve exact weight element types (reject non-f32 weights explicitly instead of silently coercing)
            w1_elem_ty = wfq1_op.results[0].type.element_type
            w2_elem_ty = wfq2_op.results[0].type.element_type
            if str(w1_elem_ty) != "f32" or str(w2_elem_ty) != "f32":
                continue
            if len(op.operands) == 3 and str(op.operands[2].type.element_type) != "f32":
                continue

            ev = evaluate_channel_pad_candidate(
                k_out=k1, c_in=c0, kh=1, kw=1, group=1,
                weight_elem_bytes=_infer_weight_elem_bytes(op),
                feeds_residual_add=False, single_consumer_kind="hbir.conv1x1",
            )
            if not ev.get("accepted") or ev.get("mode") != "PAIRED_ZERO_SLICE":
                continue

            padded_k = int(ev["padded_k_out"])
            pad_ch = padded_k - k1
            w1_np = np.array(wfq1_op.operands[0].owner.attributes["values"], dtype=np.float32)
            w2_np = np.array(wfq2_op.operands[0].owner.attributes["values"], dtype=np.float32)
            b1_np = _extract_constant_f32_1d(op.operands[2].owner, k1) if len(op.operands) == 3 else None
            w1_p, b1_p, w2_p = pad_paired_conv1x1_weights(w1_np, b1_np, w2_np, padded_k=padded_k)

            with op.location, InsertionPoint(op):
                wc1 = _val_of(hbir.constant(np.ascontiguousarray(w1_p, dtype=np.float32)))
                mns1 = list(wfq1_op.attributes["min"])
                mxs1 = list(wfq1_op.attributes["max"])
                a1 = {str(na.name): na.attr for na in wfq1_op.attributes}
                if len(mns1) == k1:
                    a1["min"] = ArrayAttr.get(mns1 + [mns1[-1]] * pad_ch)
                    a1["max"] = ArrayAttr.get(mxs1 + [mxs1[-1]] * pad_ch)
                wfq1_new = Operation.create(
                    "qnt.const_fake_quant",
                    results=[RankedTensorType.get([padded_k, c0, 1, 1], w1_elem_ty)],
                    operands=[wc1],
                    attributes=a1,
                    loc=wfq1_op.location,
                )
                w1_tr = _val_of(hbir.transpose(wfq1_new.results[0], [0, 2, 3, 1]))
                n_d, h_d, w_d, _ = [int(d) for d in op.results[0].type.shape]
                c1_ops = [op.operands[0], w1_tr]
                if b1_p is not None:
                    c1_ops.append(_val_of(hbir.constant(np.ascontiguousarray(b1_p, dtype=np.float32))))
                cur_new = Operation.create(
                    "hbir.conv",
                    results=[RankedTensorType.get([n_d, h_d, w_d, padded_k], op.results[0].type.element_type)],
                    operands=c1_ops,
                    attributes={str(na.name): na.attr for na in op.attributes},
                    loc=op.location,
                ).results[0]
                for mop in mid_ops:
                    cur_new = Operation.create(
                        str(mop.name),
                        results=[RankedTensorType.get([n_d, h_d, w_d, padded_k], mop.results[0].type.element_type)],
                        operands=[cur_new],
                        attributes={str(na.name): na.attr for na in mop.attributes},
                        loc=mop.location,
                    ).results[0]

            with op2.location, InsertionPoint(op2):
                wc2 = _val_of(hbir.constant(np.ascontiguousarray(w2_p, dtype=np.float32)))
                wfq2_new = Operation.create(
                    "qnt.const_fake_quant",
                    results=[RankedTensorType.get([k2, padded_k, 1, 1], w2_elem_ty)],
                    operands=[wc2],
                    attributes={str(na.name): na.attr for na in wfq2_op.attributes},
                    loc=wfq2_op.location,
                )
                w2_tr = _val_of(hbir.transpose(wfq2_new.results[0], [0, 2, 3, 1]))
                op2_new = Operation.create(
                    "hbir.conv",
                    results=[op2.results[0].type],
                    operands=[cur_new, w2_tr] + list(op2.operands[2:]),
                    attributes={str(na.name): na.attr for na in op2.attributes},
                    loc=op2.location,
                )
                op2.results[0].replace_all_uses_with(op2_new.results[0])
                # Do NOT call op2.erase() inside the loop (prevents use-after-erase on A->B->C chains;
                # _erase_dead_ops(block) reclaims dead op2, mid_ops, and op safely after the loop).
                rewritten += 1

    if rewritten > 0:
        _erase_dead_ops(block)
    return rewritten


def apply_mac_shaping(
    module: Any,
    *,
    enable_token_2d_balance: bool = False,
    enable_channel_pad_align: bool = False,
    allow_e1_linear_shaping: bool = False,
    allow_mod_prefixes: Sequence[str] = (),
    deny_mod_prefixes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Scan and apply enabled Phase 3A MAC geometry shaping passes; return verified stats."""
    from equiv_passes_cse_redund import assert_pre_convert_qat_bc

    assert_pre_convert_qat_bc(module)
    scan_before = scan_mac_shaping_opportunities(module)
    tok_rewritten = 0
    ch_rewritten = 0
    shaped_prefixes: List[str] = []
    if enable_token_2d_balance:
        tok_rewritten, shaped_prefixes = _apply_token_2d_conv_balance(
            module,
            allow_mod_prefixes,
            deny_mod_prefixes,
            allow_e1_linear_shaping=allow_e1_linear_shaping,
        )
    if enable_channel_pad_align:
        ch_rewritten = _apply_channel_pad_paired_conv1x1(
            module, allow_mod_prefixes, deny_mod_prefixes
        )
    if (tok_rewritten > 0 or ch_rewritten > 0) and hasattr(module, "module"):
        module.module.operation.verify()
    return {
        "enable_token_2d_balance": bool(enable_token_2d_balance),
        "enable_channel_pad_align": bool(enable_channel_pad_align),
        "allow_e1_linear_shaping": bool(allow_e1_linear_shaping),
        "token_2d_rewritten": tok_rewritten,
        "channel_pad_rewritten": ch_rewritten,
        "applied_token_prefixes": shaped_prefixes,
        "scan": scan_before,
    }
