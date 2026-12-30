#!/usr/bin/env python3
"""AKO v4.5 IR-Guided Compiler Knob Synthesizer (`ir_knob_synthesizer.py`).

Replaces blind hardcoded constants (`SPLIT_K=2048`, `UNFOLD_MAX_Q=128`, unchecked `MixSoftmax`)
with deterministic first-principles synthesis directly from read-only pre-convert `.bc` shapes
and HBDK4 C++ compiler source invariants:
  1. `synthesize_i16f_split_k_candidates`: Grounded in `I16FFfnSplitKPatterns.cpp:226`
     (`hiddenSize <= splitK`, `splitK % 32 == 0`) + `ConvConfig.cpp:175-182` (B30P TAE `sumin`
     uses `FP24`, creating a 3-chunk precision budget for `E1 >= 0.999`).
  2. `synthesize_sdpa_unfold_max_q`: Derives gap thresholds strictly between observed SDPA `Q`
     lengths rather than sweeping arbitrary constants.
  3. `detect_si16_mix_softmax_hazard`: Flags `SI16 P@V` + `Q >= 1024` (`MixSoftmaxPushComposePV.cpp:401-525`
     clones `P@V` tiles `3.3x` or exposes `ComposeOp` serialization bubble & E1 FAIL).
  4. `scan_bc_knob_profile`: Read-only `.bc` scanner producing `state/ir_knob_profile.json`
     (never mutates input `.bc`, never touches post-convert `.bc`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SPLIT_K_ALIGN = 32
PREFERRED_SPLIT_K_ALIGN = 128
DEFAULT_L1M_BYTES = 8 * 1024 * 1024  # 8 MiB on J6P/J6H/S6P (6 MiB on J6M)
# Single FFN intermediate tensor exceeding 75% of L1M (6 MiB on J6P) leaves no room for
# double-buffered inputs/weights/outputs, forcing DDR/L2M activation spill (e.g. ATE 2035x2048x2 = 7.95 MiB).
L1M_SINGLE_TENSOR_BUDGET_RATIO = 0.75
DEFAULT_MAX_FP24_CHUNKS = 3
SI16_MIX_SOFTMAX_MIN_Q = 1024
WARP_FAST_SUPPORTED_C = 4

_MOD_RE = re.compile(r'"Mod"\s*:\s*"([^"]+)"')


def _ceil_align(value: int, align: int) -> int:
    return ((int(value) + align - 1) // align) * align


def _chunk_skew(dim_k: int, split_k: int) -> float:
    if split_k <= 0 or dim_k <= split_k:
        return 1.0
    rem = dim_k % split_k
    if rem == 0:
        return 1.0
    return float(split_k) / float(rem)


def synthesize_i16f_split_k_candidates(
    ffn_profiles: Sequence[Mapping[str, Any]],
    *,
    l1m_bytes: int = DEFAULT_L1M_BYTES,
    max_fp24_chunks: int = DEFAULT_MAX_FP24_CHUNKS,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Synthesize discrete `HBDK_I16F_FFN_SPLIT_K_SIZE` candidates from FFN `(M, K)` profiles.

    Selects multiples of 32 satisfying:
      - `split_k < min(K of L1M-overflowing FFNs)` so overflowing FFNs actually split;
      - `ceil(K_max / split_k) <= max_fp24_chunks` to stay inside the B30P FP24 `sumin` E1 cliff.
    """
    valid = [
        {
            "mod": str(e.get("mod") or ""),
            "m": int(e.get("m") or 0),
            "k": int(e.get("k") or 0),
            "dtype_bytes": int(e.get("dtype_bytes") or 2),
        }
        for e in ffn_profiles
        if int(e.get("m") or 0) > 0 and int(e.get("k") or 0) >= 2 * SPLIT_K_ALIGN
    ]
    if not valid:
        return {"candidates": [], "recommended_values": [], "overflow_ffns": [], "k_max": 0, "reason": "no_i16f_ffn_detected"}

    k_max = max(e["k"] for e in valid)
    effective_l1m_budget = int(round(float(l1m_bytes) * L1M_SINGLE_TENSOR_BUDGET_RATIO))
    overflow = [e for e in valid if e["m"] * e["k"] * e["dtype_bytes"] > effective_l1m_budget]
    if not overflow:
        return {
            "candidates": [],
            "recommended_values": [],
            "overflow_ffns": [],
            "k_max": k_max,
            "reason": f"all_ffns_fit_l1m_budget_{effective_l1m_budget // (1024 * 1024)}MiB",
        }

    k_overflow_min = min(e["k"] for e in overflow)
    min_k_for_budget = _ceil_align(math.ceil(k_max / max(1, int(max_fp24_chunks))), SPLIT_K_ALIGN)
    upper_k = ((k_overflow_min - 1) // SPLIT_K_ALIGN) * SPLIT_K_ALIGN

    if min_k_for_budget > upper_k:
        return {
            "candidates": [],
            "recommended_values": [],
            "overflow_ffns": overflow,
            "k_max": k_max,
            "k_overflow_min": k_overflow_min,
            "reason": (
                f"infeasible_global_split_k: overflow_k={k_overflow_min} conflicts with "
                f"k_max={k_max} under max_fp24_chunks={max_fp24_chunks} (needs per-op compiler pass Track B2-3)"
            ),
            "compiler_gap_hint": "I16FFfnSplitKPatterns_per_op_l1m_or_max_chunks",
        }

    distinct_ks = sorted({e["k"] for e in valid})
    scored: List[Tuple[Tuple[int, float, int], Dict[str, Any]]] = []
    for cand_k in range(min_k_for_budget, upper_k + 1, SPLIT_K_ALIGN):
        max_chunks = max(math.ceil(dk / cand_k) for dk in distinct_ks)
        if max_chunks > int(max_fp24_chunks):
            continue
        # Ensure every overflowing FFN chunk fits inside the single-tensor L1M budget after splitting.
        if any(e["m"] * cand_k * e["dtype_bytes"] > effective_l1m_budget for e in overflow):
            continue
        kmax_skew = _chunk_skew(k_max, cand_k)
        ov_skew = _chunk_skew(k_overflow_min, cand_k)
        is_128 = (cand_k % PREFERRED_SPLIT_K_ALIGN) == 0
        is_256 = (cand_k % 256) == 0
        # Prefer low K_max tail skew + 128B alignment
        align_bonus = 0 if is_128 else 1
        sort_key = (align_bonus, round(kmax_skew + 0.25 * ov_skew, 4), cand_k)
        scored.append((
            sort_key,
            {
                "split_k": cand_k,
                "aligned_128": is_128,
                "aligned_256": is_256,
                "k_max_chunks": math.ceil(k_max / cand_k),
                "k_overflow_chunks": math.ceil(k_overflow_min / cand_k),
                "k_max_tail_skew": round(kmax_skew, 3),
                "k_overflow_tail_skew": round(ov_skew, 3),
            },
        ))

    if not scored:
        return {
            "candidates": [],
            "recommended_values": [],
            "overflow_ffns": overflow,
            "k_max": k_max,
            "k_overflow_min": k_overflow_min,
            "reason": "no_valid_split_k_within_l1m_and_fp24_budget",
            "compiler_gap_hint": "I16FFfnSplitKPatterns_per_op_l1m_or_max_chunks",
        }

    picked: List[Dict[str, Any]] = []
    seen_ks = set()

    def _add(item: Dict[str, Any], tag: str) -> None:
        if item["split_k"] not in seen_ks and len(picked) < max(1, int(top_k)):
            seen_ks.add(item["split_k"])
            picked.append({**item, "selection_role": tag})

    # 1. Best 128-aligned near K_max / max_chunks (e.g. 1408 for K_max=4096)
    aligned128 = [d for _, d in sorted(scored, key=lambda x: x[0]) if d["aligned_128"]]
    if aligned128:
        _add(aligned128[0], "balanced_128_aligned")

    # 2. Tightest 32-aligned minimum tail skew (e.g. 1376 for K_max=4096)
    by_skew = sorted((d for _, d in scored), key=lambda d: (d["k_max_tail_skew"], d["split_k"]))
    if by_skew:
        _add(by_skew[0], "min_tail_skew_32_aligned")

    # 3. Next distinct 256-aligned / midpoint anchor (e.g. 1536 for K_max=4096)
    aligned256 = [d for _, d in sorted(scored, key=lambda x: (x[1]["split_k"], x[0])) if d["aligned_256"]]
    for d in aligned256:
        _add(d, "coarse_256_aligned")

    # Fill remaining slots by overall score
    for _, d in sorted(scored, key=lambda x: x[0]):
        _add(d, "pareto_fill")

    return {
        "candidates": picked,
        "recommended_values": [c["split_k"] for c in picked],
        "overflow_ffns": overflow,
        "k_max": k_max,
        "k_overflow_min": k_overflow_min,
        "max_fp24_chunks": int(max_fp24_chunks),
        "reason": "synthesized_from_l1m_overflow_and_fp24_chunk_budget",
    }


def synthesize_sdpa_unfold_max_q(sdpa_q_lengths: Sequence[int]) -> Dict[str, Any]:
    """Derive exact candidate breakpoints for `HBDK_UNFOLD_SMALL_Q_SDPA_MAX_Q` between observed Qs."""
    qs = sorted({int(q) for q in sdpa_q_lengths if int(q) > 0})
    if not qs:
        return {"observed_qs": [], "recommended_thresholds": [], "reason": "no_sdpa_q_observed"}
    thresholds: List[int] = []
    for idx in range(len(qs) - 1):
        lo, hi = qs[idx], qs[idx + 1]
        if hi - lo <= 16:
            continue
        # Pick clean power-of-two / 64-aligned gap value strictly inside [lo, hi)
        cand = _ceil_align(lo, 64)
        if cand >= hi:
            cand = lo
        if cand not in thresholds:
            thresholds.append(cand)
    if not thresholds:
        thresholds.append(_ceil_align(qs[0], 64))
    return {
        "observed_qs": qs,
        "recommended_thresholds": thresholds[:3],
        "reason": "derived_from_observed_sdpa_q_gaps",
    }


def detect_si16_mix_softmax_hazard(sdpa_profiles: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Detect whether any SDPA site has SI16 (or indeterminate) `P@V` with long Q (`>= 1024`)."""
    _HAZARDOUS_PV = frozenset({"si16", "i16", "i16f", "int16", "", "unknown", "none", "indeterminate"})
    si16_long = [
        dict(s)
        for s in sdpa_profiles
        if str(s.get("pv_dtype") or "").strip().lower() in _HAZARDOUS_PV
        and int(s.get("q") or 0) >= SI16_MIX_SOFTMAX_MIN_Q
    ]
    max_q = max((int(s.get("q") or 0) for s in sdpa_profiles), default=0)
    pv_dtypes = sorted({str(s.get("pv_dtype") or "unknown").strip().lower() or "unknown" for s in sdpa_profiles})
    if any("16" in dt for dt in pv_dtypes):
        summary_dt = "si16"
    elif any(dt in ("unknown", "none", "indeterminate") for dt in pv_dtypes):
        summary_dt = "unknown"
    elif pv_dtypes:
        summary_dt = pv_dtypes[0]
    else:
        summary_dt = "unknown"
    return {
        "has_si16_long_q_sdpa": bool(si16_long),
        "sdpa_max_q": max_q,
        "sdpa_pv_dtype": summary_dt,
        "hazardous_sites": si16_long[:16],
        "block_mix_softmax": bool(si16_long),
    }


def summarize_warp_fast_coverage(warp_channels: Sequence[int]) -> Dict[str, Any]:
    """Check whether `HBDK_VPU_WARP2D_SI16_FAST=1` (`C == 4` only) actually covers the model's warps."""
    chans = [int(c) for c in warp_channels if int(c) > 0]
    supported = [c for c in chans if c == WARP_FAST_SUPPORTED_C]
    missed = [c for c in chans if c != WARP_FAST_SUPPORTED_C]
    hist: Dict[str, int] = {}
    for c in chans:
        hist[str(c)] = hist.get(str(c), 0) + 1
    return {
        "warp_total": len(chans),
        "warp_fast_hit_c4": len(supported),
        "warp_fast_missed_non_c4": len(missed),
        "channel_histogram": hist,
        "compiler_gap_track_b2_warp_blockc": bool(len(missed) > 0),
    }


_TRANSPARENT_VIEW_OPS = frozenset({
    "hbir.reshape",
    "hbir.transpose",
    "hbir.slice",
    "hbir.cast_type",
    "hbir.cast",
    "hbir.contiguous",
    "hbir.unsqueeze",
    "hbir.squeeze",
    "hbir.flatten",
    "hbir.permute",
    "hbir.view",
    "hbir.broadcast_to",
})


def _extract_mod_name(op: Any) -> str:
    m = _MOD_RE.search(str(op.location))
    return m.group(1) if m else ""


def _tensor_shape_and_bits(val: Any) -> Tuple[Tuple[int, ...], Optional[int]]:
    ty = val.type
    shape = tuple(int(d) for d in getattr(ty, "shape", ()))
    elem_str = str(getattr(ty, "element_type", "")).lower()
    if "16" in elem_str:
        bits: Optional[int] = 16
    elif "32" in elem_str:
        bits = 32
    elif "8" in elem_str:
        bits = 8
    else:
        bits = None
    return shape, bits


def _extract_fq_op_bits(op: Any) -> Optional[int]:
    try:
        attrs = op.attributes
        if "bits" in attrs:
            raw = attrs["bits"]
            return int(getattr(raw, "value", raw))
    except Exception:
        pass
    return None


def _trace_fq_bits(val: Any, *, max_depth: int = 8) -> Optional[int]:
    """Trace upstream across transparent view/layout ops to find `qnt.const_fake_quant` bitwidth."""
    cur = val
    visited: set[int] = set()
    for _ in range(max_depth + 1):
        if cur is None or id(cur) in visited:
            break
        visited.add(id(cur))
        owner = getattr(cur, "owner", None)
        if owner is None:
            break
        oname = str(getattr(owner, "name", "") or "")
        if oname == "qnt.const_fake_quant":
            fq_bits = _extract_fq_op_bits(owner)
            if fq_bits is not None:
                return fq_bits
            break
        if oname in _TRANSPARENT_VIEW_OPS:
            operands = getattr(owner, "operands", ())
            if operands:
                cur = operands[0]
                continue
        break
    _, bits = _tensor_shape_and_bits(val)
    return bits


def _trace_downstream_fq_bits(val: Any, *, max_depth: int = 8) -> Optional[int]:
    """Trace downstream across transparent view/layout ops to find softmax P@V `qnt.const_fake_quant` bits."""
    queue: List[Tuple[Any, int]] = [(val, 0)]
    visited: set[int] = set()
    found_bits: List[int] = []
    while queue:
        cur, depth = queue.pop(0)
        if cur is None or id(cur) in visited or depth > max_depth:
            continue
        visited.add(id(cur))
        for u in getattr(cur, "uses", ()) or ():
            u_op = getattr(u, "owner", None)
            if u_op is None:
                continue
            uname = str(getattr(u_op, "name", "") or "")
            if uname == "qnt.const_fake_quant":
                b = _extract_fq_op_bits(u_op)
                if b is not None:
                    found_bits.append(b)
            elif uname in _TRANSPARENT_VIEW_OPS and depth < max_depth:
                for res in getattr(u_op, "results", ()) or ():
                    queue.append((res, depth + 1))
    return max(found_bits) if found_bits else None


def _extract_ffn_dims(
    op_name: str,
    in_shape: Tuple[int, ...],
    wt_shape: Tuple[int, ...],
) -> Optional[Tuple[int, int, int]]:
    """Return `(m_tokens, k_dim, out_dim)` for FFN linear or 1x1 conv2d (NHWC or NCHW); `None` for non-1x1 conv."""
    if op_name == "hbir.linear":
        if len(in_shape) < 2:
            return None
        m_tokens = 1
        for d in in_shape[:-1]:
            m_tokens *= max(1, d)
        k_dim = in_shape[-1]
        out_dim = wt_shape[0] if wt_shape else 0
        return m_tokens, k_dim, out_dim

    # 4D hbir.conv2d / hbir.conv: only 1x1 pointwise convolutions act as FFN projections.
    if len(in_shape) == 4 and len(wt_shape) == 4:
        # HBIR canonical NHWC: input (N, H, W, C_in), weight (C_out, kH, kW, C_in)
        if wt_shape[1] == 1 and wt_shape[2] == 1 and wt_shape[3] == in_shape[3]:
            m_tokens = max(1, in_shape[0]) * max(1, in_shape[1]) * max(1, in_shape[2])
            return m_tokens, in_shape[3], wt_shape[0]
        # NCHW fallback: input (N, C_in, H, W), weight (C_out, C_in, kH, kW)
        if wt_shape[2] == 1 and wt_shape[3] == 1 and wt_shape[1] == in_shape[1]:
            m_tokens = max(1, in_shape[0]) * max(1, in_shape[2]) * max(1, in_shape[3])
            return m_tokens, in_shape[1], wt_shape[0]
        return None
    return None


def scan_bc_knob_profile(
    bc_path: str,
    *,
    l1m_bytes: int = DEFAULT_L1M_BYTES,
    max_fp24_chunks: int = DEFAULT_MAX_FP24_CHUNKS,
) -> Dict[str, Any]:
    """Read-only scan of pre-convert QAT `.bc` to synthesize IR-driven compiler knobs."""
    from hbdk4.compiler import load  # type: ignore

    mod = load(bc_path)
    fn = mod.functions[0]
    ops = list(fn.op.regions[0].blocks[0].operations)

    ffn_profiles: List[Dict[str, Any]] = []
    sdpa_profiles: List[Dict[str, Any]] = []
    warp_channels: List[int] = []

    for op in ops:
        name = op.name
        mod_name = _extract_mod_name(op)
        if name in ("hbir.linear", "hbir.conv2d", "hbir.conv") and len(op.operands) >= 2:
            in_shape, _ = _tensor_shape_and_bits(op.operands[0])
            wt_shape, _ = _tensor_shape_and_bits(op.operands[1])
            act_bits = _trace_fq_bits(op.operands[0])
            if act_bits == 16:
                dims = _extract_ffn_dims(name, in_shape, wt_shape)
                if dims is not None:
                    m_tokens, k_dim, out_dim = dims
                    # Down-projection / FFN heuristic: large K >= 1024 and K >= 2 * out_dim
                    if k_dim >= 1024 and (out_dim == 0 or k_dim >= 2 * out_dim):
                        ffn_profiles.append({
                            "mod": mod_name,
                            "op": name,
                            "m": m_tokens,
                            "k": k_dim,
                            "n": out_dim,
                            "dtype_bytes": 2,
                        })
        elif name == "hbir.softmax" and len(op.operands) >= 1:
            s_shape, _ = _tensor_shape_and_bits(op.operands[0])
            if len(s_shape) >= 2:
                q_len = s_shape[-2]
                k_len = s_shape[-1]
                pv_bits = _trace_downstream_fq_bits(op.results[0])
                sdpa_profiles.append({
                    "mod": mod_name,
                    "q": q_len,
                    "k": k_len,
                    "pv_dtype": f"si{pv_bits}" if pv_bits is not None else "unknown",
                })
        elif name in ("hbir.grid_sample", "hbir.warp") and len(op.operands) >= 1:
            w_shape, _ = _tensor_shape_and_bits(op.operands[0])
            if len(w_shape) == 4:
                warp_channels.append(w_shape[-1])

    split_k_plan = synthesize_i16f_split_k_candidates(
        ffn_profiles, l1m_bytes=l1m_bytes, max_fp24_chunks=max_fp24_chunks
    )
    unfold_plan = synthesize_sdpa_unfold_max_q([s["q"] for s in sdpa_profiles])
    mix_hazard = detect_si16_mix_softmax_hazard(sdpa_profiles)
    warp_cov = summarize_warp_fast_coverage(warp_channels)

    return {
        "schema_version": "ako-ir-knob-profile-v45",
        "bc_path": os.path.abspath(bc_path),
        "total_ops": len(ops),
        "i16f_ffn_count": len(ffn_profiles),
        "sdpa_softmax_count": len(sdpa_profiles),
        "split_k_plan": split_k_plan,
        "sdpa_unfold_plan": unfold_plan,
        "mix_softmax_hazard": mix_hazard,
        "warp_fast_coverage": warp_cov,
        "signals_patch": {
            "i16f_ffn_count": len(ffn_profiles),
            "has_si16_long_q_sdpa": mix_hazard["has_si16_long_q_sdpa"],
            "sdpa_max_q": mix_hazard["sdpa_max_q"],
            "sdpa_pv_dtype": mix_hazard["sdpa_pv_dtype"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AKO v4.5 IR-guided compiler knob synthesizer (read-only .bc)")
    ap.add_argument("--bc", required=True, help="Pre-convert QAT .bc path")
    ap.add_argument("--l1m-mb", type=float, default=8.0, help="L1M capacity per core in MiB (8 for J6P/J6H, 6 for J6M)")
    ap.add_argument("--max-fp24-chunks", type=int, default=DEFAULT_MAX_FP24_CHUNKS)
    ap.add_argument("--out-json", required=True, help="Output JSON path")
    args = ap.parse_args(argv)

    prof = scan_bc_knob_profile(
        args.bc,
        l1m_bytes=int(round(args.l1m_mb * 1024 * 1024)),
        max_fp24_chunks=args.max_fp24_chunks,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(prof, fh, indent=2, ensure_ascii=False)
    print(
        f"[ir-knob-synthesizer] ops={prof['total_ops']} ffn={prof['i16f_ffn_count']} "
        f"split_k={prof['split_k_plan'].get('recommended_values')} "
        f"mix_softmax_blocked={prof['mix_softmax_hazard']['block_mix_softmax']} -> {args.out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
