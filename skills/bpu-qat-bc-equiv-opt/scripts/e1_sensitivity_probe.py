#!/usr/bin/env python3
"""
e1_sensitivity_probe.py — AKO v3.4 Pre-Compile E1 Per-Branch Numerical Sensitivity Probe.

Motivation (1204T1_dt_stage12 e1b lesson):
  On multi-branch BEV/perception models, applying an E1 transform (`E1-COMMUTE`, `E1-RMSNORM`,
  `E1-MIXED-FUSE`, `E-POSTNORM-F16`) globally across all branches can fail the strict
  `min_cos >= 0.999` gate because ONE sensitive branch (e.g. `god` head) drops to `0.9866`,
  while other branches (`dynamic`, `road_structure`) stay at `0.9999+`. Discovering that
  ONLY after 25 minutes of full-model compile + board benchmarking wastes hours.

This tool runs a fast, compile-free CPU HBIR functional screen (`fn.feed(inputs)`) using
3-Seed (`101, 202, 303`) deterministic inputs against the original `base_qat.bc` BEFORE
compiling any HBM:
  - Per-port `cosine`, `max_abs`, `mean_abs` -> worst `min_cos` across all seeds & outputs.
  - 3-level verdict:
      * `PASS_HIGH_CONF`: `min_cos >= 0.9995`  (proceed directly to compile + board A/B)
      * `BORDERLINE`:     `0.9990 <= min_cos < 0.9995` (compile with caution / verify on board)
      * `PRUNE_EARLY`:    `min_cos < 0.9990`   (DO NOT compile globally; isolate by branch prefix!)
  - Automatic branch isolation (`--isolate-by-prefix`):
      When a global E1 pass scores `< 0.9995`, automatically groups candidate sites by their
      module prefix (depth `--prefix-depth`, default 2), probes each prefix independently,
      identifies safe (`>= high_conf_cos`) vs toxic (`< min_cos`) prefixes, and verifies the
      greedy union of all safe prefixes — writing a ready-to-use `e1_safe_equiv_spec.json`
      with `e1_allow_mod_prefixes` / `e1_deny_mod_prefixes`!

Note: CPU HBIR functional screening is a fast pre-filter (seconds vs 25 min compile). Final
E1 acceptance ALWAYS remains governed by real-board 3-Seed `min_cos >= 0.999` vs original
baseline ("坚守门禁").
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

DEFAULT_SEEDS: Tuple[int, ...] = (101, 202, 303)
DEFAULT_MIN_COS = 0.9990
DEFAULT_HIGH_CONF_COS = 0.9995

E1_PASS_TO_SPEC_KEY: Dict[str, str] = {
    "e1_commute": "allow_e1_commute",
    "e1_rmsnorm": "allow_e1_rmsnorm_fusion",
    "e1_mixed_out_fq": "allow_e1_mixed_out_fq",
    "e1_f16_mul_roundtrip": "enable_f16_mul_roundtrip_elim",
}


def compute_cosine_and_error(ref: np.ndarray, cand: np.ndarray) -> Dict[str, float]:
    """Compute float64 cosine similarity, max_abs, and mean_abs error between two arrays."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(cand, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Output shape mismatch: ref={a.shape} vs cand={b.shape}")
    if a.size == 0:
        return {"cosine": 1.0, "max_abs": 0.0, "mean_abs": 0.0}
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0 if max_abs > 0.0 else 1.0
    else:
        cos = float(np.dot(a, b) / (na * nb))
        cos = max(-1.0, min(1.0, cos))
    return {"cosine": cos, "max_abs": max_abs, "mean_abs": mean_abs}


def classify_probe_verdict(
    min_cos: float,
    *,
    min_cos_threshold: float = DEFAULT_MIN_COS,
    high_conf_threshold: float = DEFAULT_HIGH_CONF_COS,
) -> str:
    if min_cos >= high_conf_threshold:
        return "PASS_HIGH_CONF"
    if min_cos >= min_cos_threshold:
        return "BORDERLINE"
    return "PRUNE_EARLY"


def evaluate_outputs_multi_seed(
    ref_outputs_by_seed: Mapping[int, Mapping[str, np.ndarray]],
    cand_outputs_by_seed: Mapping[int, Mapping[str, np.ndarray]],
    *,
    min_cos_threshold: float = DEFAULT_MIN_COS,
    high_conf_threshold: float = DEFAULT_HIGH_CONF_COS,
) -> Dict[str, Any]:
    """Compare candidate outputs vs reference outputs across all seeds & output ports."""
    worst_cos = 1.0
    worst_port = ""
    worst_seed: Optional[int] = None
    worst_max_abs = 0.0
    per_port_min_cos: Dict[str, float] = {}
    per_seed_summary: List[Dict[str, Any]] = []

    for seed in sorted(ref_outputs_by_seed.keys()):
        ref_map = ref_outputs_by_seed[seed]
        cand_map = cand_outputs_by_seed[seed]
        seed_min_cos = 1.0
        seed_max_abs = 0.0
        for pname, r_arr in ref_map.items():
            if pname not in cand_map:
                raise KeyError(f"Candidate missing output port '{pname}' for seed {seed}")
            m = compute_cosine_and_error(r_arr, cand_map[pname])
            cos = m["cosine"]
            mabs = m["max_abs"]
            seed_min_cos = min(seed_min_cos, cos)
            seed_max_abs = max(seed_max_abs, mabs)
            if pname not in per_port_min_cos or cos < per_port_min_cos[pname]:
                per_port_min_cos[pname] = cos
            if cos < worst_cos:
                worst_cos = cos
                worst_port = pname
                worst_seed = int(seed)
            if mabs > worst_max_abs:
                worst_max_abs = mabs
        per_seed_summary.append({
            "seed": int(seed),
            "min_cos": round(seed_min_cos, 7),
            "max_abs": round(seed_max_abs, 7),
        })

    verdict = classify_probe_verdict(
        worst_cos,
        min_cos_threshold=min_cos_threshold,
        high_conf_threshold=high_conf_threshold,
    )
    return {
        "verdict": verdict,
        "min_cos": round(worst_cos, 7),
        "worst_port": worst_port,
        "worst_seed": worst_seed,
        "max_abs": round(worst_max_abs, 7),
        "per_port_min_cos": {k: round(v, 7) for k, v in sorted(per_port_min_cos.items())},
        "per_seed": per_seed_summary,
    }


def extract_mod_prefix(mod: str, depth: int = 2) -> str:
    """Truncate a dotted module path to `depth` non-numeric segments for branch grouping."""
    parts = [p for p in str(mod or "").strip().split(".") if p]
    if not parts:
        return "(root)"
    out: List[str] = []
    for p in parts:
        out.append(p)
        if len(out) >= max(1, depth):
            break
    return ".".join(out)


def isolate_safe_prefixes(
    candidate_prefixes: Sequence[str],
    eval_prefix_subset_fn: Callable[[List[str]], Dict[str, Any]],
    *,
    min_cos_threshold: float = DEFAULT_MIN_COS,
    high_conf_threshold: float = DEFAULT_HIGH_CONF_COS,
) -> Dict[str, Any]:
    """Per-branch isolation + greedy maximal safe-subset builder (pure Python, easily unit-testable).

    Algorithm:
      1. Probe each prefix `p` individually via `eval_prefix_subset_fn([p])`.
      2. Partition into `safe_single` (`min_cos >= min_cos_threshold`), ordered by `min_cos` desc,
         and `toxic_prefixes` (`min_cos < min_cos_threshold`).
      3. Greedily accumulate `accepted` prefixes, re-verifying the combined subset after each
         addition so cross-branch error accumulation never breaches `min_cos_threshold`.
    """
    unique_pfxs = sorted({str(p) for p in candidate_prefixes if str(p).strip()})
    per_prefix_results: List[Dict[str, Any]] = []
    safe_candidates: List[Tuple[float, str]] = []
    toxic_prefixes: List[str] = []

    for pfx in unique_pfxs:
        res = eval_prefix_subset_fn([pfx])
        rec = {
            "prefix": pfx,
            "verdict": res["verdict"],
            "min_cos": float(res["min_cos"]),
            "worst_port": res.get("worst_port", ""),
            "max_abs": float(res.get("max_abs", 0.0)),
        }
        per_prefix_results.append(rec)
        if float(res["min_cos"]) >= min_cos_threshold:
            safe_candidates.append((float(res["min_cos"]), pfx))
        else:
            toxic_prefixes.append(pfx)

    # Sort safest first so greedy union prefers rock-solid branches
    safe_candidates.sort(key=lambda x: (-x[0], x[1]))
    accepted_prefixes: List[str] = []
    rejected_on_combo: List[str] = []
    combined_eval: Optional[Dict[str, Any]] = None

    for _, pfx in safe_candidates:
        trial = accepted_prefixes + [pfx]
        res = eval_prefix_subset_fn(trial)
        if float(res["min_cos"]) >= min_cos_threshold:
            accepted_prefixes = trial
            combined_eval = res
        else:
            rejected_on_combo.append(pfx)

    all_denied = sorted(set(toxic_prefixes) | set(rejected_on_combo))
    final_verdict = (
        classify_probe_verdict(
            float(combined_eval["min_cos"]),
            min_cos_threshold=min_cos_threshold,
            high_conf_threshold=high_conf_threshold,
        )
        if combined_eval is not None
        else "PRUNE_EARLY"
    )
    return {
        "per_prefix": per_prefix_results,
        "safe_allow_prefixes": accepted_prefixes,
        "toxic_deny_prefixes": all_denied,
        "combined_eval": combined_eval,
        "combined_verdict": final_verdict,
    }


def _dtype_from_mlir_type_str(type_str: str) -> np.dtype:
    s = str(type_str).lower()
    if "xf16>" in s:
        return np.dtype(np.float16)
    if "xf32>" in s:
        return np.dtype(np.float32)
    if "xi1>" in s or "xbool" in s:
        return np.dtype(np.bool_)
    if "xui8>" in s or "xuint8>" in s:
        return np.dtype(np.uint8)
    if "xsi8>" in s or "xi8>" in s:
        return np.dtype(np.int8)
    if "xsi16>" in s or "xi16>" in s:
        return np.dtype(np.int16)
    if "xsi32>" in s or "xi32>" in s:
        return np.dtype(np.int32)
    if "xsi64>" in s or "xi64>" in s:
        return np.dtype(np.int64)
    return np.dtype(np.float32)


def _generate_seed_inputs(module: Any, seeds: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
    fn = module.functions[0]
    inputs_by_seed: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        feed_dict: Dict[str, np.ndarray] = {}
        for inp in fn.flatten_inputs:
            sh = [int(d) for d in inp.type.shape]
            dt = _dtype_from_mlir_type_str(str(inp.type))
            if dt == np.bool_:
                arr = rng.integers(0, 2, size=sh).astype(np.bool_)
            elif np.issubdtype(dt, np.integer):
                hi = 127 if dt in (np.int8, np.uint8) else 16
                lo = 0 if np.issubdtype(dt, np.unsignedinteger) else -hi
                arr = rng.integers(lo, max(lo + 1, hi), size=sh, dtype=dt)
            else:
                arr = rng.standard_normal(size=sh).astype(dt) * np.array(0.5, dtype=dt)
            feed_dict[str(inp.name)] = arr
        inputs_by_seed[int(seed)] = feed_dict
    return inputs_by_seed


def _run_hbir_feed(module: Any, inputs_by_seed: Mapping[int, Mapping[str, np.ndarray]]) -> Dict[int, Dict[str, np.ndarray]]:
    fn = module.functions[0]
    out_names = [str(o.name) for o in fn.flatten_outputs]
    out_by_seed: Dict[int, Dict[str, np.ndarray]] = {}
    for seed, feed_dict in inputs_by_seed.items():
        res = fn.feed(dict(feed_dict))
        if isinstance(res, dict):
            out_by_seed[seed] = {str(k): np.asarray(v) for k, v in res.items()}
        elif isinstance(res, (list, tuple)):
            out_by_seed[seed] = {
                (out_names[i] if i < len(out_names) else f"out_{i}"): np.asarray(v)
                for i, v in enumerate(res)
            }
        else:
            out_by_seed[seed] = {(out_names[0] if out_names else "out_0"): np.asarray(res)}
    return out_by_seed


def _apply_named_e1_pass(
    module: Any,
    pass_name: str,
    allow_prefixes: Sequence[str] = (),
    deny_prefixes: Sequence[str] = (),
) -> Dict[str, Any]:
    from equiv_passes_bev_patterns import apply_bev_patterns
    from equiv_passes_fusion import (
        apply_decomposed_rmsnorm_fusion,
        apply_resize_conv_commutation,
        apply_sibling_fusion,
    )

    if pass_name == "e1_commute":
        return apply_resize_conv_commutation(
            module,
            allow_mod_prefixes=allow_prefixes,
            deny_mod_prefixes=deny_prefixes,
        )
    if pass_name == "e1_rmsnorm":
        return apply_decomposed_rmsnorm_fusion(
            module,
            allow_mod_prefixes=allow_prefixes,
            deny_mod_prefixes=deny_prefixes,
        )
    if pass_name == "e1_mixed_out_fq":
        return apply_sibling_fusion(
            module,
            allow_e1_mixed_out_fq=True,
            allow_mod_prefixes=allow_prefixes,
            deny_mod_prefixes=deny_prefixes,
        )
    if pass_name == "e1_f16_mul_roundtrip":
        return apply_bev_patterns(
            module,
            enable_homog_separable_1d=False,
            enable_f16_sat_clip_bypass=False,
            enable_layernorm_pre_transpose=False,
            enable_concat_flatten=False,
            enable_zero_keepalive_reassoc=False,
            enable_f16_mul_roundtrip_elim=True,
            allow_mod_prefixes=allow_prefixes,
            deny_mod_prefixes=deny_prefixes,
        )
    raise ValueError(f"Unsupported E1 pass name: {pass_name}")


def _discover_pass_prefixes(module: Any, pass_name: str, depth: int = 2) -> List[str]:
    from equiv_passes_bev_patterns import scan_bev_patterns
    from equiv_passes_fusion import scan_fusion_and_commutation

    mods: List[str] = []
    if pass_name in ("e1_commute", "e1_rmsnorm", "e1_mixed_out_fq"):
        sc = scan_fusion_and_commutation(module)
        if pass_name == "e1_commute":
            mods = [str(s.get("mod") or "") for s in (sc.get("resize_conv1x1_sites") or [])]
        elif pass_name == "e1_rmsnorm":
            mods = [str(s.get("mod") or "") for s in (sc.get("decomposed_rmsnorm_sites") or [])]
        else:
            mods = list(sc.get("e1_mixed_out_fq_mods") or []) or [
                str(g.get("mod_sample") or "")
                for g in (sc.get("conv1x1_groups") or []) + (sc.get("linear_groups") or [])
            ]
    elif pass_name == "e1_f16_mul_roundtrip":
        sc = scan_bev_patterns(module)
        mods = [str(m) for m in (sc.get("e1_f16_mul_roundtrip_mods") or [])]
    return sorted({extract_mod_prefix(m, depth=depth) for m in mods if m})


def probe_e1_bc(
    *,
    base_bc: str,
    e1_bc: Optional[str] = None,
    passes: Sequence[str] = ("e1_commute", "e1_rmsnorm", "e1_mixed_out_fq", "e1_f16_mul_roundtrip"),
    seeds: Sequence[int] = DEFAULT_SEEDS,
    min_cos_threshold: float = DEFAULT_MIN_COS,
    high_conf_threshold: float = DEFAULT_HIGH_CONF_COS,
    isolate_by_prefix: bool = True,
    prefix_depth: int = 2,
    base_equiv_spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run live CPU HBIR 3-Seed E1 sensitivity probe (either comparing two `.bc` files directly
    or probing/isolating built-in E1 passes on `base_bc`)."""
    from hbdk4.compiler import load

    ref_mod = load(base_bc)
    inputs_by_seed = _generate_seed_inputs(ref_mod, seeds)
    ref_outputs = _run_hbir_feed(ref_mod, inputs_by_seed)

    # Mode 1: Direct comparison between `base_bc` and a pre-built `e1_bc`
    if e1_bc:
        cand_mod = load(e1_bc)
        cand_outputs = _run_hbir_feed(cand_mod, inputs_by_seed)
        ev = evaluate_outputs_multi_seed(
            ref_outputs,
            cand_outputs,
            min_cos_threshold=min_cos_threshold,
            high_conf_threshold=high_conf_threshold,
        )
        return {
            "mode": "direct_bc_compare",
            "base_bc": os.path.abspath(base_bc),
            "e1_bc": os.path.abspath(e1_bc),
            "seeds": [int(s) for s in seeds],
            "thresholds": {"min_cos": min_cos_threshold, "high_conf": high_conf_threshold},
            "evaluation": ev,
        }

    # Mode 2: Built-in pass screening + optional per-prefix branch isolation
    pass_reports: Dict[str, Any] = {}
    safe_spec: Dict[str, Any] = copy.deepcopy(dict(base_equiv_spec or {}))
    per_pass_allow: Dict[str, List[str]] = {}
    per_pass_deny: Dict[str, List[str]] = {}

    for pname in passes:
        spec_key = E1_PASS_TO_SPEC_KEY.get(pname)
        if not spec_key:
            continue
        prefixes = _discover_pass_prefixes(ref_mod, pname, depth=prefix_depth)
        trial_mod = load(base_bc)
        apply_stats = _apply_named_e1_pass(trial_mod, pname)
        cand_outputs = _run_hbir_feed(trial_mod, inputs_by_seed)
        global_ev = evaluate_outputs_multi_seed(
            ref_outputs,
            cand_outputs,
            min_cos_threshold=min_cos_threshold,
            high_conf_threshold=high_conf_threshold,
        )

        entry: Dict[str, Any] = {
            "pass": pname,
            "spec_key": spec_key,
            "apply_stats": apply_stats,
            "candidate_prefixes": prefixes,
            "global_eval": global_ev,
            "isolation": None,
        }

        if global_ev["verdict"] == "PASS_HIGH_CONF":
            safe_spec[spec_key] = True
        elif isolate_by_prefix and len(prefixes) >= 2:
            def _eval_subset(sub_pfxs: List[str], _p: str = pname) -> Dict[str, Any]:
                sub_mod = load(base_bc)
                _apply_named_e1_pass(sub_mod, _p, allow_prefixes=sub_pfxs)
                sub_out = _run_hbir_feed(sub_mod, inputs_by_seed)
                return evaluate_outputs_multi_seed(
                    ref_outputs,
                    sub_out,
                    min_cos_threshold=min_cos_threshold,
                    high_conf_threshold=high_conf_threshold,
                )

            iso = isolate_safe_prefixes(
                prefixes,
                _eval_subset,
                min_cos_threshold=min_cos_threshold,
                high_conf_threshold=high_conf_threshold,
            )
            entry["isolation"] = iso
            if iso["safe_allow_prefixes"]:
                safe_spec[spec_key] = True
                per_pass_allow[pname] = list(iso["safe_allow_prefixes"])
                per_pass_deny[pname] = list(iso["toxic_deny_prefixes"])
            else:
                safe_spec[spec_key] = False
                per_pass_deny[pname] = list(iso["toxic_deny_prefixes"])
        elif global_ev["verdict"] == "BORDERLINE":
            safe_spec[spec_key] = True
        else:
            safe_spec[spec_key] = False

        pass_reports[pname] = entry

    if per_pass_allow:
        safe_spec["e1_allow_mod_prefixes_by_pass"] = per_pass_allow
        # Also compute flat union for simple single-pass consumers
        all_allow = sorted({p for lst in per_pass_allow.values() for p in lst})
        safe_spec["e1_allow_mod_prefixes"] = all_allow
    if per_pass_deny:
        safe_spec["e1_deny_mod_prefixes_by_pass"] = per_pass_deny
        all_deny = sorted({p for lst in per_pass_deny.values() for p in lst})
        safe_spec["e1_deny_mod_prefixes"] = all_deny

    return {
        "mode": "pass_screen_and_isolate",
        "base_bc": os.path.abspath(base_bc),
        "seeds": [int(s) for s in seeds],
        "thresholds": {"min_cos": min_cos_threshold, "high_conf": high_conf_threshold},
        "passes": pass_reports,
        "recommended_safe_equiv_spec": safe_spec,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="AKO v3.4 Pre-Compile E1 Per-Branch Numerical Sensitivity Probe (3-Seed CPU HBIR feed)."
    )
    ap.add_argument("--base-bc", required=True, help="Baseline pre-convert QAT .bc")
    ap.add_argument("--e1-bc", default=None, help="Optional pre-built E1 QAT .bc for direct 3-Seed comparison")
    ap.add_argument(
        "--passes",
        default="e1_commute,e1_rmsnorm,e1_mixed_out_fq,e1_f16_mul_roundtrip",
        help="Comma-separated built-in E1 passes to screen when --e1-bc is omitted",
    )
    ap.add_argument("--seeds", default="101,202,303", help="Comma-separated random seeds (default: 101,202,303)")
    ap.add_argument("--min-cos", type=float, default=DEFAULT_MIN_COS, help="Minimum acceptable cosine (default: 0.999)")
    ap.add_argument("--high-conf-cos", type=float, default=DEFAULT_HIGH_CONF_COS, help="High-confidence pass threshold (default: 0.9995)")
    ap.add_argument("--isolate-by-prefix", dest="isolate_by_prefix", action="store_true", default=True)
    ap.add_argument("--no-isolate-by-prefix", dest="isolate_by_prefix", action="store_false")
    ap.add_argument("--prefix-depth", type=int, default=2, help="Dotted module prefix depth for branch isolation (default: 2)")
    ap.add_argument("--base-equiv-spec", default=None, help="Optional base E0 equiv_spec.json to merge into safe E1 spec")
    ap.add_argument("--out-json", default=None, help="Write full probe report JSON here")
    ap.add_argument("--out-safe-spec", default=None, help="Write recommended safe E1 equiv_spec.json here")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    passes = tuple(x.strip() for x in str(args.passes).split(",") if x.strip())
    base_spec: Optional[Dict[str, Any]] = None
    if args.base_equiv_spec and os.path.isfile(args.base_equiv_spec):
        with open(args.base_equiv_spec, encoding="utf-8") as fh:
            base_spec = json.load(fh)

    rep = probe_e1_bc(
        base_bc=args.base_bc,
        e1_bc=args.e1_bc,
        passes=passes,
        seeds=seeds,
        min_cos_threshold=float(args.min_cos),
        high_conf_threshold=float(args.high_conf_cos),
        isolate_by_prefix=bool(args.isolate_by_prefix),
        prefix_depth=int(args.prefix_depth),
        base_equiv_spec=base_spec,
    )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2, ensure_ascii=False)
        print(f"[e1-probe] Saved probe report -> {args.out_json}")

    if args.out_safe_spec and "recommended_safe_equiv_spec" in rep:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_safe_spec)), exist_ok=True)
        with open(args.out_safe_spec, "w", encoding="utf-8") as fh:
            json.dump(rep["recommended_safe_equiv_spec"], fh, indent=2, ensure_ascii=False)
        print(f"[e1-probe] Saved safe E1 equiv_spec -> {args.out_safe_spec}")

    if rep["mode"] == "direct_bc_compare":
        ev = rep["evaluation"]
        print(
            f"[e1-probe] verdict={ev['verdict']} min_cos={ev['min_cos']:.6f} "
            f"worst_port={ev['worst_port']} max_abs={ev['max_abs']:.6f}"
        )
    else:
        for pn, pr in (rep.get("passes") or {}).items():
            gev = pr["global_eval"]
            iso = pr.get("isolation")
            iso_s = (
                f" -> isolated allow={iso['safe_allow_prefixes']} deny={iso['toxic_deny_prefixes']} ({iso['combined_verdict']})"
                if iso
                else ""
            )
            print(f"[e1-probe] {pn:22s}: global={gev['verdict']:14s} min_cos={gev['min_cos']:.6f}{iso_s}")


if __name__ == "__main__":
    main()
