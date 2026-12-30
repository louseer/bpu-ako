#!/usr/bin/env python3
"""Policy Engine for AKO v3.5r2 `deep-explore` (Pareto L1 Filter, UCB1, Crossover, LOO & L2 Drafts).

Implements verified R-01, Stage-2 UCB1, Stage-3 Crossover/LOO, and L2 Negative Distillation:
  1. `filter_candidates_l1_pareto`:
     - Exact `hbm_sha256` No-Op Deduplication (0s board skip when compiler knob is a no-op).
     - Missing-cycle safety: any candidate with `tmp7_cycles <= 0.0` is treated as having unknown
       static cycles (never pruned by file size and never allowed to dominate positive-cycle arms).
     - 4D Pareto Non-Dominated Filter + Family-Stratified Top-1 Quota among positive-cycle arms.
  2. `WaterfallUCB1Bandit`: weights exploration bonus by residual MAC waterfall loss shares.
  3. `build_orthogonal_crossover_spec`: strictly enforces same-tier (`E0` vs `E1`) isolation so
     E1-only equivalence flags or env vars NEVER leak into an E0-tier crossover candidate.
  4. `write_l2_negative_draft_yaml`: emits path-safe, YAML-escaped `UNVERIFIED_DRAFT` cards.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import compiler_presets as cp
from deep_explore.backends import CompileArtifact
from deep_explore.checkpoint_store import TrialSpec

SEVERE_REGRESSION_THRESHOLD_US = 500.0
UCB_EXPLORATION_C = 1.25


def _strictly_dominates_4d(a: CompileArtifact, b: CompileArtifact) -> bool:
    """Return True iff `a` is `<= b` on all 4 L1 metrics and `< b` on at least one metric."""
    va = (a.tmp7_cycles, float(a.off_l1_bytes), float(a.sync_op_count), a.critical_bubble_cycles)
    vb = (b.tmp7_cycles, float(b.off_l1_bytes), float(b.sync_op_count), b.critical_bubble_cycles)
    return all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb))


def filter_candidates_l1_pareto(
    artifacts: Sequence[CompileArtifact],
    *,
    known_hbm_shas: Set[str],
) -> Tuple[List[CompileArtifact], Dict[str, str]]:
    """Filter compiled candidates via exact SHA dedup + missing-cycle-safe 4D Pareto + family Top-1 quota."""
    decisions: Dict[str, str] = {}
    seen_shas = set(known_hbm_shas)
    unique_cands: List[CompileArtifact] = []

    for art in artifacts:
        if art.hbm_sha256 in seen_shas:
            decisions[art.trial_id] = "NOOP_DEDUP"
            continue
        seen_shas.add(art.hbm_sha256)
        unique_cands.append(art)

    measured_cands = [a for a in unique_cands if a.tmp7_cycles > 0.0]

    family_top1: Dict[str, str] = {}
    by_family: Dict[str, List[CompileArtifact]] = {}
    for art in measured_cands:
        by_family.setdefault(art.family, []).append(art)
    for fam, items in by_family.items():
        best_item = min(
            items,
            key=lambda x: (x.tmp7_cycles, x.off_l1_bytes, x.sync_op_count, x.critical_bubble_cycles),
        )
        family_top1[fam] = best_item.trial_id

    survivors: List[CompileArtifact] = []
    for cand in unique_cands:
        if cand.tmp7_cycles <= 0.0:
            decisions[cand.trial_id] = "PARETO_FRONTIER"
            survivors.append(cand)
            continue
        dominated = any(
            other.trial_id != cand.trial_id and _strictly_dominates_4d(other, cand)
            for other in measured_cands
        )
        if not dominated:
            decisions[cand.trial_id] = "PARETO_FRONTIER"
            survivors.append(cand)
        elif family_top1.get(cand.family) == cand.trial_id:
            decisions[cand.trial_id] = "FAMILY_QUOTA_PROTECTED"
            survivors.append(cand)
        else:
            decisions[cand.trial_id] = "PARETO_PRUNED"

    return survivors, decisions


FAMILY_TO_WATERFALL_KEY: Dict[str, str] = {
    "b4_tiling": "L_tae_geom_pad",
    "d_mac_shaping": "L_tae_geom_pad",
    "b4_burst_arb": "L_spill_recompute",
    "c_hpc_slice": "L_spill_recompute",
    "b_large_lg": "L_exposed_non_tae_non_spill",
    "b_multicore_sync": "L_multicore_sync_skew",
}


class WaterfallUCB1Bandit:
    """Waterfall-weighted UCB1 action-family selector for Stage-2 deep exploration."""

    def __init__(self, families: Sequence[str]) -> None:
        self.families = list(dict.fromkeys(families))
        self.pulls: Dict[str, int] = {f: 0 for f in self.families}
        self.reward_sum: Dict[str, float] = {f: 0.0 for f in self.families}

    def record(self, family: str, gain_us: float, baseline_us: float) -> None:
        if family not in self.pulls:
            self.pulls[family] = 0
            self.reward_sum[family] = 0.0
        self.pulls[family] += 1
        norm_gain = max(0.0, float(gain_us)) / max(float(baseline_us) * 0.05, 1.0)
        self.reward_sum[family] += min(2.0, norm_gain)

    def select_next(
        self,
        available_families: Sequence[str],
        waterfall_factors_us: Optional[Mapping[str, float]] = None,
    ) -> str:
        avail = [f for f in available_families if f in self.pulls] or list(available_families)
        wf = dict(waterfall_factors_us or {})
        wf_tot = max(sum(max(0.0, float(v)) for v in wf.values()), 1.0)

        def wf_prior(fam: str) -> float:
            k = FAMILY_TO_WATERFALL_KEY.get(fam, "")
            return 0.5 + (float(wf.get(k, 0.0)) / wf_tot)

        unpulled = [f for f in avail if self.pulls.get(f, 0) == 0]
        if unpulled:
            return max(unpulled, key=wf_prior)

        total_n = max(1, sum(self.pulls.values()))
        best_f = avail[0]
        best_score = -1e9
        for fam in avail:
            n_i = max(1, self.pulls[fam])
            mean_r = self.reward_sum[fam] / n_i
            bonus = UCB_EXPLORATION_C * wf_prior(fam) * math.sqrt(math.log(total_n + 1.0) / n_i)
            sc = mean_r + bonus
            if sc > best_score:
                best_score = sc
                best_f = fam
        return best_f


def build_orthogonal_crossover_spec(
    *,
    trial_id: str,
    champion: Mapping[str, Any],
    runner_ups: Sequence[Mapping[str, Any]],
    core_num: int = 1,
    allow_tight_retry_2: bool = False,
) -> Optional[TrialSpec]:
    """Merge non-conflicting same-tier deltas from runner-ups into champion (preserving E0/E1 isolation)."""
    champ_tier = str(champion.get("tier") or "E0").strip().upper()
    champ_is_e0 = champ_tier in ("E0", "E0_PFIR")
    e1_equiv_keys = set(cp.E1_ONLY_EQUIV_SPEC_KEYS)

    champ_eq = copy.deepcopy(champion["equiv_spec"])
    champ_rec = copy.deepcopy(champion["hpc_recipe"])
    champ_opts = copy.deepcopy(champion["compile_opts"])
    champ_env = dict(champ_opts.get("explicit_env") or {})
    added_keys: List[str] = []

    for ru in runner_ups:
        ru_tier = str(ru.get("tier") or "E0").strip().upper()
        if champ_is_e0 and ru_tier != champ_tier:
            continue
        ru_eq = ru.get("equiv_spec") or {}
        for k, v in ru_eq.items():
            if champ_is_e0 and k in e1_equiv_keys:
                continue
            if v is True and not champ_eq.get(k):
                champ_eq[k] = True
                added_keys.append(f"equiv:{k}")
        ru_env = (ru.get("compile_opts") or {}).get("explicit_env") or {}
        for k, v in ru_env.items():
            if k not in champ_env:
                champ_env[k] = str(v)
                added_keys.append(f"env:{k}")

    if not added_keys:
        return None

    resolved_env, _ = cp.resolve_pairwise_env_mutexes(champ_env, core_num=core_num)
    _, clean_env = cp.validate_explicit_env(
        resolved_env, tier=champ_tier, allow_tight_retry_2=allow_tight_retry_2
    )
    if clean_env == dict((champion["compile_opts"].get("explicit_env") or {})) and champ_eq == champion["equiv_spec"]:
        return None
    champ_opts["explicit_env"] = clean_env

    return TrialSpec(
        trial_id=trial_id,
        stage="STAGE_3_CROSSOVER_LOO",
        family="crossover",
        tier=champ_tier,
        parent_trial_id=str(champion["trial_id"]),
        equiv_spec=champ_eq,
        hpc_recipe=champ_rec,
        compile_opts=champ_opts,
        description=f"Orthogonal crossover merging {len(added_keys)} delta(s): {', '.join(added_keys[:5])}",
        allow_tight_retry_2=allow_tight_retry_2,
    )


def build_loo_ablation_specs(
    *,
    champion: Mapping[str, Any],
    prefix: str = "LOO",
    max_ablations: int = 6,
) -> List[Tuple[str, TrialSpec]]:
    """Build Leave-One-Out ablation specs removing individual Stage-2 micro-arch knobs."""
    champ_opts = champion.get("compile_opts") or {}
    champ_env = dict(champ_opts.get("explicit_env") or {})
    micro_keys = [k for k in sorted(champ_env.keys()) if k in cp.B4_MICROARCH_SPACE]
    out: List[Tuple[str, TrialSpec]] = []

    for idx, knob in enumerate(micro_keys[:max_ablations], start=1):
        new_opts = copy.deepcopy(champ_opts)
        new_env = dict(champ_env)
        new_env.pop(knob, None)
        new_opts["explicit_env"] = new_env
        spec = TrialSpec(
            trial_id=f"{prefix}_{idx:02d}_drop_{knob.lower()[:24]}",
            stage="STAGE_3_CROSSOVER_LOO",
            family="loo_ablation",
            tier=str(champion.get("tier") or "E0"),
            parent_trial_id=str(champion["trial_id"]),
            equiv_spec=copy.deepcopy(champion["equiv_spec"]),
            hpc_recipe=copy.deepcopy(champion["hpc_recipe"]),
            compile_opts=new_opts,
            description=f"LOO ablation dropping {knob}",
        )
        out.append((knob, spec))
    return out


def build_pfir_loo_ablation_specs(
    *,
    champion: Mapping[str, Any],
    prefix: str = "S3P5_LOO",
) -> List[Tuple[str, TrialSpec]]:
    """Build Leave-One-Out ablation specs for multi-pass Stage 3.5 `pfir_spec` winners."""
    raw_pfir = champion.get("pfir_spec")
    if not isinstance(raw_pfir, Mapping):
        return []
    pf_keys = [
        k
        for k in (
            "enable_recursive_compose_dce",
            "enable_intra_lg_safe_cse_bypass",
            "enable_l1m_disjoint_cluster_interleave",
        )
        if bool(raw_pfir.get(k))
    ]
    if len(pf_keys) <= 1:
        return []
    out: List[Tuple[str, TrialSpec]] = []
    for idx, knob in enumerate(pf_keys, start=1):
        new_pfir = dict(raw_pfir)
        new_pfir[knob] = False
        spec = TrialSpec(
            trial_id=f"{prefix}_{idx:02d}_drop_{knob.replace('enable_', '')[:22]}",
            stage="STAGE_3P5_POST_FOLD_TAIL",
            family="pfir_loo_ablation",
            tier="E0_PFIR",
            parent_trial_id=str(champion["trial_id"]),
            equiv_spec=copy.deepcopy(champion["equiv_spec"]),
            hpc_recipe=copy.deepcopy(champion["hpc_recipe"]),
            compile_opts=copy.deepcopy(champion["compile_opts"]),
            description=f"Stage 3.5 Post-Fold LOO dropping {knob}",
            pfir_spec=new_pfir,
        )
        out.append((knob, spec))
    return out


def write_l2_negative_draft_yaml(
    *,
    out_dir: str,
    trial_id: str,
    spec: TrialSpec,
    regression_us: float,
    parent_us: float,
    cand_us: float,
) -> Tuple[str, str]:
    """Emit a path-safe, YAML-escaped `UNVERIFIED_DRAFT` Layer-2 negative-pattern card."""
    os.makedirs(out_dir, exist_ok=True)
    safe_slug = re.sub(r"[^a-z0-9_-]+", "_", str(trial_id).lower()).strip("_") or "trial"
    draft_id = f"neg-draft-{safe_slug[:48]}"
    yaml_path = os.path.join(out_dir, f"{draft_id}.yaml")
    env_str = ", ".join(f"{k}={v}" for k, v in sorted((spec.compile_opts.get("explicit_env") or {}).items()))
    summary = (
        f"Auto-distilled negative draft from {trial_id} ({spec.family}): "
        f"+{regression_us:.1f} us regression ({parent_us:.1f} -> {cand_us:.1f} us)"
    )
    yaml_lines = [
        f"id: {json.dumps(draft_id)}",
        "kind: negative_pattern",
        "status: UNVERIFIED_DRAFT",
        f"created_at: {int(time.time())}",
        f"family: {json.dumps(str(spec.family))}",
        f"stage: {json.dumps(str(spec.stage))}",
        f"regression_us: {regression_us:.2f}",
        f"summary: {json.dumps(summary)}",
        f"explicit_env_snapshot: {json.dumps(env_str)}",
    ]
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(yaml_lines) + "\n")
    return draft_id, yaml_path
