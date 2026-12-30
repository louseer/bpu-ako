#!/usr/bin/env python3
"""Layer-2 Knowledge Cards Advisor & Executable Negative Guardrail Engine (`bpu-ako-ab`, v3.4).

Bridges the 119+ Layer-2 `knowledge_cards` (`candidate_cards`, `negative_patterns`,
`repair_rules`, `interface_gaps`) inside `<KB>/knowledge_cards/index.json` directly into
AKO outer-loop `triage` and inner-loop `plan-qat-bc`:

  1. Resolves `<KB>/knowledge_cards/index.json` automatically via `kb_config.resolve_kb_path()`.
  2. Infers the target model's structural family / model group (from model name, seed recipe,
     explicit `--family`, or bottleneck keywords) and retrieves top-ranked positive cards,
     negative patterns, and repair rules filtered by platform (`J6P` / `S6P`).
  3. Extracts executable guardrail rules (`extract_guard_rules`) from both Layer-2
     `negative_patterns` and `compiler_presets.HARD_FORBIDDEN_ENVS` — covering:
       - Hard-blocked compiler flags (`VPU_PREFETCH=1`, `VPU_PRELOAD=1`, `COMPRESS_ENABLE=1`,
         `TRANS_AAE_SHARE_PORT=0`).
       - Conditional sign-flip flags (`HBDK_NATIVE_LOAD_TO_VIEW_DDR=1` blocked when `warp_count > 0`;
         `HBDK_NATIVE_LOAD_TO_VIEW_DDR=1 + HBDK_RESHAPE_PRESERVE_USER_LAYOUT=1` warning on `dt_3in1`).
       - Low-balance L1M saturation guard (`balance < 80` blocked on single-core `L2M == 0`).
       - Balance-without-WARP_HW warning (`balance < 100` without `WARP_SPLIT_AT_HW=0` when AAE skewed).
  4. `filter_steps_with_l2_guards(steps, advice, signals)`:
       - Hard-violating steps are moved out of active `steps` into `blocked_by_guards` (never silently
         dropped — preserves full auditability for Negative Results).
       - Soft warnings & supporting positive card IDs are attached directly onto each step
         (`l2_warnings`, `l2_supporting_cards`).
  5. `attach_l2_cards_to_opportunities(opps, advice)`:
       - Enriches each outer-loop `OPP-ID` with matching positive cards and negative guards.

Standard library only, Python 3.10+.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import ako_contracts as _ac
import compiler_presets as _presets
import kb_config as _kb_config

PLATFORM_ALIASES = {
    "j6p": "j6p", "b30p": "j6p", "b30pa": "j6p", "b30": "j6p", "nash-p": "j6p", "nash_p": "j6p", "bpu_march_bpu30p": "j6p",
    "j6h": "j6h", "b30h": "j6h", "nash-h": "j6h", "nash_h": "j6h", "bpu_march_bpu30h": "j6h",
    "j6m": "j6m", "b30g2": "j6m", "b30ga": "j6m", "nash-m": "j6m", "nash_m": "j6m", "bpu_march_bpu30g2": "j6m",
    "j6e": "j6e", "b30g": "j6e", "nash-e": "j6e", "nash_e": "j6e", "bpu_march_bpu30g": "j6e",
    "s6p": "s6p", "b30gua": "s6p", "starry-p": "s6p", "nash-starry-p": "s6p", "nash_starry_p": "s6p", "bpu_march_bpu30gua": "s6p",
    "any": "any", "all": "any",
}

LOCKED_SEARCH_KEYS_OUT_OF_SCOPE = _ac.LOCKED_CONTRACT_KEY_SET
MULTICORE_ENVS_OUT_OF_SCOPE = _ac.FORBIDDEN_MULTICORE_ENV_KEYS


def is_card_eligible_for_tier(card: Mapping[str, Any], tier: str = "E0") -> bool:
    """Block `experimental` / `near_exact` cards from polluting strict `E0` recommendations."""
    promo = str(card.get("promotion_status") or "eligible").strip().lower()
    if promo in ("rejected", "archived", "deprecated"):
        return False
    norm_tier = (tier or "E0").strip().upper()
    if norm_tier in ("E0", "E0_PFIR"):
        if promo == "experimental":
            return False
        num_tier = str(card.get("numerical_tier") or "bit_exact").strip().lower()
        if num_tier in ("near_exact", "e1", "approx"):
            return False
    return True

# Mapping from AKO opportunity types -> KB bottleneck / tag keywords
OPP_TYPE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "TAE-cliff-0tops": (
        "vpu_warp", "warp", "gridsample", "warp2d", "e-warp-batch", "bc_equiv", "hpc", "l1m", "spill", "0-tops",
    ),
    "TAE-idle": ("large_lg_fusion", "post_dp_coalesce", "schedule_balance", "tae", "idle", "coalesce"),
    "TAE-efficiency": ("bc_equiv", "attention_layout", "sdpa", "gemm", "conv", "linear", "fusion"),
    "memory-occupancy": ("memory_l2m", "l1m", "l2m", "spill", "ddr", "hpc", "layout"),
    "pipeline": ("vpu_warp", "aae", "warp", "trans", "vpu", "vae", "schedule_balance", "balance"),
    "AAE-skew": ("vpu_warp", "aae", "warp", "warp_aae_bound", "schedule_balance", "balance"),
}

EVIDENCE_BONUS = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}


# B30PA micro-architecture inheritance: J6H (`nash-h` / `b30h`, 3 cores) shares identical
# per-core TAE/VAE/AAE/TRANS/VPU/L1M(8 MiB)/L2M(24 MiB)/DDR(204 GB/s) hardware with J6P
# (`nash-p` / `b30p`, 4 cores), so J6H inherits J6P cards & executable negative guardrails
# unless a card explicitly declares `four_core_only: True`.
_PLATFORM_INHERITANCE: Dict[str, Tuple[str, ...]] = {
    "j6h": ("j6h", "j6p"),
}


def _canon_platform(val: Optional[str]) -> str:
    if not val:
        return "j6p"
    s = str(val).strip().lower()
    return PLATFORM_ALIASES.get(s, s)


def _platform_ok(card: Mapping[str, Any], target_platform: Optional[str]) -> bool:
    if not target_platform or str(target_platform).lower() in ("any", "all"):
        return True
    t = _canon_platform(target_platform)
    if t == "j6h" and bool(card.get("four_core_only")):
        return False
    plats = card.get("platforms") or card.get("platform_scope") or []
    if isinstance(plats, str):
        plats = [plats]
    if not plats:
        return True
    norm = {_canon_platform(str(p)) for p in plats}
    if "any" in norm:
        return True
    accepted = _PLATFORM_INHERITANCE.get(t, (t,))
    return any(p in norm for p in accepted)


def load_l2_kb_index(kb_dir: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Locate and load `<KB>/knowledge_cards/index.json` (gracefully returns `(None, None)` if absent)."""
    candidates: List[str] = []
    if kb_dir:
        exp = os.path.abspath(os.path.expanduser(kb_dir))
        if exp.endswith(".json") and os.path.isfile(exp):
            candidates.append(exp)
        else:
            candidates.append(os.path.join(exp, "knowledge_cards", "index.json"))
            candidates.append(os.path.join(exp, "index.json"))
    else:
        resolved_kb, _ = _kb_config.resolve_kb_path(None, require_exists=False)
        if resolved_kb:
            candidates.append(os.path.join(resolved_kb, "knowledge_cards", "index.json"))
        candidates.append(os.path.expanduser("~/.ako/recipes_kb/knowledge_cards/index.json"))

    for path in candidates:
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    doc = json.load(fh)
                if isinstance(doc, dict) and isinstance(doc.get("cards"), list):
                    return doc, path
            except Exception:
                continue
    return None, None


def infer_family_and_group(
    kb_index: Mapping[str, Any],
    *,
    model_name: Optional[str] = None,
    family: Optional[str] = None,
    seed_origin: Optional[str] = None,
    signals: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Infer `(family, model_group, related_families)` from explicit family, model name,
    seed recipe model ID, or static signals."""
    families_map = kb_index.get("families") or {}
    models_map = kb_index.get("models") or {}

    if family and family in families_map:
        rel = list((families_map[family] or {}).get("related_families") or [])
        return family, None, rel

    probes: List[str] = []
    if model_name:
        probes.append(str(model_name))
    if seed_origin:
        probes.append(str(seed_origin).split("__")[0])

    # 1) Direct model ID or alias match in `kb_index["models"]`
    for probe in probes:
        pl = probe.lower().strip()
        if not pl:
            continue
        for mid, meta in models_map.items():
            if not isinstance(meta, dict):
                continue
            aliases = [str(mid)] + [str(a) for a in (meta.get("aliases") or [])]
            if any(pl == a.lower() or a.lower() in pl or pl in a.lower() for a in aliases if len(a) >= 4):
                fam = meta.get("family")
                grp = meta.get("group")
                rel = list((families_map.get(fam) or {}).get("related_families") or []) if fam else []
                return fam, grp, rel

    # 2) Heuristic keyword match from model_name / signals
    joined = " ".join(probes).lower()
    fam_res: Optional[str]
    if any(k in joined for k in ("dt_3in1", "dt3in1", "dt_stage12", "dt_stage3", "dt_stage1", "1204t1", "1215a1")):
        fam_res = "dt_family"
    elif any(k in joined for k in ("stage3", "road_head", "traffic_light", "parking_base", "god_stage2")):
        fam_res = "transformer_sdpa"
    elif any(k in joined for k in ("warp", "park", "all_stage1")) or int((signals or {}).get("warp_count") or 0) > 0:
        fam_res = "bev_warp"
    elif any(k in joined for k in ("stage2", "masking", "quality", "backbone")):
        fam_res = "cnn_backbone"
    else:
        fam_res = (
            "generic_bpu"
            if "generic_bpu" in families_map
            else (list(families_map.keys())[0] if families_map else None)
        )

    rel = list((families_map.get(fam_res) or {}).get("related_families") or []) if fam_res else []
    return fam_res, None, rel


def _card_blob(card: Mapping[str, Any]) -> str:
    parts = [
        str(card.get("id") or ""),
        str(card.get("title") or ""),
        str(card.get("hint_key") or ""),
        str(card.get("pattern_key") or ""),
        str(card.get("bottleneck_class") or ""),
        str(card.get("observed_effect") or ""),
        str(card.get("root_cause") or ""),
        str(card.get("guard_recommendation") or ""),
        str(card.get("effective_repair") or ""),
        " ".join(str(t) for t in (card.get("tags") or [])),
        " ".join(str(k) for k in (card.get("env_values") or {}).keys()) if isinstance(card.get("env_values"), dict) else "",
    ]
    return " ".join(parts).lower()


def _compact_card(card: Mapping[str, Any], score: float) -> Dict[str, Any]:
    return {
        "id": card.get("id"),
        "kind": card.get("kind"),
        "title": card.get("title"),
        "bottleneck_class": card.get("bottleneck_class"),
        "evidence_level": card.get("evidence_level"),
        "numerical_tier": card.get("numerical_tier"),
        "families": list(card.get("families") or []),
        "tags": list(card.get("tags") or []),
        "env_values": card.get("env_values") if isinstance(card.get("env_values"), dict) else {},
        "observed_effect": card.get("observed_effect"),
        "guard_recommendation": card.get("guard_recommendation"),
        "root_cause": card.get("root_cause"),
        "effective_repair": card.get("effective_repair"),
        "score": round(score, 2),
    }


def extract_guard_rules(
    kb_index: Optional[Mapping[str, Any]] = None,
    *,
    platform: str = "J6P",
) -> List[Dict[str, Any]]:
    """Build executable guard rules from Layer-2 `negative_patterns` + static hard-blocklists.

    Each rule has:
      - `rule_id`: unique identifier
      - `card_id`: Layer-2 card ID (or `static_preset`)
      - `severity`: `"HARD_BLOCK"` | `"WARN"`
      - `kind`: `"env_forbidden"` | `"env_if_warp"` | `"env_combo_warn"` | `"low_balance_l2m0"` | `"balance_needs_warp_hw"`
      - `env_key` / `bad_values` / `message`
    """
    cards = (kb_index or {}).get("cards") or []
    neg_cards = [c for c in cards if c.get("kind") == "negative_patterns" and _platform_ok(c, platform)]

    def _find_card_id(*needles: str) -> str:
        for c in neg_cards:
            blob = _card_blob(c)
            if all(n.lower() in blob for n in needles):
                return str(c.get("id") or "l2_negative_pattern")
        return "static_preset"

    rules: List[Dict[str, Any]] = []

    # 1. Static hard-forbidden env flags (enriched with L2 card IDs when present)
    for env_k, (bad_vals, reason) in _presets.HARD_FORBIDDEN_ENVS.items():
        cid = _find_card_id(env_k)
        rules.append({
            "rule_id": f"guard_forbid_{env_k.lower()}",
            "card_id": cid,
            "severity": "HARD_BLOCK",
            "kind": "env_forbidden",
            "env_key": env_k,
            "bad_values": list(bad_vals),
            "message": f"[{cid}] {env_k} in {list(bad_vals)} forbidden: {reason}",
        })

    # 2. Conditional sign-flip: HBDK_NATIVE_LOAD_TO_VIEW_DDR=1 forbidden when warp_count > 0
    cid_warp = _find_card_id("hbdk_native_load_to_view_ddr", "warp")
    rules.append({
        "rule_id": "guard_native_load_with_warp",
        "card_id": cid_warp if cid_warp != "static_preset" else "neg-84992f434637",
        "severity": "HARD_BLOCK",
        "kind": "env_if_warp",
        "env_key": "HBDK_NATIVE_LOAD_TO_VIEW_DDR",
        "bad_values": ["1", "true", "on"],
        "message": (
            f"[{cid_warp if cid_warp != 'static_preset' else 'neg-84992f434637'}] "
            "HBDK_NATIVE_LOAD_TO_VIEW_DDR=1 causes +1.6ms VPU warp tile blowup when model contains warp/grid_sample ops"
        ),
    })

    # 3. Low-balance L1M saturation guard on L2M=0 models (balance < 80)
    cid_lowbal = _find_card_id("balance", "l1m", "saturation")
    if cid_lowbal == "static_preset":
        cid_lowbal = _find_card_id("balance", "l1m")
    rules.append({
        "rule_id": "guard_low_balance_l2m0",
        "card_id": cid_lowbal if cid_lowbal != "static_preset" else "neg-e8755f7443bc",
        "severity": "HARD_BLOCK",
        "kind": "low_balance_l2m0",
        "min_safe_balance": 80,
        "message": (
            f"[{cid_lowbal if cid_lowbal != 'static_preset' else 'neg-e8755f7443bc'}] "
            "balance < 80 causes severe L1M saturation regression on single-core L2M=0 B30P models; stay in [80..100]"
        ),
    })

    # 4. Warning: balance < 100 without WARP_SPLIT_AT_HW=0 on warp/AAE-skewed models
    cid_bal_warp = _find_card_id("balance", "warp", "without")
    if cid_bal_warp == "static_preset":
        cid_bal_warp = _find_card_id("balance", "warp")
    rules.append({
        "rule_id": "guard_balance_without_warp_hw",
        "card_id": cid_bal_warp if cid_bal_warp != "static_preset" else "neg-f179ca8675d2",
        "severity": "WARN",
        "kind": "balance_needs_warp_hw",
        "message": (
            f"[{cid_bal_warp if cid_bal_warp != 'static_preset' else 'neg-f179ca8675d2'}] "
            "Tuning balance < 100 without DEV_B30_DISABLE_WARP_SPLIT_AT_HW=0 misses AAE 6-core load balance gains"
        ),
    })

    # 5. Warning: combo HBDK_NATIVE_LOAD_TO_VIEW_DDR=1 + HBDK_RESHAPE_PRESERVE_USER_LAYOUT=1 on dt_3in1
    cid_combo = _find_card_id("hbdk_native_load_to_view_ddr", "hbdk_reshape_preserve_user_layout")
    if cid_combo != "static_preset":
        rules.append({
            "rule_id": "guard_native_load_reshape_combo",
            "card_id": cid_combo,
            "severity": "WARN",
            "kind": "env_combo_warn",
            "env_keys": ["HBDK_NATIVE_LOAD_TO_VIEW_DDR", "HBDK_RESHAPE_PRESERVE_USER_LAYOUT"],
            "message": (
                f"[{cid_combo}] Enabling HBDK_NATIVE_LOAD_TO_VIEW_DDR=1 together with "
                "HBDK_RESHAPE_PRESERVE_USER_LAYOUT=1 showed bad-layout regression on dt_3in1; A/B separately if regressed"
            ),
        })

    # 6. Load typed `guard_rule` payloads directly from structured L2 `negative_patterns` cards.
    #    Replaces fragile natural-language regex extraction so conditional prose like
    #    "never set custom BURST_LEN ... when DEV_B30_SET_ARBITRATION_PRIORITY=1" never
    #    false-positives on safe compiler flags.
    seen_rule_ids = {str(r.get("rule_id") or "") for r in rules}
    for c in neg_cards:
        typed_gr = c.get("guard_rule")
        if not isinstance(typed_gr, Mapping):
            continue
        rid = str(typed_gr.get("rule_id") or f"guard_typed_{c.get('id')}")
        if rid in seen_rule_ids:
            continue
        rkind = str(typed_gr.get("kind") or "")
        if rkind not in ("env_forbidden", "env_warn", "env_if_warp", "mutex_pair", "env_combo_warn", "low_balance_l2m0"):
            continue
        ek = typed_gr.get("env_key")
        if ek and (ek in _presets.B1_SAFE_CORE or ek in _presets.B2_GRAPH_CLEANUP):
            continue
        merged_rule = dict(typed_gr)
        merged_rule.setdefault("rule_id", rid)
        merged_rule.setdefault("card_id", str(c.get("id") or "typed_card"))
        merged_rule.setdefault("severity", "WARN")
        rules.append(merged_rule)
        seen_rule_ids.add(rid)

    return rules


def advise_from_l2_kb(
    *,
    kb_dir: Optional[str] = None,
    model_name: Optional[str] = None,
    family: Optional[str] = None,
    seed_origin: Optional[str] = None,
    platform: str = "J6P",
    bottlenecks: Sequence[str] = (),
    signals: Optional[Mapping[str, Any]] = None,
    top_k_positive: int = 8,
    top_k_negative: int = 8,
    top_k_repairs: int = 4,
) -> Dict[str, Any]:
    """Retrieve structured Layer-2 optimization advice + executable guard rules."""
    kb_index, kb_index_path = load_l2_kb_index(kb_dir)
    if kb_index is None:
        return {
            "available": False,
            "kb_index_path": None,
            "family": family,
            "model_group": None,
            "related_families": [],
            "positive_cards": [],
            "negative_patterns": [],
            "repair_rules": [],
            "guard_rules": extract_guard_rules(None, platform=platform),
            "total_cards_scanned": 0,
        }

    fam, grp, rel_fams = infer_family_and_group(
        kb_index,
        model_name=model_name,
        family=family,
        seed_origin=seed_origin,
        signals=signals,
    )

    want_keywords: Set[str] = set()
    for b in bottlenecks:
        want_keywords.add(str(b).lower())
        for kw in OPP_TYPE_KEYWORDS.get(str(b), ()):
            want_keywords.add(kw.lower())
    if signals:
        if int(signals.get("warp_count") or 0) > 0 or float(signals.get("aae_skew_ratio") or 0.0) >= 1.8:
            want_keywords.update(("vpu_warp", "warp", "aae", "schedule_balance"))
        if signals.get("baseline_l2m_mb") is not None and float(signals["baseline_l2m_mb"]) <= 0.0:
            want_keywords.update(("l1m", "schedule_balance"))
        elif signals.get("baseline_l2m_mb") is not None and float(signals["baseline_l2m_mb"]) > 0.0:
            want_keywords.add("memory_l2m")

    pos_scored: List[Tuple[float, Dict[str, Any]]] = []
    neg_scored: List[Tuple[float, Dict[str, Any]]] = []
    rep_scored: List[Tuple[float, Dict[str, Any]]] = []

    cards = kb_index.get("cards") or []
    req_tier = str((signals or {}).get("tier") or "E0")
    for c in cards:
        if not _platform_ok(c, platform):
            continue
        kind = str(c.get("kind") or "")
        if kind == "candidate_cards" and not is_card_eligible_for_tier(c, tier=req_tier):
            continue
        c_fams = set(str(x) for x in (c.get("families") or []))
        c_grps = set(str(x) for x in (c.get("model_groups") or []))
        c_tags = {str(x).lower() for x in (c.get("tags") or [])}
        blob = _card_blob(c)

        score = 0.0
        if fam and fam in c_fams:
            score += 6.0
        elif rel_fams and (set(rel_fams) & c_fams):
            score += 3.5
        elif "generic_bpu" in c_fams:
            score += 1.5
        if grp and grp in c_grps:
            score += 4.0
        if str(c.get("origin") or "") == "staging_L2":
            score += 1.5  # prefer empirically promoted local experiments over generic seed cards

        ev_lv = str(c.get("evidence_level") or "").upper()
        score += EVIDENCE_BONUS.get(ev_lv, 0.0)

        for kw in want_keywords:
            if kw in c_tags or kw in blob:
                score += 1.2

        if score <= 0.0:
            continue
        item = _compact_card(c, score)
        if kind == "candidate_cards":
            pos_scored.append((score, item))
        elif kind == "negative_patterns":
            neg_scored.append((score, item))
        elif kind == "repair_rules":
            rep_scored.append((score, item))

    pos_scored.sort(key=lambda x: (-x[0], str(x[1].get("id") or "")))
    neg_scored.sort(key=lambda x: (-x[0], str(x[1].get("id") or "")))
    rep_scored.sort(key=lambda x: (-x[0], str(x[1].get("id") or "")))

    return {
        "available": True,
        "kb_index_path": kb_index_path,
        "platform": _canon_platform(platform),
        "family": fam,
        "model_group": grp,
        "related_families": rel_fams,
        "total_cards_scanned": len(cards),
        "positive_cards": [x[1] for x in pos_scored[:top_k_positive]],
        "negative_patterns": [x[1] for x in neg_scored[:top_k_negative]],
        "repair_rules": [x[1] for x in rep_scored[:top_k_repairs]],
        "guard_rules": extract_guard_rules(kb_index, platform=platform),
    }


def filter_steps_with_l2_guards(
    steps: Sequence[Dict[str, Any]],
    advice: Mapping[str, Any],
    signals: Optional[Mapping[str, Any]] = None,
    *,
    allow_tight_retry_2: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter candidate steps using Layer-2 executable guard rules.

    - Steps triggering any `HARD_BLOCK` rule are moved into `blocked_by_guards` (with exact
      `guard_violations` explaining why) rather than silently deleted.
    - Surviving steps get `l2_warnings` (soft advisories) and `l2_supporting_cards` (matching
      positive L2 card IDs), and are renumbered sequentially (`step_id = 1..N`).
    """
    sig = signals or {}
    guard_rules = list(advice.get("guard_rules") or [])
    pos_cards = list(advice.get("positive_cards") or [])
    warp_count = int(sig.get("warp_count") or 0)
    l2m_mb = sig.get("baseline_l2m_mb")
    aae_skew = float(sig.get("aae_skew_ratio") or 0.0)

    kept: List[Dict[str, Any]] = []
    blocked: List[Dict[str, Any]] = []

    for raw_step in steps:
        step = dict(raw_step)
        patch = step.get("compile_opts_patch") or {}
        env_map = {str(k): str(v) for k, v in (patch.get("explicit_env") or {}).items()}
        bal = patch.get("balance")
        step_tier = str(step.get("tier") or "E0").upper()

        hard_hits: List[Dict[str, str]] = []
        warnings: List[Dict[str, str]] = []

        # Hard AKO scope exclusions: L2M compile params and multi-core schemes are NOT in search space
        for lk in sorted(LOCKED_SEARCH_KEYS_OUT_OF_SCOPE):
            if lk in patch:
                hard_hits.append({
                    "rule_id": f"scope_lock_{lk}",
                    "card_id": "ako_contract_lock",
                    "message": f"[Contract Lock] `{lk}` is locked to baseline and excluded from AKO search space",
                })
        for mk in sorted(MULTICORE_ENVS_OUT_OF_SCOPE):
            if mk in env_map:
                hard_hits.append({
                    "rule_id": f"scope_multicore_{mk.lower()}",
                    "card_id": "ako_contract_lock",
                    "message": f"[Contract Lock] Multi-core knob `{mk}` is excluded from AKO search scope",
                })
        for ek in sorted(env_map):
            if "L2M_SIZE" in ek.upper():
                hard_hits.append({
                    "rule_id": f"scope_l2m_env_{ek.lower()}",
                    "card_id": "ako_contract_lock",
                    "message": f"[Contract Lock] L2M knob `{ek}` is excluded from AKO search space",
                })

        # Also enforce compiler_presets tier validation on explicit_env
        step_allow_tr2 = bool(allow_tight_retry_2 or step.get("allow_tight_retry_2"))
        tier_viols, _ = _presets.validate_explicit_env(
            env_map,
            tier=step_tier,
            allow_tight_retry_2=step_allow_tr2,
        )
        for tv in tier_viols:
            if tv["severity"] == "TIER_BLOCK":
                hard_hits.append({
                    "rule_id": f"tier_block_{tv['env'].lower()}",
                    "card_id": "tier_gate",
                    "message": f"[E0 Tier Gate] {tv['env']}={tv['value']}: {tv['reason']}",
                })
            elif tv["severity"] == "HARD_BLOCK":
                hard_hits.append({
                    "rule_id": f"preset_block_{tv['env'].lower()}",
                    "card_id": "static_preset",
                    "message": f"[Preset Hard Block] {tv['env']}={tv['value']}: {tv['reason']}",
                })

        for rule in guard_rules:
            rkind = rule.get("kind")
            sev = rule.get("severity", "WARN")
            hit = False

            if rkind in ("env_forbidden", "env_warn"):
                ek = rule.get("env_key")
                bads = {str(x).lower() for x in (rule.get("bad_values") or [])}
                if ek in env_map and env_map[ek].lower() in bads:
                    hit = True
            elif rkind == "env_if_warp":
                ek = rule.get("env_key")
                bads = {str(x).lower() for x in (rule.get("bad_values") or [])}
                if warp_count > 0 and ek in env_map and env_map[ek].lower() in bads:
                    hit = True
            elif rkind == "low_balance_l2m0":
                min_b = int(rule.get("min_safe_balance") or 80)
                if bal is not None and int(bal) < min_b and (l2m_mb is not None and float(l2m_mb) <= 0.0):
                    hit = True
            elif rkind == "balance_needs_warp_hw":
                if (
                    bal is not None
                    and int(bal) < 100
                    and (warp_count > 0 or aae_skew >= 1.8)
                    and env_map.get("DEV_B30_DISABLE_WARP_SPLIT_AT_HW") != "0"
                ):
                    hit = True
            elif rkind in ("env_combo_warn", "mutex_pair"):
                eks = list(rule.get("env_keys") or [])
                if eks and all(k in env_map and not _ac.is_falsy_env_value(env_map.get(k)) for k in eks):
                    hit = True

            if hit:
                rec = {
                    "rule_id": str(rule.get("rule_id") or ""),
                    "card_id": str(rule.get("card_id") or ""),
                    "message": str(rule.get("message") or ""),
                }
                if sev == "HARD_BLOCK":
                    hard_hits.append(rec)
                else:
                    warnings.append(rec)

        if hard_hits:
            step["blocked_reason"] = "; ".join(h["message"] for h in hard_hits)
            step["guard_violations"] = hard_hits
            blocked.append(step)
            continue

        # Attach up to 3 relevant positive L2 card references for human/agent explainability
        step_blob = (
            f"{step.get('name', '')} {step.get('hypothesis', '')} "
            + " ".join(env_map.keys())
        ).lower()
        supporting: List[Dict[str, Any]] = []
        for pc in pos_cards:
            pc_envs = pc.get("env_values") or {}
            overlap = bool(set(env_map.keys()) & set(pc_envs.keys()))
            tag_hit = any(str(t).lower() in step_blob for t in (pc.get("tags") or []))
            if overlap or tag_hit:
                supporting.append({
                    "id": pc.get("id"),
                    "title": pc.get("title"),
                    "evidence_level": pc.get("evidence_level"),
                })
            if len(supporting) >= 3:
                break

        if warnings:
            step["l2_warnings"] = warnings
        if supporting:
            step["l2_supporting_cards"] = supporting
        step["step_id"] = len(kept) + 1
        kept.append(step)

    return kept, blocked


def attach_l2_cards_to_opportunities(
    opps: Sequence[Dict[str, Any]],
    advice: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Return a new list of opportunities enriched with matching Layer-2 positive cards and guards."""
    pos_cards = list(advice.get("positive_cards") or [])
    neg_cards = list(advice.get("negative_patterns") or [])
    enriched: List[Dict[str, Any]] = []

    for opp in opps:
        entry = dict(opp)
        otype = str(opp.get("type") or "")
        kws = set(OPP_TYPE_KEYWORDS.get(otype, ()))
        matched_pos: List[Dict[str, Any]] = []
        matched_neg: List[Dict[str, Any]] = []

        for pc in pos_cards:
            blob = _card_blob(pc)
            if any(k in blob for k in kws):
                matched_pos.append({
                    "id": pc.get("id"),
                    "title": pc.get("title"),
                    "evidence_level": pc.get("evidence_level"),
                    "observed_effect": str(pc.get("observed_effect") or "")[:180],
                })
            if len(matched_pos) >= 3:
                break

        for nc in neg_cards:
            blob = _card_blob(nc)
            if any(k in blob for k in kws):
                matched_neg.append({
                    "id": nc.get("id"),
                    "title": nc.get("title"),
                    "guard_recommendation": str(nc.get("guard_recommendation") or "")[:180],
                })
            if len(matched_neg) >= 3:
                break

        if matched_pos:
            entry["l2_recommended_cards"] = matched_pos
        if matched_neg:
            entry["l2_negative_guards"] = matched_neg
        enriched.append(entry)

    return enriched
