#!/usr/bin/env python3
"""AKO v4.5 Automated Negative/Failure/Ablation Distiller (`kb_distiller.py`).

Bridges `deep-explore` / Campaign trial records into `hbdk-kb` (`StagingKnowledgePool`)-compatible
Layer-2 YAML cards (`negative_patterns` & `repair_rules`) WITH machine-executable `guard_rule`
payloads so future runs block proven bad knobs/combinations BEFORE compilation.

Captures all 5 empirical failure & negative classes:
  1. `COMPILE_FAILED` (extracts C++ assertion `file:line`, SIGILL, `BadLayout`, timeout)
  2. `EVAL_FAILED` (BPU 557 hang, SMMU `CMD_SYNC` timeout, SSH drop)
  3. Accuracy gate violations (`E0 diff_bytes > 0` or `E1 min_cos < 0.999`)
  4. Relative or absolute latency regressions (`>= max(5.0%, 3 * noise_us)` or `>= 500 us`)
  5. `deep_ablation` (LOO-falsified zero/negative-gain knobs)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

MIN_RELATIVE_REGRESSION_PCT = 5.0
NOISE_REGRESSION_MULTIPLIER = 3.0
ABSOLUTE_REGRESSION_FLOOR_US = 500.0

_CPP_ASSERT_RE = re.compile(r"([A-Za-z0-9_./-]+\.(?:cpp|cc|h|hpp)):(\d+)")
_BAD_LAYOUT_RE = re.compile(r"\b(BadLayout|BadSramLocation|SIGILL|SIGSEGV|ExitCode\s+13[0-9])\b", re.IGNORECASE)


def _canon_platform_list(chip: str) -> List[str]:
    c = (chip or "j6p").strip().lower()
    if c in ("j6h", "nash-h", "nash_h", "b30h", "bpu_march_bpu30h"):
        return ["j6h"]
    if c in ("j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2"):
        return ["j6m"]
    if c in ("s6p", "starry-p", "nash-starry-p", "nash_starry_p", "b30gua", "bpu_march_bpu30gua"):
        return ["s6p"]
    if c in ("j6e", "nash-e", "nash_e", "b30g", "bpu_march_bpu30g"):
        return ["j6e"]
    return ["j6p"]


def _yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    return json.dumps(str(val), ensure_ascii=False)


def _dump_simple_yaml(data: Mapping[str, Any], indent: int = 0) -> str:
    lines: List[str] = []
    pad = " " * indent
    for k, v in data.items():
        if isinstance(v, Mapping):
            if not v:
                lines.append(f"{pad}{k}: {{}}")
            else:
                lines.append(f"{pad}{k}:")
                lines.append(_dump_simple_yaml(v, indent + 2))
        elif isinstance(v, (list, tuple)):
            if not v:
                lines.append(f"{pad}{k}: []")
            else:
                lines.append(f"{pad}{k}:")
                for item in v:
                    if isinstance(item, Mapping):
                        first = True
                        for ik, iv in item.items():
                            prefix = f"{pad}  - " if first else f"{pad}    "
                            first = False
                            lines.append(f"{prefix}{ik}: {_yaml_scalar(iv)}")
                    else:
                        lines.append(f"{pad}  - {_yaml_scalar(item)}")
        else:
            lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
    return "\n".join(lines)


def _extract_error_signature(error_msg: str) -> str:
    m_cpp = _CPP_ASSERT_RE.search(error_msg or "")
    m_sig = _BAD_LAYOUT_RE.search(error_msg or "")
    parts: List[str] = []
    if m_cpp:
        parts.append(f"{os.path.basename(m_cpp.group(1))}:{m_cpp.group(2)}")
    if m_sig:
        parts.append(m_sig.group(1))
    if parts:
        return "|".join(parts)
    clean = " ".join((error_msg or "unknown_error").split())
    return clean[:96]


def _synthesize_executable_guard_rule(
    *,
    card_id: str,
    env_diff: Mapping[str, str],
    severity: str,
    platforms: Sequence[str],
    reason: str,
) -> Optional[Dict[str, Any]]:
    # Include ALL changed keys (including falsy `"0"` overrides like `TRANS_AAE_SHARE_PORT=0` and numeric thresholds)
    changed_items = sorted(
        (str(k).strip(), str(v).strip())
        for k, v in env_diff.items()
        if str(k).strip() and str(v).strip() != ""
    )
    if len(changed_items) == 1:
        ek, ev = changed_items[0]
        return {
            "rule_id": f"guard_{card_id.replace('-', '_')}",
            "card_id": card_id,
            "severity": severity,
            "kind": "env_forbidden" if severity == "HARD_BLOCK" else "env_warn",
            "platforms": list(platforms),
            "env_key": ek,
            "bad_values": [ev],
            "message": f"[{card_id}] {reason}",
        }
    if len(changed_items) >= 2:
        return {
            "rule_id": f"guard_{card_id.replace('-', '_')}",
            "card_id": card_id,
            "severity": severity,
            "kind": "mutex_pair" if severity == "HARD_BLOCK" else "env_combo_warn",
            "platforms": list(platforms),
            "env_keys": [k for k, _ in changed_items],
            "env_values": {k: v for k, v in changed_items},
            "message": f"[{card_id}] {reason}",
        }
    return None


def _diff_env(cand_opts: Mapping[str, Any], base_opts: Mapping[str, Any]) -> Dict[str, str]:
    c_env = {str(k): str(v) for k, v in (cand_opts.get("explicit_env") or {}).items()}
    b_env = {str(k): str(v) for k, v in (base_opts.get("explicit_env") or {}).items()}
    return {k: v for k, v in sorted(c_env.items()) if b_env.get(k) != v}


def distill_trials_to_staging(
    *,
    trials: Sequence[Mapping[str, Any]],
    ablations: Sequence[Mapping[str, Any]] = (),
    staging_root: str,
    model_name: str,
    family: str = "generic_bpu",
    chip: str = "j6p",
) -> Dict[str, Any]:
    """Distill terminal trials & LOO ablations into standard L2 `negative_patterns` & `repair_rules`."""
    abs_root = os.path.abspath(staging_root)
    neg_dir = os.path.join(abs_root, "negative_patterns")
    rep_dir = os.path.join(abs_root, "repair_rules")
    os.makedirs(neg_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)

    by_id = {str(t.get("trial_id") or ""): t for t in trials}
    base_row = by_id.get("BASE") or {}
    raw_base_opts = base_row.get("compile_opts")
    base_opts: Dict[str, Any] = dict(raw_base_opts) if isinstance(raw_base_opts, Mapping) else {}
    base_us = float(base_row.get("board_median_us") or 0.0)
    base_noise = float(base_row.get("board_noise_us") or 1.0)
    platforms = _canon_platform_list(chip)
    now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    written_neg: List[Dict[str, Any]] = []
    written_rep: List[Dict[str, Any]] = []

    for row in trials:
        tid = str(row.get("trial_id") or "")
        if not tid or tid == "BASE":
            continue
        status = str(row.get("status") or "")
        tier = str(row.get("tier") or "E0").upper()
        raw_c_opts = row.get("compile_opts")
        c_opts: Dict[str, Any] = dict(raw_c_opts) if isinstance(raw_c_opts, Mapping) else {}
        parent_row = by_id.get(str(row.get("parent_trial_id") or "BASE")) or base_row
        raw_p_opts = parent_row.get("compile_opts")
        p_opts: Dict[str, Any] = dict(raw_p_opts) if isinstance(raw_p_opts, Mapping) else base_opts
        env_delta = _diff_env(c_opts, p_opts)
        err_msg = str(row.get("error_msg") or "")

        failure_class: Optional[str] = None
        severity = "WARN"
        pct_change = 0.0
        reason = ""

        if status == "COMPILE_FAILED":
            failure_class = "compile_crash"
            sig = _extract_error_signature(err_msg)
            severity = "HARD_BLOCK" if _CPP_ASSERT_RE.search(err_msg) or _BAD_LAYOUT_RE.search(err_msg) else "WARN"
            reason = f"Compiler failure ({sig}) on {model_name} with {env_delta or 'trial spec'}"
            rep_hash = hashlib.sha256(f"repair|{chip}|{sig}|{sorted(env_delta.items())}".encode()).hexdigest()[:12]
            rep_id = f"repair-{rep_hash}"
            rep_card = {
                "id": rep_id,
                "rule_id": rep_id,
                "kind": "repair_rules",
                "origin": "staging_L2",
                "promotion_status": "eligible",
                "numerical_tier": "bit_exact",
                "platforms": platforms,
                "families": [family],
                "stage": str(row.get("stage") or "compile"),
                "error_signature": sig,
                "root_cause": err_msg[:240],
                "effective_repair": f"Drop offending knob(s) {list(env_delta.keys()) or [tid]}",
                "succeeded": True,
                "recorded_at_utc": now_utc,
            }
            rep_path = os.path.join(rep_dir, f"{rep_id}.yaml")
            with open(rep_path, "w", encoding="utf-8") as fh:
                fh.write(_dump_simple_yaml(rep_card) + "\n")
            written_rep.append(rep_card)

        elif status == "EVAL_FAILED":
            failure_class = "board_eval_failure"
            sig = _extract_error_signature(err_msg)
            severity = "HARD_BLOCK" if ("557" in err_msg or "smmu" in err_msg.lower()) else "WARN"
            reason = f"On-board runtime fault ({sig}) on {model_name}"

        elif status == "DONE":
            diff_b = row.get("diff_bytes")
            min_cos = row.get("min_cos")
            med_us = float(row.get("board_median_us") or 0.0)
            p_us = float(parent_row.get("board_median_us") or base_us or 0.0)
            p_noise = max(float(parent_row.get("board_noise_us") or base_noise), 1.0)
            if tier in ("E0", "E0_PFIR") and diff_b is not None and int(diff_b) > 0:
                failure_class = "e0_bit_exact_violation"
                severity = "HARD_BLOCK"
                reason = f"Violated E0 0-byte gate (diff_bytes={diff_b}) on {model_name}"
            elif tier == "E1" and min_cos is not None and float(min_cos) < 0.999:
                failure_class = "e1_cosine_violation"
                severity = "WARN"
                reason = f"Violated E1 cosine gate (min_cos={min_cos:.6f} < 0.999) on {model_name}"
            elif p_us > 0.0 and med_us > p_us:
                reg_us = med_us - p_us
                pct_change = 100.0 * reg_us / p_us
                if reg_us >= ABSOLUTE_REGRESSION_FLOOR_US or (
                    pct_change >= MIN_RELATIVE_REGRESSION_PCT and reg_us >= NOISE_REGRESSION_MULTIPLIER * p_noise
                ):
                    failure_class = "latency_regression"
                    severity = "WARN"
                    reason = f"Regressed +{reg_us:.1f} us (+{pct_change:.2f}%) on {model_name}"

        if not failure_class:
            continue

        key_sig = f"{chip}|{family}|{failure_class}|{sorted(env_delta.items())}|{row.get('family')}"
        neg_hash = hashlib.sha256(key_sig.encode("utf-8")).hexdigest()[:12]
        neg_id = f"neg-{neg_hash}"
        guard_rule = _synthesize_executable_guard_rule(
            card_id=neg_id,
            env_diff=env_delta,
            severity=severity,
            platforms=platforms,
            reason=reason,
        )
        neg_card: Dict[str, Any] = {
            "id": neg_id,
            "negative_id": neg_id,
            "kind": "negative_patterns",
            "origin": "staging_L2",
            "promotion_status": "eligible",
            "numerical_tier": "bit_exact" if tier in ("E0", "E0_PFIR") else "near_exact",
            "title": f"[{failure_class}] {model_name}: {', '.join(env_delta.keys()) or tid}",
            "pattern_key": f"{family}.{failure_class}.{neg_hash[:6]}",
            "platforms": platforms,
            "families": [family],
            "stage": str(row.get("stage") or "explore"),
            "root_cause": reason,
            "improvement_pct": round(-pct_change, 3),
            "guard_recommendation": f"Avoid {env_delta or tid} on {family} ({chip}); {reason}",
            "env_values": env_delta,
            "occurrences": 1,
            "needs_revalidation": False,
            "recorded_at_utc": now_utc,
        }
        if guard_rule is not None:
            neg_card["guard_rule"] = guard_rule
        with open(os.path.join(neg_dir, f"{neg_id}.yaml"), "w", encoding="utf-8") as fh:
            fh.write(_dump_simple_yaml(neg_card) + "\n")
        written_neg.append(neg_card)

    for ab in ablations:
        if str(ab.get("decision") or "").upper() not in ("DROP", "PRUNED", "REDUNDANT"):
            continue
        knob = str(ab.get("knob_name") or "").strip()
        if not knob:
            continue
        ab_hash = hashlib.sha256(f"loo|{chip}|{family}|{knob}".encode("utf-8")).hexdigest()[:12]
        neg_id = f"neg-{ab_hash}"
        delta_us = float(ab.get("delta_us") or 0.0)
        neg_card = {
            "id": neg_id,
            "negative_id": neg_id,
            "kind": "negative_patterns",
            "origin": "staging_L2",
            "promotion_status": "eligible",
            "numerical_tier": "bit_exact",
            "title": f"[loo_falsified] {model_name}: {knob} contributed zero/negative gain",
            "pattern_key": f"{family}.loo_falsified.{ab_hash[:6]}",
            "platforms": platforms,
            "families": [family],
            "stage": "STAGE_3_CROSSOVER_LOO",
            "root_cause": f"Sequential LOO ablation dropped {knob} (delta_us={delta_us:+.1f})",
            "improvement_pct": 0.0,
            "guard_recommendation": f"Prune {knob} on {family} when LOO shows non-positive marginal gain.",
            "occurrences": 1,
            "needs_revalidation": False,
            "recorded_at_utc": now_utc,
        }
        with open(os.path.join(neg_dir, f"{neg_id}.yaml"), "w", encoding="utf-8") as fh:
            fh.write(_dump_simple_yaml(neg_card) + "\n")
        written_neg.append(neg_card)

    return {
        "staging_root": abs_root,
        "negative_cards_written": len(written_neg),
        "repair_rules_written": len(written_rep),
        "negative_cards": written_neg,
        "repair_rules": written_rep,
    }


def merge_distilled_cards_into_kb_index(
    kb_index_path: str,
    distill_report: Mapping[str, Any],
) -> Tuple[int, int]:
    """Non-destructively merge distilled `negative_patterns` & `repair_rules` into `knowledge_cards/index.json`."""
    doc: Dict[str, Any] = {"schema_version": "ako-l2-kb-v1", "cards": [], "families": {}, "models": {}}
    if os.path.isfile(kb_index_path):
        with open(kb_index_path, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            doc = loaded

    existing = list(doc.get("cards") or [])
    by_id: Dict[str, Dict[str, Any]] = {str(c.get("id") or ""): dict(c) for c in existing if c.get("id")}
    added = 0
    for item in [*(distill_report.get("negative_cards") or []), *(distill_report.get("repair_rules") or [])]:
        cid = str(item.get("id") or "")
        if not cid:
            continue
        if cid in by_id:
            prev_occ = int(by_id[cid].get("occurrences") or 1)
            merged_c = {**by_id[cid], **item, "occurrences": prev_occ + 1}
            by_id[cid] = merged_c
        else:
            by_id[cid] = dict(item)
            added += 1

    doc["cards"] = list(by_id.values())
    os.makedirs(os.path.dirname(os.path.abspath(kb_index_path)), exist_ok=True)
    with open(kb_index_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, ensure_ascii=False)
    return added, len(doc["cards"])
