#!/usr/bin/env python3
"""Unified semantic segment (phase) classifier shared across L1 and L2 pipelines.

Supports three classification modes in priority order:
  1. JSON substring rules (`--seg-rules rules.json`): `[{"name": "...", "match": [...]}]`
  2. Python `phase_rules.py` preset (`--phase-rules` + `--kind`, e.g. Qwen/MoE decode/prefill)
  3. Zero-config automatic `Mod` prefix clustering from `#hbdk.debug_info`
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
from collections import Counter
from typing import Callable, Dict, Iterable, List, Optional, Tuple

MOD_RE = re.compile(r'"Mod"\s*:\s*"([^"]*)"')
OP_RE = re.compile(r'"OP"\s*:\s*"([^"]*)"')
HOP_RE = re.compile(r"unamed_([A-Za-z0-9]+)\.([A-Za-z0-9_]+?)_id_\d+")
CODE_RE = re.compile(r"File '[^']*/([A-Za-z0-9_]+\.py)', line (\d+), in ([A-Za-z0-9_]+)")

IO_SEGMENT = "IO / input-output"


def parse_source_loc(src: str) -> Dict[str, str]:
    """Extract (op, mod, hop, code) from a `source_layer_names` or `.horizon.debug_info` string."""
    raw = src or ""
    m_mod = MOD_RE.search(raw)
    m_op = OP_RE.search(raw)
    mod = m_mod.group(1) if m_mod else ""
    if mod.startswith("layer."):
        mod = mod[6:]
    op = m_op.group(1) if m_op else ""
    h = HOP_RE.search(raw)
    hop = f"{h.group(1)}.{h.group(2)}" if h else ""
    c = CODE_RE.search(raw)
    code = f"{c.group(1)}:{c.group(2)}:{c.group(3)}" if c else ""
    return {"op": op, "mod": mod, "hop": hop, "code": code, "raw": raw}


def load_phase_rules_module(rules_py_path: str):
    abs_path = os.path.abspath(rules_py_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"phase_rules.py not found: {abs_path}")
    spec = importlib.util.spec_from_file_location("phase_rules_loaded", abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {abs_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dedup_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_json_rules_classifier(rules_path: str) -> Tuple[Callable[[str], str], List[str]]:
    with open(rules_path, encoding="utf-8") as fh:
        rules = json.load(fh)
    if not isinstance(rules, list):
        raise ValueError(f"Expected JSON array of {{'name', 'match'}} in {rules_path}")

    seg_order = _dedup_preserve_order([IO_SEGMENT] + [str(r["name"]) for r in rules] + ["other"])
    compiled_rules = [
        (str(r["name"]), [str(tok).lower() for tok in r.get("match", [])])
        for r in rules
    ]

    def classify_fn(layer_str: str) -> str:
        if not layer_str or layer_str.startswith("model_input_") or layer_str.startswith("model_output_"):
            return IO_SEGMENT
        lowered = layer_str.lower()
        for name, tokens in compiled_rules:
            if any(tok in lowered for tok in tokens):
                return name
        return "other"

    return classify_fn, seg_order


def build_phase_rules_classifier(
    phase_rules_path: str, kind: str
) -> Tuple[Callable[[str], str], List[str]]:
    ph_mod = load_phase_rules_module(phase_rules_path)
    if kind not in ph_mod.RULES:
        raise ValueError(f"Unknown phase_rules kind {kind!r}; available: {sorted(ph_mod.RULES)}")
    base_order = list(ph_mod.order(kind))

    def classify_fn(layer_str: str) -> str:
        if layer_str.startswith("model_input_") or layer_str.startswith("model_output_"):
            return IO_SEGMENT
        row_dict = parse_source_loc(layer_str)
        return str(ph_mod.classify(kind, row_dict))

    return classify_fn, _dedup_preserve_order([IO_SEGMENT] + base_order)


def build_auto_mod_classifier(
    layer_names: Iterable[str], max_auto_segs: int = 14
) -> Tuple[Callable[[str], str], List[str]]:
    names = [s for s in layer_names if s]
    if not names:
        return (lambda _s: "all (no debug_info)"), ["all (no debug_info)"]

    def raw_mod_tokens(s: str) -> Optional[List[str]]:
        if s.startswith("model_input_") or s.startswith("model_output_"):
            return None
        m = MOD_RE.search(s)
        if not m or not m.group(1):
            return []
        mod = m.group(1)
        if mod.startswith("layer."):
            mod = mod[6:]
        return [p for p in mod.split(".") if p and not p.isdigit()]

    token_lists = [t for t in (raw_mod_tokens(s) for s in names) if t is not None and len(t) > 0]

    # Identify wrapper prefixes whose children have sub-modules and account for >= 22% of ops
    # (e.g. `bev_stage2_e2e_planning_head.head.all_tokens_encoder` AND `task_bev_encoder.bev_encoder.dynamic`)
    wrapper_prefixes: List[Tuple[str, ...]] = []
    if token_lists:
        n_mod = len(token_lists)
        d1_counts = Counter(t[0] for t in token_lists if len(t) >= 2)
        for tok0, cnt0 in d1_counts.items():
            if cnt0 / n_mod < 0.22:
                continue
            d2_counts = Counter(t[1] for t in token_lists if len(t) >= 3 and t[0] == tok0)
            if d2_counts:
                tok1, cnt1 = d2_counts.most_common(1)[0]
                if cnt1 / cnt0 >= 0.72:
                    wrapper_prefixes.append((tok0, tok1))
                    continue
            # Single-token universal wrapper (e.g. `model.layers` or `backbone`)
            if cnt0 / n_mod >= 0.65:
                wrapper_prefixes.append((tok0,))
        # Match longer prefixes first
        wrapper_prefixes.sort(key=len, reverse=True)

    def norm_key(s: str) -> str:
        if not s or s.startswith("model_input_") or s.startswith("model_output_"):
            return IO_SEGMENT
        m = MOD_RE.search(s)
        if m and m.group(1):
            mod = m.group(1)
            if mod.startswith("layer."):
                mod = mod[6:]
            parts = [p for p in mod.split(".") if p and not p.isdigit()]
            trimmed = parts
            for wp in wrapper_prefixes:
                wlen = len(wp)
                if len(parts) > wlen and tuple(parts[:wlen]) == wp:
                    trimmed = parts[wlen:]
                    break
            if trimmed:
                return " / ".join(trimmed[:2])
        m_op = OP_RE.search(s)
        if m_op and m_op.group(1):
            return m_op.group(1).split(".")[-1]
        base = re.sub(r"_id_\d+$", "", s.split(":")[0].strip())
        return base or "other"

    counts = Counter(norm_key(s) for s in names)
    has_io = counts.pop(IO_SEGMENT, 0) > 0
    top_keys = [k for k, _ in counts.most_common(max_auto_segs) if k != "other"]
    allowed = set(top_keys)

    first_seen_order: List[str] = []
    if has_io:
        first_seen_order.append(IO_SEGMENT)
    has_other = False
    for s in names:
        k = norm_key(s)
        if k == IO_SEGMENT:
            continue
        if k in allowed:
            if k not in first_seen_order:
                first_seen_order.append(k)
        else:
            has_other = True
    if has_other or "other" not in first_seen_order:
        first_seen_order.append("other")

    def classify_fn(s: str) -> str:
        k = norm_key(s)
        if k == IO_SEGMENT:
            return IO_SEGMENT
        return k if k in allowed else "other"

    return classify_fn, _dedup_preserve_order(first_seen_order)


def build_layer_classifier(
    rules_path: Optional[str] = None,
    layer_names: Iterable[str] = (),
    phase_rules_py: Optional[str] = None,
    kind: Optional[str] = None,
    max_auto_segs: int = 14,
) -> Tuple[Callable[[str], str], List[str]]:
    """Build a unified `(classify_fn, seg_order)` pair."""
    if rules_path:
        return build_json_rules_classifier(rules_path)
    if phase_rules_py and kind and kind != "auto":
        return build_phase_rules_classifier(phase_rules_py, kind)
    return build_auto_mod_classifier(layer_names, max_auto_segs=max_auto_segs)
