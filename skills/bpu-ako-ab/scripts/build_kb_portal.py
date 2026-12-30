#!/usr/bin/env python3
"""
build_kb_portal.py — Unified Interactive HTML Management Portal Generator for
the Shared AKO Knowledge Base (`ako_recipes_kb` + `knowledge_cards/`).

Generates a single-file, zero-external-dependency interactive HTML portal
(`kb_portal.html`, plus optional cache-busted `kb_portal_r<N>.html`) designed
for hosting on Horizon `hviz` (`https://hviz.aidi.hobot.cc/file/static?filePath=...`)
as well as offline local browsing.

Key capabilities:
  1. Unifies Layer 1 (Verified Deterministic Recipes: `index.json` + `<model>__<tier>.{yaml,sh}`
     + `assets/<recipe>/{compile_opts,equiv_spec,hpc_recipe,acceptance_receipt,recipe_resolved}.json`
     + `bc_patch.py`) and Layer 2 (Shared Knowledge Cards: `knowledge_cards/{index.json,models.json,provenance.json}`
     + all 114+ YAML texts + 6 structure families + 18 registered model fingerprints + 120 experiments
     + contract delivery history).
  2. Embeds all `.yaml` / `.sh` / `.py` / `.json` assets inside the standalone HTML so users never
     hit `hviz` HTTP 452 on non-HTML/JSON extensions, while also supporting same-origin live index
     freshness checks (`fetch()` against `index.json` & `knowledge_cards/index.json`).
  3. Zero-backend Management Workbench:
     - Review Queue (Promote / Keep / Deprecate / Needs-Verify + notes persisted in `localStorage`)
     - New Card YAML Drafter (candidate / negative / repair / gap) with live YAML preview & CLI command
     - Action Export (`kb_review_actions_<date>.json`) + `--apply-actions` CLI applier
     - Interactive Model Match / Route Simulator & Side-by-Side Recipe Diff
  4. Follows `dataviz` OKLab validated light/dark palettes (6-slot categorical + status tokens),
     <=24px marks, 4px rounded data-ends, 2px surface gaps, 1px hairline grids, interactive tooltips,
     and explicit light/dark toggle.
  5. JuiceFS-safe writes (`_write_text_safe`): direct overwrite under `/horizon-bucket/` to respect
     OE-bucket `READER` ACLs that forbid `rename(2)`/`unlink(2)`, atomic `os.replace()` elsewhere.

Standard library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import ako_contracts as _ac  # noqa: E402
import kb_config as _kb_config  # noqa: E402
import kb_portal_template as _tpl  # noqa: E402
from substrate.agentic_hbdk_bridge import (  # noqa: E402
    FORBIDDEN_MULTICORE_ENV_KEYS,
    FORBIDDEN_SEARCH_OPT_KEYS,
    load_agentic_hbdk_modules,
)

PORTAL_SCHEMA_VERSION = "ako-kb-portal-v2"
DEFAULT_PORTAL_FILENAME = "kb_portal.html"
PORTAL_LATEST_MANIFEST = "portal_latest.json"
PORTAL_LOADER_FILENAME = "kb_portal_latest.html"
HVIZ_STATIC_PREFIX = "https://hviz.aidi.hobot.cc/file/static?filePath="
MAX_INLINE_FILE_BYTES = 128 * 1024  # 128 KiB cap per text asset for lean HTML
_SAFE_RE_URL_TRAIL = re.compile(r"[`\"')>\]，。；、》」】].*$")


def _render_latest_loader_html(manifest_url: str, fallback_url: str) -> str:
    """Render an immutable zero-stale-cache permanent loader (`kb_portal_latest.html`).

    `hviz` caches overwritten `.html` paths server-side, while `.json` manifests update immediately.
    Because `kb_portal_latest.html` itself never needs to change, its server-side cached copy always
    fetches the uncached `portal_latest.json` and immediately redirects (`location.replace`) to the
    newest cache-busted `kb_portal_r<N>.html`.
    """
    m_json = json.dumps(manifest_url)
    f_json = json.dumps(fallback_url)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>AKO Knowledge Base Portal · 正在跳转至最新版本</title>
<style>
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0f1115; color: #eceef2; display: grid; place-items: center; min-height: 100vh; }}
  .box {{ max-width: 520px; padding: 24px 28px; border-radius: 12px; background: #191c22;
          border: 1px solid #2b313c; text-align: center; }}
  h1 {{ font-size: 16px; margin: 0 0 8px; }}
  p {{ font-size: 13px; color: #9ea6b4; margin: 0 0 14px; line-height: 1.5; }}
  a {{ color: #338ced; text-decoration: none; font-weight: 600; }}
</style>
</head>
<body>
<div class="box">
  <h1>AKO Shared Knowledge Base Portal</h1>
  <p id="msg">正在查询 OE-bucket 最新门户版本并自动跳转…</p>
  <p id="fallback" style="display:none"><a id="fbLink" href="#">点击直接打开最新 Portal ↗</a></p>
</div>
<script>
(async function() {{
  const MANIFEST_URL = {m_json};
  const FALLBACK_URL = {f_json};
  const msg = document.getElementById("msg");
  const fb = document.getElementById("fallback");
  const fbLink = document.getElementById("fbLink");
  function safeHttpUrl(u) {{
    try {{
      const parsed = new URL(String(u || ""), window.location.href);
      if (parsed.protocol === "https:" || parsed.protocol === "http:") return parsed.href;
    }} catch (_e) {{}}
    return "";
  }}
  const SAFE_FALLBACK = safeHttpUrl(FALLBACK_URL) || "#";
  try {{
    const resp = await fetch(MANIFEST_URL, {{ cache: "no-store" }});
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const doc = JSON.parse(await resp.text());
    const rawTarget = doc.hviz_revision_url || doc.hviz_portal_url || FALLBACK_URL;
    const target = safeHttpUrl(rawTarget) || SAFE_FALLBACK;
    if (target === "#") throw new Error("Unsafe redirect URL scheme");
    msg.textContent = "已定位最新版本 " + (doc.revision_filename || "") + "（" + (doc.recipes_count || "?") + " 配方 / " + (doc.cards_count || "?") + " 卡片），正在跳转…";
    fbLink.href = target;
    fb.style.display = "block";
    window.location.replace(target);
  }} catch (err) {{
    msg.textContent = "查询最新清单失败（" + String(err.message || err) + "），将使用兜底链接。";
    fbLink.href = SAFE_FALLBACK;
    fb.style.display = "block";
  }}
}})();
</script>
</body>
</html>
"""


def _now_utc_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_text(path: str, max_bytes: int = MAX_INLINE_FILE_BYTES) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    try:
        sz = os.path.getsize(path)
        with open(path, encoding="utf-8", errors="replace") as fh:
            if sz <= max_bytes:
                return fh.read()
            head = fh.read(max_bytes)
            return head + f"\n\n# ... [truncated: {sz} bytes total, showing first {max_bytes} bytes]\n"
    except OSError:
        return None


def _write_text_safe(path: str, text: str) -> None:
    """Write UTF-8 text safely on both POSIX local filesystems and JuiceFS OE-bucket.

    OE-bucket `READER` ACL allows creating/overwriting files under a user's own directory
    but denies `rename(2)`/`unlink(2)`, so write directly under `/horizon-bucket/`.
    """
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    if abs_p.startswith("/horizon-bucket/"):
        with open(abs_p, "w", encoding="utf-8") as fh:
            fh.write(text)
        return
    tmp = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, abs_p)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_url(url: str) -> Optional[str]:
    u = _SAFE_RE_URL_TRAIL.sub("", str(url or "").strip())
    if not u.startswith(("http://", "https://")):
        return None
    return u


def _make_hviz_url(oe_uri_base: str, rel_path: str) -> str:
    base = oe_uri_base.rstrip("/")
    rel = rel_path.lstrip("/")
    full_uri = f"{base}/{rel}"
    return HVIZ_STATIC_PREFIX + urllib.parse.quote(full_uri, safe=":/")


def _infer_oe_uri_base(kb_dir: str, explicit_oe_uri: Optional[str] = None) -> str:
    if explicit_oe_uri:
        return explicit_oe_uri.rstrip("/")
    abs_kb = os.path.abspath(kb_dir)
    if abs_kb.startswith("/horizon-bucket/OE-bucket/"):
        rel = abs_kb[len("/horizon-bucket/OE-bucket/"):].lstrip("/")
        return f"dmpv2://OE-bucket/{rel}"
    cfg = _kb_config.load_ako_config()
    cfg_uri = str(cfg.get("canonical_oe_uri") or "").strip()
    if cfg_uri:
        return cfg_uri.rstrip("/")
    return _kb_config.DEFAULT_OE_KB_URI


def _top_ngrams(val: Any, limit: int = 20) -> List[Any]:
    if isinstance(val, list):
        return val[:limit]
    if isinstance(val, dict):
        items = sorted(val.items(), key=lambda kv: (-float(kv[1]) if isinstance(kv[1], (int, float)) else 0.0, str(kv[0])))
        return [[str(k), v] for k, v in items[:limit]]
    return []


def _slice_list(val: Any, limit: int) -> List[Any]:
    if isinstance(val, list):
        return val[:limit]
    return []


def _load_recipe_bundle(kb_dir: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble full Layer-1 recipe view record with embedded YAML/SH/JSON/bc_patch texts."""
    model_id = str(entry.get("model_id") or "")
    tier = str(entry.get("tier") or "e0")
    stem = f"{model_id}__{tier}"
    asset_rel = str(entry.get("asset_dir") or f"assets/{stem}")
    asset_dir = _ac.safe_under(kb_dir, asset_rel)

    yaml_rel = str(entry.get("yaml_path") or f"{stem}.yaml")
    sh_rel = str(entry.get("script_path") or f"{stem}.sh")
    yaml_abs = _ac.safe_under(kb_dir, yaml_rel)
    sh_abs = _ac.safe_under(kb_dir, sh_rel)

    def _asset_file(name: str) -> str:
        return (_ac.safe_under(asset_dir, name) or "") if asset_dir else ""

    compile_opts = _read_json(_asset_file("compile_opts.json"))
    equiv_spec = _read_json(_asset_file("equiv_spec.json"))
    hpc_recipe = _read_json(_asset_file("hpc_recipe.json"))
    receipt = _read_json(_asset_file("acceptance_receipt.json"))
    resolved = _read_json(_asset_file("recipe_resolved.json"))

    files: Dict[str, str] = {}
    for label, fpath in (
        (os.path.basename(yaml_rel), yaml_abs or ""),
        (os.path.basename(sh_rel), sh_abs or ""),
        ("compile_opts.json", _asset_file("compile_opts.json")),
        ("equiv_spec.json", _asset_file("equiv_spec.json")),
        ("hpc_recipe.json", _asset_file("hpc_recipe.json")),
        ("acceptance_receipt.json", _asset_file("acceptance_receipt.json")),
        ("bc_patch.py", _asset_file("bc_patch.py")),
        ("ASSET_MANIFEST.sha256", _asset_file("ASSET_MANIFEST.sha256")),
    ):
        txt = _read_text(fpath) if fpath else None
        if txt is not None:
            files[label] = txt

    raw_sig = entry.get("signature")
    sig: Dict[str, Any] = raw_sig if isinstance(raw_sig, dict) else {}
    raw_prov = resolved.get("source_provenance")
    prov: Dict[str, Any] = raw_prov if isinstance(raw_prov, dict) else {}
    raw_contract = resolved.get("contract")
    contract: Dict[str, Any] = raw_contract if isinstance(raw_contract, dict) else {}
    raw_toolchain = resolved.get("toolchain")
    toolchain: Dict[str, Any] = raw_toolchain if isinstance(raw_toolchain, dict) else {}

    base_us = entry.get("baseline_median_us")
    final_us = entry.get("final_median_us")
    delta_us = None
    if isinstance(base_us, (int, float)) and isinstance(final_us, (int, float)):
        delta_us = round(float(final_us) - float(base_us), 2)

    lifecycle_status = str(entry.get("status") or "active").strip().lower()
    engine = str(entry.get("engine") or resolved.get("engine") or "python_hbdk4")

    return {
        "id": stem,
        "model_id": model_id,
        "tier": tier,
        "status": lifecycle_status,
        "superseded_by": str(entry.get("superseded_by") or ""),
        "quarantine_reason": str(entry.get("quarantine_reason") or ""),
        "engine": engine,
        "backend": entry.get("backend") or "qat_bc",
        "chip": entry.get("chip") or contract.get("chip") or "J6P",
        "march": entry.get("march") or contract.get("march") or "nash-p",
        "cores": contract.get("cores") or [0],
        "hbdk4_version": entry.get("hbdk4_version") or toolchain.get("hbdk4_version") or "unknown",
        "exported_at_utc": entry.get("exported_at_utc") or "",
        "acceptance_status": entry.get("acceptance_status") or "ACCEPTED",
        "mock": bool(entry.get("mock", False)),
        "baseline_median_us": base_us,
        "final_median_us": final_us,
        "delta_us": delta_us,
        "gain_pct": entry.get("gain_pct"),
        "speedup": receipt.get("speedup") or ((receipt.get("gates") or {}).get("hack") or {}).get("speedup"),
        "noise_us": ((receipt.get("gates") or {}).get("noise") or {}).get("noise_us"),
        "ddr_ratio": ((receipt.get("gates") or {}).get("hack") or {}).get("ddr_ratio"),
        "gates": receipt.get("gates") or {},
        "verdict": receipt.get("verdict") or "",
        "min_cos": (resolved.get("acceptance") or {}).get("min_cos"),
        "e0_diff_bytes": (resolved.get("acceptance") or {}).get("e0_diff_bytes"),
        "champion_label": prov.get("champion_label") or ((receipt.get("cand") or {}).get("label") or ""),
        "input_bc_sha256": entry.get("input_bc_sha256") or contract.get("input_bc_sha256") or "",
        "input_bc_default": contract.get("input_bc_default") or "",
        "ref_hbm_default": contract.get("ref_hbm_default") or "",
        "topology_sha256": entry.get("topology_sha256") or sig.get("topology_sha256") or "",
        "expected_hbm_sha256": entry.get("expected_hbm_sha256") or "",
        "toolchain_digest": entry.get("toolchain_digest") or "",
        "runtime_digest": entry.get("runtime_digest") or "",
        "git_ref": prov.get("git_ref") or "",
        "workspace_commit": prov.get("workspace_commit") or "",
        "workspace_dir": prov.get("workspace_dir") or "",
        "yaml_path": yaml_rel,
        "script_path": sh_rel,
        "asset_dir": asset_rel,
        "equiv_active_passes": entry.get("equiv_active_passes") or {},
        "hpc_region_prefixes": entry.get("hpc_region_prefixes") or [],
        "shared_nhwc_rules": entry.get("shared_nhwc_rules") or [],
        "has_bc_patch": "bc_patch.py" in files,
        "explicit_env": compile_opts.get("explicit_env") if isinstance(compile_opts.get("explicit_env"), dict) else {},
        "compile_opts": compile_opts,
        "equiv_spec": equiv_spec,
        "hpc_recipe": hpc_recipe,
        "signature": {
            "op_count": sig.get("op_count"),
            "io_signature": sig.get("io_signature") or {},
            "qnt_bits_hist": sig.get("qnt_bits_hist") or {},
            "op_3gram_top": _top_ngrams(sig.get("op_3gram_top"), 20),
            "norm_mod_prefixes": _slice_list(sig.get("norm_mod_prefixes"), 40),
            "equiv_signals": sig.get("equiv_signals") or {},
        },
        "files": files,
    }


_MULTICORE_CARD_MARKERS = (
    "multicore",
    "splitinfo",
    "dev_splitinfo_path",
    "post-scg-sync",
    "scg-internal",
    "scg_sync",
    "task-parallel-core",
    "core-placement",
)
_L2M_SEARCH_CARD_MARKERS = (
    "cand-seed-l2m-budget",
    "cand-seed-l2m-smart-budget",
    "l2m_budget_sweep",
    "search_max_l2m",
)


def _classify_v4_card_scope(card: Dict[str, Any]) -> str:
    """Classify whether a card belongs to AKO v4.0 active single-core/locked-L2M scope.

    Negative guardrail cards (`negative_patterns`) remain `active` because they prevent bad moves;
    candidate/gap/repair cards proposing multi-core splitting or L2M budget search are tagged so
    engineers see at a glance that AKO v4.0 locks baseline core count & L2M contract.
    """
    kind = str(card.get("kind") or "candidate_cards")
    if kind == "negative_patterns":
        return "active"
    cid = str(card.get("id") or "").lower()
    hkey = str(card.get("hint_key") or card.get("pattern_key") or "").lower()
    payload_txt = json.dumps(card.get("payload") or {}, ensure_ascii=False).lower()
    env_txt = json.dumps(card.get("env_values") or {}, ensure_ascii=False).lower()
    probe = " ".join([cid, hkey, payload_txt, env_txt])
    if any(m in probe for m in _MULTICORE_CARD_MARKERS):
        return "excluded_multicore"
    if any(m in probe for m in _L2M_SEARCH_CARD_MARKERS):
        return "excluded_l2m_search"
    return "active"


def _collect_compiler_capabilities() -> Dict[str, Any]:
    """Extract `agentic HBDK v0.3.1` 293-entry env visibility & 81-entry `CapabilityRegistry` when present."""
    ag = load_agentic_hbdk_modules()
    caps_mod = (ag.get("modules") or {}).get("capabilities")
    if caps_mod is None:
        return {
            "available": False,
            "agentic_hbdk_version": None,
            "summary": {
                "env_visibility_total": 0,
                "e0_bit_exact_count": 0,
                "e1_near_exact_count": 0,
                "excluded_scope_count": 0,
                "capability_entries_count": 0,
            },
            "env_entries": [],
            "capabilities": [],
        }

    vis_map: Dict[str, str] = {}
    source_commit = ""
    try:
        if hasattr(caps_mod, "load_compiler_env_visibility"):
            vis_doc = caps_mod.load_compiler_env_visibility()
            if isinstance(vis_doc, dict):
                source_commit = str(vis_doc.get("source_commit") or "")
                raw_ev = vis_doc.get("env_visibility")
                if isinstance(raw_ev, dict):
                    vis_map = {str(k): str(v) for k, v in raw_ev.items()}
    except Exception:
        pass

    bit_exact_envs = set()
    near_exact_envs = set()
    quarantined_envs = set()
    cap_dicts: List[Dict[str, Any]] = []
    env_to_cap: Dict[str, Dict[str, Any]] = {}
    try:
        if hasattr(caps_mod, "get_quarantined_env_vars"):
            quarantined_envs = {str(x) for x in (caps_mod.get_quarantined_env_vars() or ())}
        raw_caps = caps_mod.builtin_capabilities() if hasattr(caps_mod, "builtin_capabilities") else []
        for item in raw_caps:
            d = item.as_dict() if hasattr(item, "as_dict") else dict(getattr(item, "__dict__", {}))
            hk = str(d.get("hint_key") or "").lower()
            all_envs = [str(e) for e in (d.get("all_env_vars") or [])]
            is_mc = any(e in FORBIDDEN_MULTICORE_ENV_KEYS for e in all_envs) or any(
                t in hk for t in ("multicore", "splitinfo", "scg")
            )
            is_l2m = any("L2M_SIZE" in e.upper() or e in FORBIDDEN_SEARCH_OPT_KEYS for e in all_envs) or (
                "l2m" in hk and "budget" in hk
            )
            v4_status = "excluded_multicore" if is_mc else ("excluded_l2m_locked" if is_l2m else "active")
            compact_c = {
                "hint_key": str(d.get("hint_key") or ""),
                "namespace": str(d.get("namespace") or ""),
                "status": str(d.get("status") or ""),
                "numerical_tier": str(d.get("numerical_tier") or ""),
                "platforms": [str(p) for p in (d.get("platforms") or [])],
                "compiler_passes": [str(p) for p in (d.get("compiler_passes") or [])],
                "bottleneck_signals": [str(b) for b in (d.get("bottleneck_signals") or [])],
                "all_env_vars": all_envs,
                "quarantined": bool(d.get("quarantined", False)),
                "summary": str(d.get("summary") or ""),
                "v4_scope_status": v4_status,
            }
            cap_dicts.append(compact_c)
            for ev in all_envs:
                env_to_cap.setdefault(ev, compact_c)

        if hasattr(caps_mod, "derive_registry_track_a_env_sets"):
            try:
                reg = (
                    caps_mod.CapabilityRegistry.load_default()
                    if hasattr(caps_mod.CapabilityRegistry, "load_default")
                    else caps_mod.CapabilityRegistry()
                )
                sets = caps_mod.derive_registry_track_a_env_sets(reg)
            except TypeError:
                sets = caps_mod.derive_registry_track_a_env_sets()
            if isinstance(sets, tuple) and len(sets) >= 2:
                bit_exact_envs = {str(x) for x in sets[0]}
                near_exact_envs = {str(x) for x in sets[1]}
    except Exception:
        pass

    all_env_names = sorted(set(vis_map.keys()) | set(env_to_cap.keys()) | bit_exact_envs | near_exact_envs)
    env_entries: List[Dict[str, Any]] = []
    e0_cnt = 0
    e1_cnt = 0
    excl_cnt = 0
    for env_name in all_env_names:
        cap_ref = env_to_cap.get(env_name)
        is_mc = env_name in FORBIDDEN_MULTICORE_ENV_KEYS or (
            cap_ref is not None and cap_ref.get("v4_scope_status") == "excluded_multicore"
        )
        is_l2m = "L2M_SIZE" in env_name.upper() or (
            cap_ref is not None and cap_ref.get("v4_scope_status") == "excluded_l2m_locked"
        )
        if is_mc or is_l2m:
            v4_role = "excluded_scope"
            excl_cnt += 1
        elif env_name in quarantined_envs or (cap_ref and cap_ref.get("quarantined")):
            v4_role = "quarantined"
        elif env_name in bit_exact_envs:
            v4_role = "e0_bit_exact"
            e0_cnt += 1
        elif env_name in near_exact_envs:
            v4_role = "e1_near_exact"
            e1_cnt += 1
        else:
            v4_role = "internal_or_diagnostic"
        env_entries.append({
            "env": env_name,
            "visibility": vis_map.get(env_name, "unlisted"),
            "v4_role": v4_role,
            "hint_key": cap_ref["hint_key"] if cap_ref else "",
            "numerical_tier": cap_ref["numerical_tier"] if cap_ref else "",
            "compiler_passes": cap_ref["compiler_passes"] if cap_ref else [],
            "summary": cap_ref["summary"] if cap_ref else "",
        })

    return {
        "available": bool(vis_map or cap_dicts),
        "agentic_hbdk_version": ag.get("version"),
        "visibility_source_commit": source_commit,
        "summary": {
            "env_visibility_total": len(vis_map),
            "indexed_env_total": len(env_entries),
            "e0_bit_exact_count": e0_cnt,
            "e1_near_exact_count": e1_cnt,
            "excluded_scope_count": excl_cnt,
            "capability_entries_count": len(cap_dicts),
        },
        "env_entries": env_entries,
        "capabilities": cap_dicts,
    }


def _compact_card(kc_dir: str, card: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a Layer-2 knowledge card and embed its raw YAML text for offline/hviz viewing."""
    cp = str(card.get("card_path") or "")
    cp_safe = _ac.safe_under(kc_dir, cp) if cp else None
    yaml_txt = _read_text(cp_safe, max_bytes=32 * 1024) if cp_safe else None

    def _as_list(val: Any) -> List[str]:
        if isinstance(val, list):
            return [str(x) for x in val if x is not None and str(x).strip()]
        if isinstance(val, str) and val.strip():
            return [val.strip()]
        return []

    return {
        "id": str(card.get("id") or ""),
        "kind": str(card.get("kind") or "candidate_cards"),
        "origin": str(card.get("origin") or "staging_L2"),
        "title": str(card.get("title") or card.get("pattern_key") or card.get("hint_key") or card.get("id") or ""),
        "hint_key": card.get("hint_key") or card.get("pattern_key") or "",
        "scope": str(card.get("scope") or card.get("stage") or ""),
        "bottleneck_class": str(card.get("bottleneck_class") or card.get("bottleneck") or ""),
        "evidence_level": str(card.get("evidence_level") or ""),
        "promotion_status": str(card.get("promotion_status") or ""),
        "numerical_tier": str(card.get("numerical_tier") or ""),
        "families": _as_list(card.get("families")),
        "model_groups": _as_list(card.get("model_groups")),
        "tags": _as_list(card.get("tags")),
        "platforms": _as_list(card.get("platforms") or card.get("platform_scope")),
        "phases": _as_list(card.get("phases") or card.get("phase")),
        "trigger_signals": _as_list(card.get("trigger_signals")),
        "payload": card.get("payload"),
        "env_values": card.get("env_values"),
        "observed_effect": str(card.get("observed_effect") or card.get("summary") or ""),
        "root_cause": str(card.get("root_cause") or ""),
        "guard_recommendation": str(card.get("guard_recommendation") or ""),
        "effective_repair": str(card.get("effective_repair") or ""),
        "error_signature": str(card.get("error_signature") or ""),
        "recommended_when": card.get("recommended_when"),
        "avoid_when": card.get("avoid_when"),
        "guards": card.get("guards") if isinstance(card.get("guards"), list) else [],
        "guard_rule": card.get("guard_rule") if isinstance(card.get("guard_rule"), dict) else None,
        "v4_scope_status": _classify_v4_card_scope(card),
        "improvement_pct": card.get("improvement_pct"),
        "occurrences": card.get("occurrences"),
        "succeeded": card.get("succeeded"),
        "created_at": str(card.get("created_at") or card.get("updated_at") or ""),
        "source_doc": str(card.get("source_doc") or ""),
        "source_pools": _as_list(card.get("source_pools")),
        "card_path": cp,
        "yaml_sha256": str(card.get("yaml_sha256") or ""),
        "yaml_text": yaml_txt or "",
    }


def collect_portal_data(
    kb_dir: str,
    *,
    oe_uri_base: Optional[str] = None,
    portal_filename: str = DEFAULT_PORTAL_FILENAME,
) -> Dict[str, Any]:
    """Read Layer-1 Recipe KB (`index.json` + `assets/`) and Layer-2 `knowledge_cards/` into one JSON payload."""
    kb_abs = os.path.abspath(os.path.expanduser(kb_dir))
    if not os.path.isdir(kb_abs):
        raise FileNotFoundError(f"AKO KB directory not found: {kb_abs}")

    idx_path = os.path.join(kb_abs, "index.json")
    recipe_idx = _read_json(idx_path)
    recipe_idx_sha = _kb_config.sha256_file(idx_path) if os.path.isfile(idx_path) else ""

    recipes: List[Dict[str, Any]] = []
    for entry in recipe_idx.get("recipes") or []:
        if isinstance(entry, dict):
            recipes.append(_load_recipe_bundle(kb_abs, entry))
    # Sort recipes by best latency improvement (most negative gain_pct first)
    recipes.sort(key=lambda r: (float(r["gain_pct"]) if isinstance(r.get("gain_pct"), (int, float)) else 0.0, r["id"]))

    kc_dir = os.path.join(kb_abs, "knowledge_cards")
    kc_idx_path = os.path.join(kc_dir, "index.json")
    has_kc = os.path.isfile(kc_idx_path)
    kc_idx = _read_json(kc_idx_path) if has_kc else {}
    kc_idx_sha = _kb_config.sha256_file(kc_idx_path) if has_kc else ""
    kc_models_doc = _read_json(os.path.join(kc_dir, "models.json")) if has_kc else {}
    kc_prov_doc = _read_json(os.path.join(kc_dir, "provenance.json")) if has_kc else {}

    cards = [_compact_card(kc_dir, c) for c in (kc_idx.get("cards") or []) if isinstance(c, dict)]

    # Structure families + README brief excerpts
    raw_fams = kc_idx.get("families")
    families_raw: Dict[str, Any] = raw_fams if isinstance(raw_fams, dict) else {}
    families: List[Dict[str, Any]] = []
    for fkey, fval in families_raw.items():
        if not isinstance(fval, dict):
            continue
        digest_rel = str(fval.get("digest_path") or "")
        digest_safe = _ac.safe_under(kc_dir, digest_rel) if digest_rel else None
        digest_md = _read_text(digest_safe, max_bytes=24 * 1024) if digest_safe else None
        families.append({
            "key": fkey,
            "label": str(fval.get("label") or fkey),
            "description": str(fval.get("description") or ""),
            "model_groups": list(fval.get("model_groups") or []),
            "models": list(fval.get("models") or []),
            "related_families": list(fval.get("related_families") or []),
            "default_tags": list(fval.get("default_tags") or []),
            "digest_path": digest_rel,
            "digest_md": digest_md or "",
        })

    # Models registry (merge active Layer-1 recipe status onto Layer-2 registered models)
    recipe_by_model: Dict[str, List[Dict[str, Any]]] = {}
    for r in recipes:
        if r.get("status", "active") != "active":
            continue
        recipe_by_model.setdefault(r["model_id"], []).append({
            "id": r["id"],
            "tier": r["tier"],
            "status": r.get("status", "active"),
            "gain_pct": r["gain_pct"],
            "final_median_us": r["final_median_us"],
            "baseline_median_us": r["baseline_median_us"],
            "hbdk4_version": r["hbdk4_version"],
        })

    raw_mm = kc_models_doc.get("models")
    models_map: Dict[str, Any] = raw_mm if isinstance(raw_mm, dict) else {}
    raw_km = kc_idx.get("models")
    if not models_map and isinstance(raw_km, dict):
        models_map = raw_km

    models: List[Dict[str, Any]] = []
    seen_model_ids = set()
    for mid, mval in sorted(models_map.items()):
        if not isinstance(mval, dict):
            continue
        seen_model_ids.add(mid)
        sig_file = str(mval.get("signature_file") or "")
        sig_safe = _ac.safe_under(os.path.join(kc_dir, "signatures"), sig_file) if sig_file else None
        sig_doc = _read_json(sig_safe) if sig_safe else {}
        models.append({
            "model_id": mid,
            "aliases": list(mval.get("aliases") or []),
            "family": str(mval.get("family") or "generic_bpu"),
            "group": str(mval.get("group") or ""),
            "platform": str(mval.get("platform") or "J6P"),
            "march": str(mval.get("march") or "nash-p"),
            "op_count": mval.get("op_count") or sig_doc.get("op_count"),
            "bc_sha256": str(mval.get("bc_sha256") or ""),
            "topology_sha256": str(mval.get("topology_sha256") or sig_doc.get("topology_sha256") or ""),
            "bc_path": str(mval.get("bc_path") or ""),
            "notes": str(mval.get("notes") or ""),
            "experiments": list(mval.get("experiments") or []),
            "docs": [_clean_url(u) for u in (mval.get("docs") or []) if _clean_url(u)],
            "recipes": recipe_by_model.get(mid, []),
            "op_3gram_top": _top_ngrams(sig_doc.get("op_3gram_top"), 12),
            "norm_mod_prefixes": _slice_list(sig_doc.get("norm_mod_prefixes"), 15),
        })

    # Ensure any active Layer-1 recipe model absent from knowledge_cards/models.json still appears
    for r in recipes:
        if r.get("status", "active") != "active":
            continue
        mid = r["model_id"]
        if mid not in seen_model_ids:
            seen_model_ids.add(mid)
            models.append({
                "model_id": mid,
                "aliases": [mid],
                "family": "generic_bpu",
                "group": "",
                "platform": r["chip"],
                "march": r["march"],
                "op_count": (r.get("signature") or {}).get("op_count"),
                "bc_sha256": r["input_bc_sha256"],
                "topology_sha256": r["topology_sha256"],
                "bc_path": r["input_bc_default"],
                "notes": "",
                "experiments": [],
                "docs": [],
                "recipes": recipe_by_model.get(mid, []),
                "op_3gram_top": _top_ngrams((r.get("signature") or {}).get("op_3gram_top"), 12),
                "norm_mod_prefixes": _slice_list((r.get("signature") or {}).get("norm_mod_prefixes"), 15),
            })

    # Experiments
    raw_exps = kc_idx.get("experiments")
    exps_raw: Dict[str, Any] = raw_exps if isinstance(raw_exps, dict) else {}
    experiments: List[Dict[str, Any]] = []
    for eid, ev in exps_raw.items():
        if not isinstance(ev, dict):
            continue
        experiments.append({
            "id": eid,
            "path": str(ev.get("path") or ""),
            "mtime": str(ev.get("mtime") or ""),
            "group": str(ev.get("group") or ""),
            "family": str(ev.get("family") or ""),
            "has_kb_staging": bool(ev.get("has_kb_staging", False)),
            "attached": bool(ev.get("attached", False)),
        })
    experiments.sort(key=lambda x: x.get("mtime") or "", reverse=True)

    # Contracts history (clean URLs)
    contracts_raw = ((kc_idx.get("history") or {}).get("contracts") or {}) if isinstance(kc_idx.get("history"), dict) else {}
    contract_sections: List[Dict[str, Any]] = []
    for sec in contracts_raw.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        cleaned_urls = []
        for u in sec.get("urls") or []:
            cu = _clean_url(u)
            if cu and cu not in cleaned_urls:
                cleaned_urls.append(cu)
        contract_sections.append({
            "heading": str(sec.get("heading") or "").lstrip("# ").strip(),
            "line": sec.get("line"),
            "group": str(sec.get("group") or ""),
            "family": str(sec.get("family") or ""),
            "chars": sec.get("chars") or 0,
            "urls": cleaned_urls,
        })

    # Provenance pools
    card_pools = kc_prov_doc.get("card_pools") if isinstance(kc_prov_doc.get("card_pools"), list) else []
    if not card_pools and isinstance((kc_idx.get("provenance") or {}).get("card_pools"), list):
        card_pools = kc_idx["provenance"]["card_pools"]

    active_recipes = [r for r in recipes if r.get("status", "active") == "active"]
    compiler_caps = _collect_compiler_capabilities()

    oe_base = _infer_oe_uri_base(kb_abs, oe_uri_base)
    meta = {
        "schema_version": PORTAL_SCHEMA_VERSION,
        "ako_version": "4.0",
        "scope_policy": {
            "multicore_schemes": "excluded (single/baseline core count locked)",
            "l2m_compile_params": "locked_to_baseline_contract (removed from search space)",
        },
        "built_at_utc": _now_utc_iso(),
        "kb_dir": kb_abs,
        "oe_uri_base": oe_base,
        "hviz_portal_url": _make_hviz_url(oe_base, portal_filename),
        "hviz_latest_url": _make_hviz_url(oe_base, PORTAL_LOADER_FILENAME),
        "hviz_latest_manifest_url": _make_hviz_url(oe_base, PORTAL_LATEST_MANIFEST),
        "hviz_recipe_index_url": _make_hviz_url(oe_base, "index.json"),
        "hviz_cards_index_url": _make_hviz_url(oe_base, "knowledge_cards/index.json") if has_kc else None,
        "hviz_legacy_cards_html_url": _make_hviz_url(oe_base, "knowledge_cards/INDEX.html") if has_kc else None,
        "recipe_index_exported_at": str(recipe_idx.get("exported_at_utc") or ""),
        "recipe_index_sha256": recipe_idx_sha,
        "cards_index_generated_at": str(kc_idx.get("generated_at_utc") or ""),
        "cards_index_sha256": kc_idx_sha,
        "has_knowledge_cards": has_kc,
        "active_recipes_count": len(active_recipes),
        "inactive_recipes_count": len(recipes) - len(active_recipes),
        "tiers_summary": {
            "e0": sum(1 for r in active_recipes if r["tier"] in ("e0", "e0_pfir")),
            "e1": sum(1 for r in active_recipes if r["tier"] == "e1"),
        },
        "counts": kc_idx.get("counts") or {},
        "endpoints": [
            {"name": "OE-bucket (Canonical)", "path": _kb_config.DEFAULT_OE_KB_DIR, "mode": "JuiceFS RW (Single Source of Truth)"},
            {"name": "Local Mac (Control)", "path": "~/.ako/recipes_kb", "mode": "SSH Tar Mirror (ako kb sync)"},
            {"name": "rtx5090 host", "path": "~/.ako/recipes_kb -> OE-bucket", "mode": "Direct JuiceFS RW + Container Mirror"},
            {"name": "lq-gpu-dev-5090 container", "path": "/workspace/ako_recipes_kb", "mode": "Local Bind Mirror (ako kb sync)"},
            {"name": "dev5090-034", "path": "~/.ako/recipes_kb -> OE-bucket", "mode": "Direct JuiceFS RW"},
            {"name": "bd4090", "path": "~/.ako/recipes_kb", "mode": "Mac-Relayed Clean Mirror (exclude .bc/.hbm/_r*.html)"},
        ],
    }

    return {
        "meta": meta,
        "recipes": recipes,
        "cards": cards,
        "compiler_capabilities": compiler_caps,
        "families": families,
        "models": models,
        "experiments": experiments,
        "contracts": {
            "source_path": str(contracts_raw.get("path") or ""),
            "sections": contract_sections,
        },
        "provenance": {
            "generated_at_utc": str(kc_prov_doc.get("generated_at_utc") or ""),
            "seed_root": str(kc_prov_doc.get("seed_root") or ""),
            "card_pools": card_pools,
        },
    }


def _safe_json_for_script_tag(payload: Dict[str, Any]) -> str:
    """Serialize JSON safely for inline `<script>` embedding (prevents `</script>` & U+2028/U+2029 breaks)."""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


def _next_revision_filename(out_dir: str, stem: str = "kb_portal") -> Tuple[int, str]:
    """Find next revision integer N for `<stem>_r<N>.html` without deleting older revisions."""
    pat = re.compile(rf"^{re.escape(stem)}_r(\d+)\.html$")
    max_n = 0
    if os.path.isdir(out_dir):
        for fn in os.listdir(out_dir):
            m = pat.match(fn)
            if m:
                max_n = max(max_n, int(m.group(1)))
    nxt = max_n + 1
    return nxt, f"{stem}_r{nxt}.html"


def _verify_hviz_http_200(url: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return {"url": url, "http_status": resp.status, "ok": resp.status == 200}
    except Exception as exc:
        return {"url": url, "http_status": None, "ok": False, "error": str(exc)}


def apply_review_actions(kb_dir: str, actions_path: str) -> Dict[str, Any]:
    """Apply exported Portal Management Workbench actions (`kb_review_actions_*.json`).

    Supports:
      - `reviews`: persists an auditable review ledger at `knowledge_cards/review_ledger.json`
        (or `kb_review_ledger.json` when `knowledge_cards/` does not exist).
      - `draft_cards`: writes newly drafted YAML cards into `knowledge_cards/<kind>/<id>.yaml`
        so the next `sync_knowledge_cards.py` run indexes them cleanly.
    """
    kb_abs = os.path.abspath(os.path.expanduser(kb_dir))
    doc = _read_json(actions_path)
    if not doc:
        raise ValueError(f"Invalid or empty actions JSON: {actions_path}")

    kc_dir = os.path.join(kb_abs, "knowledge_cards")
    ledger_dir = kc_dir if os.path.isdir(kc_dir) else kb_abs
    ledger_path = os.path.join(ledger_dir, "review_ledger.json")
    prev_ledger = _read_json(ledger_path) if os.path.isfile(ledger_path) else {"schema_version": "ako-kb-review-ledger-v1", "items": {}, "history": []}

    raw_reviews = doc.get("reviews")
    reviews: Dict[str, Any] = raw_reviews if isinstance(raw_reviews, dict) else {}
    applied_reviews = 0
    ts = _now_utc_iso()
    raw_items = prev_ledger.get("items")
    items: Dict[str, Any] = raw_items if isinstance(raw_items, dict) else {}
    raw_history = prev_ledger.get("history")
    history: List[Any] = raw_history if isinstance(raw_history, list) else []

    for target_id, rv in reviews.items():
        if not isinstance(rv, dict):
            continue
        status = str(rv.get("status") or "").strip()
        note = str(rv.get("note") or "").strip()
        if not status and not note:
            continue
        entry = {
            "target_id": str(target_id),
            "status": status,
            "note": note,
            "updated_at_utc": str(rv.get("updated_at") or ts),
            "applied_at_utc": ts,
        }
        items[str(target_id)] = entry
        history.append(entry)
        applied_reviews += 1

    prev_ledger["items"] = items
    prev_ledger["history"] = history[-500:]
    prev_ledger["updated_at_utc"] = ts
    _write_text_safe(ledger_path, json.dumps(prev_ledger, indent=2, ensure_ascii=False) + "\n")

    valid_kinds = {"candidate_cards", "negative_patterns", "repair_rules", "interface_gaps"}
    written_cards: List[str] = []
    for draft in doc.get("draft_cards") or []:
        if not isinstance(draft, dict):
            continue
        kind = str(draft.get("kind") or "").strip()
        cid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(draft.get("id") or "").strip())
        yaml_txt = str(draft.get("yaml_text") or "").strip()
        if kind not in valid_kinds or not cid or not yaml_txt:
            continue
        target_dir = os.path.join(kc_dir, kind)
        os.makedirs(target_dir, exist_ok=True)
        out_yaml = os.path.join(target_dir, f"{cid}.yaml")
        _write_text_safe(out_yaml, yaml_txt + "\n")
        written_cards.append(out_yaml)

    return {
        "ledger_path": ledger_path,
        "applied_reviews": applied_reviews,
        "written_cards": written_cards,
    }


def build_kb_portal(
    kb_dir: Optional[str] = None,
    *,
    out_html: Optional[str] = None,
    oe_uri_base: Optional[str] = None,
    bump_rev: bool = True,
    verify_hviz: bool = False,
    sync_mirror: bool = True,
) -> Dict[str, Any]:
    """Build standalone `kb_portal.html` + cache-busted `_r<N>.html` + uncached redirector `kb_portal_latest.html`."""
    resolved_kb, kb_src = _kb_config.resolve_kb_path(kb_dir, require_exists=True)
    if os.path.isfile(resolved_kb):
        resolved_kb = os.path.dirname(resolved_kb)

    primary_out = os.path.abspath(os.path.expanduser(out_html)) if out_html else os.path.join(resolved_kb, DEFAULT_PORTAL_FILENAME)
    primary_fn = os.path.basename(primary_out)
    out_dir = os.path.dirname(primary_out)

    # Load any persisted review ledger so previously applied statuses show up immediately
    kc_ledger = _read_json(os.path.join(resolved_kb, "knowledge_cards", "review_ledger.json"))
    root_ledger = _read_json(os.path.join(resolved_kb, "review_ledger.json"))
    ledger_items = (kc_ledger.get("items") or root_ledger.get("items") or {}) if isinstance(kc_ledger, dict) else {}

    data = collect_portal_data(resolved_kb, oe_uri_base=oe_uri_base, portal_filename=primary_fn)
    data["review_ledger"] = ledger_items

    rev_out: Optional[str] = None
    rev_url: Optional[str] = None
    rev_fn: Optional[str] = None
    if bump_rev:
        stem = os.path.splitext(primary_fn)[0]
        _, rev_fn = _next_revision_filename(out_dir, stem=stem)
        rev_out = os.path.join(out_dir, rev_fn)
        rev_url = _make_hviz_url(data["meta"]["oe_uri_base"], rev_fn)
        data["meta"]["hviz_revision_url"] = rev_url
        data["meta"]["revision_filename"] = rev_fn

    json_blob = _safe_json_for_script_tag(data)
    html_text = _tpl.render_portal_html(json_blob=json_blob, title="AKO Shared Knowledge Base Portal")
    html_sha = _sha256_text(html_text)

    _write_text_safe(primary_out, html_text)
    if rev_out:
        _write_text_safe(rev_out, html_text)

    # Write uncached JSON pointer + immutable permanent loader `kb_portal_latest.html`
    latest_manifest_path = os.path.join(out_dir, PORTAL_LATEST_MANIFEST)
    latest_loader_path = os.path.join(out_dir, PORTAL_LOADER_FILENAME)
    manifest_payload = {
        "schema_version": "ako-kb-portal-latest-v1",
        "updated_at_utc": data["meta"]["built_at_utc"],
        "revision_filename": rev_fn or primary_fn,
        "hviz_revision_url": rev_url or data["meta"]["hviz_portal_url"],
        "hviz_portal_url": data["meta"]["hviz_portal_url"],
        "hviz_latest_url": data["meta"]["hviz_latest_url"],
        "sha256": html_sha,
        "recipes_count": len(data["recipes"]),
        "active_recipes_count": data["meta"]["active_recipes_count"],
        "inactive_recipes_count": data["meta"]["inactive_recipes_count"],
        "tiers_summary": data["meta"]["tiers_summary"],
        "cards_count": len(data["cards"]),
        "compiler_envs_count": ((data.get("compiler_capabilities") or {}).get("summary") or {}).get("env_visibility_total", 0),
        "models_count": len(data["models"]),
    }
    _write_text_safe(latest_manifest_path, json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n")
    loader_html = _render_latest_loader_html(
        manifest_url=data["meta"]["hviz_latest_manifest_url"],
        fallback_url=rev_url or data["meta"]["hviz_portal_url"],
    )
    if not os.path.isfile(latest_loader_path):
        _write_text_safe(latest_loader_path, loader_html)

    # Keep container mirror fresh when running directly on OE-bucket host
    mirror_synced = None
    if sync_mirror and os.path.abspath(out_dir) == os.path.abspath(resolved_kb):
        cfg = _kb_config.load_ako_config()
        mirror_dir = str(cfg.get("container_mirror_kb") or "").strip()
        if mirror_dir:
            m_abs = os.path.abspath(os.path.expanduser(mirror_dir))
            if m_abs != os.path.abspath(resolved_kb) and os.path.isdir(m_abs):
                try:
                    _write_text_safe(os.path.join(m_abs, primary_fn), html_text)
                    if rev_out:
                        _write_text_safe(os.path.join(m_abs, os.path.basename(rev_out)), html_text)
                    _write_text_safe(
                        os.path.join(m_abs, PORTAL_LATEST_MANIFEST),
                        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
                    )
                    if not os.path.isfile(os.path.join(m_abs, PORTAL_LOADER_FILENAME)):
                        _write_text_safe(os.path.join(m_abs, PORTAL_LOADER_FILENAME), loader_html)
                    mirror_synced = m_abs
                except OSError:
                    pass

    hviz_checks: List[Dict[str, Any]] = []
    if verify_hviz:
        hviz_checks.append(_verify_hviz_http_200(data["meta"]["hviz_latest_url"]))
        hviz_checks.append(_verify_hviz_http_200(data["meta"]["hviz_latest_manifest_url"]))
        if rev_url:
            hviz_checks.append(_verify_hviz_http_200(rev_url))

    return {
        "kb_dir": resolved_kb,
        "kb_source": kb_src,
        "out_html": primary_out,
        "revision_html": rev_out,
        "latest_loader_html": latest_loader_path,
        "latest_manifest_json": latest_manifest_path,
        "bytes": len(html_text.encode("utf-8")),
        "sha256": html_sha,
        "recipes_count": len(data["recipes"]),
        "cards_count": len(data["cards"]),
        "families_count": len(data["families"]),
        "models_count": len(data["models"]),
        "experiments_count": len(data["experiments"]),
        "hviz_latest_url": data["meta"]["hviz_latest_url"],
        "hviz_portal_url": data["meta"]["hviz_portal_url"],
        "hviz_revision_url": rev_url,
        "mirror_synced": mirror_synced,
        "hviz_checks": hviz_checks,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate single-file interactive hviz HTML Management Portal for the AKO Shared Knowledge Base."
    )
    ap.add_argument("--kb", default=None, help="KB directory (default: auto-resolved global KB via kb_config.py)")
    ap.add_argument("--out", default=None, help="Output HTML path (default: <kb>/kb_portal.html)")
    ap.add_argument("--oe-uri", default=None, help="Explicit dmpv2://OE-bucket/... base URI for hviz links")
    ap.add_argument("--bump-rev", action="store_true", default=True, help="Write cache-busted kb_portal_r<N>.html + portal_latest.json (default: enabled)")
    ap.add_argument("--no-bump-rev", dest="bump_rev", action="store_false", help="Skip writing kb_portal_r<N>.html")
    ap.add_argument("--verify-hviz", action="store_true", default=False, help="Run HTTP HEAD verification against hviz URL")
    ap.add_argument("--apply-actions", default=None, help="Optional exported kb_review_actions_*.json to apply before rebuilding")
    ap.add_argument("--no-mirror", action="store_true", default=False, help="Skip updating configured container mirror")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    apply_res = None
    if args.apply_actions:
        kb_path, _ = _kb_config.resolve_kb_path(args.kb, require_exists=True)
        if os.path.isfile(kb_path):
            kb_path = os.path.dirname(kb_path)
        apply_res = apply_review_actions(kb_path, args.apply_actions)

    rep = build_kb_portal(
        kb_dir=args.kb,
        out_html=args.out,
        oe_uri_base=args.oe_uri,
        bump_rev=bool(args.bump_rev),
        verify_hviz=bool(args.verify_hviz),
        sync_mirror=not bool(args.no_mirror),
    )
    if apply_res is not None:
        rep["applied_actions"] = apply_res
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.verify_hviz and any(not c.get("ok") for c in rep.get("hviz_checks", [])):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
