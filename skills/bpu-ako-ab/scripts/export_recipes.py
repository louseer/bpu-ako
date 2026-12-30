#!/usr/bin/env python3
"""Zero-Agent Deterministic Recipe Exporter for `bpu-ako-ab` (`export-recipes`).

Exports accepted E0 (`ako-e0-sealed` / trunk) and optional E1 (`ako/e1-opt` branch/worktree)
AKO optimization winners into a completely self-contained, zero-Agent, zero-Skill-directory
reproduction package:

  <out_dir>/
  ├── index.json
  ├── <model>__e0.yaml
  ├── <model>__e0.sh             (chmod 0755; scrubs host env + verifies toolchain & SHA-256)
  ├── <model>__e1.yaml           (optional, when E1 branch passed E1 gate)
  ├── <model>__e1.sh
  └── assets/
      ├── _shared_runtime/       (frozen pure-Python equiv+hpc+repro runtime + RUNTIME_MANIFEST.sha256)
      └── <model>__<tier>/       (recipe_resolved.json, ASSET_MANIFEST.sha256, configs, patches, optional sidecars)

Standard library only (Python 3.10+).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
POST_FOLD_DIR = os.path.join(SCRIPT_DIR, "post_fold")
for _p in (SCRIPT_DIR, POST_FOLD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_gates as cg  # noqa: E402
import compiler_presets as _cp  # noqa: E402
import kb_config as _kb_config  # noqa: E402
import pfir_ir_utils as pfir_u  # noqa: E402
import toolchain_probe as tp  # noqa: E402
import topology_fingerprint as tfp  # noqa: E402

SCHEMA_VERSION = "ako-recipe-v1"
INDEX_SCHEMA_VERSION = "ako-recipe-index-v1"

EQUIV_RUNTIME_FILES = (
    "run_qat_bc_equiv.py",
    "equiv_passes_cse_redund.py",
    "equiv_passes_fusion.py",
)
EQUIV_OPTIONAL_RUNTIME_FILES = (
    "equiv_passes_bev_patterns.py",
    "equiv_passes_mac_shaping.py",
)
HPC_RUNTIME_FILES = (
    "apply_full_recipe.py",
    "qat_bc_hpc_editor.py",
    "qat_bc_graph_passes.py",
)
PFIR_RUNTIME_FILES = (
    "post_fold_driver.py",
    "pfir_ir_utils.py",
    "pfir_passes.py",
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return slug.strip("._") or "model"


def _read_json(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _git_output(ws: str, args: Sequence[str]) -> Optional[str]:
    p = subprocess.run(
        ["git", *args],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        return None
    return p.stdout.strip()


def _git_show_text(ws: str, git_ref: str, rel_path: str) -> Optional[str]:
    p = subprocess.run(
        ["git", "show", f"{git_ref}:{rel_path}"],
        cwd=ws,
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode != 0:
        return None
    return p.stdout


def _git_ref_exists(ws: str, ref: str) -> bool:
    return _git_output(ws, ["rev-parse", "--verify", "--quiet", ref]) is not None


def _resolve_latest_e0_sealed_tag(ws: str) -> Optional[str]:
    """Resolve the newest E0 sealed tag in `ws` (handles multi-round tags like
    `ako-e0-sealed`, `ako-e0-r2-sealed`, `ako-e0-sealed-r2`, `ako-e0-r3-sealed`).

    Prefers highest round number `rN` (with `ako-e0-sealed` treated as round 1),
    breaking ties by committer timestamp descending.
    """
    out = _git_output(
        ws,
        ["for-each-ref", "--format=%(refname:short)\t%(creatordate:unix)", "refs/tags/ako-e0-*"],
    )
    if not out:
        return "ako-e0-sealed" if _git_ref_exists(ws, "ako-e0-sealed") else None

    cands: List[Tuple[int, int, str]] = []
    for line in out.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        tag = parts[0]
        if "sealed" not in tag:
            continue
        ts = int(parts[1]) if (len(parts) > 1 and parts[1].isdigit()) else 0
        m = re.search(r"(?:^|[-_])r(\d+)(?:[-_]|$)", tag, flags=re.IGNORECASE)
        rnd = int(m.group(1)) if m else 1
        cands.append((rnd, ts, tag))
    if not cands:
        return "ako-e0-sealed" if _git_ref_exists(ws, "ako-e0-sealed") else None
    cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return cands[0][2]


def _parse_build_path_from_result(result_txt: str) -> Optional[str]:
    with open(result_txt, encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    m = re.search(r"\bbuild=(\S+)", first)
    if not m or m.group(1) == "none":
        return None
    return m.group(1)


def _write_sha_manifest(root_dir: str, manifest_filename: str, exclude_names: Sequence[str] = ()) -> str:
    """Write deterministic `<sha256>  <rel_path>` manifest and return combined tree digest."""
    excl = set(exclude_names) | {manifest_filename}
    lines: List[str] = []
    tree_h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fn in sorted(filenames):
            if fn.endswith(".pyc") or fn == ".DS_Store":
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root_dir).replace(os.sep, "/")
            if rel in excl or fn in excl:
                continue
            dig = sha256_file(full)
            lines.append(f"{dig}  {rel}")
            tree_h.update(f"{rel}\0{dig}\n".encode("utf-8"))
    manifest_path = os.path.join(root_dir, manifest_filename)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    return f"sha256:{tree_h.hexdigest()}"


def _to_yaml(obj: Any, indent: int = 0) -> str:
    """Zero-dependency deterministic YAML serializer (valid YAML 1.2 + readable block style)."""
    pad = " " * indent
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return json.dumps(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, list):
        if not obj:
            return "[]"
        if all(isinstance(x, (str, int, float, bool, type(None))) for x in obj) and len(obj) <= 6:
            return "[" + ", ".join(_to_yaml(x, 0) for x in obj) + "]"
        lines = []
        for item in obj:
            if isinstance(item, dict) and item:
                sub = _to_yaml(item, indent + 2).splitlines()
                lines.append(f"{pad}- {sub[0].lstrip()}")
                lines.extend(sub[1:])
            else:
                lines.append(f"{pad}- {_to_yaml(item, indent + 2)}")
        return "\n".join(lines)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines = []
        for k, v in obj.items():
            key_str = str(k) if re.match(r"^[A-Za-z0-9_.-]+$", str(k)) else json.dumps(str(k), ensure_ascii=False)
            if isinstance(v, dict) and v:
                lines.append(f"{pad}{key_str}:")
                lines.append(_to_yaml(v, indent + 2))
            elif isinstance(v, list) and v and not (
                all(isinstance(x, (str, int, float, bool, type(None))) for x in v) and len(v) <= 6
            ):
                lines.append(f"{pad}{key_str}:")
                lines.append(_to_yaml(v, indent + 2))
            else:
                lines.append(f"{pad}{key_str}: {_to_yaml(v, indent + 2)}")
        return "\n".join(lines)
    return json.dumps(str(obj), ensure_ascii=False)


def _stage_shared_runtime(
    out_dir: str,
    equiv_skill_dir: Optional[str],
    hpc_skill_dir: Optional[str],
    backend: str,
) -> str:
    """Freeze minimal pure-Python execution runtime into `<out_dir>/assets/_shared_runtime/`."""
    rt_root = os.path.join(out_dir, "assets", "_shared_runtime")
    os.makedirs(rt_root, exist_ok=True)

    for core_name in ("toolchain_probe.py", "topology_fingerprint.py", "repro_runner.py"):
        src = os.path.join(SCRIPT_DIR, core_name)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing core runtime script: {src}")
        shutil.copy2(src, os.path.join(rt_root, core_name))

    if backend == "qat_bc":
        eq_dir = os.path.expanduser(equiv_skill_dir or "~/.claude/skills/bpu-qat-bc-equiv-opt")
        hpc_dir = os.path.expanduser(hpc_skill_dir or "~/.claude/skills/bpu-qat-bc-hpc-opt")
        eq_dst = os.path.join(rt_root, "equiv")
        hpc_dst = os.path.join(rt_root, "hpc")
        os.makedirs(eq_dst, exist_ok=True)
        os.makedirs(hpc_dst, exist_ok=True)

        for fn in EQUIV_RUNTIME_FILES:
            src = os.path.join(eq_dir, "scripts", fn)
            if not os.path.isfile(src):
                raise FileNotFoundError(f"Missing bpu-qat-bc-equiv-opt script: {src}")
            shutil.copy2(src, os.path.join(eq_dst, fn))
        for fn in EQUIV_OPTIONAL_RUNTIME_FILES:
            src = os.path.join(eq_dir, "scripts", fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(eq_dst, fn))

        for fn in HPC_RUNTIME_FILES:
            src = os.path.join(hpc_dir, "scripts", fn)
            if not os.path.isfile(src):
                raise FileNotFoundError(f"Missing bpu-qat-bc-hpc-opt script: {src}")
            shutil.copy2(src, os.path.join(hpc_dst, fn))

        pfir_dst = os.path.join(rt_root, "pfir")
        os.makedirs(pfir_dst, exist_ok=True)
        for fn in PFIR_RUNTIME_FILES:
            src = os.path.join(POST_FOLD_DIR, fn)
            if not os.path.isfile(src):
                raise FileNotFoundError(f"Missing post_fold runtime script: {src}")
            shutil.copy2(src, os.path.join(pfir_dst, fn))

    return _write_sha_manifest(rt_root, "RUNTIME_MANIFEST.sha256")


def _extract_recipe_hints(
    equiv_spec: Dict[str, Any],
    hpc_recipe: Dict[str, Any],
) -> Tuple[List[str], List[str], Dict[str, bool]]:
    """Extract compact applicability hints stored in `index.json` for 4-tier KB matching."""
    hpc_region_prefixes: List[str] = []
    for reg in (hpc_recipe.get("regions") or []):
        if isinstance(reg.get("mod_prefixes"), list):
            for p in reg["mod_prefixes"]:
                ps = str(p).strip()
                if ps and ps not in hpc_region_prefixes:
                    hpc_region_prefixes.append(ps)
        for pk in ("prefix", "mod_prefix"):
            pv = reg.get(pk)
            if isinstance(pv, str) and pv.strip() and pv.strip() not in hpc_region_prefixes:
                hpc_region_prefixes.append(pv.strip())

    shared_nhwc_rules: List[str] = []
    for rule in (hpc_recipe.get("shared_nhwc_producers") or []):
        if isinstance(rule, str) and rule.strip():
            if rule.strip() not in shared_nhwc_rules:
                shared_nhwc_rules.append(rule.strip())
        elif isinstance(rule, dict):
            for rk in ("mod_prefix", "prefix", "producer_mod", "mod_contains", "mod", "name"):
                rv = rule.get(rk)
                if isinstance(rv, str) and rv.strip():
                    if rv.strip() not in shared_nhwc_rules:
                        shared_nhwc_rules.append(rv.strip())
                    break

    equiv_active_passes = {
        k: bool(equiv_spec.get(k))
        for k in (
            "enable_bc_patch",
            "enable_redundancy_elim",
            "enable_cse",
            "enable_sibling_fusion",
            "enable_homog_separable_1d",
            "enable_f16_sat_clip_bypass",
            "enable_layernorm_pre_transpose",
            "enable_concat_flatten",
            "enable_zero_keepalive_reassoc",
            "enable_warp_batch_fusion",
            "enable_f16_mul_roundtrip_elim",
            "enable_token_2d_balance",
            "enable_channel_pad_align",
            "allow_e1_commute",
            "allow_e1_rmsnorm_fusion",
            "allow_e1_mixed_out_fq",
            "allow_e1_linear_shaping",
        )
        if bool(equiv_spec.get(k))
    }
    return hpc_region_prefixes, shared_nhwc_rules, equiv_active_passes


def _validate_manifest_acceptance(
    manifest: Dict[str, Any],
    tier_l: str,
    allow_mock: bool,
) -> Tuple[Dict[str, Any], float, float, Optional[int], Optional[float]]:
    """Enforce hard acceptance gates on a manifest registration before merging into the KB.

    For `e0`: requires `e0_diff_bytes == 0` (or `e0_bitwise_all=True`) and `net_gain > 2 * noise_us`.
    For `e1`: requires `min_cos >= 0.999` and `net_gain > 2 * noise_us` (vs E0 sealed or baseline).
    """
    acc = manifest.get("acceptance")
    if not isinstance(acc, dict):
        raise RuntimeError("Manifest missing required 'acceptance' dict.")

    is_mock = bool(acc.get("mock", False))
    if is_mock and not allow_mock:
        raise RuntimeError("Refusing to register mock=True manifest into KB without --allow-mock.")

    base_us = acc.get("baseline_median_us")
    final_us = acc.get("final_median_us")
    if not isinstance(base_us, (int, float)) or not isinstance(final_us, (int, float)) or base_us <= 0 or final_us <= 0:
        raise RuntimeError(
            f"Manifest acceptance requires positive baseline_median_us and final_median_us, got base={base_us}, final={final_us}"
        )
    base_us_f = float(base_us)
    final_us_f = float(final_us)

    # For E1 or E0_PFIR, net gain vs E0 sealed winner (if provided) must also exceed 2*noise
    compare_base_us = float(acc["e0_sealed_median_us"]) if (
        tier_l in ("e1", "e0_pfir")
        and isinstance(acc.get("e0_sealed_median_us"), (int, float))
        and acc["e0_sealed_median_us"] > 0
    ) else base_us_f
    raw_gain_us = round(compare_base_us - final_us_f, 2)
    noise_us = float(acc.get("noise_us") or 0.0)
    threshold_us = round(2.0 * noise_us, 2)
    if raw_gain_us <= 0 or (noise_us > 0 and raw_gain_us <= threshold_us):
        raise RuntimeError(
            f"Manifest NOISE gate FAIL for {manifest.get('model_id')}__{tier_l}: "
            f"gain={raw_gain_us} us <= threshold={threshold_us} us (2x noise={noise_us} us)"
        )

    e0_diff_bytes: Optional[int] = None
    min_cos: Optional[float] = None
    if acc.get("min_cos") is not None:
        min_cos = float(acc["min_cos"])
    if acc.get("e0_diff_bytes") is not None:
        e0_diff_bytes = int(acc["e0_diff_bytes"])

    corr_problems: List[str] = []
    if tier_l in ("e0", "e0_pfir"):
        e0_ok = (e0_diff_bytes == 0) or bool(acc.get("e0_bitwise_all", False))
        if not e0_ok:
            corr_problems.append(
                f"{tier_l.upper()} requires e0_diff_bytes==0 or e0_bitwise_all=true (got e0_diff_bytes={e0_diff_bytes})"
            )
        if e0_diff_bytes is None and e0_ok:
            e0_diff_bytes = 0
        if min_cos is None and e0_ok:
            min_cos = 1.0
    elif tier_l == "e1":
        if min_cos is None or min_cos < 0.999:
            corr_problems.append(f"E1 requires min_cos >= 0.999 across 3 seeds (got min_cos={min_cos})")
    else:
        raise RuntimeError(f"Unsupported tier '{tier_l}' (expected 'e0', 'e0_pfir', or 'e1').")

    cpu_hbtl = acc.get("cpu_hbtl_ops", 0)
    if isinstance(cpu_hbtl, (int, float)) and int(cpu_hbtl) > 0:
        corr_problems.append(f"Requires 0 CPU hbtl ops (got {cpu_hbtl})")

    if corr_problems:
        raise RuntimeError(
            f"Manifest CORR gate FAIL for {manifest.get('model_id')}__{tier_l}: " + "; ".join(corr_problems)
        )

    speedup = round(base_us_f / final_us_f, 4)
    verdict_doc: Dict[str, Any] = {
        "verdict": "CANDIDATE",
        "tier": tier_l.upper(),
        "acceptance_status": "ACCEPTED",
        "is_mock": is_mock,
        "registration_mode": "manifest",
        "gates": {
            "integrity": {"status": "PASS", "source": "manifest_receipt"},
            "corr": {
                "status": "PASS",
                "tier": "E0_BITWISE" if tier_l in ("e0", "e0_pfir") else "E1_NEAR_EXACT",
                "e0_diff_bytes": e0_diff_bytes,
                "min_cos": min_cos,
                "max_abs": acc.get("max_abs"),
                "bitwise_outputs": acc.get("bitwise_outputs"),
                "seeds": list(acc.get("eval_seeds") or [101, 202, 303]),
                "problems": [],
            },
            "noise": {
                "status": "PASS",
                "raw_gain_us": raw_gain_us,
                "iface_cost_us": 0.0,
                "net_gain_us": raw_gain_us,
                "threshold_us": threshold_us,
                "noise_us": noise_us,
                "compare_baseline_us": compare_base_us,
            },
            "hack": {
                "status": "PASS",
                "problems": [],
                "suspect": [],
                "speedup": speedup,
                "ddr_ratio": acc.get("ddr_ratio"),
                "iface_check": "PASS",
                "reshuffle": "PASS" if acc.get("reshuffle_passed", True) else "UNVERIFIED",
            },
        },
        "base": {
            "label": acc.get("baseline_label") or "baseline",
            "median_us": base_us_f,
            "hbm_sha256": acc.get("baseline_hbm_sha256"),
        },
        "cand": {
            "label": acc.get("champion_label") or f"{manifest.get('model_id')}_{tier_l}",
            "median_us": final_us_f,
            "hbm_sha256": acc.get("expected_hbm_sha256"),
            "hbm_bytes": acc.get("expected_hbm_bytes"),
            "ddr_total_mb": acc.get("ddr_total_mb"),
            "l2m_mb": acc.get("l2m_mb"),
            "aidi_job_id": acc.get("aidi_job_id"),
        },
        "speedup": speedup,
        "notes": acc.get("notes") or manifest.get("notes") or "",
        "evidence_links": acc.get("evidence_links") or {},
    }
    return verdict_doc, base_us_f, final_us_f, e0_diff_bytes, min_cos


def _select_winner_and_gate(
    ws: str,
    tier: str,
    allow_mock: bool,
    allow_unverified: bool,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    """Run hard gate checks (`check_gates.py`) on workspace and return `(gate_verdict, winner_result, baseline_result)`."""
    plan = _read_json(os.path.join(ws, "plan.json"))
    rows = cg.trajectory_results(ws)
    if not rows:
        if allow_unverified:
            return (
                {"verdict": "UNVERIFIED", "acceptance_status": "UNVERIFIED_DRAFT"},
                None,
                {},
            )
        raise RuntimeError(f"Workspace {ws} has no trajectory/*/result.txt; cannot export accepted recipe.")

    parsed_rows = [(name, p, cg.parse_result(p)) for name, p in rows]
    base_row = next((r for name, _, r in parsed_rows if name.endswith("_baseline")), parsed_rows[0][2])

    # Choose candidate respecting strict E0 vs E0_PFIR vs E1 trajectory isolation
    cand_row: Optional[Dict[str, Any]] = None
    if tier == "e1":
        tier_rows = [(name, p, r) for name, p, r in parsed_rows if "_e1-" in name or name.endswith("_e1")]
        search_rows = tier_rows if tier_rows else parsed_rows
        preferred_suffixes: Tuple[str, ...] = ("_e1-final", "_e1-best", "_final", "_best")
    elif tier == "e0_pfir":
        tier_rows = [(name, p, r) for name, p, r in parsed_rows if "_pfir" in name]
        if not tier_rows and not allow_unverified:
            raise RuntimeError(f"Workspace {ws} has no *_pfir* trajectory row for tier=e0_pfir")
        search_rows = tier_rows if tier_rows else parsed_rows
        preferred_suffixes = ("_pfir-final", "_pfir-best", "_pfir")
    else:
        tier_rows = [
            (name, p, r)
            for name, p, r in parsed_rows
            if "_e1-" not in name and not name.endswith("_e1") and "_pfir" not in name
        ]
        search_rows = tier_rows if tier_rows else parsed_rows
        preferred_suffixes = ("_final", "_best")

    for suffix in preferred_suffixes:
        hit = next((r for name, _, r in reversed(search_rows) if name.endswith(suffix)), None)
        if hit is not None:
            cand_row = hit
            break
    if cand_row is None:
        non_base = [
            r
            for name, _, r in search_rows
            if not name.endswith("_baseline") and "reshuffle" not in name
        ]
        cand_row = non_base[-1] if non_base else search_rows[-1][2]
    assert cand_row is not None

    reshuffle_row = next((r for name, _, r in reversed(parsed_rows) if "reshuffle" in name), None)
    integrity = cg.verify_integrity(ws)
    require_e0 = (tier in ("e0", "e0_pfir")) and bool(plan.get("require_e0_bitwise", True))
    allow_e1 = tier == "e1"
    allow_iface = bool(plan.get("allow_iface_change", False))

    verdict_doc = cg.evaluate(
        base=base_row,
        cand=cand_row,
        reshuffle=reshuffle_row,
        allow_iface=allow_iface,
        allow_mock=allow_mock,
        integrity=integrity,
        require_e0_bitwise=require_e0,
        allow_e1=allow_e1,
    )

    is_mock = bool(cand_row.get("mock") or base_row.get("mock"))
    accepted = verdict_doc["verdict"] == "CANDIDATE" and (not is_mock or allow_mock)
    if not accepted and not allow_unverified:
        raise RuntimeError(
            f"Refusing to export {ws} (tier={tier}): verdict={verdict_doc['verdict']}, "
            f"mock={is_mock}, gates={json.dumps(verdict_doc['gates'])}. "
            f"Pass --allow-unverified (or --allow-mock for offline tests) only for non-production drafts."
        )

    verdict_doc["acceptance_status"] = "ACCEPTED" if accepted else "UNVERIFIED_DRAFT"
    verdict_doc["is_mock"] = is_mock
    return verdict_doc, cand_row, base_row


def _load_solution_snapshot(
    ws: str,
    git_ref: Optional[str],
    backend: str,
) -> Tuple[Dict[str, str], Optional[str], str]:
    """Read `solution/*` files either from a specific read-only `git_ref` or working tree."""
    rel_files = (
        [
            "solution/qat_bc_equiv_spec.json",
            "solution/qat_bc_recipe.json",
            "solution/compile_opts.json",
            "solution/pfir_spec.json",
            "solution/solution_meta.json",
            "solution/bc_patch.py",
        ]
        if backend == "qat_bc"
        else [
            "solution/compile_opts.json",
            "solution/solution_meta.json",
            "solution/model_patch.py",
            "solution/build.py",
        ]
    )

    contents: Dict[str, str] = {}
    resolved_sha: Optional[str] = None
    eff_ref = "working_tree"
    if git_ref and _git_ref_exists(ws, git_ref):
        resolved_sha = _git_output(ws, ["rev-parse", git_ref])
        eff_ref = git_ref
        for rel in rel_files:
            txt = _git_show_text(ws, git_ref, rel)
            if txt is not None:
                contents[rel] = txt
    else:
        resolved_sha = _git_output(ws, ["rev-parse", "HEAD"])
        for rel in rel_files:
            p = os.path.join(ws, rel)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as fh:
                    contents[rel] = fh.read()
    return contents, resolved_sha, eff_ref


def _find_build_json(ws: str, cand_row: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Optional[str]]:
    if cand_row and cand_row.get("path"):
        bdir = _parse_build_path_from_result(cand_row["path"])
        if bdir:
            if not os.path.isabs(bdir):
                bdir = os.path.join(ws, bdir)
            if os.path.isfile(bdir) and bdir.endswith(".hbm"):
                # AIDI queue layout: build=<dir>/<stem>.hbm alongside <stem>_meta.json
                stem_base = bdir[:-4]
                meta_j = f"{stem_base}_meta.json"
                rec: Dict[str, Any] = {"hbm": bdir}
                if os.path.isfile(meta_j):
                    meta = _read_json(meta_j)
                    rec.update(meta)
                    rec["hbm"] = bdir
                return rec, os.path.dirname(bdir)
            bj = os.path.join(bdir, "build.json")
            if os.path.isfile(bj):
                return _read_json(bj), bdir
    # Fallback: latest build/*/build.json
    cands = sorted(glob.glob(os.path.join(ws, "build", "*", "build.json")))
    if cands:
        bj = cands[-1]
        return _read_json(bj), os.path.dirname(bj)
    return {}, None


def _render_standalone_sh(
    model_id: str,
    tier: str,
    backend: str,
    recipe_rel_json: str,
    default_python: str,
    default_pythonpath: str,
    acceptance_status: str,
) -> str:
    """Render self-contained POSIX/Bash wrapper `<model>__<tier>.sh` with Gate G1 host scrubbing."""
    draft_warn = ""
    if acceptance_status != "ACCEPTED":
        draft_warn = (
            'echo "[WARN] This recipe is marked UNVERIFIED_DRAFT (not board-accepted)!" >&2\n'
        )
    return f"""#!/usr/bin/env bash
# Zero-Agent Deterministic HBM Reproduction Script (generated by bpu-ako-ab export-recipes)
# Model:   {model_id}
# Tier:    {tier}
# Backend: {backend}
# Status:  {acceptance_status}
#
# Usage:
#   ./{model_id}__{tier}.sh <out.hbm>
#   ./{model_id}__{tier}.sh --dry-run
#
# Optional Environment Overrides:
#   HBDK_PYTHON=<path>           Override Python executable hosting hbdk4
#   HBDK_PYTHONPATH=<path>       Override PYTHONPATH entry for non-wheel hbdk4 installs
#   ALLOW_TOOLCHAIN_DRIFT=1      Allow reproducing with a different hbdk4 version/digest
#   ALLOW_TOPOLOGY_DRIFT=1       Override Gate G3.5 fail-fast if MODEL_BC topology/quant schema drifted
#   ALLOW_FORBIDDEN_ENV=1        Audit-only override to retain hard-forbidden envs from legacy recipes
#   MODEL_BC=<path>              Override pre-convert QAT .bc (forces full rule chain + Gate G3.5 check)
#   REF_HBM=<path|none>          Override reference deploy .hbm ('none' disables IO alignment)
#   REPRO_MODE=full|snapshot     Default 'full'; 'snapshot' uses bundled converted_snapshot.bc
#   CACHE_DIR=<dir>              Optional HBDK compile cache directory
#   WORK_DIR=<dir>               Optional scratch directory (kept after exit when explicitly set)
#   JOBS=<int>                   Override compile thread count
#   STRICT_CLEAN_ENV=1           Fail-closed (exit 3) if host leaks undeclared HBDK_*/DEV_*/LD_PRELOAD
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
{draft_warn}
# 1. Capture whitelisted caller overrides BEFORE scrubbing host environment (Gate G1)
USER_HBDK_PYTHON="${{HBDK_PYTHON:-}}"
USER_HBDK_PYTHONPATH="${{HBDK_PYTHONPATH:-}}"
USER_ALLOW_DRIFT="${{ALLOW_TOOLCHAIN_DRIFT:-0}}"
USER_ALLOW_TOPOLOGY_DRIFT="${{ALLOW_TOPOLOGY_DRIFT:-0}}"
USER_ALLOW_FORBIDDEN_ENV="${{ALLOW_FORBIDDEN_ENV:-0}}"
USER_MODEL_BC="${{MODEL_BC:-}}"
USER_REF_HBM="${{REF_HBM:-}}"
USER_REPRO_MODE="${{REPRO_MODE:-full}}"
USER_CACHE_DIR="${{CACHE_DIR:-}}"
USER_WORK_DIR="${{WORK_DIR:-}}"
USER_JOBS="${{JOBS:-}}"
USER_STRICT_CLEAN="${{STRICT_CLEAN_ENV:-0}}"
USER_MODEL_REPO_DIR="${{MODEL_REPO_DIR:-}}"
USER_CKPT_PATH="${{CKPT_PATH:-}}"

# 2. Gate G1: Detect & scrub host compiler/runtime pollution variables (Bash 3.2+ set -u safe, R-04)
POLLUTED_VARS=""
for _fixed in LD_PRELOAD PYTHONSTARTUP PYTHONPATH ALLOW_ANY_TRANS_LAYOUT CODEGEN_DP_LOG_DUMP CODEGEN_ENABLE CODEGEN_INFO_DUMP CODEGEN_INFO_PATH CODEGEN_KEEP_PARTIAL_SIZE CODEGEN_MAX_TILING_NUM COMPRESS_ENABLE CORE_NUM DEV_HBM_MERGE_BPU_ENTRY_CALLS DEV_PRINT_UTIL DEV_SPLITINFO_DUMP DEV_SPLITINFO_PATH ESTIMATION_ENABLE MAX_LAYER_GROUP_SIZE MAX_SYNC_LAYERS MIX_SOFTMAX_DETECT MIX_SOFTMAX_VAE_RATIO MIX_SOFTMAX_VPU_RATIO; do
  if [ -n "${{!_fixed:-}}" ]; then
    POLLUTED_VARS="${{POLLUTED_VARS:+$POLLUTED_VARS }}$_fixed"
    unset "$_fixed" || true
  fi
done
while IFS='=' read -r _k _; do
  case "$_k" in
    HBDK_PYTHON|HBDK_PYTHONPATH)
      ;;
    HBDK_*|DEV_*|XQENGINE_*|B30_*)
      POLLUTED_VARS="${{POLLUTED_VARS:+$POLLUTED_VARS }}$_k"
      unset "$_k" || true
      ;;
  esac
done < <(env)

if [ -n "$POLLUTED_VARS" ]; then
  if [ "$USER_STRICT_CLEAN" = "1" ]; then
    echo "[G1 FAIL] Undeclared host environment pollution detected under STRICT_CLEAN_ENV=1: $POLLUTED_VARS" >&2
    exit 3
  else
    echo "[G1 SCRUB] Cleared host environment variables: $POLLUTED_VARS" >&2
  fi
fi

# 3. Parse CLI arguments
DRY_RUN=0
OUT_HBM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,22p' "$0"
      exit 0
      ;;
    -*)
      echo "ERROR: unknown flag $1" >&2
      exit 2
      ;;
    *)
      OUT_HBM="$1"
      shift
      ;;
  esac
done

if [ "$DRY_RUN" = "0" ] && [ -z "$OUT_HBM" ]; then
  echo "Usage: $0 <out.hbm> | --dry-run" >&2
  exit 2
fi

# Normalize relative output path before invoking runner
if [ -n "$OUT_HBM" ]; then
  case "$OUT_HBM" in
    /*) ;;
    *) OUT_HBM="$(pwd)/$OUT_HBM" ;;
  esac
fi

# 4. Resolve Python interpreter & optional non-wheel HBDK_PYTHONPATH
PY_BIN="{default_python}"
if [ -n "$USER_HBDK_PYTHON" ]; then
  PY_BIN="$USER_HBDK_PYTHON"
elif [ ! -x "$PY_BIN" ]; then
  PY_BIN=$(command -v python3)
fi

EFF_PYTHONPATH="{default_pythonpath}"
if [ -n "$USER_HBDK_PYTHONPATH" ]; then
  EFF_PYTHONPATH="$USER_HBDK_PYTHONPATH"
fi
if [ -n "$EFF_PYTHONPATH" ]; then
  export PYTHONPATH="$EFF_PYTHONPATH"
fi
if [ -n "$USER_MODEL_REPO_DIR" ]; then
  export MODEL_REPO_DIR="$USER_MODEL_REPO_DIR"
fi
if [ -n "$USER_CKPT_PATH" ]; then
  export CKPT_PATH="$USER_CKPT_PATH"
fi

RUNNER_PY="$SCRIPT_DIR/assets/_shared_runtime/repro_runner.py"
RECIPE_JSON="$SCRIPT_DIR/{recipe_rel_json}"

CMD=( "$PY_BIN" "$RUNNER_PY" "--recipe-json" "$RECIPE_JSON" "--recipes-root" "$SCRIPT_DIR" "--repro-mode" "$USER_REPRO_MODE" )
if [ "$DRY_RUN" = "1" ]; then
  CMD+=( "--dry-run" )
fi
if [ -n "$OUT_HBM" ]; then
  CMD+=( "--out-hbm" "$OUT_HBM" )
fi
if [ -n "$USER_MODEL_BC" ]; then
  CMD+=( "--model-bc" "$USER_MODEL_BC" )
fi
if [ -n "$USER_REF_HBM" ]; then
  CMD+=( "--ref-hbm" "$USER_REF_HBM" )
fi
if [ -n "$USER_CACHE_DIR" ]; then
  CMD+=( "--cache-dir" "$USER_CACHE_DIR" )
fi
if [ -n "$USER_WORK_DIR" ]; then
  CMD+=( "--work-dir" "$USER_WORK_DIR" )
fi
if [ -n "$USER_JOBS" ]; then
  CMD+=( "--jobs" "$USER_JOBS" )
fi
if [ "$USER_ALLOW_DRIFT" = "1" ]; then
  CMD+=( "--allow-toolchain-drift" )
fi
if [ "$USER_ALLOW_TOPOLOGY_DRIFT" = "1" ]; then
  CMD+=( "--allow-topology-drift" )
fi
if [ "$USER_ALLOW_FORBIDDEN_ENV" = "1" ]; then
  CMD+=( "--allow-forbidden-env" )
fi

# Large-LG C++ stack safety guard (v4.5: prevents ExitCode 139 SIGSEGV on deep LayerGroups)
ulimit -s 65536 2>/dev/null || true
export OMP_STACKSIZE="${{OMP_STACKSIZE:-64M}}"

exec "${{CMD[@]}}"
"""


def _assert_no_hard_forbidden_envs(
    explicit_env: Any,
    *,
    tier: str,
    model_id: str,
    allow_forbidden_env: bool = False,
) -> None:
    """Fail-closed admission guard preventing hard-forbidden envs (e.g. OOO_LOAD=1) from entering KB."""
    if allow_forbidden_env or not isinstance(explicit_env, dict) or not explicit_env:
        return
    eff_tier = "E1" if str(tier).lower() == "e1" else "E0"
    viols, _ = _cp.validate_explicit_env(explicit_env, tier=eff_tier, allow_tight_retry_2=True)
    hard_viols = [v for v in viols if v.get("severity") == "HARD_BLOCK"]
    if hard_viols:
        desc = "; ".join(f"{v['env']}={v['value']} ({v['reason']})" for v in hard_viols)
        raise ValueError(
            f"[KB ADMISSION BLOCK] Recipe {model_id}__{tier} contains hard-forbidden compiler env(s): {desc}. "
            f"Remove them before sealing, or pass --allow-forbidden-env ONLY for legacy audit migration."
        )


def export_one_tier(
    ws: str,
    tier: str,
    out_dir: str,
    git_ref: Optional[str] = None,
    allow_mock: bool = False,
    allow_unverified: bool = False,
    bundle_source_bc: bool = False,
    bundle_ref_hbm: bool = False,
    bundle_converted_bc: bool = False,
    oe_source_uri: Optional[str] = None,
    allow_forbidden_env: bool = False,
) -> Dict[str, Any]:
    """Export one `(workspace, tier)` into `<out_dir>/<model>__<tier>.{yaml,sh}` + `assets/`."""
    ws_abs = os.path.abspath(ws)
    out_abs = os.path.abspath(out_dir)
    os.makedirs(out_abs, exist_ok=True)

    plan = _read_json(os.path.join(ws_abs, "plan.json"))
    if not plan:
        raise FileNotFoundError(f"Missing plan.json in workspace: {ws_abs}")

    backend = str(plan.get("backend") or "qat_bc")
    model_id = _safe_slug(plan.get("model_name") or plan.get("exp") or os.path.basename(ws_abs))
    tier_l = tier.lower()

    verdict_doc, cand_row, base_row = _select_winner_and_gate(
        ws=ws_abs,
        tier=tier_l,
        allow_mock=allow_mock,
        allow_unverified=allow_unverified,
    )

    sol_files, commit_sha, eff_ref = _load_solution_snapshot(ws_abs, git_ref=git_ref, backend=backend)
    build_json, build_dir = _find_build_json(ws_abs, cand_row)

    # Freeze minimal shared runtime (deduplicated across models in out_dir)
    runtime_digest = _stage_shared_runtime(
        out_dir=out_abs,
        equiv_skill_dir=plan.get("qat_bc_equiv_skill_dir"),
        hpc_skill_dir=plan.get("qat_bc_skill_dir"),
        backend=backend,
    )

    stem = f"{model_id}__{tier_l}"
    asset_rel_dir = f"assets/{stem}"
    asset_abs_dir = os.path.join(out_abs, "assets", stem)
    os.makedirs(asset_abs_dir, exist_ok=True)

    # Write solution configs into asset_abs_dir (strip workspace-only prebuilt_hbm shortcut)
    compile_opts = json.loads(sol_files.get("solution/compile_opts.json") or "{}")
    if "prebuilt_hbm" in compile_opts:
        compile_opts = {k: v for k, v in compile_opts.items() if k != "prebuilt_hbm"}
    _assert_no_hard_forbidden_envs(
        compile_opts.get("explicit_env"),
        tier=tier_l,
        model_id=model_id,
        allow_forbidden_env=allow_forbidden_env,
    )
    with open(os.path.join(asset_abs_dir, "compile_opts.json"), "w", encoding="utf-8") as fh:
        json.dump(compile_opts, fh, indent=2, ensure_ascii=False)

    equiv_spec: Dict[str, Any] = {}
    hpc_recipe: Dict[str, Any] = {}
    patch_rel: Optional[str] = None
    snapshot_rel: Optional[str] = None
    pipeline_section: Dict[str, Any] = {}

    if backend == "qat_bc":
        equiv_spec = json.loads(sol_files.get("solution/qat_bc_equiv_spec.json") or "{}")
        hpc_recipe = json.loads(sol_files.get("solution/qat_bc_recipe.json") or "{}")
        with open(os.path.join(asset_abs_dir, "equiv_spec.json"), "w", encoding="utf-8") as fh:
            json.dump(equiv_spec, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(asset_abs_dir, "hpc_recipe.json"), "w", encoding="utf-8") as fh:
            json.dump(hpc_recipe, fh, indent=2, ensure_ascii=False)

        if equiv_spec.get("enable_bc_patch") and "solution/bc_patch.py" in sol_files:
            with open(os.path.join(asset_abs_dir, "bc_patch.py"), "w", encoding="utf-8") as fh:
                fh.write(sol_files["solution/bc_patch.py"])
            patch_rel = f"{asset_rel_dir}/bc_patch.py"

        if bundle_converted_bc:
            conv_src = build_json.get("bc") or (os.path.join(build_dir, "model_convert.bc") if build_dir else None)
            if conv_src and os.path.isfile(conv_src):
                shutil.copy2(conv_src, os.path.join(asset_abs_dir, "converted_snapshot.bc"))
                snapshot_rel = f"{asset_rel_dir}/converted_snapshot.bc"

        stage1_enabled = any(
            bool(equiv_spec.get(k))
            for k in (
                "enable_bc_patch",
                "enable_redundancy_elim",
                "enable_cse",
                "enable_sibling_fusion",
                "enable_homog_separable_1d",
                "enable_f16_sat_clip_bypass",
                "enable_layernorm_pre_transpose",
                "enable_concat_flatten",
                "enable_zero_keepalive_reassoc",
                "enable_f16_mul_roundtrip_elim",
                "enable_token_2d_balance",
                "enable_channel_pad_align",
                "allow_e1_commute",
                "allow_e1_rmsnorm_fusion",
                "allow_e1_mixed_out_fq",
                "allow_e1_linear_shaping",
            )
        )
        stage3_pf_section: Optional[Dict[str, Any]] = None
        if tier_l == "e0_pfir":
            raw_pfir = json.loads(sol_files.get("solution/pfir_spec.json") or "{}")
            norm_pfir = pfir_u.validate_pfir_spec(raw_pfir)
            if not pfir_u.has_active_pfir_pass(norm_pfir) and not allow_unverified:
                raise RuntimeError(f"tier=e0_pfir requires at least one active pass in solution/pfir_spec.json ({ws_abs})")
            with open(os.path.join(asset_abs_dir, "pfir_spec.json"), "w", encoding="utf-8") as fh:
                json.dump(norm_pfir, fh, indent=2, ensure_ascii=False)
            stage3_pf_section = {
                "enabled": True,
                "spec_file": f"{asset_rel_dir}/pfir_spec.json",
                "anchor_pass": norm_pfir["anchor_pass"],
                "requires_exact_toolchain_anchor": True,
            }

        pipeline_section = {
            "stage1_equiv": {
                "enabled": stage1_enabled,
                "spec_file": f"{asset_rel_dir}/equiv_spec.json",
                "patch_py": patch_rel,
            },
            "stage2_hpc_and_compile": {
                "recipe_file": f"{asset_rel_dir}/hpc_recipe.json",
                "compile_opts_file": f"{asset_rel_dir}/compile_opts.json",
                "enable_hpc": compile_opts.get("enable_hpc", True) is not False,
                "max_layer_group_size": compile_opts.get("max_layer_group_size"),
                "opt": int(compile_opts.get("opt", 2)),
                "balance": int(compile_opts.get("balance", 100)),
                "jobs_default": int(
                    build_json.get("effective_compile_jobs")
                    or (build_json.get("compile_kwargs") or {}).get("jobs")
                    or compile_opts.get("jobs")
                    or plan.get("compile_jobs")
                    or 16
                ),
                "explicit_env": dict(compile_opts.get("explicit_env") or {}),
            },
            "converted_snapshot_bc": snapshot_rel,
        }
        if stage3_pf_section is not None:
            pipeline_section["stage3_post_fold"] = stage3_pf_section
    else:
        for rel_src, dst_name in (
            ("solution/build.py", "build.py"),
            ("solution/model_patch.py", "model_patch.py"),
        ):
            if rel_src in sol_files:
                with open(os.path.join(asset_abs_dir, dst_name), "w", encoding="utf-8") as fh:
                    fh.write(sol_files[rel_src])
        shutil.copy2(os.path.join(ws_abs, "plan.json"), os.path.join(asset_abs_dir, "plan.json"))
        iface_src = os.path.join(ws_abs, "shared", "workloads", "iface_spec.json")
        if os.path.isfile(iface_src):
            shutil.copy2(iface_src, os.path.join(asset_abs_dir, "iface_spec.json"))
        pipeline_section = {
            "pytorch": {
                "build_py": f"{asset_rel_dir}/build.py",
                "model_patch_py": f"{asset_rel_dir}/model_patch.py",
                "compile_opts_file": f"{asset_rel_dir}/compile_opts.json",
                "plan_json": f"{asset_rel_dir}/plan.json",
                "iface_spec_json": f"{asset_rel_dir}/iface_spec.json" if os.path.isfile(iface_src) else None,
            }
        }

    # Resolve source QAT .bc & reference .hbm (prefer durable original path over ephemeral workspace copy!)
    ws_staged_bc = os.path.join(ws_abs, "shared", "qat_source", "model_qat.bc")
    origin_bc = plan.get("source_qat_bc_origin") or plan.get("qat_bc_origin")
    src_bc = build_json.get("input_bc") or ws_staged_bc
    if origin_bc and os.path.isfile(origin_bc):
        # Prefer durable origin path when its SHA matches staged workspace copy (survives workspace cleanup!)
        staged_sha = build_json.get("input_bc_sha256") or (sha256_file(ws_staged_bc) if os.path.isfile(ws_staged_bc) else None)
        if not staged_sha or sha256_file(origin_bc) == staged_sha:
            src_bc = origin_bc
    src_bc_exists = bool(src_bc and os.path.isfile(src_bc))
    src_bc_sha = build_json.get("input_bc_sha256") or (sha256_file(src_bc) if src_bc_exists else None)
    bundled_bc_rel: Optional[str] = None
    if bundle_source_bc and src_bc_exists:
        shutil.copy2(src_bc, os.path.join(asset_abs_dir, "model_qat.bc"))
        bundled_bc_rel = f"{asset_rel_dir}/model_qat.bc"

    ws_staged_ref = os.path.join(ws_abs, "shared", "qat_source", "ref_deploy.hbm")
    origin_ref = plan.get("source_ref_hbm_origin") or plan.get("ref_contract_hbm_origin")
    ref_hbm = build_json.get("ref_hbm") or ws_staged_ref
    if origin_ref and os.path.isfile(origin_ref):
        staged_ref_sha = build_json.get("ref_hbm_sha256") or (sha256_file(ws_staged_ref) if os.path.isfile(ws_staged_ref) else None)
        if not staged_ref_sha or sha256_file(origin_ref) == staged_ref_sha:
            ref_hbm = origin_ref
    ref_hbm_exists = bool(ref_hbm and os.path.isfile(ref_hbm))
    ref_hbm_sha = build_json.get("ref_hbm_sha256") or (sha256_file(ref_hbm) if ref_hbm_exists else None)
    bundled_ref_rel: Optional[str] = None
    if bundle_ref_hbm and ref_hbm_exists:
        shutil.copy2(ref_hbm, os.path.join(asset_abs_dir, "ref_deploy.hbm"))
        bundled_ref_rel = f"{asset_rel_dir}/ref_deploy.hbm"

    # Resolve toolchain fingerprint (prefer build.json recorded at compile time, else live probe)
    tc_info = build_json.get("toolchain")
    if not isinstance(tc_info, dict) or not tc_info.get("toolchain_digest"):
        tc_info = tp.probe_toolchain(include_pytorch=(backend == "pytorch"))
    tc_info = dict(tc_info)
    tc_info["runtime_digest"] = runtime_digest

    # Resolve baseline L2M lock bytes
    l2m_bytes: Optional[int] = None
    if compile_opts.get("max_l2m_size") is not None:
        l2m_bytes = int(compile_opts["max_l2m_size"])
    elif compile_opts.get("max_l2m_mb") is not None:
        l2m_bytes = int(float(compile_opts["max_l2m_mb"]) * 1024 * 1024)

    # Extract acceptance metrics
    base_us = base_row.get("median_us") if base_row else None
    cand_us = cand_row.get("median_us") if cand_row else None
    gain_pct = round(100.0 * (cand_us - base_us) / base_us, 2) if (base_us and cand_us) else None
    corr_map = (cand_row or {}).get("corr") or {}
    min_cos = min((v["cos"] for v in corr_map.values() if v.get("cos") is not None), default=None)
    diff_bytes_vals = [v["diff_bytes"] for v in corr_map.values() if v.get("diff_bytes") is not None]
    total_diff_bytes = sum(diff_bytes_vals) if diff_bytes_vals else None

    exp_hbm_path = build_json.get("hbm") or (os.path.join(build_dir, "model.hbm") if build_dir else None)
    exp_hbm_sha = build_json.get("hbm_sha256") or (
        sha256_file(exp_hbm_path) if (exp_hbm_path and os.path.isfile(exp_hbm_path)) else None
    )
    exp_hbm_bytes = os.path.getsize(exp_hbm_path) if (exp_hbm_path and os.path.isfile(exp_hbm_path)) else None

    # Extract 6-layer MLIR topology fingerprint + compact KB signature for pre-convert QAT .bc
    topology_fp: Optional[Dict[str, Any]] = None
    compact_sig: Optional[Dict[str, Any]] = None
    if backend == "qat_bc" and src_bc_exists and src_bc:
        try:
            topology_fp, compact_sig = tfp.extract_bc_topology_and_signature(src_bc)
        except Exception as exc:
            print(
                f"[WARN] Skipped topology_fingerprint extraction for {src_bc}: {exc}",
                file=sys.stderr,
            )

    # Extract compact recipe applicability hints for multi-recipe KB matching (`index.json`)
    hpc_region_prefixes, shared_nhwc_rules, equiv_active_passes = _extract_recipe_hints(
        equiv_spec=equiv_spec,
        hpc_recipe=hpc_recipe,
    )

    now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    recipe_doc: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine": "python_hbdk4",
        "status": "active",
        "model_id": model_id,
        "tier": tier_l,
        "backend": backend,
        "exported_at_utc": now_utc,
        "source_provenance": {
            "workspace_dir": ws_abs,
            "workspace_commit": commit_sha,
            "git_ref": eff_ref,
            "forbid_post_convert_bc_edit": bool(plan.get("forbid_post_convert_bc_edit", True)),
        },
        "contract": {
            "chip": plan.get("chip"),
            "march": plan.get("march_perf") or "nash-p",
            "cores": list(plan.get("cores") or [0]),
            "input_bc_default": os.path.abspath(src_bc) if src_bc_exists else None,
            "input_bc_bundled": bundled_bc_rel,
            "input_bc_sha256": src_bc_sha,
            "input_bc_oe_uri": oe_source_uri,
            "topology_fingerprint": topology_fp,
            "ref_hbm_default": os.path.abspath(ref_hbm) if ref_hbm_exists else None,
            "ref_hbm_bundled": bundled_ref_rel,
            "ref_hbm_sha256": ref_hbm_sha,
            "baseline_l2m_bytes": l2m_bytes,
            "debug_info": compile_opts.get("debug"),
            "input_no_padding": bool(compile_opts.get("input_no_padding", False)),
            "output_no_padding": bool(compile_opts.get("output_no_padding", False)),
        },
        "toolchain": tc_info,
        "pipeline": pipeline_section,
        "acceptance": {
            "acceptance_status": verdict_doc.get("acceptance_status", "UNVERIFIED_DRAFT"),
            "verdict": verdict_doc.get("verdict"),
            "mock": bool(verdict_doc.get("is_mock", False)),
            "board": plan.get("board"),
            "eval_seeds": list(plan.get("eval_seeds") or [101, 202, 303]),
            "baseline_median_us": base_us,
            "final_median_us": cand_us,
            "net_gain_pct": gain_pct,
            "e0_diff_bytes": total_diff_bytes,
            "min_cos": min_cos,
            "expected_hbm_sha256": exp_hbm_sha,
            "expected_hbm_bytes": exp_hbm_bytes,
        },
    }

    # Save acceptance receipt and resolved JSON (for zero-PyYAML runtime consumption)
    with open(os.path.join(asset_abs_dir, "acceptance_receipt.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict_doc, fh, indent=2, ensure_ascii=False)
    resolved_json_rel = f"{asset_rel_dir}/recipe_resolved.json"
    with open(os.path.join(asset_abs_dir, "recipe_resolved.json"), "w", encoding="utf-8") as fh:
        json.dump(recipe_doc, fh, indent=2, ensure_ascii=False)

    # Seal asset integrity manifest (verified by repro_runner.py Gate G2)
    _write_sha_manifest(asset_abs_dir, "ASSET_MANIFEST.sha256")

    # Emit declarative YAML + standalone executable .sh
    yaml_path = os.path.join(out_abs, f"{stem}.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write(_to_yaml(recipe_doc) + "\n")

    sh_path = os.path.join(out_abs, f"{stem}.sh")
    sh_body = _render_standalone_sh(
        model_id=model_id,
        tier=tier_l,
        backend=backend,
        recipe_rel_json=resolved_json_rel,
        default_python=str(tc_info.get("python_executable") or "python3"),
        default_pythonpath=str(tc_info.get("hbdk4_pythonpath_entry") or ""),
        acceptance_status=str(recipe_doc["acceptance"]["acceptance_status"]),
    )
    with open(sh_path, "w", encoding="utf-8") as fh:
        fh.write(sh_body)
    os.chmod(sh_path, os.stat(sh_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return {
        "model_id": model_id,
        "tier": tier_l,
        "engine": "python_hbdk4",
        "status": "active",
        "backend": backend,
        "march": recipe_doc["contract"]["march"],
        "chip": recipe_doc["contract"]["chip"],
        "exported_at_utc": now_utc,
        "yaml_path": os.path.basename(yaml_path),
        "script_path": os.path.basename(sh_path),
        "asset_dir": asset_rel_dir,
        "toolchain_digest": tc_info.get("toolchain_digest"),
        "hbdk4_version": tc_info.get("hbdk4_version"),
        "runtime_digest": runtime_digest,
        "input_bc_sha256": src_bc_sha,
        "topology_sha256": (topology_fp or {}).get("topology_sha256"),
        "expected_hbm_sha256": exp_hbm_sha,
        "baseline_median_us": base_us,
        "final_median_us": cand_us,
        "gain_pct": gain_pct,
        "mock": bool(recipe_doc["acceptance"]["mock"]),
        "acceptance_status": recipe_doc["acceptance"]["acceptance_status"],
        "hpc_region_prefixes": hpc_region_prefixes,
        "shared_nhwc_rules": shared_nhwc_rules,
        "equiv_active_passes": equiv_active_passes,
        "signature": compact_sig,
    }


def _write_json_safe(path: str, payload: Dict[str, Any]) -> None:
    """Write JSON cleanly, avoiding `rename`/`unlink` on JuiceFS/object-bucket mounts
    (where `/horizon-bucket/` may block delete/rename with EACCES while permitting direct overwrite)."""
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    abs_p = os.path.abspath(path)
    if abs_p.startswith("/horizon-bucket/"):
        with open(abs_p, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        return
    tmp_path = f"{abs_p}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_path, abs_p)
    except OSError:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        with open(abs_p, "w", encoding="utf-8") as fh:
            fh.write(serialized)


_EPHEMERAL_TEST_PATH_MARKERS = ("/tmp/", "/private/tmp/", "/var/folders/", "pytest-of-", "/mock_")
_EPHEMERAL_TEST_MODEL_IDS = frozenset({"pt-model", "mock-model", "test-model", "dummy-model"})


def is_production_eligible_recipe(
    entry: Dict[str, Any],
    *,
    resolved_doc: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """Hard firewall blocking unit-test / `/tmp` / mock recipes across ALL backends (`qat_bc` & `pytorch`)."""
    if str(entry.get("acceptance_status") or "") != "ACCEPTED":
        return False, "not_accepted"
    if bool(entry.get("mock", False)):
        return False, "mock_flag_true"
    model_id = str(entry.get("model_id") or "").strip().lower()
    if model_id in _EPHEMERAL_TEST_MODEL_IDS:
        return False, f"ephemeral_test_model_id:{model_id}"
    if not entry.get("hbdk4_version"):
        return False, "missing_hbdk4_version"
    backend = str(entry.get("backend") or "qat_bc")
    if backend == "qat_bc" and not entry.get("topology_sha256"):
        return False, "missing_topology_sha256"

    if resolved_doc:
        prov = resolved_doc.get("source_provenance") or {}
        ws_dir = str(prov.get("workspace_dir") or "")
        if any(m in ws_dir for m in _EPHEMERAL_TEST_PATH_MARKERS):
            return False, f"ephemeral_workspace_dir:{ws_dir}"
        src_bc = str((resolved_doc.get("contract") or {}).get("input_bc_default") or "")
        if any(m in src_bc for m in _EPHEMERAL_TEST_PATH_MARKERS):
            return False, f"ephemeral_input_bc:{src_bc}"
        if src_bc and os.path.isfile(src_bc):
            try:
                with open(src_bc, "rb") as fh:
                    if b"__ako_mock_bc_ir__" in fh.read(64):
                        return False, "synthetic_mock_bc_ir"
            except OSError:
                pass
    return True, "ok"


def _merge_index_entries(
    existing_recipes: Sequence[Dict[str, Any]],
    new_recipes: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    merged_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    order_keys: List[Tuple[str, str]] = []
    for old_e in existing_recipes:
        rec = dict(old_e)
        rec.setdefault("status", "active")
        key = (str(rec.get("model_id") or ""), str(rec.get("tier") or ""))
        if key not in merged_map:
            order_keys.append(key)
        merged_map[key] = rec
    for new_e in new_recipes:
        rec = dict(new_e)
        rec.setdefault("status", "active")
        key = (str(rec.get("model_id") or ""), str(rec.get("tier") or ""))
        if key not in merged_map:
            order_keys.append(key)
        merged_map[key] = rec
        for sup_target in (rec.get("supersedes") or ()):
            if isinstance(sup_target, str) and "__" in sup_target:
                sm, st = sup_target.split("__", 1)
                if (sm, st) in merged_map and (sm, st) != key:
                    merged_map[(sm, st)] = {
                        **merged_map[(sm, st)],
                        "status": "superseded",
                        "superseded_by": f"{key[0]}__{key[1]}",
                    }

    # Auto-guard: if a model's `e1` entry is slower than or equal to its active `e0` entry,
    # mark `e1` as `superseded` by `<model>__e0` so weaker-accuracy/slower E1 never wins routing.
    for (mid, tier), rec in list(merged_map.items()):
        if tier != "e1" or rec.get("status") != "active":
            continue
        e0_rec = merged_map.get((mid, "e0"))
        if not e0_rec or e0_rec.get("status") != "active":
            continue
        e0_us = e0_rec.get("final_median_us")
        e1_us = rec.get("final_median_us")
        if isinstance(e0_us, (int, float)) and isinstance(e1_us, (int, float)) and float(e1_us) >= float(e0_us):
            merged_map[(mid, tier)] = {
                **rec,
                "status": "superseded",
                "superseded_by": f"{mid}__e0",
                "supersede_reason": f"e1_slower_than_active_e0 ({e1_us} us >= {e0_us} us)",
            }

    return [merged_map[k] for k in order_keys]


def _sync_accepted_entries_to_global_kb(
    src_out_dir: str,
    exported_entries: Sequence[Dict[str, Any]],
    *,
    global_kb_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Mirror newly exported ACCEPTED, non-mock recipes from a project-local `src_out_dir`
    into the canonical shared global KB (`index.json` + `<stem>.{yaml,sh}` + lightweight `assets/`).

    Safety gates:
      - Never pollutes the global KB with `UNVERIFIED_DRAFT`, `mock=True`, or recipes without a real
        `topology_sha256` (so offline unit tests with dummy `.bc` bytes cannot pollute production KB).
      - Skips heavy `.bc`/`.hbm` sidecars when syncing to the shared global KB.
      - Updates `<global_kb_dir>/index.json` atomically via `os.replace()`.
    """
    # Safety guard:
    #   1. Only ACCEPTED, non-mock recipes are eligible.
    #   2. Unless an explicit `global_kb_dir` was given (e.g. unit test targeting a temp KB),
    #      require a real `hbdk4_version` (blocks offline tests running without hbdk4, incl. PyTorch mocks),
    #      require `topology_sha256` for `qat_bc`, and reject synthetic mock-BC JSON (`__ako_mock_bc_ir__`).
    eligible = []
    for e in exported_entries:
        if str(e.get("acceptance_status") or "") != "ACCEPTED" or bool(e.get("mock", False)):
            continue
        if str(e.get("backend") or "qat_bc") == "qat_bc" and not e.get("topology_sha256"):
            continue
        if not global_kb_dir:
            rj_p = os.path.join(os.path.abspath(src_out_dir), str(e.get("asset_dir") or ""), "recipe_resolved.json")
            rj = _read_json(rj_p)
            prod_ok, _ = is_production_eligible_recipe(e, resolved_doc=rj)
            if not prod_ok:
                continue
        eligible.append(e)
    if not eligible:
        return None

    kb_dir, kb_src = _kb_config.resolve_kb_path(global_kb_dir, require_exists=False)
    src_abs = os.path.abspath(src_out_dir)
    kb_abs = os.path.abspath(kb_dir)
    if src_abs == kb_abs:
        return None

    # Only auto-sync into an existing writable global KB (or when explicit global_kb_dir was given)
    if not global_kb_dir and not os.path.isfile(os.path.join(kb_abs, "index.json")):
        return None

    os.makedirs(os.path.join(kb_abs, "assets"), exist_ok=True)

    # Sync _shared_runtime/ first
    src_rt = os.path.join(src_abs, "assets", "_shared_runtime")
    dst_rt = os.path.join(kb_abs, "assets", "_shared_runtime")
    if os.path.isdir(src_rt):
        _kb_config.sync_local_mirror(src_rt, dst_rt, include_heavy_sidecars=False, delete_stale=False)

    # Copy each eligible recipe's yaml, sh, and lightweight asset dir (skipping heavy .bc/.hbm)
    for e in eligible:
        for fn_key in ("yaml_path", "script_path"):
            fn = e.get(fn_key)
            if fn:
                s_f = os.path.join(src_abs, fn)
                if os.path.isfile(s_f):
                    shutil.copy2(s_f, os.path.join(kb_abs, fn))
        asset_rel = e.get("asset_dir")
        if asset_rel:
            s_ad = os.path.join(src_abs, asset_rel)
            d_ad = os.path.join(kb_abs, asset_rel)
            if os.path.isdir(s_ad):
                rep_m = _kb_config.sync_local_mirror(s_ad, d_ad, include_heavy_sidecars=False, delete_stale=True)
                if rep_m.get("skipped_heavy", 0) > 0:
                    # Heavy sidecars (.bc/.hbm) were intentionally omitted from the shared KB mirror;
                    # strip bundled sidecar refs in recipe_resolved.json and re-seal ASSET_MANIFEST.sha256
                    # so Gate G2 remains 100% PASS in the shared KB.
                    rj_path = os.path.join(d_ad, "recipe_resolved.json")
                    if os.path.isfile(rj_path):
                        rj = _read_json(rj_path)
                        ctr = rj.get("contract")
                        if isinstance(ctr, dict):
                            ctr["input_bc_bundled"] = None
                            ctr["ref_hbm_bundled"] = None
                        pip = rj.get("pipeline")
                        if isinstance(pip, dict):
                            pip["converted_snapshot_bc"] = None
                        with open(rj_path, "w", encoding="utf-8") as fh:
                            json.dump(rj, fh, indent=2, ensure_ascii=False)
                        yaml_fn = e.get("yaml_path")
                        if yaml_fn:
                            with open(os.path.join(kb_abs, yaml_fn), "w", encoding="utf-8") as fh:
                                fh.write(_to_yaml(rj) + "\n")
                    _write_sha_manifest(d_ad, "ASSET_MANIFEST.sha256")

    # Merge into global index.json atomically
    idx_path = os.path.join(kb_abs, "index.json")
    prev_doc = _read_json(idx_path) if os.path.isfile(idx_path) else {}
    final_entries = _merge_index_entries(prev_doc.get("recipes") or [], eligible)
    tiers_summary: Dict[str, int] = {"e0": 0, "e1": 0}
    for e in final_entries:
        t = str(e.get("tier") or "e0")
        tiers_summary[t] = tiers_summary.get(t, 0) + 1

    idx_doc = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "exported_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "out_dir": kb_abs,
        "total_recipes": len(final_entries),
        "tiers_summary": tiers_summary,
        "recipes": final_entries,
    }
    _write_json_safe(idx_path, idx_doc)

    # Auto-rebuild interactive hviz KB Management Portal (`kb_portal.html`) inside global KB
    portal_built = None
    try:
        import build_kb_portal as _build_kb_portal  # local sibling script

        p_rep = _build_kb_portal.build_kb_portal(
            kb_dir=kb_abs,
            sync_mirror=False,
        )
        portal_built = p_rep.get("out_html")
    except Exception as exc:
        print(f"[WARN] Auto-rebuild kb_portal.html skipped ({exc})", file=sys.stderr)

    # If host also configures a container mirror (e.g. rtx5090 -> /workspace/ako_recipes_kb), keep it fresh
    cfg = _kb_config.load_ako_config()
    mirror_dir = str(cfg.get("container_mirror_kb") or "").strip()
    mirror_synced = False
    if mirror_dir and os.path.isdir(os.path.dirname(os.path.abspath(os.path.expanduser(mirror_dir)))):
        if os.path.abspath(os.path.expanduser(mirror_dir)) != kb_abs:
            try:
                _kb_config.sync_local_mirror(kb_abs, mirror_dir, include_heavy_sidecars=False, delete_stale=True)
                mirror_synced = True
            except OSError:
                pass

    return {
        "global_kb_dir": kb_abs,
        "kb_source": kb_src,
        "synced_count": len(eligible),
        "synced_models": [f"{e['model_id']}__{e['tier']}" for e in eligible],
        "total_global_recipes": len(final_entries),
        "portal_html": portal_built,
        "container_mirror_synced": mirror_synced,
    }


def export_recipes(
    workspaces: Sequence[str],
    out_dir: str,
    e1_workspace: Optional[str] = None,
    e0_ref: Optional[str] = None,
    tier_filter: str = "accepted",
    allow_mock: bool = False,
    bundle_source_bc: bool = False,
    bundle_ref_hbm: bool = False,
    bundle_converted_bc: bool = False,
    oe_source_uri: Optional[str] = None,
    merge: bool = False,
    sync_global_kb: bool = True,
    global_kb_dir: Optional[str] = None,
    allow_forbidden_env: bool = False,
) -> Dict[str, Any]:
    """Export one or more AKO workspaces (E0 trunk + optional E1 branch/worktree) and write `index.json`.

    When `merge=True`, incrementally upserts newly exported `(model_id, tier)` entries into an
    existing `<out_dir>/index.json` multi-recipe knowledge base without clobbering prior models.
    """
    allow_unverified = tier_filter == "all"
    entries: List[Dict[str, Any]] = []

    for ws in workspaces:
        ws_abs = os.path.abspath(ws)
        if not os.path.isdir(ws_abs):
            raise FileNotFoundError(f"Workspace directory not found: {ws_abs}")

        # Determine E0 git ref: explicit --e0-ref -> newest ako-e0-*sealed* tag -> working tree
        eff_e0_ref = e0_ref or _resolve_latest_e0_sealed_tag(ws_abs)

        want_e0 = tier_filter in ("accepted", "all", "e0")
        want_e0_pfir = tier_filter in ("accepted", "all", "e0_pfir")
        want_e1 = tier_filter in ("accepted", "all", "e1")

        if want_e0:
            entries.append(
                export_one_tier(
                    ws=ws_abs,
                    tier="e0",
                    out_dir=out_dir,
                    git_ref=eff_e0_ref,
                    allow_mock=allow_mock,
                    allow_unverified=allow_unverified,
                    bundle_source_bc=bundle_source_bc,
                    bundle_ref_hbm=bundle_ref_hbm,
                    bundle_converted_bc=bundle_converted_bc,
                    oe_source_uri=oe_source_uri,
                    allow_forbidden_env=allow_forbidden_env,
                )
            )

        if want_e0_pfir:
            pfir_ref: Optional[str] = "ako-e0-pfir-sealed" if _git_ref_exists(ws_abs, "ako-e0-pfir-sealed") else None
            has_pfir_sol = os.path.isfile(os.path.join(ws_abs, "solution", "pfir_spec.json"))
            if pfir_ref or has_pfir_sol or tier_filter == "e0_pfir":
                try:
                    entries.append(
                        export_one_tier(
                            ws=ws_abs,
                            tier="e0_pfir",
                            out_dir=out_dir,
                            git_ref=pfir_ref,
                            allow_mock=allow_mock,
                            allow_unverified=allow_unverified,
                            bundle_source_bc=bundle_source_bc,
                            bundle_ref_hbm=bundle_ref_hbm,
                            bundle_converted_bc=bundle_converted_bc,
                            oe_source_uri=oe_source_uri,
                            allow_forbidden_env=allow_forbidden_env,
                        )
                    )
                except RuntimeError:
                    if tier_filter == "e0_pfir":
                        raise

        if want_e1:
            e1_ws_target: Optional[str] = None
            e1_ref: Optional[str] = None
            if e1_workspace:
                e1_cand = os.path.abspath(e1_workspace)
                if len(workspaces) == 1:
                    e1_ws_target = e1_cand
                else:
                    # In batch mode, match e1_workspace to the workspace sharing the same model experiment name
                    ws_p = _read_json(os.path.join(ws_abs, "plan.json"))
                    e1_p = _read_json(os.path.join(e1_cand, "plan.json")) if os.path.isfile(os.path.join(e1_cand, "plan.json")) else {}
                    ws_key = ws_p.get("model_name") or ws_p.get("exp") or ws_p.get("name")
                    e1_key = e1_p.get("model_name") or e1_p.get("exp") or e1_p.get("name")
                    if ws_key and ws_key == e1_key:
                        e1_ws_target = e1_cand
            elif _git_ref_exists(ws_abs, "ako/e1-opt"):
                # Only export in-place ako/e1-opt if it has its own E1 trajectory or explicit tier_filter=='e1'
                cur_br = _git_output(ws_abs, ["rev-parse", "--abbrev-ref", "HEAD"])
                if cur_br == "ako/e1-opt" or tier_filter == "e1":
                    e1_ws_target = ws_abs
                    e1_ref = "ako/e1-opt"

            if e1_ws_target:
                try:
                    entries.append(
                        export_one_tier(
                            ws=e1_ws_target,
                            tier="e1",
                            out_dir=out_dir,
                            git_ref=e1_ref,
                            allow_mock=allow_mock,
                            allow_unverified=allow_unverified,
                            bundle_source_bc=bundle_source_bc,
                            bundle_ref_hbm=bundle_ref_hbm,
                            bundle_converted_bc=bundle_converted_bc,
                            oe_source_uri=oe_source_uri,
                            allow_forbidden_env=allow_forbidden_env,
                        )
                    )
                except RuntimeError:
                    if tier_filter == "e1":
                        raise

    index_path = os.path.join(os.path.abspath(out_dir), "index.json")
    final_entries: List[Dict[str, Any]] = list(entries)
    if merge and os.path.isfile(index_path):
        prev_doc = _read_json(index_path)
        final_entries = _merge_index_entries(prev_doc.get("recipes") or [], entries)

    tiers_summary: Dict[str, int] = {"e0": 0, "e1": 0}
    for e in final_entries:
        t = e["tier"]
        tiers_summary[t] = tiers_summary.get(t, 0) + 1

    index_doc = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "exported_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "out_dir": os.path.abspath(out_dir),
        "total_recipes": len(final_entries),
        "tiers_summary": tiers_summary,
        "recipes": final_entries,
    }
    _write_json_safe(index_path, index_doc)

    if sync_global_kb and not allow_mock:
        try:
            g_rep = _sync_accepted_entries_to_global_kb(
                src_out_dir=out_dir,
                exported_entries=entries,
                global_kb_dir=global_kb_dir,
            )
            if g_rep:
                index_doc["global_kb_sync"] = g_rep
            else:
                # Direct export into canonical global KB (or explicit --merge target): auto-rebuild kb_portal.html
                cfg = _kb_config.load_ako_config()
                canon_dir = str(cfg.get("canonical_oe_kb") or cfg.get("recipe_kb") or "").strip()
                is_direct_global = bool(
                    (canon_dir and os.path.abspath(out_dir) == os.path.abspath(os.path.expanduser(canon_dir)))
                    or (global_kb_dir and os.path.abspath(out_dir) == os.path.abspath(os.path.expanduser(global_kb_dir)))
                )
                if is_direct_global:
                    try:
                        import build_kb_portal as _build_kb_portal

                        p_rep = _build_kb_portal.build_kb_portal(kb_dir=out_dir, sync_mirror=False)
                        index_doc["portal_html"] = p_rep.get("out_html")
                    except Exception as p_exc:
                        print(f"[WARN] Auto-rebuild kb_portal.html skipped ({p_exc})", file=sys.stderr)

                # If exporting directly into the canonical global KB on a host with a container mirror, refresh mirror too
                mirror_dir = str(cfg.get("container_mirror_kb") or "").strip()
                if (
                    mirror_dir
                    and canon_dir
                    and os.path.abspath(out_dir) == os.path.abspath(os.path.expanduser(canon_dir))
                    and os.path.abspath(os.path.expanduser(mirror_dir)) != os.path.abspath(out_dir)
                ):
                    _kb_config.sync_local_mirror(out_dir, mirror_dir, include_heavy_sidecars=False, delete_stale=True)
                    index_doc["container_mirror_synced"] = os.path.abspath(os.path.expanduser(mirror_dir))
        except Exception as exc:
            print(f"[WARN] Auto-sync to global KB skipped ({exc})", file=sys.stderr)

    return index_doc


def _load_dict_or_file(val: Any, base_dir: str) -> Dict[str, Any]:
    if isinstance(val, dict):
        return dict(val)
    if isinstance(val, str) and val.strip():
        p = val if os.path.isabs(val) else os.path.join(base_dir, val)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Manifest referenced JSON file not found: {p}")
        return _read_json(p)
    return {}


def register_recipe_from_manifest(
    manifest_path: str,
    out_dir: str,
    *,
    allow_mock: bool = False,
    bundle_source_bc: bool = False,
    bundle_ref_hbm: bool = False,
    merge: bool = True,
    sync_global_kb: bool = True,
    global_kb_dir: Optional[str] = None,
    allow_forbidden_env: bool = False,
) -> Dict[str, Any]:
    """Register one or more board-verified E0/E1 winners from a structured manifest JSON
    into a standard Gate G1–G5 + G3.5 KB package (`<model>__<tier>.{yaml,sh}`, `assets/`, `index.json`).

    Designed for AIDI-queue / `hbdk-model-opt` / custom-script workspaces that did not run `scripts/bench.sh`,
    while enforcing the exact same E0 (`0-Byte Bit-Exact`) / E1 (`min_cos>=0.999`) + `>2x noise` gates,
    extracting 6-layer MLIR `topology_fingerprint` + compact `signature`, auto-syncing to the global KB,
    and auto-rebuilding `kb_portal.html`.

    `manifest_path` may contain either a single manifest object or `{"recipes": [ ... ]}`.
    """
    m_abs = os.path.abspath(manifest_path)
    if not os.path.isfile(m_abs):
        raise FileNotFoundError(f"Manifest file not found: {m_abs}")
    raw_doc = _read_json(m_abs)
    manifest_base = os.path.dirname(m_abs)

    if isinstance(raw_doc.get("recipes"), list):
        manifests = [x for x in raw_doc["recipes"] if isinstance(x, dict)]
    else:
        manifests = [raw_doc]
    if not manifests:
        raise RuntimeError(f"Manifest {m_abs} contains no recipe entries.")

    out_abs = os.path.abspath(out_dir)
    os.makedirs(out_abs, exist_ok=True)
    entries: List[Dict[str, Any]] = []

    for m in manifests:
        model_id = _safe_slug(m.get("model_id") or m.get("model_name") or "")
        if not model_id or model_id == "model":
            raise RuntimeError("Manifest missing required 'model_id'.")
        tier_l = str(m.get("tier") or "e0").strip().lower()
        backend = str(m.get("backend") or "qat_bc").strip()
        if backend != "qat_bc":
            raise RuntimeError(f"register-recipe currently supports backend='qat_bc', got '{backend}'")

        verdict_doc, base_us, cand_us, total_diff_bytes, min_cos = _validate_manifest_acceptance(
            manifest=m,
            tier_l=tier_l,
            allow_mock=allow_mock,
        )

        # Freeze minimal shared runtime (deduplicated across models in out_dir)
        runtime_digest = _stage_shared_runtime(
            out_dir=out_abs,
            equiv_skill_dir=m.get("qat_bc_equiv_skill_dir"),
            hpc_skill_dir=m.get("qat_bc_skill_dir"),
            backend=backend,
        )

        stem = f"{model_id}__{tier_l}"
        asset_rel_dir = f"assets/{stem}"
        asset_abs_dir = os.path.join(out_abs, "assets", stem)
        os.makedirs(asset_abs_dir, exist_ok=True)

        ws_dir = str(m.get("workspace_dir") or manifest_base)
        ws_abs = os.path.abspath(os.path.expanduser(ws_dir)) if ws_dir else manifest_base

        compile_opts = _load_dict_or_file(m.get("compile_opts") or m.get("compile_opts_file"), ws_abs)
        if "prebuilt_hbm" in compile_opts:
            compile_opts = {k: v for k, v in compile_opts.items() if k != "prebuilt_hbm"}
        if isinstance(m.get("explicit_env"), dict) and m["explicit_env"]:
            merged_env = dict(compile_opts.get("explicit_env") or {})
            merged_env.update({str(k): str(v) for k, v in m["explicit_env"].items()})
            compile_opts["explicit_env"] = merged_env
        _assert_no_hard_forbidden_envs(
            compile_opts.get("explicit_env"),
            tier=tier_l,
            model_id=model_id,
            allow_forbidden_env=allow_forbidden_env,
        )

        equiv_spec = _load_dict_or_file(m.get("equiv_spec") or m.get("equiv_spec_file"), ws_abs)
        hpc_recipe = _load_dict_or_file(m.get("hpc_recipe") or m.get("hpc_recipe_file"), ws_abs)
        if not hpc_recipe:
            hpc_recipe = {
                "backend": "qat_bc",
                "forbid_post_convert_bc_edit": True,
                "replace_index_type": bool(equiv_spec.get("replace_index_type", False)),
                "shared_nhwc_producers": [],
                "regions": [],
                "skip_regions": [],
            }

        with open(os.path.join(asset_abs_dir, "compile_opts.json"), "w", encoding="utf-8") as fh:
            json.dump(compile_opts, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(asset_abs_dir, "equiv_spec.json"), "w", encoding="utf-8") as fh:
            json.dump(equiv_spec, fh, indent=2, ensure_ascii=False)
        with open(os.path.join(asset_abs_dir, "hpc_recipe.json"), "w", encoding="utf-8") as fh:
            json.dump(hpc_recipe, fh, indent=2, ensure_ascii=False)

        patch_rel: Optional[str] = None
        patch_src = m.get("bc_patch_py")
        if isinstance(patch_src, str) and patch_src.strip():
            p_abs = patch_src if os.path.isabs(patch_src) else os.path.join(ws_abs, patch_src)
            if not os.path.isfile(p_abs):
                raise FileNotFoundError(f"Manifest bc_patch_py not found: {p_abs}")
            shutil.copy2(p_abs, os.path.join(asset_abs_dir, "bc_patch.py"))
            patch_rel = f"{asset_rel_dir}/bc_patch.py"
            equiv_spec.setdefault("enable_bc_patch", True)
            with open(os.path.join(asset_abs_dir, "equiv_spec.json"), "w", encoding="utf-8") as fh:
                json.dump(equiv_spec, fh, indent=2, ensure_ascii=False)

        stage1_enabled = any(
            bool(equiv_spec.get(k))
            for k in (
                "enable_bc_patch",
                "enable_redundancy_elim",
                "enable_cse",
                "enable_sibling_fusion",
                "enable_homog_separable_1d",
                "enable_f16_sat_clip_bypass",
                "enable_layernorm_pre_transpose",
                "enable_concat_flatten",
                "enable_zero_keepalive_reassoc",
                "enable_f16_mul_roundtrip_elim",
                "enable_token_2d_balance",
                "enable_channel_pad_align",
                "allow_e1_commute",
                "allow_e1_rmsnorm_fusion",
                "allow_e1_mixed_out_fq",
                "allow_e1_linear_shaping",
            )
        )
        stage3_pf_manifest: Optional[Dict[str, Any]] = None
        raw_pfir_m = _load_dict_or_file(m.get("pfir_spec") or m.get("pfir_spec_file"), ws_abs)
        if tier_l == "e0_pfir" or raw_pfir_m:
            norm_pfir_m = pfir_u.validate_pfir_spec(raw_pfir_m)
            if tier_l == "e0_pfir" and not pfir_u.has_active_pfir_pass(norm_pfir_m):
                raise RuntimeError(f"Manifest tier=e0_pfir requires an active pass in pfir_spec ({model_id})")
            if pfir_u.has_active_pfir_pass(norm_pfir_m):
                with open(os.path.join(asset_abs_dir, "pfir_spec.json"), "w", encoding="utf-8") as fh:
                    json.dump(norm_pfir_m, fh, indent=2, ensure_ascii=False)
                stage3_pf_manifest = {
                    "enabled": True,
                    "spec_file": f"{asset_rel_dir}/pfir_spec.json",
                    "anchor_pass": norm_pfir_m["anchor_pass"],
                    "requires_exact_toolchain_anchor": True,
                }

        pipeline_section: Dict[str, Any] = {
            "stage1_equiv": {
                "enabled": stage1_enabled,
                "spec_file": f"{asset_rel_dir}/equiv_spec.json",
                "patch_py": patch_rel,
            },
            "stage2_hpc_and_compile": {
                "recipe_file": f"{asset_rel_dir}/hpc_recipe.json",
                "compile_opts_file": f"{asset_rel_dir}/compile_opts.json",
                "enable_hpc": compile_opts.get("enable_hpc", True) is not False,
                "max_layer_group_size": compile_opts.get("max_layer_group_size"),
                "opt": int(compile_opts.get("opt", 2)),
                "balance": int(compile_opts.get("balance", 100)),
                "jobs_default": int(compile_opts.get("jobs") or 96),
                "explicit_env": dict(compile_opts.get("explicit_env") or {}),
            },
            "converted_snapshot_bc": None,
        }
        if stage3_pf_manifest is not None:
            pipeline_section["stage3_post_fold"] = stage3_pf_manifest

        raw_contract = m.get("contract")
        contract_in: Dict[str, Any] = raw_contract if isinstance(raw_contract, dict) else {}
        src_bc = str(contract_in.get("input_bc") or m.get("input_bc") or "").strip() or None
        if src_bc and not os.path.isabs(src_bc):
            src_bc = os.path.abspath(os.path.join(ws_abs, src_bc))
        src_bc_exists = bool(src_bc and os.path.isfile(src_bc))
        src_bc_sha = contract_in.get("input_bc_sha256") or (sha256_file(src_bc) if (src_bc_exists and src_bc) else None)
        bundled_bc_rel: Optional[str] = None
        if bundle_source_bc and src_bc_exists and src_bc:
            shutil.copy2(src_bc, os.path.join(asset_abs_dir, "model_qat.bc"))
            bundled_bc_rel = f"{asset_rel_dir}/model_qat.bc"

        ref_hbm = str(contract_in.get("ref_hbm") or m.get("ref_hbm") or "").strip() or None
        if ref_hbm and not os.path.isabs(ref_hbm):
            ref_hbm = os.path.abspath(os.path.join(ws_abs, ref_hbm))
        ref_hbm_exists = bool(ref_hbm and os.path.isfile(ref_hbm))
        ref_hbm_sha = contract_in.get("ref_hbm_sha256") or (sha256_file(ref_hbm) if (ref_hbm_exists and ref_hbm) else None)
        bundled_ref_rel: Optional[str] = None
        if bundle_ref_hbm and ref_hbm_exists and ref_hbm:
            shutil.copy2(ref_hbm, os.path.join(asset_abs_dir, "ref_deploy.hbm"))
            bundled_ref_rel = f"{asset_rel_dir}/ref_deploy.hbm"

        # Probe active toolchain and overlay manifest toolchain metadata if provided
        tc_probed = tp.probe_toolchain(include_pytorch=False)
        raw_tc = m.get("toolchain")
        tc_in: Dict[str, Any] = raw_tc if isinstance(raw_tc, dict) else {}
        tc_info = dict(tc_probed)
        for tk, tv in tc_in.items():
            if tv is not None and tv != "":
                tc_info[tk] = tv
        tc_info["runtime_digest"] = runtime_digest

        l2m_bytes: Optional[int] = None
        if contract_in.get("baseline_l2m_bytes") is not None:
            l2m_bytes = int(contract_in["baseline_l2m_bytes"])
        elif compile_opts.get("max_l2m_size") is not None:
            l2m_bytes = int(compile_opts["max_l2m_size"])
        elif compile_opts.get("max_l2m_mb") is not None:
            l2m_bytes = int(float(compile_opts["max_l2m_mb"]) * 1024 * 1024)

        acc = m["acceptance"]
        gain_pct = round(100.0 * (cand_us - base_us) / base_us, 2)
        exp_hbm_sha = acc.get("expected_hbm_sha256")
        exp_hbm_bytes = acc.get("expected_hbm_bytes")
        exp_hbm_path = acc.get("expected_hbm_path")
        if exp_hbm_path and os.path.isfile(str(exp_hbm_path)):
            if not exp_hbm_sha:
                exp_hbm_sha = sha256_file(str(exp_hbm_path))
            if not exp_hbm_bytes:
                exp_hbm_bytes = os.path.getsize(str(exp_hbm_path))

        topology_fp: Optional[Dict[str, Any]] = None
        compact_sig: Optional[Dict[str, Any]] = None
        if src_bc_exists and src_bc:
            try:
                topology_fp, compact_sig = tfp.extract_bc_topology_and_signature(src_bc)
            except Exception as exc:
                print(
                    f"[WARN] Skipped topology_fingerprint extraction for {src_bc}: {exc}",
                    file=sys.stderr,
                )

        hpc_region_prefixes, shared_nhwc_rules, equiv_active_passes = _extract_recipe_hints(
            equiv_spec=equiv_spec,
            hpc_recipe=hpc_recipe,
        )

        commit_sha = m.get("workspace_commit") or (_git_output(ws_abs, ["rev-parse", "HEAD"]) if os.path.isdir(ws_abs) else None)
        eff_ref = str(m.get("git_ref") or ("ako/e1-opt" if tier_l == "e1" else "ako-e0-sealed"))
        now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        recipe_doc: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_id": model_id,
            "tier": tier_l,
            "backend": backend,
            "exported_at_utc": now_utc,
            "source_provenance": {
                "workspace_dir": ws_abs,
                "workspace_commit": commit_sha,
                "git_ref": eff_ref,
                "forbid_post_convert_bc_edit": bool(m.get("forbid_post_convert_bc_edit", True)),
                "registration_mode": "manifest",
                "champion_label": acc.get("champion_label"),
            },
            "contract": {
                "chip": (eff_chip := str(contract_in.get("chip") or m.get("chip") or "J6P")),
                "march": (
                    contract_in.get("march")
                    or m.get("march")
                    or {
                        "j6h": "nash-h", "nash-h": "nash-h", "nash_h": "nash-h", "b30h": "nash-h",
                        "j6m": "nash-m", "nash-m": "nash-m", "nash_m": "nash-m", "b30g2": "nash-m",
                        "s6p": "nash-starry-p", "nash-starry-p": "nash-starry-p", "b30gua": "nash-starry-p",
                        "j6e": "nash-e", "nash-e": "nash-e", "b30g": "nash-e",
                    }.get(eff_chip.strip().lower(), "nash-p")
                ),
                "cores": list(contract_in.get("cores") or m.get("cores") or [0]),
                "input_bc_default": os.path.abspath(src_bc) if src_bc_exists and src_bc else src_bc,
                "input_bc_bundled": bundled_bc_rel,
                "input_bc_sha256": src_bc_sha,
                "input_bc_oe_uri": contract_in.get("input_bc_oe_uri") or m.get("oe_source_uri"),
                "topology_fingerprint": topology_fp,
                "ref_hbm_default": os.path.abspath(ref_hbm) if ref_hbm_exists and ref_hbm else ref_hbm,
                "ref_hbm_bundled": bundled_ref_rel,
                "ref_hbm_sha256": ref_hbm_sha,
                "baseline_l2m_bytes": l2m_bytes,
                "debug_info": compile_opts.get("debug"),
                "input_no_padding": bool(compile_opts.get("input_no_padding", False)),
                "output_no_padding": bool(compile_opts.get("output_no_padding", False)),
            },
            "toolchain": tc_info,
            "pipeline": pipeline_section,
            "acceptance": {
                "acceptance_status": verdict_doc["acceptance_status"],
                "verdict": verdict_doc["verdict"],
                "mock": bool(verdict_doc["is_mock"]),
                "board": acc.get("board"),
                "eval_seeds": list(acc.get("eval_seeds") or [101, 202, 303]),
                "baseline_median_us": base_us,
                "final_median_us": cand_us,
                "net_gain_pct": gain_pct,
                "e0_diff_bytes": total_diff_bytes,
                "min_cos": min_cos,
                "expected_hbm_sha256": exp_hbm_sha,
                "expected_hbm_bytes": exp_hbm_bytes,
            },
        }

        with open(os.path.join(asset_abs_dir, "acceptance_receipt.json"), "w", encoding="utf-8") as fh:
            json.dump(verdict_doc, fh, indent=2, ensure_ascii=False)
        resolved_json_rel = f"{asset_rel_dir}/recipe_resolved.json"
        with open(os.path.join(asset_abs_dir, "recipe_resolved.json"), "w", encoding="utf-8") as fh:
            json.dump(recipe_doc, fh, indent=2, ensure_ascii=False)

        _write_sha_manifest(asset_abs_dir, "ASSET_MANIFEST.sha256")

        yaml_path = os.path.join(out_abs, f"{stem}.yaml")
        with open(yaml_path, "w", encoding="utf-8") as fh:
            fh.write(_to_yaml(recipe_doc) + "\n")

        sh_path = os.path.join(out_abs, f"{stem}.sh")
        sh_body = _render_standalone_sh(
            model_id=model_id,
            tier=tier_l,
            backend=backend,
            recipe_rel_json=resolved_json_rel,
            default_python=str(tc_info.get("python_executable") or "python3"),
            default_pythonpath=str(tc_info.get("hbdk4_pythonpath_entry") or ""),
            acceptance_status=str(recipe_doc["acceptance"]["acceptance_status"]),
        )
        with open(sh_path, "w", encoding="utf-8") as fh:
            fh.write(sh_body)
        os.chmod(sh_path, os.stat(sh_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        entries.append(
            {
                "model_id": model_id,
                "tier": tier_l,
                "backend": backend,
                "march": recipe_doc["contract"]["march"],
                "chip": recipe_doc["contract"]["chip"],
                "exported_at_utc": now_utc,
                "yaml_path": os.path.basename(yaml_path),
                "script_path": os.path.basename(sh_path),
                "asset_dir": asset_rel_dir,
                "toolchain_digest": tc_info.get("toolchain_digest"),
                "hbdk4_version": tc_info.get("hbdk4_version"),
                "runtime_digest": runtime_digest,
                "input_bc_sha256": src_bc_sha,
                "topology_sha256": (topology_fp or {}).get("topology_sha256"),
                "expected_hbm_sha256": exp_hbm_sha,
                "baseline_median_us": base_us,
                "final_median_us": cand_us,
                "gain_pct": gain_pct,
                "mock": bool(recipe_doc["acceptance"]["mock"]),
                "acceptance_status": recipe_doc["acceptance"]["acceptance_status"],
                "hpc_region_prefixes": hpc_region_prefixes,
                "shared_nhwc_rules": shared_nhwc_rules,
                "equiv_active_passes": equiv_active_passes,
                "signature": compact_sig,
            }
        )

    index_path = os.path.join(out_abs, "index.json")
    final_entries: List[Dict[str, Any]] = list(entries)
    if merge and os.path.isfile(index_path):
        prev_doc = _read_json(index_path)
        final_entries = _merge_index_entries(prev_doc.get("recipes") or [], entries)

    tiers_summary: Dict[str, int] = {"e0": 0, "e1": 0}
    for e in final_entries:
        t = str(e.get("tier") or "e0")
        tiers_summary[t] = tiers_summary.get(t, 0) + 1

    index_doc: Dict[str, Any] = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "exported_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "out_dir": out_abs,
        "total_recipes": len(final_entries),
        "tiers_summary": tiers_summary,
        "recipes": final_entries,
    }
    _write_json_safe(index_path, index_doc)

    if sync_global_kb and not allow_mock:
        try:
            g_rep = _sync_accepted_entries_to_global_kb(
                src_out_dir=out_abs,
                exported_entries=entries,
                global_kb_dir=global_kb_dir,
            )
            if g_rep:
                index_doc["global_kb_sync"] = g_rep
            else:
                cfg = _kb_config.load_ako_config()
                canon_dir = str(cfg.get("canonical_oe_kb") or cfg.get("recipe_kb") or "").strip()
                is_direct_global = bool(
                    (canon_dir and out_abs == os.path.abspath(os.path.expanduser(canon_dir)))
                    or (global_kb_dir and out_abs == os.path.abspath(os.path.expanduser(global_kb_dir)))
                )
                if is_direct_global:
                    try:
                        import build_kb_portal as _build_kb_portal

                        p_rep = _build_kb_portal.build_kb_portal(kb_dir=out_abs, sync_mirror=False)
                        index_doc["portal_html"] = p_rep.get("out_html")
                    except Exception as p_exc:
                        print(f"[WARN] Auto-rebuild kb_portal.html skipped ({p_exc})", file=sys.stderr)

                mirror_dir = str(cfg.get("container_mirror_kb") or "").strip()
                if (
                    mirror_dir
                    and canon_dir
                    and out_abs == os.path.abspath(os.path.expanduser(canon_dir))
                    and os.path.abspath(os.path.expanduser(mirror_dir)) != out_abs
                ):
                    _kb_config.sync_local_mirror(out_abs, mirror_dir, include_heavy_sidecars=False, delete_stale=True)
                    index_doc["container_mirror_synced"] = os.path.abspath(os.path.expanduser(mirror_dir))
        except Exception as exc:
            print(f"[WARN] Auto-sync to global KB skipped ({exc})", file=sys.stderr)

    return index_doc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export zero-agent deterministic HBM reproduction recipes (<model>__<tier>.{yaml,sh} + index.json)."
    )
    ap.add_argument("--workspace", default=None, help="Single AKO workspace directory")
    ap.add_argument("--workspaces", default=None, help="Comma-separated list of AKO workspaces for batch export")
    ap.add_argument(
        "--from-manifest",
        default=None,
        help="Register verified E0/E1 winner(s) from a structured JSON manifest (for AIDI / hbdk-model-opt / custom workspaces)",
    )
    ap.add_argument("--e1-workspace", default=None, help="Optional separate E1 worktree directory (ako/e1-opt)")
    ap.add_argument("--e0-ref", default=None, help="Optional explicit Git ref for E0 solution snapshot (default: ako-e0-sealed if present)")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for self-contained recipes package (default: auto-resolved global KB when omitted or 'auto')",
    )
    ap.add_argument(
        "--tier",
        choices=("accepted", "e0", "e0_pfir", "e1", "all"),
        default="accepted",
        help="Which tier(s) to export (default: accepted — enforces hard gate PASS & non-mock)",
    )
    ap.add_argument("--allow-mock", action="store_true", default=False, help="Offline test only: accept MOCK=True trajectories")
    ap.add_argument("--bundle-source-bc", action="store_true", default=False, help="Copy model_qat.bc into assets/ for full offline archiving")
    ap.add_argument("--bundle-ref-hbm", action="store_true", default=False, help="Copy ref_deploy.hbm into assets/ for full offline archiving")
    ap.add_argument("--bundle-converted-bc", action="store_true", default=False, help="Copy model_convert.bc as converted_snapshot.bc to unlock REPRO_MODE=snapshot")
    ap.add_argument("--oe-source-uri", default=None, help="Optional OE-bucket dmpv2:// URI recorded in contract.input_bc_oe_uri")
    ap.add_argument(
        "--merge",
        action="store_true",
        default=False,
        help="Incrementally merge exported recipes into existing <out-dir>/index.json knowledge base (upsert by model_id+tier)",
    )
    ap.add_argument(
        "--no-global-kb",
        action="store_true",
        default=False,
        help="Do not automatically merge newly exported ACCEPTED non-mock recipes into the shared global KB",
    )
    ap.add_argument(
        "--allow-forbidden-env",
        action="store_true",
        default=False,
        help="Audit/migration only: allow exporting/registering legacy recipes containing HARD_FORBIDDEN_ENVS",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    eff_out_dir, kb_src = _kb_config.resolve_kb_path(args.out_dir, require_exists=False)
    eff_merge = bool(args.merge)
    if not args.out_dir or str(args.out_dir).strip().lower() == "auto":
        print(f"[KB] Resolved global KB output dir ({kb_src}): {eff_out_dir}", file=sys.stderr)
        eff_merge = True

    if args.from_manifest:
        idx = register_recipe_from_manifest(
            manifest_path=args.from_manifest,
            out_dir=eff_out_dir,
            allow_mock=args.allow_mock,
            bundle_source_bc=args.bundle_source_bc,
            bundle_ref_hbm=args.bundle_ref_hbm,
            merge=eff_merge,
            sync_global_kb=not bool(args.no_global_kb),
            allow_forbidden_env=bool(args.allow_forbidden_env),
        )
    else:
        ws_list: List[str] = []
        if args.workspace:
            ws_list.append(args.workspace)
        if args.workspaces:
            ws_list.extend(x.strip() for x in args.workspaces.split(",") if x.strip())
        if not ws_list:
            raise SystemExit("Provide --workspace <dir>, --workspaces <dir1,dir2,...>, or --from-manifest <manifest.json>")

        idx = export_recipes(
            workspaces=ws_list,
            out_dir=eff_out_dir,
            e1_workspace=args.e1_workspace,
            e0_ref=args.e0_ref,
            tier_filter=args.tier,
            allow_mock=args.allow_mock,
            bundle_source_bc=args.bundle_source_bc,
            bundle_ref_hbm=args.bundle_ref_hbm,
            bundle_converted_bc=args.bundle_converted_bc,
            oe_source_uri=args.oe_source_uri,
            merge=eff_merge,
            sync_global_kb=not bool(args.no_global_kb),
            allow_forbidden_env=bool(args.allow_forbidden_env),
        )
    print(
        f"Exported {idx['total_recipes']} recipe(s) {idx['tiers_summary']} -> "
        f"{os.path.join(os.path.abspath(eff_out_dir), 'index.json')}"
    )
    for rec in idx["recipes"]:
        print(
            f"  - {rec['script_path']}  tier={rec['tier']}  status={rec['acceptance_status']}  "
            f"hbdk4={rec.get('hbdk4_version')}  sha={str(rec.get('expected_hbm_sha256') or 'na')[:12]}"
        )
    if idx.get("global_kb_sync"):
        gs = idx["global_kb_sync"]
        print(
            f"[KB AUTO-SYNC] Merged {gs['synced_count']} accepted recipe(s) {gs['synced_models']} -> "
            f"{gs['global_kb_dir']} (total={gs['total_global_recipes']}, container_mirror={gs['container_mirror_synced']})"
        )
    elif idx.get("container_mirror_synced"):
        print(f"[KB AUTO-SYNC] Refreshed container mirror -> {idx['container_mirror_synced']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
