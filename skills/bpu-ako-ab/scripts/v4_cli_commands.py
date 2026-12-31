#!/usr/bin/env python3
"""AKO v4.5 Unified Top-Level User Interface (`v4_cli_commands.py`).

Exposes 7 cohesive, task-oriented verbs backed by `substrate/` (`agentic HBDK` >= 0.3.1) and `fabric/`:
  1. `onboard`     — Static IO / NV12 / Output-FQ / Baseline-L2M contract audit + KB 4-tier routing
                     + initialized workspace with locked baseline core & L2M contract.
  2. `diagnose`    — Unified 3-ledger (`DDR`/`L2M`/`Off-L1`) + HPM `>1 us` transition bubble matrix
                     + compiler capability introspection + L2 KB advice.
  3. `explore`     — Stage-locked `deep-explore` with `CompileFabric` (`local`/`aidi`/`lsf`),
                     pre-compile L2/contract hard guards, and automatic post-run KB distillation.
  4. `replay`      — Zero-agent deterministic replay (`python_hbdk4` & `frozen_hbdk_opt` dual engines).
  5. `consolidate` — LOO verification, recipe export/registration, L2 staging distillation & report.
  6. `kb`          — Unified KB operations (`status` / `sanitize` / `sync`).
  7. `gap-trackb`  — Verify live HBDK4 C++ anchors, extract minimal `lit` `.mlir` reproducer, and
                     emit non-b35ba dual-wheel AIDI + 3-Seed E0 regression manifest.

Hard Scope Invariants:
  - Multi-core partitioning / SoC multi-core scheduling (`schedule-soc`) is intentionally excluded.
  - `max_l2m_size` / L2M compile parameters are strictly locked to baseline (never searched).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import ako_contracts as _ac  # noqa: E402
import compiler_gap_packager as _cgp  # noqa: E402
import export_recipes as _exp  # noqa: E402
import kb_config as _kb_cfg  # noqa: E402
import l2_kb_advisor as _l2_adv  # noqa: E402
import recipe_matcher as _rm  # noqa: E402
from fabric.board_fabric import BoardFabric  # noqa: E402
from substrate.agentic_hbdk_bridge import (  # noqa: E402
    analyze_whitebox_diagnostics,
    audit_and_plan_io_alignment,
    probe_compiler_capabilities,
)
from substrate.kb_distiller import (  # noqa: E402
    distill_trials_to_staging,
    merge_distilled_cards_into_kb_index,
)
from substrate.trackb_reproducer import (  # noqa: E402
    build_release_wheel_regression_plan,
    extract_minimal_lit_reproducer,
    verify_hbdk_cpp_anchors,
)


def _write_or_print(payload: Dict[str, Any], out_json: Optional[str] = None) -> None:
    txt = json.dumps(payload, indent=2, ensure_ascii=False)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)


def _read_json_opt(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


_CHIP_DEFAULT_MARCH = {
    "J6P": "nash-p",
    "J6H": "nash-h",
    "J6M": "nash-m",
    "S6P": "nash-starry-p",
}


def _resolve_march_for_chip(chip: Optional[str], march: Optional[str]) -> str:
    """Derive default `march` from `chip` when `--march` is omitted or left at `nash-p` for J6H/J6M/S6P."""
    from fabric.board_fabric import _norm_chip  # noqa: E402

    norm_chip = _norm_chip(chip or "J6P")
    raw_march = str(march or "").strip()
    if not raw_march:
        return _CHIP_DEFAULT_MARCH.get(norm_chip, "nash-p")
    if raw_march.lower() == "nash-p" and norm_chip in ("J6H", "J6M", "S6P"):
        return _CHIP_DEFAULT_MARCH[norm_chip]
    return raw_march


def cmd_v4_onboard(args: argparse.Namespace) -> None:
    """Audit IO/NV12/Output-FQ/Locked-L2M contract, match global KB, and select profile-optimal board."""
    eff_march = _resolve_march_for_chip(args.chip, args.march)
    bc_meta = _read_json_opt(args.bc_meta_json) or {"inputs": [], "outputs": []}
    ref_meta = _read_json_opt(args.ref_meta_json)
    alignment = audit_and_plan_io_alignment(
        bc_meta=bc_meta,
        ref_hbm_meta=ref_meta,
        explicit_max_l2m_bytes=args.locked_l2m_bytes,
        chip=args.chip,
        march=eff_march,
    )

    kb_match: Optional[Dict[str, Any]] = None
    if args.bc and os.path.isfile(args.bc):
        try:
            kb_dir, _ = _kb_cfg.resolve_kb_path(args.kb, require_exists=True)
            kb_match = _rm.match_bc_against_kb(
                bc_path=args.bc,
                kb_path=kb_dir,
                march=eff_march,
                allow_e1=False,
                top_k=3,
            )
        except Exception as exc:
            kb_match = {"route": "COLD_START_AKO", "note": str(exc)}

    bf = BoardFabric()
    hbm_bytes = os.path.getsize(args.ref_hbm) if (args.ref_hbm and os.path.isfile(args.ref_hbm)) else 0
    board_prof = bf.select_best_board(
        chip=args.chip,
        hbm_size_bytes=hbm_bytes,
        preferred_ip=args.board,
        allow_shared=bool(args.allow_shared_board),
    )

    report = {
        "schema_version": "ako-v4-onboard-v1",
        "scope_policy": {
            "multicore_schemes": "excluded",
            "l2m_compile_params": "locked_to_baseline_contract",
        },
        "alignment": alignment,
        "kb_routing": kb_match,
        "selected_board": {
            "ip": board_prof.ip,
            "chip": board_prof.chip,
            "nic_mbps": board_prof.nic_mbps,
            "remote_workdir": board_prof.remote_workdir,
            "shared": board_prof.shared,
        },
    }
    _write_or_print(report, args.out_json)


def cmd_v4_diagnose(args: argparse.Namespace) -> None:
    """Run unified white-box 3-ledger + HPM transition bubbles + compiler capability + L2 advice."""
    hpm_events: List[Dict[str, Any]] = []
    if args.hpm_json and os.path.isfile(args.hpm_json):
        with open(args.hpm_json, encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, list):
            hpm_events = doc
        elif isinstance(doc, dict):
            hpm_events = list(doc.get("events") or doc.get("timeline") or [])

    whitebox = analyze_whitebox_diagnostics(
        perf_json_path=args.perf_json,
        hpm_events=hpm_events,
        freq_ghz=float(args.freq_ghz),
    )
    caps = probe_compiler_capabilities(compiler_root=args.compiler_root, build_dir=args.build_dir)
    l2_adv = _l2_adv.advise_from_l2_kb(
        kb_dir=args.kb,
        model_name=args.model,
        family=args.family,
        platform=args.chip,
        signals={"tier": "E0"},
    )
    _write_or_print(
        {
            "schema_version": "ako-v4-diagnose-v1",
            "whitebox": whitebox,
            "compiler_capabilities": {
                "agentic_hbdk_available": caps["agentic_hbdk_available"],
                "agentic_hbdk_version": caps["agentic_hbdk_version"],
                "capi_env_count": caps["capi_env_count"],
                "visibility_table_count": caps["visibility_table_count"],
                "search_space_exclusions": caps["search_space_exclusions"],
            },
            "l2_advice_summary": {
                "family": l2_adv.get("family"),
                "positive_card_count": len(l2_adv.get("positive_cards") or []),
                "guard_rule_count": len(l2_adv.get("guard_rules") or []),
            },
        },
        args.out_json,
    )


def cmd_v4_explore(args: argparse.Namespace) -> None:
    """Launch stage-locked `deep-explore` under strict baseline core & L2M lock."""
    from deep_explore.backends import CompileFabricWorkspaceBackend
    from deep_explore.runner import DeepExploreConfig, DeepExploreRunner
    import build_deep_explore_report as _bder

    plan_doc = _read_json_opt(os.path.join(os.path.abspath(args.workspace), "plan.json")) or {}
    locked_cores = list(plan_doc.get("cores") or [0])
    eff_chip = str(args.chip or plan_doc.get("chip") or "j6p").strip()
    eff_core_num = max(1, len(locked_cores))
    eff_allow_tr2 = bool(getattr(args, "allow_tight_retry_2", False))

    compile_backend = CompileFabricWorkspaceBackend(
        workspace=args.workspace,
        mode=args.compile_fabric,
        jobs=int(args.jobs),
        core_num=eff_core_num,
        chip=eff_chip,
        allow_tight_retry_2=eff_allow_tr2,
    )

    cfg = DeepExploreConfig(
        workspace=args.workspace,
        budget_hours=float(args.budget_hours),
        max_trials=int(args.max_trials),
        target_mac_pct=float(args.target_mac_pct),
        plateau_waves=int(args.plateau_waves),
        chip=eff_chip,
        core_num=eff_core_num,
        allow_shared_boards=bool(args.allow_shared_boards),
        enable_e1_stage=bool(args.enable_e1_stage),
        enable_post_fold=bool(args.enable_post_fold),
        compile_jobs=int(args.jobs),
        allow_tight_retry_2=eff_allow_tr2,
    )
    import inspect

    runner_params = inspect.signature(DeepExploreRunner.__init__).parameters
    if "compile_backend" in runner_params:
        summary = DeepExploreRunner(config=cfg, compile_backend=compile_backend).run()
    else:
        summary = DeepExploreRunner(config=cfg).run()
    out_html = args.out_html or os.path.join(os.path.abspath(args.workspace), "reports", "deep_explore_dashboard.html")
    _bder.generate_deep_explore_html(
        db_path=summary["db_path"],
        out_html=out_html,
        title=f"{os.path.basename(os.path.abspath(args.workspace))} · AKO v4.5 Explore",
        oe_bucket_dir=args.oe_bucket_dir,
    )
    _write_or_print(summary, args.out_json)


_G1_FIXED_POLLUTED_VARS: Tuple[str, ...] = (
    "LD_PRELOAD",
    "PYTHONSTARTUP",
    "PYTHONPATH",
    *_ac.KNOWN_BARE_COMPILER_ENVS,
)
_G1_POLLUTED_PREFIXES: Tuple[str, ...] = ("HBDK_", "DEV_", "XQENGINE_", "B30_")
_G1_WHITELIST_KEYS = _ac.PRESERVED_HOST_ENV_KEYS
EXIT_G1_STRICT_CLEAN_FAIL = 3


def _resolve_replay_recipe_and_root(
    raw_recipe: str,
    explicit_root: Optional[str],
) -> Tuple[str, str]:
    """Resolve `--recipe` (accepting `recipe_resolved.json`, `.yaml`, `.sh`, or `<model>__<tier>` slug)."""
    cand = os.path.expanduser(raw_recipe.strip())
    lower = cand.lower()
    if lower.endswith((".yaml", ".yml", ".sh")):
        abs_cand = os.path.abspath(cand)
        base_dir = explicit_root or os.path.dirname(abs_cand)
        stem = os.path.splitext(os.path.basename(abs_cand))[0]
        return os.path.abspath(os.path.join(base_dir, "assets", stem, "recipe_resolved.json")), os.path.abspath(base_dir)
    if os.path.sep not in cand and not os.path.exists(cand):
        kb_dir = os.path.abspath(explicit_root) if explicit_root else _kb_cfg.resolve_kb_path(require_exists=True)[0]
        return os.path.join(kb_dir, "assets", cand, "recipe_resolved.json"), kb_dir
    recipe_p = os.path.abspath(cand)
    recipes_root = os.path.abspath(explicit_root) if explicit_root else os.path.dirname(os.path.dirname(os.path.dirname(recipe_p)))
    return recipe_p, recipes_root


def _scrub_replay_host_env(base_env: Dict[str, str], strict_clean: bool) -> Tuple[Dict[str, str], List[str]]:
    """Apply Gate G1 host environment scrubbing identical to standalone `<model>__<tier>.sh`."""
    clean = dict(base_env)
    polluted: List[str] = []
    for k in _G1_FIXED_POLLUTED_VARS:
        if clean.get(k):
            polluted.append(k)
            clean.pop(k, None)
    for k in list(clean.keys()):
        if k in _G1_WHITELIST_KEYS:
            continue
        if k.startswith(_G1_POLLUTED_PREFIXES) and clean.get(k):
            polluted.append(k)
            clean.pop(k, None)
    if polluted:
        joined = " ".join(polluted)
        if strict_clean:
            print(
                f"[G1 FAIL] Undeclared host environment pollution detected under STRICT_CLEAN_ENV=1: {joined}",
                file=sys.stderr,
            )
            raise SystemExit(EXIT_G1_STRICT_CLEAN_FAIL)
        print(f"[G1 SCRUB] Cleared host environment variables: {joined}", file=sys.stderr)
    return clean, polluted


def _select_replay_python(recipe_doc: Dict[str, Any], raw_env: Dict[str, str], clean_env: Dict[str, str]) -> str:
    """Select target Python interpreter & PYTHONPATH for zero-agent replay."""
    tc = recipe_doc.get("toolchain") or {}
    eff_pypath = raw_env.get("HBDK_PYTHONPATH") or str(tc.get("hbdk4_pythonpath_entry") or "")
    if eff_pypath:
        clean_env["PYTHONPATH"] = eff_pypath
    user_py = raw_env.get("HBDK_PYTHON", "").strip()
    if user_py:
        return user_py
    if str(recipe_doc.get("engine") or "python_hbdk4") == "frozen_hbdk_opt":
        return sys.executable
    try:
        import importlib.util

        if importlib.util.find_spec("hbdk4") is not None:
            return sys.executable
    except Exception:
        pass
    bound_py = str(tc.get("python_executable") or "").strip()
    if bound_py and os.path.isfile(bound_py) and os.access(bound_py, os.X_OK):
        return bound_py
    return sys.executable


def cmd_v4_replay(args: argparse.Namespace) -> None:
    """Run zero-agent deterministic recipe replay (`python_hbdk4` or `frozen_hbdk_opt`)."""
    raw_env = dict(os.environ)
    strict_clean = bool(getattr(args, "strict_clean_env", False)) or raw_env.get("STRICT_CLEAN_ENV") == "1"
    clean_env, _ = _scrub_replay_host_env(raw_env, strict_clean=strict_clean)

    recipe_p, recipes_root = _resolve_replay_recipe_and_root(args.recipe, args.recipes_root)
    bundled_repro = os.path.join(recipes_root, "assets", "_shared_runtime", "repro_runner.py")
    repro_py = bundled_repro if os.path.isfile(bundled_repro) else os.path.join(_SCRIPTS_DIR, "repro_runner.py")

    recipe_doc = _read_json_opt(recipe_p) or {}
    py_bin = _select_replay_python(recipe_doc, raw_env, clean_env)

    cmd = [
        py_bin,
        repro_py,
        "--recipe-json",
        recipe_p,
        "--recipes-root",
        recipes_root,
        "--repro-mode",
        str(getattr(args, "repro_mode", None) or raw_env.get("REPRO_MODE") or "full"),
    ]
    eff_out = args.out_hbm
    eff_bc = args.model_bc or raw_env.get("MODEL_BC")
    eff_ref = args.ref_hbm or raw_env.get("REF_HBM")
    eff_cache = getattr(args, "cache_dir", None) or raw_env.get("CACHE_DIR")
    eff_work = getattr(args, "work_dir", None) or raw_env.get("WORK_DIR")
    eff_jobs = getattr(args, "jobs", None) or raw_env.get("JOBS")
    if eff_out:
        cmd.extend(["--out-hbm", os.path.abspath(eff_out)])
    if eff_bc:
        cmd.extend(["--model-bc", os.path.abspath(eff_bc)])
    if eff_ref:
        cmd.extend(["--ref-hbm", eff_ref])
    if eff_cache:
        cmd.extend(["--cache-dir", os.path.abspath(eff_cache)])
    if eff_work:
        cmd.extend(["--work-dir", os.path.abspath(eff_work)])
    if eff_jobs is not None and str(eff_jobs).strip():
        cmd.extend(["--jobs", str(int(eff_jobs))])
    if args.allow_toolchain_drift or raw_env.get("ALLOW_TOOLCHAIN_DRIFT") == "1":
        cmd.append("--allow-toolchain-drift")
    if getattr(args, "allow_topology_drift", False) or raw_env.get("ALLOW_TOPOLOGY_DRIFT") == "1":
        cmd.append("--allow-topology-drift")
    if args.dry_run:
        cmd.append("--dry-run")
    proc = subprocess.run(cmd, env=clean_env, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def cmd_v4_consolidate(args: argparse.Namespace, legacy_export_fn: Callable[[argparse.Namespace], None]) -> None:
    """Consolidate workspace: distill negative/failure L2 cards + export accepted winner to KB."""
    ws = os.path.abspath(args.workspace)
    db_path = os.path.join(ws, "state", "deep_explore.sqlite")
    distill_summary: Optional[Dict[str, Any]] = None
    if os.path.exists(db_path) or os.path.exists(db_path + ".json"):
        from deep_explore.checkpoint_store import CheckpointStore

        with CheckpointStore(db_path) as st:
            trials = st.list_trials()
            abls = [
                {"knob_name": a.get("knob_key"), "delta_us": a.get("delta_us"), "decision": "KEEP" if a.get("kept") else "DROP"}
                for a in st.list_ablations()
            ]
        plan = _read_json_opt(os.path.join(ws, "plan.json")) or {}
        distill_summary = distill_trials_to_staging(
            trials=trials,
            ablations=abls,
            staging_root=os.path.join(ws, "state", "kb_staging"),
            model_name=str(plan.get("model_name") or os.path.basename(ws)),
            family=str(plan.get("family") or "generic_bpu"),
            chip=str(plan.get("chip") or "j6p"),
        )
        if args.merge_l2_index and os.path.isfile(args.merge_l2_index):
            merge_distilled_cards_into_kb_index(args.merge_l2_index, distill_summary)

    if not args.distill_only:
        exp_ns = argparse.Namespace(
            workspace=ws,
            workspaces=None,
            e1_workspace=args.e1_workspace,
            e0_ref=None,
            out_dir=args.kb,
            tier="accepted",
            allow_mock=bool(args.allow_mock),
            bundle_source_bc=False,
            bundle_ref_hbm=False,
            bundle_converted_bc=False,
            oe_source_uri=None,
            merge=True,
            no_global_kb=bool(args.no_global_kb),
        )
        legacy_export_fn(exp_ns)

    _write_or_print({"workspace": ws, "distillation": distill_summary}, args.out_json)


def sanitize_kb_index_in_place(kb_dir: str) -> Dict[str, Any]:
    """Non-destructively mark `/tmp`/mock test pollution as `quarantined_test` and inverted E1s as `superseded`."""
    idx_path = os.path.join(os.path.abspath(kb_dir), "index.json")
    if not os.path.isfile(idx_path):
        raise FileNotFoundError(f"KB index.json not found: {idx_path}")
    with open(idx_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    raw_entries = list(doc.get("recipes") or [])
    quarantined: List[str] = []
    updated_entries: List[Dict[str, Any]] = []

    for entry in raw_entries:
        rec = dict(entry)
        rj_p = os.path.join(os.path.abspath(kb_dir), str(rec.get("asset_dir") or ""), "recipe_resolved.json")
        rj = _read_json_opt(rj_p)
        ok, reason = _exp.is_production_eligible_recipe(rec, resolved_doc=rj)
        if not ok and rec.get("status") != "quarantined_test":
            rec["status"] = "quarantined_test"
            rec["quarantine_reason"] = reason
            quarantined.append(f"{rec.get('model_id')}__{rec.get('tier')} ({reason})")
        else:
            rec.setdefault("status", "active")
        updated_entries.append(rec)

    merged = _exp._merge_index_entries([], updated_entries)
    superseded = [
        f"{r.get('model_id')}__{r.get('tier')} -> {r.get('superseded_by')}"
        for r in merged
        if r.get("status") == "superseded"
    ]
    doc["recipes"] = merged
    doc["total_recipes"] = len(merged)
    doc["active_recipes"] = sum(1 for r in merged if r.get("status") == "active")
    _exp._write_json_safe(idx_path, doc)
    return {
        "kb_dir": os.path.abspath(kb_dir),
        "total_entries": len(merged),
        "active_entries": doc["active_recipes"],
        "quarantined": quarantined,
        "superseded": superseded,
    }


def cmd_v4_kb(args: argparse.Namespace) -> None:
    """Unified KB management subcommand (`status` | `sanitize` | `sync` | `refresh-runtime`)."""
    kb_dir, src = _kb_cfg.resolve_kb_path(args.kb, require_exists=(args.action in ("sanitize", "refresh-runtime")))
    if args.action == "status":
        idx_p = os.path.join(kb_dir, "index.json")
        doc = _read_json_opt(idx_p) or {}
        recipes = doc.get("recipes") or []
        _write_or_print(
            {
                "kb_dir": kb_dir,
                "source": src,
                "total_recipes": len(recipes),
                "active_recipes": sum(1 for r in recipes if r.get("status", "active") == "active"),
                "inactive_recipes": [
                    {"id": f"{r.get('model_id')}__{r.get('tier')}", "status": r.get("status")}
                    for r in recipes
                    if r.get("status", "active") != "active"
                ],
            },
            args.out_json,
        )
    elif args.action == "sanitize":
        res = sanitize_kb_index_in_place(kb_dir)
        _write_or_print(res, args.out_json)
    elif args.action == "sync":
        res = _kb_cfg.sync_kb(direction=args.direction, local_dir=args.kb)
        _write_or_print(res, args.out_json)
    elif args.action == "refresh-runtime":
        rt_digest = _exp._stage_shared_runtime(kb_dir, None, None, "qat_bc")
        manifest_p = os.path.join(kb_dir, "assets", "_shared_runtime", "RUNTIME_MANIFEST.sha256")
        _write_or_print(
            {
                "kb_dir": kb_dir,
                "runtime_manifest": manifest_p,
                "runtime_digest": rt_digest,
            },
            args.out_json,
        )


def cmd_v4_gap_trackb(args: argparse.Namespace) -> None:
    """Verify HBDK4 C++ anchors, emit minimal `lit` reproducer, and generate wheel regression plan."""
    anchor_check: Optional[Dict[str, Any]] = None
    if args.hbdk_src_root:
        if args.gap_id in _cgp.GAP_TEMPLATES:
            anchors = _cgp.GAP_TEMPLATES[args.gap_id]["cpp_anchors"]
            anchor_check = verify_hbdk_cpp_anchors(args.hbdk_src_root, anchors)
        else:
            anchor_check = _cgp.verify_all_template_anchors(args.hbdk_src_root)

    os.makedirs(os.path.abspath(args.out_dir), exist_ok=True)
    lit_path = os.path.join(os.path.abspath(args.out_dir), f"{args.gap_id}.mlir")
    src_mlir: Optional[str] = None
    if args.source_mlir and os.path.isfile(args.source_mlir):
        with open(args.source_mlir, encoding="utf-8") as fh:
            src_mlir = fh.read()
    eff_march = _resolve_march_for_chip(getattr(args, "chip", None), args.march)
    lit_info = extract_minimal_lit_reproducer(
        out_mlir_path=lit_path,
        gap_id=args.gap_id,
        target_pass=args.target_pass,
        march=eff_march,
        source_mlir_text=src_mlir,
    )
    reg_plan = build_release_wheel_regression_plan(
        gap_id=args.gap_id,
        model_name=args.model_name,
        hbdk_repo_dir=args.hbdk_src_root or "~/hbdk_repo/src",
    )
    plan_path = os.path.join(os.path.abspath(args.out_dir), f"{args.gap_id}_regression_plan.json")
    with open(plan_path, "w", encoding="utf-8") as fh:
        json.dump(reg_plan, fh, indent=2, ensure_ascii=False)

    _write_or_print(
        {
            "gap_id": args.gap_id,
            "anchor_verification": anchor_check,
            "lit_reproducer": lit_info,
            "regression_plan_path": plan_path,
        },
        args.out_json,
    )


def register_v4_subcommands(
    sub: Any,
    *,
    legacy_export_fn: Callable[[argparse.Namespace], None],
) -> None:
    """Mount AKO v4.5 unified verbs onto `ako_unified_driver.py`'s `ArgumentParser`."""
    p_onb = sub.add_parser("onboard", help="AKO v4.5: Audit IO/NV12/Locked-L2M contract, route KB & select board")
    p_onb.add_argument("--bc", default=None, help="Pre-convert QAT .bc path")
    p_onb.add_argument("--ref-hbm", default=None, help="Reference .hbm path")
    p_onb.add_argument("--bc-meta-json", default=None, help="Optional pre-extracted BC IO metadata JSON")
    p_onb.add_argument("--ref-meta-json", default=None, help="Optional pre-extracted ref HBM metadata JSON")
    p_onb.add_argument("--locked-l2m-bytes", type=int, default=None, help="Explicit baseline L2M contract bytes")
    p_onb.add_argument("--chip", default="J6P")
    p_onb.add_argument("--march", default=None)
    p_onb.add_argument("--board", default=None)
    p_onb.add_argument("--allow-shared-board", action="store_true", default=False)
    p_onb.add_argument("--kb", default=None)
    p_onb.add_argument("--out-json", default=None)
    p_onb.set_defaults(func=cmd_v4_onboard)

    p_diag = sub.add_parser("diagnose", help="AKO v4.5: Unified 3-ledger + HPM bubbles + CAPI capabilities + L2 advice")
    p_diag.add_argument("--perf-json", default=None)
    p_diag.add_argument("--hpm-json", default=None)
    p_diag.add_argument("--compiler-root", default=None)
    p_diag.add_argument("--build-dir", default=None)
    p_diag.add_argument("--freq-ghz", type=float, default=1.5)
    p_diag.add_argument("--model", default=None)
    p_diag.add_argument("--family", default=None)
    p_diag.add_argument("--chip", default="J6P", help="Target chip (J6P / J6H / J6M / S6P; default: J6P)")
    p_diag.add_argument("--kb", default=None)
    p_diag.add_argument("--out-json", default=None)
    p_diag.set_defaults(func=cmd_v4_diagnose)

    p_exp = sub.add_parser("explore", help="AKO v4.5: Autonomous exploration (baseline core & L2M strictly locked)")
    p_exp.add_argument("--workspace", default=".")
    p_exp.add_argument("--compile-fabric", choices=("local", "aidi", "lsf"), default="local")
    p_exp.add_argument("--budget-hours", type=float, default=2.0)
    p_exp.add_argument("--max-trials", type=int, default=40)
    p_exp.add_argument("--target-mac-pct", type=float, default=55.0)
    p_exp.add_argument("--plateau-waves", type=int, default=3)
    p_exp.add_argument("--chip", default=None, help="Target chip override (default: inherit from <workspace>/plan.json, else j6p)")
    p_exp.add_argument("--allow-shared-boards", action="store_true", default=False)
    p_exp.add_argument("--enable-e1-stage", action="store_true", default=False)
    p_exp.add_argument("--enable-post-fold", action="store_true", default=False)
    p_exp.add_argument("--allow-tight-retry-2", action="store_true", default=False)
    p_exp.add_argument("--jobs", type=int, default=16)
    p_exp.add_argument("--out-html", default=None)
    p_exp.add_argument("--oe-bucket-dir", default=None)
    p_exp.add_argument("--out-json", default=None)
    p_exp.set_defaults(func=cmd_v4_explore)

    p_rpl = sub.add_parser("replay", help="AKO v4.5: Zero-agent replay (`python_hbdk4` & `frozen_hbdk_opt` dual engines)")
    p_rpl.add_argument("--recipe", required=True, help="Path to recipe_resolved.json, .yaml, .sh, or <model>__<tier>")
    p_rpl.add_argument("--recipes-root", default=None)
    p_rpl.add_argument("--out-hbm", default=None)
    p_rpl.add_argument("--model-bc", default=None)
    p_rpl.add_argument("--ref-hbm", default=None)
    p_rpl.add_argument("--repro-mode", choices=("full", "snapshot"), default=None)
    p_rpl.add_argument("--jobs", type=int, default=None)
    p_rpl.add_argument("--cache-dir", default=None)
    p_rpl.add_argument("--work-dir", default=None)
    p_rpl.add_argument("--allow-toolchain-drift", action="store_true", default=False)
    p_rpl.add_argument("--allow-topology-drift", action="store_true", default=False)
    p_rpl.add_argument("--strict-clean-env", action="store_true", default=False)
    p_rpl.add_argument("--dry-run", action="store_true", default=False)
    p_rpl.set_defaults(func=cmd_v4_replay)

    p_con = sub.add_parser("consolidate", help="AKO v4.5: Distill negative/LOO L2 cards & export accepted winner to KB")
    p_con.add_argument("--workspace", default=".")
    p_con.add_argument("--e1-workspace", default=None)
    p_con.add_argument("--kb", default=None)
    p_con.add_argument("--merge-l2-index", default=None)
    p_con.add_argument("--distill-only", action="store_true", default=False)
    p_con.add_argument("--allow-mock", action="store_true", default=False)
    p_con.add_argument("--no-global-kb", action="store_true", default=False)
    p_con.add_argument("--out-json", default=None)
    p_con.set_defaults(func=lambda a: cmd_v4_consolidate(a, legacy_export_fn))

    p_kb = sub.add_parser("kb", help="AKO v4.5: Unified KB lifecycle (`status` | `sanitize` | `sync` | `refresh-runtime`)")
    p_kb.add_argument("action", choices=("status", "sanitize", "sync", "refresh-runtime"))
    p_kb.add_argument("--kb", default=None)
    p_kb.add_argument("--direction", choices=("pull", "push"), default="pull")
    p_kb.add_argument("--out-json", default=None)
    p_kb.set_defaults(func=cmd_v4_kb)

    p_gtb = sub.add_parser("gap-trackb", help="AKO v4.5: Verify C++ anchors, extract minimal `lit` & wheel regression plan")
    p_gtb.add_argument("--gap-id", default="gap-seed-i16f-hilo-weight-reuse")
    p_gtb.add_argument("--target-pass", default="hbdk-fold-ddr-compose-subview")
    p_gtb.add_argument("--chip", default=None)
    p_gtb.add_argument("--march", default=None)
    p_gtb.add_argument("--model-name", default="model")
    p_gtb.add_argument("--hbdk-src-root", default=None)
    p_gtb.add_argument("--source-mlir", default=None)
    p_gtb.add_argument("--out-dir", required=True)
    p_gtb.add_argument("--out-json", default=None)
    p_gtb.set_defaults(func=cmd_v4_gap_trackb)
