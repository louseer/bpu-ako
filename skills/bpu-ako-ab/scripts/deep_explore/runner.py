#!/usr/bin/env python3
"""Multi-Stage Autonomous Optimization Runner (`deep-explore`) for AKO v3.5r2.

Executes Stage-Locked long-running optimization with durable SQLite checkpointing:
  - Stage 0: Measure/load baseline (`BASE`) from real workspace `solution/*.json` + signals.
  - Stage 1A (`STAGE_1A_EQUIV`): Evaluate pre-convert `d`-layer (`BC_EQUIV`) stack and LOCK
    the winning `.bc` equivalence spec before Stage 1B (`R-10` Stage-Locked Base).
  - Stage 1B (`STAGE_1B_PRESETS`): Fan out `b`-layer preset × `(lg, balance)` micro-grid on top
    of the locked Stage 1A base (preserving baseline `explicit_env` & toolchain binary filter).
  - Stage 2 (`STAGE_2_UCB1_MICROARCH`): Waterfall-weighted UCB1 exploration over `B4_MICROARCH_SPACE`.
  - Stage 3 (`STAGE_3_CROSSOVER_LOO`): Same-tier Orthogonal Crossover + sequential Leave-One-Out (LOO)
    ablation stripping both `NOOP_DEDUP` and zero-gain knobs without re-introducing dropped knobs.
  - Stage 4 (`STAGE_4_E1_OPT`, opt-in `--enable-e1-stage`): Evaluates canonical E1 SDPA/RMSNorm stack.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POST_FOLD_DIR = os.path.join(SCRIPT_DIR, "post_fold")
for _p in (SCRIPT_DIR, POST_FOLD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ako_contracts as ac  # noqa: E402
import compiler_presets as cp  # noqa: E402
import l2_kb_advisor as l2_adv  # noqa: E402
import pfir_forensics as pf_for  # noqa: E402
import pfir_ir_utils as pfir_u  # noqa: E402
import post_fold_driver as pf_drv  # noqa: E402
from substrate.agentic_hbdk_bridge import enforce_locked_compile_contract  # noqa: E402
from substrate.kb_distiller import distill_trials_to_staging  # noqa: E402
from deep_explore.backends import (  # noqa: E402
    BaseBoardEvalBackend,
    CompileArtifact,
    WorkspaceBenchBoardBackend,
    WorkspaceLocalCompileBackend,
    select_dedicated_boards,
)
from deep_explore.checkpoint_store import CheckpointStore, TrialSpec  # noqa: E402
from deep_explore.policy_engine import (  # noqa: E402
    SEVERE_REGRESSION_THRESHOLD_US,
    WaterfallUCB1Bandit,
    build_loo_ablation_specs,
    build_orthogonal_crossover_spec,
    build_pfir_loo_ablation_specs,
    filter_candidates_l1_pareto,
    write_l2_negative_draft_yaml,
)

MIN_PROMOTE_NOISE_MULT = 1.5
E1_MIN_COS_GATE = 0.999
TERMINAL_SKIP_STATUSES = ("DONE", "NOOP_DEDUP", "PARETO_PRUNED", "COMPILE_FAILED", "EVAL_FAILED", "BLOCKED_GUARD")
CANONICAL_EQUIV_SPEC_KEYS: Set[str] = {
    "enable_bc_patch",
    "patch_py",
    "enable_redundancy_elim",
    "fold_bounded_f16_clips",
    "sink_concat_const",
    "hoist_before_tile",
    "enable_cse",
    "cse_exclude_ops",
    "cse_exclude_mod_substrings",
    "enable_sibling_fusion",
    "fuse_conv",
    "fuse_linear",
    "protect_attention_qkv",
    "max_conv_out_channels",
    "max_linear_out_channels",
    "enable_homog_separable_1d",
    "enable_f16_sat_clip_bypass",
    "enable_layernorm_pre_transpose",
    "enable_concat_flatten",
    "enable_zero_keepalive_reassoc",
    "enable_warp_batch_fusion",
    "enable_f16_mul_roundtrip_elim",
    "enable_token_2d_balance",
    "enable_channel_pad_align",
    "allow_e1_linear_shaping",
    "allow_e1_commute",
    "allow_e1_rmsnorm_fusion",
    "allow_e1_mixed_out_fq",
    "e1_allow_mod_prefixes",
    "e1_deny_mod_prefixes",
    "e1_allow_mod_prefixes_by_pass",
    "e1_deny_mod_prefixes_by_pass",
    "replace_index_type",
    "verify_convert_preflight",
    "expected_max_hbtl",
    "applied_token_2d_prefixes",
    "notes",
}


def validate_equiv_spec_keys(
    equiv_spec: Mapping[str, Any],
    allowed_extra: Sequence[str] = (),
    *,
    tier: Optional[str] = None,
) -> None:
    allowed = CANONICAL_EQUIV_SPEC_KEYS | set(allowed_extra)
    unknown = sorted(set(equiv_spec.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unrecognized non-canonical equiv_spec keys: {unknown}")
    if tier is not None and ac.normalize_tier_for_env_gate(tier) == "E0":
        bad_e1 = sorted(k for k in ac.E1_ONLY_EQUIV_SPEC_KEYS if bool(equiv_spec.get(k)))
        if bad_e1:
            raise ValueError(f"E1-only equiv_spec keys forbidden under tier={tier}: {bad_e1}")


@dataclasses.dataclass(frozen=True)
class DeepExploreConfig:
    workspace: str
    budget_hours: float = 2.0
    max_trials: int = 40
    target_mac_pct: float = 55.0
    plateau_waves: int = 3
    chip: str = "j6p"
    core_num: int = 1
    allow_shared_boards: bool = False
    enable_e1_stage: bool = False
    enable_post_fold: bool = False
    compile_jobs: int = 16
    rebaseline_on_board_loss: bool = True
    allow_tight_retry_2: bool = False


def _read_json_if_exists(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data
    return {}


class DeepExploreRunner:
    """Deterministic multi-stage deep exploration engine."""

    def __init__(
        self,
        *,
        config: DeepExploreConfig,
        compile_backend: Optional[Any] = None,
        board_backend: Optional[BaseBoardEvalBackend] = None,
    ) -> None:
        self.cfg = config
        self.ws = os.path.abspath(config.workspace)
        self.state_dir = os.path.join(self.ws, "state")
        os.makedirs(self.state_dir, exist_ok=True)
        self.db_path = os.path.join(self.state_dir, "deep_explore.sqlite")
        self.store = CheckpointStore(self.db_path)
        self.compile_backend = compile_backend or WorkspaceLocalCompileBackend(
            self.ws,
            jobs=config.compile_jobs,
            core_num=config.core_num,
            chip=config.chip,
            allow_tight_retry_2=config.allow_tight_retry_2,
        )
        self.board_backend = board_backend or WorkspaceBenchBoardBackend(
            self.ws,
            chip=config.chip,
            allow_tight_retry_2=config.allow_tight_retry_2,
        )
        self.boards = select_dedicated_boards(chip=config.chip, allow_shared_boards=config.allow_shared_boards)
        if not self.boards:
            self.store.close()
            raise RuntimeError(f"No eligible boards found for chip={config.chip}")
        self._start_ts = time.time()
        self._probe_cache = os.path.join(self.state_dir, "compiler_env_probe.json")

    def _active_board_ip(self) -> str:
        """Pin to the active champion's board IP for strict same-board A/B comparison."""
        champ_id = self.store.get_state("champion_trial_id", "")
        if champ_id:
            row = self.store.get_trial(champ_id)
            if row and row.get("board_ip"):
                return str(row["board_ip"])
        return str(self.boards[0]["ip"])

    def _record_board_failover(self, event: Dict[str, Any]) -> None:
        raw = self.store.get_state("board_failovers_json", "[]")
        try:
            events = json.loads(raw) if raw else []
        except ValueError:
            events = []
        updated = [*events, event]
        self.store.set_state("board_failovers_json", json.dumps(updated, ensure_ascii=False))

    def _list_board_failovers(self) -> List[Dict[str, Any]]:
        raw = self.store.get_state("board_failovers_json", "[]")
        try:
            parsed = json.loads(raw) if raw else []
            return parsed if isinstance(parsed, list) else []
        except ValueError:
            return []

    def _measure_row_on_board(self, row: Mapping[str, Any], target_ip: str) -> Tuple[TrialSpec, Any, Dict[str, Any]]:
        """Measure `row` on `target_ip` in memory WITHOUT mutating SQLite checkpoint yet."""
        row_spec = self._spec_from_row(row)
        if hasattr(self.board_backend, "register_spec"):
            self.board_backend.register_spec(row_spec)  # type: ignore[attr-defined]
        ev = self.board_backend.measure_single(row_spec.trial_id, target_ip, spec=row_spec)
        staged = {
            **dict(row),
            "board_ip": ev.board_ip,
            "board_median_us": ev.median_us,
            "board_noise_us": ev.noise_us,
            "diff_bytes": ev.diff_bytes,
            "min_cos": ev.min_cos,
            "ddr_ratio": ev.ddr_ratio,
            "mac_util_pct": ev.mac_util_pct,
            "waterfall_factors": ev.waterfall_factors_us,
        }
        return row_spec, ev, staged

    def _commit_rebaselined_row(self, row: Mapping[str, Any], row_spec: TrialSpec, ev: Any) -> Dict[str, Any]:
        self.store.upsert_trial(
            row_spec,
            status="DONE",
            hbm_path=row.get("hbm_path"),
            hbm_sha256=row.get("hbm_sha256"),
            tmp7_cycles=float(row.get("tmp7_cycles") or 0.0),
            off_l1_bytes=int(row.get("off_l1_bytes") or 0),
            sync_op_count=int(row.get("sync_op_count") or 0),
            critical_bubble_cycles=float(row.get("critical_bubble_cycles") or 0.0),
            board_ip=ev.board_ip,
            board_median_us=ev.median_us,
            board_noise_us=ev.noise_us,
            diff_bytes=ev.diff_bytes,
            min_cos=ev.min_cos,
            ddr_ratio=ev.ddr_ratio,
            mac_util_pct=ev.mac_util_pct,
            paired_recheck=bool(row.get("paired_recheck")),
            waterfall_factors=ev.waterfall_factors_us,
        )
        return self.store.get_trial(row_spec.trial_id) or dict(row)

    def _rebaseline_row_on_board(self, row: Mapping[str, Any], target_ip: str) -> Dict[str, Any]:
        row_spec, ev, _ = self._measure_row_on_board(row, target_ip)
        return self._commit_rebaselined_row(row, row_spec, ev)

    def _try_failover_eval(
        self,
        *,
        spec: TrialSpec,
        failed_ip: str,
        primary_err: str,
    ) -> Optional[Tuple[Any, Dict[str, Any]]]:
        """Fail over to a healthy peer board, staging rebaseline in memory until `spec` eval succeeds."""
        alt_ips = [str(b["ip"]) for b in self.boards if str(b["ip"]) != failed_ip]
        for alt_ip in alt_ips:
            try:
                base_row = self.store.get_trial("BASE")
                champ_before = self._champion_row()
                old_champ_us = float(champ_before["board_median_us"])
                staged_base: Optional[Tuple[Mapping[str, Any], TrialSpec, Any]] = None
                if base_row and str(base_row["trial_id"]) != str(champ_before["trial_id"]):
                    b_spec, b_ev, _ = self._measure_row_on_board(base_row, alt_ip)
                    staged_base = (base_row, b_spec, b_ev)
                champ_spec, champ_ev, champ_staged = self._measure_row_on_board(champ_before, alt_ip)
                ev = self.board_backend.evaluate_with_grey_zone_recheck(
                    cand_trial_id=spec.trial_id,
                    champ_trial_id=str(champ_staged["trial_id"]),
                    champ_median_us=float(champ_staged["board_median_us"]),
                    champ_noise_us=float(champ_staged["board_noise_us"] or 1.0),
                    board_ip=alt_ip,
                    cand_spec=spec,
                    champ_spec=champ_spec,
                )
                # Commit staged rebaseline & failover audit ONLY after alt_ip eval succeeds (CO-09).
                if staged_base is not None:
                    self._commit_rebaselined_row(*staged_base)
                champ_reanchored = self._commit_rebaselined_row(champ_before, champ_spec, champ_ev)
                self._record_board_failover(
                    {
                        "from_board": failed_ip,
                        "to_board": alt_ip,
                        "trigger_trial": spec.trial_id,
                        "rebaselined_champion": str(champ_reanchored["trial_id"]),
                        "old_champion_us": old_champ_us,
                        "new_champion_us": float(champ_reanchored["board_median_us"]),
                        "reason": primary_err,
                    }
                )
                return ev, champ_reanchored
            except Exception as alt_exc:
                print(
                    f"[deep-explore WARN] Failover attempt on {alt_ip} failed: {type(alt_exc).__name__}: {alt_exc}",
                    file=sys.stderr,
                )
        return None

    def _budget_exhausted(self) -> bool:
        elapsed_h = (time.time() - self._start_ts) / 3600.0
        done_cnt = len(self.store.list_trials())
        return elapsed_h >= self.cfg.budget_hours or done_cnt >= self.cfg.max_trials

    def _champion_row(self) -> Dict[str, Any]:
        champ_id = self.store.get_state("champion_trial_id", "BASE")
        row = self.store.get_trial(champ_id)
        if not row:
            raise RuntimeError(f"Champion trial '{champ_id}' missing from checkpoint store")
        return row

    def _champion_row_for_tier(self, allowed_tiers: Tuple[str, ...] = ("E0",)) -> Dict[str, Any]:
        """Return the active champion pinned to `allowed_tiers` so E1/E0_PFIR resume cannot leak into E0 stages."""
        allowed_u = {str(t).strip().upper() for t in allowed_tiers}
        cur = self._champion_row()
        if str(cur.get("tier") or "E0").strip().upper() in allowed_u:
            return cur
        for state_key in ("stage3_pre_convert_champion", "stage1a_locked_champion"):
            tid = str(self.store.get_state(state_key, "") or "")
            if tid:
                cand = self.store.get_trial(tid)
                if cand and str(cand.get("tier") or "E0").strip().upper() in allowed_u:
                    return cand
        done_tier = [
            r for r in self.store.list_trials()
            if r.get("status") == "DONE"
            and r.get("board_median_us") is not None
            and str(r.get("tier") or "E0").strip().upper() in allowed_u
            and self._passes_accuracy_gate(str(r.get("tier") or "E0"), r.get("diff_bytes"), r.get("min_cos"))
        ]
        if done_tier:
            done_tier.sort(key=lambda r: float(r["board_median_us"]))
            return done_tier[0]
        base = self.store.get_trial("BASE")
        return base if base is not None else cur

    def _spec_from_row(self, row: Mapping[str, Any]) -> TrialSpec:
        raw_pf = row.get("pfir_spec")
        return TrialSpec(
            trial_id=str(row["trial_id"]),
            stage=str(row["stage"]),
            family=str(row["family"]),
            tier=str(row["tier"]),
            parent_trial_id=str(row["parent_trial_id"]),
            equiv_spec=dict(row["equiv_spec"]),
            hpc_recipe=dict(row["hpc_recipe"]),
            compile_opts=dict(row["compile_opts"]),
            description=str(row.get("description") or ""),
            pfir_spec=dict(raw_pf) if isinstance(raw_pf, Mapping) else None,
        )

    def _passes_accuracy_gate(self, tier: str, diff_bytes: Optional[int], min_cos: Optional[float]) -> bool:
        if diff_bytes is None or min_cos is None:
            return False
        if tier.strip().upper() in ("E0", "E0_PFIR"):
            return int(diff_bytes) == 0
        return float(min_cos) >= E1_MIN_COS_GATE

    def _load_workspace_signals(self) -> Dict[str, Any]:
        """Extract genuine model signals from workspace scan/plan/compile_opts files."""
        scan_doc = _read_json_if_exists(os.path.join(self.state_dir, "qat_scan_report.json"))
        equiv_doc = _read_json_if_exists(os.path.join(self.state_dir, "qat_equiv_scan_report.json"))
        plan_doc = _read_json_if_exists(os.path.join(self.ws, "plan.json"))
        sol_opts = _read_json_if_exists(os.path.join(self.ws, "solution", "compile_opts.json"))
        prof_cands = sorted(glob.glob(os.path.join(self.ws, "trajectory", "*baseline*", "prof_summary.json")))
        prof_doc = _read_json_if_exists(prof_cands[-1]) if prof_cands else {}

        l2m_mb: Optional[float] = None
        chip_lo = str(plan_doc.get("chip") or self.cfg.chip or "j6p").strip().lower()
        is_no_l2m_chip = (
            chip_lo in ("j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2")
            or (plan_doc.get("whole_chip_l2m_mb") is not None and float(plan_doc["whole_chip_l2m_mb"]) <= 0.0)
        )
        if is_no_l2m_chip:
            l2m_mb = 0.0
        else:
            for src in (sol_opts, scan_doc, plan_doc):
                for k in ("max_l2m_mb", "baseline_l2m_mb", "l2m_mb"):
                    if src.get(k) is not None:
                        l2m_mb = float(src[k])
                        break
                if l2m_mb is not None:
                    break

        sigs = cp.extract_model_signals(
            scan_doc=scan_doc,
            equiv_scan_doc=equiv_doc,
            prof_summary=prof_doc,
            baseline_l2m_mb=l2m_mb,
            core_num=self.cfg.core_num,
        )
        sigs["chip"] = str(plan_doc.get("chip") or self.cfg.chip or "j6p").strip()
        sigs["family"] = str(plan_doc.get("family") or scan_doc.get("family") or "")
        if sol_opts.get("max_layer_group_size") is not None:
            sigs["max_layer_group_size"] = int(sol_opts["max_layer_group_size"])
        return sigs

    def _compile_wave_isolated(self, pending: Sequence[TrialSpec]) -> Tuple[List[CompileArtifact], Dict[str, str]]:
        """Compile each pending trial with per-arm fault isolation so one bad knob never kills a wave."""
        if hasattr(self.compile_backend, "compile_batch_safe"):
            arts_s, errs_s = self.compile_backend.compile_batch_safe(pending)
        else:
            arts_s = []
            errs_s = {}
            for s in pending:
                try:
                    arts_s.extend(self.compile_backend.compile_batch([s]))
                except Exception as exc:
                    errs_s[s.trial_id] = f"{type(exc).__name__}: {exc}"
        produced = {a.trial_id for a in arts_s}
        for s in pending:
            if s.trial_id not in produced and s.trial_id not in errs_s:
                errs_s[s.trial_id] = "RuntimeError: compile_batch returned no artifact"
        return arts_s, errs_s

    def _eval_single_board_survivor(self, spec: TrialSpec, art: CompileArtifact) -> bool:
        """Evaluate one Pareto-surviving artifact on board and return True if promoted to champion."""
        champ = self._champion_row()
        champ_spec = self._spec_from_row(champ)
        if hasattr(self.board_backend, "register_spec"):
            self.board_backend.register_spec(champ_spec)  # type: ignore[attr-defined]
            self.board_backend.register_spec(spec)  # type: ignore[attr-defined]

        board_ip = self._active_board_ip()
        self.store.upsert_trial(
            spec, status="BOARD_EVAL", hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256, board_ip=board_ip
        )
        try:
            ev = self.board_backend.evaluate_with_grey_zone_recheck(
                cand_trial_id=spec.trial_id,
                champ_trial_id=str(champ["trial_id"]),
                champ_median_us=float(champ["board_median_us"]),
                champ_noise_us=float(champ["board_noise_us"] or 1.0),
                board_ip=board_ip,
                cand_spec=spec,
                champ_spec=champ_spec,
            )
        except Exception as exc:
            err_txt = f"{type(exc).__name__}: {exc}"
            recovered = (
                self._try_failover_eval(spec=spec, failed_ip=board_ip, primary_err=err_txt)
                if self.cfg.rebaseline_on_board_loss
                else None
            )
            if recovered is None:
                print(f"[deep-explore WARN] Board eval failed for {spec.trial_id} on {board_ip}: {err_txt}", file=sys.stderr)
                self.store.upsert_trial(
                    spec, status="EVAL_FAILED", hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256,
                    board_ip=board_ip, error_msg=err_txt,
                )
                return False
            ev, champ = recovered

        self.store.upsert_trial(
            spec, status="DONE", hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256,
            tmp7_cycles=art.tmp7_cycles, off_l1_bytes=art.off_l1_bytes,
            sync_op_count=art.sync_op_count, critical_bubble_cycles=art.critical_bubble_cycles,
            board_ip=ev.board_ip, board_median_us=ev.median_us, board_noise_us=ev.noise_us,
            diff_bytes=ev.diff_bytes, min_cos=ev.min_cos, ddr_ratio=ev.ddr_ratio,
            mac_util_pct=ev.mac_util_pct, paired_recheck=ev.paired_recheck_used,
            waterfall_factors=ev.waterfall_factors_us,
        )
        parent_us = float(champ["board_median_us"])
        regression_us = float(ev.median_us) - parent_us
        if regression_us >= SEVERE_REGRESSION_THRESHOLD_US:
            draft_id, yaml_p = write_l2_negative_draft_yaml(
                out_dir=os.path.join(self.state_dir, "l2_drafts"),
                trial_id=spec.trial_id, spec=spec,
                regression_us=regression_us, parent_us=parent_us, cand_us=ev.median_us,
            )
            self.store.record_l2_draft(draft_id, spec.trial_id, regression_us, yaml_p, spec.description or spec.family)

        gain_us = parent_us - float(ev.median_us)
        eff_thresh = MIN_PROMOTE_NOISE_MULT * max(float(champ["board_noise_us"] or 1.0), float(ev.noise_us), 1.0)
        if self._passes_accuracy_gate(spec.tier, ev.diff_bytes, ev.min_cos) and gain_us > eff_thresh:
            self.store.set_state("champion_trial_id", spec.trial_id)
            return True
        return False

    def _evaluate_wave(self, specs: Sequence[TrialSpec]) -> bool:
        """Pre-filter via locked contract + L2 guards, compile with isolation, L1 Pareto filter, and board eval."""
        base_row = self.store.get_trial("BASE")
        base_opts = (base_row.get("compile_opts") or {}) if base_row else {}
        base_extra_keys = tuple((base_row.get("equiv_spec") or {}).keys()) if base_row else ()
        signals = self._load_workspace_signals()
        l2_advice = l2_adv.advise_from_l2_kb(platform=self.cfg.chip, signals=signals)

        pending: List[TrialSpec] = []
        for s in specs:
            if self._budget_exhausted():
                break
            existing = self.store.get_trial(s.trial_id)
            if existing and existing["status"] in TERMINAL_SKIP_STATUSES:
                continue
            validate_equiv_spec_keys(s.equiv_spec, allowed_extra=base_extra_keys, tier=s.tier)
            _, contract_viols = enforce_locked_compile_contract(s.compile_opts, base_opts)
            if contract_viols:
                msg = "; ".join(contract_viols)
                self.store.upsert_trial(s, status="BLOCKED_GUARD", error_msg=msg)
                continue
            eff_allow_tr2 = bool(self.cfg.allow_tight_retry_2 or s.allow_tight_retry_2)
            kept_steps, blocked_steps = l2_adv.filter_steps_with_l2_guards(
                [
                    {
                        "name": s.trial_id,
                        "tier": s.tier,
                        "compile_opts_patch": s.compile_opts,
                        "allow_tight_retry_2": eff_allow_tr2,
                    }
                ],
                l2_advice,
                signals=signals,
                allow_tight_retry_2=eff_allow_tr2,
            )
            if blocked_steps and not kept_steps:
                msg = str(blocked_steps[0].get("blocked_reason") or "blocked_by_l2_guard")
                self.store.upsert_trial(s, status="BLOCKED_GUARD", error_msg=msg)
                continue
            self.store.upsert_trial(s, status="COMPILING")
            pending.append(s)

        if not pending:
            return False

        artifacts, compile_errors = self._compile_wave_isolated(pending)
        spec_by_id = {s.trial_id: s for s in pending}
        for failed_id, err_txt in compile_errors.items():
            print(f"[deep-explore WARN] Compile failed for {failed_id}: {err_txt}", file=sys.stderr)
            self.store.upsert_trial(spec_by_id[failed_id], status="COMPILE_FAILED", error_msg=err_txt)

        if not artifacts:
            return False

        art_by_id = {a.trial_id: a for a in artifacts}
        survivors, decisions = filter_candidates_l1_pareto(
            artifacts, known_hbm_shas=self.store.known_hbm_shas()
        )
        surv_set = {a.trial_id for a in survivors}

        for s in pending:
            if s.trial_id in art_by_id and s.trial_id not in surv_set:
                art = art_by_id[s.trial_id]
                self.store.upsert_trial(
                    s, status=decisions[s.trial_id], hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256,
                    tmp7_cycles=art.tmp7_cycles, off_l1_bytes=art.off_l1_bytes,
                    sync_op_count=art.sync_op_count, critical_bubble_cycles=art.critical_bubble_cycles,
                )

        promoted_any = False
        for s in pending:
            if s.trial_id in surv_set:
                if self._eval_single_board_survivor(s, art_by_id[s.trial_id]):
                    promoted_any = True
        return promoted_any

    def _ensure_stage0_baseline(self) -> None:
        if self.store.get_trial("BASE"):
            return
        sol_dir = os.path.join(self.ws, "solution")
        eq_init = _read_json_if_exists(os.path.join(sol_dir, "qat_bc_equiv_spec.json"))
        rec_init = _read_json_if_exists(os.path.join(sol_dir, "qat_bc_recipe.json")) or {
            "backend": "qat_bc", "forbid_post_convert_bc_edit": True, "regions": [],
        }
        opts_init = _read_json_if_exists(os.path.join(sol_dir, "compile_opts.json")) or {
            "balance": 100, "max_layer_group_size": 36, "explicit_env": {},
        }
        opts_init.setdefault("explicit_env", {})
        base_viols, clean_base_env = cp.validate_explicit_env(
            opts_init.get("explicit_env") or {},
            tier="E0",
            allow_tight_retry_2=self.cfg.allow_tight_retry_2,
        )
        hard_base_viols = [v for v in base_viols if str(v.get("severity") or "").upper() == "HARD_BLOCK"]
        if hard_base_viols:
            reasons = "; ".join(f"{v['env']}={v['value']} ({v['reason']})" for v in hard_base_viols)
            raise ValueError(f"Stage-0 BASE compile_opts.json violates HARD_BLOCK env guards: {reasons}")
        opts_init = {**opts_init, "explicit_env": clean_base_env}

        base_spec = TrialSpec(
            trial_id="BASE", stage="STAGE_0_BASELINE", family="baseline", tier="E0",
            parent_trial_id="ROOT", equiv_spec=eq_init, hpc_recipe=rec_init,
            compile_opts=opts_init, description="Reference E0 baseline",
            allow_tight_retry_2=self.cfg.allow_tight_retry_2,
        )
        art = self.compile_backend.compile_batch([base_spec])[0]
        if hasattr(self.board_backend, "register_spec"):
            self.board_backend.register_spec(base_spec)  # type: ignore[attr-defined]
        ev = None
        last_err: Optional[Exception] = None
        for b in self.boards:
            cand_ip = str(b["ip"])
            try:
                ev = self.board_backend.measure_single("BASE", cand_ip, spec=base_spec)
                break
            except Exception as exc:
                last_err = exc
                print(f"[deep-explore WARN] Stage-0 baseline failed on {cand_ip}: {exc}", file=sys.stderr)
        if ev is None:
            raise RuntimeError(f"All eligible boards failed Stage-0 baseline; last error: {last_err}")
        self.store.upsert_trial(
            base_spec, status="DONE", hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256,
            tmp7_cycles=art.tmp7_cycles, off_l1_bytes=art.off_l1_bytes,
            sync_op_count=art.sync_op_count, critical_bubble_cycles=art.critical_bubble_cycles,
            board_ip=ev.board_ip, board_median_us=ev.median_us, board_noise_us=ev.noise_us,
            diff_bytes=ev.diff_bytes, min_cos=ev.min_cos, ddr_ratio=ev.ddr_ratio,
            mac_util_pct=ev.mac_util_pct, waterfall_factors=ev.waterfall_factors_us,
        )
        self.store.set_state("champion_trial_id", "BASE")

    def _run_stage1a_equiv_lock(self) -> None:
        champ = self._champion_row_for_tier(("E0",))
        base_eq = copy.deepcopy(champ["equiv_spec"])
        s1a_specs = [
            TrialSpec(
                trial_id="S1A_CSE_REDUND", stage="STAGE_1A_EQUIV", family="d_equiv", tier="E0",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec={**base_eq, "enable_cse": True, "enable_redundancy_elim": True},
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts=copy.deepcopy(champ["compile_opts"]),
                description="Stage 1A E0 CSE + Redundancy Elim",
                allow_tight_retry_2=self.cfg.allow_tight_retry_2,
            ),
            TrialSpec(
                trial_id="S1A_FULL_EQUIV", stage="STAGE_1A_EQUIV", family="d_equiv", tier="E0",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec={**base_eq, "enable_cse": True, "enable_redundancy_elim": True, "enable_sibling_fusion": True},
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts=copy.deepcopy(champ["compile_opts"]),
                description="Stage 1A E0 CSE + Redundancy + Sibling Fusion",
                allow_tight_retry_2=self.cfg.allow_tight_retry_2,
            ),
        ]
        self._evaluate_wave(s1a_specs)
        s1a_champ_id = str(self._champion_row_for_tier(("E0",))["trial_id"])
        self.store.set_state("stage1a_locked_champion", s1a_champ_id)
        # AKO v4.5: retain Top-2 Pareto BC beam (BASE + best passing equiv BC) for downstream Stage-4 crossover
        beam_ids = [s1a_champ_id]
        if "BASE" not in beam_ids:
            beam_ids.append("BASE")
        self.store.set_state("stage1a_bc_beam", json.dumps(beam_ids[:2]))

    def _run_stage1b_preset_grid(self) -> None:
        champ = self._champion_row_for_tier(("E0",))
        signals = self._load_workspace_signals()
        probe = cp.probe_supported_compiler_envs(cache_json=self._probe_cache)
        presets = cp.build_compiler_preset_envs(
            signals=signals,
            preset_mode="auto",
            tier="E0",
            probe_result=probe,
            chip=self.cfg.chip,
        )
        base_opts = copy.deepcopy(champ["compile_opts"])
        base_env = dict(base_opts.get("explicit_env") or {})
        grid = [
            ("S1B_B1_LG60_BAL100", "b_preset_b1", 60, 100, presets["b1"]),
            ("S1B_FULL_LG60_BAL100", "b_preset_full", 60, 100, presets["b1_b2_b3"]),
            ("S1B_FULL_LG60_BAL90", "b_preset_full", 60, 90, presets["b1_b2_b3"]),
            ("S1B_FULL_LG36_BAL90", "b_preset_full", 36, 90, presets["b1_b2_b3"]),
        ]
        specs: List[TrialSpec] = []
        for tid, fam, lg, bal, env_d in grid:
            merged_env, _ = cp.resolve_pairwise_env_mutexes({**base_env, **env_d}, core_num=self.cfg.core_num)
            _, clean_env = cp.validate_explicit_env(
                merged_env, tier="E0", allow_tight_retry_2=self.cfg.allow_tight_retry_2
            )
            specs.append(
                TrialSpec(
                    trial_id=tid, stage="STAGE_1B_PRESETS", family=fam, tier="E0",
                    parent_trial_id=str(champ["trial_id"]),
                    equiv_spec=copy.deepcopy(champ["equiv_spec"]),
                    hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                    compile_opts={**base_opts, "max_layer_group_size": lg, "balance": bal, "explicit_env": clean_env},
                    description=f"Stage 1B {fam} lg={lg} bal={bal}",
                    allow_tight_retry_2=self.cfg.allow_tight_retry_2,
                )
            )
        self._evaluate_wave(specs)

    def _run_stage2_ucb1_microarch(self) -> None:
        base_us = float((self.store.get_trial("BASE") or self._champion_row_for_tier(("E0",)))["board_median_us"])
        signals = self._load_workspace_signals()
        action_queue: Dict[str, List[Tuple[str, Dict[str, str]]]] = {
            "b4_tiling": [
                ("S2_TILING_12K", {"CODEGEN_MAX_TILING_NUM": "12000"}),
                ("S2_TILING_24K", {"CODEGEN_MAX_TILING_NUM": "24000"}),
            ],
            "b4_burst_arb": [
                ("S2_KEEP_PARTIAL_64K", {"CODEGEN_KEEP_PARTIAL_SIZE": "65536"}),
                ("S2_ARB_PRIO_1", {"DEV_B30_SET_ARBITRATION_PRIORITY": "1"}),
                ("S2_REDUCE_SLICE_1", {"DEV_B30_ENABLE_REDUCE_SLICE_LAYOUT": "1"}),
            ],
            "b_large_lg": [
                ("S2_ADAPTIVE_L1M", cp.build_large_lg_fusion_envs(signals, chip=self.cfg.chip)),
            ],
        }
        bandit = WaterfallUCB1Bandit(list(action_queue.keys()))
        plateau_cnt = 0

        while not self._budget_exhausted() and plateau_cnt < self.cfg.plateau_waves:
            avail_fams = [f for f, q in action_queue.items() if q]
            if not avail_fams:
                break
            champ = self._champion_row_for_tier(("E0",))
            all_probed = all(bandit.pulls.get(f, 0) > 0 for f in avail_fams)
            if all_probed and float(champ.get("mac_util_pct") or 0.0) >= self.cfg.target_mac_pct and plateau_cnt >= 1:
                break

            fam = bandit.select_next(avail_fams, champ.get("waterfall_factors"))
            tid, env_patch = action_queue[fam].pop(0)
            if not env_patch:
                continue
            merged_env, mutex_notes = cp.resolve_pairwise_env_mutexes(
                {**(champ["compile_opts"].get("explicit_env") or {}), **env_patch},
                core_num=self.cfg.core_num,
            )
            violations, clean_env = cp.validate_explicit_env(
                merged_env, tier="E0", allow_tight_retry_2=self.cfg.allow_tight_retry_2
            )
            for mn in mutex_notes:
                if mn.get("dropped"):
                    print(
                        f"[AKO-POISON-SHIELD] trial={tid} dropped={mn['dropped']} reason={mn['reason']}",
                        flush=True,
                    )
                else:
                    print(
                        f"[AKO-SOFT-MUTEX-WARN] trial={tid} rule={mn.get('rule')} reason={mn.get('reason')}",
                        flush=True,
                    )
            for vio in violations:
                print(
                    f"[AKO-POISON-SHIELD] trial={tid} blocked {vio['env']}={vio['value']} "
                    f"({vio['severity']}): {vio['reason']}",
                    flush=True,
                )
            spec = TrialSpec(
                trial_id=tid, stage="STAGE_2_UCB1_MICROARCH", family=fam, tier="E0",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec=copy.deepcopy(champ["equiv_spec"]),
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts={**copy.deepcopy(champ["compile_opts"]), "explicit_env": clean_env},
                description=f"Stage 2 UCB1 ({fam}): {env_patch}",
                allow_tight_retry_2=self.cfg.allow_tight_retry_2,
            )
            before_us = float(champ["board_median_us"])
            promoted = self._evaluate_wave([spec])
            row_after = self.store.get_trial(tid)
            gain = (before_us - float(row_after["board_median_us"])) if (row_after and row_after.get("board_median_us")) else 0.0
            bandit.record(fam, gain, base_us)
            plateau_cnt = 0 if promoted else (plateau_cnt + 1)

    def _promote_pruned_champion_from_noop(self, loo_spec: TrialSpec, champ: Mapping[str, Any]) -> None:
        self.store.upsert_trial(
            loo_spec, status="DONE", hbm_path=champ.get("hbm_path"), hbm_sha256=champ.get("hbm_sha256"),
            board_ip=champ.get("board_ip"), board_median_us=champ.get("board_median_us"),
            board_noise_us=champ.get("board_noise_us"), diff_bytes=champ.get("diff_bytes"),
            min_cos=champ.get("min_cos"), ddr_ratio=champ.get("ddr_ratio"),
            mac_util_pct=champ.get("mac_util_pct"),
        )
        self.store.set_state("champion_trial_id", loo_spec.trial_id)

    def _run_stage3_crossover_and_loo(self) -> None:
        if self._budget_exhausted():
            return
        champ = self._champion_row_for_tier(("E0",))
        champ_tier = str(champ["tier"]).strip().upper()
        done_rows = [
            r for r in self.store.list_trials()
            if r["status"] == "DONE"
            and r["trial_id"] not in ("BASE", champ["trial_id"])
            and str(r["tier"]).strip().upper() == champ_tier
            and self._passes_accuracy_gate(r["tier"], r.get("diff_bytes"), r.get("min_cos"))
        ]
        done_rows.sort(key=lambda r: float(r["board_median_us"] or 1e12))
        xover = build_orthogonal_crossover_spec(
            trial_id="S3_CROSSOVER_01",
            champion=champ,
            runner_ups=done_rows[:2],
            core_num=self.cfg.core_num,
            allow_tight_retry_2=self.cfg.allow_tight_retry_2,
        )
        if xover is not None:
            self._evaluate_wave([xover])

        tested_knobs: Set[str] = set()
        step_idx = 0
        while not self._budget_exhausted():
            champ = self._champion_row_for_tier(("E0",))
            candidates = [
                (k, sp) for k, sp in build_loo_ablation_specs(champion=champ, prefix=f"S3_LOO_{step_idx + 1:02d}")
                if k not in tested_knobs
            ]
            if not candidates:
                break
            knob, loo_spec = candidates[0]
            if self.cfg.allow_tight_retry_2 and not loo_spec.allow_tight_retry_2:
                loo_spec = dataclasses.replace(loo_spec, allow_tight_retry_2=True)
            tested_knobs.add(knob)
            step_idx += 1

            self._evaluate_wave([loo_spec])
            r = self.store.get_trial(loo_spec.trial_id)
            if not r:
                continue
            champ_us = float(champ["board_median_us"])
            champ_noise = float(champ["board_noise_us"] or 1.0)

            if r["status"] == "NOOP_DEDUP" and r.get("hbm_sha256") == champ.get("hbm_sha256"):
                self.store.record_ablation(f"abl_{loo_spec.trial_id}", str(champ["trial_id"]), knob, 0.0, False)
                self._promote_pruned_champion_from_noop(loo_spec, champ)
                continue
            if r.get("board_median_us") is None:
                continue

            delta_us = float(r["board_median_us"]) - champ_us
            kept = delta_us > champ_noise
            self.store.record_ablation(f"abl_{loo_spec.trial_id}", str(champ["trial_id"]), knob, delta_us, kept)
            if (
                not kept
                and self._passes_accuracy_gate(r["tier"], r.get("diff_bytes"), r.get("min_cos"))
                and float(r["board_median_us"]) <= champ_us + 0.5 * champ_noise
            ):
                self.store.set_state("champion_trial_id", loo_spec.trial_id)
        self.store.set_state("stage3_pre_convert_champion", str(self._champion_row_for_tier(("E0",))["trial_id"]))

    def _locate_latest_timeline_docs(self) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        dec_cands = sorted(glob.glob(os.path.join(self.ws, "build", "*", "decoded", "*", "*.json")))
        occ_cands = sorted(
            glob.glob(os.path.join(self.ws, "build", "*", "occ*.json"))
            + glob.glob(os.path.join(self.state_dir, "occ*.json"))
        )
        dec_doc = _read_json_if_exists(dec_cands[-1]) if dec_cands else None
        occ_doc = _read_json_if_exists(occ_cands[-1]) if occ_cands else None
        return (dec_doc or None), (occ_doc or None)

    def _prepare_stage3p5_snapshot(self, pre_champ: Mapping[str, Any]) -> Tuple[bool, Optional[str], Optional[str]]:
        """Run Gate G3.8 + identity replay check when running on a live `hbdk4` workspace."""
        if not isinstance(self.compile_backend, WorkspaceLocalCompileBackend):
            return True, None, None
        champ_id = str(pre_champ["trial_id"])
        conv_bc = os.path.join(self.ws, "build", f"deep_{champ_id}", "model_convert.bc")
        ref_hbm = str(pre_champ.get("hbm_path") or "")
        if not os.path.isfile(conv_bc) or not os.path.isfile(ref_hbm):
            return False, None, "missing_champion_convert_bc_or_hbm"

        plan_doc = _read_json_if_exists(os.path.join(self.ws, "plan.json"))
        march = str(plan_doc.get("march_perf") or "").strip()
        if not march:
            _, march = ac.normalize_chip_and_march(str(plan_doc.get("chip") or self.cfg.chip or "j6p"))
        proc_sc = pf_drv.run_isolated_subcommand(["self-check", "--march", march])
        if proc_sc.returncode != 0:
            return False, None, f"anchor_self_check_failed(rc={proc_sc.returncode})"

        opts = pre_champ.get("compile_opts") or {}
        snap_bc = os.path.join(self.state_dir, "stage3p5_post_fold_snapshot.bc")
        id_hbm = os.path.join(self.state_dir, "stage3p5_identity_check.hbm")
        common = [
            "--march", march,
            "--opt", str(int(opts.get("opt", 2))),
            "--balance", str(int(opts.get("balance", 100))),
            "--jobs", str(int(self.cfg.compile_jobs)),
            "--core-num", str(int(self.cfg.core_num)),
            "--enable-hpc" if opts.get("enable_hpc") is not False else "--disable-hpc",
            "--no-debug" if opts.get("debug") is False else "--debug",
        ]
        if opts.get("max_layer_group_size") is not None:
            common.extend(["--max-lg-size", str(int(opts["max_layer_group_size"]))])
        if opts.get("max_l2m_size") is not None:
            common.extend(["--max-l2m-bytes", str(int(opts["max_l2m_size"]))])
        elif opts.get("max_l2m_mb") is not None:
            common.extend(["--max-l2m-bytes", str(int(float(opts["max_l2m_mb"]) * 1024 * 1024))])

        proc_sn = pf_drv.run_isolated_subcommand(["snapshot", "--in-bc", conv_bc, "--out-bc", snap_bc, *common])
        if proc_sn.returncode != 0 or not os.path.isfile(snap_bc):
            return False, None, f"snapshot_failed(rc={proc_sn.returncode})"
        proc_rs = pf_drv.run_isolated_subcommand(["resume", "--in-bc", snap_bc, "--out-hbm", id_hbm, *common])
        if proc_rs.returncode != 0 or not os.path.isfile(id_hbm):
            return False, None, f"identity_resume_failed(rc={proc_rs.returncode})"
        proc_id = pf_drv.run_isolated_subcommand(["identity-verify", "--ref-hbm", ref_hbm, "--cand-hbm", id_hbm])
        id_rep = json.loads(proc_id.stdout) if proc_id.stdout.strip().startswith("{") else {}
        if proc_id.returncode != 0 or not id_rep.get("ok"):
            return False, None, "identity_replay_mismatch"
        return True, snap_bc, None

    def _run_stage3p5_post_fold_tail(self) -> None:
        if not self.cfg.enable_post_fold or self._budget_exhausted():
            return
        pre_champ = self._champion_row_for_tier(("E0",))
        if str(pre_champ.get("tier") or "E0").strip().upper() != "E0":
            return

        ok_prep, snap_bc, skip_reason = self._prepare_stage3p5_snapshot(pre_champ)
        if not ok_prep:
            self.store.set_state("stage3p5_skip_reason", skip_reason or "prep_failed")
            return

        dec_doc, occ_doc = self._locate_latest_timeline_docs()
        ir_override = _read_json_if_exists(os.path.join(self.state_dir, "pfir_ir_scan.json")) or None
        plan_doc = _read_json_if_exists(os.path.join(self.ws, "plan.json"))
        freq_ghz = float(plan_doc.get("clock_ghz") or 1.375)
        eff_march = str(plan_doc.get("march_perf") or "").strip()
        if not eff_march:
            _, eff_march = ac.normalize_chip_and_march(str(plan_doc.get("chip") or self.cfg.chip or "j6p"))

        forensics = pf_for.run_forensics(
            post_fold_bc=snap_bc,
            decoded_doc=dec_doc,
            occ_doc=occ_doc,
            ir_scan_override=ir_override,
            freq_ghz=freq_ghz,
            chip_or_march=eff_march,
        )
        with open(os.path.join(self.state_dir, "pfir_forensics_report.json"), "w", encoding="utf-8") as fh:
            json.dump(forensics, fh, indent=2, ensure_ascii=False)

        arms = list(forensics.get("candidate_arms") or [])
        if not arms:
            self.store.set_state("stage3p5_skip_reason", "no_matching_post_fold_opportunities")
            return

        pf_specs: List[TrialSpec] = []
        for arm in arms:
            norm_pfir = pfir_u.validate_pfir_spec(arm["pfir_spec"], chip_or_march=eff_march)
            pf_specs.append(
                TrialSpec(
                    trial_id=str(arm["arm_id"]),
                    stage="STAGE_3P5_POST_FOLD_TAIL",
                    family=str(arm["family"]),
                    tier="E0_PFIR",
                    parent_trial_id=str(pre_champ["trial_id"]),
                    equiv_spec=copy.deepcopy(pre_champ["equiv_spec"]),
                    hpc_recipe=copy.deepcopy(pre_champ["hpc_recipe"]),
                    compile_opts=copy.deepcopy(pre_champ["compile_opts"]),
                    description=str(arm.get("description") or ""),
                    pfir_spec=norm_pfir,
                    allow_tight_retry_2=self.cfg.allow_tight_retry_2,
                )
            )
        self._evaluate_wave(pf_specs)

        # Sequential Post-Fold LOO ablation if a multi-pass combo won Stage 3.5
        tested_pf_knobs: Set[str] = set()
        pf_step = 0
        while not self._budget_exhausted():
            champ = self._champion_row()
            if str(champ.get("tier") or "").upper() != "E0_PFIR":
                break
            cands = [
                (k, sp) for k, sp in build_pfir_loo_ablation_specs(champion=champ, prefix=f"S3P5_LOO_{pf_step + 1:02d}")
                if k not in tested_pf_knobs
            ]
            if not cands:
                break
            knob, loo_spec = cands[0]
            tested_pf_knobs.add(knob)
            pf_step += 1
            self._evaluate_wave([loo_spec])
            r = self.store.get_trial(loo_spec.trial_id)
            if not r:
                continue
            champ_us = float(champ["board_median_us"])
            champ_noise = float(champ["board_noise_us"] or 1.0)
            if r["status"] == "NOOP_DEDUP" and r.get("hbm_sha256") == champ.get("hbm_sha256"):
                self.store.record_ablation(f"abl_{loo_spec.trial_id}", str(champ["trial_id"]), f"pfir:{knob}", 0.0, False)
                self._promote_pruned_champion_from_noop(loo_spec, champ)
                continue
            if r.get("board_median_us") is None:
                continue
            delta_us = float(r["board_median_us"]) - champ_us
            kept = delta_us > champ_noise
            self.store.record_ablation(f"abl_{loo_spec.trial_id}", str(champ["trial_id"]), f"pfir:{knob}", delta_us, kept)
            if (
                not kept
                and self._passes_accuracy_gate(r["tier"], r.get("diff_bytes"), r.get("min_cos"))
                and float(r["board_median_us"]) <= champ_us + 0.5 * champ_noise
            ):
                self.store.set_state("champion_trial_id", loo_spec.trial_id)

        final_champ = self._champion_row()
        if str(final_champ.get("tier") or "").upper() == "E0_PFIR" and final_champ.get("pfir_spec"):
            self.store.set_state("stage3p5_post_fold_champion", str(final_champ["trial_id"]))
            with open(os.path.join(self.state_dir, "stage3p5_winner_pfir_spec.json"), "w", encoding="utf-8") as fh:
                json.dump(final_champ["pfir_spec"], fh, indent=2, ensure_ascii=False)

    def _run_stage4_e1_opt(self) -> None:
        if not self.cfg.enable_e1_stage or self._budget_exhausted():
            return
        pre_id = str(self.store.get_state("stage3_pre_convert_champion", "") or "")
        champ = (self.store.get_trial(pre_id) if pre_id else None) or self._champion_row()
        signals = self._load_workspace_signals()
        ir_prof = _read_json_if_exists(os.path.join(self.state_dir, "ir_knob_profile.json"))
        if isinstance(ir_prof, Mapping) and isinstance(ir_prof.get("signals_patch"), Mapping):
            signals = {**signals, **dict(ir_prof["signals_patch"])}

        # AKO v4.5: strict E0 -> E1 env inheritance invariant (never silently drop winning E0 flags)
        clean_e1, inherit_audit = cp.merge_e0_champion_with_e1_overlay(
            champ["compile_opts"].get("explicit_env") or {},
            cp.B_E1_SAFE_SDPA,
            core_num=self.cfg.core_num,
            signals=signals,
            allow_tight_retry_2=True,
        )
        print(
            f"[AKO-E0-E1-INHERIT] inherited={inherit_audit['inherited_e0_count']} "
            f"dropped_from_e0={inherit_audit['dropped_from_e0']} "
            f"mix_softmax_blocked={inherit_audit['mix_softmax_blocked']}",
            flush=True,
        )
        stage4_specs: List[TrialSpec] = [
            TrialSpec(
                trial_id="S4_E1_SAFE_STACK",
                stage="STAGE_4_E1_OPT",
                family="e1_sdpa",
                tier="E1",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec={
                    **copy.deepcopy(champ["equiv_spec"]),
                    "allow_e1_rmsnorm_fusion": True,
                    "enable_token_2d_balance": True,
                },
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts={**copy.deepcopy(champ["compile_opts"]), "explicit_env": clean_e1},
                description="Stage 4 opt-in E1 safe SDPA + E0 inherited flags + RMSNorm + Token-2D (`min_cos >= 0.999`)",
                allow_tight_retry_2=True,
            )
        ]

        # AKO v4.5: auto-append IR-synthesized discrete Split-K arms if `ir_knob_profile.json` exists
        split_k_vals = (
            ((ir_prof.get("split_k_plan") or {}).get("recommended_values") or [])
            if isinstance(ir_prof, Mapping)
            else []
        )
        for sk_val in list(split_k_vals)[:2]:
            sk_env, _ = cp.merge_e0_champion_with_e1_overlay(
                clean_e1,
                {"HBDK_I16F_FFN_SPLIT_K_SIZE": str(int(sk_val))},
                core_num=self.cfg.core_num,
                signals=signals,
                allow_tight_retry_2=True,
            )
            stage4_specs.append(
                TrialSpec(
                    trial_id=f"S4_E1_SPLITK_{int(sk_val)}",
                    stage="STAGE_4_E1_OPT",
                    family="e1_splitk",
                    tier="E1",
                    parent_trial_id=str(champ["trial_id"]),
                    equiv_spec={
                        **copy.deepcopy(champ["equiv_spec"]),
                        "allow_e1_rmsnorm_fusion": True,
                        "enable_token_2d_balance": True,
                    },
                    hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                    compile_opts={**copy.deepcopy(champ["compile_opts"]), "explicit_env": sk_env},
                    description=f"Stage 4 IR-synthesized E1 Split-K={int(sk_val)} (FP24 <=3-chunk budget)",
                    allow_tight_retry_2=True,
                )
            )
        self._evaluate_wave(stage4_specs)

    def run(self) -> Dict[str, Any]:
        try:
            self.store.recover_interrupted_trials()
            self._ensure_stage0_baseline()
            self._run_stage1a_equiv_lock()
            self._run_stage1b_preset_grid()
            self._run_stage2_ucb1_microarch()
            self._run_stage3_crossover_and_loo()
            self._run_stage3p5_post_fold_tail()
            self._run_stage4_e1_opt()

            champ = self._champion_row()
            base = self.store.get_trial("BASE") or champ
            pre_id = str(self.store.get_state("stage3_pre_convert_champion", "") or "")
            pre_champ = (self.store.get_trial(pre_id) if pre_id else None) or champ
            pf_id = str(self.store.get_state("stage3p5_post_fold_champion", "") or "")
            pf_champ = self.store.get_trial(pf_id) if pf_id else None
            trials = self.store.list_trials()
            plan_doc = _read_json_if_exists(os.path.join(self.ws, "plan.json"))
            abl_rows = [
                {
                    "knob_name": a.get("knob_key"),
                    "delta_us": a.get("delta_us"),
                    "decision": "KEEP" if a.get("kept") else "DROP",
                }
                for a in self.store.list_ablations()
            ]
            distill_rep = distill_trials_to_staging(
                trials=trials,
                ablations=abl_rows,
                staging_root=os.path.join(self.state_dir, "kb_staging"),
                model_name=str(plan_doc.get("model_name") or plan_doc.get("exp") or os.path.basename(self.ws)),
                family=str(plan_doc.get("family") or "generic_bpu"),
                chip=self.cfg.chip,
            )
            summary = {
                "schema_version": "ako-deep-explore-v1",
                "workspace": self.ws,
                "db_path": self.db_path,
                "total_trials": len(trials),
                "kb_distillation": {
                    "staging_root": distill_rep["staging_root"],
                    "negative_cards_written": distill_rep["negative_cards_written"],
                    "repair_rules_written": distill_rep["repair_rules_written"],
                },
                "baseline": {
                    "trial_id": base["trial_id"],
                    "median_us": base["board_median_us"],
                    "mac_util_pct": base["mac_util_pct"],
                },
                "pre_convert_champion": {
                    "trial_id": pre_champ["trial_id"],
                    "stage": pre_champ["stage"],
                    "tier": pre_champ["tier"],
                    "median_us": pre_champ["board_median_us"],
                    "mac_util_pct": pre_champ["mac_util_pct"],
                    "equiv_spec": pre_champ["equiv_spec"],
                    "compile_opts": pre_champ["compile_opts"],
                },
                "post_fold_champion": (
                    {
                        "trial_id": pf_champ["trial_id"],
                        "stage": pf_champ["stage"],
                        "tier": pf_champ["tier"],
                        "median_us": pf_champ["board_median_us"],
                        "mac_util_pct": pf_champ["mac_util_pct"],
                        "pfir_spec": pf_champ.get("pfir_spec"),
                        "net_gain_vs_pre_convert_us": round(
                            float(pre_champ["board_median_us"]) - float(pf_champ["board_median_us"]), 3
                        ),
                    }
                    if pf_champ
                    else None
                ),
                "champion": {
                    "trial_id": champ["trial_id"],
                    "stage": champ["stage"],
                    "tier": champ["tier"],
                    "median_us": champ["board_median_us"],
                    "mac_util_pct": champ["mac_util_pct"],
                    "speedup": round(float(base["board_median_us"]) / max(float(champ["board_median_us"]), 1e-6), 4),
                    "equiv_spec": champ["equiv_spec"],
                    "compile_opts": champ["compile_opts"],
                    "pfir_spec": champ.get("pfir_spec"),
                },
                "trials": trials,
                "ablations": self.store.list_ablations(),
                "l2_negative_drafts": self.store.list_l2_drafts(),
                "board_failovers": self._list_board_failovers(),
            }
            out_json = os.path.join(self.state_dir, "deep_explore_summary.json")
            with open(out_json, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
            return summary
        finally:
            self.store.close()


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AKO v3.5r2 Long-Running Deep Exploration Engine (`deep-explore`)")
    ap.add_argument("--workspace", required=True, help="AKO workspace directory")
    ap.add_argument("--budget-hours", type=float, default=2.0)
    ap.add_argument("--max-trials", type=int, default=40)
    ap.add_argument("--target-mac-pct", type=float, default=55.0)
    ap.add_argument("--plateau-waves", type=int, default=3)
    ap.add_argument("--chip", default=None, help="Target chip override (default: inherit from plan.json, else j6p)")
    ap.add_argument("--core-num", type=int, default=None, help="Core count override (default: len(plan.json['cores']), else 1)")
    ap.add_argument("--allow-shared-boards", action="store_true", default=False)
    ap.add_argument("--enable-e1-stage", action="store_true", default=False)
    ap.add_argument("--enable-post-fold", action="store_true", default=False, help="Opt-in Stage 3.5 Post-Fold IR tail exploration (isolated e0_pfir track)")
    ap.add_argument("--allow-tight-retry-2", action="store_true", default=False, help="Explicitly allow HBDK_SCHED_L1M_TIGHT_RETRY=2 across stages")
    ap.add_argument("--no-rebaseline-on-board-loss", action="store_true", default=False)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out-html", default=None, help="Optional output path for interactive Deep-Explore HTML report")
    args = ap.parse_args(argv)

    plan_doc = _read_json_if_exists(os.path.join(os.path.abspath(args.workspace), "plan.json"))
    eff_chip = str(args.chip or plan_doc.get("chip") or "j6p").strip()
    locked_cores = list(plan_doc.get("cores") or [0])
    eff_core_num = int(args.core_num) if args.core_num is not None else max(1, len(locked_cores))

    cfg = DeepExploreConfig(
        workspace=args.workspace,
        budget_hours=args.budget_hours,
        max_trials=args.max_trials,
        target_mac_pct=args.target_mac_pct,
        plateau_waves=args.plateau_waves,
        chip=eff_chip,
        core_num=eff_core_num,
        allow_shared_boards=bool(args.allow_shared_boards),
        enable_e1_stage=bool(args.enable_e1_stage),
        enable_post_fold=bool(args.enable_post_fold),
        compile_jobs=args.jobs,
        rebaseline_on_board_loss=not bool(args.no_rebaseline_on_board_loss),
        allow_tight_retry_2=bool(args.allow_tight_retry_2),
    )
    runner = DeepExploreRunner(config=cfg)
    summary = runner.run()
    out_html = args.out_html or os.path.join(os.path.abspath(args.workspace), "reports", "deep_explore_dashboard.html")
    import build_deep_explore_report as bder  # noqa: E402

    bder.generate_deep_explore_html(
        db_path=summary["db_path"],
        out_html=out_html,
        title=f"{os.path.basename(os.path.abspath(args.workspace))} · AKO v3.5 Deep-Explore",
    )
    print(
        f"[deep-explore] Done: trials={summary['total_trials']}, "
        f"champion={summary['champion']['trial_id']} ({summary['champion']['median_us']} us, "
        f"MAC={summary['champion']['mac_util_pct']}%), report={out_html}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
