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
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import compiler_presets as cp  # noqa: E402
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
    filter_candidates_l1_pareto,
    write_l2_negative_draft_yaml,
)

MIN_PROMOTE_NOISE_MULT = 1.5
E1_MIN_COS_GATE = 0.999
TERMINAL_SKIP_STATUSES = ("DONE", "NOOP_DEDUP", "PARETO_PRUNED", "COMPILE_FAILED", "EVAL_FAILED")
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


def validate_equiv_spec_keys(equiv_spec: Mapping[str, Any], allowed_extra: Sequence[str] = ()) -> None:
    allowed = CANONICAL_EQUIV_SPEC_KEYS | set(allowed_extra)
    unknown = sorted(set(equiv_spec.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unrecognized non-canonical equiv_spec keys: {unknown}")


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
    compile_jobs: int = 16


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
        self.compile_backend = compile_backend or WorkspaceLocalCompileBackend(self.ws, jobs=config.compile_jobs)
        self.board_backend = board_backend or WorkspaceBenchBoardBackend(self.ws)
        self.boards = select_dedicated_boards(chip=config.chip, allow_shared_boards=config.allow_shared_boards)
        if not self.boards:
            self.store.close()
            raise RuntimeError(f"No eligible boards found for chip={config.chip}")
        self._start_ts = time.time()
        self._board_cursor = 0
        self._probe_cache = os.path.join(self.state_dir, "compiler_env_probe.json")

    def _next_board_ip(self) -> str:
        ip = str(self.boards[self._board_cursor % len(self.boards)]["ip"])
        self._board_cursor += 1
        return ip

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

    def _spec_from_row(self, row: Mapping[str, Any]) -> TrialSpec:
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
        )

    def _passes_accuracy_gate(self, tier: str, diff_bytes: Optional[int], min_cos: Optional[float]) -> bool:
        if diff_bytes is None or min_cos is None:
            return False
        if tier.strip().upper() == "E0":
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

        board_ip = self._next_board_ip()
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
            print(f"[deep-explore WARN] Board eval failed for {spec.trial_id} on {board_ip}: {err_txt}", file=sys.stderr)
            self.store.upsert_trial(
                spec, status="EVAL_FAILED", hbm_path=art.hbm_path, hbm_sha256=art.hbm_sha256,
                board_ip=board_ip, error_msg=err_txt,
            )
            return False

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
        """Compile a wave with per-arm isolation, apply R-01 L1 filter, and evaluate survivors on boards."""
        base_row = self.store.get_trial("BASE")
        base_extra_keys = tuple((base_row.get("equiv_spec") or {}).keys()) if base_row else ()
        pending: List[TrialSpec] = []
        for s in specs:
            if self._budget_exhausted():
                break
            existing = self.store.get_trial(s.trial_id)
            if existing and existing["status"] in TERMINAL_SKIP_STATUSES:
                continue
            validate_equiv_spec_keys(s.equiv_spec, allowed_extra=base_extra_keys)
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

        base_spec = TrialSpec(
            trial_id="BASE", stage="STAGE_0_BASELINE", family="baseline", tier="E0",
            parent_trial_id="ROOT", equiv_spec=eq_init, hpc_recipe=rec_init,
            compile_opts=opts_init, description="Reference E0 baseline",
        )
        art = self.compile_backend.compile_batch([base_spec])[0]
        if hasattr(self.board_backend, "register_spec"):
            self.board_backend.register_spec(base_spec)  # type: ignore[attr-defined]
        ev = self.board_backend.measure_single("BASE", self._next_board_ip(), spec=base_spec)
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
        champ = self._champion_row()
        base_eq = copy.deepcopy(champ["equiv_spec"])
        s1a_specs = [
            TrialSpec(
                trial_id="S1A_CSE_REDUND", stage="STAGE_1A_EQUIV", family="d_equiv", tier="E0",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec={**base_eq, "enable_cse": True, "enable_redundancy_elim": True},
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts=copy.deepcopy(champ["compile_opts"]),
                description="Stage 1A E0 CSE + Redundancy Elim",
            ),
            TrialSpec(
                trial_id="S1A_FULL_EQUIV", stage="STAGE_1A_EQUIV", family="d_equiv", tier="E0",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec={**base_eq, "enable_cse": True, "enable_redundancy_elim": True, "enable_sibling_fusion": True},
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts=copy.deepcopy(champ["compile_opts"]),
                description="Stage 1A E0 CSE + Redundancy + Sibling Fusion",
            ),
        ]
        self._evaluate_wave(s1a_specs)
        self.store.set_state("stage1a_locked_champion", self._champion_row()["trial_id"])

    def _run_stage1b_preset_grid(self) -> None:
        champ = self._champion_row()
        signals = self._load_workspace_signals()
        probe = cp.probe_supported_compiler_envs(cache_json=self._probe_cache)
        presets = cp.build_compiler_preset_envs(signals=signals, preset_mode="auto", tier="E0", probe_result=probe)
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
            _, clean_env = cp.validate_explicit_env(merged_env, tier="E0")
            specs.append(
                TrialSpec(
                    trial_id=tid, stage="STAGE_1B_PRESETS", family=fam, tier="E0",
                    parent_trial_id=str(champ["trial_id"]),
                    equiv_spec=copy.deepcopy(champ["equiv_spec"]),
                    hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                    compile_opts={**base_opts, "max_layer_group_size": lg, "balance": bal, "explicit_env": clean_env},
                    description=f"Stage 1B {fam} lg={lg} bal={bal}",
                )
            )
        self._evaluate_wave(specs)

    def _run_stage2_ucb1_microarch(self) -> None:
        base_us = float((self.store.get_trial("BASE") or self._champion_row())["board_median_us"])
        signals = self._load_workspace_signals()
        action_queue: Dict[str, List[Tuple[str, Dict[str, str]]]] = {
            "b4_tiling": [
                ("S2_TILING_12K", {"CODEGEN_MAX_TILING_NUM": "12000"}),
                ("S2_TILING_24K", {"CODEGEN_MAX_TILING_NUM": "24000"}),
            ],
            "b4_burst_arb": [
                ("S2_BURST_15", {"HBDK_DEV_B30_LOAD_BURST_LEN": "15"}),
                ("S2_ARB_PRIO_1", {"DEV_B30_SET_ARBITRATION_PRIORITY": "1"}),
                ("S2_BURST_8", {"HBDK_DEV_B30_LOAD_BURST_LEN": "8", "HBDK_DEV_B30_STORE_BURST_LEN": "8"}),
            ],
            "b_large_lg": [
                ("S2_ADAPTIVE_L1M", cp.build_large_lg_fusion_envs(signals)),
            ],
        }
        bandit = WaterfallUCB1Bandit(list(action_queue.keys()))
        plateau_cnt = 0

        while not self._budget_exhausted() and plateau_cnt < self.cfg.plateau_waves:
            avail_fams = [f for f, q in action_queue.items() if q]
            if not avail_fams:
                break
            champ = self._champion_row()
            all_probed = all(bandit.pulls.get(f, 0) > 0 for f in avail_fams)
            if all_probed and float(champ.get("mac_util_pct") or 0.0) >= self.cfg.target_mac_pct and plateau_cnt >= 1:
                break

            fam = bandit.select_next(avail_fams, champ.get("waterfall_factors"))
            tid, env_patch = action_queue[fam].pop(0)
            if not env_patch:
                continue
            merged_env, _ = cp.resolve_pairwise_env_mutexes(
                {**(champ["compile_opts"].get("explicit_env") or {}), **env_patch},
                core_num=self.cfg.core_num,
            )
            _, clean_env = cp.validate_explicit_env(merged_env, tier="E0")
            spec = TrialSpec(
                trial_id=tid, stage="STAGE_2_UCB1_MICROARCH", family=fam, tier="E0",
                parent_trial_id=str(champ["trial_id"]),
                equiv_spec=copy.deepcopy(champ["equiv_spec"]),
                hpc_recipe=copy.deepcopy(champ["hpc_recipe"]),
                compile_opts={**copy.deepcopy(champ["compile_opts"]), "explicit_env": clean_env},
                description=f"Stage 2 UCB1 ({fam}): {env_patch}",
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
        champ = self._champion_row()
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
            trial_id="S3_CROSSOVER_01", champion=champ, runner_ups=done_rows[:2], core_num=self.cfg.core_num
        )
        if xover is not None:
            self._evaluate_wave([xover])

        tested_knobs: Set[str] = set()
        step_idx = 0
        while not self._budget_exhausted():
            champ = self._champion_row()
            candidates = [
                (k, sp) for k, sp in build_loo_ablation_specs(champion=champ, prefix=f"S3_LOO_{step_idx + 1:02d}")
                if k not in tested_knobs
            ]
            if not candidates:
                break
            knob, loo_spec = candidates[0]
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

    def _run_stage4_e1_opt(self) -> None:
        if not self.cfg.enable_e1_stage or self._budget_exhausted():
            return
        champ = self._champion_row()
        merged_e1, _ = cp.resolve_pairwise_env_mutexes(
            {**(champ["compile_opts"].get("explicit_env") or {}), **cp.B_E1_SAFE_SDPA},
            core_num=self.cfg.core_num,
        )
        _, clean_e1 = cp.validate_explicit_env(merged_e1, tier="E1")
        e1_spec = TrialSpec(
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
            description="Stage 4 opt-in E1 safe SDPA + RMSNorm + Token-2D balance (`min_cos >= 0.999`)",
        )
        self._evaluate_wave([e1_spec])

    def run(self) -> Dict[str, Any]:
        try:
            self.store.recover_interrupted_trials()
            self._ensure_stage0_baseline()
            self._run_stage1a_equiv_lock()
            self._run_stage1b_preset_grid()
            self._run_stage2_ucb1_microarch()
            self._run_stage3_crossover_and_loo()
            self._run_stage4_e1_opt()

            champ = self._champion_row()
            base = self.store.get_trial("BASE") or champ
            trials = self.store.list_trials()
            summary = {
                "schema_version": "ako-deep-explore-v1",
                "workspace": self.ws,
                "db_path": self.db_path,
                "total_trials": len(trials),
                "baseline": {
                    "trial_id": base["trial_id"],
                    "median_us": base["board_median_us"],
                    "mac_util_pct": base["mac_util_pct"],
                },
                "champion": {
                    "trial_id": champ["trial_id"],
                    "stage": champ["stage"],
                    "tier": champ["tier"],
                    "median_us": champ["board_median_us"],
                    "mac_util_pct": champ["mac_util_pct"],
                    "speedup": round(float(base["board_median_us"]) / max(float(champ["board_median_us"]), 1e-6), 4),
                    "equiv_spec": champ["equiv_spec"],
                    "compile_opts": champ["compile_opts"],
                },
                "trials": trials,
                "ablations": self.store.list_ablations(),
                "l2_negative_drafts": self.store.list_l2_drafts(),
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
    ap.add_argument("--chip", default="j6p")
    ap.add_argument("--core-num", type=int, default=1)
    ap.add_argument("--allow-shared-boards", action="store_true", default=False)
    ap.add_argument("--enable-e1-stage", action="store_true", default=False)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out-html", default=None, help="Optional output path for interactive Deep-Explore HTML report")
    args = ap.parse_args(argv)

    cfg = DeepExploreConfig(
        workspace=args.workspace,
        budget_hours=args.budget_hours,
        max_trials=args.max_trials,
        target_mac_pct=args.target_mac_pct,
        plateau_waves=args.plateau_waves,
        chip=args.chip,
        core_num=args.core_num,
        allow_shared_boards=bool(args.allow_shared_boards),
        enable_e1_stage=bool(args.enable_e1_stage),
        compile_jobs=args.jobs,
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
