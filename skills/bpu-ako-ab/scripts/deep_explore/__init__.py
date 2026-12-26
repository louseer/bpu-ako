"""AKO v3.5r2 `deep_explore` autonomous long-running optimization package."""
from __future__ import annotations

from deep_explore.backends import (
    BaseBoardEvalBackend,
    BoardEvalResult,
    CompileArtifact,
    MockBoardEvalBackend,
    MockCompileBackend,
    WorkspaceBenchBoardBackend,
    WorkspaceLocalCompileBackend,
    build_aidi_worker_script,
    select_dedicated_boards,
)
from deep_explore.checkpoint_store import CheckpointStore, TrialSpec
from deep_explore.policy_engine import (
    WaterfallUCB1Bandit,
    build_loo_ablation_specs,
    build_orthogonal_crossover_spec,
    filter_candidates_l1_pareto,
    write_l2_negative_draft_yaml,
)
from deep_explore.runner import DeepExploreConfig, DeepExploreRunner, run_cli

__all__ = [
    "BaseBoardEvalBackend",
    "BoardEvalResult",
    "CheckpointStore",
    "CompileArtifact",
    "DeepExploreConfig",
    "DeepExploreRunner",
    "MockBoardEvalBackend",
    "MockCompileBackend",
    "TrialSpec",
    "WaterfallUCB1Bandit",
    "WorkspaceBenchBoardBackend",
    "WorkspaceLocalCompileBackend",
    "build_aidi_worker_script",
    "build_loo_ablation_specs",
    "build_orthogonal_crossover_spec",
    "filter_candidates_l1_pareto",
    "run_cli",
    "select_dedicated_boards",
    "write_l2_negative_draft_yaml",
]
