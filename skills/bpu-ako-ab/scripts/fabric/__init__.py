"""AKO v4.0 Unified Resource Fabric (`CompileFabric`, `BoardFabric`, `DualModeStateStore`)."""
from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_THIS_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fabric.board_fabric import (  # noqa: E402
    DEFAULT_BOARD_PROFILES,
    UNIFIED_BOARD_LEASE_PATH,
    BoardFabric,
    BoardProfile,
    is_fatal_board_hang_error,
    patch_agentic_hbdk_board_lease,
)
from fabric.compile_fabric import (  # noqa: E402
    CompileFabric,
    CompileJobResult,
    CompileJobSpec,
    classify_aidi_job_zombie,
    cleanup_aidi_temp_archives,
    plan_aidi_dual_queue_wave,
)
from fabric.state_store import DualModeStateStore, exclusive_file_lock  # noqa: E402

__all__ = [
    "BoardFabric",
    "BoardProfile",
    "CompileFabric",
    "CompileJobResult",
    "CompileJobSpec",
    "DEFAULT_BOARD_PROFILES",
    "DualModeStateStore",
    "UNIFIED_BOARD_LEASE_PATH",
    "classify_aidi_job_zombie",
    "cleanup_aidi_temp_archives",
    "exclusive_file_lock",
    "is_fatal_board_hang_error",
    "patch_agentic_hbdk_board_lease",
    "plan_aidi_dual_queue_wave",
]
