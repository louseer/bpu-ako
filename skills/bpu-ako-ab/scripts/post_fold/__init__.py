"""AKO v3.6 Post-`hbdk-fold-ddr-compose-subview` IR Tail Optimization Package (`post_fold`).

Strictly isolated from Pre-Convert QAT `.bc` passes (`bpu-qat-bc-equiv-opt`) and
activated ONLY as opt-in Stage 3.5 (`--enable-post-fold`) after sealing the pure
Pre-Convert E0 champion (`<model>__e0`), emitting an independent `<model>__e0_pfir`
recipe track and executable HBDK4 compiler gap specifications.
"""
from __future__ import annotations

PFIR_SPEC_SCHEMA = "ako-pfir-spec-v1"
DEFAULT_ANCHOR_PASS = "hbdk-fold-ddr-compose-subview"
EXIT_ANCHOR_UNSUPPORTED = 8

__all__ = [
    "DEFAULT_ANCHOR_PASS",
    "EXIT_ANCHOR_UNSUPPORTED",
    "PFIR_SPEC_SCHEMA",
]
