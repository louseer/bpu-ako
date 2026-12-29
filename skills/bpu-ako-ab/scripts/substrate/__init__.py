"""AKO v4.0 Substrate Layer — Typed bridges to `hbdk_agent_optimizer` (`agentic HBDK` >= 0.3.1).

Scope invariants:
  - Single-contract core lock: Multi-core partitioning (`A4` / `DEV_SPLITINFO_PATH` / SoC core
    scheduling) is intentionally excluded from AKO's optimization space.
  - Baseline L2M lock: `max_l2m_size` and `core_num` are strictly locked to the baseline/reference
    contract and are NEVER treated as search-space knobs.
"""
from __future__ import annotations

from .agentic_hbdk_bridge import (
    AGENTIC_MIN_VERSION,
    FORBIDDEN_SEARCH_OPT_KEYS,
    analyze_hpm_transition_bubbles,
    analyze_whitebox_diagnostics,
    audit_and_plan_io_alignment,
    classify_memory_ledger_delta,
    enforce_locked_compile_contract,
    load_agentic_hbdk_modules,
    parse_perf_three_ledger,
    probe_compiler_capabilities,
)

__all__ = [
    "AGENTIC_MIN_VERSION",
    "FORBIDDEN_SEARCH_OPT_KEYS",
    "analyze_hpm_transition_bubbles",
    "analyze_whitebox_diagnostics",
    "audit_and_plan_io_alignment",
    "classify_memory_ledger_delta",
    "enforce_locked_compile_contract",
    "load_agentic_hbdk_modules",
    "parse_perf_three_ledger",
    "probe_compiler_capabilities",
]
