#!/usr/bin/env python3
"""AKO Single Source of Truth for Safety Policies, Locked Contracts & Path Containment (`ako_contracts.py`).

Pure Python standard library only (zero third-party or sibling-skill dependencies) so it can be:
  1. Imported directly across `bpu-ako-ab` (`compiler_presets.py`, `export_recipes.py`,
     `repro_runner.py`, `l2_kb_advisor.py`, `recipe_matcher.py`, `build_kb_portal.py`,
     `kb_config.py`, `substrate/agentic_hbdk_bridge.py`, `deep_explore/*`, `v4_cli_commands.py`);
  2. Bundled verbatim into `<KB>/assets/_shared_runtime/ako_contracts.py` and sealed under
     `RUNTIME_MANIFEST.sha256` for zero-agent standalone replay (eliminating hand-copied drift).
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Host Environment Scrubbing & Compiler Control Identifiers (R-04)
# ---------------------------------------------------------------------------

SCRUB_ENV_PREFIXES: Tuple[str, ...] = (
    "HBDK_",
    "DEV_B30_",
    "DEV_B30P_",
    "DEV_B30G_",
    "DEV_ENABLE_",
    "DEV_DISABLE_",
)

PRESERVED_HOST_ENV_KEYS: Tuple[str, ...] = (
    "HBDK_PYTHON",
    "HBDK_PYTHONPATH",
)

# Bare compiler knobs from `hbdk/include/hbdk/Support/EnvVarSetup.h` lacking `HBDK_`/`DEV_B30_` prefix
KNOWN_BARE_COMPILER_ENVS: Tuple[str, ...] = (
    "ALLOW_ANY_TRANS_LAYOUT",
    "CODEGEN_DP_LOG_DUMP",
    "CODEGEN_ENABLE",
    "CODEGEN_INFO_DUMP",
    "CODEGEN_INFO_PATH",
    "CODEGEN_KEEP_PARTIAL_SIZE",
    "CODEGEN_MAX_TILING_NUM",
    "COMPRESS_ENABLE",
    "CORE_NUM",
    "DEV_HBM_MERGE_BPU_ENTRY_CALLS",
    "DEV_PRINT_UTIL",
    "DEV_SPLITINFO_DUMP",
    "DEV_SPLITINFO_PATH",
    "ESTIMATION_ENABLE",
    "MAX_LAYER_GROUP_SIZE",
    "MAX_SYNC_LAYERS",
    "MIX_SOFTMAX_DETECT",
    "MIX_SOFTMAX_VAE_RATIO",
    "MIX_SOFTMAX_VPU_RATIO",
)

_VALID_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
FALSY_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "off", "no", "disable", "disabled", ""})


def is_valid_env_key_identifier(key: str) -> bool:
    """Return True iff `key` is a strict POSIX shell identifier (prevents script command injection)."""
    return isinstance(key, str) and bool(_VALID_ENV_KEY_RE.fullmatch(key))


def is_falsy_env_value(val: Any) -> bool:
    """Canonical env falsiness parser matching `compiler_presets._is_falsy_env_value`."""
    v_lo = str(val if val is not None else "").strip().lower()
    if v_lo in FALSY_ENV_VALUES:
        return True
    try:
        return int(v_lo) == 0
    except ValueError:
        return False


def normalize_tier_for_env_gate(tier: Optional[str]) -> str:
    """Normalize AKO tier names (`E0`, `E0_PFIR`, `E1`) for strict env gating (`E0_PFIR -> E0`)."""
    t = str(tier or "E0").strip().upper()
    if t in ("E0", "E0_PFIR"):
        return "E0"
    return t


# ---------------------------------------------------------------------------
# 2. Hard-Forbidden Compiler Env Policies & Numeric Safety Bounds
# ---------------------------------------------------------------------------

MAX_AUTO_LAYER_GROUP_SIZE = 100
MAX_SAFE_L1M_TIGHT_RETRY = 1
MAX_OPTIN_L1M_TIGHT_RETRY = 2

HARD_FORBIDDEN_ENVS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "HBDK_COMPRESS_ENABLE": (
        ("1", "true", "on", "yes"),
        "L2 negative_pattern: activation/weight compression consistently regresses J6P latency",
    ),
    "COMPRESS_ENABLE": (
        ("1", "true", "on", "yes"),
        "L2 negative_pattern: activation/weight compression consistently regresses J6P latency",
    ),
    "DEV_B30_ENABLE_VPU_PREFETCH": (
        ("1", "true", "on", "yes"),
        "L2 negative_pattern (1204T1_dt_stage12): VPU prefetch inflates DDR/L1M contention",
    ),
    "DEV_B30_ENABLE_VPU_PRELOAD": (
        ("1", "true", "on", "yes"),
        "L2 negative_pattern (1204T1_dt_stage12): VPU preload stalls TAE/LDDR overlap",
    ),
    "DEV_B30_TRANS_AAE_SHARE_PORT": (
        ("0", "false", "off", "no"),
        "L2 negative_pattern: disabling TRANS/AAE port sharing causes serialization regression",
    ),
    "HBDK_MIX_SOFTMAX_SPLIT_TAIL": (
        ("1", "true", "on", "yes"),
        "neg-seed-mix-softmax-split-tail-and-zp-bitexact: permanently blocklisted accuracy hazard",
    ),
    "DEV_B30_ENABLE_OUT_OF_ORDER_LOAD": (
        ("1", "true", "on", "yes"),
        "neg-fillback-b30-ooo-load-hang (Feishu TF8Xd7WW9oopZPxyUA9cumggnAc, 2026-12-30): "
        "triggers BPU exception 557 w/ view_ddr (all_stage1) AND standalone silent infinite hang "
        "even without view_ddr (all_stage1_dt) in one_perception fillback app (256B DDR alignment & OOO hazard); "
        "permanently removed from AKO search space",
    ),
}


def is_hard_forbidden_env_pair(key: str, val: str) -> Optional[str]:
    """Return block reason if `(key, val)` violates `HARD_FORBIDDEN_ENVS` using polarity-aware falsy check."""
    rule = HARD_FORBIDDEN_ENVS.get(key)
    if rule is None:
        return None
    bad_vals, reason = rule
    forbid_falsy = "0" in bad_vals
    is_falsy = is_falsy_env_value(val)
    if (forbid_falsy and is_falsy) or ((not forbid_falsy) and (not is_falsy)):
        return reason
    return None


def check_numeric_env_guard(
    key: str,
    val: str,
    *,
    allow_large_dp_search: bool = False,
    allow_tight_retry_2: bool = False,
) -> Optional[str]:
    """Check numeric compiler safety guards (`TIGHT_RETRY`, `MAX_LAYER_GROUP_SIZE`, `BURST_LEN`)."""
    if key == "HBDK_SCHED_L1M_TIGHT_RETRY":
        try:
            retry_cap = MAX_OPTIN_L1M_TIGHT_RETRY if allow_tight_retry_2 else MAX_SAFE_L1M_TIGHT_RETRY
            if int(val) > retry_cap:
                return f"neg-5fdc9be82eda: HBDK_SCHED_L1M_TIGHT_RETRY={val} > {retry_cap} risks codegen segfault"
        except ValueError:
            return f"Invalid integer for {key}: {val}"
    if key == "MAX_LAYER_GROUP_SIZE" and not allow_large_dp_search:
        try:
            if int(val) > MAX_AUTO_LAYER_GROUP_SIZE:
                return f"neg-seed-dp-max-lg-over-100: MAX_LAYER_GROUP_SIZE={val} > {MAX_AUTO_LAYER_GROUP_SIZE} compile blowup"
        except ValueError:
            return f"Invalid integer for {key}: {val}"
    if key in ("HBDK_DEV_B30_LOAD_BURST_LEN", "HBDK_DEV_B30_STORE_BURST_LEN"):
        if val.strip() not in ("", "-1"):
            return (
                f"neg-ota22-b30-burst-smmu-hang: {key}={val} (non-default RDMA/WDMA burst override) "
                "triggers J6P BPU exception 557 + arm-smmu-v3 CMD_SYNC timeout hardware hang; keep default -1"
            )
    return None


def strip_hard_forbidden_envs(
    explicit_env: Mapping[str, Any],
    *,
    allow_forbidden_env: bool = False,
    allow_tight_retry_2: bool = True,
    allow_large_dp_search: bool = True,
) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """Strip hard-forbidden & numeric-unsafe compiler envs for standalone Gate G1.5 replay.

    By default (`allow_forbidden_env=False`):
      - Rejects invalid POSIX env keys;
      - Strips any `HARD_FORBIDDEN_ENVS` violation (polarity-aware, catching e.g. `OOO_LOAD=2`);
      - Strips numeric safety violations (non-default `BURST_LEN`, `TIGHT_RETRY > 2`, invalid ints).
    """
    clean: Dict[str, str] = {}
    stripped: List[Dict[str, str]] = []
    for raw_k, raw_v in (explicit_env or {}).items():
        k = str(raw_k).strip()
        v = str(raw_v).strip()
        if not k:
            continue
        if not is_valid_env_key_identifier(k):
            stripped.append({"env": k, "value": v, "reason": "Invalid shell env identifier"})
            continue
        if not allow_forbidden_env:
            forbid_reason = is_hard_forbidden_env_pair(k, v)
            if forbid_reason is not None:
                stripped.append({"env": k, "value": v, "reason": forbid_reason})
                continue
            num_err = check_numeric_env_guard(
                k,
                v,
                allow_large_dp_search=allow_large_dp_search,
                allow_tight_retry_2=allow_tight_retry_2,
            )
            if num_err is not None:
                stripped.append({"env": k, "value": v, "reason": num_err})
                continue
        clean[k] = v
    return clean, stripped


# ---------------------------------------------------------------------------
# 3. Canonical Equiv Spec Keys & Locked Search Scope Contracts
# ---------------------------------------------------------------------------

ACTIVE_EQUIV_SPEC_KEYS: Tuple[str, ...] = (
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

E1_ONLY_EQUIV_SPEC_KEYS: Tuple[str, ...] = (
    "allow_e1_commute",
    "allow_e1_rmsnorm_fusion",
    "allow_e1_mixed_out_fq",
    "enable_f16_mul_roundtrip_elim",
    "allow_e1_linear_shaping",
)

# Compile keys strictly excluded from AKO candidate search / warm-start overrides
LOCKED_CONTRACT_KEYS: Tuple[str, ...] = (
    "max_l2m_size",
    "max_l2m_mb",
    "l2m_size",
    "l2m_mb",
    "core_num",
    "cores",
    "num_cores",
)

LOCKED_CONTRACT_KEY_SET: frozenset[str] = frozenset(LOCKED_CONTRACT_KEYS)

FORBIDDEN_MULTICORE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "CORE_NUM",
        "DEV_SPLITINFO_PATH",
        "HBDK_POST_SCG_SYNC_ELIDE",
        "HBDK_SYNC_POST_ELIDE_OPT",
        "HBDK_SCG_INTERNAL_OUTPUT_COMPOSE",
        "MAX_SYNC_LAYERS",
    }
)


# ---------------------------------------------------------------------------
# 4. Canonical Chip <-> March Normalization
# ---------------------------------------------------------------------------

CHIP_TO_MARCH: Dict[str, str] = {
    "j6p": "nash-p",
    "nash-p": "nash-p",
    "nash_p": "nash-p",
    "b30p": "nash-p",
    "b30pa": "nash-p",
    "b30": "nash-p",
    "bpu_march_bpu30p": "nash-p",
    "j6h": "nash-h",
    "nash-h": "nash-h",
    "nash_h": "nash-h",
    "b30h": "nash-h",
    "bpu_march_bpu30h": "nash-h",
    "j6m": "nash-m",
    "nash-m": "nash-m",
    "nash_m": "nash-m",
    "b30g2": "nash-m",
    "b30ga": "nash-m",
    "bpu_march_bpu30g2": "nash-m",
    "j6e": "nash-e",
    "nash-e": "nash-e",
    "nash_e": "nash-e",
    "b30g": "nash-e",
    "bpu_march_bpu30g": "nash-e",
    "s6p": "nash-starry-p",
    "starry-p": "nash-starry-p",
    "nash-starry-p": "nash-starry-p",
    "nash_starry_p": "nash-starry-p",
    "b30gua": "nash-starry-p",
    "bpu_march_bpu30gua": "nash-starry-p",
}

MARCH_TO_CHIP: Dict[str, str] = {
    "nash-p": "j6p",
    "nash-h": "j6h",
    "nash-m": "j6m",
    "nash-e": "j6e",
    "nash-starry-p": "s6p",
}


def normalize_chip_and_march(chip_or_march: Optional[str]) -> Tuple[str, str]:
    """Return canonical `(chip, march)` e.g. `('j6p', 'nash-p')`, defaulting to `('j6p', 'nash-p')`."""
    raw = str(chip_or_march or "").strip().lower()
    march = CHIP_TO_MARCH.get(raw, "nash-p")
    chip = MARCH_TO_CHIP.get(march, "j6p")
    return chip, march


# ---------------------------------------------------------------------------
# 5. Safe Filesystem Path Containment Helper (prevents path traversal)
# ---------------------------------------------------------------------------


def safe_under(base_dir: str, rel_path: Optional[str]) -> Optional[str]:
    """Resolve `rel_path` strictly inside `base_dir`, rejecting empty, absolute, or escaping paths.

    Uses `os.path.realpath()` on both base and target and verifies `os.path.commonpath(...) == base_real`,
    blocking both `../` traversal and symlink escapes. Returns resolved absolute path or `None`.
    """
    if not base_dir or not rel_path or not isinstance(rel_path, str):
        return None
    rp = rel_path.strip()
    if not rp or "\x00" in rp or os.path.isabs(rp):
        return None
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, rp))
    try:
        if os.path.commonpath([base_real, target_real]) != base_real:
            return None
    except ValueError:
        return None
    return target_real
