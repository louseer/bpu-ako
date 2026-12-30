#!/usr/bin/env python3
"""AKO v3.5r2 Compiler `explicit_env` Preset Library, Mutex Locks & Binary Probe (`bpu-ako-ab`).

Implements verified v3.5r2 contracts (R-02 & R-04):
  1. Six composable preset families (`B1_SAFE_CORE`, `B2_GRAPH_CLEANUP`, `B3_CONDITIONAL`,
     adaptive `B2_LARGE_LG_FUSION`, `B2_MULTICORE_SYNC_FA`, and E1 `B_E1_SAFE_SDPA` /
     `B_E1_MIX_SOFTMAX_SDPA` + Stage-2 `B4_MICROARCH_SPACE`).
  2. `KNOWN_BARE_COMPILER_ENVS` + `compute_compiler_env_cache_tag` single source of truth so
     bare compiler knobs (`CODEGEN_MAX_TILING_NUM`, `MAX_SYNC_LAYERS`, `MIX_SOFTMAX_*`, etc.)
     are scrubbed from host shells AND hashed into HBDK `_env<sha8>` cache buckets.
  3. `PAIRWISE_MUTEX_RULES` + `resolve_pairwise_env_mutexes` blocking proven non-additive /
     bad-layout pairs (`neg-06ea223c9ec7`, `neg-seed-disjoint-load-plus-mlp-quant-non-additive`,
     `neg-seed-multicore-auto-generic-and-probe-explosion`).
  4. `probe_supported_compiler_envs` + `filter_env_for_toolchain` scanning `.so` binaries so
     unsupported knobs on older/newer `hbdk4` builds are dropped cleanly before compilation.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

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

# Bare compiler knobs from `hbdk/include/hbdk/Support/EnvVarSetup.h` lacking `HBDK_`/`DEV_B30_` prefix (R-04)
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
SCRUB_ENV_EXACT: Tuple[str, ...] = KNOWN_BARE_COMPILER_ENVS

MAX_AUTO_LAYER_GROUP_SIZE = 100
MAX_SAFE_L1M_TIGHT_RETRY = 1
LARGE_SDPA_OP_THRESHOLD = 2800
BEV_L2M0_SKIP_GENFUSION_OPS = 3000
DEFAULT_HOIST_MIN_COMPUTE_OPS = "120"

# Tier B1: Safe Core (universally E0 0-Byte Bit-Exact)
B1_SAFE_CORE: Dict[str, str] = {
    "HBDK_POST_DP_LG_COALESCE": "1",
    "HBDK_POST_DP_LG_COALESCE_LOOKAHEAD": "1",
    "HBDK_POST_DP_LG_COALESCE_MAX_OPS": "800",
    "HBDK_POST_DP_LG_COALESCE_MAX_TILES": "16",
    "HBDK_DP_EXEMPT_SMALL_OUTPUT_DEFINER": "1",
    "HBDK_I16F_CONV_WEIGHT_REUSE": "1",
    "HBDK_SPLAT_LOAD_TO_CONST_GEN": "1",
    "HBDK_VPU_FUSION_FOLD_TRAILING_SLICE": "1",
    "HBDK_VPU_WARP2D_SI16_FAST": "1",
    "DEV_B30_DISABLE_WARP_SPLIT_AT_HW": "0",
}

# Tier B2: Graph Cleanup + Attention Pre-Layout (E0 Bit-Exact)
B2_GRAPH_CLEANUP: Dict[str, str] = {
    "HBDK_BATCH_SAME_WEIGHT_LINEAR": "1",
    "HBDK_CANONICALIZE_TRANSPOSE_CONCAT": "1",
    "HBDK_CONCAT_PREFER_HEAD_SPLIT_LAYOUT": "1",
    "HBDK_PAD_THROUGH_CONCAT": "1",
    "HBDK_RESHAPE_PRESERVE_USER_LAYOUT": "1",
    "HBDK_SDPA_SINK_KV_PREP": "1",
    "HBDK_SDPA_VAE_CLEANUP": "1",
    "HBDK_UNFOLD_SMALL_Q_SDPA_MAX_Q": "256",
    "HBDK_FOLD_MULTIUSE_SLICE": "1",
    "HBDK_SPLIT_DISJOINT_LOAD_SLICES": "1",
}

# Tier B1.5: Universal Single/Multi-Core L1M + VPU Core (E0 Bit-Exact, non-L2M)
# Rescued from PV DT R4 (`pv_r4_e1_tok2d_e0flags`: -855.5 us, -28.5 MB DDR, -34.0 MB L2M, -12,686 ACU insts):
# `HBDK_MLP_POST_SPLIT_FUSE_QUANT=1` was previously trapped inside `B2_MULTICORE_SYNC_FA` (`core_num > 1` only).
B1_5_L1M_VPU_CORE: Dict[str, str] = {
    "HBDK_MLP_POST_SPLIT_FUSE_QUANT": "1",
    "HBDK_GENERIC_ADAPTIVE_L1M": "1",
    "DEV_B30_ENABLE_VPU_EXTRA_OP": "1",
    "HBDK_SPLAT_LOAD_TO_CONST_GEN": "4096",
}

# Tier B2-MC: Multi-Core Sync Elision & FlashAttention Track-1 Stack (`core_num > 1`, E0)
B2_MULTICORE_SYNC_FA: Dict[str, str] = {
    "HBDK_GENERAL_SYNC_ELIDE": "1",
    "HBDK_SYNC_ALLTOALL_NARROW": "2",
    "HBDK_SYNC_SPARSE_NARROW": "1",
    "HBDK_SYNC_SUBGROUP_ALLTOALL_NARROW": "1",
    "HBDK_SYNC_ALLGATHER_OWNER_CONCAT": "2",
    "HBDK_SCG_ALLOW_INTERNAL_MODULE_OUTPUT_COMPOSE": "1",
    "DEV_B30_ATTN_KEEP_SLICE_LAYOUT": "1",
    "HBDK_FA_PULL_BROADCAST_INTO_FUSION": "1",
    "HBDK_FA_QK_SCALE_FOLD": "1",
    "HBDK_FA_SEQ_OUTER_HEAD_INNER_SCHED": "1",
    "HBDK_MLP_POST_SPLIT_FUSE_QUANT": "1",
    "MAX_SYNC_LAYERS": "120",
}

# J6M (B30GA, 1 core, 6 MiB L1M, no L2M) guardrails & compact preset overrides
_J6M_CHIP_ALIASES = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2"})
B30GA_FORBIDDEN_ENVS: frozenset[str] = frozenset({
    "DEV_B30_ATTN_OPROJ_SPLIT",
    "HBDK_L2M_SMART_BUDGET",
    *B2_MULTICORE_SYNC_FA.keys(),
})
B1_J6M_COMPACT_OVERRIDES: Dict[str, str] = {
    "HBDK_POST_DP_LG_COALESCE_MAX_OPS": "480",
    "HBDK_POST_DP_LG_COALESCE_MAX_TILES": "12",
}
J6M_LG_MICROGRID: Tuple[int, ...] = (24, 36, 48, 60)


def _is_j6m_chip(chip_or_march: Optional[str]) -> bool:
    return bool(chip_or_march) and str(chip_or_march).strip().lower() in _J6M_CHIP_ALIASES


def filter_env_for_chip(env: Mapping[str, str], chip_or_march: Optional[str]) -> Dict[str, str]:
    """Strip chip-incompatible env knobs (B30GA removes B30PA-only, multicore, and L2M knobs)."""
    if not _is_j6m_chip(chip_or_march):
        return dict(env)
    out = {k: v for k, v in env.items() if k not in B30GA_FORBIDDEN_ENVS}
    out["DEV_ENABLE_L2M_WEIGHT"] = "0"
    return out

# Stage-2 Micro-architectural search space for `deep-explore` (strictly E0 bit-exact)
# Note: `HBDK_DEV_B30_LOAD_BURST_LEN` and `HBDK_DEV_B30_STORE_BURST_LEN` non-default overrides (`8`, `15`)
# are excluded because they trigger J6P BPU exception 557 + `arm-smmu-v3 CMD_SYNC timeout` hardware hangs!
B4_MICROARCH_SPACE: Dict[str, Tuple[str, ...]] = {
    "CODEGEN_MAX_TILING_NUM": ("6000", "12000", "24000"),
    "CODEGEN_KEEP_PARTIAL_SIZE": ("0", "65536", "262144"),
    "DEV_B30_ENABLE_REDUCE_SLICE_LAYOUT": ("0", "1"),
    "DEV_B30_SET_ARBITRATION_PRIORITY": ("0", "1"),
}

# E1-only SDPA stacks (strictly restricted to `ako/e1-opt` branch; R-02 split for `neg-ef34a73290ad`)
B_E1_SAFE_SDPA: Dict[str, str] = {
    "HBDK_SDPA_FUSE_MASK_SUMIN": "1",
    "HBDK_SDPA_FUSE_SOFTMAX_QUANT": "1",
    "HBDK_SDPA_QK_SCALE_FOLD": "1",
    "HBDK_I16F_FFN_SPLIT_K_SIZE": "2048",
}

B_E1_MIX_SOFTMAX_SDPA: Dict[str, str] = {
    **B_E1_SAFE_SDPA,
    "MIX_SOFTMAX_DETECT": "1",
    "MIX_SOFTMAX_VAE_RATIO": "10",
    "MIX_SOFTMAX_VPU_RATIO": "6",
    "HBDK_MIX_SOFTMAX_MIN_Q": "240",
    "HBDK_MIX_SOFTMAX_SMALL_Q_VAE_RATIO": "10",
    "HBDK_MIX_SOFTMAX_SMALL_Q_VPU_RATIO": "5",
    "HBDK_MIX_SOFTMAX_PUSH_COMPOSE_PV": "1",
    "HBDK_VPU_SAFE_SOFTMAX_SI16": "1",
    "HBDK_VPU_SAFE_SOFTMAX_SI8_SPLIT": "1",
}

B3_CONDITIONAL_SPECS: Dict[str, Dict[str, Any]] = {
    "HBDK_NATIVE_LOAD_TO_VIEW_DDR": {
        "value": "1",
        "gate": "warp_count_eq_0",
        "evidence": "CAND-CARD-F9619F37E0 / neg-84992f434637: -353..-663 us when b30vpu.warp==0; +1.6 ms regression when warp>0",
    },
    "HBDK_L2M_SMART_BUDGET": {
        "value": "1",
        "gate": "l2m_gt_0",
        "evidence": "1204T1_dt_3in1 (12 MiB L2M): improves L2M allocation when max_l2m_size > 0; no-op/risk when L2M==0",
    },
    "DEV_ENABLE_L2M_WEIGHT": {
        "value": "0",
        "gate": "l2m_eq_0",
        "evidence": "1204T1_dt_stage12 (L2M=0): avoids spurious weight L2M tagging when baseline L2M is disabled",
    },
    "DEV_B30_ENABLE_AAE_CACHE": {
        "value": "1",
        "gate": "aae_or_warp_active",
        "evidence": "1204T1_dt_3in1: helps AAE/warp-heavy models reduce repeated AAE lookups",
    },
    "HBDK_ELTWISE_SPLIT_BY_PERF": {
        "value": "1",
        "gate": "large_graph_or_vae_exposed",
        "evidence": "1204T1_dt_3in1: splits large eltwise ops by perf model on >6k-op or VAE-heavy graphs",
    },
    "HBDK_CONV_HW_BALANCE_BROADCAST_SUMIN": {
        "value": "1",
        "gate": "conv_heavy",
        "evidence": "1204T1_dt_3in1: balances broadcast sumin across HW tiles on Conv-heavy stages",
    },
}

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

E1_ONLY_ENV_KEYS: Dict[str, str] = {
    "HBDK_SOFTMAX_USE_FAST_EXP": "Non-bit-exact softmax approximation (E1 branch only)",
    "HBDK_ENABLE_F16_SOFTMAX_APPROX": "Non-bit-exact softmax approximation (E1 branch only)",
    "DEV_B30_SOFTMAX_F16_FAST": "Non-bit-exact softmax approximation (E1 branch only)",
    "MIX_SOFTMAX_DETECT": "Near-exact MixSoftmax offload (E1 branch only)",
    "MIX_SOFTMAX_VAE_RATIO": "Near-exact MixSoftmax offload (E1 branch only)",
    "MIX_SOFTMAX_VPU_RATIO": "Near-exact MixSoftmax offload (E1 branch only)",
    "HBDK_MIX_SOFTMAX_MIN_Q": "Near-exact MixSoftmax offload (E1 branch only)",
    "HBDK_MIX_SOFTMAX_SMALL_Q_VAE_RATIO": "Near-exact MixSoftmax offload (E1 branch only)",
    "HBDK_MIX_SOFTMAX_SMALL_Q_VPU_RATIO": "Near-exact MixSoftmax offload (E1 branch only)",
    "HBDK_MIX_SOFTMAX_PUSH_COMPOSE_PV": "Near-exact MixSoftmax offload (E1 branch only)",
    "HBDK_VPU_SAFE_SOFTMAX_SI16": "Near-exact VPU SafeSoftmax SI16 (E1 branch only)",
    "HBDK_VPU_SAFE_SOFTMAX_SI8_SPLIT": "Near-exact VPU SafeSoftmax SI8 split (E1 branch only)",
    "HBDK_I16F_FFN_SPLIT_K_SIZE": "Near-exact I16F FFN Split-K accumulation order change (E1 branch only)",
    "HBDK_SDPA_FUSE_MASK_SUMIN": "Near-exact SDPA mask sumin fusion (E1 branch only)",
    "HBDK_SDPA_FOLD_ZP_CONV": "Near-exact SDPA zero-point conv fold (E1 branch only)",
    "HBDK_SDPA_FUSE_SOFTMAX_QUANT": "Near-exact SDPA softmax quant fusion (E1 branch only)",
    "HBDK_SDPA_QK_SCALE_FOLD": "Near-exact SDPA QK scale fold (E1 branch only)",
    "DEV_B30_ATTN_OPROJ_SPLIT": "Near-exact FP24 split-K o_proj split (E1 branch only)",
    "DEV_B30_ENABLE_FP_REDUCE_SUM_TILING": "Changes FP reduce-axis tiling/accumulation order (E1 branch only)",
}

E1_ONLY_EQUIV_SPEC_KEYS: Tuple[str, ...] = (
    "allow_e1_commute",
    "allow_e1_rmsnorm_fusion",
    "allow_e1_mixed_out_fq",
    "enable_f16_mul_roundtrip_elim",
    "allow_e1_linear_shaping",
)

PRESET_ALIASES: Tuple[str, ...] = (
    "none",
    "b1",
    "b1+b2",
    "b1+b2+b3",
    "large-lg",
    "multicore",
    "e1-safe",
    "e1-max-speed",
    "auto",
)

_ENV_TOKEN_RE = re.compile(
    rb"(?:HBDK|DEV_B30P|DEV_B30G|DEV_B30|DEV_ENABLE|DEV_DISABLE|CODEGEN|MIX_SOFTMAX|MAX_SYNC|MAX_LAYER)_[A-Z0-9_]{2,}"
)
_BARE_ENV_BYTES: Tuple[Tuple[str, bytes], ...] = tuple((k, k.encode("ascii")) for k in KNOWN_BARE_COMPILER_ENVS)


_VALID_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_FALSY_ENV_VALUES: Set[str] = {"0", "false", "off", "no", "disable", "disabled", ""}


def is_valid_env_key_identifier(key: str) -> bool:
    """Return True iff `key` is a strict POSIX shell identifier (prevents script command injection)."""
    return isinstance(key, str) and bool(_VALID_ENV_KEY_RE.fullmatch(key))


def is_compiler_control_env_key(key: str) -> bool:
    """Return True if `key` is a compiler control environment variable requiring scrub & cache hashing."""
    k = str(key or "").strip()
    if not k or k in PRESERVED_HOST_ENV_KEYS:
        return False
    return k in SCRUB_ENV_EXACT or any(k.startswith(pfx) for pfx in SCRUB_ENV_PREFIXES)


def compute_compiler_env_cache_tag(env_map: Optional[Mapping[str, Any]]) -> str:
    """Compute deterministic `_env<sha8>` cache bucket suffix covering BOTH prefixed and bare compiler knobs."""
    if not env_map:
        return ""
    active = sorted(
        (str(k).strip(), str(v).strip())
        for k, v in env_map.items()
        if is_compiler_control_env_key(str(k)) and str(v).strip() != ""
    )
    if not active:
        return ""
    digest = hashlib.sha256(json.dumps(active, separators=(",", ":")).encode("utf-8")).hexdigest()[:8]
    return f"_env{digest}"


def resolve_pairwise_env_mutexes(
    env_map: Mapping[str, str],
    *,
    core_num: int = 1,
    enforce_soft_mutexes: bool = False,
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Enforce R-02 pairwise exclusion rules so conflicting compiler flags never fire in one arm.

    Hard mutexes (hardware deadlocks, multi-core probe explosions, proven structural clashes) are
    always enforced. Soft model-dependent heuristics (such as `mutex_i16f_weight_reuse_vs_ffn_split_k`,
    which regressed on 1204T1 but improved PV DT step-3099 by ~230-245 us) are only dropped when
    `enforce_soft_mutexes=True` (cold-start preset synthesis) and otherwise preserved with a warning
    so inherited champion env stacks are never silently corrupted.
    """
    out = dict(env_map)
    notes: List[Dict[str, Any]] = []

    if out.get("HBDK_NATIVE_LOAD_TO_VIEW_DDR") == "1" and out.get("HBDK_RESHAPE_PRESERVE_USER_LAYOUT") == "1":
        out.pop("HBDK_RESHAPE_PRESERVE_USER_LAYOUT", None)
        notes.append({
            "rule": "mutex_native_load_vs_reshape_preserve",
            "dropped": "HBDK_RESHAPE_PRESERVE_USER_LAYOUT",
            "reason": "neg-06ea223c9ec7: NATIVE_LOAD_TO_VIEW_DDR=1 + RESHAPE_PRESERVE_USER_LAYOUT=1 causes bad layout",
        })

    if out.get("HBDK_SPLIT_DISJOINT_LOAD_SLICES") == "1" and out.get("HBDK_MLP_POST_SPLIT_FUSE_QUANT") == "1":
        if int(core_num) > 1 or enforce_soft_mutexes:
            out.pop("HBDK_SPLIT_DISJOINT_LOAD_SLICES", None)
            notes.append({
                "rule": "mutex_disjoint_load_vs_mlp_fuse_quant",
                "severity": "hard_multicore" if int(core_num) > 1 else "soft_dropped",
                "dropped": "HBDK_SPLIT_DISJOINT_LOAD_SLICES",
                "reason": "neg-seed-disjoint-load-plus-mlp-quant-non-additive: prefer MlpUp fuse-quant alone on multi-core/cold-start",
            })
        else:
            notes.append({
                "rule": "mutex_disjoint_load_vs_mlp_fuse_quant",
                "severity": "soft_warning",
                "dropped": None,
                "reason": "1-core PV DT R4 (`pv_r4_e1_tok2d_e0flags`: -855.5 us, -28.5 MB DDR) proved SPLIT_DISJOINT_LOAD_SLICES=1 + MLP_POST_SPLIT_FUSE_QUANT=1 additive on single-core; preserved for A/B",
            })

    # Hard crash guard from PV DT R5 (`pv_r5_e0_tok2d_coal1200_t24k` SIGSEGV ExitCode139 at 242m):
    # Combining CODEGEN_MAX_TILING_NUM >= 24000 + COALESCE_MAX_OPS >= 1200 + POST_SPLIT_HOIST_SMALL_INPUTS=1
    # overflows deep recursive tiling/codegen search on large graphs.
    try:
        tiling_num = int(str(out.get("CODEGEN_MAX_TILING_NUM") or "0").strip() or "0")
    except ValueError:
        tiling_num = 0
    try:
        coal_ops = int(str(out.get("HBDK_POST_DP_LG_COALESCE_MAX_OPS") or "0").strip() or "0")
    except ValueError:
        coal_ops = 0
    hoist_on = str(out.get("HBDK_POST_SPLIT_HOIST_SMALL_INPUTS") or "").strip().lower() not in _FALSY_ENV_VALUES
    if tiling_num >= 24000 and coal_ops >= 1200 and hoist_on:
        out.pop("HBDK_POST_SPLIT_HOIST_SMALL_INPUTS", None)
        notes.append({
            "rule": "mutex_tiling24k_coalesce1200_hoist_segfault",
            "severity": "hard_safety",
            "dropped": "HBDK_POST_SPLIT_HOIST_SMALL_INPUTS",
            "reason": "neg-pvdt-r5-sigsegv-rc139: CODEGEN_MAX_TILING_NUM>=24000 + COALESCE_MAX_OPS>=1200 + POST_SPLIT_HOIST_SMALL_INPUTS=1 triggers ExitCode139 SIGSEGV",
        })

    gen_val = out.get("HBDK_POST_SPLIT_GENERIC_FUSION")
    if int(core_num) > 1 and gen_val not in (None, "0", ""):
        out.pop("HBDK_POST_SPLIT_GENERIC_FUSION", None)
        out.pop("HBDK_POST_SPLIT_GENERIC_FUSION_MAX_OPS", None)
        notes.append({
            "rule": "mutex_multicore_vs_generic_fusion",
            "dropped": "HBDK_POST_SPLIT_GENERIC_FUSION",
            "reason": "neg-seed-multicore-auto-generic-and-probe-explosion: restrict post-split generic fusion to 1-core",
        })

    arb_val = str(out.get("DEV_B30_SET_ARBITRATION_PRIORITY") or "").strip().lower()
    has_burst_override = any(
        str(out.get(bk) or "").strip() not in ("", "-1")
        for bk in ("HBDK_DEV_B30_LOAD_BURST_LEN", "HBDK_DEV_B30_STORE_BURST_LEN")
    )
    if arb_val not in _FALSY_ENV_VALUES and has_burst_override:
        dropped_keys = [
            bk
            for bk in ("HBDK_DEV_B30_LOAD_BURST_LEN", "HBDK_DEV_B30_STORE_BURST_LEN")
            if bk in out
        ]
        for bk in dropped_keys:
            out.pop(bk, None)
        notes.append({
            "rule": "mutex_arb_priority_vs_dma_burst",
            "dropped": ",".join(dropped_keys),
            "reason": "neg-dt3in1-b30-arb-burst-deadlock: DEV_B30_SET_ARBITRATION_PRIORITY=1 + custom BURST_LEN deadlocks J6P B30 DMA (TO recovery bpu core0)",
        })

    if out.get("HBDK_I16F_CONV_WEIGHT_REUSE") == "1" and str(out.get("HBDK_I16F_FFN_SPLIT_K_SIZE") or "").strip() not in ("", "0"):
        if enforce_soft_mutexes:
            out.pop("HBDK_I16F_FFN_SPLIT_K_SIZE", None)
            notes.append({
                "rule": "mutex_i16f_weight_reuse_vs_ffn_split_k",
                "severity": "soft_dropped",
                "dropped": "HBDK_I16F_FFN_SPLIT_K_SIZE",
                "reason": "neg-dt3in1-i16f-splitk-vs-reuse: cold-start preset drops HBDK_I16F_FFN_SPLIT_K_SIZE under HBDK_I16F_CONV_WEIGHT_REUSE=1 (model-dependent; may help large-FFN models like PV DT)",
            })
        else:
            notes.append({
                "rule": "mutex_i16f_weight_reuse_vs_ffn_split_k",
                "severity": "soft_warning",
                "dropped": None,
                "reason": "model-dependent interaction between HBDK_I16F_CONV_WEIGHT_REUSE=1 and HBDK_I16F_FFN_SPLIT_K_SIZE; preserved explicit/champion stack (A/B via LOO)",
            })

    return out, notes


def build_large_lg_fusion_envs(signals: Mapping[str, Any]) -> Dict[str, str]:
    """Build size- and family-aware Large-LG / Generic-Fusion E0 env overrides (R-02 safe scaling)."""
    core_num = int(signals.get("core_num") or 1)
    if core_num > 1:
        return {}

    op_count = int(signals.get("op_count") or 0)
    family = str(signals.get("family") or "").lower()
    l2m_mb = signals.get("baseline_l2m_mb")
    lg_size = int(signals.get("max_layer_group_size") or 36)

    base: Dict[str, str] = {
        "HBDK_GENERIC_ADAPTIVE_L1M": "1",
        "HBDK_POST_SPLIT_HOIST_SMALL_INPUTS": "1",
        "HBDK_POST_SPLIT_HOIST_MIN_COMPUTE_OPS": DEFAULT_HOIST_MIN_COMPUTE_OPS,
        "HBDK_SCHED_L1M_TIGHT_RETRY": "1",
    }

    # Guard `neg-43c019394df7`: L2M=0 >3000-op BEV at lg>=60 must keep POST_SPLIT_GENERIC_FUSION off
    is_l2m0_large_bev = (
        l2m_mb is not None
        and float(l2m_mb) <= 0.0
        and op_count >= BEV_L2M0_SKIP_GENFUSION_OPS
        and lg_size >= 60
    )
    if is_l2m0_large_bev:
        return base

    # Guard `neg-seed-large-sdpa-genfusion8-timeout`: >2800-op SDPA caps GenFusion at "1"
    if "sdpa" in family or "transformer" in family or "dt" in family:
        gen_level = "1" if op_count > LARGE_SDPA_OP_THRESHOLD else "4"
    else:
        gen_level = "4" if op_count > 6000 else "8"

    return {
        **base,
        "HBDK_POST_SPLIT_GENERIC_FUSION": gen_level,
        "HBDK_POST_SPLIT_GENERIC_FUSION_MAX_OPS": "320",
    }


def probe_supported_compiler_envs(
    hbdk4_pkg_dir: Optional[str] = None,
    *,
    cache_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan loaded/target `hbdk4` `.so` libraries to discover supported compiler env var names."""
    root = hbdk4_pkg_dir or os.environ.get("HBDK4_COMPILER_PKG_DIR") or None
    version = None
    if not root:
        try:
            import hbdk4.compiler as _hc  # type: ignore

            mod_file = getattr(_hc, "__file__", None)
            root = os.path.dirname(os.path.abspath(mod_file)) if mod_file else None
            version = getattr(_hc, "__version__", None)
        except Exception:
            root = None
    else:
        root = os.path.abspath(os.path.expanduser(root))

    if cache_json and os.path.isfile(cache_json):
        with open(cache_json, encoding="utf-8") as fh:
            cached = json.load(fh)
        cached_dir = str(cached.get("pkg_dir") or "") if isinstance(cached, dict) else ""
        same_ver = version is None or cached.get("hbdk4_version") == version
        same_dir = (not root) or (bool(cached_dir) and os.path.abspath(cached_dir) == os.path.abspath(root))
        if isinstance(cached, dict) and same_ver and same_dir:
            return cached

    found: Set[str] = set()
    so_count = 0
    if root and os.path.isdir(root):
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                if ".so" not in fn:
                    continue
                fp = os.path.join(dp, fn)
                try:
                    with open(fp, "rb") as fh:
                        blob = fh.read()
                    so_count += 1
                    for m in _ENV_TOKEN_RE.finditer(blob):
                        found.add(m.group(0).decode("ascii", errors="ignore"))
                    for bare_k, bare_b in _BARE_ENV_BYTES:
                        if bare_b in blob:
                            found.add(bare_k)
                except OSError:
                    continue

    res = {
        "hbdk4_version": version,
        "pkg_dir": root,
        "so_scanned": so_count,
        "authoritative": bool(so_count > 0 and len(found) > 0),
        "supported_envs": sorted(found),
    }
    if cache_json:
        os.makedirs(os.path.dirname(os.path.abspath(cache_json)), exist_ok=True)
        with open(cache_json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
    return res


def filter_env_for_toolchain(
    env_map: Mapping[str, str],
    probe_result: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, str], List[str]]:
    """Drop env keys absent from an authoritative binary probe; pass through if probe unavailable."""
    if not probe_result or not probe_result.get("authoritative"):
        return dict(env_map), []
    supported = set(probe_result.get("supported_envs") or ())
    effective: Dict[str, str] = {}
    dropped: List[str] = []
    for k, v in env_map.items():
        if k in supported:
            effective[k] = v
        else:
            dropped.append(k)
    return effective, sorted(dropped)


def extract_model_signals(
    scan_doc: Optional[Mapping[str, Any]] = None,
    equiv_scan_doc: Optional[Mapping[str, Any]] = None,
    prof_summary: Optional[Mapping[str, Any]] = None,
    baseline_l2m_mb: Optional[float] = None,
    core_num: int = 1,
) -> Dict[str, Any]:
    """Extract normalized static + dynamic model signals used to gate presets & micro-grid."""
    scan = scan_doc or {}
    eq = equiv_scan_doc or {}
    prof = prof_summary or {}

    live_ops = eq.get("live_op_counts") or scan.get("op_counts") or {}
    op_count = int(scan.get("op_count") or scan.get("total_ops") or sum(int(v) for v in live_ops.values()) or 0)
    warp_keys = ("hbir.grid_sample", "hbir.warp", "b30vpu.warp", "b30.warp")
    warp_count = sum(int(live_ops.get(k) or 0) for k in warp_keys)
    if warp_count == 0 and scan.get("warp_count") is not None:
        warp_count = int(scan.get("warp_count") or 0)
    warp_known = bool(live_ops) or (scan.get("warp_count") is not None)

    conv_count = int(
        live_ops.get("hbir.conv")
        or live_ops.get("b30.conv2d")
        or scan.get("conv_count")
        or sum(int(c.get("conv_count") or c.get("conv2d") or 0) for c in (scan.get("candidates") or []))
        or 0
    )

    c0 = prof.get("core0") or {}
    exposed_us = c0.get("exposed_us") or {}
    return {
        "op_count": op_count,
        "warp_count": warp_count,
        "warp_known": warp_known,
        "conv_count": conv_count,
        "core_num": max(1, int(core_num)),
        "baseline_l2m_mb": baseline_l2m_mb,
        "aae_total_us": float(c0.get("aae_total_us") or (c0.get("other_unit_busy_us") or {}).get("AAE") or 0.0),
        "aae_skew_ratio": float(c0.get("aae_skew_ratio") or 0.0),
        "aae_exposed_us": float(exposed_us.get("AAE") or 0.0),
        "vae_exposed_us": float(exposed_us.get("VAE") or 0.0),
        "vpu_exposed_us": float(exposed_us.get("VPU") or 0.0),
        "vae_pct": float((c0.get("unit_pct") or {}).get("VAE") or 0.0),
    }


def evaluate_b3_conditional_envs(
    signals: Mapping[str, Any],
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    enabled: Dict[str, str] = {}
    decisions: List[Dict[str, Any]] = []
    l2m_mb = signals.get("baseline_l2m_mb")
    warp_known = bool(signals.get("warp_known"))
    warp_count = int(signals.get("warp_count") or 0)
    op_count = int(signals.get("op_count") or 0)
    conv_count = int(signals.get("conv_count") or 0)
    aae_active = (
        warp_count > 0
        or float(signals.get("aae_total_us") or 0.0) >= 200.0
        or float(signals.get("aae_skew_ratio") or 0.0) >= 1.5
    )
    vae_or_large = (
        op_count >= 6000
        or float(signals.get("vae_exposed_us") or 0.0) >= 300.0
        or float(signals.get("vae_pct") or 0.0) >= 25.0
    )

    gate_eval = {
        "warp_count_eq_0": (warp_known and warp_count == 0, f"warp_known={warp_known}, warp_count={warp_count}"),
        "l2m_gt_0": (l2m_mb is not None and float(l2m_mb) > 0.0, f"baseline_l2m_mb={l2m_mb}"),
        "l2m_eq_0": (l2m_mb is not None and float(l2m_mb) <= 0.0, f"baseline_l2m_mb={l2m_mb}"),
        "aae_or_warp_active": (aae_active, f"warp_count={warp_count}, aae_skew={signals.get('aae_skew_ratio')}"),
        "large_graph_or_vae_exposed": (vae_or_large, f"op_count={op_count}, vae_pct={signals.get('vae_pct')}"),
        "conv_heavy": (conv_count >= 20, f"conv_count={conv_count}"),
    }

    for env_key, spec in B3_CONDITIONAL_SPECS.items():
        gate_name = spec["gate"]
        passed, detail = gate_eval[gate_name]
        if passed:
            enabled[env_key] = str(spec["value"])
        decisions.append({
            "env": env_key,
            "value": str(spec["value"]),
            "gate": gate_name,
            "enabled": bool(passed),
            "detail": detail,
            "evidence": spec["evidence"],
        })
    return enabled, decisions


SI16_MIX_SOFTMAX_UNSAFE_MIN_Q = 1024
MAX_OPTIN_L1M_TIGHT_RETRY = 2


def is_si16_long_q_mix_softmax_unsafe(signals: Optional[Mapping[str, Any]]) -> Tuple[bool, str]:
    """Block `B_E1_MIX_SOFTMAX_SDPA` on SI16 long-Q attention (`MixSoftmaxPushComposePV.cpp:401-525`).

    PV DT R3/R4 empirical proof (`Q=2035`, SI16 `P@V` `I16F_CONV`):
      - `PUSH_COMPOSE_PV=1` clones `P@V` across pieces (`177 -> 593` TAE tiles, `+4.20 ms`, E1 FAIL);
      - `PUSH_COMPOSE_PV=0` exposes `+2.23 ms` `ComposeOp` serialization bubble and `min_cos=0.995-0.996` (E1 FAIL).
    """
    sig = signals or {}
    pv_dtype = str(sig.get("sdpa_pv_dtype") or "").strip().lower()
    try:
        max_q = int(sig.get("sdpa_max_q") or sig.get("i16f_sdpa_max_q") or 0)
    except (TypeError, ValueError):
        max_q = 0
    explicit_flag = bool(sig.get("has_si16_long_q_sdpa"))
    if explicit_flag or (pv_dtype in ("si16", "i16", "i16f", "int16") and max_q >= SI16_MIX_SOFTMAX_UNSAFE_MIN_Q):
        return (
            True,
            f"neg-pvdt-r3-si16-mix-softmax: SI16 P@V with Q={max_q or '>=1024'} triggers MixSoftmaxPushComposePV "
            "tile cloning (+4.20 ms) or ComposeOp bubble (+2.23 ms & E1 FAIL); fall back to B_E1_SAFE_SDPA",
        )
    return False, ""


def _check_numeric_guard(
    key: str,
    val: str,
    allow_large_dp_search: bool,
    *,
    allow_tight_retry_2: bool = False,
) -> Optional[str]:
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


def _is_falsy_env_value(val: str) -> bool:
    v_lo = val.strip().lower()
    if v_lo in _FALSY_ENV_VALUES:
        return True
    try:
        return int(v_lo) == 0
    except ValueError:
        return False


def validate_explicit_env(
    env_map: Mapping[str, Any],
    tier: str = "E0",
    *,
    allow_large_dp_search: bool = False,
    allow_tight_retry_2: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
    """Validate an `explicit_env` mapping against shell-injection, forbidden, numeric & tier rules."""
    violations: List[Dict[str, str]] = []
    clean: Dict[str, str] = {}
    tier_u = str(tier or "E0").strip().upper()

    for raw_k, raw_v in (env_map or {}).items():
        k = str(raw_k).strip()
        v = str(raw_v).strip()
        if not k:
            continue
        if not is_valid_env_key_identifier(k):
            violations.append({"env": k, "value": v, "severity": "HARD_BLOCK", "reason": "Invalid shell env identifier"})
            continue
        if k in HARD_FORBIDDEN_ENVS:
            bad_vals, reason = HARD_FORBIDDEN_ENVS[k]
            forbid_falsy = "0" in bad_vals
            is_falsy = _is_falsy_env_value(v)
            if (forbid_falsy and is_falsy) or ((not forbid_falsy) and (not is_falsy)):
                violations.append({"env": k, "value": v, "severity": "HARD_BLOCK", "reason": reason})
                continue
        num_err = _check_numeric_guard(k, v, allow_large_dp_search, allow_tight_retry_2=allow_tight_retry_2)
        if num_err:
            violations.append({"env": k, "value": v, "severity": "HARD_BLOCK", "reason": num_err})
            continue
        if tier_u == "E0" and k in E1_ONLY_ENV_KEYS:
            violations.append({"env": k, "value": v, "severity": "TIER_BLOCK", "reason": E1_ONLY_ENV_KEYS[k]})
            continue
        clean[k] = v

    return violations, clean


def merge_e0_champion_with_e1_overlay(
    e0_champion_env: Optional[Mapping[str, Any]],
    e1_overlay_env: Optional[Mapping[str, Any]],
    *,
    core_num: int = 1,
    signals: Optional[Mapping[str, Any]] = None,
    allow_tight_retry_2: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Enforce strict E0 -> E1 env inheritance so Stage-4 E1 never silently drops winning E0 flags.

    Returns `(clean_e1_env, audit)` where `audit` explicitly lists `dropped_from_e0`,
    `added_or_overridden`, `mutex_notes`, `violations`, and `mix_softmax_blocked`.
    """
    base_e0 = {str(k).strip(): str(v).strip() for k, v in (e0_champion_env or {}).items() if str(k).strip()}
    overlay = {str(k).strip(): str(v).strip() for k, v in (e1_overlay_env or {}).items() if str(k).strip()}

    mix_unsafe, mix_reason = is_si16_long_q_mix_softmax_unsafe(signals)
    stripped_mix_keys: List[str] = []
    if mix_unsafe:
        for mk in list(overlay.keys()):
            if mk.startswith("MIX_SOFTMAX_") or mk.startswith("HBDK_MIX_SOFTMAX_"):
                overlay.pop(mk, None)
                stripped_mix_keys.append(mk)

    # Preserve E0 champion keys by keeping soft mutexes in advisory mode (`enforce_soft_mutexes=False`)
    merged_raw, mutex_notes = resolve_pairwise_env_mutexes(
        {**base_e0, **overlay},
        core_num=core_num,
        enforce_soft_mutexes=False,
    )
    violations, clean_e1 = validate_explicit_env(
        merged_raw,
        tier="E1",
        allow_tight_retry_2=allow_tight_retry_2,
    )
    dropped_from_e0 = sorted(k for k in base_e0 if k not in clean_e1)
    added_or_overridden = sorted(k for k in clean_e1 if base_e0.get(k) != clean_e1.get(k))
    audit = {
        "inherited_e0_count": len(base_e0) - len(dropped_from_e0),
        "dropped_from_e0": dropped_from_e0,
        "added_or_overridden": added_or_overridden,
        "mutex_notes": mutex_notes,
        "violations": violations,
        "mix_softmax_blocked": bool(mix_unsafe and stripped_mix_keys),
        "mix_softmax_block_reason": mix_reason if stripped_mix_keys else "",
        "stripped_mix_keys": sorted(stripped_mix_keys),
    }
    return clean_e1, audit


def build_compiler_preset_envs(
    signals: Optional[Mapping[str, Any]] = None,
    preset_mode: str = "auto",
    tier: str = "E0",
    *,
    probe_result: Optional[Mapping[str, Any]] = None,
    chip: Optional[str] = None,
) -> Dict[str, Any]:
    """Build validated B1 / B1.5 / B1+B2 / B1+B2+B3 / Large-LG / MultiCore / E1 preset bundles."""
    sig = dict(signals or {})
    is_j6m = _is_j6m_chip(chip or sig.get("chip"))
    if is_j6m:
        sig["core_num"] = 1
        sig["baseline_l2m_mb"] = 0.0
    core_num = 1 if is_j6m else max(1, int(sig.get("core_num") or 1))
    mode = str(preset_mode or "auto").strip().lower()
    if mode not in PRESET_ALIASES:
        raise ValueError(f"Unsupported compiler preset mode '{preset_mode}'; choose from {PRESET_ALIASES}")

    b1_base = {**B1_SAFE_CORE, **B1_J6M_COMPACT_OVERRIDES} if is_j6m else dict(B1_SAFE_CORE)
    b3_env, b3_decisions = evaluate_b3_conditional_envs(sig)
    large_lg_raw = build_large_lg_fusion_envs(sig)
    mc_raw = {} if is_j6m else (dict(B2_MULTICORE_SYNC_FA) if core_num > 1 else {})

    # AKO v4.5: enable B1.5 L1M+VPU core on non-J6M models with I16F/MLP/large-graph/VPU exposure
    op_count = int(sig.get("op_count") or 0)
    i16f_ffn_count = int(sig.get("i16f_ffn_count") or 0)
    vpu_exposed = float(sig.get("vpu_exposed_us") or 0.0)
    enable_b15 = (not is_j6m) and (i16f_ffn_count > 0 or op_count >= 2500 or vpu_exposed >= 200.0)
    b15_raw = dict(B1_5_L1M_VPU_CORE) if enable_b15 else {}

    _, b1_raw = validate_explicit_env(b1_base, tier=tier)
    b1_b2_raw, mutex_b2 = resolve_pairwise_env_mutexes({**b1_base, **B2_GRAPH_CLEANUP}, core_num=core_num)
    _, b1_b2_val = validate_explicit_env(b1_b2_raw, tier=tier)

    full_raw, mutex_b3 = resolve_pairwise_env_mutexes(
        {**b1_base, **b15_raw, **B2_GRAPH_CLEANUP, **b3_env, **mc_raw},
        core_num=core_num,
    )
    _, b1_b2_b3_val = validate_explicit_env(full_raw, tier=tier)

    lg_merged, _ = resolve_pairwise_env_mutexes(
        {**b1_b2_b3_val, **B1_5_L1M_VPU_CORE, **large_lg_raw},
        core_num=core_num,
    )
    _, large_lg_val = validate_explicit_env(lg_merged, tier=tier)

    e1_safe_merged, _ = resolve_pairwise_env_mutexes(
        {**b1_b2_b3_val, **B_E1_SAFE_SDPA},
        core_num=core_num,
        enforce_soft_mutexes=True,
    )
    _, e1_safe_val = validate_explicit_env(e1_safe_merged, tier=tier)

    mix_unsafe, mix_reason = is_si16_long_q_mix_softmax_unsafe(sig)
    e1_max_overlay = B_E1_SAFE_SDPA if mix_unsafe else B_E1_MIX_SOFTMAX_SDPA
    e1_max_merged, _ = resolve_pairwise_env_mutexes(
        {**b1_b2_b3_val, **e1_max_overlay},
        core_num=core_num,
        enforce_soft_mutexes=True,
    )
    _, e1_max_val = validate_explicit_env(e1_max_merged, tier=tier)

    if is_j6m:
        b1_raw = filter_env_for_chip(b1_raw, chip or "j6m")
        b1_b2_val = filter_env_for_chip(b1_b2_val, chip or "j6m")
        b1_b2_b3_val = filter_env_for_chip(b1_b2_b3_val, chip or "j6m")
        large_lg_val = filter_env_for_chip(large_lg_val, chip or "j6m")
        e1_safe_val = filter_env_for_chip(e1_safe_val, chip or "j6m")
        e1_max_val = filter_env_for_chip(e1_max_val, chip or "j6m")

    b1, _ = filter_env_for_toolchain(b1_raw, probe_result)
    b1_5_l1m_vpu, _ = filter_env_for_toolchain(dict(B1_5_L1M_VPU_CORE) if not is_j6m else {}, probe_result)
    b1_b2, _ = filter_env_for_toolchain(b1_b2_val, probe_result)
    b1_b2_b3, _ = filter_env_for_toolchain(b1_b2_b3_val, probe_result)
    large_lg_bundle, _ = filter_env_for_toolchain(large_lg_val, probe_result)
    e1_safe, _ = filter_env_for_toolchain(e1_safe_val, probe_result)
    e1_max, _ = filter_env_for_toolchain(e1_max_val, probe_result)

    raw_mode_map = {
        "none": {},
        "b1": b1_raw,
        "b1+b2": b1_b2_val,
        "b1+b2+b3": b1_b2_b3_val,
        "large-lg": large_lg_val,
        "multicore": b1_b2_b3_val,
        "e1-safe": e1_safe_val,
        "e1-max-speed": e1_max_val,
        "auto": b1_b2_b3_val,
    }
    selected_full, dropped = filter_env_for_toolchain(raw_mode_map[mode], probe_result)

    return {
        "mode": mode,
        "b1": b1,
        "b1_5_l1m_vpu": b1_5_l1m_vpu,
        "b1_b2": b1_b2,
        "b1_b2_b3": b1_b2_b3,
        "large_lg": large_lg_bundle,
        "e1_safe": e1_safe,
        "e1_max_speed": e1_max,
        "mix_softmax_guard_blocked": bool(mix_unsafe),
        "mix_softmax_guard_reason": mix_reason,
        "selected_full": selected_full,
        "dropped_by_toolchain": dropped,
        "mutex_resolutions": mutex_b2 + mutex_b3,
        "b3_enabled": b3_env,
        "b3_decisions": b3_decisions,
        "signals": sig,
    }


def scrub_and_apply_explicit_env(
    base_env: Mapping[str, str],
    explicit_env: Optional[Mapping[str, Any]] = None,
    *,
    tier: str = "E0",
    strict: bool = False,
    allow_large_dp_search: bool = False,
    allow_tight_retry_2: bool = False,
) -> Tuple[Dict[str, str], List[str], List[Dict[str, str]]]:
    """Scrub all prefixed + bare compiler knobs from `base_env` and inject validated `explicit_env`."""
    child_env: Dict[str, str] = {}
    scrubbed: List[str] = []
    for k, v in base_env.items():
        if is_compiler_control_env_key(k):
            scrubbed.append(k)
            continue
        child_env[k] = v

    violations, clean = validate_explicit_env(
        explicit_env or {},
        tier=tier,
        allow_large_dp_search=allow_large_dp_search,
        allow_tight_retry_2=allow_tight_retry_2,
    )
    if strict and violations:
        desc = "; ".join(f"{v['env']}={v['value']} ({v['reason']})" for v in violations)
        raise ValueError(f"Blocked forbidden compiler explicit_env: {desc}")

    for k, v in clean.items():
        child_env[k] = v
    return child_env, sorted(scrubbed), violations
