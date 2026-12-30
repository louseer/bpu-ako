#!/usr/bin/env python3
"""
qat_bc_hpc_editor.py — Model-agnostic, export-free QAT HBIR (.bc) editor for
Horizon BPU (J6P / nash-p / B30-series) HpcContext injection and Pure-NHWC
canonicalization.

Key capabilities (strictly bit-exact, zero PyTorch source changes):
  1. Whole-slice & subregion Pure-NHWC canonicalization (`canonicalize_nhwc_4d`,
     `canonicalize_subregion_nhwc`) with:
     - SSA dominance-safe entry/exit transpose placement (handles interleaved
       multi-branch ops without `_canonicalize` dominance crashes);
     - Layout-aware 4D live-in detection (distinguishes genuine NCHW tensors,
       already-NHWC `channelLast` conv/pool/resize/bn tensors, and non-spatial
       4D token tensors `[B, A, T, D]`);
     - Native 4D NHWC rewriting for `hbir.layernorm`, `keepDim=true` reductions
       (`hbir.reduce_mean`, `hbir.reduce_sum`, `hbir.reduce_max`, `hbir.reduce_min`),
       `hbir.tile`, 4D `[1, C, 1, 1]` broadcast constants, `hbir.pad`,
       `hbir.slice`, `hbir.concat`, 6D `pixel_shuffle`, and extended elementwise ops;
     - Graceful NCHW island fallback (`allow_nchw_island_fallback=True`) for
       exotic 4D ops instead of hard crashing.
  2. Automatic boundary-only dangling `activation_pre_process` trimming
     (`trim_dangling_exit_pre_process`) — keeps internal `activation_pre_process`
     intact for convex fusion while stripping trailing exit quantizers that
     would cause ±1..4 LSB drift.
  3. Cross-version HBDK compatibility (4.11.x `loc_info` vs 4.14+ `name` on
     `HpcContext`, safe subprocess BC probing & track-preserving MLIR roundtrip).
  4. Shared NHWC input-view hoisting (`hoist_shared_nhwc_view`), VPU `hbir.warp`
     branch topological hoisting (`move_branch_before`), and 6 auto-enforced
     Forbidden Zone guardrails (including 3x3 halo tiling & LLM MLP split blocks).
"""

from __future__ import annotations

import collections
import inspect
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from hbdk4.compiler import convert, load, save, statistics
from hbdk4.compiler.hpc import (
    HpcContext,
    HpcInfo,
    Layout,
    MemorySpace,
    bind_hpc_value_info,
    pack_hpc_ops,
)
from hbdk4.compiler._mlir_libs._mlir.ir import (
    ArrayAttr,
    Attribute,
    Block,
    BoolAttr,
    InsertionPoint,
    IntegerAttr,
    IntegerType,
    Operation,
    RankedTensorType,
    Value,
)

from qat_bc_graph_passes import (
    align_io_to_reference_hbm,
    choose_adaptive_hpc_memory,
    commute_resize2d_and_1x1_conv,
    eliminate_converted_hbtl_casts,
    eliminate_redundant_transposes_and_fq,
    fuse_sibling_1x1_convs_and_linears,
    inspect_hbm_elf_payload,
    inspect_reference_hbm,
    partition_into_l1m_blocks,
    scan_graph_optimization_opportunities,
)

__all__ = [
    "HpcRegionSpec",
    "QatBcHpcEditor",
    "RegionBoundary",
    "SUPPORTED_FUSION_TYPES",
    "align_io_to_reference_hbm",
    "build_layout_map",
    "build_memory_space_map",
    "capture_compile_remarks",
    "check_bc_loadable_subprocess",
    "choose_adaptive_hpc_memory",
    "collect_const_chain",
    "commute_resize2d_and_1x1_conv",
    "detect_bc_stage",
    "eliminate_converted_hbtl_casts",
    "eliminate_redundant_transposes_and_fq",
    "fuse_sibling_1x1_convs_and_linears",
    "has_spatial_halo_conv",
    "inspect_hbm_elf_payload",
    "inspect_reference_hbm",
    "is_decomposed_sdpa_region",
    "is_pure_const_tree",
    "is_spatial_splitting_tiling",
    "is_swiglu_or_linear_mlp_region",
    "is_token_3d_generic_region",
    "mod_prefix_hit",
    "parse_compile_remarks",
    "parse_mod_name",
    "partition_into_l1m_blocks",
    "scan_graph_optimization_opportunities",
]

PIXEL_SHUFFLE_DIMS = [0, 1, 4, 2, 5, 3]
NCHW_TO_NHWC_DIMS = [0, 2, 3, 1]
NHWC_TO_NCHW_DIMS = [0, 3, 1, 2]
NCHW_AXIS_TO_NHWC = {0: 0, 1: 3, 2: 1, 3: 2}

# HBIR 4D ops whose primary 4D feature-map input/output are natively NHWC (channelLast)
CHANNEL_LAST_4D_OPS = frozenset({
    "hbir.conv",
    "hbir.conv2d",
    "hbir.convtranspose",
    "hbir.batchnorm",
    "hbir.resize2d",
    "hbir.avg_pool",
    "hbir.max_pool",
    "hbir.warp",
    "hbir.grid_sample",
})

LAYOUT_AGNOSTIC_4D = frozenset({
    "qnt.const_fake_quant",
    "qnt.barrier",
    "qnt.quantize",
    "qnt.dequantize",
    "hbir.cast_type",
    "hbir.relu",
    "hbir.leaky_relu",
    "hbir.sigmoid",
    "hbir.tanh",
    "hbir.silu",
    "hbir.gelu",
    "hbir.hard_sigmoid",
    "hbir.hard_swish",
    "hbir.abs",
    "hbir.neg",
    "hbir.exp",
    "hbir.sqrt",
    "hbir.rsqrt",
    "hbir.sin",
    "hbir.cos",
    "hbir.add",
    "hbir.sub",
    "hbir.mul",
    "hbir.div",
    "hbir.max",
    "hbir.min",
    "hbir.pow",
    "hbir.clip",
    "hbir.concat",
    "hbir.where",
    "hbir.equal",
    "hbir.not_equal",
    "hbir.less",
    "hbir.less_equal",
    "hbir.greater",
    "hbir.greater_equal",
    "hbir.logical_and",
    "hbir.logical_or",
    "hbir.logical_not",
    "hbir.lut",
    "hbir.table_lookup",
    "hbir.nash_flt",
    "hbir.nash_flt_f16",
})

REDUCE_4D_OPS = frozenset({
    "hbir.reduce_mean",
    "hbir.reduce_sum",
    "hbir.reduce_max",
    "hbir.reduce_min",
})

# Ops that should never be wrapped inside HpcContext on J6P/B30P.
FORBIDDEN_IN_HPC_OPS = frozenset({
    "hbir.warp",      # Forbidden Zone #1: breaks remove_io_op grid quant folding -> Bit-Exact failure
    "hbir.softmax",   # Forbidden Zone #4: blocks automatic High-Performance Flash-SDPA (+26% lat, 12.5x DDR)
})

_HPC_INIT_PARAMS = inspect.signature(HpcContext.__init__).parameters
_HPC_CONTEXT_SUPPORTS_NAME = "name" in _HPC_INIT_PARAMS
_HPC_CONTEXT_SUPPORTS_LOC_INFO = "loc_info" in _HPC_INIT_PARAMS
_HPC_CONTEXT_SUPPORTS_GDN = "gdn_presplit" in _HPC_INIT_PARAMS and "gdn_merge" in _HPC_INIT_PARAMS

SUPPORTED_FUSION_TYPES = frozenset({"Generic", "MLP", "QKV_PROJECTION", "GDN_GENERIC"})


def build_layout_map() -> Dict[str, Any]:
    """Dynamically enumerate all `hbdk4.compiler.hpc.Layout` members (`Ls*`, all 10 series)."""
    return {
        attr: getattr(Layout, attr)
        for attr in dir(Layout)
        if attr.startswith("Ls") and not attr.startswith("_")
    }


def build_memory_space_map() -> Dict[str, Any]:
    """Dynamically enumerate all `hbdk4.compiler.hpc.MemorySpace` members."""
    return {
        attr: getattr(MemorySpace, attr)
        for attr in ("L1M", "L2M", "Ddr", "Auto")
        if hasattr(MemorySpace, attr)
    }


def _make_hpc_context(
    infos_in,
    ctx,
    block: Block,
    loc_info: str,
    fusion_type: str = "Generic",
    gdn_presplit: Optional[str] = None,
    gdn_merge: Optional[str] = None,
) -> HpcContext:
    """Version-compatible HpcContext constructor decoupling human `loc_info` from compiler `fusion_type` (`name`).

    In HBDK 4.14+, `HpcContext(infos, loc_info=..., ctx=..., block=..., name=...)` routes
    `name` through `symbolizeFusionType(fusionName)` (`Generic` / `MLP` / `QKV_PROJECTION` /
    `GDN_GENERIC`), while `loc_info` preserves the human-readable region label.
    """
    eff_ft = fusion_type if fusion_type in SUPPORTED_FUSION_TYPES else "Generic"
    kwargs: Dict[str, Any] = {"ctx": ctx, "block": block}
    if _HPC_CONTEXT_SUPPORTS_LOC_INFO:
        kwargs["loc_info"] = loc_info
    if _HPC_CONTEXT_SUPPORTS_NAME:
        kwargs["name"] = "" if eff_ft == "Generic" else eff_ft
    if eff_ft == "GDN_GENERIC":
        if not _HPC_CONTEXT_SUPPORTS_GDN:
            raise RuntimeError(
                "HpcContext fusion_type='GDN_GENERIC' requires HBDK 4.16+ (`gdn_presplit`/`gdn_merge` unavailable)."
            )
        from hbdk4.compiler import hpc as _hpc_mod

        if gdn_presplit and hasattr(_hpc_mod, "GdnPresplit"):
            kwargs["gdn_presplit"] = getattr(_hpc_mod.GdnPresplit, str(gdn_presplit))
        if gdn_merge and hasattr(_hpc_mod, "GdnMerge"):
            kwargs["gdn_merge"] = getattr(_hpc_mod.GdnMerge, str(gdn_merge))
    return HpcContext(infos_in, **kwargs)


_REMARK_DETECTED_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("flash_attention", r"High performance Flash Attention Detected"),
    ("sdpa", r"High performance Scaled Dot Product Attention Detected"),
    ("gqa", r"High performance Group Query Attention Detected"),
    ("qkv_projection", r"High performance QKV Projection Detected"),
    ("mlp_up", r"MLP split:\s*MlpUp created"),
    ("mlp_down", r"MLP split:\s*MlpDown created"),
    ("moe", r"High performance Mixture of Experts Detected"),
)

_REMARK_UNFOLD_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("codegen_failed", r"Codegen Failed"),
    ("perf_regression", r"Perf Regression(?:\s*\([^)]+\))?"),
    ("gdn_unfold", r"GdnGeneric Unfold"),
    ("tiling_failed", r"Tiling generic op failed"),
    ("unfold_generic", r"UnFoldFusionNotInB30Fusion|without tiling info.*convert to b30 fusion failed"),
)


def parse_compile_remarks(log_text: str) -> Dict[str, Any]:
    """Parse HBDK4 / MLIR compile diagnostic remarks for auto-HPC detection & fusion unfold reasons."""
    detected: Dict[str, int] = {}
    for key, pat in _REMARK_DETECTED_PATTERNS:
        cnt = len(re.findall(pat, log_text, flags=re.IGNORECASE))
        if cnt > 0:
            detected[key] = cnt

    unfold_reasons: Dict[str, int] = {}
    for key, pat in _REMARK_UNFOLD_PATTERNS:
        cnt = len(re.findall(pat, log_text, flags=re.IGNORECASE))
        if cnt > 0:
            unfold_reasons[key] = cnt

    unfolded_total = sum(unfold_reasons.values())
    excerpt_lines: List[str] = []
    for ln in log_text.splitlines():
        if any(
            tok in ln
            for tok in (
                "High performance ",
                "MLP split:",
                "Codegen Failed",
                "Perf Regression",
                "GdnGeneric Unfold",
                "Tiling generic op failed",
                "remark:",
            )
        ):
            excerpt_lines.append(ln.strip())
            if len(excerpt_lines) >= 30:
                break

    return {
        "detected_counts": detected,
        "detected_total": sum(detected.values()),
        "unfold_reasons": unfold_reasons,
        "unfolded_cnt": unfolded_total,
        "remark_excerpts": excerpt_lines,
    }


def capture_compile_remarks(compile_fn: Callable[[], Any], log_path: Optional[str] = None) -> Tuple[Any, Dict[str, Any]]:
    """Run `compile_fn()` while capturing OS-level fd 1/2 (C++ MLIR remarks) and return `(result, remarks_dict)`."""
    import os
    import tempfile

    sys.stdout.flush()
    sys.stderr.flush()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    tmp_f = tempfile.NamedTemporaryFile(mode="w+b", prefix="hbdk_remarks_", suffix=".log", delete=False)
    tmp_path = tmp_f.name
    tmp_f.close()
    try:
        with open(tmp_path, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                res = compile_fn()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved_out, 1)
                os.dup2(saved_err, 2)
        with open(tmp_path, "r", encoding="utf-8", errors="replace") as rf:
            raw_log = rf.read()
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as lf:
                lf.write(raw_log)
        return res, parse_compile_remarks(raw_log)
    finally:
        os.close(saved_out)
        os.close(saved_err)
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def check_bc_loadable_subprocess(bc_path: str, timeout: int = 60) -> Tuple[bool, str]:
    """Probe `hbdk4.compiler.load(bc_path)` in a child process to catch C++ aborts safely.

    Some cross-version BCs (e.g., HBDK 4.9 converted deploy BCs loaded in 4.14+
    with `illegal original mac num at different precision`) call C++ `abort()`
    instead of raising a Python exception. Running a lightweight probe prevents
    crashing the caller and returns actionable diagnostics.
    """
    probe_code = (
        "import sys\n"
        "from hbdk4.compiler import load\n"
        "m = load(sys.argv[1])\n"
        "ops = list(m.functions[0].op.regions[0].blocks[0].operations)\n"
        "dialects = sorted({o.name.split('.')[0] for o in ops if '.' in o.name})\n"
        "print('OK|' + ','.join(dialects) + '|' + str(len(ops)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, bc_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode == 0 and "OK|" in proc.stdout:
        for line in proc.stdout.splitlines():
            if line.startswith("OK|"):
                return True, line.strip()
        return True, proc.stdout.strip()
    err_msg = (proc.stderr or "") + "\n" + (proc.stdout or "")
    return False, f"returncode={proc.returncode}: {err_msg.strip()[-800:]}"


def _iter_module_ops_recursive(module: Any):
    """Yield every MLIR operation across all functions and nested regions (no truncation)."""
    funcs = list(getattr(module, "functions", ()) or ())
    roots = [getattr(fn, "op", fn) for fn in funcs] if funcs else [getattr(getattr(module, "module", module), "operation", module)]
    stack = list(roots)
    while stack:
        cur = stack.pop()
        for reg in getattr(cur, "regions", ()) or ():
            for blk in getattr(reg, "blocks", ()) or ():
                for child in getattr(blk, "operations", ()) or ():
                    yield child
                    if getattr(child, "regions", None):
                        stack.append(child)


def detect_bc_stage(module) -> Dict[str, Any]:
    """Classify whether a loaded BC is pure pre-convert QAT HBIR (`hbir`+`qnt`) or contains converted backend ops (`b30*`/`b25`/`hbdk`/`hbtl`)."""
    ops = list(_iter_module_ops_recursive(module))
    dialects = collections.Counter(str(o.name).split(".")[0] for o in ops if "." in str(o.name))
    has_hbir = dialects.get("hbir", 0) > 0
    has_backend = any(
        cnt > 0 and (d.startswith("b30") or d in ("hbdk", "hbtl", "b25"))
        for d, cnt in dialects.items()
    )
    if has_backend and has_hbir:
        stage = "hybrid_backend_bc"
    elif has_backend:
        stage = "converted_backend_bc"
    elif has_hbir:
        stage = "qat_hbir_bc"
    else:
        stage = "unknown"
    return {
        "stage": stage,
        "total_ops": len(ops),
        "dialects": dict(dialects),
    }


def is_decomposed_sdpa_region(region_ops: Sequence[Operation]) -> bool:
    """Detect both monolithic `hbir.softmax` and decomposed HBIR Flash-SDPA patterns."""
    op_names = {op.name for op in region_ops}
    if "hbir.softmax" in op_names:
        return True
    has_matmul = "hbir.matmul" in op_names
    has_decomposed_softmax = (
        "hbir.reduce_max" in op_names
        and "hbir.reduce_sum" in op_names
        and any(
            op.name in ("hbir.exp", "hbir.nash_flt_f16", "hbir.nash_flt")
            or "softmax" in parse_mod_name(op).lower()
            for op in region_ops
        )
    )
    return has_matmul and has_decomposed_softmax


def is_swiglu_or_linear_mlp_region(region_ops: Sequence[Operation]) -> bool:
    """Detect non-4D-Conv Linear/SwiGLU MLP regions (Forbidden Zone #6: ADF-2B MLP +17% regression)."""
    conv_cnt = sum(1 for o in region_ops if o.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"))
    if conv_cnt > 0:
        return False
    linear_cnt = sum(1 for o in region_ops if o.name in ("hbir.linear", "hbir.matmul"))
    return linear_cnt >= 2


def parse_mod_name(op: Operation) -> str:
    """Extract PyTorch module path from HBIR MLIR debug_info / layerName location."""
    loc_s = str(op.location)
    m = re.search(r'"Mod"\s*:\s*"([^"]+)"', loc_s)
    if m:
        return m.group(1)
    m2 = re.search(r'layerName\s*=\s*"([^"]+)"', loc_s)
    return m2.group(1) if m2 else ""


def mod_prefix_hit(mod: str, prefixes: Sequence[str]) -> bool:
    """Prefix match on module paths; substring hits must start at a dot boundary.

    Prevents `backbone.mod4.0` from matching `side_backbone.mod4.0` and creating
    non-contiguous cross-branch sets (`operand #0 does not dominate this use`).
    """
    for p in prefixes:
        if not p:
            continue
        if mod.startswith(p) and (len(mod) == len(p) or mod[len(p)] == "."):
            return True
        pos = mod.find(p)
        while pos != -1:
            end_ok = (pos + len(p) == len(mod)) or (mod[pos + len(p)] == ".")
            if (pos == 0 or mod[pos - 1] == ".") and end_ok:
                return True
            pos = mod.find(p, pos + 1)
    return False


def parse_op_name(op: Operation) -> str:
    """Extract PyTorch OP tag from HBIR MLIR debug_info location."""
    m = re.search(r'"OP"\s*:\s*"([^"]+)"', str(op.location))
    return m.group(1) if m else ""


def is_pure_const_tree(val: Value, memo: Dict[Value, bool]) -> bool:
    """Return True if `val` is computed solely from `hbir.constant` and static const transforms."""
    if val in memo:
        return memo[val]
    owner = val.owner
    if not isinstance(owner, Operation):
        memo[val] = False
        return False
    if owner.name == "hbir.constant":
        memo[val] = True
        return True
    if owner.name in ("qnt.const_fake_quant", "hbir.transpose", "hbir.cast_type", "hbir.reshape"):
        if len(owner.operands) == 0:
            memo[val] = False
            return False
        res = all(is_pure_const_tree(o, memo) for o in owner.operands)
        memo[val] = res
        return res
    memo[val] = False
    return False


def collect_const_chain(
    val: Value,
    out_ops: List[Operation],
    seen: Set[Operation],
    memo: Dict[Value, bool],
) -> None:
    """Collect the pure constant producer DAG feeding `val` in topological order."""
    if not is_pure_const_tree(val, memo):
        return
    owner = val.owner
    if not isinstance(owner, Operation) or owner in seen:
        return
    for operand in owner.operands:
        collect_const_chain(operand, out_ops, seen, memo)
    seen.add(owner)
    out_ops.append(owner)


def is_warp_grid_tensor(ty: RankedTensorType) -> bool:
    """Check for 4D [N, H, W, 2] sampling grid tensors used by hbir.warp / hbir.grid_sample."""
    if not isinstance(ty, RankedTensorType) or ty.rank != 4:
        return False
    sh = list(ty.shape)
    return sh[3] == 2 and sh[1] >= 4 and sh[2] >= 4


def is_spatial_splitting_tiling(tiling: Optional[Sequence[Tuple[int, int]]]) -> bool:
    """Return True if `tiling` actually splits any axis (`tiling_num > 1`).

    Empirical finding (V1, 1204T1):
      - `tiling=[(1, 1)]` (all `num <= 1`) is a non-splitting sentinel that passes
        `convert()` / `b30-opt` halo safety while activating explicit `Layout`
        and `MemorySpace` lowering inside `hbdk.fusion` (unlike `tiling=None`,
        where `L1M` and `L2M` compile to byte-identical HBMs).
      - Any entry with `num > 1` (e.g. `[(-3, 32)]` or `[(1, 2)]`) performs
        real spatial tiling and triggers halo overlap explosion / stride-2
        codegen failure on `3x3` conv chains.
    """
    if not tiling:
        return False
    return any(int(num) > 1 for _, num in tiling)


def is_token_3d_generic_region(region_ops: Sequence[Operation]) -> bool:
    """Return True if `region_ops` contains 0 4D Conv ops and its non-constant
    activation compute ops operate on 3D token tensors (`rank == 3`).

    Empirical finding (V2, 1204T1 `ate0` / `dit0_blk0`): wrapping 3D token blocks
    in Generic `HpcContext` (`name` not in `{MLP, QKV_PROJECTION}`) fails `b30-opt`
    with `Codegen Failed`.
    """
    conv_cnt = sum(1 for o in region_ops if o.name in ("hbir.conv", "hbir.conv2d", "hbir.convtranspose"))
    if conv_cnt > 0:
        return False
    const_memo: Dict[Value, bool] = {}
    act_ranks: List[int] = []
    for o in region_ops:
        if not o.name.startswith("hbir.") or o.name in ("hbir.constant", "hbir.info"):
            continue
        if len(o.results) == 1 and is_pure_const_tree(o.results[0], const_memo):
            continue
        for r in o.results:
            if isinstance(r.type, RankedTensorType):
                act_ranks.append(r.type.rank)
    return bool(act_ranks) and all(rk == 3 for rk in act_ranks)


def has_spatial_halo_conv(region_ops: Sequence[Operation]) -> bool:
    """Return True if any `hbir.conv` / `hbir.conv2d` in `region_ops` has kernel H>1 or W>1."""
    for op in region_ops:
        if op.name in ("hbir.conv", "hbir.conv2d") and len(op.operands) >= 2:
            w_ty = op.operands[1].type
            if isinstance(w_ty, RankedTensorType) and w_ty.rank == 4:
                w_sh = list(w_ty.shape)
                # HBIR channelLast conv weight is [Co, Kh, Kw, Ci]; NCHW is [Co, Ci, Kh, Kw]
                ch_last = "true" in str(op.attributes["channelLast"]).lower() if "channelLast" in op.attributes else True
                kh, kw = (w_sh[1], w_sh[2]) if ch_last else (w_sh[2], w_sh[3])
                if kh > 1 or kw > 1:
                    return True
    return False


@dataclass(frozen=True)
class HpcRegionSpec:
    """Declarative specification for one HpcContext fusion region."""

    name: str
    op_indices: Tuple[int, ...] = ()
    mod_prefixes: Tuple[str, ...] = ()
    predicate: Optional[Callable[[int, Operation], bool]] = None
    fusion_type: str = "Generic"  # "Generic" | "MLP" | "QKV_PROJECTION" | "GDN_GENERIC"
    gdn_presplit: Optional[str] = None  # e.g. "P4" | "P8" | "P16" | "P32" (HBDK 4.16+)
    gdn_merge: Optional[str] = None     # e.g. "M1" | "M2" | "M4" (HBDK 4.16+)
    in_layout: Layout = Layout.Ls16WxC
    out_layout: Layout = Layout.Ls16WxC
    in_layouts_by_idx: Dict[int, Layout] = field(default_factory=dict)
    out_layouts_by_idx: Dict[int, Layout] = field(default_factory=dict)
    tiling: Optional[List[Tuple[int, int]]] = None
    tiling_output_idx: int = 0
    tiling_by_idx: Dict[int, Optional[List[Tuple[int, int]]]] = field(default_factory=dict)
    memory: MemorySpace = MemorySpace.L2M
    memory_by_idx: Dict[int, MemorySpace] = field(default_factory=dict)
    exclude_ops: Tuple[str, ...] = ()
    auto_trim_dangling_pre_process: bool = True
    allow_forbidden_ops: bool = False
    allow_dangling_pre_process: bool = False
    allow_halo_tiling: bool = False


@dataclass(frozen=True)
class RegionBoundary:
    """Summary returned by `wrap_region` for logging and auditing."""

    name: str
    op_count: int
    live_in_types: Tuple[str, ...]
    live_out_types: Tuple[str, ...]
    hoisted_const_count: int
    evicted_unrelated_count: int
    trimmed_exit_pre_process_count: int = 0


class QatBcHpcEditor:
    """Unified QAT HBIR (.bc) editor for slice-level and full-model HpcContext optimization."""

    def __init__(self, module):
        stage_info = detect_bc_stage(module)
        if stage_info["stage"] != "qat_hbir_bc":
            raise ValueError(
                f"Input module stage is '{stage_info['stage']}' (dialects={stage_info['dialects']}). "
                f"bpu-qat-bc-hpc-opt strictly requires a pure pre-convert QAT HBIR .bc (`hbir.*` + `qnt.*`)."
            )
        self.module = module
        self.func = module.functions[0]
        self.block: Block = self.func.op.regions[0].blocks[0]
        self.ctx = module.module.context
        self.shared_nhwc: Dict[Value, Value] = {}
        self._created_boundary_ops: Set[Operation] = set()
        self._last_canonicalized_ops: Set[Operation] = set()
        self._retired_nchw_ops: List[Operation] = []

    @classmethod
    def from_file(cls, bc_path: str, safe_probe: bool = False) -> "QatBcHpcEditor":
        if safe_probe:
            ok, msg = check_bc_loadable_subprocess(bc_path)
            if not ok:
                raise RuntimeError(
                    f"HBDK failed to load '{bc_path}' safely ({msg}). "
                    f"If this is an older HBDK BC hitting 'illegal original mac num', "
                    f"run `scan_and_slice_bc.py sanitize-bc` in the older venv with enable_debug_info=True."
                )
        return cls(load(bc_path))

    @property
    def ops(self) -> List[Operation]:
        return list(self.block.operations)

    # ------------------------------------------------------------------
    # Attribute helpers
    # ------------------------------------------------------------------
    def _i64_array(self, vals: Sequence[int]) -> ArrayAttr:
        i64 = IntegerType.get_signless(64, self.ctx)
        return ArrayAttr.get([IntegerAttr.get(i64, int(v)) for v in vals], self.ctx)

    @staticmethod
    def _int_list(op: Operation, key: str) -> List[int]:
        return [IntegerAttr(a).value for a in op.attributes[key]]

    @staticmethod
    def _bool_attr(op: Operation, key: str, default: bool = False) -> bool:
        if key not in op.attributes:
            return default
        attr = op.attributes[key]
        try:
            return bool(BoolAttr(attr).value)
        except Exception:
            return "true" in str(attr).lower()

    @staticmethod
    def _is_nchw_to_nhwc_transpose(op: Operation, src_is_nhwc: bool = False) -> bool:
        """Match `[0,2,3,1]` and 1x1 spatial SE-block equivalent `[0,3,2,1]` (`[N,C,1,1] -> [N,1,1,C]`)."""
        if op.name != "hbir.transpose" or not op.operands or not op.results:
            return False
        in_ty, out_ty = op.operands[0].type, op.results[0].type
        if not (isinstance(in_ty, RankedTensorType) and isinstance(out_ty, RankedTensorType)):
            return False
        if in_ty.rank != 4 or out_ty.rank != 4:
            return False
        dims = [IntegerAttr(a).value for a in op.attributes["dims"]]
        if dims == NCHW_TO_NHWC_DIMS:
            return True
        in_sh, out_sh = list(in_ty.shape), list(out_ty.shape)
        if dims == [0, 3, 2, 1] and in_sh[2] == 1 and in_sh[3] == 1 and out_sh == [in_sh[0], 1, 1, in_sh[1]]:
            return not src_is_nhwc
        return False

    @staticmethod
    def _is_nhwc_to_nchw_transpose(op: Operation, src_in_already_nhwc: bool = False) -> bool:
        """Match `[0,3,1,2]` and 1x1 spatial SE-block equivalent `[0,3,2,1]` (`[N,1,1,C] -> [N,C,1,1]`)."""
        if op.name != "hbir.transpose" or not op.operands or not op.results:
            return False
        in_ty, out_ty = op.operands[0].type, op.results[0].type
        if not (isinstance(in_ty, RankedTensorType) and isinstance(out_ty, RankedTensorType)):
            return False
        if in_ty.rank != 4 or out_ty.rank != 4:
            return False
        dims = [IntegerAttr(a).value for a in op.attributes["dims"]]
        if dims == NHWC_TO_NCHW_DIMS:
            return True
        in_sh, out_sh = list(in_ty.shape), list(out_ty.shape)
        if dims == [0, 3, 2, 1] and in_sh[1] == 1 and in_sh[2] == 1 and out_sh == [in_sh[0], in_sh[3], 1, 1]:
            return True if src_in_already_nhwc or in_sh[3] != 1 else False
        return False

    @staticmethod
    def _find_single_user(val: Value, expected_op_name: str) -> Optional[Operation]:
        users = {u.owner for u in val.uses}
        if len(users) != 1:
            return None
        user = next(iter(users))
        return user if user.name == expected_op_name else None

    @staticmethod
    def trim_dangling_exit_pre_process(region_ops: Sequence[Operation]) -> Tuple[List[Operation], int]:
        """Iteratively strip trailing/exit `qnt.const_fake_quant` (`activation_pre_process`) ops
        whose consumers ALL lie outside `region_ops`, while preserving all internal
        `activation_pre_process` ops that feed ops inside `region_ops`.
        """
        kept = list(region_ops)
        kept_set = set(kept)
        trimmed = 0
        changed = True
        while changed:
            changed = False
            next_kept: List[Operation] = []
            for op in kept:
                if op.name == "qnt.const_fake_quant" and "activation_pre_process" in parse_mod_name(op):
                    uses_in = any(u.owner in kept_set for r in op.results for u in r.uses)
                    uses_out = any(u.owner not in kept_set for r in op.results for u in r.uses)
                    if uses_out and not uses_in:
                        kept_set.remove(op)
                        trimmed += 1
                        changed = True
                        continue
                next_kept.append(op)
            kept = next_kept
        return kept, trimmed

    # ------------------------------------------------------------------
    # Inspection & selection helpers
    # ------------------------------------------------------------------
    def dump_summary(self, strip_prefix: str = "", start: int = 0, limit: Optional[int] = None) -> str:
        ops = self.ops
        val_owner: Dict[Value, str] = {arg: f"arg{i}" for i, arg in enumerate(self.block.arguments)}
        for i, op in enumerate(ops):
            for r in op.results:
                val_owner[r] = f"op{i}"
        end = len(ops) if limit is None else min(len(ops), start + limit)
        lines = []
        for i in range(start, end):
            op = ops[i]
            ins = [val_owner.get(v, "?") for v in op.operands]
            outs = [str(r.type) for r in op.results]
            mod = parse_mod_name(op)
            if strip_prefix and mod.startswith(strip_prefix):
                mod = mod[len(strip_prefix):]
            lines.append(f"{i:4d}: {op.name:22s} | ins={str(ins):26s} | {mod:52s} | out={outs}")
        return "\n".join(lines)

    def select_ops_by_mod_prefixes(
        self,
        prefixes: Sequence[str],
        include_const_deps: bool = False,
        exclude_op_names: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        exclude_boundary_ops: bool = True,
        trim_exit_pre_process: bool = True,
    ) -> List[int]:
        """Select op indices matching `prefixes`.

        Note on `activation_pre_process`: Passing `"activation_pre_process"` in
        `exclude_substrings` used to mistakenly strip INTERNAL `activation_pre_process`
        ops inside multi-block modules, shattering convexity and triggering dominance
        errors. We now treat `"activation_pre_process"` as boundary-exit trimming via
        `trim_dangling_exit_pre_process`, keeping internal quantizers intact!
        """
        ops = self.ops
        excl = set(exclude_op_names) | {"func.return", "hbir.info"}
        effective_excl_subs = [s for s in exclude_substrings if s != "activation_pre_process"]
        if "activation_pre_process" in exclude_substrings:
            trim_exit_pre_process = True

        selected: Set[int] = set()
        for i, op in enumerate(ops):
            if op.name in excl or "hpc_indicator" in op.name:
                continue
            if exclude_boundary_ops and op in self._created_boundary_ops:
                continue
            mod = parse_mod_name(op)
            if effective_excl_subs and any(s in mod for s in effective_excl_subs):
                continue
            if mod_prefix_hit(mod, prefixes):
                selected.add(i)

        const_memo: Dict[Value, bool] = {}
        selected = {
            i
            for i in selected
            if not (len(ops[i].results) == 1 and is_pure_const_tree(ops[i].results[0], const_memo))
        }
        if trim_exit_pre_process and selected:
            ordered_ops = [ops[i] for i in sorted(selected)]
            kept_ops, _ = self.trim_dangling_exit_pre_process(ordered_ops)
            kept_set = set(kept_ops)
            selected = {i for i in selected if ops[i] in kept_set}

        if include_const_deps:
            op_to_idx = {op: idx for idx, op in enumerate(ops)}
            extra: Set[int] = set()
            for idx in list(selected):
                chain: List[Operation] = []
                seen: Set[Operation] = set()
                for v in ops[idx].operands:
                    collect_const_chain(v, chain, seen, const_memo)
                for cop in chain:
                    if cop in op_to_idx:
                        extra.add(op_to_idx[cop])
            selected |= extra
        return sorted(selected)

    @staticmethod
    def split_into_contiguous_clusters(
        indices: Sequence[int],
        ops: Sequence[Operation],
        max_unrelated_gap: int = 32,
    ) -> List[List[int]]:
        """Split a sparse index list into contiguous clusters when separated by large unrelated op gaps.

        Prevents merging scattered ModuleList invocations (e.g., `input_proj.0..3` separated
        by 1900 Transformer decoder ops in `e2e_stage3`) into a single non-convex span.
        """
        if not indices:
            return []
        sorted_idxs = sorted(indices)
        const_memo: Dict[Value, bool] = {}
        clusters: List[List[int]] = [[sorted_idxs[0]]]
        for prev_i, cur_i in zip(sorted_idxs, sorted_idxs[1:]):
            # Count non-constant unrelated ops between prev_i and cur_i
            non_const_gap = 0
            for k in range(prev_i + 1, cur_i):
                op_k = ops[k]
                if len(op_k.results) == 1 and is_pure_const_tree(op_k.results[0], const_memo):
                    continue
                non_const_gap += 1
                if non_const_gap > max_unrelated_gap:
                    break
            if non_const_gap > max_unrelated_gap:
                clusters.append([cur_i])
            else:
                clusters[-1].append(cur_i)
        return clusters

    def find_warp_branch_ops(self, region_op_set: Set[Operation]) -> Set[Operation]:
        """Identify `hbir.warp` / `hbir.grid_sample` ops and their surrounding unary adapter chains."""
        warp_ops: Set[Operation] = {
            op for op in region_op_set if op.name in ("hbir.warp", "hbir.grid_sample")
        }
        if not warp_ops:
            return set()
        const_memo: Dict[Value, bool] = {}
        changed = True
        while changed:
            changed = False
            for op in list(warp_ops):
                for v in op.operands:
                    ow = v.owner
                    if not isinstance(ow, Operation) or ow not in region_op_set or ow in warp_ops:
                        continue
                    if len(ow.results) == 1 and is_pure_const_tree(ow.results[0], const_memo):
                        continue
                    warp_ops.add(ow)
                    changed = True
        post_adapter_names = {"qnt.const_fake_quant", "qnt.barrier", "hbir.transpose", "hbir.cast_type"}
        changed = True
        while changed:
            changed = False
            for op in list(warp_ops):
                for r in op.results:
                    for u in r.uses:
                        user = u.owner
                        if (
                            user in region_op_set
                            and user not in warp_ops
                            and user.name in post_adapter_names
                            and len(user.operands) == 1
                        ):
                            warp_ops.add(user)
                            changed = True
        return warp_ops

    # ------------------------------------------------------------------
    # Shared NHWC view hoisting (full-model Root Cause #1 defense)
    # ------------------------------------------------------------------
    def hoist_shared_nhwc_view(
        self,
        nchw_value: Value,
        rewrite_slice_consumers: bool = True,
    ) -> Dict[str, int]:
        """Hoist a SINGLE shared NCHW->NHWC transpose right after `nchw_value` is produced."""
        ty = nchw_value.type
        if not isinstance(ty, RankedTensorType) or ty.rank != 4:
            raise ValueError(f"hoist_shared_nhwc_view expects 4D RankedTensorType, got {ty}")
        if nchw_value in self.shared_nhwc:
            return {"reused_existing": 1}

        ops = self.ops
        sh = list(ty.shape)
        nhwc_ty = RankedTensorType.get([sh[0], sh[2], sh[3], sh[1]], ty.element_type)

        ow = nchw_value.owner
        if isinstance(ow, Operation):
            insert_before = ops[ops.index(ow) + 1]
            loc = ow.location
        else:
            insert_before = ops[0]
            loc = ops[0].location

        stats = collections.Counter()
        with self.ctx:
            with InsertionPoint(insert_before):
                t_op = Operation.create(
                    "hbir.transpose",
                    results=[nhwc_ty],
                    operands=[nchw_value],
                    attributes={"dims": self._i64_array(NCHW_TO_NHWC_DIMS)},
                    loc=loc,
                )
            self.shared_nhwc[nchw_value] = t_op.results[0]
            self._created_boundary_ops.add(t_op)
            stats["shared_nhwc_hoisted"] += 1

            if rewrite_slice_consumers:
                slice_users = [u.owner for u in nchw_value.uses if u.owner.name == "hbir.slice"]
                for s_op in slice_users:
                    if len(s_op.results) != 1 or s_op.results[0].type.rank != 4:
                        continue
                    b_ = self._int_list(s_op, "begin")
                    e_ = self._int_list(s_op, "end")
                    s_ = self._int_list(s_op, "step")
                    nb = [b_[0], b_[2], b_[3], b_[1]]
                    ne = [e_[0], e_[2], e_[3], e_[1]]
                    ns = [s_[0], s_[2], s_[3], s_[1]]
                    r_sh = list(s_op.results[0].type.shape)
                    osh = [r_sh[0], r_sh[2], r_sh[3], r_sh[1]]
                    attrs = {na.name: na.attr for na in s_op.attributes}
                    attrs["begin"] = self._i64_array(nb)
                    attrs["end"] = self._i64_array(ne)
                    attrs["step"] = self._i64_array(ns)
                    with InsertionPoint(s_op):
                        nslice = Operation.create(
                            "hbir.slice",
                            results=[RankedTensorType.get(osh, s_op.results[0].type.element_type)],
                            operands=[t_op.results[0]],
                            attributes=attrs,
                            loc=s_op.location,
                        )
                    self.shared_nhwc[s_op.results[0]] = nslice.results[0]
                    self._created_boundary_ops.add(nslice)
                    self._retired_nchw_ops.append(s_op)
                    stats["nhwc_slice_rewritten"] += 1

        return dict(stats)

    # ------------------------------------------------------------------
    # Pure-NHWC canonicalization (layout-aware, dominance-safe, norm-ready)
    # ------------------------------------------------------------------
    def _classify_live_in_4d_layout(self, val: Value, region_op_set: Set[Operation]) -> str:
        """Determine whether a 4D live-in value is `'nchw'`, `'already_nhwc'`, or `'ignore'`.

        Fixes `e2e_stage2` and `god_lidar` crashes where slice/subregion cut-points
        start right after an upstream `hbir.conv` (whose output is already NHWC and
        feeds `hbir.transpose(dims=[0,3,1,2])` inside the region).
        """
        ty = val.type
        if not isinstance(ty, RankedTensorType) or ty.rank != 4 or is_warp_grid_tensor(ty):
            return "ignore"

        ow = val.owner
        if isinstance(ow, Operation) and ow.name in CHANNEL_LAST_4D_OPS:
            return "already_nhwc"

        in_region_uses = [u for u in val.uses if u.owner in region_op_set]
        if not in_region_uses:
            return "ignore"

        # Check how consumers inside region_op_set interpret `val`
        saw_nhwc_consumer = False
        saw_nchw_consumer = False
        for u in in_region_uses:
            user = u.owner
            if user.name == "hbir.transpose":
                dims = self._int_list(user, "dims")
                if dims == NHWC_TO_NCHW_DIMS:
                    saw_nhwc_consumer = True
                elif dims == NCHW_TO_NHWC_DIMS:
                    saw_nchw_consumer = True
            elif user.name in CHANNEL_LAST_4D_OPS and u.operand_number == 0:
                saw_nhwc_consumer = True
            elif user.name in ("hbir.linear", "hbir.matmul"):
                # [B, A, T, D] 4D token tensor consumed directly by Linear on last dim
                saw_nhwc_consumer = True

        if saw_nhwc_consumer and not saw_nchw_consumer:
            return "already_nhwc"
        return "nchw"

    def _region_has_spatial_4d_ops(self, ordered_region: Sequence[Operation]) -> bool:
        """Return True if the region contains genuine 4D NCHW<->NHWC spatial ops.

        Prevents corrupting 4D token/agent tensors `[B, A, T, D]` in pure Linear/Mixer
        blocks (such as `parking-ar` `mixer_blocks`).
        """
        for op in ordered_region:
            if op.name in CHANNEL_LAST_4D_OPS:
                return True
            if op.name == "hbir.transpose" and op.results and isinstance(op.results[0].type, RankedTensorType):
                if op.results[0].type.rank == 4 and self._int_list(op, "dims") in (
                    NCHW_TO_NHWC_DIMS,
                    NHWC_TO_NCHW_DIMS,
                ):
                    return True
        return False

    def _adapt_operand_to_nhwc(
        self,
        v: Value,
        consumer_op: Operation,
        nhwc_map: Dict[Value, Value],
        const_nhwc_cache: Dict[Value, Value],
        const_memo: Dict[Value, bool],
    ) -> Value:
        """Map an operand into NHWC domain, automatically transposing 4D `[N,C,H,W]` constants (e.g. `[1,C,1,1]`)."""
        if v in nhwc_map:
            return nhwc_map[v]
        if v in const_nhwc_cache:
            return const_nhwc_cache[v]
        ty = v.type
        if isinstance(ty, RankedTensorType) and ty.rank == 4 and is_pure_const_tree(v, const_memo):
            sh = list(ty.shape)
            nhwc_ty = RankedTensorType.get([sh[0], sh[2], sh[3], sh[1]], ty.element_type)
            ow = v.owner
            if isinstance(ow, Operation):
                ops_cur = self.ops
                insert_anchor = ops_cur[ops_cur.index(ow) + 1]
                loc = ow.location
            else:
                insert_anchor = consumer_op
                loc = consumer_op.location
            with InsertionPoint(insert_anchor):
                ct = Operation.create(
                    "hbir.transpose",
                    results=[nhwc_ty],
                    operands=[v],
                    attributes={"dims": self._i64_array(NCHW_TO_NHWC_DIMS)},
                    loc=loc,
                )
            const_nhwc_cache[v] = ct.results[0]
            return ct.results[0]
        return v

    def _rewrite_pixel_shuffle(
        self,
        op: Operation,
        nhwc_map: Dict[Value, Value],
        to_erase: List[Operation],
        skip: Set[Operation],
    ) -> bool:
        """Rewrite 6D NCHW pixel_shuffle triple (reshape->transpose[0,1,4,2,5,3]->reshape) to NHWC."""
        in_val = nhwc_map[op.operands[0]]
        r1_shape = self._int_list(op, "shape")
        if len(r1_shape) != 6:
            return False
        n, c0, r1, r2, h, w = r1_shape
        ishape = list(in_val.type.shape)
        if len(ishape) != 4 or c0 * r1 * r2 != ishape[3] or h != ishape[1] or w != ishape[2]:
            return False
        tr = self._find_single_user(op.results[0], "hbir.transpose")
        if tr is None or self._int_list(tr, "dims") != PIXEL_SHUFFLE_DIMS:
            return False
        r2op = self._find_single_user(tr.results[0], "hbir.reshape")
        if r2op is None or r2op.results[0].type.rank != 4:
            return False

        elem = op.results[0].type.element_type
        new_r1_shape = [n, h, w, c0, r1, r2]
        new_t_shape = [n, h, r1, w, r2, c0]
        new_r2_shape = [n, h * r1, w * r2, c0]
        attrs1 = {na.name: na.attr for na in op.attributes}
        attrs1["shape"] = self._i64_array(new_r1_shape)
        attrs2 = {na.name: na.attr for na in r2op.attributes}
        attrs2["shape"] = self._i64_array(new_r2_shape)

        with InsertionPoint(op):
            n_r1 = Operation.create(
                "hbir.reshape",
                results=[RankedTensorType.get(new_r1_shape, elem)],
                operands=[in_val],
                attributes=attrs1,
                loc=op.location,
            )
            n_t = Operation.create(
                "hbir.transpose",
                results=[RankedTensorType.get(new_t_shape, elem)],
                operands=[n_r1.results[0]],
                attributes={"dims": self._i64_array(PIXEL_SHUFFLE_DIMS)},
                loc=tr.location,
            )
            n_r2 = Operation.create(
                "hbir.reshape",
                results=[RankedTensorType.get(new_r2_shape, elem)],
                operands=[n_t.results[0]],
                attributes=attrs2,
                loc=r2op.location,
            )
        nhwc_map[op.results[0]] = n_r1.results[0]
        nhwc_map[tr.results[0]] = n_t.results[0]
        nhwc_map[r2op.results[0]] = n_r2.results[0]
        to_erase.extend([op, tr, r2op])
        skip.update({tr, r2op})
        return True

    def _rewrite_op_in_nhwc(
        self,
        op: Operation,
        nhwc_map: Dict[Value, Value],
        already_nhwc_vals: Set[Value],
        const_nhwc_cache: Dict[Value, Value],
        const_memo: Dict[Value, bool],
        to_erase: List[Operation],
        skip: Set[Operation],
        stats: collections.Counter,
        allow_nchw_island_fallback: bool = True,
    ) -> bool:
        """Attempt to rewrite one NCHW op into its mathematically equivalent NHWC form."""
        # 1) Drop redundant NCHW->NHWC transpose after an already-NHWC value
        if (
            op.name == "hbir.transpose"
            and op.operands[0] in nhwc_map
            and self._is_nchw_to_nhwc_transpose(op, src_is_nhwc=op.operands[0] in already_nhwc_vals)
        ):
            nhwc_val = nhwc_map[op.operands[0]]
            if nhwc_val.type == op.results[0].type:
                op.results[0].replace_all_uses_with(nhwc_val)
                already_nhwc_vals.add(nhwc_val)
                to_erase.append(op)
                stats["dropped_nchw2nhwc"] += 1
                return True

        # 2) Absorb NHWC->NCHW transpose (keep downstream in NHWC domain)
        if op.name == "hbir.transpose" and self._is_nhwc_to_nchw_transpose(
            op, src_in_already_nhwc=(op.operands[0] in already_nhwc_vals)
        ):
            src = op.operands[0]
            in_sh = list(src.type.shape)
            nhwc_src = src if src in already_nhwc_vals or src not in nhwc_map else nhwc_map[src]
            if list(nhwc_src.type.shape) == in_sh:
                nhwc_map[op.results[0]] = nhwc_src
                to_erase.append(op)
                stats["absorbed_nhwc2nchw"] += 1
                return True

        # 3) Native channelLast 4D ops (conv, batchnorm, resize2d, pool, warp, grid_sample):
        #    their inputs/outputs are ALREADY NHWC in HBIR; never permute them again!
        if op.name in CHANNEL_LAST_4D_OPS:
            for r in op.results:
                if isinstance(r.type, RankedTensorType) and r.type.rank == 4:
                    already_nhwc_vals.add(r)
            return False

        # 4) 4D hbir.pad -> permute begin/end from NCHW to NHWC (accounting for all 4 dims incl. N & C)
        if op.name == "hbir.pad" and op.operands[0] in nhwc_map:
            src = nhwc_map[op.operands[0]]
            b_ = self._int_list(op, "begin")
            e_ = self._int_list(op, "end")
            if len(b_) != 4 or len(e_) != 4:
                return False
            nb = [b_[0], b_[2], b_[3], b_[1]]
            ne = [e_[0], e_[2], e_[3], e_[1]]
            ish = list(src.type.shape)
            osh = [
                ish[0] + nb[0] + ne[0],
                ish[1] + nb[1] + ne[1],
                ish[2] + nb[2] + ne[2],
                ish[3] + nb[3] + ne[3],
            ]
            r_sh = list(op.results[0].type.shape)
            if osh != [r_sh[0], r_sh[2], r_sh[3], r_sh[1]]:
                return False
            attrs = {na.name: na.attr for na in op.attributes}
            attrs["begin"] = self._i64_array(nb)
            attrs["end"] = self._i64_array(ne)
            with InsertionPoint(op):
                npad = Operation.create(
                    "hbir.pad",
                    results=[RankedTensorType.get(osh, op.results[0].type.element_type)],
                    operands=[src, *list(op.operands)[1:]],
                    attributes=attrs,
                    loc=op.location,
                )
            nhwc_map[op.results[0]] = npad.results[0]
            to_erase.append(op)
            stats["pad_permuted"] += 1
            return True

        # 5) 4D hbir.slice -> permute begin/end/step from NCHW to NHWC
        if op.name == "hbir.slice" and op.operands[0] in nhwc_map and op.results[0].type.rank == 4:
            src = nhwc_map[op.operands[0]]
            b_ = self._int_list(op, "begin")
            e_ = self._int_list(op, "end")
            s_ = self._int_list(op, "step")
            nb = [b_[0], b_[2], b_[3], b_[1]]
            ne = [e_[0], e_[2], e_[3], e_[1]]
            ns = [s_[0], s_[2], s_[3], s_[1]]
            r_sh = list(op.results[0].type.shape)
            osh = [r_sh[0], r_sh[2], r_sh[3], r_sh[1]]
            attrs = {na.name: na.attr for na in op.attributes}
            attrs["begin"] = self._i64_array(nb)
            attrs["end"] = self._i64_array(ne)
            attrs["step"] = self._i64_array(ns)
            with InsertionPoint(op):
                nslice = Operation.create(
                    "hbir.slice",
                    results=[RankedTensorType.get(osh, op.results[0].type.element_type)],
                    operands=[src],
                    attributes=attrs,
                    loc=op.location,
                )
            nhwc_map[op.results[0]] = nslice.results[0]
            to_erase.append(op)
            stats["slice_permuted"] += 1
            return True

        # 6) 4D hbir.tile -> permute repeats from NCHW to NHWC
        if op.name == "hbir.tile" and op.operands[0] in nhwc_map and op.results[0].type.rank == 4:
            key = "repeat" if "repeat" in op.attributes else ("repeats" if "repeats" in op.attributes else None)
            if key is not None:
                src = nhwc_map[op.operands[0]]
                rep = self._int_list(op, key)
                if len(rep) == 4:
                    nrep = [rep[0], rep[2], rep[3], rep[1]]
                    r_sh = list(op.results[0].type.shape)
                    osh = [r_sh[0], r_sh[2], r_sh[3], r_sh[1]]
                    attrs = {na.name: na.attr for na in op.attributes}
                    attrs[key] = self._i64_array(nrep)
                    with InsertionPoint(op):
                        ntile = Operation.create(
                            "hbir.tile",
                            results=[RankedTensorType.get(osh, op.results[0].type.element_type)],
                            operands=[src],
                            attributes=attrs,
                            loc=op.location,
                        )
                    nhwc_map[op.results[0]] = ntile.results[0]
                    to_erase.append(op)
                    stats["tile_permuted"] += 1
                    return True

        # 7) 4D hbir.layernorm -> permute `dims` ({0:0, 1:3, 2:1, 3:2}) & 4D affine weights
        if op.name == "hbir.layernorm" and op.operands[0] in nhwc_map and op.results[0].type.rank == 4:
            src = nhwc_map[op.operands[0]]
            old_dims = [(d + 4 if d < 0 else d) for d in self._int_list(op, "dims")]
            new_dims = [NCHW_AXIS_TO_NHWC[d] for d in old_dims]
            # Adapt scale/bias operands: if 4D [1,C,1,1] -> transpose to [1,1,1,C]; if 1D [C] when dims=[1] -> keep [C]
            new_operands = [src]
            valid_ln = True
            for w_val in list(op.operands)[1:]:
                w_ty = w_val.type
                if isinstance(w_ty, RankedTensorType) and w_ty.rank == 4:
                    new_operands.append(
                        self._adapt_operand_to_nhwc(w_val, op, nhwc_map, const_nhwc_cache, const_memo)
                    )
                elif isinstance(w_ty, RankedTensorType) and w_ty.rank == 1 and new_dims == [3]:
                    new_operands.append(w_val)
                else:
                    valid_ln = False
                    break
            if valid_ln:
                r_sh = list(op.results[0].type.shape)
                osh = [r_sh[0], r_sh[2], r_sh[3], r_sh[1]]
                attrs = {na.name: na.attr for na in op.attributes}
                attrs["dims"] = self._i64_array(new_dims)
                with InsertionPoint(op):
                    nln = Operation.create(
                        "hbir.layernorm",
                        results=[RankedTensorType.get(osh, op.results[0].type.element_type)],
                        operands=new_operands,
                        attributes=attrs,
                        loc=op.location,
                    )
                nhwc_map[op.results[0]] = nln.results[0]
                to_erase.append(op)
                stats["layernorm_permuted"] += 1
                return True

        # 8) 4D keepDim=true reductions (`hbir.reduce_mean`, `reduce_sum`, `reduce_max`, `reduce_min`)
        if (
            op.name in REDUCE_4D_OPS
            and op.operands[0] in nhwc_map
            and op.results[0].type.rank == 4
            and self._bool_attr(op, "keepDim", default=False)
        ):
            src = nhwc_map[op.operands[0]]
            old_dims = [(d + 4 if d < 0 else d) for d in self._int_list(op, "dims")]
            new_dims = [NCHW_AXIS_TO_NHWC[d] for d in old_dims]
            r_sh = list(op.results[0].type.shape)
            osh = [r_sh[0], r_sh[2], r_sh[3], r_sh[1]]
            attrs = {na.name: na.attr for na in op.attributes}
            attrs["dims"] = self._i64_array(new_dims)
            with InsertionPoint(op):
                nred = Operation.create(
                    op.name,
                    results=[RankedTensorType.get(osh, op.results[0].type.element_type)],
                    operands=[src],
                    attributes=attrs,
                    loc=op.location,
                )
            nhwc_map[op.results[0]] = nred.results[0]
            to_erase.append(op)
            stats["reduce_4d_permuted"] += 1
            return True

        # 9) 6D pixel_shuffle triple
        if op.name == "hbir.reshape" and op.operands[0] in nhwc_map:
            if self._rewrite_pixel_shuffle(op, nhwc_map, to_erase, skip):
                stats["pixel_shuffle"] += 1
                return True

        # 10) Layout-agnostic 4D ops (qnt, elementwise, LUT, concat) & graceful island fallback
        if any(v in nhwc_map for v in op.operands):
            can_rewrite_agnostic = (
                op.name in LAYOUT_AGNOSTIC_4D
                and all(isinstance(r.type, RankedTensorType) and r.type.rank == 4 for r in op.results)
            )
            if can_rewrite_agnostic:
                # Check all non-constant 4D operands are available in NHWC with compatible rank
                all_operands_adaptable = True
                for v in op.operands:
                    vty = v.type
                    if isinstance(vty, RankedTensorType) and vty.rank == 4:
                        if v not in nhwc_map and not is_pure_const_tree(v, const_memo):
                            all_operands_adaptable = False
                            break
                    elif isinstance(vty, RankedTensorType) and vty.rank not in (0, 1, 2):
                        # e.g. 2D LUT tables on nash_flt are fine; 3D broadcast is not layout-agnostic
                        all_operands_adaptable = False
                        break

                if all_operands_adaptable:
                    new_operands = [
                        self._adapt_operand_to_nhwc(v, op, nhwc_map, const_nhwc_cache, const_memo)
                        for v in op.operands
                    ]
                    new_results = []
                    for r in op.results:
                        sh = list(r.type.shape)
                        new_results.append(RankedTensorType.get([sh[0], sh[2], sh[3], sh[1]], r.type.element_type))
                    attrs = {na.name: na.attr for na in op.attributes}
                    if op.name == "hbir.concat":
                        old_dim = IntegerAttr(attrs["dim"]).value
                        if old_dim < 0:
                            old_dim += 4
                        attrs["dim"] = IntegerAttr.get(
                            IntegerType.get_signless(64, self.ctx), NCHW_AXIS_TO_NHWC[old_dim]
                        )
                    elif op.name in ("qnt.const_fake_quant", "qnt.quantize", "qnt.dequantize") and "axis" in attrs:
                        try:
                            old_axis = IntegerAttr(attrs["axis"]).value
                            if old_axis < 0:
                                old_axis += 4
                            if old_axis in NCHW_AXIS_TO_NHWC:
                                attrs["axis"] = IntegerAttr.get(
                                    IntegerType.get_signless(64, self.ctx), NCHW_AXIS_TO_NHWC[old_axis]
                                )
                        except Exception:
                            pass
                    with InsertionPoint(op):
                        new_op = Operation.create(
                            op.name,
                            results=new_results,
                            operands=new_operands,
                            attributes=attrs,
                            loc=op.location,
                        )
                    for old_r, new_r in zip(op.results, new_op.results):
                        nhwc_map[old_r] = new_r
                    to_erase.append(op)
                    stats["layout_agnostic"] += 1
                    return True

            if not allow_nchw_island_fallback:
                raise RuntimeError(
                    f"Unsupported 4D op inside NHWC canonicalization: {op.name} ({parse_mod_name(op)})"
                )

            # Graceful NCHW island fallback: materialize NHWC->NCHW before `op`, keep `op` intact,
            # and re-enter NHWC lazily for any 4D outputs consumed downstream!
            with InsertionPoint(op):
                for idx_in, v in enumerate(list(op.operands)):
                    if v in nhwc_map:
                        nhwc_v = nhwc_map[v]
                        orig_ty = v.type
                        if v in already_nhwc_vals:
                            op.operands[idx_in] = nhwc_v
                        else:
                            tb_island = Operation.create(
                                "hbir.transpose",
                                results=[orig_ty],
                                operands=[nhwc_v],
                                attributes={"dims": self._i64_array(NHWC_TO_NCHW_DIMS)},
                                loc=op.location,
                            )
                            op.operands[idx_in] = tb_island.results[0]
            ops_cur_island = self.ops
            after_island_op = ops_cur_island[ops_cur_island.index(op) + 1]
            for r in op.results:
                if isinstance(r.type, RankedTensorType) and r.type.rank == 4 and not is_warp_grid_tensor(r.type):
                    if any(u.owner != op for u in r.uses):
                        rsh = list(r.type.shape)
                        nhwc_rty = RankedTensorType.get([rsh[0], rsh[2], rsh[3], rsh[1]], r.type.element_type)
                        with InsertionPoint(after_island_op):
                            tf_island = Operation.create(
                                "hbir.transpose",
                                results=[nhwc_rty],
                                operands=[r],
                                attributes={"dims": self._i64_array(NCHW_TO_NHWC_DIMS)},
                                loc=op.location,
                            )
                        nhwc_map[r] = tf_island.results[0]
            stats["nchw_island_fallback"] += 1
            return True

        return False

    def canonicalize_nhwc_4d(self, allow_nchw_island_fallback: bool = True) -> Dict[str, int]:
        """Canonicalize an entire standalone 4D slice into Pure-NHWC while preserving external IO."""
        ops = self.ops
        ret_op = ops[-1]
        if ret_op.name != "func.return":
            raise RuntimeError(f"Expected trailing func.return, got {ret_op.name}")
        region_set = set(ops[:-1])
        return self.canonicalize_subregion_nhwc(
            region_set, allow_nchw_island_fallback=allow_nchw_island_fallback
        )

    def canonicalize_subregion_nhwc(
        self,
        region_op_set: Set[Operation],
        skip_nhwc_inputs: Optional[Set[Value]] = None,
        allow_nchw_island_fallback: bool = True,
    ) -> Dict[str, int]:
        """Subregion-scoped Pure-NHWC canonicalization safe for both standalone slices and full models.

        Fixes all three multi-model failure modes:
          1. Dominance-safe entry transpose placement: inserts after `v.owner` whenever `v.owner`
             appears after `first_op` (eliminating `operand #0 does not dominate this use`);
          2. Layout-aware 4D live-in classification: detects already-NHWC live-ins at slice/stage
             boundaries and skips non-spatial 4D token subgraphs (`[B, A, T, D]`);
          3. Verifies MLIR module SSA/type invariants immediately (`operation.verify()`).
        """
        ops = self.ops
        ordered_region = [op for op in ops if op in region_op_set]
        if not ordered_region:
            raise ValueError("canonicalize_subregion_nhwc called with empty region_op_set")

        if not self._region_has_spatial_4d_ops(ordered_region):
            return {"skipped_non_spatial_4d_region": 1}

        first_op = ordered_region[0]
        skip_inputs = skip_nhwc_inputs or set()
        const_memo: Dict[Value, bool] = {}

        live_in_nchw_4d: List[Value] = []
        already_nhwc_vals: Set[Value] = set()
        seen_in: Set[Value] = set()

        for op in ordered_region:
            if len(op.results) == 1 and is_pure_const_tree(op.results[0], const_memo):
                continue
            for v in op.operands:
                if v in seen_in or v in skip_inputs:
                    continue
                ow = v.owner
                if isinstance(ow, Operation) and ow in region_op_set:
                    continue
                if is_pure_const_tree(v, const_memo):
                    continue
                ty = v.type
                if isinstance(ty, RankedTensorType) and ty.rank == 4 and not is_warp_grid_tensor(ty):
                    seen_in.add(v)
                    kind = self._classify_live_in_4d_layout(v, region_op_set)
                    if kind == "already_nhwc":
                        already_nhwc_vals.add(v)
                    elif kind == "nchw":
                        live_in_nchw_4d.append(v)

        nhwc_map: Dict[Value, Value] = {}
        const_nhwc_cache: Dict[Value, Value] = {}
        to_erase: List[Operation] = []
        skip: Set[Operation] = set()
        stats = collections.Counter()
        if already_nhwc_vals:
            stats["already_nhwc_live_in"] = len(already_nhwc_vals)

        with self.ctx:
            # Dominance-safe entry NCHW->NHWC transpose insertion!
            for v in live_in_nchw_4d:
                if v in self.shared_nhwc:
                    nhwc_map[v] = self.shared_nhwc[v]
                    stats["reused_shared_nhwc"] += 1
                    continue
                sh = list(v.type.shape)
                nhwc_ty = RankedTensorType.get([sh[0], sh[2], sh[3], sh[1]], v.type.element_type)
                ow = v.owner
                if isinstance(ow, Operation):
                    ops_cur = self.ops
                    ow_idx = ops_cur.index(ow)
                    first_cur_idx = ops_cur.index(first_op)
                    insert_anchor = ops_cur[ow_idx + 1] if ow_idx >= first_cur_idx else first_op
                    loc = ow.location
                else:
                    insert_anchor = first_op
                    loc = first_op.location

                with InsertionPoint(insert_anchor):
                    t_op = Operation.create(
                        "hbir.transpose",
                        results=[nhwc_ty],
                        operands=[v],
                        attributes={"dims": self._i64_array(NCHW_TO_NHWC_DIMS)},
                        loc=loc,
                    )
                nhwc_map[v] = t_op.results[0]
                self._created_boundary_ops.add(t_op)
                stats["entry_transpose"] += 1

            for op in ordered_region:
                if op in skip:
                    continue
                if len(op.results) == 1 and is_pure_const_tree(op.results[0], const_memo):
                    continue
                self._rewrite_op_in_nhwc(
                    op,
                    nhwc_map,
                    already_nhwc_vals,
                    const_nhwc_cache,
                    const_memo,
                    to_erase,
                    skip,
                    stats,
                    allow_nchw_island_fallback=allow_nchw_island_fallback,
                )

            erased_set = set(to_erase)
            for old_val, new_nhwc_val in list(nhwc_map.items()):
                ow = old_val.owner
                if not (isinstance(ow, Operation) and ow in region_op_set):
                    continue
                ext_uses = [u for u in old_val.uses if u.owner not in erased_set and u.owner not in region_op_set]
                if not ext_uses:
                    continue
                # If `old_val` and `new_nhwc_val` already have the exact same type (e.g. symmetric C=H=W=1 or already NHWC),
                # double-check whether `old_val` was genuinely permuted from NCHW [N,C,H,W] -> NHWC [N,H,W,C].
                old_sh = list(old_val.type.shape)
                new_sh = list(new_nhwc_val.type.shape)
                expected_nhwc = [old_sh[0], old_sh[2], old_sh[3], old_sh[1]]
                if new_sh != expected_nhwc:
                    raise RuntimeError(
                        f"Internal NHWC shape mismatch at exit of {ow.name}: old={old_sh} new={new_sh}"
                    )
                nhwc_owner = new_nhwc_val.owner
                ops_now = self.ops
                after_op = ops_now[ops_now.index(nhwc_owner) + 1] if isinstance(nhwc_owner, Operation) else first_op
                back_ty = RankedTensorType.get(old_sh, old_val.type.element_type)
                with InsertionPoint(after_op):
                    tb = Operation.create(
                        "hbir.transpose",
                        results=[back_ty],
                        operands=[new_nhwc_val],
                        attributes={"dims": self._i64_array(NHWC_TO_NCHW_DIMS)},
                        loc=ow.location,
                    )
                    self._created_boundary_ops.add(tb)
                for u in ext_uses:
                    u.owner.operands[u.operand_number] = tb.results[0]
                stats["exit_transpose"] += 1

            # Collect newly created internal NHWC ops BEFORE `op.erase()` runs, so C++ MLIR
            # slab-allocator pointer reuse can never alias an erased op address with a new op!
            # Only include `nhwc_map` entries whose `old_val` was produced inside `region_op_set`
            # (excluding live-in entry/shared_nhwc transposes produced outside the region).
            created_internal_ops: Set[Operation] = set()
            for old_v, new_v in nhwc_map.items():
                old_ow = old_v.owner
                if not (isinstance(old_ow, Operation) and old_ow in region_op_set):
                    continue
                ow = new_v.owner
                if isinstance(ow, Operation) and ow not in self._created_boundary_ops:
                    created_internal_ops.add(ow)
            for op in ordered_region:
                if op not in erased_set and op not in self._created_boundary_ops:
                    created_internal_ops.add(op)
            self._last_canonicalized_ops = created_internal_ops

        for op in reversed(to_erase):
            for r in op.results:
                rem = list(r.uses)
                if rem:
                    raise RuntimeError(
                        f"Dangling uses on erased op {op.name} ({parse_mod_name(op)}): "
                        f"{[(u.owner.name, parse_mod_name(u.owner)) for u in rem]}"
                    )
            op.erase()

        # Garbage-collect retired NCHW ops & unused constant transposes
        for c_op_val in list(const_nhwc_cache.values()):
            c_op = c_op_val.owner
            if isinstance(c_op, Operation) and len(list(c_op_val.uses)) == 0:
                c_op.erase()

        still_alive: List[Operation] = []
        for rop in self._retired_nchw_ops:
            try:
                if all(len(list(r.uses)) == 0 for r in rop.results):
                    rop.erase()
                    stats["erased_retired_nchw"] += 1
                else:
                    still_alive.append(rop)
            except Exception:
                pass
        self._retired_nchw_ops = still_alive

        # Immediate MLIR verification so dominance/type bugs never reach C++ _canonicalize abort
        self.module.module.operation.verify()
        return dict(stats)

    # ------------------------------------------------------------------
    # Branch topological scheduling
    # ------------------------------------------------------------------
    def move_branch_before(self, branch_indices: Sequence[int], target_index: int) -> None:
        """Move an independent branch (and its transitive dependencies after target) before target_index."""
        ops = self.ops
        target_op = ops[target_index]
        branch_set = {ops[i] for i in branch_indices}
        pos_of = {op: i for i, op in enumerate(ops)}
        changed = True
        while changed:
            changed = False
            for op in list(branch_set):
                for v in op.operands:
                    owner = v.owner
                    if isinstance(owner, Operation) and owner not in branch_set and pos_of[owner] >= target_index:
                        branch_set.add(owner)
                        changed = True
        ordered = sorted(branch_set, key=lambda o: pos_of[o])
        for op in ordered:
            if op is target_op:
                raise ValueError("Branch depends on target_op; cannot move before target_op.")
            op.move_before(target_op)

    # ------------------------------------------------------------------
    # Dataflow-safe HpcContext region wrapping
    # ------------------------------------------------------------------
    def _compute_closure_and_reposition(
        self, op_set: Set[Operation], allow_convex_absorb: bool = True
    ) -> Tuple[List[Operation], int, int]:
        ops = self.ops
        op_to_pos = {op: i for i, op in enumerate(ops)}
        memo_const: Dict[Value, bool] = {}

        # Strip any pure constant ops that callers accidentally included in `op_set` so
        # `anchor` is strictly the first genuine compute op and const chains stay topological!
        compute_seed = [
            o for o in op_set if not (len(o.results) == 1 and is_pure_const_tree(o.results[0], memo_const))
        ]
        if compute_seed:
            op_set.clear()
            op_set.update(compute_seed)

        # Convex-hull absorption of harmless intermediate ops (e.g. shared/untracked `hbir.lut`
        # or adapter `hbir.transpose` / `qnt.const_fake_quant` sitting on `op_set -> x -> op_set` paths)
        if allow_convex_absorb and op_set:
            hard_forbidden = FORBIDDEN_IN_HPC_OPS | {"hbir.grid_sample"}
            for _ in range(8):
                r_pos = [op_to_pos[o] for o in op_set]
                f_pos, l_pos = min(r_pos), max(r_pos)
                dep_reg: Set[Operation] = set()
                for i in range(f_pos, l_pos + 1):
                    cur = ops[i]
                    if cur in op_set:
                        continue
                    if any(
                        isinstance(v.owner, Operation) and (v.owner in op_set or v.owner in dep_reg)
                        for v in cur.operands
                    ):
                        dep_reg.add(cur)
                req_reg: Set[Operation] = set()
                for i in range(l_pos, f_pos - 1, -1):
                    cur = ops[i]
                    if cur in op_set:
                        continue
                    if any(
                        (u.owner in op_set or u.owner in req_reg)
                        for r in cur.results
                        for u in r.uses
                    ):
                        req_reg.add(cur)
                mid_conflict = dep_reg & req_reg
                if not mid_conflict:
                    break
                if any(c.name in hard_forbidden for c in mid_conflict) or is_decomposed_sdpa_region(list(op_set | mid_conflict)):
                    break
                absorb_compute = [
                    c for c in mid_conflict if not (len(c.results) == 1 and is_pure_const_tree(c.results[0], memo_const))
                ]
                if not absorb_compute:
                    break
                op_set.update(absorb_compute)

        const_ops_needed: List[Operation] = []
        seen_c: Set[Operation] = set()
        for op in sorted(op_set, key=lambda o: op_to_pos[o]):
            for v in op.operands:
                collect_const_chain(v, const_ops_needed, seen_c, memo_const)

        const_needed_set = set(const_ops_needed)
        hoisted_count = 0
        anchor = min(op_set, key=lambda o: op_to_pos[o])
        all_target = set(op_set) | const_needed_set
        shared_const: Set[Operation] = set()
        for cop in const_ops_needed:
            for r in cop.results:
                for use in r.uses:
                    if use.owner not in all_target:
                        shared_const.add(cop)
                        break

        clone_val_map: Dict[Value, Value] = {}
        with self.ctx:
            for cop in const_ops_needed:
                if cop in shared_const:
                    with InsertionPoint(anchor):
                        cloned = Operation.create(
                            cop.name,
                            results=[r.type for r in cop.results],
                            operands=[clone_val_map.get(v, v) for v in cop.operands],
                            attributes={na.name: na.attr for na in cop.attributes},
                            loc=cop.location,
                        )
                    for old_r, new_r in zip(cop.results, cloned.results):
                        clone_val_map[old_r] = new_r
                    op_set.add(cloned)
                    hoisted_count += 1
                else:
                    cop.move_before(anchor)
                    op_set.add(cop)
                    hoisted_count += 1

        if clone_val_map:
            for op in op_set:
                for idx, v in enumerate(op.operands):
                    if v in clone_val_map:
                        op.operands[idx] = clone_val_map[v]

        ops = self.ops
        pos_of = {op: i for i, op in enumerate(ops)}
        region_positions = [pos_of[o] for o in op_set]
        first_pos, last_pos = min(region_positions), max(region_positions)
        interleaved = [ops[i] for i in range(first_pos, last_pos + 1) if ops[i] not in op_set]

        if not interleaved:
            return [ops[i] for i in range(first_pos, last_pos + 1)], hoisted_count, 0

        depends_on_region: Set[Operation] = set()
        for i in range(first_pos, last_pos + 1):
            cur = ops[i]
            if cur in op_set:
                continue
            if any(
                isinstance(v.owner, Operation) and (v.owner in op_set or v.owner in depends_on_region)
                for v in cur.operands
            ):
                depends_on_region.add(cur)

        required_by_region: Set[Operation] = set()
        for i in range(last_pos, first_pos - 1, -1):
            cur = ops[i]
            if cur in op_set:
                continue
            used_by_reg = any(
                (use.owner in op_set or use.owner in required_by_region)
                for r in cur.results
                for use in r.uses
            )
            if used_by_reg:
                required_by_region.add(cur)

        conflict = depends_on_region & required_by_region
        if conflict:
            raise ValueError(
                f"Non-convex region: {len(conflict)} ops both depend on and feed region: "
                f"{[(c.name, parse_mod_name(c)) for c in list(conflict)[:5]]}"
            )

        first_op = ops[first_pos]
        after_last_op = ops[last_pos + 1]

        evicted = 0
        for cur in interleaved:
            if cur not in depends_on_region:
                cur.move_before(first_op)
                evicted += 1
            else:
                cur.move_before(after_last_op)
                evicted += 1

        ops = self.ops
        pos_of = {op: i for i, op in enumerate(ops)}
        region_positions = [pos_of[o] for o in op_set]
        first_pos, last_pos = min(region_positions), max(region_positions)
        contiguous = [ops[i] for i in range(first_pos, last_pos + 1)]
        if not all(o in op_set for o in contiguous):
            raise RuntimeError("Failed to make HpcContext region contiguous")
        return contiguous, hoisted_count, evicted

    @staticmethod
    def _validate_region_guardrails(region_ops: Sequence[Operation], spec: HpcRegionSpec) -> None:
        """Guard against proven hard forbidden zones (#1..#6) before injecting HpcContext."""
        if not spec.allow_forbidden_ops:
            for op in region_ops:
                if op.name in FORBIDDEN_IN_HPC_OPS:
                    raise ValueError(
                        f"Refusing to wrap forbidden op '{op.name}' ({parse_mod_name(op)}) in region '{spec.name}'. "
                        f"hbir.warp breaks Bit-Exact (Forbidden Zone #1); hbir.softmax blocks automatic Flash-SDPA "
                        f"(Forbidden Zone #4: +26% latency, 12.5x DDR). Pass allow_forbidden_ops=True only for negative tests."
                    )
            if is_decomposed_sdpa_region(region_ops):
                raise ValueError(
                    f"Refusing to wrap decomposed Attention SDPA (matmul + reduce_max/exp/reduce_sum) in region "
                    f"'{spec.name}' (Forbidden Zone #4: blocks automatic Flash-SDPA -> +26% latency, 12.5x DDR Spill). "
                    f"Pass allow_forbidden_ops=True only for negative tests."
                )
            eff_ft = spec.fusion_type if spec.fusion_type in SUPPORTED_FUSION_TYPES else "Generic"
            if is_swiglu_or_linear_mlp_region(region_ops) and eff_ft != "MLP":
                raise ValueError(
                    f"Refusing to wrap pure Linear/SwiGLU MLP region '{spec.name}' (0 Conv2d, >=2 Linear/Matmul) "
                    f"in Generic HpcContext (Forbidden Zone #6: generic MLP codegen fails in MlpCodegen.cpp, "
                    f"MLP_UP/DOWN split regresses latency by +17.0% / DDR +31.7%, and full-graph 8xMLP under "
                    f"tight 12 MiB L2M regresses +1.51 ms via +115..130 MiB L2M contention). "
                    f"If deliberately benchmarking dedicated MLP codegen on large-M/loose-L2M models, pass fusion_type='MLP'."
                )
            if is_token_3d_generic_region(region_ops) and eff_ft not in ("MLP", "QKV_PROJECTION", "GDN_GENERIC"):
                raise ValueError(
                    f"Refusing to wrap 3D token region '{spec.name}' (0 Conv2d, rank-3 outputs) in Generic "
                    f"HpcContext (Empirical V2: triggers b30-opt Codegen Failed). Pass fusion_type in "
                    f"{{'MLP','QKV_PROJECTION','GDN_GENERIC'}} or allow_forbidden_ops=True only for negative tests."
                )

        all_tilings: List[Optional[Sequence[Tuple[int, int]]]] = [spec.tiling]
        all_tilings.extend(spec.tiling_by_idx.values())
        for t_spec in all_tilings:
            if is_spatial_splitting_tiling(t_spec) and not spec.allow_halo_tiling and has_spatial_halo_conv(region_ops):
                raise ValueError(
                    f"Refusing explicit spatial tiling {t_spec} on 3x3/halo Conv region '{spec.name}' "
                    f"(Forbidden Zone #3: causes +35.4% DDR/latency regression or stride-2 compile crash). "
                    f"Use tiling=None (transpose folding) or non-splitting tiling=[(1, 1)] (layout/memory activation)."
                )

        if not spec.allow_dangling_pre_process:
            region_set = set(region_ops)
            for op in region_ops:
                if op.name == "qnt.const_fake_quant" and "activation_pre_process" in parse_mod_name(op):
                    uses_inside = any(u.owner in region_set for r in op.results for u in r.uses)
                    uses_outside = any(u.owner not in region_set for r in op.results for u in r.uses)
                    if uses_outside and not uses_inside:
                        raise ValueError(
                            f"Refusing dangling trailing activation_pre_process '{parse_mod_name(op)}' at exit of "
                            f"region '{spec.name}' (Forbidden Zone #5: triggers extra VPU quantize/eltwise and "
                            f"breaks Bit-Exact by ±1..4 LSB). Exclude this op or enable auto_trim_dangling_pre_process=True."
                        )

    def wrap_region(self, spec: HpcRegionSpec) -> RegionBoundary:
        """Wrap a convex op region in `HpcContext` with exact live-in/live-out HpcInfo bindings."""
        ops = self.ops
        if spec.op_indices:
            selected_list = [ops[i] for i in sorted(set(spec.op_indices))]
        elif spec.predicate is not None:
            selected_list = [op for i, op in enumerate(ops) if op.name != "func.return" and spec.predicate(i, op)]
        elif spec.mod_prefixes:
            idxs = self.select_ops_by_mod_prefixes(
                spec.mod_prefixes,
                include_const_deps=False,
                exclude_op_names=spec.exclude_ops,
                trim_exit_pre_process=spec.auto_trim_dangling_pre_process,
            )
            selected_list = [ops[i] for i in idxs]
        else:
            raise ValueError(f"HpcRegionSpec({spec.name}) must specify op_indices, mod_prefixes, or predicate")

        trimmed_cnt = 0
        if spec.auto_trim_dangling_pre_process and not spec.allow_dangling_pre_process:
            selected_list, trimmed_cnt = self.trim_dangling_exit_pre_process(selected_list)

        selected_ops = set(selected_list)
        if not selected_ops:
            raise ValueError(f"HpcRegionSpec({spec.name}) matched 0 operations")

        self._validate_region_guardrails(selected_list, spec)
        region_ops, hoisted_cnt, evicted_cnt = self._compute_closure_and_reposition(selected_ops)
        region_set = set(region_ops)

        live_ins: List[Value] = []
        seen_in: Set[Value] = set()
        for op in region_ops:
            for v in op.operands:
                owner = v.owner
                if isinstance(owner, Operation) and owner in region_set:
                    continue
                if v not in seen_in:
                    seen_in.add(v)
                    live_ins.append(v)

        live_outs: List[Value] = []
        seen_out: Set[Value] = set()
        for op in region_ops:
            for r in op.results:
                if any(u.owner not in region_set for u in r.uses):
                    if r not in seen_out:
                        seen_out.add(r)
                        live_outs.append(r)

        if not live_outs:
            raise ValueError(f"HpcRegionSpec({spec.name}) has 0 live-out values")

        def _safe_tensor_layout(val: Value, requested_lay: Layout, allow_non4d_explicit: bool = False) -> Layout:
            vty = val.type
            if not isinstance(vty, RankedTensorType):
                return Layout.LsNone
            el_s = str(vty.element_type).lower()
            if any(idx_tok in el_s for idx_tok in ("si32", "si64", "ui32", "ui64", "i32", "i64", "i1")):
                return Layout.LsNone
            if vty.rank == 4:
                return requested_lay
            if allow_non4d_explicit and vty.rank in (2, 3):
                return requested_lay
            return Layout.LsNone

        eff_ft = spec.fusion_type if spec.fusion_type in SUPPORTED_FUSION_TYPES else "Generic"
        allow_non4d = eff_ft in ("MLP", "QKV_PROJECTION", "GDN_GENERIC")

        in_infos = [
            HpcInfo(
                layout_infos=_safe_tensor_layout(
                    live_ins[i],
                    spec.in_layouts_by_idx.get(i, spec.in_layout),
                    allow_non4d_explicit=(allow_non4d or i in spec.in_layouts_by_idx),
                )
            )
            for i in range(len(live_ins))
        ]
        out_infos = []
        auto_warned = False
        for i in range(len(live_outs)):
            eff_out_lay = _safe_tensor_layout(
                live_outs[i],
                spec.out_layouts_by_idx.get(i, spec.out_layout),
                allow_non4d_explicit=(allow_non4d or i in spec.out_layouts_by_idx),
            )
            vty_out = live_outs[i].type
            is_tileable_tensor = (
                isinstance(vty_out, RankedTensorType)
                and vty_out.rank >= 2
                and not any(idx_tok in str(vty_out.element_type).lower() for idx_tok in ("si32", "si64", "ui32", "ui64", "i32", "i64", "i1"))
            )
            if i in spec.tiling_by_idx:
                raw_t = spec.tiling_by_idx[i]
                tiling = raw_t if (raw_t and is_tileable_tensor) else None
            else:
                tiling = spec.tiling if (spec.tiling and i == spec.tiling_output_idx and is_tileable_tensor) else None
            eff_mem = spec.memory_by_idx.get(i, spec.memory)
            if eff_mem == MemorySpace.Auto and not auto_warned:
                warnings.warn(
                    f"Region '{spec.name}' binds MemorySpace.Auto(-1), which lowers identically to "
                    f"MemorySpace.Ddr on HBDK4 (V1 empirical finding). Use MemorySpace.L1M / MemorySpace.L2M "
                    f"for on-chip residency or MemorySpace.Ddr explicitly.",
                    UserWarning,
                    stacklevel=2,
                )
                auto_warned = True
            out_infos.append(
                HpcInfo(
                    layout_infos=eff_out_lay,
                    tiling_infos=tiling,
                    memory_info=eff_mem,
                )
            )

        first_op = region_ops[0]
        ops_now = self.ops
        last_idx = ops_now.index(region_ops[-1])
        after_last = ops_now[last_idx + 1]

        with self.ctx, first_op.location, InsertionPoint(first_op):
            infos_in = bind_hpc_value_info(live_ins, in_infos)
            with _make_hpc_context(
                infos_in,
                ctx=self.ctx,
                block=self.block,
                loc_info=spec.name,
                fusion_type=eff_ft,
                gdn_presplit=spec.gdn_presplit,
                gdn_merge=spec.gdn_merge,
            ):
                start_indicator = list(self.block.operations)[-1]
                start_indicator.move_before(first_op)
                bind_hpc_value_info(live_outs, out_infos)
            end_indicator = list(self.block.operations)[-1]
            end_indicator.move_before(after_last)

        # Canonicalize `hbir.info` child order AND restore exact per-output `tiling_infos`
        # inside START/END indicators deterministically.
        # Upstream C++ `HpcContextFacade` (hbdk4 <=4.16) stores value->HpcInfo in an unordered
        # pointer map (ASLR-nondeterministic iteration order) AND only preserves `tiling_infos`
        # from the first iterated entry — silently dropping `tiling_infos` on multi-output
        # regions whenever live_outs[0] does not hash first!
        expected_out_tiling: Dict[Value, List[Tuple[int, int]]] = {}
        for out_val, out_inf in zip(live_outs, out_infos):
            if out_inf.tiling_infos:
                expected_out_tiling[out_val] = [(int(ax), int(num)) for ax, num in out_inf.tiling_infos]

        val_order: Dict[Value, Tuple[int, int]] = {}
        for arg_i, arg in enumerate(self.block.arguments):
            val_order[arg] = (-1, arg_i)
        for op_i, cur_op in enumerate(self.ops):
            for res_i, res_v in enumerate(cur_op.results):
                val_order[res_v] = (op_i, res_i)

        with self.ctx:
            for ind_op in (start_indicator, end_indicator):
                if not ind_op.regions:
                    continue
                ind_blk = ind_op.regions[0].blocks[0]
                kids = list(ind_blk.operations)
                if len(kids) <= 1:
                    continue
                ret_k = kids[-1]
                info_kids = [k for k in kids[:-1] if k.name == "hbir.info" and len(k.operands) == 1]
                if len(info_kids) > 1:
                    for k in sorted(info_kids, key=lambda x: val_order.get(x.operands[0], (1 << 30, 0))):
                        k.move_before(ret_k)
                if ind_op == end_indicator and expected_out_tiling:
                    for k in info_kids:
                        v = k.operands[0]
                        cur_s = str(k.attributes["hpc_info"])
                        want_t = expected_out_tiling.get(v)
                        want_str = (
                            "[" + ", ".join(f"[{ax}, {num}]" for ax, num in want_t) + "]"
                            if want_t
                            else "[]"
                        )
                        # Bracket-balanced replacement for `tiling_infos=[...]` regardless of attr ordering
                        m_ti = re.search(r"tiling_infos\s*=\s*\[", cur_s)
                        if m_ti is None:
                            raise ValueError(
                                f"Unparseable hpc_info attribute (missing tiling_infos=[...]): {cur_s!r}"
                            )
                        br_start = m_ti.end() - 1
                        depth = 0
                        br_end = -1
                        for ci in range(br_start, len(cur_s)):
                            ch = cur_s[ci]
                            if ch == "[":
                                depth += 1
                            elif ch == "]":
                                depth -= 1
                                if depth == 0:
                                    br_end = ci + 1
                                    break
                        if br_end < 0:
                            raise ValueError(
                                f"Unbalanced brackets in hpc_info tiling_infos attribute: {cur_s!r}"
                            )
                        patched_s = cur_s[: m_ti.start()] + f"tiling_infos={want_str}" + cur_s[br_end:]
                        if patched_s != cur_s:
                            k.attributes["hpc_info"] = Attribute.parse(patched_s)

        self.module.module.operation.verify()
        return RegionBoundary(
            name=spec.name,
            op_count=len(region_ops),
            live_in_types=tuple(str(v.type) for v in live_ins),
            live_out_types=tuple(str(v.type) for v in live_outs),
            hoisted_const_count=hoisted_cnt,
            evicted_unrelated_count=evicted_cnt,
            trimmed_exit_pre_process_count=trimmed_cnt,
        )

    # ------------------------------------------------------------------
    # Export-free Graph Algebraic Passes (G1-G4) & Reference IO Alignment
    # ------------------------------------------------------------------
    def apply_e0_graph_passes(
        self,
        fuse_conv: bool = True,
        fuse_linear: bool = True,
        max_total_out_channels: int = 512,
    ) -> Dict[str, Any]:
        """Run strictly Bit-Exact (E0) graph passes: G1 sibling 1x1 fusion + G2 redundant op bypass."""
        g1_stats = fuse_sibling_1x1_convs_and_linears(
            self.module,
            max_total_out_channels=max_total_out_channels,
            fuse_conv=fuse_conv,
            fuse_linear=fuse_linear,
            allow_e1_mixed_out_fq=False,
        )
        g2_stats = eliminate_redundant_transposes_and_fq(self.module)
        return {"g1_sibling_fusion": g1_stats, "g2_redundant_elim": g2_stats}

    def apply_e1_graph_passes(
        self,
        commute_resize_conv: bool = True,
        max_resize_sites: Optional[int] = None,
        fuse_mixed_fq_siblings: bool = False,
    ) -> Dict[str, Any]:
        """Run mathematically equivalent (E1, cos>=0.999) passes such as G4 Resize2d<->1x1Conv."""
        out: Dict[str, Any] = {}
        if commute_resize_conv:
            out["g4_resize_conv1x1"] = commute_resize2d_and_1x1_conv(
                self.module, max_sites=max_resize_sites
            )
        if fuse_mixed_fq_siblings:
            out["g1_e1_mixed_fq"] = fuse_sibling_1x1_convs_and_linears(
                self.module, allow_e1_mixed_out_fq=True
            )
        return out

    # ------------------------------------------------------------------
    # Pack, convert, verify, inspect
    # ------------------------------------------------------------------
    def pack(self):
        self.module.module.operation.verify()
        pack_hpc_ops(self.module)
        return self.module

    def save(self, path: str) -> str:
        self.module.module.operation.verify()
        save(self.module, path)
        return path

    def convert_and_prepare(
        self,
        march: str = "nash-p",
        remove_io_types: Sequence[str] = ("Dequantize", "Quantize", "Cast"),
        assert_zero_hbtl: bool = True,
        ref_hbm_path: Optional[str] = None,
        nv12_preprocess: Optional[Dict[str, Any]] = None,
        auto_fix_hbtl_casts: bool = False,
        replace_index_type: bool = False,
    ):
        self.pack()
        if replace_index_type and hasattr(self.module, "replace_index_tensor_type"):
            self.module.replace_index_tensor_type()
        conv_m = convert(self.module, march)
        fn = conv_m.functions[0]
        if ref_hbm_path:
            align_io_to_reference_hbm(conv_m, ref_hbm_path, nv12_preprocess=nv12_preprocess)
        elif remove_io_types:
            fn.remove_io_op(op_types=list(remove_io_types))

        stats = statistics(conv_m, expand_fusion=False)
        hbtl = [k for k in stats[0] if "hbtl" in k.lower()]
        if hbtl and auto_fix_hbtl_casts:
            eliminate_converted_hbtl_casts(conv_m)
            stats = statistics(conv_m, expand_fusion=False)
            hbtl = [k for k in stats[0] if "hbtl" in k.lower()]

        if assert_zero_hbtl and hbtl:
            raise RuntimeError(f"Unexpected CPU hbtl ops after convert: {hbtl}")
        return conv_m

    @staticmethod
    def assert_same_io_signature(ref_module, cand_module) -> None:
        bf = ref_module.functions[0]
        cf = cand_module.functions[0]
        b_in = [(x.name, str(x.type)) for x in bf.flatten_inputs]
        c_in = [(x.name, str(x.type)) for x in cf.flatten_inputs]
        b_out = [(x.name, str(x.type)) for x in bf.flatten_outputs]
        c_out = [(x.name, str(x.type)) for x in cf.flatten_outputs]
        if b_in != c_in:
            raise AssertionError(f"Input signature mismatch:\n  ref={b_in}\n  cand={c_in}")
        if b_out != c_out:
            raise AssertionError(f"Output signature mismatch:\n  ref={b_out}\n  cand={c_out}")

    @staticmethod
    def inspect_fusions(conv_module) -> List[Dict[str, str]]:
        fn = conv_module.functions[0]
        res = []
        for op in fn.op.regions[0].blocks[0].operations:
            if op.name == "hbdk.fusion":
                attrs = {na.name: str(na.attr) for na in op.attributes}
                inner_ops = [iop.name for iop in op.regions[0].blocks[0].operations if iop.name != "hbdk.constant"]
                res.append({
                    "inputs": str([str(v.type) for v in op.operands]),
                    "outputs": str([str(r.type) for r in op.results]),
                    "inputLayouts": attrs.get("inputLayouts", ""),
                    "outputLayouts": attrs.get("outputLayouts", ""),
                    "tilingAxes": attrs.get("tilingAxes", ""),
                    "tilingNum": attrs.get("tilingNum", ""),
                    "outputMemorySpace": attrs.get("outputMemorySpace", ""),
                    "inner_ops": str(inner_ops),
                })
        return res
