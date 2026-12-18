# HBIR Lowering Mechanics, `tiling=[(1,1)]` + `LsAny`, Remark Observability & Warm-Cache Bucketing (v3.6)

Reference guide for export-free pre-convert QAT `.bc` (`hbir`/`qnt` dialect) transformation, per-port reference HBM contract / baseline L2M quota / debug parity alignment, SSA dominance invariants, `fusion_type` vs `loc_info` decoupling, OS-fd compiler remark observability, Warm-Cache-First scheduling, automated `loo-ablate`, and HBDK 4.8–4.16.1 compatibility.

---

## 1. End-to-End Export-Free Single-Graph Pipeline (v3.4)

```text
Pre-Convert QAT .bc (hbir + qnt dialect; full #hbdk.track preserved)
  │  [Upstream optional stage: `bpu-qat-bc-equiv-opt` for algebraic E-CSE / E-REDUND / E-FUSE]
  │
  │  1. Layout-Aware, SSA-Dominance-Safe Pure-NHWC & Adaptive Block `HpcContext`:
  │       - `choose_adaptive_hpc_memory`: `MemorySpace.L1M` when `max_l2m_size==0`, else `L2M`
  │       - `partition_into_l1m_blocks`: splits >16-Conv regions into <=12-Conv L1M sub-blocks
  │       - `tiling=None` (folds redundant `hbdk.transpose`) vs non-splitting `tiling=[(1, 1)]`
  │         (genuinely activates `Layout` + `MemorySpace.L1M/L2M` lowering without halo explosion)
  │       - 7 auto-enforced Forbidden Zone guards (`hbir.warp`, `pixel_shuffle`, spatial tiling
  │         `num > 1` on 3x3 halo, `hbir.softmax`/SDPA, dangling `activation_pre_process`,
  │         pure Linear/SwiGLU MLP, 3D token Generic HpcContext)
  │       - Dominance-safe entry/island/exit transposes + 4D `layernorm` / `keepDim` reduce / 6D PixelShuffle
  │  2. `pack_hpc_ops(module)` + `convert(module, march="nash-p")`
  │       - Strictly NO post-convert backend `.bc` op rewrites (`--forbid-post-convert-edit` default)
  │  3. Per-Port Reference HBM Contract Alignment (`align_io_to_reference_hbm`):
  │       - Erases unused dead inputs (`inp.erase()`) absent from `ref_hbm`
  │       - Peels attached Quantize/Dequantize/Cast per port (`arg.remove_attached_op()`)
  │         until `(dtype, shape)` matches `ref_hbm`, preserving `float32` outputs!
  │       - Syncs `sym_name` to `ref_hbm.graphs[0].name`
  │       - Auto-locks `max_l2m_size` to `ref_hbm` `region_6000` baseline quota (NO L2M search by default)
  │  4. Read-only `statistics(conv_m)` 0-CPU `hbtl` gate
  │  5. `hbdk4.compiler.compile(conv_m, out_hbm, enable_hpc=True, max_layer_group_size=60,
  │                             max_l2m_size=<baseline_locked>, cache_mode="enable", cache_path=<bucket>)`
  ▼
Single-entry BPU HBM binary (0 CPU hbtl, exact deployment IO & baseline L2M contract, 3-Seed Bit-Exact)
```

---

## 2. Empirical `HpcInfo` Lowering Mechanics (HBDK 4.14–4.16.1 Source + V1–V4 Verification)

1. **`tiling=None` vs Non-Splitting `tiling=[(1, 1)]` (V1)**:
   - When `HpcInfo.tiling_infos=None`, `b30-opt` lowers `hbdk.fusion` without explicit tile-anchored memory/layout constraints — meaning `MemorySpace.L1M` and `MemorySpace.L2M` (as well as `Ls16WxC` vs `LsAny`) compile to **byte-identical HBMs** (same SHA-256). However, the `hbdk.fusion` boundary itself still eliminates redundant `hbdk.transpose` ops (`1204T1 dyn_bev`: `3 -> 2` transposes, `-10.37%` E0 Bit-Exact).
   - Passing non-splitting sentinel `tiling=[(1, 1)]` sets `tilingAxes=[1], tilingNum=[1]` without spatially slicing the tensor (so `3×3` conv halo overlap stays zero and `is_spatial_splitting_tiling([(1, 1)]) == False`), while unlocking explicit `Layout` (`Ls16WxC` / `LsAllC` / `LsAny` / `LsNone`) and `MemorySpace` (`L1M` vs `L2M`) differentiation in `b30-opt`.
   - Any real spatial splitting (`num > 1`, e.g. `[(-3, 32)]` or `[(1, 2)]`) on 3×3 / stride-2 conv chains causes halo DDR explosion (`+35.4%`) or `b30-opt` failure and is blocked by `is_spatial_splitting_tiling` + `has_spatial_halo_conv`.
2. **`MemorySpace.Auto` Equals `MemorySpace.Ddr` (V1) & Per-Output `tiling_by_idx`**:
   - `MemorySpace.Auto` (`-1`) lowers identically to `MemorySpace.Ddr` (verified byte-identical SHA-256 on `dyn_bev`). `wrap_region()` emits a `UserWarning` whenever `MemorySpace.Auto` is bound; always specify `MemorySpace.L1M` or `MemorySpace.L2M` explicitly (or `"Adaptive"` in recipe JSONs, which selects `L1M` when `max_l2m_size == 0` and `L2M` otherwise).
   - Multi-output `HpcContext` regions can bind per-output non-splitting sentinels via `HpcRegionSpec.tiling_by_idx` (or `"tiling_by_idx": {"0": [[1, 1]], "1": [[1, 1]]}` in recipe JSONs).
3. **`debug` Parity, Prebuilt `--baseline-hbm` Reuse & `debug=False` 7-Unit `delta` Fallback (v3.5)**:
   - Both `fast_hpc_search.py` and `apply_full_recipe.py` auto-match `compile(..., debug=...)` to `--ref-hbm`'s `.horizon.debug_info` section presence (override with `--debug` / `--no-debug`).
   - Passing `--baseline-hbm <path>` to `fast_hpc_search.py` skips recompiling `00_base` and uses the prebuilt same-version HBM directly as the on-board 3-seed Bit-Exact reference.
   - When `hbdk4-perf` decodes a `debug=False` HBM, its JSON `details` array is empty; `apply_full_recipe.py delta` automatically falls back to `--base-hwperf-log` / `--cand-hwperf-log` (or a sibling `*.log`) to unwrap 24-bit HPM counters and recover exact 7-unit (`LOAD/STORE/TAE/TRANS/VAE/VPU/AAE`) union busy deltas.
   - `apply_full_recipe.py loo-ablate` automates warm-cache Leave-One-Out full-graph region pruning (`loo_00_all_regions`, `loo_XX_drop_<region>`, `loo_NN_drop_all_regions`) with SHA-256 HBM deduplication.
3. **`MemorySpace.L2M` Pinning Under `alloc_l2m_only_for_specified=True` (V2 — Opt-in Only)**:
   - `alloc_l2m_only_for_specified=True` disables automatic compiler L2M allocation while still honoring explicit `MemorySpace.L2M` `HpcInfo` pins. Because flipping this flag invalidates the entire compile cache (cold compile `~215.6 min` on `1204T1`) and changes the L2M allocation model away from baseline, it is **strictly opt-in** (`--include-l2m-spec-only` / `--alloc-l2m-only-for-specified`) and disabled by default.
4. **Why `.hbo` Multi-Stage `hbdk-lld link` Is Removed from Default Workflow (v3.4)**:
   - `hbdk-lld` is a multi-graph container packer (`['stage_0', ..., 'stage_{K-1}']`), **not** an inter-procedural symbol linker (`func.call` across `.hbo` triggers `SIGSEGV`).
   - Full-graph partitioning forces all live-across tensors through DDR/L2M stage boundaries (Cut Tax) and requires upper-layer multi-graph serial Runtime orchestration. On `1204T1`, 2-stage `lg=60,60` regressed **`+2.282 ms (+5.73%)`** vs single-graph `lg=60` (`42.133 ms` vs `39.851 ms`), inflated L2M traffic by **`+308.7 MiB`**, and burned `168.5 min` compile time. Consequently, single-graph compilation is the sole default workflow.

---

## 3. Critical IR & SSA Dominance Invariants

### A. NCHW Island Fallback Dominance (`canonicalize_subregion_nhwc`)
- Never create an op at `InsertionPoint(op)` referencing `op.results[0]` and call `move_after(op)` — if `op` has multiple 4D results or interleaved users, transient ordering can leave `%r` used before `op`. Always resolve `after_island_op = ops[ops.index(op) + 1]` and insert directly at `InsertionPoint(after_island_op)`.

### B. Per-Port Reference HBM Alignment (`Argument.remove_attached_op` & `erase`)
- Calling `inp.remove_attached_op()` mutates the underlying MLIR block argument and invalidates cached Python `Argument` wrappers and port names. Always re-index `fn.flatten_inputs[idx]` / `fn.flatten_outputs[idx]` on each peel iteration and restore `arg.name = orig_name` immediately after peeling.

### C. Scratch-CWD Isolation for `hbdk4.compiler.compile()`
- Always invoke `hbdk4.compiler.compile()` inside a local `/tmp/hbdk_scratch_*` temporary directory and copy the final `.hbm` out afterward so JuiceFS/NFS paths never trigger `hbdk-lld` `TempFile.h:38 file->discard()` crashes and concurrent compiles never collide on `model-codegen-info.json` / `acu_merger_*.elf`.

---

## 4. HBDK Compile Cache & Warm-Cache-First Bucketing (4.9× Speedup)

1. **Cache Bucket Key Isolation**:
   - Passing `cache_mode="enable", cache_path=<bucket_dir>` to `hbdk4.compiler.compile()` caches unmodified Layer Groups on disk.
   - Cache directories are strictly partitioned by `(enable_hpc, balance, max_layer_group_size, max_l2m_size, alloc_l2m_only_for_specified)` (e.g. `ehpc_1_b100_lg60_l2m12582912`). Mixing different `lg` or `max_l2m_size` values in one folder causes silent cache misses or stale reuse.
2. **Warm-Cache-First Two-Phase Scheduling (`fast_hpc_search.py`)**:
   - Launching 2–3 full-graph candidates concurrently on a **cold** cache bucket causes simultaneous duplicate Layer Group compilation plus CPU/memory thrashing (`1204T1`: `191 min` cold concurrent vs `141.7 min` cold solo vs **`38.0 min` warm** — a **4.9× speedup**).
   - `fast_hpc_search.py` automatically splits tasks via `split_warm_cache_primers()` when `--cache-dir` is passed:
     - **Phase 3A-1 (Primers)**: Compile ONE representative (`base` / `graph_passes_only`) per cache bucket first to populate disk cache cleanly.
     - **Phase 3A-2 (Warm Siblings)**: Compile all remaining `HpcContext` / LOO variants in that bucket on the hot disk cache.
   - If `--cache-dir` points under `/horizon-bucket/` (JuiceFS), the script automatically redirects the cache directory to fast local `/tmp/hbdk_cache_<uid>_<hash>` to avoid FUSE lock contention.
3. **`HpcContext` `fusion_type` vs `loc_info` Decoupling & OS-fd Compiler Remark Capture (v3.6)**:
   - `_make_hpc_context()` passes `loc_info=spec.name` (human-readable label) and `name="" if fusion_type == "Generic" else fusion_type` (compiler `symbolizeFusionType()` routing: `Generic` / `MLP` / `QKV_PROJECTION` / `GDN_GENERIC`), with automatic HBDK 4.16+ signature detection for `gdn_presplit` / `gdn_merge`.
   - `build_layout_map()` dynamically loads all 10 `Layout` enums (`Ls16WxC`, `Ls1W`, `LsAllC`, `LsAllH`, `LsAllW`, `LsAny`, `LsMvOnC`, `LsNone`, `LsResize`, `LsSlice`). On `tiling=[(1, 1)]` L1M/L2M candidates, `in_layout="LsAny"` inherits upstream native layout (per `B30FusionLayout.cpp`) without forcing redundant entry `hbdk.trans_layout`.
   - `capture_compile_remarks()` duplicates POSIX fd 1/2 around `hbdk4.compiler.compile()` so C++ MLIR `emitRemark()` lines (`High performance Flash Attention / SDPA / QKV / MLP / MoE Detected` and `Codegen Failed` / `Perf Regression` / `GdnGeneric Unfold` / `Tiling generic op failed`) are captured into `search_summary.json` and `integration_report.json` at zero compile overhead.
   - Cache bucket keys isolate `(enable_hpc, balance, max_layer_group_size, max_l2m_size, alloc_l2m_only_for_specified, enable_merge_layer)`.
   - When migrating BCs across HBDK versions, use `scan_and_slice_bc.py sanitize-bc` (`get_asm(enable_debug_info=True)`), never `str(module)`.
