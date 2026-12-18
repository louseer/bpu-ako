# Multi-Lever Search Space, L1M-First Routing, Empirical V1–V4 Findings & Forbidden Zones (v3.6)

Battle-tested engineering rules distilled from **12 production models** (`1204T1 dt_3in1_20hz_int8`, `e2e_dt_3in1`, `god-lidar`, `static-common`, `static-maptr`, `static-maptr_logic`, `static-others_head`, `parking-ar`, `e2e_stage2`, `e2e_stage3`, `traffic_light`, `god_park_sanwang_sdf`, `ADF-2B MLP`) and 550+ J6P (`nash-p` / B30P) compilation and on-board runs across HBDK 4.11–4.16.1.

---

## 1. Why Naive Mega-HPC Yielded 0% (or Wasted Hours) on Production Models

1. **Blanket `remove_io_op` vs Deployment HBM IO Contract Mismatch**:
   - Compiling a QAT `.bc` without stripping boundary ops leaves `f32 -> f16/si8/si16` VPU casts/quantizers that add `+410 ~ +850 us` (`e2e_stage2`, `god-lidar`, `e2e_stage3`), completely masking internal speedups.
   - Conversely, calling `fn.remove_io_op(["Dequantize", "Quantize", "Cast"])` across all ports clobbers `float32` outputs mandated by the deployment contract (`god-lidar`, `maptr`, `others_head`).
   - **Fix**: Pass `--ref-hbm` (`align_io_to_reference_hbm`), which matches every input/output port by name, erases dead unused inputs, peels only the ops needed to hit exact `(dtype, shape)`, and syncs `sym_name`.
2. **Silent Ignore of `MemorySpace` / `Layout` When `tiling=None` (Empirical V1)**:
   - Under HBDK 4.14–4.16.1, wrapping a region with `tiling=None` silently ignores `MemorySpace.L1M` vs `MemorySpace.L2M` and `Layout` differences (producing **byte-identical HBMs** with identical SHA-256). Even so, `tiling=None` still triggers HBIR transpose folding (e.g. `dyn_bev` `3 -> 2` `hbdk.transpose`, `-10.37%` E0 BE).
   - **Fix**: To genuinely activate `Ls16WxC` and Tier-1 `MemorySpace.L1M` vs Tier-2 `L2M` differentiation without triggering 3×3 halo tiling explosions, bind the non-splitting sentinel **`tiling=[(1, 1)]`** (`dyn_bev` yielded 4 distinct SHAs, `Ls16WxC` fastest at `-5.25%` BE). Never confuse `MemorySpace.Auto` (`-1`) with auto on-chip placement — it lowers identically to `MemorySpace.Ddr` (verified byte-identical SHA).
3. **Unnecessary `.hbo` Staging & Unrequested L2M Compile Searches (v3.4 Time-Savings Rule)**:
   - **`.hbo` multi-stage `hbdk-lld link` removed from default workflow**: Empirical verification on `traffic_light` and `1204T1` (`staged_1610_lg60_60`: `42.133 ms` vs single-graph `39.851 ms`, **`+2.282 ms / +5.73%` regression**, L2M traffic `+308.7 MiB`, compile cost `168.5 min`) confirmed that inter-stage Cut Tax rarely pays off and breaks single-entry deployment.
   - **L2M compile parameters strictly locked to baseline by default**: Never sweep `max_l2m_size`, `max_l2m_size=None`, or `alloc_l2m_only_for_specified=True` unless the user explicitly opts in (`--include-l2m-none` / `--include-l2m-spec-only`). On `1204T1`, an uncached `alloc_l2m_only_for_specified=True` compile alone consumed **`215.6 min`** (`3.6 h`) and still lost to the baseline-L2M winner (`40.018 ms` vs `39.851 ms`).
   - **Warm-cache-first single-point `lg=60` + `--baseline-hbm` reuse**: Always lock `max_l2m_size` and `debug` parity to `--ref-hbm`, default `enable_hpc=True` (`1204T1` alone: `43.966 -> 40.817 ms`, `-3.150 ms / -7.16%` BE), keep `--enable-graph-passes=False` by default (algebraic passes live in `bpu-qat-bc-equiv-opt`), search **only `lg=60`** (`--sweep-lg 60`, deferring manual `HpcContext` directly onto the `lg=60` warm cache bucket unless `--keep-default-lg-hpc`), reuse any existing same-version baseline via `--baseline-hbm`, and prime ONE candidate per `(enable_hpc, balance, lg, l2m)` cache bucket first (`38 min` warm vs `185+ min` cold — **4.9× compile speedup**).
4. **Monolithic Mega-HPC & Isolated-Slice MLP Overfitting (Empirical V3)**:
   - Wrapping 56–107 Convs into one `Mega-HPC` region causes L1M eviction (`god-lidar` `+48.6 us`). Use `partition_into_l1m_blocks` (`<=12` Convs/block) and `apply_full_recipe.py --skip-regions` Leave-One-Out pruning.
   - Wrapping `name="MLP"` can look attractive on an isolated large-M slice (`1204T1` `ate0`: `-15.7 us` BE with Add, `-25.9 us` E1 without Add), yet regresses on small-M slices (`dit0_blk0`: `+10..+70 us`) AND regresses **`+1.51 ms`** on the full 1204T1 graph (`41.360 ms` vs `39.851 ms`) because 8×MLP injects `+115..+130 MiB` L2M contention and `+37..+39 MiB` DDR spill under the 12 MiB L2M cap.
5. **Useless B30 Environment Variable Sweeps (Empirical V4)**:
   - Verified on HBDK 4.16.1: 6 B30 compiler env vars (`B30_DISABLE_RESIZE_MERGE`, `B30_ENABLE_SPLIT_MATMUL`, `B30_OPT_LAYOUT`, `B30_USE_L1M_FIRST`, etc.) are strictly neutral (`±2 us`), and `COMPRESS_ENABLE=1` crashes compilation. Only `enable_hpc=True`, `max_layer_group_size=60`, and (opt-in only) `alloc_l2m_only_for_specified=True` produce real schedule changes.

---

## 2. Four Bottleneck Regimes & Actionable Routing Matrix

`scan_and_slice_bc.py scan` classifies every model into one of four actionable regimes:

| Regime | Diagnostic Signature | Primary Winning Levers (v3.4 Single-Graph Streamlined) |
|---|---|---|
| **Regime 1: 4D Conv Spill / Multi-Branch Transpose** | `eligible_region_count >= 1`, `SpillM > 0` or multi-branch / 4D LayerNorm / PixelShuffle | `--ref-hbm` (lock baseline L2M) + `enable_hpc=True` + `--sweep-lg 60` + Warm-Cache-First `--cache-dir` + Adaptive `L1M/L2M` Block-HPC (`tiling=None` fold + `tiling=[(1,1)]` `L1M` activation) + full-graph LOO `--skip-regions` |
| **Regime 2: 4D Conv TAE Compute-Saturated** | `tae_us / union_us > 88%`, `trans_us < 3%`, `SpillM == 0` | `--ref-hbm` + `enable_hpc=True` + `--sweep-lg 60` (delegate algebraic Conv1x1/Resize passes to `bpu-qat-bc-equiv-opt`) |
| **Regime 3: Low 4D Span (`< 8%`) / Mixed Pipeline** | `eligible_perf_pct < 8%` | Skip slice search; run full-graph `fast_hpc_search.py` with `--ref-hbm --cache-dir --sweep-lg 60 --sweep-balance 2` (optional `--ab-enable-hpc`) |
| **Regime 4: Matmul / Attention SDPA / VAE Dominated** | `eligible_region_count == 0` | Skip manual 4D `HpcContext` (and never wrap 3D tokens or pure MLP); run `--ref-hbm` + `enable_hpc=True` + `--sweep-lg 60` |

---

## 3. Optimization Levers Ranked by Verified Payoff vs Compile Cost (v3.4)

| Priority | Lever | Equivalence | Typical Gain | Compile Cost |
|---|---|---|---|---|
| **1** | **Reference HBM Per-Port IO Alignment & Baseline L2M Lock (`--ref-hbm`)** | Exact Contract | Eliminates `+410 ~ +850 us` boundary Quantize/Dequantize/Cast overhead | Baseline 1× |
| **2** | **`enable_hpc=True` + Single-Point `max_layer_group_size=60` (with Warm-Cache-First `--cache-dir`)** | **E0 Bit-Exact** | `-1.4% ~ -9.4%` whole-model (`1204T1` `43.966 -> 39.851 ms`, `maptr` `-5.23%`, `static-common` `-7.16%`) | 1 cold primer (`1×`), siblings **4.9× faster** |
| **3** | **Adaptive `L1M / L2M` Block-Level `HpcContext` + Pure-NHWC (`tiling=None` & `tiling=[(1,1)]`) + Full-Graph LOO** | **E0 Bit-Exact** | `-3.8% ~ -14.8%` slice (`dyn_bev` `-10.37%` / `-5.25%`); `-0.4% ~ -1.5%` full-graph after LOO pruning | Warm-cache incremental (~38 min on 1204T1) |
| **4** | **Read-Only Offline `analyze-l1m` / `analyze-l2m` Diagnostics** | Read-Only | Pinpoints low-watermark L1M spills & `load_ratio` sweet spot (`4/6/8/12 MiB`) | **0 compile cost** (~30 s) |
| **Opt-in Only** | **Explicit L2M Compile Knobs (`--include-l2m-spec-only` / `--include-l2m-none`)** | **E0 Bit-Exact** | Zero-L2M fallback (`1204T1` `40.018 ms` @ `0 MiB L2M`, `-0.467 ms` vs 4.12.0 ref) when user wants to reclaim L2M for co-running models | Cold cache (~215 min on 1204T1) — **OFF by default** |

*(Note: Pre-convert algebraic equivalence passes — Global Quant-Aware CSE, loop-invariant hoisting, sibling 1×1 Conv/Linear horizontal fusion, bounded f16 clip elimination, tile hoisting — are owned by `bpu-qat-bc-equiv-opt` and run before `bpu-qat-bc-hpc-opt`.)*

---

## 4. Seven Hard Engineering Forbidden Zones (Auto-Guarded in `qat_bc_hpc_editor.py`)

| # | Forbidden Action | Failure Mechanism | Observed Impact | Auto-Guard |
|---|---|---|---|---|
| **1** | Wrapping VPU `hbir.warp` inside `HpcContext` | Breaks grid quant scale folding | **Bit-Exact FAIL** | Auto-rejected; hoisted via `find_warp_branch_ops` + `move_branch_before` |
| **2** | Splitting cross-boundary fixed-point scale pairs (6D `pixel_shuffle`) | Breaks scale propagation across `hbir.fusion` | `convert()` crash | Keep producer + 6D `pixel_shuffle` + consumer in ONE region |
| **3** | Real spatial splitting `tiling` (`num > 1`, e.g. `(-3, 32)` or `(1, 2)`) on 3×3/halo Conv, or `vpuPrefetch` | Halo overlap explodes DDR reads / stride-2 chain fails; `vpuPrefetch` triggers `SIGILL` | **`+35.4%` latency/DDR or compile crash** | Auto-rejected by `is_spatial_splitting_tiling` + `has_spatial_halo_conv`; use `tiling=None` or non-splitting `tiling=[(1, 1)]` |
| **4** | Wrapping or fusing across Attention SDPA (`hbir.softmax` / decomposed SDPA) | Blocks HBDK4 automatic Flash-SDPA | **`+26.2%` latency & `12.5×` DDR** | Auto-rejected in `HpcContext` and Pass G1 `_feeds_decomposed_sdpa` |
| **5** | Leaving dangling exit `activation_pre_process` at `HpcContext` exit | Extra VPU quantize across boundary | **`+36 us` & ±1..4 LSB drift** | Auto-trimmed by `trim_dangling_exit_pre_process` |
| **6** | Wrapping pure Linear / SwiGLU MLP blocks (`0 Conv2d`, `>=2 Linear/Matmul`) in Generic `HpcContext` | `MlpCodegen.cpp` failure / f16 DDR spill / full-graph L2M contention (`+115..130 MiB`) | **`+17.0%` (ADF-2B) / `+1.51 ms` (1204T1 full-graph)** | Auto-rejected by `is_swiglu_or_linear_mlp_region` unless explicit `fusion_type="MLP"` (LOO-verify!) |
| **7** | Wrapping 3D token regions (`0 Conv2d`, rank-3 outputs) in Generic `HpcContext` | Unsupported rank-3 generic fusion codegen (V2 `tf_dyn`) | **`b30-opt Codegen Failed`** | Auto-rejected by `is_token_3d_generic_region` unless explicit `fusion_type` in `{MLP, QKV_PROJECTION, GDN_GENERIC}` |

*(Law 7 Cross-Module Overlap Warning: `scan_and_slice_bc.py scan --perf-json` computes `overlap_ratio` and `hetero_overlap_ratio` (`TAE↔VPU`) against external modules; candidates with `overlap_ratio > 0.30` or `hetero_overlap_ratio > 0.25` are flagged `BARRIER_RISK_OVERLAP` and score-discounted `×0.55` to prevent monolithic `HpcContext` synchronization barriers from destroying cross-module parallelism.)*

---

## 5. Two-Tier Verification Gate (E0 Bit-Exact & E1 Cosine-Gated)

- **Tier E0 (Default — Mandatory for all IR/HPC/Scheduler candidates)**:
  - `100%` byte-for-byte `uint8` equality (`diff_bytes == 0`) across **all** output ports on **3 random seeds (`101, 202, 303`)**, exact IO `(name, dtype, shape)` parity, `0 CPU hbtl`, and baseline L2M quota compliance.
- **Tier E1 (Opt-in `--allow-e1` ONLY)**:
  - Must achieve `0 CPU hbtl`, exact IO `(name, dtype, shape)` parity, and `cos_sim >= 0.999` (default `--e1-min-cos 0.999`) across all outputs on all 3 seeds, reported explicitly as `E1_COSINE_GATED` with `max_abs` and `cos_sim`.
