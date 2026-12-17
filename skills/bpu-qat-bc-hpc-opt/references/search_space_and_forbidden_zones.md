# Multi-Lever Search Space, L1M-First Routing, Forbidden Zones & Verification Gates (v3.2)

Battle-tested engineering rules distilled from **11 production models** (`e2e_dt_3in1`, `god-lidar`, `static-common`, `static-maptr`, `static-maptr_logic`, `static-others_head`, `parking-ar`, `e2e_stage2`, `e2e_stage3`, `traffic_light`, `god_park_sanwang_sdf`, `ADF-2B MLP`) and 450+ J6P (`nash-p` / B30P) compilation and on-board runs.

---

## 1. Why Naive Mega-HPC Yielded 0% on Many Production Models (Five Root Causes)

1. **Blanket `remove_io_op` vs Deployment HBM IO Contract Mismatch**:
   - Compiling a QAT `.bc` without stripping boundary ops leaves `f32 -> f16/si8/si16` VPU casts/quantizers that add `+410 ~ +850 us` (`e2e_stage2`, `god-lidar`, `e2e_stage3`), completely masking internal speedups.
   - Conversely, calling `fn.remove_io_op(["Dequantize", "Quantize", "Cast"])` across all ports clobbers `float32` outputs mandated by the deployment contract (`god-lidar` `occupancy_velocity`, all 37 `maptr` outputs, all 16 `others_head` outputs).
   - **Fix**: Pass `--ref-hbm` (`align_io_to_reference_hbm`), which matches every input/output port by name, erases dead unused inputs, peels only the ops needed to hit exact `(dtype, shape)`, and syncs `sym_name`.
2. **Hardcoded `MemorySpace.L2M` Under `max_l2m_size=0` + Monolithic Mega-HPC**:
   - OTA2.2 multi-model baselines set `max_l2m_size=0`, rendering `MemorySpace.L2M` a no-op; `MemorySpace.L1M` is required (`choose_adaptive_hpc_memory(0) == "L1M"`, `-22.9 us` on `god-lidar` `lidar_neck.blocks`).
   - Wrapping 56–107 Convs into one `Mega-HPC` region causes L1M eviction and breaks async DMA/TAE overlap (`god-lidar` `bev_encoder` `+48.6 us` regression).
   - **Fix**: `partition_into_l1m_blocks` splits `>16`-Conv modules into `<=12`-Conv sub-blocks, and `apply_full_recipe.py --skip-regions` prunes negative-margin regions.
3. **Automatic Transpose Folding in HBDK 4.14+ Without Algebraic Graph Passes**:
   - `b30-opt` in HBDK 4.14+ already folds simple single-chain 4D NCHW↔NHWC transposes, making layout-only wrapping a 0% no-op on simple backbones.
   - **Fix**: Apply algebraic HBIR/backend passes G1–G4 (`qat_bc_graph_passes.py`) that `b30-opt` does **not** perform automatically.
4. **Hardcoding `enable_hpc=True` & Ignoring Layer-Group / Balance Co-Optimization**:
   - `enable_hpc=True` wins `-2.2%` on `e2e_stage3` (Flash-SDPA) but regresses `+6.2%` on `1124B1_stage1` and `+0.2% ~ +0.5%` on `others_head` / `traffic_light`.
   - Top-level `max_layer_group_size=60` (single-point sweet spot; do NOT sweep `32/48/84` by default to avoid cold-cache blowup, and keep `max_l2m_size` strictly identical to baseline unless L2M search is explicitly requested) and `balance` (`100 vs 2`) recover group-boundary stalls (`maptr` `-5.23%`, `maptr_logic` `-4.75%`, `others_head` `-1.4%`, `static-common` `-7.16%`) with 100% E0 Bit-Exactness.
5. **Cross-Toolchain Version Drift**:
   - Moving a 4.11.7 / 4.9.7 / 4.8.3 baseline HBM to 4.14.4 introduces compiler drift (e.g. `+0.60%` on `god-lidar`). Always audit `ref_hbm.toolkit_version` via `scan --ref-hbm` and benchmark against a same-version, same-contract baseline.

---

## 2. Four Bottleneck Regimes & Actionable Routing Matrix

`scan_and_slice_bc.py scan` classifies every model into one of four actionable regimes instead of giving up early:

| Regime | Diagnostic Signature | Primary Winning Levers |
|---|---|---|
| **Regime 1: 4D Conv Spill / Multi-Branch Transpose** | `eligible_region_count >= 1`, `SpillM > 0` or multi-branch / 4D LayerNorm / PixelShuffle | `--ref-hbm` + Pass G1/G2/G3 + Adaptive `L1M/L2M` Block-HPC (`<=12` Convs/block) + `--ab-enable-hpc` / `--sweep-lg` |
| **Regime 2: 4D Conv TAE Compute-Saturated** | `tae_us / union_us > 88%`, `trans_us < 3%`, `SpillM == 0` | `--ref-hbm` + Pass G1 (sibling `1x1` fusion) + Pass G4 (`--allow-e1` `Resize2d<->1x1Conv`) + `--sweep-lg 60` |
| **Regime 3: Low 4D Span (`< 8%`) / Mixed Pipeline** | `eligible_perf_pct < 8%` | Skip slice search; run full-graph `fast_hpc_search.py` with `--ref-hbm --cache-dir --ab-enable-hpc --sweep-lg 60 --sweep-balance 2` (+ `--allow-e1` if approved) |
| **Regime 4: Matmul / Attention SDPA / VAE Dominated** | `eligible_region_count == 0` | Skip manual 4D `HpcContext`; run Pass G1/G2/G3 (including 0-CPU `hbtl` cast repair) + `--ab-enable-hpc` + `--sweep-lg` |

---

## 3. Five-Dimensional Optimization Levers Ranked by Payoff

| Dim | Lever | Equivalence | Typical Gain |
|---|---|---|---|
| **1** | **Reference HBM Per-Port IO Alignment (`--ref-hbm`)** | Exact Deployment Contract | Eliminates `+410 ~ +850 us` boundary Quantize/Dequantize/Cast overhead |
| **2A** | **Pass G1: Sibling `1x1 Conv / Linear` Horizontal Fusion** | **E0 Bit-Exact** | `-120 ~ -326 us` per multi-branch head (`e2e_stage2` `vehicle`+`vrumerge` 10->2 convs) |
| **2B** | **Pass G2 & G3: Inverse Transpose / Dup-FQ Bypass & `hbtl` CPU Cast -> VPU `CAST_TYPE`** | **E0 Bit-Exact** | `-120 ~ -130 us` CPU stall removal & strict `0 CPU` compliance (`others_head`) |
| **2C** | **Pass G4 (`--allow-e1`): Upsample `Resize2d -> 1x1 Conv(C_out <= C_in)` Commutation** | **E1 (`cos >= 0.999`)** | `75%+` MAC & VPU channel reduction (`-155.8 us / -2.78%` on `static-common`) |
| **3** | **Adaptive `L1M / L2M` Block-Level `HpcContext` + Pure-NHWC** | **E0 Bit-Exact** | `-3.8% ~ -14.8%` slice, `-0.4% ~ -1.5%` full-graph when pruned via marginal ablation |
| **4** | **Scheduler Co-Optimization (`enable_hpc` A/B, top-level `max_layer_group_size`, `balance`)** | **E0 Bit-Exact** | `-1.4% ~ -7.2%` whole-model latency (`maptr` `-5.23%`, `maptr_logic` `-4.75%`, `static-common` `-7.16%`) |

---

## 4. Six Hard Engineering Forbidden Zones (Auto-Guarded)

| # | Forbidden Action | Failure Mechanism | Observed Impact | Auto-Guard |
|---|---|---|---|---|
| **1** | Wrapping VPU `hbir.warp` inside `HpcContext` | Breaks grid quant scale folding | **Bit-Exact FAIL** | Auto-rejected; hoisted via `find_warp_branch_ops` + `move_branch_before` |
| **2** | Splitting cross-boundary fixed-point scale pairs (6D `pixel_shuffle`) | Breaks scale propagation across `hbir.fusion` | `convert()` crash | Keep producer + 6D `pixel_shuffle` + consumer in ONE region |
| **3** | Spatial tiling (`(-3, 32)`) on 3×3/halo Conv regions, or `vpuPrefetch` | Halo overlap explodes DDR reads; `vpuPrefetch` triggers `SIGILL` | **`+35.4%` latency/DDR** | Auto-rejected by `has_spatial_halo_conv`; keep `tiling=None` |
| **4** | Wrapping or fusing across Attention SDPA (`hbir.softmax` / decomposed SDPA) | Blocks HBDK4 automatic Flash-SDPA | **`+26.2%` latency & `12.5×` DDR** | Auto-rejected in both `HpcContext` and Pass G1 `_feeds_decomposed_sdpa` |
| **5** | Leaving dangling exit `activation_pre_process` at `HpcContext` exit | Extra VPU quantize across boundary | **`+36 us` & ±1..4 LSB drift** | Auto-trimmed by `trim_dangling_exit_pre_process` |
| **6** | Wrapping pure Linear / SwiGLU MLP blocks (`0 Conv2d`, `>=2 Linear/Matmul`) | `MlpCodegen.cpp` failure / f16 DDR spill | **`+17.0%` latency, `+31.7%` DDR** | Auto-rejected by `is_swiglu_or_linear_mlp_region` |

---

## 5. Two-Tier Verification Gate (E0 Bit-Exact & E1 Cosine-Gated)

- **Tier E0 (Default — Mandatory for all IR/HPC/Scheduler candidates)**:
  - `100%` byte-for-byte `uint8` equality (`diff_bytes == 0`) across **all** output ports on **3 random seeds (`101, 202, 303`)**, exact IO `(name, dtype, shape)` parity, and `0 CPU hbtl`.
- **Tier E1 (Opt-in `--allow-e1` ONLY — e.g. Pass G4 `Resize2d <-> 1x1 Conv`)**:
  - Must achieve `0 CPU hbtl` (ensuring `Resize2d` runs on BPU `si8/si16/f16`, never CPU `f32`), exact IO `(name, dtype, shape)` parity, and `cos_sim >= 0.999` (default `--e1-min-cos 0.999`) across all outputs on all 3 seeds, reported explicitly as `E1_COSINE_GATED` with `max_abs` and `cos_sim` so users can decide whether to adopt E0 or E1.
