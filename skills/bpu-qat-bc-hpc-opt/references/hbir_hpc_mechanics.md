# HBIR Lowering Mechanics, Graph Passes (G1–G4), L1M-First Hierarchy & `.hbo` `link` Pipeline (v3.2)

Reference guide for export-free QAT `.bc` (`hbir`/`qnt` dialect) transformation, per-port reference HBM contract alignment, SSA dominance invariants, and HBDK 4.8–4.15 compatibility.

---

## 1. End-to-End Export-Free Optimization Pipeline (v3.0)

```text
Pre-Convert QAT .bc (hbir + qnt dialect; full #hbdk.track preserved)
  │  1. Algebraic Pre-Convert Graph Passes (`qat_bc_graph_passes.py`):
  │       - Pass G1 (E0): Sibling 1x1 `hbir.conv` & `hbir.linear` horizontal weight/bias
  │         concat + `hbir.slice` (hoists pure const chains before `first_op`; SDPA-safe;
  │         never calls `op.erase()` on live overlay ops!)
  │       - Pass G2 (E0): Inverse `hbir.transpose` pair, duplicate `qnt.const_fake_quant`,
  │         and identity `hbir.reshape` bypass
  │       - Pass G4 (E1, `--allow-e1`): Upsampling `hbir.resize2d -> 1x1 hbir.conv(Co<=Ci)`
  │         low-resolution commutation (preserves `si8` FQ or `f16` cast so BPU VPU runs
  │         `b30vpu.resize2d` with 0 CPU fallback)
  │  2. Layout-Aware, SSA-Dominance-Safe Pure-NHWC & Adaptive Block `HpcContext`:
  │       - `choose_adaptive_hpc_memory`: `MemorySpace.L1M` when `max_l2m_size==0`, else `L2M`
  │       - `partition_into_l1m_blocks`: splits >16-Conv regions into <=12-Conv L1M sub-blocks
  │       - Dominance-safe entry/island/exit transposes + 4D `layernorm` / `keepDim` reduce / 6D PixelShuffle
  │  3. `pack_hpc_ops(module)` + `convert(module, march="nash-p")`
  │  4. Per-Port Reference HBM Contract Alignment (`align_io_to_reference_hbm`):
  │       - Erases unused dead inputs (`inp.erase()`) absent from `ref_hbm`
  │       - Peels attached Quantize/Dequantize/Cast per port (`arg.remove_attached_op()`)
  │         until `(dtype, shape)` matches `ref_hbm`, preserving `float32` outputs!
  │       - Syncs `sym_name` to `ref_hbm.graphs[0].name`
  │  5. Pass G3 (E0): `eliminate_converted_hbtl_casts(conv_m)` replaces residual CPU
  │     `hbtl.call` casts (`si16->si64->f32`, `f32->si32`) with `b30vpu.unary_eltwise(CAST_TYPE)`
  │  6. `hbdk4.compiler.compile(conv_m, out_hbm, cache_mode="enable", cache_path=..., ...)`
  ▼
BPU HBM binary (0 CPU hbtl, exact deployment IO contract, verified on J6P)
```

---

## 2. Critical IR & SSA Dominance Invariants

### A. Heap-Safe & Dominance-Safe Graph Rewrites (Pass G1 & G4)
1. **Never Call `op.erase()` on Live Overlay Ops During Pre-Convert Graph Passes**:
   - Erasing ops referenced by HBDK's Python `OverlayModule` wrapper can corrupt internal pointer tables. Instead, redirect consumers via `replace_all_uses_with(...)` and let `save()` / `convert()` dead-code elimination clean up unused ops safely.
2. **Exact SSA Dominance Insertion Point**:
   - Inserting fused ops right before `func.return` only works for terminal head ops whose sole consumer is `func.return`; for intermediate branches (e.g. `traffic_light` `tsr3d_head`), downstream ops sit before `func.return` and fail `operation.verify()` (`operand #0 does not dominate this use`).
   - **Invariant**: Hoist pure constant weight chains (`w_const -> w_fq`) before `first_branch_op` via `move_before(first_branch_op)`, then insert the fused `concat -> conv/linear -> slice` at `InsertionPoint(first_branch_op)`. Because `first_branch_op <= all sibling branches < all branch consumers`, SSA dominance holds universally.
3. **E0 Quantization Equivalence Guard on Pass G1**:
   - Two sibling `1x1` convs/linears fuse with 0-byte E0 Bit-Exactness when they either have no immediate scalar output `qnt.const_fake_quant` (feeding `func.return`, `f16` `cast_type`, or float post-ops) OR share the **exact same** output `qnt.const_fake_quant` parameters. Branches with distinct `int8` output scales are kept separate in E0 mode so TAE hardware per-branch `int32 -> int8` requantization is never perturbed.
4. **0-CPU `si8 / f16` Invariant on Pass G4 (`commute_resize2d_and_1x1_conv`)**:
   - BPU `b30.resize2d` / `b30vpu.resize2d` accelerates `si8`, `si16`, and `f16` tensors natively, whereas unquantized `f32` NHWC `resize2d` falls back to CPU `hbtl.call: native::Resize2dBilinearNHWC`. Pass G4 moves either the downstream scalar `qnt.const_fake_quant` (`si8`) OR downstream `hbir.cast_type(f16)` right after the low-resolution `1x1 conv` so `resize2d` always executes on BPU hardware with `0 CPU hbtl`.

### B. NCHW Island Fallback Dominance (`canonicalize_subregion_nhwc`)
- Never create an op at `InsertionPoint(op)` referencing `op.results[0]` and call `move_after(op)` — if `op` has multiple 4D results or interleaved users, transient ordering can leave `%r` used before `op`. Always resolve `after_island_op = ops[ops.index(op) + 1]` and insert directly at `InsertionPoint(after_island_op)`.

### C. Per-Port Reference HBM Alignment (`Argument.remove_attached_op` & `erase`)
- Calling `inp.remove_attached_op()` mutates the underlying MLIR block argument and invalidates cached Python `Argument` wrappers and port names. Always re-index `fn.flatten_inputs[idx]` / `fn.flatten_outputs[idx]` on each peel iteration and restore `arg.name = orig_name` immediately after peeling.

---

## 3. HBDK Compile Cache & Cross-Version Notes

1. **Incremental Layer-Group Compile Cache (`--cache-dir`)**:
   - Passing `cache_mode="enable", cache_path=<dir>` to `hbdk4.compiler.compile()` (supported across HBDK 4.9.7–4.14.4+) caches compiled unmodified layer groups on disk, cutting full-model multi-candidate / ablation turnaround by **5–10×**. Separate cache subdirectories by `(enable_hpc, balance)` to avoid cross-option collisions.
2. **HBDK 4.11 `loc_info` vs 4.14+ `name` & Legacy `original_mac_num`**:
   - `_make_hpc_context()` adapts automatically between `HpcContext(..., loc_info=name)` (4.11.x) and `HpcContext(..., name=name)` (4.14+).
   - When migrating BCs across HBDK versions, use `scan_and_slice_bc.py sanitize-bc` (`get_asm(enable_debug_info=True)`), never `str(module)`.
3. **`.hbo` Compilation & `hbdk-lld` (`hbdk4.compiler.link`) Mechanics (v3.2 -> v3.2.2)**:
   - `compile(m, "stage.hbo", ..., max_layer_group_size=lg_i)` applies heterogeneous `lg_i` per stage, and `link([hbo_0, ..., hbo_{K-1}], "out.hbm")` packs `K` entry graphs (`['stage_0', ..., 'stage_{K-1}']`) into one `.hbm`.
   - `hbdk-lld` is a multi-graph container packer, **not** an inter-procedural symbol linker: external `func.func private` + `func.call` triggers `SIGSEGV` (`rc=-11`), and intra-module `func.call` fails on `b30.conv2d` layout determination. Consequently, arbitrary partial `slice` subgraphs cannot be linked back into a whole-model `.hbm`; only **Full-Graph Lossless Topological Partitioning** (`stage_hbo_pipeline.py partition`) produces a bit-exact multi-stage `.hbm` for single-core serial execution.
   - **v3.2.1 Scratch-CWD Relative-Path Invariant**: Because `compile_and_link_stages` `chdir`s into `/tmp/hbdk_*` scratch directories to isolate `model-codegen-info.json` and `acu_merger_*.elf` from JuiceFS/concurrent runs, `abs_out_hbm`, `abs_manifest`, `abs_ref_hbm`, and per-stage `bc_path` MUST be resolved via `os.path.abspath(...)` **before** `os.chdir(...)` — otherwise relative `--out-hbm hbm/v32_staged.hbm` resolves inside `/tmp/hbdk_lld_*/hbm/...` and crashes `hbdk-lld`.
   - **v3.2.2 Pre-Compile 0-CPU Gate & Boundary Padding Parity**:
     1. Every stage `.bc` must pass `statistics(mod)` `0-CPU hbtl` check before `hbdk4.compiler.compile()` (enforced automatically unless `--allow-cpu-ops` is passed); cutting across dynamic-index/gather heads that leave residual `hbtl` causes pathological `1s+` non-BPU stalls on board (`traffic_light` `stage_1` post-mortem).
     2. Match `--input-no-padding / --no-input-no-padding` and `--output-no-padding / --no-output-no-padding` to the reference single-graph HBM's compilation contract so inter-stage/final output buffers preserve 0-byte E0 parity.
