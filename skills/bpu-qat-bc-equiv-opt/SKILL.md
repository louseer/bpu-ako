---
name: bpu-qat-bc-equiv-opt
description: Export-free Pre-Convert QAT HBIR (.bc) Equivalence Graph Optimizer for Horizon BPU (J6P nash-p & S6P nash-starry-p), cleanly decoupled from HpcContext / L1M / L2M scheduling (`bpu-qat-bc-hpc-opt`). Directly rewrites pre-convert QAT `.bc` (`hbir.*` + `qnt.*`) BEFORE `hbdk4.compiler.convert()` — never touching post-convert `.bc` — to execute E0 (0-byte Bit-Exact) equivalence transformations that exceed PyTorch-source rewrites: (1) Pass E-CSE (iterative quant-aware Global CSE & unrolled cross-step loop-invariant hoisting across Diffusion steps / repeated Attention Masks / SiLU LUTs / pos_emb adds), (2) Pass E-REDUND (inverse transpose, duplicate FakeQuant, identity reshape/cast, static-interval-proven f16 ±65504 clip removal, `concat(const, dyn)` compile-time folding, and elementwise-before-`hbir.tile` dimension reduction), (3) Pass E-FUSE (4D-reshape-aware sibling 1x1 Conv & Linear horizontal fusion synthesizing static per-channel `const_fake_quant(axis=0)` weights with greedy channel chunking & Flash-SDPA preservation), (4) optional Pass E-COMMUTE (`--allow-e1` Resize2d <-> 1x1 Conv), plus model-specific `bc_patch.py` hooks. Trigger on: "qat bc 等价变换", "bc 等价优化", "跳过 export 做图优化", "QAT bc CSE", "循环不变量提升", "同源 Linear/Conv 合批", "消除冗余 clip/transpose/tile", or AKO `BC_EQUIV` iterations.
---

# bpu-qat-bc-equiv-opt：免 Export Pre-Convert QAT `.bc` 等价图变换引擎

本 Skill 专职处理 **`convert()` 之前的 pre-convert QAT HBIR（`hbir.*` + `qnt.*`）代数等价图变换**，与负责片上存储布局和块级融合调度的 `bpu-qat-bc-hpc-opt`（`HpcContext` / `Layout` / `MemorySpace` / `.hbo link`）完全正交解耦，既可独立使用，也可作为 `bpu-ako-ab --backend qat_bc` 的 **Level A（`BC_EQUIV`）** 首选引擎被调度。

## 硬性架构边界（必须遵守）

1. **严禁触碰 `convert()` 后的 `.bc`**：本 Skill 的输入与输出 **100% 限定为 pre-convert QAT HBIR `.bc`**；若传入 `convert()` 后的 backend `.bc`（含 `hbdk.*` / `b25.*` / `b30*` / `hbtl.*`），`assert_pre_convert_qat_bc()` 立即拒绝报错。
2. **与 `HpcContext` 完全解耦**：本 Skill 不注入任何 `HpcContext`、`HpcInfo`、`Layout` 或 `MemorySpace` 标记；输出的干净 QAT `.bc` 可直接送入 `convert() -> compile()`，也可继续送入 `bpu-qat-bc-hpc-opt` 叠加片上驻留优化。
3. **默认 100% E0（`0-byte Bit-Exact`）**：默认启用的 `E-CSE`、`E-REDUND`、`E-FUSE` 均严格保持硬件定点与 `f16` 逐字节零差异；可能改变定点舍入次序的 `E-COMMUTE`（`Resize2d <-> 1x1 Conv`）必须显式传 `--allow-e1`。

## 为什么在 Pre-Convert QAT `.bc` 上能做比 PyTorch 源码更多的免 Export 等价变换？

1. **展开后的全局平坦 SSA 视图**：PyTorch 中的多步循环（如 Diffusion `for step in range(2)`）和 `nn.ModuleList` 独立封装在 QAT `.bc` 中已完全展开，跨去噪步的循环不变量（如 Cross-Attention `c_add`、`to_k_c`、`kc_norm`、`to_v_c`）和跨 16 个 Block 重复构造的 `1.09 MB` Attention Mask / `SiLU(t)` LUT 在静态 SSA 图中一目了然。
2. **明文可见的 FakeQuant 参数**：每个权重与激活的 `qnt.const_fake_quant(min, max, bits, axis, narrowRange)` 均为静态属性，可精确验证同源分支是否满足 **0-byte E0** 横向合批条件（穿透 `hbir.constant [Out,In,1,1] -> qnt.const_fake_quant(axis=0) -> hbir.reshape [Out,In] -> hbir.linear` 合成单一静态量化权重）。
3. **直接消除导出器注入的隐式算子**：`horizon_plugin_pytorch` 在导出阶段自动注入的 `f16 clip(-65504, +65504)`、标量运算在 `hbir.tile` 之后放大百倍执行等隐式开销，在 PyTorch 源码层不可见，但在 pre-convert QAT `.bc` 层可经静态区间证明与代数交换律无损消除。

## 快速命令

### 1. 只读扫描等价变换机会（含 CSE 解锁后的合批分组预测）

```bash
S=~/.claude/skills/bpu-qat-bc-equiv-opt/scripts/run_qat_bc_equiv.py
python3 "$S" scan --bc /path/to/model_qat.bc --out-json equiv_scan.json
```

### 2. 执行单变量或组合等价变换（输出仍是纯正 pre-convert QAT `.bc`）

```bash
S=~/.claude/skills/bpu-qat-bc-equiv-opt/scripts/run_qat_bc_equiv.py

# 仅执行 E-REDUND + E-CSE + SDPA 不降级预检
python3 "$S" apply \
  --bc /path/to/model_qat.bc \
  --out-bc /path/to/model_equiv_qat.bc \
  --enable-redund --enable-cse --replace-index-type \
  --verify-convert-preflight --march nash-p \
  --out-report equiv_report.json

# 叠加 E-FUSE（同输入 1x1 Conv & 4D-reshape Linear 静态合批）或模型专属 bc_patch.py
python3 "$S" apply \
  --bc /path/to/model_qat.bc \
  --out-bc /path/to/model_equiv_fused_qat.bc \
  --spec equiv_spec.json \
  --patch-py solution/bc_patch.py \
  --verify-convert-preflight --march nash-p \
  --out-report equiv_report.json
```

## 目录与模块说明

| 文件 | 作用 |
|---|---|
| `scripts/run_qat_bc_equiv.py` | 独立 CLI（`scan` 只读机会扫描 + `apply` 等价改写 + IO 契约守卫 + 只读 SDPA 预检） |
| `scripts/equiv_passes_cse_redund.py` | `E-CSE` 全局量化感知 CSE + `E-REDUND` 静态区间有界 Clip 消除 / `concat` 常量折叠 / `tile` 前移 |
| `scripts/equiv_passes_fusion.py` | `E-FUSE` 4D 权重穿透同源 `1x1 Conv`/`Linear` 静态权重合批与贪心分块 + `E-COMMUTE`（E1） |
| `references/equiv-catalog.md` | 四大 Pass 家族的数学等价不变量、`bc_patch.py` 编写规范与禁区守卫 |
| `tests/test_qat_bc_equiv.py` | 单元测试（覆盖静态区间证明、分块切分、post-convert `.bc` 拒绝守卫与 CLI 参数契约） |
