---
name: bpu-qat-bc-equiv-opt
description: 'AKO d-layer (`BC_EQUIV`) Export-free Pre-Convert QAT HBIR (.bc) Equivalence Graph Optimizer for Horizon BPU (J6P nash-p, J6H nash-h, J6M nash-m & S6P nash-starry-p), cleanly decoupled from HpcContext / L1M / L2M scheduling (`bpu-qat-bc-hpc-opt`). For end-to-end BPU model optimization, enter via `bpu-ako-ab` (AKO unified entry, which orchestrates this skill as its d-layer); invoke directly only when the user specifically requests standalone pre-convert QAT `.bc` algebraic passes. Directly rewrites pre-convert QAT `.bc` (`hbir.*` + `qnt.*`) BEFORE `hbdk4.compiler.convert()` — never touching post-convert `.bc` — with Phase-1 E0 (0-byte Bit-Exact) passes (`E-CSE`, `E-REDUND`, `E-FUSE`, 6 BEV structural passes incl. `E-WARP-BATCH`, and MAC shaping `E-TOKEN-2D-BALANCE`/`E-CHANNEL-PAD-ALIGN`), plus opt-in Phase-2 isolated `ako/e1-opt` E1 passes (`E1-COMMUTE`, `E1-RMSNORM`, `E1-MIXED-FUSE`, `E-POSTNORM-F16`) and `--patch-py` hooks. Trigger on: "qat bc 等价变换", "bc 等价优化", "跳过 export 做图优化", "QAT bc CSE", "循环不变量提升", "同源 Linear/Conv 合批", "消除冗余 clip/transpose/tile", "E1 数学等价优化", or AKO `BC_EQUIV` iterations.'
---

# bpu-qat-bc-equiv-opt：免 Export Pre-Convert QAT `.bc` 等价图变换引擎

本 Skill 专职处理 **`convert()` 之前的 pre-convert QAT HBIR（`hbir.*` + `qnt.*`）代数等价图变换**，与负责片上存储布局和块级融合调度的 `bpu-qat-bc-hpc-opt`（`HpcContext` / `Layout` / `MemorySpace` / `.hbo link`）完全正交解耦，既可独立使用，也可作为 `bpu-ako-ab --backend qat_bc` 的 **Level A（`BC_EQUIV`）** 首选引擎被调度。

> **多芯片架构说明（J6P / J6H / J6M / S6P）**：
> - **J6H（`nash-h` / `b30h` / `B30PA` 3 核）**：单核微架构与 J6P 100% 同源（`4 TAE/core`、`2 VPU × 2 EE/core`、完整 `FP24/FP16-VAE` 路径、`8 MiB` L1M、`24 MiB` L2M、B30 `4H×16W×8C×32K` MAC tile），仅核数为 3（`num_cores=3`）。`resolve_b30_mac_topology("nash-h")` 返回 `chip_key="j6h", num_cores=3, has_fp24_vae=True`，E0/E1 全部 pass 无额外硬件限制。
> - **J6M（`nash-m` / `b30g2` / `B30GA` 1 核）**：与 J6P/J6H/S6P 共享 B30 `4H×16W×8C×32K` MAC tile 几何，因此默认 E0 等价改写（`E-CSE` / `E-REDUND` / `E-FUSE` / MAC 塑形）完全兼容。
> - J6M 硬件差异：`3 TAE/core`、`2 VPU × 1 EE/core`、`6 MiB` L1M、无物理 L2M，且缺乏 `FP24/FP16-VAE` 硬件路径。
> - 使用 `equiv_passes_mac_shaping.resolve_b30_mac_topology("nash-m")` 获取芯片拓扑；在 J6M 上开启 opt-in E1 分支 `E1-RMSNORM` / `E1-MIXED-FUSE` 时，`get_march_fusion_warnings()` 会提示务必完成 3-Seed `min_cos >= 0.999` 与同板实测验收。

## 硬性架构边界（必须遵守）

1. **严禁触碰 `convert()` 后的 `.bc`**：本 Skill 的输入与输出 **100% 限定为 pre-convert QAT HBIR `.bc`**；若传入 `convert()` 后的 backend `.bc`（含 `hbdk.*` / `b25.*` / `b30*` / `hbtl.*`），`assert_pre_convert_qat_bc()` 立即拒绝报错。
2. **与 `HpcContext` 完全解耦**：本 Skill 不注入任何 `HpcContext`、`HpcInfo`、`Layout` 或 `MemorySpace` 标记；输出的干净 QAT `.bc` 可直接送入 `convert() -> compile()`，也可继续送入 `bpu-qat-bc-hpc-opt` 叠加片上驻留优化。
3. **高优 E0 默认先行 + 后置独立 E1 分支分级管理**：默认启用的 `E-CSE`、`E-REDUND`、`E-FUSE` 均严格保持硬件定点与 `f16` 逐字节零差异（`0-byte Bit-Exact E0`）；改变浮点/定点结合次序的 E1 数学等价家族（`E1-COMMUTE` `Resize2d <-> 1x1 Conv`、`E1-RMSNORM` 分解态 `x*rsqrt(mean(x^2)+eps) -> hbir.rms_norm`、`E1-MIXED-FUSE` 跨 `out_fq` 兄弟合批）默认全关，仅在 AKO 主干 E0 封板后的**独立 `ako/e1-opt` 验证分支**中按单变量显式开启（`--allow-e1-commute` / `--allow-e1-rmsnorm` / `--allow-e1-mixed-out-fq`）。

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
| `scripts/run_qat_bc_equiv.py` | 独立 CLI（`scan` 只读机会扫描 + `apply` 等价改写 + 模块前缀 allow/deny 过滤 + IO 契约守卫 + 只读 SDPA 预检） |
| `scripts/equiv_passes_cse_redund.py` | `E-CSE` 全局量化感知 CSE + `E-REDUND` 静态区间有界 Clip 消除 / `concat` 常量折叠 / `tile` 前移 |
| `scripts/equiv_passes_bev_patterns.py` | AKO v3.5 纯结构内置 Pass（零硬编码 `Mod` 名）：6 个 E0 Pass（`E-HOMOG-1D` / `E-SAT-CLIP` / `E-LN-PRE-TR` / `E-CAT-FLATTEN` / `E-ZERO-KEEPALIVE` / **`E-WARP-BATCH` 同源多帧 `hbir.warp` 合批**）+ opt-in `E-POSTNORM-F16` |
| `scripts/equiv_passes_fusion.py` | `E-FUSE` 4D 权重穿透同源 `1x1 Conv`/`Linear` 静态权重合批与贪心分块 + 后置 E1 家族（`E1-COMMUTE` / `E1-RMSNORM` / `E1-MIXED-FUSE`，支持 `allow_mod_prefixes`/`deny_mod_prefixes`） |
| `scripts/e1_sensitivity_probe.py` | AKO v3.4 编译前 3-Seed CPU HBIR E1 分支敏感度预筛探针（`PASS_HIGH_CONF`/`BORDERLINE`/`PRUNE_EARLY` + `--isolate-by-prefix` 自动剔除有毒分支并输出 `e1_safe_equiv_spec.json`） |
| `references/equiv-catalog.md` | E0 + 后置 E1 Pass 家族的数学等价不变量、`bc_patch.py` 编写规范与禁区守卫 |
| `tests/test_qat_bc_equiv.py` | 单元测试（覆盖静态区间证明、1D 可分离单应性验证、E1 分支隔离算法、post-convert `.bc` 拒绝守卫与 CLI 参数契约） |
