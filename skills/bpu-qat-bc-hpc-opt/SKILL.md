---
name: bpu-qat-bc-hpc-opt
description: 'Export-free Horizon BPU (J6P / nash-p & S6P / nash-starry-p) HpcContext, L1M/L2M on-chip residency, and single-graph compile-schedule optimizer for pre-convert QAT HBIR (.bc) files, cleanly decoupled from algebraic graph equivalence rewrites (`bpu-qat-bc-equiv-opt`). Covers: (1) per-port Reference HBM IO contract & strict baseline L2M quota lock (no L2M compile search unless explicitly requested; never editing post-convert `.bc` ops by default), (2) `enable_hpc=True` + shared warm-cache-first `cache_path` + single-point `lg=60` scheduler optimization, (3) L1M-first (8 MiB/core) quant-safe fine-grained block-level HpcContext + Pure-NHWC (`tiling=None` transpose folding vs non-splitting `tiling=[(1,1)]` layout/memory activation), (4) tri-source L1M Occupancy low-watermark spill closed-loop analyzer + per-buffer L2M `load_ratio` reuse & `4M/6M/8M/12M` marginal yield simulator (`l1m_occupancy_analyzer.py` / `l2m_reuse_simulator.py`), and (5) Leave-One-Out full-graph marginal ablation. Trigger on: "用 HpcContext 优化 qat bc", "HpcContext 寻优", "L1M occupancy 优化 lg/spill", "L2M load_ratio 复用率与边际收益率模拟", "切片寻优再整合回全图 bc", "hbir.fusion / hbdk.fusion 调优", or "减少激活 DDR spill 但保持 Bit-Exact".'
---

# bpu-qat-bc-hpc-opt（v3.4）：免 Export QAT `.bc` 片上驻留与 `HpcContext` 寻优引擎（与 `bpu-qat-bc-equiv-opt` 正交解耦）

面向地平线 J6P（`nash-p` / B30P）与 S6P（`nash-starry-p`）的 **免 PyTorch Export QAT `.bc` 片上存储布局、`HpcContext` 块级驻留与单图编译调度**工作流。

> **职责解耦与 v3.4 硬红线（源自 12 个生产模型 + `1204T1 dt_3in1_20hz_int8` 实板验证复盘）**：
> - **Pre-Convert QAT `.bc` 代数等价图变换**（全局量化感知 CSE、展开循环不变量提升、同输入 1×1 Conv / 4D-reshape Linear 合批、静态有界 `f16 ±65504 clip` 消除、`tile` 前移、`bc_patch.py`）已独立解耦至专用 Skill **`bpu-qat-bc-equiv-opt`**。两者可串联组合（先跑 `bpu-qat-bc-equiv-opt` 输出干净等价 QAT `.bc`，再送入本 Skill 叠加 `HpcContext` 与编译调度）。
> - **严禁触碰 `convert()` 后的 `.bc`**：`apply_full_recipe.py` 与 `convert_and_prepare()` 默认锁死 `--forbid-post-convert-edit`（`forbid_post_convert_bc_edit=True`），`convert()` 后仅执行官方标准端口剥离对齐（`align_io_to_reference_hbm`）与只读 `statistics()` 零 CPU 检查，绝不修改 `convert()` 后的 backend `.bc` 算子。
> - **v3.4 默认收敛与去冗余规则（端到端节省 50%–70% 墙钟编译时间）**：
>   1. **默认流程移除 `.hbo` 分段编译与 `hbdk-lld link`**：多模型（`traffic_light`、`1204T1`）实测表明全图 `.hbo` 切分引入跨段 Cut Tax（`1204T1` 2-Stage `lg=60,60` 耗时 `+2.282 ms / +5.73%` 回归且 L2M 流量暴涨 `+308.7 MiB`、多消耗 `168.5 min` 编译），收益极罕见且改变 Runtime 单入口部署形态，已从默认流程彻底移除。
>   2. **L2M 编译参数默认严格锁定 baseline，用户不指定不进行 L2M 搜索**：自动从 `--ref-hbm` 继承 `max_l2m_size`（如 `12 MiB` 或 `0 MiB`）；`--include-l2m-none`、`--include-l2m-spec-only`（`alloc_l2m_only_for_specified=True`）及 `--print-l2m-search-report` 默认全关，仅在用户显式指定时开启（避免冷缓存全图 L2M 重编白烧 `~215+ min`）。
>   3. **单点 `lg=60` + `enable_hpc=True` + 共享 `cache_path`（Warm-Cache-First）优先**：`max_layer_group_size` 默认**仅搜 `lg=60` 单一值**（`--sweep-lg 60`）；默认 `enable_hpc=True`（`1204T1` 单项即带来 `-3.150 ms / -7.16%` E0 收益）；配合 `--cache-dir` 自动启用 **Warm-Cache-First 两阶段桶预热**（每个 `(enable_hpc, balance, lg, l2m)` 缓存桶先由 1 个基线/图优化候选填热缓存，再并发跑同桶其余候选，实测单次全图编译提速 `4.9×`：`191 min -> 38 min`）。
>   4. **剪枝 6 个无效 B30 环境变量与 `COMPRESS_ENABLE=1` 崩溃项**：V4 实证 `B30_DISABLE_RESIZE_MERGE` / `B30_ENABLE_SPLIT_MATMUL` / `B30_OPT_LAYOUT` / `B30_USE_L1M_FIRST` 等 6 项在 HBDK 4.16.1 为中性（`±2 µs`），`COMPRESS_ENABLE=1` 会触发编译器崩溃，严禁盲扫。

针对 J6P 三级存储层级（**Tier-1：每核固定 `8 MiB` L1M 高速缓存优先吃满 → Tier-2：按 UCP 启动静态分配 `[12, 0, 0, 12] MiB` 严格锁定的模型 baseline L2M 配额作 Spill 兜底 → Tier-3：最终才落外部 DDR**），v3.4 提供**五维免 Export 单图联合寻优引擎**：

1. **参考 HBM 逐端口精确 IO 契约 + Baseline L2M 配额严格锁定（`--ref-hbm`）**：按端口名剥离 `Quantize/Dequantize/Cast`、保留 `float32` 输出契约、清理未引用死输入，并自动从 `ref_hbm` 提取 `region_6000` 部署 L2M 配额严格锁定 `max_l2m_size`（默认绝不触发任何 L2M 参数搜索）。
2. **单图调度黄金组合（`enable_hpc=True` + `--sweep-lg 60` + Warm-Cache-First `--cache-dir`）**：在保持 100% E0 0-Byte Bit-Exact 与单入口 `.hbm` 部署契约下，优先兑现全局 Layer Group 与自动 HPC 融合红利（`1204T1` 整网 `43.966 -> 40.817 -> 39.851 ms`，较 4.12.0 参考 HBM `40.485 ms` 净省 `-0.634 ms / -1.57%`）。
3. **L1M-First 量化安全块级 `HpcContext` + Pure-NHWC（含 V1–V3 源码实证修正）**：
   - **`tiling=None` vs `tiling=[(1, 1)]` 分工明确（V1 实证）**：`tiling=None` 时 HBDK4 会静默忽略 `MemorySpace.L1M/L2M` 与 `Layout` 差异（产出字节完全相同 HBM），但其折叠 `hbdk.transpose` 仍可带来收益（`dyn_bev` `-10.37%` BE）；只有显式绑定**非切分哨兵 `tiling=[(1, 1)]`** 时，`Ls16WxC` 与 `MemorySpace.L1M/L2M` 差异化才真正生效（且安全绕开 3×3 Halo 切分限制，不触发空间分块开销）；
   - **`MemorySpace.Auto == Ddr` 警示（V1 实证）**：`MemorySpace.Auto(-1)` 底层等价于 `Ddr`，切勿误当“自动片上选择”使用；
   - **3D Token 区域 Generic `HpcContext` 禁区（V2 实证）**与 **MLP 全图 LOO 门禁（V3 实证）**：3D token 块套 Generic `HpcContext` 会直接 `Codegen Failed`；`name="MLP"` 即使在孤立大 M 切片（`ate0`）有局部收益，在全图紧 L2M（`12 MiB`）下仍会因 `+115..+130 MiB` L2M 争用造成 `+1.51 ms` 回归，默认禁止且严守全图 LOO 实测裁决。
4. **三源联合 L1M Occupancy 闭环诊断 + 只读 L2M 逐 Buffer `load_ratio` 复用率模拟（`l1m_occupancy_analyzer.py` / `l2m_reuse_simulator.py` / `scan_and_slice_bc.py analyze-l1m|analyze-l2m`）**：
   - **L1M 四分类处方**：联合 `occ.json` + `model-codegen-info.json` + QAT/Converted `.bc` 拓扑距离，将低水位 Spill（`L1M_max < 5.5 MiB`）归类为 `SHORT_CHAIN_BREAK`、`BYPASS_OR_NO_HALO_TILING`（反算无 Halo `N_new = max(1, ceil(N_cur * L1M_max / 6.8))` 并硬拦截 `3×3` Halo）、`LONG_SKIP_TO_L2M`、`HARD_ZONE_OPERATOR_FUSION`；
   - **只读离线 L2M 复用率模拟（`analyze-l2m`，零编译成本）**：无需 `.bc`、无需重编，按 64-byte slot 重建 L2M 写生命周期并评估 `4/6/8/12 MiB` 边际带宽收益率（对照 `>= 1.0 GBps/MB` 红线提供系统级 UCP 参考，但不擅自改动单模型 baseline L2M 编译参数）。
5. **Leave-One-Out 全图边际消融与双级精度门禁**：`apply_full_recipe.py --replace-index-type --skip-regions` 快速剔除全图跨段负收益区域；E0 候选强制考核 **3-Seed（`101,202,303`）`uint8` 0-byte Bit-Exact**，E1 候选考核逐端口 `cos_sim >= 0.999` 与 `max_abs`。

### 与配套 BPU Skill 的边界

| 任务 | 使用哪个 Skill |
|---|---|
| 上板测速（4 块 J6P/S6P 板 + 动态频率）、有效带宽 / 双分母 TOPS、ACU 反汇编 1μs L1M/L2M 活区水位 + DDR 五分类 Spill、All-in-One 交互 HTML | `bpu-hwperf-analyzer` |
| **免 Export Pre-Convert QAT `.bc` 代数等价图变换（`E-CSE` 全局量化感知 CSE / 循环不变量提升、`E-REDUND` 饱和 Clip & Tile 前移、`E-FUSE` 同源投影合批、`bc_patch.py`，严禁碰 post-convert `.bc`）** | **`bpu-qat-bc-equiv-opt`** |
| **免 Export Pre-Convert QAT `.bc` 片上存储驻留与单图调度（IO 对齐 + 锁定 baseline L2M + 块级 `HpcContext` Pure-NHWC + `enable_hpc=True` / `lg=60` 暖缓存寻优 + L1M/L2M 只读活区剖析，默认严禁碰 post-convert `.bc`）** | **本 Skill（`bpu-qat-bc-hpc-opt`）** |
| 顶层单变量迭代与门禁闭环调度（统一编排 PyTorch Level A/B 或免 Export QAT `.bc` 的 `BC_EQUIV -> BC_HPC -> B` + `CORR/NOISE/HACK` 三道门） | `bpu-ako-ab` |

所有脚本与参考文档路径均相对本 Skill 目录（`~/.claude/skills/bpu-qat-bc-hpc-opt/`）。

---

## 核心工程原则（源自 12 个生产模型实板复盘）

1. **严守输入阶段与同版本同契约基线**：
   - 输入必须是 **pre-convert QAT HBIR `.bc`**（`hbir.*` + `qnt.*`），绝不把已转换的 backend `.bc` 传给 `QatBcHpcEditor`；跨版本迁移使用 `scan_and_slice_bc.py sanitize-bc`（保留 100% `#hbdk.track`）。
   - 存在官方部署参考 `.hbm` 时，**务必传入 `--ref-hbm`**，同时自动锁定逐端口 IO 契约与 baseline `max_l2m_size`（默认不搜索 L2M 参数）。
2. **按四类瓶颈体制（Regime 1–4）精准施策**：
   - **Regime 1（4D Conv 存在 DDR Spill / 多分支转置）**：先跑 `enable_hpc=True` + `--sweep-lg 60` + Warm-Cache-First 确立单图调度基线，再对 Top 1–3 个 `Elig=YES` 子图验证块级 `HpcContext`（`tiling=None` 折转置 vs `tiling=[(1,1)]` 激活 `Ls16WxC`+`L1M/L2M`），全图整合必须过 LOO 边际消融；
   - **Regime 2（4D Conv TAE 计算饱和，`Spill=0`）**：跳过无效布局包裹，主攻 `enable_hpc=True` + `--sweep-lg 60`（代数合批交由 `bpu-qat-bc-equiv-opt`）；
   - **Regime 3（4D Conv 耗时占比 `<8%`，混合流水）**：跳过切片，直接在全图运行 `--ref-hbm` + `--cache-dir` + `--ab-enable-hpc` + `--sweep-lg 60` + `--sweep-balance 2`；
   - **Regime 4（0 Eligible 4D Conv，纯 Matmul/SDPA/VAE）**：不套手动 4D `HpcContext`，执行 `--ref-hbm` + `--ab-enable-hpc` + `--sweep-lg 60`（绝不给 3D token 套 Generic `HpcContext`，也不给纯 MLP 套手写 `HpcContext`）。
3. **严防 7 大硬禁区与百层 Mega-HPC 反模式**：
   - 自动拦截：① 包裹 `hbir.warp`；② 跨边界拆断 6D `pixel_shuffle`；③ 3×3/halo 卷积强加真实空间切分 `tiling`（`num > 1`，如 `(-3, 32)` / `(1, 2)`）或 `vpuPrefetch`（注：非切分哨兵 `tiling=[(1, 1)]` 安全放行）；④ 包裹 `hbir.softmax` / 分解态 Attention SDPA；⑤ 融合出口悬空 `activation_pre_process`；⑥ 包裹无 Conv2d 的纯 Linear / SwiGLU MLP；⑦ 3D token 区域套 Generic `HpcContext`（`Codegen Failed`）。
   - 对 `>16` Conv 的模块优先采用细粒度块级切分（每块 `<=12` Conv），并在全图整合时用 `--skip-regions` 剔除边际负收益区域。
4. **共用开发机与共用开发板安全红线**：
   - 编译端：脚本内置宿主机 `loadavg` 自适应降并发，且 `--cache-dir` 自动采用 **Warm-Cache-First** 两阶段桶预热，严禁在冷缓存上同时并发多个相同配置的整网编译造成 CPU 争用与重复编译。
   - 板卡端：严禁 `RemoteBPU`；只用授权空闲板卡（跑前验 `bpu0..3/ratio == 0`），手动 SSH+SCP 至独立 `/tmp/oe_hpc_*` 并在 `finally` 中彻底清理。

---

## 5 阶段标准寻优工作流

### 阶段 1：多维机会扫描与瓶颈体制路由（`scan`）

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py scan \
  --bc /path/to/model_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --perf-json /path/to/baseline_perf.json \
  --mem-payload /path/to/baseline_mem_payload.json \
  --depth 3 \
  --out-json ./hpc_work/scan_report.json
```

阅读输出的 `Regime` 与 `Recommended Levers`：
- 若属于 **Regime 2 / 3 / 4**（或全图模型体积适中），直接跳过切片，带 `--ref-hbm` 与 `--cache-dir` 在全图运行阶段 3；
- 若属于 **Regime 1** 且全图编译耗时较长，先对 Top 1–3 个 `Elig=YES` 候选区执行阶段 2 分簇切片快速验证块级 `HpcContext`。

### 阶段 2：分簇无损切片 + 自动 0-CPU 验证（`slice`）

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py slice \
  --bc /path/to/model_qat.bc \
  --mod-prefix task_bev_encoder.bev_encoder.dynamic.1.fusion_blocks.3 \
  --cluster-idx 0 \
  --out ./hpc_work/slices/bev_fb3_qat.bc \
  --verify-convert \
  --march nash-p
```

### 阶段 3：单图多杠杆剪枝寻优（Baseline L2M 锁死 + `enable_hpc=True` + `lg=60` + Warm-Cache-First + 3-Seed 门禁）

既可用于切片 `.bc`，也可直接用于全图 `.bc`（配合 `--ref-hbm` 与 `--cache-dir`）：

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/fast_hpc_search.py \
  --bc /path/to/model_or_slice_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --out-dir ./hpc_work/search_run \
  --cache-dir ./hpc_work/compile_cache \
  --march nash-p --opt 2 --balance 100 \
  --input-no-padding --output-no-padding \
  --sweep-lg 60 \
  --compile-workers 2 --compile-jobs 16 \
  --board root@<BOARD_IP> \
  --runs 5 --seeds 101,202,303 --core 0
  # 默认行为：
  #   1) enable_hpc=True（如需 A/B 对比 False 可追加 --ab-enable-hpc）
  #   2) 不传 --max-l2m-mb 时严格继承 --ref-hbm 的 baseline L2M 配额，绝不触发 L2M 搜索
  #   3) --cache-dir 自动开启 Warm-Cache-First 分桶预热
  #   4) 仅在用户明确要求探索 L2M 编译策略时，才手动开启 --include-l2m-spec-only / --include-l2m-none
```

### 阶段 4：全图洁净回填与 Leave-One-Out 边际消融（`apply_full_recipe.py`）

编写 `full_recipe.json`（支持 `"memory": "Adaptive"`、`"block_partition": true`、按需 `"tiling": [[1, 1]]`），执行全图回填与参考契约对齐编译（默认锁定 `--forbid-post-convert-edit` 与 `--ref-hbm` baseline L2M 配额）：

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/apply_full_recipe.py apply \
  --bc /path/to/model_qat.bc \
  --recipe ./hpc_work/full_recipe.json \
  --ref-hbm /path/to/deploy_ref.hbm \
  --cache-dir ./hpc_work/compile_cache \
  --max-layer-group-size 60 \
  --out-qat ./hpc_work/model_opt_qat.bc \
  --out-conv ./hpc_work/model_opt_conv_rm.bc \
  --out-hbm ./hpc_work/model_opt.hbm \
  --out-report ./hpc_work/integration_report.json \
  --march nash-p --opt 2 --balance 100 \
  --input-no-padding --output-no-padding
  # 注：L2M 编译参数默认严格继承 --ref-hbm baseline；
  # 若多区域叠加出现跨段干扰，用 --skip-regions <region_name> 做 Leave-One-Out 边际消融剔除（暖缓存极快）。
```

### 阶段 5：严格同版本同契约整网 A/B 与只读 L1M/L2M 活区剖析（`delta` / `analyze-l1m` / `analyze-l2m`）

将同版本同契约基线 HBM 与 `model_opt.hbm` 在授权板卡上跑 **5-run `hwperf` + 3-Seed（`101,202,303`）精度验证**，并用 `apply_full_recipe.py delta`（或 `bpu-hwperf-analyzer`）核验 7 硬件单元与模块级并集耗时净收益。当已有 `occ.json` / `model-codegen-info.json` 时，运行零编译开销的只读 L1M/L2M 诊断：

```bash
# 5A. 三源联合 L1M Occupancy 低水位 Spill 诊断（严格校验 --ref-hbm 部署 L2M 配额）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py analyze-l1m \
  --bc /path/to/model_qat.bc \
  --conv-bc /path/to/model_conv.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --occ-json /path/to/occ.json \
  --codegen-json /path/to/model-codegen-info.json \
  --out-json ./hpc_work/l1m_prescription.json

# 5B. 任意模型只读离线 L2M 逐 Buffer load_ratio 复用率与 4M/6M/8M/12M 边际收益率模拟（无需 .bc、无需重编）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py analyze-l2m \
  --hbm /path/to/model.hbm \
  --hwperf-log /path/to/r2_hwperf_enc_model.bin.core_0.log \
  --perf-json /path/to/decoded_r2/model.json \
  --sim-l2m-quotas 4,6,8,12 \
  --out-json ./hpc_work/l2m_reuse_report.json
```

---

## 参考文档与脚本索引

| 路径 | 何时查阅 |
|---|---|
| `references/search_space_and_forbidden_zones.md` | 核对五大 0 收益根因、四体制（Regime 1–4）路由矩阵、V1–V4 源码实证规律（`tiling=None` vs `[(1,1)]`、`Auto==Ddr`、MLP 全图 LOO、无效环境变量剪枝）、7 大硬禁区与双级精度门禁时 |
| `references/hbir_hpc_mechanics.md` | 排查逐端口 `--ref-hbm` 对齐、`tiling=[(1,1)]` lowering 机制、Warm-Cache-First 缓存桶策略与 L1M-First 层级时 |
| `scripts/qat_bc_graph_passes.py` | 参考 HBM 契约引擎（`inspect_reference_hbm` L2M 配额提取、`align_io_to_reference_hbm`、`partition_into_l1m_blocks`）与基础图级 Pass |
| `scripts/qat_bc_hpc_editor.py` | 核心编辑器库（`QatBcHpcEditor`、Pure-NHWC 规范化、7 大禁区门禁含 3D Token 拦截与 `tiling=[(1,1)]` 非切分放行、4.9–4.16 跨版本兼容） |
| `scripts/l1m_occupancy_analyzer.py` | 三源联合 `8 MiB/core` L1M Occupancy 低水位 Spill 四分类诊断器与部署 L2M 审计器 |
| `scripts/l2m_reuse_simulator.py` | 模型无关只读 L2M 逐 Buffer `load_ratio` 生命周期重建、三阶段空置诊断与 `4M/6M/8M/12M` 边际收益率甜点模拟器 |
| `scripts/scan_and_slice_bc.py` | 阶段 1 多维机会扫描（`scan`）、三源 L1M 诊断（`analyze-l1m`）、只读 L2M 复用率模拟（`analyze-l2m`）、阶段 2 无损切片（`slice`）、保留层名迁移（`sanitize-bc`） |
| `scripts/fast_hpc_search.py` | 阶段 3 单图剪枝搜索（严格锁定 baseline L2M + `enable_hpc=True` + Warm-Cache-First 桶预热 + `tiling=[(1,1)]` L1M/L2M 区分 + 3-Seed E0/E1 验证） |
| `scripts/apply_full_recipe.py` | 阶段 4/5 全图回填、参考 HBM 契约与 baseline L2M 配额自动锁定、缓存桶隔离、Leave-One-Out 边际消融（`--skip-regions`）与模块级差值分析（`delta`） |
| `scripts/test_editor.py` | 覆盖 Pure-NHWC、4D LayerNorm、7 大禁区（含 3D Token / `tiling=[(1,1)]` vs 空间切分）、baseline L2M 锁死、Warm-Cache-First 分桶与三源 L1M/L2M 分析的回归测试套件 |
