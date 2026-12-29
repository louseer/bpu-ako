---
name: bpu-qat-bc-hpc-opt
description: 'Export-free Horizon BPU (J6P / nash-p, J6H / nash-h, J6M / nash-m & S6P / nash-starry-p) HpcContext, L1M/L2M on-chip residency, and single-graph compile-schedule optimizer for pre-convert QAT HBIR (.bc) files, cleanly decoupled from algebraic graph equivalence rewrites (`bpu-qat-bc-equiv-opt`). Covers: (1) per-port Reference HBM IO contract, debug parity & strict baseline L2M quota lock (no L2M compile search unless explicitly requested; never editing post-convert `.bc` ops by default; J6H shares B30PA 8 MiB/core L1M + 24 MiB L2M on 3 cores with `b30h` flat cache detection and 3-core UCP L2M layout `(12,0,12) MiB`; J6M forces `max_l2m_size=0`, `DEV_ENABLE_L2M_WEIGHT=0`, and `MemorySpace.L1M`), (2) `enable_hpc=True` + Warm-Cache-First `cache_path` + single-point `lg=60` + `--baseline-hbm` reuse scheduler optimization, (3) L1M-first (8 MiB/core J6P/J6H/S6P, 6 MiB/core J6M) quant-safe fine-grained block-level HpcContext + Pure-NHWC (`tiling=None` transpose folding vs non-splitting `tiling=[(1,1)]` / `tiling_by_idx` layout/memory activation; `MemorySpace.Auto` warning; 7 Forbidden Zones incl. 3D-token Generic guard), (4) tri-source chip-aware L1M Occupancy low-watermark spill closed-loop analyzer (`LONG_SKIP_DDR_NO_L2M` on J6M) + read-only L2M `load_ratio` reuse & `4M/6M/8M/12M` marginal yield simulator, and (5) automated warm-cache Leave-One-Out full-graph ablation (`loo-ablate`) + `debug=False`-safe 7-unit `delta`. Trigger on: "用 HpcContext 优化 qat bc", "HpcContext 寻优", "L1M occupancy 优化 lg/spill", "L2M load_ratio 复用率与边际收益率模拟", "切片寻优再整合回全图 bc", "hbir.fusion / hbdk.fusion 调优", or "减少激活 DDR spill 但保持 Bit-Exact".'
---

# bpu-qat-bc-hpc-opt（v3.6）：免 Export QAT `.bc` 片上驻留与 `HpcContext` 寻优引擎（与 `bpu-qat-bc-equiv-opt` 正交解耦）

面向地平线 J6P（`nash-p` / B30PA 4 核）、J6H（`nash-h` / `b30h` / B30PA 3 核）、J6M（`nash-m` / `b30g2` / B30GA 1 核）与 S6P（`nash-starry-p` / 4 核）的 **免 PyTorch Export QAT `.bc` 片上存储布局、`HpcContext` 块级驻留与单图编译调度**工作流。

> **J6H（`nash-h` / `b30h` / `B30PA` 3 核）与 J6M（`nash-m` / `b30g2` / `B30GA` 1 核）硬件适配约束**：
> - **J6H**：3 核 BPU（`num_cores=3`，由 J6P 随机屏蔽 1 个物理核形成）、与 J6P 完全同源的每核 **`8 MiB` L1M**（编译器上限 `7.2 MiB`、低水位 `5.5 MiB`、目标填充 `6.8 MiB`）与整芯片 **`24 MiB` L2M**（UCP 3 核启动布局 `(12.0, 0.0, 12.0) MiB`，默认部署配额 `12 MiB`）；`apply_full_recipe.py` 平坦缓存目录自动识别 `b30h/`；`l1m_occupancy_analyzer.py` / `scan_and_slice_bc.py analyze-l1m --chip j6h` 自动解析 `chip_key=j6h` 与 3 核参数；三块 J6H 板卡远端工作目录均经 `resolve_board_config()` 路由至 `/map/oe-skill-test/oe_hpc_*`。
> - **J6M**：单核 BPU（`core_num=1`）、**`6 MiB` L1M**（编译器上限 `5.40 MiB`、低水位阈值 `4.1 MiB`、目标填充 `5.1 MiB`）、**无物理 L2M（`0 MiB`）**。
> - `apply_full_recipe.py` / `fast_hpc_search.py` 在 J6M（`nash-m` / `nash_m` / `b30g2` / `b30ga`）上自动强制 `max_l2m_mb=0.0`、`DEV_ENABLE_L2M_WEIGHT=0` 与 `MemorySpace.L1M`（禁止设置 `max_l2m_size > 0` 或 `None`）；平坦缓存子目录自动识别 `b30h` / `b30g2` / `b30gua`。
> - `l1m_occupancy_analyzer.py` 自动根据 `--chip j6m` 或 `occ.json` 中 `l1m_cap_mb == 6.0` 切换为 J6M 阈值（`6.0 / 5.4 / 4.1 / 5.1 / 0.0`），并将长跨度 skip 分类为 **`LONG_SKIP_DDR_NO_L2M`**（保留在 DDR 或压缩通道/精度，绝不建议 L2M 兜底）。
> - 上板测速远端目录通过 `chip_specs.resolve_board_config()` 动态解析（J6H / J6M 板为 `/map/oe-skill-test/oe_hpc_*`，`.101` 为 `/userdata/oe-skill-test/oe_hpc_*`，其余回退 `/tmp/oe_hpc_*`）。

> **职责解耦与 v3.6 硬红线（源自 12 个生产模型 + HBDK 4.16.1 源码 Gap 1–7 审计 + `1204T1 dt_3in1_20hz_int8` 实板验证复盘）**：
> - **与 `bpu-qat-bc-equiv-opt` 严格正交解耦**：Pre-Convert QAT `.bc` 代数等价图变换（Phase-1 主干 E0 `E-CSE` / `E-REDUND` / `E-FUSE` + Phase-2 独立 `ako/e1-opt` 分支 `E1-COMMUTE` / `E1-RMSNORM` / `E1-MIXED-FUSE` + `bc_patch.py`）全部由 **`bpu-qat-bc-equiv-opt`** 执行。本 Skill 中 `fast_hpc_search.py` 与 `apply_full_recipe.py` 的遗留 `--enable-graph-passes` / `--allow-e1` 默认全部为 **`False`**，绝不静默混入代数改写污染单变量归因。
> - **严禁触碰 `convert()` 后的 `.bc`**：`apply_full_recipe.py`、`scan_and_slice_bc.py slice --verify-convert` 与 `convert_and_prepare()` 默认全线锁死 `--forbid-post-convert-edit`（`True`），`convert()` 后仅执行官方标准端口剥离对齐（`align_io_to_reference_hbm`）与只读 `statistics()` 零 CPU 检查。
> - **v3.5/v3.6 默认收敛、去冗余与源码级 5 项增强（端到端节省 50%–70% 墙钟编译时间）**：
>   1. **彻底移除 `.hbo` 分段编译与 `hbdk-lld link`**：多模型（`traffic_light`、`1204T1`）实测全图 `.hbo` 切分引入跨段 Cut Tax（`1204T1` 2-Stage `lg=60,60` 回归 `+2.282 ms / +5.73%`、L2M 流量暴涨 `+308.7 MiB`、多消耗 `168.5 min` 编译）且破坏单入口部署形态，已移除。
>   2. **L2M 编译参数默认严格锁定 baseline，用户不指定不进行 L2M 搜索**：自动从 `--ref-hbm` 继承 `max_l2m_size`（如 `12 MiB` 或 `0 MiB`）及 `debug` 段形态（可由 `--debug / --no-debug` 显式覆盖）；`--include-l2m-none`、`--include-l2m-spec-only`（`alloc_l2m_only_for_specified=True`）及 `--print-l2m-search-report` 默认全关。
>   3. **单点 `lg=60` + `enable_hpc=True` + Warm-Cache-First + `--baseline-hbm` 复用**：`max_layer_group_size` 默认**仅搜 `lg=60` 单一值**（`--sweep-lg 60`），开启 `--sweep-lg 60` 时手动 `HpcContext` 自动挂载到 `lg=60` 暖缓存桶（不再在默认 `lg` 桶重复冷编一套，除非显式 `--keep-default-lg-hpc`）；手头已有同版本基线 HBM 时可直接传 `--baseline-hbm` 跳过 `00_base` 重编；配合 `--cache-dir` 自动启用 **Warm-Cache-First 两阶段分桶预热**（实测单次全图编译提速 `4.9×`：`191 min -> 38 min`）。
>   4. **剪枝 6 个无效 B30 环境变量与 `COMPRESS_ENABLE=1` 崩溃项**：V4 实证 `B30_DISABLE_RESIZE_MERGE` / `B30_ENABLE_SPLIT_MATMUL` / `B30_OPT_LAYOUT` / `B30_USE_L1M_FIRST` 等 6 项在 HBDK 4.16.1 为中性（`±2 µs`），`COMPRESS_ENABLE=1` 触发编译器崩溃，严禁盲扫。
>   5. **v3.6 源码级 5 项闭环升级**：
>      - **全 10 种 Layout + `in_layout=LsAny` + 多输出全字段透传**：动态加载全部 10 种 `Layout` 枚举，`tiling=[(1,1)]` 候选默认以 `in_layout="LsAny"` 继承上游原生布局消除入口 `trans_layout`；打通 `tiling_output_idx`/`tiling_by_idx`/`memory_by_idx`/`in_layouts_by_idx`/`out_layouts_by_idx` 与非 4D 显式 tiling；
>      - **编译器 Remark 可观测性（OS fd 级零开销捕获）**：捕获 C++ `llvm::errs()` 输出的 Flash-Attn / SDPA / GQA / QKV / MLP / MoE 识别计数及 `Codegen Failed` / `Perf Regression` / `GdnGeneric Unfold` 退化原因，自动输出 `auto_hpc_delta` 并在注意力融合降级时告警；
>      - **Law 7 跨模块并行屏障风险预判（`BARRIER_RISK_OVERLAP`）**：`scan` 基于 `--perf-json` 计算各候选模块与外部模块的时间重叠率 `overlap_ratio` 与异构 `TAE↔VPU` 重叠率 `hetero_overlap_ratio`，对高重叠模块（`>30%`）自动标记 `BARRIER_RISK_OVERLAP` 并降权；
>      - **`fusion_type` 与 `loc_info` 解耦**：`HpcRegionSpec` 独立暴露 `fusion_type`（`Generic` / `MLP` / `QKV_PROJECTION` / `GDN_GENERIC`）与 HBDK 4.16+ `gdn_presplit`/`gdn_merge`，`loc_info` 专供可读标签、`name` 专供编译器 `FusionType` 路由；
>      - **L1M 处方闭环与显式 Opt-in 旋钮**：`fast_hpc_search.py` 支持 `--l1m-prescription <json>` 直连 `analyze-l1m` 处方自动生成目标候选，同时提供默认关闭的 `--enable-merge-layer`（独立缓存桶）与 `--max-time-per-fc`。

针对 J6P 三级存储层级（**Tier-1：每核固定 `8 MiB` L1M 高速缓存优先吃满 → Tier-2：按 UCP 启动静态分配 `[12, 0, 0, 12] MiB` 严格锁定的模型 baseline L2M 配额作 Spill 兜底 → Tier-3：最终才落外部 DDR**），v3.5 提供**五维免 Export 单图联合寻优引擎**：

1. **参考 HBM 逐端口精确 IO 契约 + Baseline L2M & Debug 形态自动锁定（`--ref-hbm`）**：按端口名剥离 `Quantize/Dequantize/Cast`、保留 `float32` 输出契约、清理未引用死输入，并自动从 `ref_hbm` 提取 `region_6000` 部署 L2M 配额与 `.horizon.debug_info` 存在性，默认绝不触发任何 L2M 参数搜索。
2. **单图调度黄金组合（`enable_hpc=True` + `--sweep-lg 60` + Warm-Cache-First `--cache-dir` + `--baseline-hbm`）**：在保持 100% E0 0-Byte Bit-Exact 与单入口 `.hbm` 部署契约下，优先兑现全局 Layer Group 与自动 HPC 融合红利（`1204T1` 整网 `43.966 -> 40.817 -> 39.851 ms`，较 4.12.0 参考 HBM `40.485 ms` 净省 `-0.634 ms / -1.57%`）。
3. **L1M-First 量化安全块级 `HpcContext` + Pure-NHWC（含 V1–V3 源码实证修正）**：
   - **`tiling=None` vs `tiling=[(1, 1)]` / `tiling_by_idx` 分工明确（V1 实证）**：`tiling=None` 时 HBDK4 静默忽略 `MemorySpace.L1M/L2M` 与 `Layout` 差异（产出字节完全相同 HBM），但其折叠 `hbdk.transpose` 仍可带来收益（`dyn_bev` `-10.37%` BE）；只有显式绑定**非切分哨兵 `tiling=[(1, 1)]`**（多输出区域支持 `tiling_by_idx` 逐输出绑定）时，`Ls16WxC` 与 `MemorySpace.L1M/L2M` 差异化才真正生效且安全绕开 3×3 Halo 切分限制；
   - **`MemorySpace.Auto == Ddr` 自动告警（V1 实证）**：`MemorySpace.Auto(-1)` 底层等价于 `Ddr`，`wrap_region()` 绑定 `Auto` 时将发出明确 `UserWarning`；
   - **7 大硬禁区自动门禁**：除原有 6 大禁区外，新增 **3D Token 区域 Generic `HpcContext` 自动拦截**（规避 V2 `Codegen Failed`）与 **MLP 全图 L2M 争用警示**（V3 实证：即使在孤立大 M 切片有效，全图紧 L2M 下 8×MLP 会因 `+115..+130 MiB` L2M 争用回归 `+1.51 ms`）。
4. **三源联合 L1M Occupancy 闭环诊断 + 只读 L2M 逐 Buffer `load_ratio` 复用率模拟（`l1m_occupancy_analyzer.py` / `l2m_reuse_simulator.py` / `scan_and_slice_bc.py analyze-l1m|analyze-l2m`）**：零编译开销诊断 `L1M_max < 5.5 MiB` 四分类处方与 `4/6/8/12 MiB` L2M 边际带宽收益率。
5. **暖缓存自动化 Leave-One-Out 消融（`loo-ablate`）+ `debug=False` 友好 7 单元 `delta`**：
   - `apply_full_recipe.py loo-ablate` 在同一 `lg=60` 暖缓存桶上一键生成 `all_regions` + 逐个 `drop_<region>` + `drop_all_regions` 变体并做 SHA-256 去重，输出 `loo_manifest.json`；
   - `apply_full_recipe.py delta` 在遇到 `debug=False` HBM（解码 JSON `details` 为空）时，自动回退解析 `--base-hwperf-log` / `--cand-hwperf-log`（或同目录 `*.log`）恢复精确 7 硬件单元并集耗时，彻底消除 `0.00 us` 误报。

### 与配套 BPU Skill 的边界

| 任务 | 使用哪个 Skill |
|---|---|
| 上板测速（15 块 J6P/J6H/J6M/S6P 板 + 动态频率）、有效带宽 / 双分母 TOPS、ACU 反汇编 1μs L1M/L2M 活区水位 + DDR 五分类 Spill、All-in-One 交互 HTML | `bpu-hwperf-analyzer` |
| **免 Export Pre-Convert QAT `.bc` 代数等价图变换（Phase-1 主干 E0 `E-CSE`/`E-REDUND`/`E-FUSE` + Phase-2 独立 `ako/e1-opt` 分支 `E1-COMMUTE`/`E1-RMSNORM`/`E1-MIXED-FUSE` + `bc_patch.py`，严禁碰 post-convert `.bc`）** | **`bpu-qat-bc-equiv-opt`** |
| **免 Export Pre-Convert QAT `.bc` 片上存储驻留与单图调度（IO/Debug 对齐 + 锁定 baseline L2M + 块级 `HpcContext` Pure-NHWC + `enable_hpc=True` / `lg=60` 暖缓存寻优 + `loo-ablate` + L1M/L2M 只读活区剖析，默认严禁碰 post-convert `.bc`）** | **本 Skill（`bpu-qat-bc-hpc-opt`）** |
| 顶层 E0 优先 → 独立 `ako/e1-opt` 分支单变量迭代与门禁闭环调度（`CORR/NOISE/HACK`） | `bpu-ako-ab` |

所有脚本与参考文档路径均相对本 Skill 目录（`~/.claude/skills/bpu-qat-bc-hpc-opt/`）。

---

## 核心工程原则（源自 12 个生产模型实板复盘）

1. **严守输入阶段与同版本同契约基线**：
   - 输入必须是 **pre-convert QAT HBIR `.bc`**（`hbir.*` + `qnt.*`），绝不把已转换的 backend `.bc` 传给 `QatBcHpcEditor`；跨版本迁移使用 `scan_and_slice_bc.py sanitize-bc`（保留 100% `#hbdk.track`）。
   - 存在官方部署参考 `.hbm` 时，**务必传入 `--ref-hbm`**，同时自动锁定逐端口 IO 契约、baseline `max_l2m_size` 与 `debug` 段形态（默认不搜索 L2M 参数）。
2. **按四类瓶颈体制（Regime 1–4）精准施策**：
   - **Regime 1（4D Conv 存在 DDR Spill / 多分支转置）**：先由 `bpu-qat-bc-equiv-opt` 完成 E0 代数等价清理，再用 `enable_hpc=True` + `--sweep-lg 60` + Warm-Cache-First 确立单图调度基线，对 Top 1–3 个 `Elig=YES` 子图验证块级 `HpcContext`（`tiling=None` 折转置 vs `tiling=[(1,1)]` 激活 `Ls16WxC`+`L1M/L2M`），全图整合必须走 `loo-ablate` 边际裁决；
   - **Regime 2（4D Conv TAE 计算饱和，`Spill=0`）**：跳过无效布局包裹，代数合批交 `bpu-qat-bc-equiv-opt`，本 Skill 主攻 `enable_hpc=True` + `--sweep-lg 60`；
   - **Regime 3（4D Conv 耗时占比 `<8%`，混合流水）**：跳过切片，直接在全图运行 `--ref-hbm` + `--cache-dir` + `--sweep-lg 60`（必要时加 `--baseline-hbm` / `--sweep-balance 2`）；
   - **Regime 4（0 Eligible 4D Conv，纯 Matmul/SDPA/VAE）**：不套手动 4D `HpcContext`（绝不给 3D token 套 Generic `HpcContext`，也不给纯 MLP 套手写 `HpcContext`），直接执行 `--ref-hbm` + `enable_hpc=True` + `--sweep-lg 60`。
3. **严防 7 大硬禁区与百层 Mega-HPC 反模式**：
   - 自动拦截：① 包裹 `hbir.warp`；② 跨边界拆断 6D `pixel_shuffle`；③ 3×3/halo 卷积强加真实空间切分 `tiling`（`num > 1`，如 `(-3, 32)` / `(1, 2)`）或 `vpuPrefetch`（非切分哨兵 `tiling=[(1, 1)]` 安全放行）；④ 包裹 `hbir.softmax` / 分解态 Attention SDPA；⑤ 融合出口悬空 `activation_pre_process`；⑥ 包裹无 Conv2d 的纯 Linear / SwiGLU MLP；⑦ 3D token 区域套 Generic `HpcContext`（`Codegen Failed`）。
   - 对 `>16` Conv 的模块优先采用细粒度块级切分（每块 `<=12` Conv），并在全图整合时用 `loo-ablate` / `--skip-regions` 剔除边际负收益区域。
   - **含 `hbir.warp` 父模块的邻域纯卷积子模块下钻（`warp_adjacent_pure_conv_subregions`）+ 33-env IO-Aligned 切片先验**：当父前缀（如 `temporal_fusion.{dynamic,god,road_structure}`）含 `hbir.warp`（`CONTAINS_WARP_HOIST_REQUIRED`）时，`scan_and_slice_bc.py scan` 自动下钻识别无禁区纯卷积子模块（如 `*.extra_encoder`，推荐 `L1M`）；切片验证务必继承全图完整 `explicit_env` 与 `--ref-hbm` 端口对齐以防符号翻转，且多个邻域子区回填全图后**必须经 `apply_full_recipe.py loo-ablate` 实测剔除跨层组争用回吐项**（如 `dt_3in1` 中 `dyn.extra_encoder` 保留 `-39.5 MB`，而 `god.extra_encoder` 因全图回吐 `+55 us` 由 LOO 剔除）。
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
- 若存在 `UPSTREAM_EQUIV_OPT_*` 提示，优先先运行 `bpu-qat-bc-equiv-opt` 输出干净 E0 等价 QAT `.bc`；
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
  # 默认严禁 post-convert 修改（--forbid-post-convert-edit）；若切片含 si64 索引可追加 --replace-index-type
```

### 阶段 3：单图多杠杆剪枝寻优（Baseline L2M 锁死 + `enable_hpc=True` + `lg=60` + Warm-Cache-First + `--baseline-hbm` 复用）

既可用于切片 `.bc`，也可直接用于全图 `.bc`（配合 `--ref-hbm` 与 `--cache-dir`）：

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/fast_hpc_search.py \
  --bc /path/to/model_or_slice_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --baseline-hbm /path/to/existing_same_ver_base.hbm \
  --out-dir ./hpc_work/search_run \
  --cache-dir ./hpc_work/compile_cache \
  --march nash-p --opt 2 --balance 100 \
  --input-no-padding --output-no-padding \
  --sweep-lg 60 \
  --compile-workers 2 --compile-jobs 16 \
  --board root@<BOARD_IP> \
  --runs 5 --seeds 101,202,303 --core 0
  # v3.5 默认行为：
  #   1) --enable-graph-passes 默认 False（代数等价改写已彻底交由 bpu-qat-bc-equiv-opt）
  #   2) 传 --baseline-hbm 时直接复用已有基线 HBM，跳过 00_base 冷编
  #   3) --sweep-lg 60 时手动 HpcContext 自动挂载到 lg=60 暖缓存桶（不再多编默认 lg 桶）
  #   4) 自动继承 --ref-hbm 的 baseline L2M 配额与 debug 形态，绝不触发 L2M 搜索
  #   5) 仅在用户明确要求探索 L2M 编译策略时，才手动开启 --include-l2m-spec-only / --include-l2m-none
```

### 阶段 4：全图洁净回填与暖缓存自动化 Leave-One-Out 消融（`apply` / `loo-ablate`）

编写 `full_recipe.json`（支持 `"memory": "Adaptive"`、`"block_partition": true`、按需 `"tiling": [[1, 1]]` 或逐输出 `"tiling_by_idx": {"0": [[1, 1]]}`），执行全图回填或一键暖缓存 LOO 消融：

```bash
# 4A. 单次全图回填与参考契约对齐编译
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

# 4B. 多区域整合出现跨段干扰时，一键暖缓存 Leave-One-Out 自动化消融（含 SHA-256 去重）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/apply_full_recipe.py loo-ablate \
  --bc /path/to/model_qat.bc \
  --recipe ./hpc_work/full_recipe.json \
  --ref-hbm /path/to/deploy_ref.hbm \
  --cache-dir ./hpc_work/compile_cache \
  --max-layer-group-size 60 \
  --out-dir ./hpc_work/loo_runs \
  --march nash-p --opt 2 --balance 100 \
  --input-no-padding --output-no-padding
```

### 阶段 5：严格同版本同契约整网 A/B、7 单元 `delta`（支持 `debug=False`）与只读 L1M/L2M 活区剖析

将同版本同契约基线 HBM 与 `model_opt.hbm` 在授权板卡上跑 **5-run `hwperf` + 3-Seed（`101,202,303`）精度验证**，并用 `apply_full_recipe.py delta`（或 `bpu-hwperf-analyzer`）核验 7 硬件单元与模块级并集耗时净收益：

```bash
# 5A. 7 硬件单元 + 模块级 Delta（debug=False 参考 HBM 自动回退解析 raw hwperf log）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/apply_full_recipe.py delta \
  --base-perf /path/to/base_decoded/model.json \
  --cand-perf /path/to/cand_decoded/model.json \
  --base-hwperf-log /path/to/base_decoded/hwperf.core_0.log \
  --cand-hwperf-log /path/to/cand_decoded/hwperf.core_0.log \
  --out-json ./hpc_work/perf_delta.json

# 5B. 三源联合 L1M Occupancy 低水位 Spill 诊断（严格校验 --ref-hbm 部署 L2M 配额）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py analyze-l1m \
  --bc /path/to/model_qat.bc \
  --conv-bc /path/to/model_conv.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --occ-json /path/to/occ.json \
  --codegen-json /path/to/model-codegen-info.json \
  --out-json ./hpc_work/l1m_prescription.json

# 5C. 任意模型只读离线 L2M 逐 Buffer load_ratio 复用率与 4M/6M/8M/12M 边际收益率模拟（无需 .bc、无需重编）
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
| `references/hbir_hpc_mechanics.md` | 排查逐端口 `--ref-hbm` 对齐、`tiling=[(1,1)]`/`tiling_by_idx` lowering、Warm-Cache-First 缓存桶策略、`debug=False` 7 单元日志兜底与 L1M-First 层级时 |
| `scripts/qat_bc_graph_passes.py` | 参考 HBM 契约引擎（`inspect_reference_hbm` L2M 配额提取、`inspect_hbm_elf_payload` Debug 段探测、`align_io_to_reference_hbm`、`partition_into_l1m_blocks`） |
| `scripts/qat_bc_hpc_editor.py` | 核心编辑器库（`QatBcHpcEditor`、Pure-NHWC 规范化、`tiling_by_idx`、`MemorySpace.Auto` 告警、7 大禁区门禁含 3D Token 拦截与 `tiling=[(1,1)]` 非切分放行、4.9–4.16 跨版本兼容） |
| `scripts/l1m_occupancy_analyzer.py` | 三源联合 `8 MiB/core` L1M Occupancy 低水位 Spill 四分类诊断器与部署 L2M 审计器 |
| `scripts/l2m_reuse_simulator.py` | 模型无关只读 L2M 逐 Buffer `load_ratio` 生命周期重建、三阶段空置诊断与 `4M/6M/8M/12M` 边际收益率甜点模拟器 |
| `scripts/scan_and_slice_bc.py` | 阶段 1 多维机会扫描（`scan`）、三源 L1M 诊断（`analyze-l1m`）、只读 L2M 复用率模拟（`analyze-l2m`）、阶段 2 无损切片（`slice`，默认 `--forbid-post-convert-edit`）、保留层名迁移（`sanitize-bc`） |
| `scripts/fast_hpc_search.py` | 阶段 3 单图剪枝搜索（严格解耦 `--enable-graph-passes=False` + 锁定 baseline L2M & debug 形态 + `--baseline-hbm` 复用 + `lg=60` 桶挂载 + Warm-Cache-First 预热 + `tiling=[(1,1)]` L1M/L2M 区分 + 3-Seed 验证） |
| `scripts/apply_full_recipe.py` | 阶段 4/5 全图回填（`apply`）、一键暖缓存 LOO 消融（`loo-ablate`）、参考 HBM 契约/L2M/Debug 对齐、`debug=False` 兼容 7 单元差值分析（`delta`） |
| `scripts/test_editor.py` | 覆盖 Pure-NHWC、4D LayerNorm、7 大禁区（3D Token / `tiling=[(1,1)]` / `Auto` 告警）、解耦默认值、baseline 复用、Warm-Cache-First 分桶、`loo-ablate` 与 `debug=False` `delta` 日志回退的回归测试套件 |
