---
name: bpu-qat-bc-hpc-opt
description: 'Export-free Horizon BPU (J6P / nash-p & S6P / nash-starry-p) HpcContext, L1M/L2M on-chip residency, and stage `.hbo link` optimizer for pre-convert QAT HBIR (.bc) files, cleanly decoupled from algebraic graph equivalence rewrites (`bpu-qat-bc-equiv-opt`). Covers: (1) per-port Reference HBM IO contract & UCP deployment L2M quota auto-lock (never editing post-convert `.bc` ops by default), (2) L1M-first (8 MiB/core) quant-safe fine-grained block-level HpcContext + Pure-NHWC, (3) tri-source L1M Occupancy low-watermark spill closed-loop analyzer + per-buffer L2M `load_ratio` reuse & `4M/6M/8M/12M` marginal yield simulator (`l1m_occupancy_analyzer.py` / `l2m_reuse_simulator.py`), (4) full-graph min-cut stage `.hbo` heterogeneous `max_layer_group_size` compilation + `hbdk-lld` (`link`) single-core serial pipeline (`stage_hbo_pipeline.py`), and (5) Leave-One-Out marginal ablation. Trigger on: "用 HpcContext 优化 qat bc", "HpcContext 寻优", "L1M occupancy 优化 lg/spill", "L2M load_ratio 复用率与边际收益率模拟", "分段 hbo link 编译", "切片寻优再整合回全图 bc", "hbir.fusion / hbdk.fusion 调优", or "减少激活 DDR spill 但保持 Bit-Exact".'
---

# bpu-qat-bc-hpc-opt（v3.3）：免 Export QAT `.bc` 片上驻留与 `HpcContext` 寻优引擎（与 `bpu-qat-bc-equiv-opt` 正交解耦）

面向地平线 J6P（`nash-p` / B30P）与 S6P（`nash-starry-p`）的 **免 PyTorch Export QAT `.bc` 片上存储布局、`HpcContext` 块级驻留与编译调度**工作流。

> **职责解耦与硬红线说明**：
> - **Pre-Convert QAT `.bc` 代数等价图变换**（全局量化感知 CSE、展开循环不变量提升、同输入 1×1 Conv / 4D-reshape Linear 合批、静态有界 `f16 ±65504 clip` 消除、`tile` 前移、`bc_patch.py`）已独立解耦至专用 Skill **`bpu-qat-bc-equiv-opt`**。两者可串联组合（先跑 `bpu-qat-bc-equiv-opt` 输出干净等价 QAT `.bc`，再送入本 Skill 叠加 `HpcContext` 与编译调度）。
> - **严禁触碰 `convert()` 后的 `.bc`**：`apply_full_recipe.py` 与 `convert_and_prepare()` 默认锁死 `--forbid-post-convert-edit`（`forbid_post_convert_bc_edit=True`），`convert()` 后仅执行官方标准端口剥离对齐（`align_io_to_reference_hbm`）与只读 `statistics()` 零 CPU 检查，绝不修改 `convert()` 后的 backend `.bc` 算子。
> - **默认编译搜索收敛策略**：① 除用户明确要求 L2M 外，**默认取消 L2M 搜索**，L2M 编译参数严格继承 `--ref-hbm` / baseline 模型；② `max_layer_group_size` 编译搜索**仅搜索 `lg=60` 单一值**（`--sweep-lg 60`）。

针对 J6P 三级存储层级（**Tier-1：每核固定 `8 MiB` L1M 高速缓存优先吃满 → Tier-2：按 UCP 启动静态分配 `[12, 0, 0, 12] MiB` 锁定的模型部署 L2M 配额作 Spill 兜底 → Tier-3：最终才落外部 DDR**），v3.2 将工作流升级为**六维免 Export 联合寻优引擎**，在不改任何一行 PyTorch 源码、不重跑 QAT `export` 的前提下持续兑现可验证的板端单核实测收益：

1. **参考 HBM 逐端口精确 IO 契约 + 部署 L2M 配额自动锁定（`--ref-hbm`）**：按端口名剥离 `Quantize/Dequantize/Cast`、保留 `float32` 输出契约、清理未引用死输入，并自动从 `ref_hbm` 提取 `region_6000` 部署 L2M 配额（如 `core 0/3` 上的 `12 MiB` 或 `core 1/2` 上的 `0 MiB`）严格锁定编译 `max_l2m_size`。
2. **四大免 Export 图级等价改写 Pass（`G1–G4`）**：
   - **Pass G1（E0 逐位等价）**：同源输入并行 `1×1 hbir.conv` 与 `hbir.linear` 横向权重+量化拼接合批（如 `e2e_stage2` Head `10→2` 合批省 `-326 µs` TAE）；
   - **Pass G2（E0 逐位等价）**：互逆 `hbir.transpose` 对、幂等重复 `qnt.const_fake_quant` 与恒等 `hbir.reshape` 自动消除；
   - **Pass G3（E0 逐位等价）**：`convert()` 后残留 `hbtl.call` CPU 类型转换链（1-hop 与 2-hop 双白名单校验）自动替换为硬件 `b30vpu.unary_eltwise(CAST_TYPE)`（开箱达成 `0 CPU`）；
   - **Pass G4（E1 数学等价，`--allow-e1` 显式开启 + `cos >= 0.999` 门禁）**：上采样 `hbir.resize2d → 1×1 hbir.conv(C_out <= C_in)` 低分辨率前移交换（`static-common` 单点 `-155.8 µs`）。
3. **L1M-First 量化安全块级 `HpcContext` + 凸闭包自动吸纳**：即使在 `12 MiB` L2M 配额下，搜索空间也显式探索 `MemorySpace.L1M` 细粒度子块驻留（`<=8` Conv 锁入 `8 MiB` L1M，让 L2M 专职兜底长生命周期溢出），强制跨块量化边完整不变量并支持 `hbir.lut` Pure-NHWC 直通。
4. **三源联合 L1M Occupancy 闭环诊断 + L2M 逐 Buffer `load_ratio` 复用率与 `4M/6M/8M/12M` 边际收益率模拟（`l1m_occupancy_analyzer.py` / `l2m_reuse_simulator.py` / `scan_and_slice_bc.py analyze-l1m|analyze-l2m`）**：
   - **L1M 四分类处方**：联合 `occ.json` + `model-codegen-info.json` + QAT/Converted `.bc` 拓扑距离，自动将低水位 Spill（`L1M_max < 5.5 MiB`）划分为 `SHORT_CHAIN_BREAK`、`BYPASS_OR_NO_HALO_TILING`（反算无 Halo `N_new = max(1, ceil(N_cur * L1M_max / 6.8))` 并硬拦截 `3×3` Halo）、`LONG_SKIP_TO_L2M`、`HARD_ZONE_OPERATOR_FUSION` 四类处方；
   - **L2M 逐 Buffer `load_ratio` 与边际收益率模拟（无需 `.bc` 亦可独立运行 `analyze-l2m`）**：按 64-byte slot 重建全部 L2M 缓冲区写生命周期，统计 `load_ratio ≈ 1.0` 一写一读过路缓冲占比、高复用缓冲（`load_ratio >= 2.0`）Top 榜单、三阶段空置窗口（`<4M / <6M / <8M` 占比），并按区间背包模拟 `4 / 6 / 8 / 12 MiB` 各档位的流量保留率与边际带宽收益率（对照官方 `>= 1.0 GBps/MB` 红线自动给出系统级 UCP 静态重平衡甜点配额，同时严守单模型原始部署配额编译红线）。
5. **全图窄腰无损分段异构 `.hbo` 编译 + `hbdk-lld` (`link`) 单核串行管线（`stage_hbo_pipeline.py` · v3.2.2 加固版）**：由于 `hbdk-lld` 是多入口 Graph 容器打包器（不支持局部 `slice` 拼回整网或跨 `.hbo` `func.call` 重定位），通过 `find-cuts -> partition -> compile-link -> bench-staged` 在最小跨界流量切点将全图无损切分为完备串行 Stage，按段独立配置异构 `max_layer_group_size` 编译 `.hbo` 并 `link` 为单文件多 Stage `.hbm`，在单核 `core 0` 上串行分时复用 `8 MiB` L1M 与部署 L2M 配额并校验 3-Seed `0-byte Bit-Exact`。
   - **v3.2.1 / v3.2.2 生产踩坑加固（`traffic_light` 实测复盘固化）**：
     - **（v3.2.1）修复相对路径 `--out-hbm` 触发 `hbdk-lld` 崩溃**：所有输入/输出与 Stage `.bc` 路径统一在 `os.chdir(/tmp/hbdk_*)` **之前**解析为绝对路径 `abs_out_hbm`，彻底根除相对路径落入临时目录导致 `Failed to open file for writing` 与 core dump；
     - **（v3.2.2a）边界 Padding 契约对齐开关**：`compile-link` 新增 `--no-input-no-padding` 与 `--no-output-no-padding`，当参考单图 HBM 采用带硬件对齐 padding 契约编译时显式保持一致，防止跨 Stage 边界填充语义漂移破坏 Bit-Exact；
     - **（v3.2.2b）每 Stage 编译前 `0-CPU hbtl` 硬门禁**：在启动长耗时 `b30-opt` 编译前强制执行 `statistics(mod)` 校验，若某一切分 Stage 残留无法消除的 CPU `hbtl` 算子则立即报错阻断（避免产出 `1s+` 病态同步停顿 Stage，仅诊断时可传 `--allow-cpu-ops`）；
     - **（v3.2.2c）多图容器部署边界说明**：`hbdk-lld` 产出的多图 `.hbm` 需由上层 Runtime 按 `stage_0 -> ... -> stage_{K-1}` 顺序分次调度，若切点跨段旁路过多（Cut Tax 大于异构 `lg` 收益）或业务要求单入口单次 `infer` 调用，应优先交付单图最优 HBM。
6. **Leave-One-Out 全图边际消融与双级精度门禁**：`apply_full_recipe.py --replace-index-type --skip-regions` 快速剔除全图跨段负收益区域；E0 候选强制考核 **3-Seed（`101,202,303`）`uint8` 0-byte Bit-Exact**，E1 候选考核逐端口 `cos_sim >= 0.999` 与 `max_abs`。

### 与配套 BPU Skill 的边界

| 任务 | 使用哪个 Skill |
|---|---|
| 上板测速（4 块 J6P/S6P 板 + 动态频率）、有效带宽 / 双分母 TOPS、ACU 反汇编 1μs L1M/L2M 活区水位 + DDR 五分类 Spill、All-in-One 交互 HTML | `bpu-hwperf-analyzer` |
| **免 Export Pre-Convert QAT `.bc` 代数等价图变换（`E-CSE` 全局量化感知 CSE / 循环不变量提升、`E-REDUND` 饱和 Clip & Tile 前移、`E-FUSE` 同源投影合批、`bc_patch.py`，严禁碰 post-convert `.bc`）** | **`bpu-qat-bc-equiv-opt`** |
| **免 Export Pre-Convert QAT `.bc` 片上存储驻留与调度（IO 对齐 + 块级 `HpcContext` Pure-NHWC + L1M/L2M 活区处方 + 分段 `.hbo link`，默认严禁碰 post-convert `.bc`）** | **本 Skill（`bpu-qat-bc-hpc-opt`）** |
| 顶层单变量迭代与门禁闭环调度（统一编排 PyTorch Level A/B 或免 Export QAT `.bc` 的 `BC_EQUIV -> BC_HPC -> B` + `CORR/NOISE/HACK` 三道门） | `bpu-ako-ab` |

所有脚本与参考文档路径均相对本 Skill 目录（`~/.claude/skills/bpu-qat-bc-hpc-opt/`）。

---

## 核心工程原则（源自 11 个生产模型实板复盘）

1. **严守输入阶段与同版本同契约基线**：
   - 输入必须是 **pre-convert QAT HBIR `.bc`**（`hbir.*` + `qnt.*`），绝不把已转换的 backend `.bc` 传给 `QatBcHpcEditor`；跨版本迁移使用 `scan_and_slice_bc.py sanitize-bc`（保留 100% `#hbdk.track`）。
   - 存在官方部署参考 `.hbm` 时，**务必传入 `--ref-hbm`** 并尽量使用与 `ref_hbm.toolkit_version` 一致的工具链环境，杜绝一刀切 `remove_io_op` 破坏 `float32` 输出契约或跨版本基准漂移吞没收益。
2. **告别消极早停，按四类瓶颈体制（Regime 1–4）精准施策**：
   - **Regime 1（4D Conv 存在 DDR Spill / 多分支转置）**：E0 图级 Pass（G1+G2+G3）+ 细粒度 `L1M/L2M` 块级 `HpcContext` + 调度协同；
   - **Regime 2（4D Conv TAE 计算饱和，`Spill=0`）**：跳过无效布局包裹，主攻 Pass G1（同源 `1×1` 合批）、可选 Pass G4（`--allow-e1` 低分辨率前移）与 `--sweep-lg 60`；
   - **Regime 3（4D Conv 耗时占比 `<8%`，混合流水）**：直接在全图运行 `--ref-hbm` + 图级 Pass + `--ab-enable-hpc` + `--sweep-lg` + `--sweep-balance 2`（配合 `--cache-dir`）；
   - **Regime 4（0 Eligible 4D Conv，纯 Matmul/SDPA/VAE）**：不套手动 4D `HpcContext`，执行 Pass G1/G2/G3（含 0-CPU Cast 修复）+ `--ab-enable-hpc` + `--sweep-lg`。
3. **严防 6 大硬禁区与百层 Mega-HPC 反模式**：
   - 自动拦截：① 包裹 `hbir.warp`；② 跨边界拆断 6D `pixel_shuffle`；③ 3×3/halo 卷积强加空间 `tiling` 或 `vpuPrefetch`；④ 包裹 `hbir.softmax` / 分解态 Attention SDPA（且 Pass G1 自动保护 SDPA Q/K/V 分支不拆散 Flash-SDPA）；⑤ 融合出口悬空 `activation_pre_process`；⑥ 包裹无 Conv2d 的纯 Linear / SwiGLU MLP。
   - 对 `>16` Conv 的模块优先采用细粒度块级切分（每块 `<=12` Conv），并在全图整合时用 `--skip-regions` 剔除边际负收益区域。
4. **共用开发机与共用开发板安全红线**：
   - 编译端：脚本内置宿主机 `loadavg` 自适应降并发，并支持 `--cache-dir` 编译缓存避免重复消耗共享 CPU。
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

阅读输出的 `Regime`、`Recommended Levers` 与 `Graph Pass Hits`：
- 若属于 **Regime 2 / 3 / 4**（或全图模型体积适中），可直接跳过切片，带 `--ref-hbm` 与 `--cache-dir` 在全图运行阶段 3 多杠杆搜索；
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

### 阶段 3：多杠杆剪枝寻优（图级 Pass + 自适应块级 HPC + 调度协同 + 3-Seed 门禁）

既可用于切片 `.bc`，也可直接用于全图 `.bc`（配合 `--ref-hbm` 与 `--cache-dir`）：

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/fast_hpc_search.py \
  --bc /path/to/model_or_slice_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --out-dir ./hpc_work/search_run \
  --cache-dir ./hpc_work/compile_cache \
  --march nash-p --opt 2 --balance 100 \
  --input-no-padding --output-no-padding \
  --ab-enable-hpc --sweep-lg 60 --sweep-balance 2 \
  --compile-workers 2 --compile-jobs 16 \
  --board root@<BOARD_IP> \
  --runs 5 --seeds 101,202,303 --core 0
  # 注：不传 --max-l2m-mb 时自动继承 --ref-hbm 的 baseline L2M 编译配额；如业务允许 E1 数学等价（cos>=0.999），追加：--allow-e1
```

### 阶段 4：全图洁净回填与 Leave-One-Out 边际消融（`apply_full_recipe.py`）

编写 `full_recipe.json`（支持 `"e0_graph_passes": true`、`"e1_graph_passes": false`、`"memory": "Adaptive"`、`"block_partition": true`），执行全图回填与参考契约对齐编译：

```bash
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/apply_full_recipe.py apply \
  --bc /path/to/model_qat.bc \
  --recipe ./hpc_work/full_recipe.json \
  --ref-hbm /path/to/deploy_ref.hbm \
  --cache-dir ./hpc_work/compile_cache \
  --enable-graph-passes \
  --out-qat ./hpc_work/model_opt_qat.bc \
  --out-conv ./hpc_work/model_opt_conv_rm.bc \
  --out-hbm ./hpc_work/model_opt.hbm \
  --out-report ./hpc_work/integration_report.json \
  --march nash-p --opt 2 --balance 100
  # 注：L2M 编译参数默认严格继承 --ref-hbm baseline；若多区域叠加出现跨段干扰，用 --skip-regions <region_name> 做边际消融剔除
```

### 阶段 5：严格同版本同契约整网 A/B、L1M 闭环诊断与异构 `.hbo` `link`（`delta` / `analyze-l1m` / `stage_hbo_pipeline.py`）

将同版本同契约基线 HBM 与 `model_opt.hbm` 在授权板卡上跑 **5-run `hwperf` + 3-Seed（`101,202,303`）精度验证**，并用 `apply_full_recipe.py delta` 核验 7 硬件单元与模块级并集耗时净收益。当已有 `occ.json` / `model-codegen-info.json` 或存在全局固定 `lg` 跨段冲突时，运行三源 L1M 闭环诊断与窄腰分段异构 `.hbo` `link` 评测：

```bash
# 5A. 三源联合 L1M Occupancy 低水位 Spill 诊断（锁定 --ref-hbm 部署 L2M 配额）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py analyze-l1m \
  --bc /path/to/model_qat.bc \
  --conv-bc /path/to/model_conv.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --occ-json /path/to/occ.json \
  --codegen-json /path/to/model-codegen-info.json \
  --out-json ./hpc_work/l1m_prescription.json

# 5B. 任意模型（无需 .bc）L2M 逐 Buffer load_ratio 复用率与 4M/6M/8M/12M 边际收益率甜点模拟
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/scan_and_slice_bc.py analyze-l2m \
  --hbm /path/to/model.hbm \
  --hwperf-log /path/to/r2_hwperf_enc_model.bin.core_0.log \
  --perf-json /path/to/decoded_r2/model.json \
  --sim-l2m-quotas 4,6,8,12 \
  --out-json ./hpc_work/l2m_reuse_report.json
# （若已用新版 bpu-onchip-mem-occupancy 产出 occ.json，也可直接传 --occ-json /path/to/occ.json）

# 5C. 全图最小割窄腰切分 + 异构 lg .hbo 编译 + hbdk-lld link + 单核串行实测（v3.2.2 含 0-CPU 预检门禁）
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/stage_hbo_pipeline.py find-cuts --bc /path/to/model.bc
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/stage_hbo_pipeline.py partition --bc /path/to/model.bc --cuts 4052,6833 --out-dir ./hpc_work/stages --verify-sim
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/stage_hbo_pipeline.py compile-link --manifest ./hpc_work/stages/wiring_manifest.json --out-hbm ./hpc_work/staged.hbm --stage-lgs 21,60,84 --ref-hbm /path/to/deploy_ref.hbm
# 注：若 deploy_ref.hbm 带硬件对齐 padding，追加 --no-input-no-padding --no-output-no-padding 保持契约一致
python3 ~/.claude/skills/bpu-qat-bc-hpc-opt/scripts/stage_hbo_pipeline.py bench-staged --manifest ./hpc_work/stages/staged_hbm_manifest.json --hbm ./hpc_work/staged.hbm --ref-hbm /path/to/deploy_ref.hbm --board root@<BOARD_IP> --out-dir ./hpc_work/staged_bench --core 0 --runs 5
```

---

## 参考文档与脚本索引

| 路径 | 何时查阅 |
|---|---|
| `references/search_space_and_forbidden_zones.md` | 核对五大 0 收益根因、四体制（Regime 1–4）路由矩阵、六维高收益轴、6 大硬禁区与双级精度门禁时 |
| `references/hbir_hpc_mechanics.md` | 排查逐端口 `--ref-hbm` 对齐、Pass G1–G4、L1M-First 层级与全图 `.hbo` `link` 容器边界时 |
| `scripts/qat_bc_graph_passes.py` | v3.2 图级优化与契约引擎（`inspect_reference_hbm` L2M 提取、`align_io_to_reference_hbm`、Pass G1–G4、`partition_into_l1m_blocks`） |
| `scripts/qat_bc_hpc_editor.py` | 核心编辑器库（`QatBcHpcEditor`、Pure-NHWC 规范化、6 大禁区门禁、图级 Pass 编排、4.9–4.15 跨版本兼容） |
| `scripts/l1m_occupancy_analyzer.py` | v3.2 三源联合 `8 MiB/core` L1M Occupancy 低水位 Spill 四分类诊断器与部署 L2M 审计器 |
| `scripts/l2m_reuse_simulator.py` | 模型无关 L2M 逐 Buffer `load_ratio` 生命周期重建、三阶段空置诊断与 `4M/6M/8M/12M` 边际收益率甜点模拟器 |
| `scripts/stage_hbo_pipeline.py` | v3.2.2 全图拓扑窄腰无损切分、每 Stage `0-CPU` 门禁、异构 `lg` `.hbo` 编译（支持 padding 契约开关与相对路径安全解析）、`hbdk-lld` (`link`) 与单核串行 3-Seed 评测管线 |
| `scripts/scan_and_slice_bc.py` | 阶段 1 多维机会扫描（`scan`）、三源 L1M 诊断（`analyze-l1m`）、通用 L2M 复用率模拟（`analyze-l2m`）、阶段 2 无损切片（`slice`）、保留层名迁移（`sanitize-bc`） |
| `scripts/fast_hpc_search.py` | 阶段 3 多杠杆剪枝搜索（自动锁定 `--ref-hbm` L2M 配额 + L1M/L2M 块级 HPC + 调度协同 + 3-Seed E0/E1 验证） |
| `scripts/apply_full_recipe.py` | 阶段 4/5 全图回填、参考 HBM 契约与 L2M 配额自动对齐、边际消融（`--skip-regions`）与模块级差值分析（`delta`） |
| `scripts/test_editor.py` | 覆盖 Pure-NHWC、4D LayerNorm、Warp 禁区、Pass G1–G4、三源 L1M 路由与无损分段 `.hbo` `link` 的回归测试套件 |
