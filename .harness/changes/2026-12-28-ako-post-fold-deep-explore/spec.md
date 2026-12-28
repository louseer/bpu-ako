# AKO v3.6 架构设计规格书：Post-Fold IR × 反汇编 × `bpu-hwperf-analyzer` 融合 `deep-explore` 与零 Agent 双轨复现方案

- **Change ID**: `2026-12-28-ako-post-fold-deep-explore`
- **目标仓库与分支**: `/Users/horizon/projects/bpu-ako` (`feat/ako-v35-deep-explore`)
- **涉及组件**: `bpu-ako-ab` (`deep-explore`, `export-recipes`, `repro_runner`, `compiler_gap_packager`), `bpu-hwperf-analyzer`, `bpu-qat-bc-hpc-opt` (`--stop-before-compile` 只读转换钩子)
- **实证基石**: `ota22_dt3in1_post_fold_ir_20261227`（42 组真板 C-X-C 实验，`-135.70 us / -7.25 MB`）与 `ota22_dt3in1_qat_gridsample_20261227`（Pre-Convert `-361.70 us / -73.32 MB`）双轨迹对照
- **核心门禁**: 3-Seed (`101, 202, 303`) `0-Byte Bit-Exact` (`diff_bytes == 0`)、`0 CPU hbtl`、冠军同板锁定 `C-X-C` 净收益 `> 2×noise`、主干严禁污染 Pre-Convert `.bc`、零 Agent 确定性复现 (`G1–G5` + `G3.5` + 新增 `G3.8`)

---

## 1. 设计结论与核心架构定位 (Executive Summary)

**结论：完全可以合入 `AKO deep-explore`，且与现有 Pre-Convert 体系形成严密互补；但必须定位为「Stage 3 纯 Pre-Convert E0 冠军封存之后的可选尾段阶段（`Stage 3.5: STAGE_3P5_POST_FOLD_TAIL`）+ 独立配方轨道（`<model>__e0_pfir`）」，绝不混入或替代 Stage 1–3 的 Pre-Convert QAT `.bc` 主干。**

### 1.1 为什么不能替代 Pre-Convert 主干，又为什么值得合入 Stage 3.5？

在 `1204T1 dt_3in1`（`45.755 ms` 基准）上的两组对照实验清晰界定了两层优化的物理边界：

| 对比维度 | Pre-Convert QAT `.bc` 主干 (`Stage 1A -> Stage 3`) | Post-Fold IR 尾段探索 (`Stage 3.5`, Opt-in) |
| :--- | :--- | :--- |
| **作用 IR 阶段** | `hbdk4.compiler.convert()` 之前的 `hbir.*` + `qnt.*` | `b30-opt` 内 `hbdk-fold-ddr-compose-subview` 刚结束的后端 BPU DAG |
| **代表性实测收益 (`dt_3in1`)** | **`-361.70 us`** (`-0.791%`), **DDR `-73.32 MB/run`** (`E-WARP-BATCH` + 邻域 `L1M`) | **`-135.70 us`** (`-0.297%`), **DDR `-7.25 MB/run`**, **L2M `+44.14 MB/run`** (`PF-M1` + `PF-P7A`) |
| **单候选整图编译耗时** | `~120 – 150 min`（需重跑全局 DP LayerGroup 与 Tiling 搜索） | **`~1.5 – 3.0 min`**（`snapshot` 全图只跑 1 次，每个候选仅跑 `resume` 尾段，**提速 40–60×**） |
| **可见微架构信息** | 展开平坦 SSA、明文 `FakeQuant`、模块层级 `#hbdk.track` | 具象化 `LayerGroup` (`hbdk.layer_group_end`)、物理 L1M 槽位 (`65536 blocks × 128B`)、嵌套 `hbdk.compose`、异构屏障 `hbdk.check` |
| **跨 HBDK 版本韧性** | **极高**（标准公开 API，Gate G3.5 支持跨小版本/重训直接复现） | **强绑定工具链摘要**（依赖 `libHBDKPythonCAPI.so` `hbdkParseCLOptions` 与内部锚点 Pass 名） |
| **核心使命** | **解决一切图结构、算子合批与块级片上驻留问题（首选主干）** | **① 极速榨干编译器后端 Pass 遗留盲区；② 产出带实测微秒证据的 HBDK4 C++ `feature-flow` 规格书** |

### 1.2 三条不可妥协的架构铁律

- **铁律 1（Pre-Convert 纯洁性优先）**：`bpu-qat-bc-equiv-opt` 与 `bpu-qat-bc-hpc-opt` 维持 `forbid_post_convert_bc_edit=True` 零妥协；Stage 3 收敛后**必须先封存纯 Pre-Convert 冠军 `<model>__e0`**，随后才在 `--enable-post-fold` 开启时进入 Stage 3.5，产出的赢家写入独立轨道 **`<model>__e0_pfir`**，绝不覆盖 `<model>__e0`。
- **铁律 2（100% 去硬编码声明式 Pass）**：严禁在任何合入 AKO 的代码或配方中出现硬编码 `op_idx`（如 `op=44495`）、硬编码函数名或固定快照 SHA-256。所有 Post-Fold 变换必须仅依赖 **MLIR 结构图模式匹配 + `#hbdk.track` 模块语义前缀 + 精确 L1M 65536-block 容量门控**，从而天然兼容同拓扑重训模型（Retrain Replay）。
- **铁律 3（C++ PassManager 进程级隔离与恒等门禁）**：由于 HBDK4 C++ `HbdkPassManager` 的 `--stop-opt-after` / `--start-opt-after` 命中计数器为**进程全局静态变量**，且 `convert-to-hbm` 复用同一套 `HbdkPassManager`，每一次 `snapshot` 与 `resume` **必须在独立新起的 OS 子进程中执行**，并在解析 `b30-opt` 后立即调用 `parse_cl([])` 清空锚点；进入搜索前必须先跑一次「零改写 `snapshot -> resume` 恒等门禁」，校验端口与 ACU `.text` 等价后才允许生成候选。

---

## 2. 四组件解耦职责边界与新增模块拓扑 (Component Architecture)

为避免污染现有 Pre-Convert 组件，新增能力按「只读硬件取证下沉底座、准备钩子最小化、后端手术独立成包」的原则切分：

```text
bpu-ako/skills/
├── bpu-hwperf-analyzer/
│   └── scripts/
│       └── scan_2ms_windows.py         [新增·只读] 2ms 滑窗 C1/C2/C3 低效区扫描 + ACU/VPU 反汇编联动 + 重复块家族聚类
├── bpu-qat-bc-equiv-opt/               [零改动边界] 100% 纯 Pre-Convert QAT .bc 代数等价 (assert_pre_convert_qat_bc)
├── bpu-qat-bc-hpc-opt/
│   └── scripts/
│       └── apply_full_recipe.py        [轻量扩展] 新增 --stop-before-compile：仅执行 HpcContext + convert() + ref_hbm 端口对齐
│                                                  与 0-CPU hbtl 门禁，输出干净 aligned_convert.bc，严禁修改任何后端算子
└── bpu-ako-ab/
    └── scripts/
        ├── post_fold/                  [新增·独立子包，打包冻结至 assets/_shared_runtime/pfir/]
        │   ├── __init__.py
        │   ├── post_fold_driver.py     子进程隔离 CAPI 锚点驱动 (self-check / snapshot / resume / identity-verify)
        │   ├── pfir_forensics.py       联合 occ.json + VPU 反汇编 + scan_2ms_windows + post_fold.bc 定位 LG 与 Compose 树
        │   └── pfir_passes.py          3 个纯声明式 E0 Pass (PF-M1 / PF-P7A / PF-H1) + 65536-block L1M 模拟器 + 3 大硬拦截守卫
        ├── deep_explore/
        │   ├── checkpoint_store.py     TrialSpec 新增可选字段 pfir_spec: Dict[str, Any] = {}
        │   ├── backends.py             支持 pfir_spec 非空时复用 Stage-3 冠军快照执行 2 分钟级子进程 resume 编译
        │   └── runner.py               新增 _run_stage3p5_post_fold_tail() (Opt-in --enable-post-fold)
        ├── compiler_gap_packager.py    新增 post-fold 实测证据转译模板 (HbdkFoldDdrComposeSubviewPass / B30MCInstr 等)
        ├── export_recipes.py           支持导出独立 tier `e0_pfir` 并冻结 `_shared_runtime/pfir/`
        └── repro_runner.py             支持 `stage3_post_fold` 三段式零 Agent 复现与新增 Gate G3.8 锚点自检
```

> **代码规模与模块化约束**：严格遵循每个脚本 `< 800` 行、每个函数 `< 50` 行、嵌套 `<= 4` 层与不可变配置返回（`pfir_passes.py` 若超 600 行则按 `pfir_pass_compose_dce.py` 与 `pfir_pass_lg_sched.py` 拆分为两个内聚模块）。

---

## 3. 反汇编 × `bpu-hwperf-analyzer` × Post-Fold IR 五步探索闭环

### 3.1 Step 1：硬件 1μs 时间线与反汇编联合取证 (`scan_2ms_windows.py` + `pfir_forensics.py`)

以 Stage 3 纯 Pre-Convert 冠军的板端实测产物（`decoded.json` + `occ.json` ACU 1:1 指令流 + `vpu_disas_engine.py` 64-bit VPU/VAE 有效算力 + `mac_efficiency_waterfall.json`）为输入，按固定 `2000 us`（`--window-us 2000`）滑窗与孤立 `0-TOPS` 悬崖双粒度执行三准则筛查：

- **准则 C1（低 TAE 占空比）**：窗口内 `TAE_duty < 60%`；
- **准则 C2（低 TAE 活跃有效利用率）**：当 `TAE_busy > 10 us` 时，三档量化峰值折算下的 `TAE_active_util < 50%`；
- **准则 C3（非饱和可压缩性豁免）**：窗口内 7 硬件单元最高占空比 `max_unit_duty <= 90%`（若某单元已 `> 90%` 物理饱和则自动豁免，不做无效调度折腾）。

随后，`pfir_forensics.py` 将命中的低效时间窗映射至 `post_fold_subview.bc` 的 BPU DAG 函数内：
1. `debug=True` 时通过 `.horizon.debug_info` 精确匹配；`debug=False` 时通过 `occ.json` ACU 事件流与 `#hbdk.track` 拓扑序做单调锚点对齐，定位精确 `[lg_start, lg_end]`；
2. 对重复模块家族 `<prefix>.<idx>`（`K >= 2`，占比 `> 50%`）自动聚类为统一家族前缀 `allow_mod_prefixes`；
3. 输出三类可行动诊断信号：`nested_ddr_compose_trees`（多层嵌套 `hbdk.compose` 死分片数与子树字节数）、`intra_lg_dup_load_sites`（同 LG 重复 Load 且 L1M 峰值 `< 6.5 MiB` 的候选区）、`hetero_conv0_clusters`（连续 `conv=0` VPU/DMA 阻塞簇与邻近零依赖纯 TAE 簇）。

### 3.2 Step 2：准入的 3 个泛化 E0 白名单 Pass (`pfir_passes.py`)

全部变换严格限定为 **0-Byte Bit-Exact (E0)**，零浮点重结合、零量化参数改动：

| Pass 代号 | 配置开关 | 纯结构匹配谓词与改写机制（零硬编码 `op_idx`） | 静态安全预检（编译前拦截） | `dt_3in1` 真板实证 |
| :--- | :--- | :--- | :--- | :--- |
| **`PF-M1`** | `enable_recursive_compose_dce` | 递归穿透任意层数的 DDR `hbdk.compose` 与透明根级 `hbdk.subview` 链，逆向投影所有下游 `hbdk.load` 的真实 N-D ROI；剪除零消费者死分片 `hbdk.store`，并将超 L2M 预算的巨型 `Compose` 聚合成多个 `<= max_l2m_size` 的独立连通子树并重连块对齐偏移，交由后续原生 `hbdk-promote-l2m` 自动提升 | 校验每个重写后 `hbdk.load` 偏移对齐、死 `store` 引用计数严格为 `0`、MLIR `verify()` 通过 | **`-130.85 us`**<br>DDR `-4.19 MB`<br>L2M `+21.93 MB`<br>`24/24 0-Byte` |
| **`PF-P7A`** | `enable_intra_lg_safe_cse_bypass` | 仅在 `allow_mod_prefixes` 命中的 LayerGroup 内部执行：① `split_full_load_compose` 拆解整块冗余拼装；② 同 LG 完全同源 `hbdk.load` CSE 合并；③ 同 LG 零中间写覆盖的 `hbdk.store -> hbdk.load` 直接寄存器/L1M 旁路；④ 切片局部无内存别名冲突的伪串行 `layer_id` 边解耦 | 精确 65536-block (`8 MiB`) L1M 区间冲突模拟器：仅当同 LG 峰值水位 **`< 6.5 MiB`** 且生命周期内零物理块写覆盖时放行 | 与 `PF-M1` 正交叠加达 **`-135.70 us`**<br>DDR `-7.25 MB`<br>`24/24 0-Byte` |
| **`PF-H1`** | `enable_l1m_disjoint_cluster_interleave` | 在 BPU DAG 顶层识别连续 `conv=0`（纯 `b30vpu.*` / `hbdk.load` / `hbdk.check`）长耗时簇与邻近零 SSA 数据依赖、L1M 活区物理块完全不相交的纯 `TAE` 卷积超簇，执行跨簇拓扑交错重排，掩盖 `B30AcuChk` 顺序前端阻塞空洞（零算子增删、零 `allocated_info` 篡改） | 校验跨簇 SSA 支配关系合法 + L1M 物理块交集为空 + 独立子进程跑通 `hbdk-post-sched` 零报错 | 单轴 **`-35.95 us`**，叠加 `PF-M1` 达 **`-119.15 us`**<br>`24/24 0-Byte` |

### 3.3 Step 3：源自踩坑实证的 3 条代码级硬拦截守卫 (`PFIR_FORBIDDEN_GUARDS`)

凡在 `dt_3in1` 实验中被证实破坏编译器后端不变量的操作，一律在 `pfir_passes.py` 与 `post_fold_driver.py` 中设为 Fail-Closed 硬拦截，防止任何 UCB1 或人工配置误触：

1. **`GUARD-NO-GLOBAL-LGE-ERASE`（拦截全图抹除 `layer_group_end` / 全图打散 `layer_id`）**：
   - **实测后果**：`r2_u1_global_unblock` 劣化 **`+239.75 us`**。
   - **编译器根因**：破坏 `GenericSchedDAG.h:145` 分片弱序链后，LIFO `HbdkPostSchedPass` 会把同类 `hbdk.load` 聚拢发射，引发严重 DDR 读端口争用。
2. **`GUARD-NO-BLIND-L1M-RELOC`（拦截批量重写算子 `allocated_info` 物理槽位）**：
   - **实测后果**：`r2_u2_l1m_reloc` 重写 25,697 个槽位导致灾难性劣化 **`+5,100.70 us`（`+5.10 ms`）**。
   - **编译器根因**：破坏 B30 128B Slice/Bank 对齐与硬件指令打包密度；规定默认 Pass **只读校验** `allocated_info`，严禁篡改已有算子的 L1M 物理偏移。
3. **`GUARD-NO-SPEC-ONLY-L2M`（拦截在 Post-Fold 阶段开启 `alloc_l2m_only_for_specified=True`）**：
   - **实测后果**：Round-1 开启后最高仅 `-56.65 us`，关闭后交给原生 `hbdk-promote-l2m` 自动接管 `PF-M1` 拆出的子树直接跃升至 **`-130.85 us`（`2.3×`）**。

---

## 4. 合入 `AKO deep-explore` 状态机与波次调度设计 (`Stage 3.5`)

### 4.1 阶段衔接与 `Stage-Locked` 纪律

在 `deep_explore/runner.py` 中，新增配置项 `enable_post_fold_stage: bool = False`（CLI `--enable-post-fold`）。完整阶段顺序如下：

1. **`STAGE_0_BASELINE`**：建立同源同板 E0 基线、采集 `hwperf` + `occ.json` + 三档 MAC 瀑布；
2. **`STAGE_1A_EQUIV`**：锁定 `d` 层 Pre-Convert QAT `.bc` 等价变换（`E-CSE` / `E-REDUND` / `E-FUSE` / `E-WARP-BATCH`）；
3. **`STAGE_1B_PRESETS`**：`b` 层编译器 Preset × `lg/balance` 微网格 + `hbm_sha256` 去重 + 4D 帕累托过滤；
4. **`STAGE_2_UCB1_MICROARCH`**：瀑布加权 UCB1 微架构环境变量与 Spill 门控 `HpcContext`（含 `warp` 邻域纯卷积子块下钻）；
5. **`STAGE_3_CROSSOVER_LOO`**：正交 Crossover + 顺序 Leave-One-Out (LOO) 消融 —— **在此刻将当前 `champion_trial_id` 正式锁定记录为 `stage3_pre_convert_champion`（对应标准 `<model>__e0` 配方）**；
6. **`STAGE_3P5_POST_FOLD_TAIL`（新增，Opt-in）**：
   - **3.5-A 快照与恒等门禁**：调用 `apply_full_recipe.py --stop-before-compile` 生成 `stage3_champ_aligned_convert.bc`，在子进程运行 `post_fold_driver.py snapshot` 生成唯一基准快照 `stage3_champ_post_fold.bc`；紧接着运行无改写 `resume` 验证产出的 `.hbm` 端口全等且 ACU `.text` 与 Stage 3 冠军一致（不一致则记录告警并干净跳过 Stage 3.5）；
   - **3.5-B 自动取证生成候选波次（最多 4 臂，总编译耗时 `< 8 min`）**：
     - `S3P5_PF_M1`：仅开 `PF-M1`（若 `pfir_forensics` 检出嵌套 `Compose` 死分片或超 L2M 树）；
     - `S3P5_PF_P7A`：仅对命中低效窗的 `allow_mod_prefixes` 开 `PF-P7A`；
     - `S3P5_PF_H1`：仅在存在 `conv=0` VPU 悬崖簇时开 `PF-H1`（本地 `post-sched` 预检通过才入列）；
     - `S3P5_PF_M1_P7A`：`PF-M1 + PF-P7A` 正交组合；
   - **3.5-C 同板 `C-X-C` 评测与尾段 LOO**：复用 `_evaluate_wave()`（`hbm_sha256` 0s 去重 -> 锁定冠军同板 `_active_board_ip()` 灰区 `Champ-Cand-Champ` 配对复测 -> 3-Seed `diff_bytes == 0` 硬门禁），若组合臂胜出则自动追加单步 LOO 剥离零增益算子；
   - **3.5-D 编译器反哺打包**：凡在真板取得 `gain_us > 2×noise` 的单轴 Pass，自动向 `compiler_gap_packager.py` 注入实测证据（`measured_gain_us`、`measured_ddr_delta_mb`、命中 IR 统计），生成未勾选 `Human sign-off` 的 HBDK4 C++ `spec.md`；
7. **`STAGE_4_E1_OPT`（可选独立分支）**：`ako/e1-opt` 探索 `E1`（`min_cos >= 0.999`）。

### 4.2 AIDI 双队列与本地极速执行策略

由于 `stage3_champ_post_fold.bc` 已经完成了耗时的全局 LayerGroup DP 与 Tiling 搜索，4 个 Post-Fold 候选臂的 `pfir_passes -> resume` 在单台 `36C` Worker（或开发机本地 `jobs=16`）上串行跑完总共只需 **5–8 分钟**，无需拆成 4 个 `111C` 重型整图编译单去抢占队列配额，大幅提升双队列吞吐效率。

---

## 5. 零 Agent 确定性复现全链路契约 (`export-recipes` & `repro_runner`)

任何通过门禁的 Post-Fold 赢家必须满足与现有 AKO 配方完全一致的**零 Agent、零 `~/.claude/skills` 依赖、单 Shell 命令确定性复现**能力，并同时覆盖 **Tier 0 原模型字节级复现** 与 **Tier 1 同拓扑重训模型复现**。

### 5.1 双轨配方并存结构（绝不污染纯 Pre-Convert `<model>__e0`）

```text
<AKO_RECIPE_KB>/
├── index.json
├── <model>__e0.yaml               # Stage 3 纯 Pre-Convert 冠军（默认跨工具链首选）
├── <model>__e0.sh
├── <model>__e0_pfir.yaml          # Stage 3.5 Post-Fold 增强冠军（同工具链极限低延迟轨道）
├── <model>__e0_pfir.sh
└── assets/
    ├── _shared_runtime/           # Gate G2 RUNTIME_MANIFEST.sha256 完整性保护
    │   ├── repro_runner.py
    │   ├── toolchain_probe.py     # 扩展采集 libHBDKPythonCAPI.so SHA-256
    │   ├── topology_fingerprint.py
    │   ├── equiv/...
    │   ├── hpc/...
    │   └── pfir/                  # 新增冻结纯 Python + hbdk4 运行时
    │       ├── post_fold_driver.py
    │       └── pfir_passes.py
    └── <model>__e0_pfir/          # Gate G2 ASSET_MANIFEST.sha256 完整性保护
        ├── recipe_resolved.json
        ├── qat_bc_equiv_spec.json
        ├── qat_bc_recipe.json
        ├── compile_opts.json
        ├── pfir_spec.json         # 纯声明式规则 + allow_mod_prefixes（零 op_idx）
        └── expected_ports.json
```

### 5.2 声明式 `pfir_spec.json` Schema 契约

```json
{
  "schema_version": "ako-pfir-spec-v1",
  "anchor_pass": "hbdk-fold-ddr-compose-subview",
  "enable_recursive_compose_dce": true,
  "enable_intra_lg_safe_cse_bypass": true,
  "enable_l1m_disjoint_cluster_interleave": false,
  "allow_mod_prefixes": [
    "task_bev_encoder.temporal_fusion.god",
    "noise_pred_net.0.blocks",
    "all_tokens_encoder"
  ],
  "max_lg_l1m_bytes": 6815744,
  "verify_local_post_sched": true,
  "forbid_global_lge_erase": true,
  "forbid_l1m_offset_reloc": true,
  "forbid_spec_only_l2m": true
}
```

### 5.3 `repro_runner.py` 三段式子进程流水线与六道 Fail-Closed 门禁

执行 `./<model>__e0_pfir.sh ./out/model.hbm` 时，`repro_runner.py` 按顺序执行以下门禁与确定性阶段：

| 阶段 / 门禁 | 执行逻辑与进程边界 | 异常退出码与降级指引 |
| :--- | :--- | :--- |
| **Gate G1（宿主环境清洗）** | Shell 入口清空 `LD_PRELOAD`、`HBDK_*`、`DEV_B30_*` 及 `KNOWN_BARE_COMPILER_ENVS`，仅注入配方 `explicit_env` | `STRICT_CLEAN_ENV=1` 污染时 `exit 3` |
| **Gate G2（资产与运行时 SHA 校验）** | 逐文件核验 `RUNTIME_MANIFEST.sha256`（含 `pfir/*`）与 `ASSET_MANIFEST.sha256`（含 `pfir_spec.json`） | 缺失或篡改时 `exit 4` |
| **Gate G3（工具链精确指纹锁）** | 核验 `hbdk4` 版本与 `_mlir_libs/{libHBDKPythonCAPI.so, _mlir*.so}` 哈希摘要 | 不匹配默认 `exit 5`，并提示可直接改用同目录跨版本稳健的 `./<model>__e0.sh` |
| **Gate G3.5（重训拓扑与量化防呆）** | 当指定 `MODEL_BC=/path/to/retrain_qat.bc` 时，编译前核验 6 层 MLIR 拓扑与量化 Schema 指纹 | 仅权重/min-max 更新时**静默放行**；结构漂移时 `exit 7` |
| **Gate G3.8（新增：CAPI 与锚点自检）** | 在独立探针子进程校验 `libHBDKPythonCAPI.so` 导出 `hbdkParseCLOptions` 且 `PassManager` 可合法解析 `--stop/start-opt-after=hbdk-fold-ddr-compose-subview` | 即使开启 `ALLOW_TOOLCHAIN_DRIFT=1`，若新编译器内部 Pass 已改名或移除也立即 `exit 8` 安全阻断，杜绝段错误或半截编译 |
| **Pipeline Stage 1 -> 2a -> 3a/b/c** | **Subproc 1**: `run_qat_bc_equiv.py apply` -> `equiv_qat.bc`<br>**Subproc 2**: `apply_full_recipe.py apply --stop-before-compile` -> `aligned_convert.bc`<br>**Subproc 3**: `post_fold_driver.py snapshot` -> `post_fold_snap.bc`<br>**Subproc 4**: `pfir_passes.py apply --spec pfir_spec.json` -> `post_fold_opt.bc`<br>**Subproc 5**: `post_fold_driver.py resume` -> `out.hbm` + 端口契约核验 | 任意子进程非零返回立即中止并保留诊断日志（若设置 `WORK_DIR`） |
| **Gate G4 & G5（字节全等与重验回执）** | 原 `.bc` + 同工具链下强制校验 `sha256(out.hbm) == expected_hbm_sha256`；`MODEL_BC` 重训覆盖模式下生成 `repro_receipt.json` (`requires_board_revalidation: true`) | 严格模式哈希不等 `exit 6` |

### 5.4 `match-recipe` 多模型知识库路由协同

- 当面对新 `.bc` 运行 `ako_unified_driver.py match-recipe` 时：
  - 若命中 Tier 0 (`STRICT_REPRO`) 或 Tier 1 (`RETRAIN_REPLAY`)，且当前机器 `toolchain_digest` 与 `<model>__e0_pfir` **100% 匹配**，同时返回 `e0`（稳健标准版）与 `e0_pfir`（同工具链极速增强版）供一键调用；
  - 若当前机器 `hbdk4` 版本已升级，路由器自动隐藏/跳过不兼容锚点的 `e0_pfir`，无缝回退至纯 Pre-Convert 的 `<model>__e0`。

---

## 6. 与 Phase 3B `package-compiler-gaps` 的编译器根治联动

Post-Fold IR 在 AKO 中不仅是一个尾段交付加速器，更是 **HBDK4 编译器后端 Pass 缺陷的「可执行收益探针」**。当 Stage 3.5 实板验证通过后，`compiler_gap_packager.py` 自动匹配内置 C++ 根因模板并附带真实上板数据生成 `.harness/changes/<date>-<slug>/spec.md`：

| 自动关联 Pass | Gap 模板 ID | HBDK4 C++ 源码精确锚点 | 自动写入 `spec.md` 的实证约束 |
| :--- | :--- | :--- | :--- |
| **`PF-M1` 胜出** | `gap-b30-nested-compose-roi-dce` | `HbdkFoldDdrComposeSubviewPass.cpp:121` | 修复遇到首层 `ComposeOp` 即停止折叠的盲区，递归穿透多层 `Compose + Subview` 剪除无消费者分片 `Store` 并暴露可进 L2M 的独立子树 |
| **`PF-H1` 胜出** | `gap-b30-acu-chk-hetero-window` | `B30MCInstr.cpp:733`<br>`HbdkPostSchedStrategy.h:43`<br>`B30VpuPerf.cpp:1887` | 校准 `b30vpu.warp` 周期估算，避免 `0-cycle hbdk.check` 以 `INT64_MIN` 过早发射锁死顺序 ACU 前端，允许无 L1M 冲突的后续纯 TAE 卷积提前跨窗交错 |

一旦该 C++ 修复经 `~/hbdk_repo` `feature-flow` 合入新版 HBDK4，后续编译在纯 Pre-Convert `<model>__e0` 主干即可原生获得该收益，Stage 3.5 的 `PF-M1` 在新工具链上将自动因 `NOOP_DEDUP`（`hbm_sha256` 相同）0 秒幂等跳过，形成完整的「**原型探针 $\rightarrow$ 短期保交付 $\rightarrow$ 编译器根治 $\rightarrow$ 自动退场**」正循环。

---

## 7. 分阶段落地与测试验收计划 (Implementation & Verification Plan)

- [x] **Phase A（只读 2ms 扫描下沉 + `post_fold/` 核心包与硬守卫单测）**：实现 `bpu-hwperf-analyzer/scripts/scan_2ms_windows.py` 与 `bpu-ako-ab/scripts/post_fold/{post_fold_driver.py, pfir_forensics.py, pfir_passes.py}`，编写离线单测覆盖 65536-block L1M 冲突模拟、嵌套 `Compose` ROI 投影与 3 条硬禁区拦截（覆盖率 `>= 80%`，实测 `85.3%`）。
- [x] **Phase B（零 Agent 双轨导出与 `repro_runner` Gate G3.8 闭环）**：在 `apply_full_recipe.py` 增加 `--stop-before-compile`，在 `export_recipes.py` / `repro_runner.py` / `recipe_matcher.py` 接入 `e0_pfir` 轨道与 Gate G3.8 锚点自检；在 `dev5090-034` 用 `dt_3in1` 真 `.bc` 完成零 Agent 实证与 Gate G3.5/G3.8 放行阻断验证。
- [x] **Phase C（`deep-explore` Stage 3.5 集成与 `package-compiler-gaps` 联动）**：在 `deep_explore/{checkpoint_store.py, backends.py, runner.py}` 接入 `--enable-post-fold`（Stage 3.5 四臂波次 + 同板 `C-X-C` + 顺序 LOO）及实测 Gap 规格书自动生成，完成全量回归测试与五端同步。

## 人类工程师确认 (Human sign-off)

- [x] 确认架构定位：将 Post-Fold IR 作为 Stage 3 纯 Pre-Convert 封板之后的 Opt-in `Stage 3.5 (POST_FOLD_TAIL)`，不触碰、不污染 `bpu-qat-bc-equiv-opt` 与默认 Pre-Convert 主干
- [x] 确认双轨配方与零 Agent 复现契约：保留标准 `<model>__e0` 不变，新增独立 `<model>__e0_pfir` 轨道（100% 声明式零 `op_idx` 硬编码 + 子进程隔离 `snapshot/resume` + Gate G3.8 工具链锚点自检）
- [x] 确认 Pass 准入范围与硬禁区守卫：仅吸纳 `PF-M1` / `PF-P7A` / `PF-H1` 三个 E0 (`0-Byte`) 泛化 Pass，硬性拦截全图擦除 `layer_group_end`、盲目重排 L1M 槽位与 `spec-only` L2M
- [x] 批准按 Phase A -> Phase B -> Phase C 顺序在 `/Users/horizon/projects/bpu-ako` 启动代码实现与单测/真 `.bc` 验证
<!-- 人类补充: -->
