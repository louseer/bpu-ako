# Spec: AKO v4.0 — 基于 `agentic HBDK` 底层内核的统一用户接口与全局资源调度架构

- **变更编号 (Change ID)**: `2026-12-28-ako-v4-agentic-hbdk-unified-architecture`
- **目标仓库**: `/Users/horizon/projects/bpu-ako`（协同底层依赖仓：`jh-gitlab.hobot.cc/.../hbdk/hbdk4_agent_optimizer` `origin/develop @ 8f354c4`, `v0.3.1`）
- **适用芯片与后端**: J6P (`nash-p` / `B30P`) · S6P (`nash-starry-p` / `B30GUA`) | `pytorch` · `pre-convert QAT .bc` · `post-quant backend .bc`
- **当前阶段**: 架构方案设计（待人类工程师签核确认后分阶段实施）

---

## 1. 背景、实证痛点与顶层定位

### 1.1 四维审计揭示的核心矛盾

通过对 `OE-bucket/ako_recipes_kb`、三台主力开发机（`rtx5090` / `dev5090-034` / `bd4090`）共 **67 个真实实验目录**、`rtx5090:~/hbdk_repo/src` 编译器源码以及 `hbdk4_agent_optimizer`（`v0.3.1 @ 8f354c4`）全量源码的交叉摸排，当前体系暴露出“**底层单点武器强、上层入口与调度割裂**”的六大结构性痛点：

1. **标准入口与生产红线脱节，实战大量退回手写脚本**：跨端 67 个实验目录中 `init_workspace.py` 使用率仅 **`13.4%`（9/67）**，原生 `deep-explore` CLI 生产使用率为 **`0%`**。核心原因是 `deep_explore/backends.py` 仅实现本机串行编译，未原生对接“整图编译必走 AIDI 双队列池”红线，且不支持 10～34 模型的批量 Campaign 编排与 `dev5090-034` 无 `_sqlite3` 宿主环境。
2. **双工具栈并立造成心智分裂与版本漂移**：`bpu-ako-ab` 与 `hbdk4_agent_optimizer`（`hbdk-model-opt`）各自维护独立的 CLI、工作区结构、Preset 定义、知识库索引与 `export-recipes` Schema；同时 `rtx5090` 本地克隆仍停留在 `v0.2.0 @ 922e92a`，落后镜像仓 `origin/develop` 的 `v0.3.1 @ 8f354c4`（已新增 `alignment.py`、`scaffold.py`、`.bc A1/A2`、`codegen_replay.py`、`consolidation.py` 与信号驱动 KB 注入）。
3. **计算与板池资源缺乏统一调度平面（含并发抢板隐患）**：
   - 编译侧：`hbdk4_agent_optimizer/build.py` 仅支持内网 LSF `bsub4` 与 `local`，不支持云端 AIDI 双队列池；AKO 各项目目录重复拷贝 40+ 个 `aidi_*.py` 脚本各自为战。
   - 板卡侧：存在三套互不感知的锁机制（`hbdk4_agent_optimizer` 的宿主机锁 `/tmp/hbdk_agent_opt_leases/`、`board_pool.py` 的 `/tmp/.bpu_board_pool.lease`、`board_lock.py` 的 `/tmp/hbdk-agent-opt.board-lease`），跨工具混跑存在抢板风险；板卡发生 SMMU/557 死锁或掉线时需人工编写 `migrate_boards_*.py` 停机迁板。
4. **Onboarding 契约对齐缺失 Pre-Convert 自动修补**：参考 HBM 的隐式 NV12 `image_preprocess(SKIP, divisor=1, mean=128, std=128)` 与输出端 `qnt.const_fake_quant` 缺失曾导致 `perception33` 中 **18/18 个 NV12 模型 E0 失败**、15 个模型被迫推倒重跑 100 轮/模型。
5. **静态筛选、热启动与知识库闭环存在实锤缺陷**：
   - `deep_explore/backends.py:325-357` 的 4D 静态过滤器未读 `HbdkPerfPass` JSON（误把 `model.hbm` 磁盘体积当作 `off_l1_bytes`）；
   - `recipe_matcher.py:670-673` 热启动漏拷 `explicit_env`，导致 **85.1%（40/47）** 配方热启动丢失核心编译开关；`mod_prefix_jaccard`（权重 `0.35`）绑定字面模块名导致跨家族热启动命中率 `0%`；
   - 已验证收益交付件漏入库率达 **`65.6%–68.4%`**（S6P 32 个模型 **100% 漏入库**），且 L2 卡片结构化 `guard_rule` 覆盖率为 `0%`、`sync-kb` 缺乏 CAS 锁。
6. **多核切分、整车多模型排布与编译器 C++ 根治（Track B）断链**：AKO 缺少 Post-SCG 多核通信诊断、`A4 DEV_SPLITINFO_PATH` 切分轴与整车多模型（如 S6P 3 核 `300 ms` 34 模型）核×L2M 联合预算排布；`compiler_gap_packager.py` 6/8 条 C++ 源码锚点已过期，缺少自动切取最小 `lit` 用例与 `rtx5090` Release `.whl` → AIDI → 实板 E0 自动回归管线。

### 1.2 顶层架构定调（三大设计公理）

1. **`agentic HBDK` 下沉为底层能力 SDK 与编译器标准接口层**：
   将 `hbdk4_agent_optimizer >= 0.3.1`（`hbdk_agent_optimizer` Python 包）确立为 AKO 面向 HBDK4 编译器中后端的**唯一权威底层能力库**——直接复用其 293 项编译器能力注册表、参考 HBM 契约静态审计、`hbdk-opt-diag` 离线白盒诊断（三账本 / `after_scg.mlir` / HPM `>1μs` 状态转移空泡）、Post-Quant `A1–A4` 下译、Per-LG `CODEGEN_INFO_PATH` 回放、L1→L2→L3 知识池治理与 `hbdk4` 导引生成，彻底停止在 AKO 脚本中重复实现脆弱的日志正则或 `.so` 字节串扫描。
2. **AKO 收敛为唯一顶层用户控制面与纵深优化栈**：
   对外仅暴露统一的 **AKO v4.0 接口（`ako` CLI 与 `bpu-ako-ab` 主控 Skill）**，内部串联 AKO 独有的 **Pre-Convert 前端代数等价变换与 MAC 塑形（`bpu-qat-bc-equiv-opt`）**、**片上驻留 `HpcContext`（`bpu-qat-bc-hpc-opt`）**、**可选 Stage 3.5 Post-Fold IR 探针**、**1:1 B30 硬件 ISA 反汇编与三档守恒 MAC 瀑布（`bpu-hwperf-analyzer`）** 以及 **整车多模型系统级预算排布器**。
3. **建立全局统一的资源调度层（`ako.fabric`）**：
   构建跨单模型 `deep-explore` 与多模型 `batch campaign` 共享的统一资源调度底座，集中纳管 **异构编译池（AIDI 双队列 + LSF `bsub4` + 多机本地热缓存）**、**7 板池全局原子公平锁与掉板自动重定标**、以及 **OE-bucket 单一 CAS 受控 `ako-recipe-v2` 知识库**。

---

## 2. AKO v4.0 四层总体架构

```text
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                     Layer 4: AKO 统一用户接口与交互式交付平面 (User Plane)                  │
│   统一 CLI: ako {onboard | diagnose | explore | replay | consolidate | schedule-soc      │
│                  | kb | gap-trackb}                                                      │
│   交互交付: 四账合一微架构 HTML · Campaign/Explore 实时看板 · kb_portal_latest · hviz 签核  │
└───────────────────────────────────────────┬──────────────────────────────────────────────┘
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                  Layer 3: 统一多粒度编排与混合搜索引擎 (Orchestration Plane)               │
│  ┌─────────────────────┐  ┌──────────────────────────┐  ┌─────────────────────────────┐  │
│  │ Pre-Flight 契约引擎 │  │ 单模型/批量 Campaign 引擎 │  │ 系统级 SoC 排布与 Track B   │  │
│  │ Audit + NV12/FQ自修 │→ │ Pre-Convert(d/c)         │→ │ • 多模型 Core×L2M MILP 规划 │  │
│  │ + KB 4层瓶颈向量路由│  │ + Post-Quant(Presets/A1-4│  │ • 最小 lit 切片 + .whl 回归 │  │
│  └─────────────────────┘  │   /UCB1/Planner/LOO/PFIR)│  └─────────────────────────────┘  │
│                           └──────────────────────────┘                                   │
└───────────────────────────────────────────┬──────────────────────────────────────────────┘
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                  Layer 2: 统一全局资源调度层 (`ako.fabric` Resource Plane)                 │
│  ┌───────────────────────────┐ ┌───────────────────────────┐ ┌─────────────────────────┐ │
│  │ CompileFabric (编译调度)  │ │ BoardFabric (板池自愈调度)│ │ Store & KB Fabric       │ │
│  │ • AIDI 双队列 (36C/55C +  │ │ • 单一跨机板端+宿主公平锁 │ │ • SQLite WAL + Flock双模│ │
│  │   VictoriaMetrics 防僵尸) │ │ • 7板健康/NIC/温度/主频探活│ │ • OE-bucket CAS 索引合并│ │
│  │ • LSF bsub4 槽位隔离      │ │ • BPU死锁熔断+自动切板重锚│ │ • 统一 ako-recipe-v2    │ │
│  │ • 多机本地热缓存切片快筛  │ │ • 契约 NV12/ROI 确定性造数│ │ • /tmp 单测污染防火墙   │ │
│  └───────────────────────────┘ └───────────────────────────┘ └─────────────────────────┘ │
└─────────────────────┬─────────────────────────────────────────────┬──────────────────────┘
                      ▼                                             ▼
┌───────────────────────────────────────────┐ ┌────────────────────────────────────────────┐
│ Layer 1A: AKO 独有前端与硬件物理剖析底座   │ │ Layer 1B: `agentic HBDK` v0.3.1 底层接口库 │
│ • bpu-qat-bc-equiv-opt (15+ E0/E1 + 塑形) │ │   (`hbdk_agent_optimizer` Python SDK)      │
│ • bpu-qat-bc-hpc-opt (L1M/7禁区/Remarks)  │ │ • capabilities.CapabilityRegistry (293项)  │
│ • post_fold/ (Stage 3.5 CAPI 锚点 + G3.8) │ │ • alignment + scaffold (静态/编后契约审计) │
│ • bpu-hwperf-analyzer (1:1 ACU/VPU/VAE    │ │ • diagnostics (三账本/SCG多核/HPM转移空泡) │
│   64-bit 反汇编 · 1μs活区 · 3档MAC瀑布 ·  │ │ • bc_graph_rewrite + track_a (A1-A4)       │
│   L2M What-If 推演 · 2ms 悬崖扫描)        │ │ • codegen_replay (Per-LG 快照补丁回放)     │
│                                           │ │ • accuracy + memory + knowledge_ranking    │
│                                           │ │ • consolidation + export_guide (Track B)   │
└───────────────────────────────────────────┘ └────────────────────────────────────────────┘
```

---

## 3. `agentic HBDK` (`v0.3.1`) 下沉为 AKO 底层接口的契约映射

AKO 通过轻量类型化适配层 `skills/bpu-ako-ab/scripts/substrate/agentic_hbdk_bridge.py` 直接以 Python API 导入 `hbdk_agent_optimizer >= 0.3.1`（彻底消除命令行文本拼装与重复轮子），建立 **7 组标准底层接口契约**：

| 接口域 | 调用的 `hbdk_agent_optimizer` 底层符号 (`v0.3.1 @ 8f354c4`) | AKO 上层增值封装与职责边界 | 解决的现有缺陷 |
| :--- | :--- | :--- | :--- |
| **I-1 契约审计与自动对齐** | `alignment.{inspect_bc_model, inspect_reference_hbm, compare_logical_io, resolve_authorized_l2m_cap, AlignmentAuditResult}`<br>`scaffold.{SiteProfile, scaffold_portfolio}` | 对 Post-Quant `.bc` 直接执行 `STATIC_CONTRACT_VERIFIED` 审计（严禁从 `l2Memory` 分配量反推上限或将 `null` 强转为 `0`）；对 **Pre-Convert QAT `.bc`** 叠加 AKO 自动修补器：检测并补齐原始 HBM 的 NV12 `image_preprocess(SKIP, divisor=1, mean=128, std=128)` 与缺失输出端 `qnt.const_fake_quant`，跑通 3-Seed 对齐预检才放行 | 终结 `perception33` 18/18 NV12 返工与 `dt_stage1` 人工手写输出对齐补丁 |
| **I-2 编译器能力自省与环境净化** | `capabilities.{CapabilityRegistry, derive_registry_track_a_env_sets}`<br>`build.{inspect_frozen_build, is_compiler_control_env_key, find_uncontracted_ambient_compiler_keys}`<br>+ CAPI `ToolboxModule._get_env_var_list()` | 取代 AKO `compiler_presets.py` 的 `.so` 原始字节串扫描；精确区分 `verified_supported / internal_unavailable (FOR_INTERNAL_USE=OFF) / stage5_sensitive`；统一宿主 `HBDK_*/DEV_*/XQENGINE_*` 裸变量清洗与 `_env<sha8>` 缓存分桶；解决 `VPU_PREFETCH` 口径冲突（默认禁选，显式授权时自动联动 `PF=1` 回退与 `PF=0` twin 对齐校验） | 消除跨版本无效开关静默混入及两套工具规则打架 |
| **I-3 离线白盒诊断与四账融合** | `diagnostics.{classify_memory_delta, analyze_hpm_critical_bubbles, analyze_post_scg_redundancies, extract_post_scg_summary, OverlapFeasibility}` | **彻底替换 `deep_explore/backends.py:_parse_static_l1_metrics()` 空壳**！在编译期启用 `HbdkPerfPass` 采集真实 `tmp_6/tmp_7` 三账本（DDR / L2M / Off-L1，区分 `traffic_elimination` 与 `tier_migration`）与 `after_scg.mlir` 多核 All-Gather/Slice 冗余；上板期将 HPM `>1μs` `prev_unit->next_unit` 转移空泡矩阵直接合入 `bpu-hwperf-analyzer` 四账合一 HTML（零 `debug=True` 双倍编译） | 修复 4D 静态 Pareto 空壳，补齐多核通信与微观硬件转移边停顿归因 |
| **I-4 Post-Quant `A1–A4` 与局部 Codegen 回放** | `bc_graph_rewrite.{reorder_subgraphs_in_mlir, wrap_generic_fusions_in_mlir}`<br>`mlir_guard.check_mlir_semantic_integrity`<br>`track_a` (`A1–A4`, 含 `DEV_SPLITINFO_PATH`)<br>`codegen_replay.{plan_codegen_lg_patches, apply_codegen_lg_patches}`<br>`decompose` (同构层拆解 + `RemapPlan`) | 形成完整的“**先 Pre-Convert (`d` 代数等价/塑形 + `c` `HpcContext`) → 后 Post-Quant (`A1–A4` 多核切分 + Per-LG `CODEGEN_INFO_PATH` 局部 Tiling 补丁) → 可选尾段 Stage 3.5 Post-Fold**”全栈动作空间；对大 DiT/LLM 先经 `decompose` 同构块联动评估再整图回填 | 填补 AKO 多核 `A4` 空白，降低切片到整图回填的 DP/L2M 失真率 |
| **I-5 精度门禁、签批与自动造数** | `accuracy.{evaluate_e0_e1_expectation, evaluate_group_thresholds, validate_numerical_evidence}`<br>`board_queue` (NV12 64B stride / `ImageRoi` 造数、`BoundNumericalApproval`、DDR-Win 门禁)<br>`hrt` (`--hrt-verify` 三方核验) | 统一 E0（3-Seed `101,202,303` 全端口按名匹配 `0-Byte` + 可选 bit-exact DDR-Win `<= -5%`）与隔离分支 E1（前置 AKO `probe-e1` CPU 敏感度二分剔除有毒模块前缀 + `BoundNumericalApproval` 契约签批绑定） | 杜绝端口排序错位、E1 盲猜 15 个组合臂试错与未授权精度降级 |
| **I-6 信号驱动三层 KB 与可执行守卫** | `memory.{RunWorkingMemory, StagingKnowledgePool, is_card_eligible, gate_l3_promotion}`<br>`knowledge_ranking.ModelKnowledgeContext`<br>`knowledge_cli.distill_run_to_brief` | 将 `OE-bucket/ako_recipes_kb/knowledge_cards/` 标准化为 `StagingKnowledgePool` 布局；强制执行 `is_card_eligible()` 隔离 `experimental`/`near_exact` 卡；在标准卡片 Schema 上扩展类型化 `guard_rule`（取代自然语言正则），接入 `deep-explore` 全阶段编译前硬拦截，并在每次运行结束自动触发负例/崩溃/LOO 蒸馏 | 解决 96% 卡片无拦截力、`DEV_B30_SET_ARBITRATION_PRIORITY` 正则误伤与负例蒸馏断链 |
| **I-7 Track B 编译器 Gap 聚类与导引** | `hints.InterfaceGapSpec`<br>`portfolio` (`interface_gap_clusters`)<br>`export_guide` (`hbdk4` 零污染导引) | 统一跨模型 Gap 频次与实测收益聚类，叠加 HBDK4 C++ 源码真实锚点预检、自动热点切片脱敏 `lit` 用例生成（`slice_model_by_location` + `_splat_const_attrs` + `--stop-opt-before`）以及 `harness-hviz-sync` 交互签核 `spec.md` | 打通“模型实战探针 → 跨模型 ROI 排序 → 最小 `lit` 复现 → C++ 主仓根治”闭环 |

---

## 4. 统一用户接口设计（AKO v4.0 Control Plane）

废除用户在多个仓库脚本间手工拼接的模式，所有单模型与批量多模型任务统一收口至 `ako` CLI（由 `ako_unified_driver.py` 演进并提供 `~/.local/bin/ako` 快捷入口，100% 兼容原有子命令别名）：

```bash
# 1. 新模型/批量模型冷启动预检、NV12/FQ 自动修补与 KB 4层路由（替代散装 init + scaffold）
ako onboard \
  --models ./ota22_models.yaml \          # 或单模型 --bc model_qat.bc --ref-hbm ref.hbm
  --chip J6P --fabric aidi \              # 自动关联 ~/.ako/site_profile.yaml
  --auto-fix-io-contract \                # 自动修补 NV12 image_preprocess(mean=128) / 缺失输出 FQ 并跑对齐预检
  --out-campaign ./campaign.yaml

# 2. 零双倍编译联合白盒+物理诊断（离线 SCG/三账本 + debug=False 反汇编 MAC 瀑布 + >1us HPM 转移空泡）
ako diagnose \
  --hbm ./deploy.hbm --perf-json ./tmp_7_perf.json --after-scg ./after_scg.mlir \
  --board auto --out-dir /horizon-bucket/OE-bucket/users/$USER/diag_out

# 3. 统一寻优主入口（覆盖单模型快速探索、单模型极限 deep-explore、35 模型并发 Campaign）
ako explore \
  --campaign ./campaign.yaml \
  --strategy hybrid \                     # fast (Presets + 双模型 Planner) | deep (UCB1+Crossover+LOO) | hybrid
  --compile-fabric aidi \                 # aidi | lsf | local (自动按切片/整图分级路由)
  --board-fabric pool \                   # 7 板全局公平锁 + 故障自动切板重定标
  --tier e0                               # 主干锁死 E0；传 --with-e1-branch 在封板后隔离探索 E1

# 4. 跨轮次证据验真汇总、强制全局 KB 入库（含旧配方 superseded 标记）与交互式 hviz 报告交付
ako consolidate \
  --campaign ./campaign.yaml \
  --strict-evidence --publish-kb --render-hviz

# 5. 零 Agent 确定性单脚本复现与同架构重训迁移（统一消费 ako-recipe-v2）
ako replay --bc ./retrained_qat.bc --ref-hbm ./new_ref.hbm --out-hbm ./out.hbm

# 6. 整车多模型多核 × L2M 系统级预算联合排布（MILP 求解器）
ako schedule-soc \
  --campaign ./s6p_34models/campaign.yaml \
  --cores 3 --total-l2m-mb 8 --frame-budget-ms 300.0 \
  --out-plan ./s6p_3core_l2m_allocation.yaml

# 7. Track B 编译器根治打包与 rtx5090 增量 .whl 回归验证
ako gap-trackb \
  --campaign ./campaign.yaml \
  --hbdk-repo rtx5090:~/hbdk_repo/src \
  --extract-minimal-lit --render-spec-hviz
```

### 4.1 混合搜索流水线（`--strategy hybrid`）阶段编排

针对单个模型（或 Campaign 中的每个模型槽位），统一流水线按严格因果顺序执行，消除重复编译：

1. **Stage 0（Contract & KB Gate）**：运行 `I-1` 契约审计与自动修补 + `I-6` 瓶颈特征向量匹配；若命中 Tier 0/1 有效未过期配方则直接单编验证交付，若命中 Tier 2 则提取**含完整过滤后 `explicit_env`** 的热启动种子。
2. **Stage 1A（Pre-Convert Graph Equiv & Shaping，仅 `pytorch`/`qat_bc`）**：在本地/轻量槽位毫秒级运行 `bpu-qat-bc-equiv-opt`（`E-CSE`/`E-REDUND`/`E-FUSE`/`E-BEV`/`E-WARP-BATCH`/安全 MAC 塑形）锁定最优 Pre-Convert `.bc`。
3. **Stage 1B（Unified Presets + Authoritative Static 4D Filter）**：经 `CompileFabric`（AIDI/LSF）并发提交 8 套融合 Preset（受 `CapabilityRegistry` 与结构化 L2 `guard_rule` 预筛），利用 `hbm_sha256` 0 秒去重，并通过 `hbdk-opt-diag` 读取真实 `tmp_7` 三账本（`compute_cycles`、`physical_ddr_bytes`、`sync_ops`、`post_scg_summary`）执行 4D Pareto 过滤。
4. **Stage 2（Multi-Core `A4` & Micro-Arch Deep Search）**：
   - 若 `core_num > 1` 且 `after_scg.mlir` 检出通信冗余或 `AAE/Core skew`，优先开启 `A4 DEV_SPLITINFO_PATH` 多核切分轴；
   - 随后基于四账瀑布的暴露耗时权重（`TAE-geom-pad` / `TAE-cliff-0tops` / `memory-occupancy` / `HPM transition bubble`），联合调度 UCB1 参数族、Per-LG `CODEGEN_INFO_PATH` 局部补丁与 Spill 门控 `HpcContext`。
5. **Stage 3（Orthogonal Crossover + Warm-Cache LOO + `C-X-C` Acceptance）**：同板 `Champ → Cand → Champ` 灰区复测 + 顺序 LOO 剥离零贡献旋钮，固化纯净 `pre_convert_champion`（导出 `<model>__e0`）；仅在显式开启 `--enable-post-fold` 时追加 Stage 3.5 导出独立 `<model>__e0_pfir`。
6. **Stage 4（Isolated `ako/e1-opt` Branch，可选）**：先跑秒级 3-Seed CPU `probe-e1 --isolate-by-prefix` 自动二分剔除敏感层，再凭 `BoundNumericalApproval` 执行整图验证并独立导出 `<model>__e1`（强制校验 `e1_latency_us < e0_latency_us - 2*noise_us`，严禁 E1 慢于 E0 倒挂入库）。

---

## 5. 统一全局资源调度层设计（`ako.fabric`）

### 5.1 统一编译调度平面（`CompileFabric`）

抽象统一的异步批调度接口 `CompileFabric.submit_wave(specs: Sequence[CompileJobSpec]) -> Sequence[CompileResult]`，内置三大执行器与统一卫生守卫：

| 执行器 | 适用负载 | 核心调度与容错机制 |
| :--- | :--- | :--- |
| **`AidiDualQueueExecutor`**（云端主力整图编译） | 单模型整图 Stage 1B/2/3/4 及 10～35 模型批量 Campaign | 正式收编 `aidi_queue_pool` v2：`elastic` + `project` 双队列按 `36C (≥75%)` / `55C (≤25%)` 整除打包防碎片；跨进程全局活跃作业账本防惊群；接入 `aidi_health_guard`（VictoriaMetrics 实际 CPU 利用率零误报真僵尸摘除 + HTTP API `job_cancel` 绕过 CLI 503）；支持挂载 `OE-bucket` 编译温缓存目录与自定义测试 `.whl` 预装；自动清理本地 `/tmp/job.tar.gz.enc*` |
| **`LsfBsubExecutor`**（内网集群整图编译） | 内网冻结 `hbdk4` 构建环境下的批量 Track A | 直接复用 `hbdk_agent_optimizer.build` 的 `bsub4` 槽位控制（`lsf_slots`、`max_lsf_jobs`、`ulimit -s 65536`）与单任务 `LsfTimeoutError (rc=124)` 隔离 |
| **`LocalWarmSliceExecutor`**（多机轻量快筛） | Pre-Convert `.bc` 扫描改写、单区 `hotspot-slice-loop`、`lit` Reproducer 验证 | 按 SSH ControlMaster 调度 `rtx5090` 容器 / `dev5090-034` / `bd4090` 空闲核，严格禁止在本地跑无缓存超大整图冷编译 |

**跨宿主机状态存储兼容（`DualModeStateStore`）**：针对 `dev5090-034` Python 缺失 `_sqlite3` 的现状，封装统一的事务型存储层——在具备 `_sqlite3` 的环境使用 SQLite WAL，在缺失 `_sqlite3` 的宿主机自动切换为带 `fcntl.flock` 排他锁 + 原子 `os.replace` + 增量 `ledger.ndjson` WAL 的 `FlockJsonStore`，保障多并发 Worker 零状态丢失。

### 5.2 统一板池互斥与自愈调度平面（`BoardFabric`）

彻底废除三套互不兼容的锁路径，建立跨 AKO 与 `hbdk_agent_optimizer` 的**唯一板池调度协议**：

1. **单一双层锁协议**：
   - **板端权威原子锁**：所有上板客户端（含通过 Adapter 接管的 `hbdk_agent_optimizer.locking.BoardLease`、`bpu-hwperf-analyzer`、`ako explore`）统一且唯一认领板端 `/tmp/.bpu_board_unified.lease`（JSON 含 `owner_host`、`pid`、`campaign_id`、`acquired_at`、`ttl_sec`）；
   - **宿主机公平优先级排队**：复用 `board_lock.py` 跨工单公平队列（单板排队上限 `<=2`，支持短时 `diagnose/C-X-C` 优先插队，严禁外层轮询进程自锁）。
2. **板卡物理画像感知路由**：
   - 自动读取 `board_pool.py` 实时探测的 7 板拓扑（6× J6P + 1× S6P）、`sysfs devfreq` 实时主频、ION 剩余内存、核心温度与**网口协商速率**（如对 `>250 MB` 大 HBM 自动降低百兆网口板 `.32.115` 的选板权重，优先分配千兆空闲板；`.6.101` 强制绑定 `/userdata/oe-skill-test`；共享板 `.61.25` / `.122.120` 强制 120s 空闲守卫）。
3. **BPU 异常熔断与掉板自动重定标（Auto-Failover & Re-Anchoring）**：
   - 当检测到 SSH 超时、BPU Error `557` 或内核 `bpu_hw_io` D-state 卡死时，自动将该板标为 `QUARANTINED` 隔离出池并写入诊断快照；
   - 当前锁死在该板的模型无需人工介入写迁移脚本：调度器自动从同芯片健康板池选取新板，**先自动在新板重测冻结的 `baseline.hbm` 与当前 `champion.hbm` 完成同源重锚定**，再无缝续跑待测候选臂，严格守住同板可比门禁。

### 5.3 统一配方 `ako-recipe-v2` 与 CAS 受控全局知识库（`KBFabric`）

1. **统一 `ako-recipe-v2` Schema（消灭 91.3% 手工 manifest 转译）**：
   - 保留 6 层 `topology_fingerprint`（Gate G3.5），新增 **微架构瓶颈特征向量 `bottleneck_profile`**（`conv_mac_share`、`sdpa_op_ratio`、`warp_launch_count`、`i16_op_ratio`、`l2m_quota_mb`、`core_num`），将跨模型匹配权重从字面模块名切换为“拓扑结构 + 瓶颈向量”，打通跨家族（BEV ↔ DT ↔ DiT/VLM）热启动；
   - `pipeline` 原生支持双执行引擎：`engine: "python_hbdk4"`（三段式 `equiv -> hpc_and_compile -> optional_post_fold`）与 `engine: "frozen_hbdk_opt"`（原生承载 `hbdk-agent-opt` 的 `hbdk_set_args`、`b30_opt`、`effective_env` 与 `DEV_SPLITINFO_PATH` sidecar）；
   - **工具链软迁移支持**：区分 `strict_repro_digest`（100% 字节级复现）与 `portable_env_replay`（编译器升级时自动调用 `CapabilityRegistry` 剥离不支持或已内化的开关，降级为需过快速对齐与同板重验的便携重放，不再一刀切报废全部历史配方）；
   - **生命周期字段**：新增 `status: active | superseded | deprecated` 与 `superseded_by`，新 Campaign（如 `perception15_nv12fix`）入库时自动将同模型旧配方标为 `superseded`，防止陈旧配方反向污染匹配排序。
2. **CAS 并发安全同步与数据卫生防火墙**：
   - `export-recipes` / `consolidate` 入库与 `sync-kb` 全面引入租约锁文件 + 基于 `prev_index_sha256` 的 Compare-And-Swap 增量条目合并（废除 `sync-kb push` 的裸 `tar` 全量覆写）；
   - `sync-kb` 默认排除历史 `kb_portal_r*.html`（仅同步 `index.json`、配方 YAML/资产与 `portal_latest.json`，将同步体积从 `80.9 MiB` 压回 `< 2 MiB`）；
   - 硬性拦截任何源路径位于 `/tmp`、`/var/folders`、`mock=True` 或缺少实板验收凭证的测试记录写入生产 `OE-bucket`。

---

## 6. 分阶段演进路线图与验收标准

> **实施阶段人类范围裁剪决策（Scope Refinement, 2026-12-28）**：
> 根据人类工程师明确指示：**“当前 AKO，不考虑多核方案，L2M 的编译参数也不作为搜索空间。”**
> 实施中已执行严格边界收敛：
> 1. 剔除多核切分探索（`A4 DEV_SPLITINFO_PATH` / 多核 SCG 旋钮 / `schedule-soc` 多核排布求解器），统一顶层 CLI 收敛为 7 个核心动作（`onboard | diagnose | explore | replay | consolidate | kb | gap-trackb`）；
> 2. 在 `substrate/agentic_hbdk_bridge.py`、`fabric/compile_fabric.py`、`l2_kb_advisor.py`、`recipe_matcher.py` 与 `deep_explore/runner.py` 全链路植入硬性契约锁 `enforce_locked_compile_contract()`，将 `max_l2m_size` / L2M 编译参数与核数严格锁定为基线契约并移出搜索空间。

本次架构升级在不破坏现有生产流水线与历史 `ako-recipe-v1` 配方兼容性的前提下，按 **4 个增量阶段** 落地：

- [x] **Phase 0 — 底座对齐、高危 Bug 止血与全局板锁/KB 净化**
  1. 将远端工作区的 `hbdk4_agent_optimizer` 升级对齐至 `v0.3.1`（`origin/develop @ 8f354c4`）；
  2. 修复 4 个实锤 Bug：`recipe_matcher.py` 补齐 `explicit_env` 热启动传递、`l2_kb_advisor.py` 移除误伤正则并接入 `is_card_eligible_for_tier()` + 挂入 `deep_explore/runner.py`、`compiler_gap_packager.py` 修正真实 C++ 源码路径并加存在性预检；
  3. 落地统一板端锁 `/tmp/.bpu_board_unified.lease` 桥接 `BoardLease`；非破坏性净化生产 KB 中 `/tmp` 测试污染 `pt-model__e0`（`quarantined_test`）与 E1 倒挂记录（`superseded`）。
- [x] **Phase 1 — `agentic_hbdk_bridge` 与 `CompileFabric` / `BoardFabric` 核心合龙**
  1. 实现 `substrate/agentic_hbdk_bridge.py` 对接 `I-1`（`alignment` + NV12/输出 FQ 自动修补 + 基线 L2M/核数硬锁）、`I-2`（CAPI `_get_env_var_list` + `CapabilityRegistry` 293 项自省）与 `I-3`（真实 `tmp_*_perf.json` 三账本替换 `_parse_static_l1_metrics` 空壳 + HPM `>1μs` 转移空泡）；
  2. 在 `ako.fabric` 落地原生 `AidiDualQueueExecutor`、`LsfBsubExecutor`、`DualModeStateStore`（兼容无 `_sqlite3` 节点）与掉板自动切板重测 `baseline/champion` 重定标，交付统一 `ako` CLI。
- [x] **Phase 2 — `ako-recipe-v2` 双引擎配方、跨家族瓶颈路由与 L2 自动蒸馏**
  1. 发布兼容 v1 的 `ako-recipe-v2` 双引擎格式（`python_hbdk4` + `frozen_hbdk_opt`）、微架构 `bottleneck_profile` 跨家族特征向量路由器与 CAS/flock 增量 `sync-kb`（排除 `kb_portal_r*.html`）；
  2. 按范围裁剪决策剔除多核 `A4` 与 `schedule-soc`，硬锁基线核数与基线 L2M；
  3. 打通编译崩溃/BPU 异常/精度违例/相对回退/LOO 证伪自动蒸馏为带类型化 `guard_rule` 的 L2 卡片闭环（`substrate/kb_distiller.py`）。
- [x] **Phase 3 — Track B 最小 `lit` 提取与双 `.whl` 回归流水线自动化**
  1. 实现 `ako gap-trackb`（`substrate/trackb_reproducer.py`）校验真实 HBDK4 C++ 源码锚点、自动生成权重脱敏 `lit` `.mlir` Reproducer，并输出 `rtx5090:~/hbdk_repo` 非 `b35ba` 增量双 `.whl` → `OE-bucket` → AIDI → 同板 3-Seed E0 回归计划。

### 核心量化验收指标 (Target KPIs)

| 指标项 | 当前基线 (`v3.5r2/v3.6`) | `AKO v4.0` 目标值 |
| :--- | :--- | :--- |
| **实战标准入口覆盖率（免手拷外围调度脚本）** | `13.4%` (`deep-explore` 原生 `0%`) | **`>= 95%`**（原生覆盖单模型与 35 模型 AIDI/LSF Campaign） |
| **Onboarding 参考 HBM 契约漏检返工率** | NV12 曾 `18/18` 事后重跑 | **`0%`**（Stage 0 Fail-Closed 审计 + NV12/FQ 自动修补） |
| **已验收模型自动入库率 & 陈旧配方淘汰** | 漏入库率 `65.6%–68.4%`（S6P `0` 条） | **`100%`** 收口自动入库 + 旧版自动标 `superseded` |
| **跨宿主机/跨工具抢板冲突数** | 3 套独立锁互不感知 | **`0`**（单一板端租约 + 掉板自动重测 baseline/champ 切板） |
| **L2 负向知识卡机器可执行拦截率** | `3.9%`（5/127 硬编码） | **`100%`** 新蒸馏负例具备类型化 `guard_rule` 并接入全阶段预筛 |
| **新增核心代码单测行覆盖率** | `87.0%` | **`>= 85%`**（`ruff` / `mypy` 零告警） |

## 人类工程师确认 (Human sign-off)

- [x] 确认分层定位：`hbdk4_agent_optimizer (v0.3.1+)` 作为 AKO 底层编译器能力 SDK（`I-1 ~ I-7` 接口），对外统一收敛至单一 `ako` 用户入口，消除双工具栈与双套脚本维护成本
- [x] 确认统一资源调度层（`ako.fabric`）：统一纳管 AIDI 双队列 / LSF `bsub4` / 本地热缓存编译、单一跨机板池原子锁与掉板自动重定标、以及兼容无 `_sqlite3` 节点的双模状态存储
- [x] 确认统一配方与知识闭环：升级兼容双引擎的 `ako-recipe-v2`（含瓶颈特征向量路由、`superseded` 生命周期与 CAS 同步），补齐 Pre-Convert NV12/FQ 自动对齐、多核 `A4` 及整车 `schedule-soc` MILP 排布
- [x] 确认演进节奏：批准按 `Phase 0（止血对齐与回灌 KB）-> Phase 1（Bridge 与 Fabric 合龙）-> Phase 2（v2 配方与多核/SoC 排布）-> Phase 3（Track B 自动化与编译器 C++ 根治）` 分阶段推进
<!-- 人类补充: -->
