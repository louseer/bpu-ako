---
name: bpu-ako-ab
description: >-
  地平线 BPU（J6P nash-p / J6H nash-h / J6M nash-m / S6P nash-starry-p）模型性能优化**唯一统一总入口（AKO v4.5）**：
  凡涉及模型性能优化、提速、降延迟、刷性能、编译优化、模型对齐重编、批量刷新优化/交付模型、端到端瓶颈分析+寻优、
  `deep-explore` 长时深度探索、Stage 3.5 Post-Fold IR（PFIR）、E0/E1 隔离寻优、Pre-Convert QAT `.bc` 图等价与
  `HpcContext` 片上驻留、编译器 Preset/旋钮与 `agentic HBDK`（Track A）底层桥接、全局配方 KB 四级路由/零 Agent 复现、
  单帧 DDR 访存优化、量产 `debug=False` 封板交付、以及挂接 `hviz-wallclock-progress` 静默定时刷新墙钟看板，
  均默认从本 Skill 进入并统一调度 AIDI 双 CPU 队列、15 板统一公平锁与全局配方 KB。
  硬性边界：单核默认（不考虑多核拆分方案）、L2M 编译参数严格锁死 Baseline（不纳入搜索空间）、永久禁用
  `DEV_B30_ENABLE_OUT_OF_ORDER_LOAD=1`、严禁在默认主干修改 post-convert `.bc`、严格坚守 E0（3-Seed `uint8` 0-byte）与独立 E1（`min_cos>=0.999`）门禁、最终交付必出 `debug=False` 并统计 HBM 体积（MB）。
  触发词：AKO、AKO4ALL、deep-explore、深度探索、长时优化、榨干算力、模型性能优化、模型提速、降延迟、刷性能、刷一下模型、编译优化、模型对齐重编、批量刷新优化模型、刷新交付模型、Track A 优化、agentic HBDK、ako fabric、scripts/ako、onboard、diagnose、explore、replay、consolidate、kb、gap-trackb、PFIR、post-fold、Stage 3.5、ir_knob_synthesizer、proxy_slice_screen、MAC 利用率、MAC 瀑布、单帧 DDR、debug=False 交付、hotspot-slice-loop、package-compiler-gaps、BPU 性能分析与优化、瓶颈分析、优化机会、AAE 偏斜、TAE 闲置、有效 TOPS、L1M/L2M 占用、E0/E1 分级优化、QAT bc 等价变换、HpcContext、编译器 Preset、微网格、上板延迟迭代、配方知识库、advise-kb、probe-e1、plan-balance-refine、match-recipe、export-recipes、register-recipe、kb-portal、sync-kb、挂墙钟进展。
  分流边界：仅快速初筛不进优化循环 → `hb-analyzer-performance`；仅独立上板测速/反汇编/离线 L2M What-If（不优化）→ `bpu-hwperf-analyzer`；仅显式运行底层 `hbdk-agent-opt` LSF / `hbdk-opt-diag` IR 诊断 / Track B C++ 移交 → `hbdk-model-opt`。
---

# bpu-ako-ab（AKO v4.5）：BPU 模型性能优化唯一统一总入口

> **为什么所有模型优化都统一从 AKO 进？**
> AKO v4.5 已将 **Pre-Convert 图等价（`bpu-qat-bc-equiv-opt`）**、**片上驻留与单图调度（`bpu-qat-bc-hpc-opt`）**、**`agentic HBDK` 底层编译寻优与诊断（`scripts/substrate/agentic_hbdk_bridge.py`）**、**可选 Stage 3.5 Post-Fold IR（`scripts/post_fold/`）**、**统一 `CompileFabric`（AIDI 双 CPU 队列 `36C/55C/110C` + 自动升配 96C `elastic` + `ulimit -s 65536`）**、**统一 `BoardFabric`（15 板画像 + 全局公平锁）**、**全局配方 KB（四级路由 + 零 Agent 复现）** 与 **定时刷新墙钟看板（`hviz-wallclock-progress`）** 融合为单一出口。人类工程师**无需再单独喊 Track A 或指定搜索轮数**，直接按目标启动 AKO 即可。

## 硬性搜索空间与工程边界（`scripts/ako_contracts.py` 单一事实源）

1. **单核默认，不考虑多核方案**：当前 AKO 一律按单核（`--cores 0`）执行与评估，不将多核拆分/多模型多核排布纳入搜索空间。
2. **L2M 编译参数严格锁死 Baseline**：`max_l2m_size` 自动继承 `--ref-hbm`（J6M 物理无 L2M 强制 `0` + `DEV_ENABLE_L2M_WEIGHT=0` + `MemorySpace.L1M`），**绝不作为编译搜索空间变量**；只读离线评估不同 L2M 配额带宽收益走 `bpu-hwperf-analyzer` What-If。
3. **7 项硬禁用 Env + 6 条互斥锁 + 永久移除乱序加载**：`DEV_B30_ENABLE_OUT_OF_ORDER_LOAD=1`（实证触发 BPU 557 / 死循环）、`HBDK_COMPRESS_ENABLE=1`、`COMPRESS_ENABLE=1`、`DEV_B30_ENABLE_VPU_PREFETCH=1`、`DEV_B30_ENABLE_VPU_PRELOAD=1`、`DEV_B30_TRANS_AAE_SHARE_PORT=0`、`HBDK_MIX_SOFTMAX_SPLIT_TAIL=1` 全部由 `ako_contracts.py` 硬阻断；19 个裸编译器变量 + 6 个前缀强制净化并哈希分桶。
4. **严禁污染 Pre-Convert 主干**：默认 Stage 0–3 仅改写 `convert()` 之前的 pre-convert QAT `.bc`（`hbir.*` + `qnt.*`），严禁触碰 post-convert `.bc`；Post-Fold IR 严格隔离至显式 opt-in 的 Stage 3.5（`--enable-post-fold`，独立 `e0_pfir` 轨道 + 子进程隔离 + Gate G3.8）。
5. **剖析 `debug=True`，最终交付封板必出 `debug=False`**：剖析/搜索阶段保留 `debug=True` 便于 1:1 ACU 反汇编归因；**所有确定交付的最终优化模型必须以 `debug=False` 重编交付**，并统计汇报 baseline 与优化交付模型的 HBM 文件体积（MB）及单帧 DDR 访存量（`MB/run`，`1 MB = 10⁶ B`）。
6. **高优 E0 → 隔离 E1 独立工作区/分支**：Phase-1 主干只验 E0（3-Seed `101,202,303` 全输出 `uint8` 0-byte N/N PASS）；E1 必须隔离至独立工作区或 `ako/e1-opt` 分支，单独建行验收（`min_cos >= 0.999`、不低于基线、相对 E0 最优净收益 `> 2×noise`）；E2/E3 永不交付；封板一致性以 SaturnV `hbm-compare` 为准（`0=禁发 / 1=通过 / 2=人工裁定`）。

---

## 人类工程师高频意图 → AKO 统一路由表

| 用户自然语言诉求（来自 034 实证场景） | AKO 统一执行路径 | 关键命令 / 配套 Skill |
|---|---|---|
| **只看瓶颈 / 量化配置剖析**（不改图） | 只读准入审计 + 三账本/HPM/MAC 瀑布 + PV/全图量化分布 | `scripts/ako onboard` + `scripts/ako diagnose`（必要时辅以 `bpu-hwperf-analyzer`） |
| **标准单模型优化 / 刷性能**（`.bc` + `ref.hbm` 或 PyTorch/ONNX） | KB 四级路由查重 → 未命中则进 E0 主干（`d→b→c` + 切片→整图） | `scripts/ako onboard` → `scripts/ako match-recipe` → `scripts/ako explore` |
| **榨干算力 / 深度探索 + PFIR + E1**（无需人工指定轮数或喊 Track A） | 统一规划 E0 `deep-explore`（Stage 0→1A→1B→2→3）→ 基于 E0 冠军跑 Stage 3.5 PFIR → 独立 E1 工作区跑 Stage 4 | `scripts/ako explore --compile-fabric aidi [--enable-post-fold] [--enable-e1-stage]` |
| **软件包批量刷新 / 同结构重训复现**（`dailytest-*` / `ota2.x`） | Tier-0/1 零 Agent 确定性复现（Gate G1–G4 + G3.5 拓扑防呆）；若结构漂移（exit 7，如 `split3`）自动转 Tier-2/3 重新探索 | `scripts/ako match-recipe` → `scripts/ako replay`（漂移则 `--seed-recipe` 热启动） |
| **量产封板 `debug=False` 重编 + 交付** | 对冠军以 `debug=False` 走 AIDI 重编，报延迟、单帧 DDR、HBM 体积（MB），过 SaturnV `hbm-compare`，入全局 KB | AIDI 编译 → `bpu-hwperf-analyzer` → `scripts/ako consolidate` / `register-recipe` |
| **长时任务挂定时刷新墙钟看板**（防群聊刷屏） | 启动后端每 10 min 静默刷新 + 前端自动追新的永久 `hviz` 链接，含甘特图/延迟轨迹/单帧 DDR/E0·E1·PFIR 台账 | `hviz-wallclock-progress`：`wallclock_cli.py start`（长会话不隔夜，靠 SQLite WAL + 墙钟跨会话衔接） |
| **编译器缺口反哺 / 底层 Pass 研究** | 打包未勾选 Harness spec 或最小 `lit` 复现；仅显式跑底层 `hbdk-agent-opt` LSF/IR 诊断时转 `hbdk-model-opt` | `scripts/ako package-compiler-gaps` / `scripts/ako gap-trackb` |

---

## 统一架构与组件分工

| 组件 / Skill | 角色 | 边界说明 |
|---|---|---|
| **`bpu-ako-ab`**（总入口，`scripts/ako`） | **模型优化唯一总入口**：统一编排 7 大 v4 动词 + 16 个兼容子命令、7 阶段 `deep-explore`、三道门禁（`CORR/NOISE/HACK`）、双轨 E0/E1、全局 KB 与双 HTML 交付 | 统筹全局调度与契约（`ako_contracts.py`）；内部桥接 `agentic HBDK` 底层 |
| **`bpu-qat-bc-equiv-opt`**（内部 `d` 层） | Pre-Convert QAT `.bc` 代数等价改图：E0（`E-REDUND`/`E-CSE`/`E-FUSE`/6 项 BEV 模式含 `E-WARP-BATCH`/2 项 MAC 塑形）+ opt-in E1（`E1-COMMUTE`/`E1-RMSNORM`/`E1-MIXED-FUSE`/`E-POSTNORM-F16`） | 仅改 `convert()` 前 `hbir.*`+`qnt.*`，零 `HpcContext` |
| **`bpu-qat-bc-hpc-opt`**（内部 `b/c` 层） | 片上驻留 `HpcContext`（`in_layout=LsAny`、`tiling=[(1,1)]`、8 MiB/6 MiB L1M 闭环、7 硬禁区 + Law 7）+ Warm-Cache 单图调度 + 全图 `loo-ablate` | 锁死 Baseline L2M；严禁碰 post-convert `.bc` |
| **`bpu-hwperf-analyzer`**（实测与剖析底座） | 15 板池（`--board auto`）+ `board_lock.py` 全局公平锁、实时主频、1:1 B30 ACU/VPU 反汇编（支持 `debug=False` VPU/VAE GOPS）、三档守恒 MAC 瀑布、离线 L2M What-If 与四账合一 HTML | 只做独立实测/反汇编/L2M 测算时直接调用；优化任务由 AKO 内部调用 |
| **`hviz-wallclock-progress`**（墙钟看板） | 永久 `_wallclock_latest.html` + 后端每 10 min 静默守护 + 前端自动追新 + 单帧 DDR 对比 | 长时 AKO 任务开工即挂接，杜绝 IM 定时刷屏 |
| **`aidi-inf-cli`**（编译队列与存储） | AIDI 双 CPU 队列池（`elastic` 96C 优先 / `project` 111C，`36C/55C/110C` 装箱 + 预测超时强升 96C）与 OE-bucket `dmpv2://` | 一切整图编译（基线/候选/回填/终验/`debug=False`）强制走队列 |
| **`hbdk-model-opt`**（底层专职协作） | 底层 `hbdk-agent-opt` 独立 LSF 批量、交互式 `hbdk-opt-diag`/`hbdk-kb` 与 Track B `export-guide` | **非默认模型优化入口**；若独立产出胜者必须 `register-recipe` 回 AKO 全局 KB |

---

## 统一 CLI（`scripts/ako`）与 7 阶段 `deep-explore`

```bash
AKO=~/.claude/skills/bpu-ako-ab/scripts/ako

# 1. 准入审计 + KB 四级路由 + 自动选板（不创建工作区）
"$AKO" onboard --bc /path/to/model_qat.bc --ref-hbm /path/to/ref.hbm --march nash-p

# 2. 只读微架构诊断（三账本 DDR/L2M/Off-L1 + HPM >1μs 空泡 + 293 项编译器可见性 + L2 建议）
"$AKO" diagnose --workspace "$E" --perf-json build/baseline_*/decoded/r3/*.json --occ-json build/baseline_*/occ_baseline.json

# 3. 统一深度探索（SQLite WAL 断点续跑 + 4D 帕累托 + SHA 去重 + 瀑布加权 UCB1 + 正交 Crossover + LOO + C-X-C 复测）
#    - 默认跑 Stage 0(BASE) -> 1A(d层Equiv) -> 1B(Preset微网格) -> 2(UCB1微架构旋钮+ir_knob_synthesizer) -> 3(Crossover+LOO)
#    - 加 --enable-post-fold 在 E0 冠军上独立跑 Stage 3.5 PFIR (PF-M1 / PF-P7A / PF-H1)
#    - 加 --enable-e1-stage 在独立工作区/分支跑 Stage 4 E1 (先 probe-e1 预筛 + 自适应 3/5-Seed 漂移取证)
"$AKO" explore --workspace "$E" --compile-fabric aidi --budget-hours 12

# 4. 零 Agent 确定性复现（Gate G1 宿主净化 -> G2 清单 -> G3 工具链 -> G3.5 6层拓扑防呆 -> G3.8 PFIR -> G4 输出 SHA）
"$AKO" replay --recipe ~/.ako/recipes_kb/<model>__e0.yaml --bc /path/to/new_qat.bc --out ./out/model.hbm

# 5. 胜者蒸馏 L2 知识卡 + 合入全局 KB + 刷新 kb_portal_latest.html（封板硬门禁）
"$AKO" consolidate --workspace "$E" --tier accepted --merge
#    （自定义/AIDI 工作区标准入库："$AKO" register-recipe --manifest ./state/recipe_manifest.json）

# 6. 全局 KB 运维与 Track-B 编译器缺口打包
"$AKO" kb status | sanitize | sync | refresh-runtime
"$AKO" package-compiler-gaps --workspace "$E"   # 生成未勾选 .harness spec（走 harness-hviz-sync 人工签核）
"$AKO" gap-trackb --workspace "$E"              # C++ anchor 检查 + 最小 lit 复现
```

> 全部 16 个原有 `ako_unified_driver.py` 子命令（`triage`、`plan-qat-bc`、`plan-balance-refine`、`advise-kb`、`probe-e1`、`init-e1-branch`、`apply-step`、`report`、`export-recipes`、`register-recipe`、`match-recipe`、`sync-kb`、`kb-portal`、`deep-explore`、`hotspot-slice-loop`、`package-compiler-gaps`）均通过 `scripts/ako` 100% 透传兼容。

---

## 标准执行闭环（Stage 0 → 终验交付）

1. **Stage 0 前置对齐与工作区冻结**：
   - 先用 ≤5 行说明所用 Skill、执行路径与验收门禁（单核、Baseline L2M 锁定、E0/E1 门禁、剖析 `debug=True` → 终验 `debug=False`）；
   - 创建飞书增量进度文档（立即转 owner 给发起人），长时任务立即通过 `hviz-wallclock-progress` 挂起 10 分钟静默定时刷新看板，汇报永久链接；
   - 先跑 `"$AKO" match-recipe` 走四级漏斗（Tier 0 `STRICT_REPRO` / Tier 1 `RETRAIN_REPLAY` / Tier 2 `WARM_START_AKO` / Tier 3 `COLD_START_AKO`），避免重复冷搜；
   - 初始化标准工作区时优先 `--board auto`（`board_pool.py` 15 板自动择优）并 `--lock-shared` 冻结 `MANIFEST.sha256`：
     ```bash
     python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
       --dir "$E" --name <exp> --backend qat_bc \
       --qat-bc /path/to/model_qat.bc --ref-hbm /path/to/deploy_ref.hbm \
       --recipe-kb auto --board auto --chip J6P --probe-live-freq --cores 0 \
       --runner-dir <runner_dir> --compile-jobs 16 --require-e0-bitwise
     ```
2. **Stage 1 同源基线**：同源 `.bc` + 同工具链 + 同板（`board_lock.py` 全局公平锁）+ 3-Seed（`101,202,303`）+ 1 预热 + 5 次 `hwperf` 中位数，产出 `occ.json`、MAC 瀑布与单帧 DDR 基线；基线不可复现绝不进寻优。
3. **Stage 2–3 自主寻优与轮末决策门**：
   - 单变量推进（`qat_bc`: `d → b → c`；`pytorch`: `a → b → c → d`），配合 `proxy_slice_screen.py` 2-block 同质切片先验与 `ir_knob_synthesizer.py` 自动旋钮综合；全图回填强制开 Warm-Cache `--cache-dir` + `loo-ablate` 边际裁决，同 SHA HBM 不重上板；
   - 连续 3 次无 `CANDIDATE` 或同机制连续 2 次门禁失败立即止损换轴；每大轮结束汇总「机会 × 手段」矩阵并停下征询用户是否续跑 `R+1` 轮（绝不无限烧预算）；
   - E0 封板打标 `ako-e0-sealed` 后，再按需在 E0 冠军上跑 Stage 3.5 PFIR（`--enable-post-fold`）及独立工作区/分支跑 Stage 4 E1（`probe-e1 --isolate-by-prefix` → `--enable-e1-stage`）。
4. **Stage 4 量产 `debug=False` 交付、入库 KB 与双 HTML**：
   - 对验收胜者以 `debug=False` 经 AIDI 队列重编最终交付 HBM，同板 1+5 `hwperf` + 10 次纯计时复核，统计并披露 **延迟、单帧 DDR（`MB/run`）、Baseline vs 优化 HBM 体积（MB）** 与 **SaturnV `hbm-compare`** 结论；
   - 强制运行 `"$AKO" consolidate --workspace "$E" --tier accepted --merge`（或 `register-recipe`）将 E0/E1 胜者写入全局共享 KB 并刷新 `kb_portal_latest.html`；
   - 产出并全量校验两份自包含 HTML（四账合一微架构剖析 HTML + 8 章节 AKO 总结报告 HTML）与墙钟终态快照（`wallclock_cli.py stop`），归档至 `OE-bucket` / `saturn_v_dev` 并附 `DELIVERY_MANIFEST.txt` 与 `source_url` 溯源。

---

## 参考文档与核心脚本索引

| 路径 | 作用 |
|---|---|
| `scripts/ako` & `scripts/v4_cli_commands.py` | AKO v4.5 统一顶层 CLI（7 大 v4 动词 + 16 个兼容子命令） |
| `scripts/ako_contracts.py` | 单一事实源（7 硬禁用 env、数值安全边界、单核/Baseline-L2M 锁定、芯片/march 映射、`safe_under` 路径沙箱） |
| `scripts/deep_explore/` | 7 阶段自主寻优引擎（SQLite WAL、4D 帕累托、UCB1、Crossover+LOO、C-X-C 同板复测） |
| `scripts/compiler_presets.py` & `scripts/ir_knob_synthesizer.py` | B1/B1.5/B2/B3 分层 Preset、6 条成对互斥锁、`.so` 探测、FFN `split_k`/SDPA 旋钮自动综合 |
| `scripts/proxy_slice_screen.py` & `scripts/summarize_opportunities.py` | 2-block 同质代理切片预筛与 7 类瓶颈机会识别（含 `TAE-cliff-0tops` 与 `AAE-skew`） |
| `scripts/post_fold/` | 可选 Stage 3.5 Post-Fold IR 引擎（`PF-M1`/`PF-P7A`/`PF-H1`、子进程隔离、三大负向守卫、Gate G3.8） |
| `scripts/substrate/` & `scripts/fabric/` | `agentic HBDK` 底层桥接、L2 知识蒸馏、Track-B `lit` 复现、AIDI/LSF/Local 编译与 15 板统一调度 |
| `scripts/export_recipes.py` / `repro_runner.py` / `recipe_matcher.py` / `build_kb_portal.py` | 零 Agent 复现包导出（G1–G5）、4 层路由漏斗、6 层拓扑指纹与交互式 `kb_portal` |
| `scripts/check_gates.py` / `init_workspace.py` / `build_ako_summary_report.py` | 三道门禁（`CORR/NOISE/HACK`）、工作区冻结与 8 章节总结报告 |
| `references/{ab-playbook,candidate-register,equivalence-gate,loop-and-gates,report-writing-guide,aidi-setup}.md` | 详细门禁合同、机会×手段路由、切片阶梯与报告规范 |
