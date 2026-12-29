---
name: bpu-ako-ab
description: 'BPU 性能分析与优化总入口（AKO，v3.5r2 正交 MAC 瀑布 + 长时 `deep-explore` 引擎 + 四组件解耦 + 编译器 Preset/互斥锁/裸变量分桶 + 安全 MAC 塑形 + L2 守卫 + 全局配方 KB）：拿到模型（PyTorch 源码或 pre-convert QAT `.bc` / `.hbm`）要做性能分析并优化，尤其是需要长时运行深度探索压榨每一滴 MAC 算力时从本 skill 启动。支持：(1) 三档量化（int8/i16f/i16fw）精确守恒 MAC 效率损耗瀑布（`mac_efficiency_waterfall.py`）；(2) `deep-explore` 多阶段自主寻优（Stage 1A 锁定 d 层 -> Stage 1B Preset 微网格 + SHA 去重/4D 帕累托过滤 -> Stage 2 瀑布加权 UCB1 -> Stage 3 正交 Crossover + 顺序 LOO 消融 + 同板 C-X-C 复测 + SQLite WAL 断点续跑 + 交互式 hviz 看板）；(3) `E-TOKEN-2D-BALANCE` / `E-CHANNEL-PAD-ALIGN` 算术塑形、`hotspot-slice-loop` 单区增量热缓存验证、`package-compiler-gaps` 自动生成未勾选 feature-flow spec；(4) 严格坚守 E0（0-Byte Bit-Exact，3-Seed 101/202/303）与独立 `ako/e1-opt` 分支 E1（`min_cos>=0.999`）门禁、严禁碰 post-convert `.bc`、默认锁死 Baseline L2M。触发词：AKO、AKO4ALL、deep-explore、深度探索、长时优化、榨干算力、MAC 利用率、MAC 瀑布、hotspot-slice-loop、package-compiler-gaps、BPU 性能分析与优化、瓶颈分析、优化机会、AAE 偏斜、TAE 闲置、有效 TOPS、L1M/L2M 占用、E0/E1 分级优化、QAT bc 等价变换、HpcContext、编译器 Preset、微网格、上板延迟迭代、配方知识库、advise-kb、probe-e1、plan-balance-refine、match-recipe、export-recipes、register-recipe、kb-portal、sync-kb。只做快速初筛走 `hb-analyzer-performance`；只做上板测速与剖析走 `bpu-hwperf-analyzer`。'
---

# bpu-ako-ab（AKO v4.0）：统一入口 × `agentic HBDK` 底层桥接 × `ako.fabric` 全局资源调度

> **AKO v4.0 架构与搜索空间硬约束**：
> - **统一顶层 CLI（`scripts/ako`）**：提供 `onboard | diagnose | explore | replay | consolidate | kb | gap-trackb` 七大内聚动作，100% 向后兼容原有 `ako_unified_driver.py` 全部子命令；
> - **底层桥接（`scripts/substrate/`）**：对接 `hbdk_agent_optimizer >= 0.3.1`（IO/NV12 `image_preprocess` / 输出 FQ 静态审计、CAPI `_get_env_var_list` + 293 项可见性自省、三账本 `DDR/L2M/Off-L1` 与 HPM `>1μs` 转移空泡、5 类负向/故障自动蒸馏、Track-B 最小 `lit` 提取）；
> - **资源调度层（`scripts/fabric/`）**：统一 `CompileFabric`（`aidi` 双队列 `36C/55C` 打包 + VictoriaMetrics 零误报防僵尸 / `lsf` / `local`）、`BoardFabric`（单一 `/tmp/.bpu_board_unified.lease` 租约 + `BoardLease` 桥接、15 板画像选板（8×J6P + 3×J6H + 3×J6M + 1×S6P）、BPU 557 熔断与掉板自动切板重测 `baseline/champion` 重定标）与 `DualModeStateStore`（SQLite WAL + `fcntl.flock`/`ledger.ndjson`）；
> - **搜索空间硬边界**：**不考虑多核拆分/多模型多核排布方案；L2M 编译参数（`max_l2m_size`）严格锁死为基线契约，绝不作为搜索空间变量**。

本 Skill 是地平线 BPU（J6P `nash-p` / J6H `nash-h`（`b30h` / B30PA 3 核） / J6M `nash-m` / `b30g2` / `B30GA` / S6P `nash-starry-p`）模型**性能分析与迭代优化的总入口**：融合 AKO4ALL 门禁纪律、**三档量化精确守恒 MAC 损耗瀑布（`mac_efficiency_waterfall.py`）**、**`deep-explore` 长时自主多阶段寻优引擎（SQLite WAL 断点续跑 + 4D 帕累托过滤 + 同板 `C-X-C` 配对复测 + 瀑布加权 UCB1 + 正交 Crossover + 并行 LOO 消融）**、**编译器 `explicit_env` 六套 Preset（含 `PAIRWISE_MUTEX_RULES` 互斥锁、`KNOWN_BARE_COMPILER_ENVS` 裸变量清洗/缓存分桶与 `.so` 二进制探测）**、**安全 MAC 算术塑形（`E-TOKEN-2D-BALANCE` / `E-CHANNEL-PAD-ALIGN`）+ 单区增量热缓存切片验证（`hotspot-slice-loop`）+ 编译器 Gap 自动打包（`package-compiler-gaps`）**，以及 **Gate G3.5 6 层 MLIR 拓扑防呆 × 全局共享多模型配方知识库（`export-recipes` / `match-recipe` / `sync-kb` / `kb-portal`）**。

> - **只做快速初筛**（不进优化循环）→ 直接走 `hb-analyzer-performance`；
> - **只做上板测速、hwperf 解码、1μs L1M/L2M 活区与四账合一报告** → 直接走 `bpu-hwperf-analyzer`；
> - **要做端到端性能分析与迭代优化** → 从本 Skill 启动（支持 `--backend pytorch` 与 `--backend qat_bc` 双后端）。

## 主流程总览：两层循环 + E0/E1 双轨

```text
[阶段 0] 准备（先方法后长任务：5 行说明技能/流程/门禁；多核显式询问；开工建飞书进度文档；init_workspace + --lock-shared）
   ↓
[阶段 1] 建立基线（同源/同版本/同板/同 seed；1+5 hwperf 中位数 + prof.txt + occ.json + raw timeline；追加进度文档「基线」章）
   ↓
┌─ 外层循环（第 R 轮）：识别优化机会（scripts/summarize_opportunities.py / ako_unified_driver.py triage）
│   1) TAE-idle          — TAE 闲置比例过高（扫 TAE gap >=30 us、<200 us 聚类，按 idle × 并发忙碌排序）
│   2) TAE-efficiency    — TAE 忙但有效 TOPS 低（按 module 查 ops / TAE time）
│   3) memory-occupancy  — 访存高但 8 MiB L1M / L2M 活区占用率低或 Spill 高（occ.json + DDR 5 分类 + load_ratio）
│   4) pipeline / other  — TRANS / LDDR / STORE / VAE / VPU 失衡、流水线气泡、接口转换或 CPU hbtl 回退
│   → 按「预计收益 × 置信度 ÷ 成本」排序写入 Opportunity Register（O-R<R>-01...），追加进度文档「优化机会」章
│   ↓
│  内层循环（对每个机会单变量逐层尝试；主干 Phase-1 仅跑 E0 0-Byte，E1 后置至 Phase-2 `ako/e1-opt` 分支）：
│   a. PyTorch 源码等价变换（有源码且允许重导出时：`solution/model_patch.py`，无源码则写明跳过）
│   b. 编译选项（`solution/compile_opts.json`：`enable_hpc=True` + 单点 `max_layer_group_size=60`；L2M 默认锁死与 Baseline 等同）
│   c. HpcContext（`bpu-qat-bc-hpc-opt` v3.6：`in_layout=LsAny` + `out_layout=Ls16WxC` + `tiling=[[1,1]]` + 8 MiB L1M-First + Law 7 `BARRIER_RISK_OVERLAP` 细粒度分块）
│   d. 修改 Pre-Convert BC 序列（`bpu-qat-bc-equiv-opt`：E0 `E-REDUND`/`E-CSE`/`E-FUSE`/`bc_patch.py`；严禁碰 `convert()` 后 `.bc`！）
│   e. 切片先验（L0→L1 筛选过门禁且 >2×噪声）→ 整图回填（L3 Warm-Cache 整编 + `loo-ablate` + 3-Seed + 双指标验收）
│   → 每次尝试立刻登记 Candidate Register / Negative Results 并 git commit；获得正向结果即追加进度文档章节
│   ↓（当前轮机会的 a/b/c/d 均已尝试或不适用）
└─ 轮末决策门：汇总「机会 × 手段」矩阵与当前总收益汇报用户，询问是否开启第 R+1 轮外层再识别（绝不自行无限循环）
   ↓（E0 主干封板 tag `ako-e0-sealed` → 可选 Phase-2 `init-e1-branch` 在 `ako/e1-opt` 验证 E1 → 阶段 4 终验与双 HTML 交付）
```

> **双后端内层默认顺序提示（AKO v3.4）**：
> - **`--backend pytorch`**（有 PyTorch 源码）：按 `a → b → c → d`（配 `e` 切片→整图）推进；
> - **`--backend qat_bc`**（仅有 pre-convert QAT `.bc`，无源码跳过 `a`）：优先 **`d`（`BC_EQUIV`：内置 E-BEV 5 通用模式 + E-REDUND/E-CSE → E-FUSE）→ `b`（编译器 Preset `B1 / B1+B2+B3_gated` + `lg×balance` 微网格，`local` 4 步 / `aidi` Wave A + 条件 Wave B）→ `c`（Spill 门控 `HpcContext`，仅对高激活溢出或 `--force-hpc` 启用 Top-2 非 `BARRIER_RISK_OVERLAP` 区域）**。全流程自动受 Layer-2 知识卡片负向规则守卫过滤（`blocked_by_guards`）。

## 四组件解耦职责边界

| Skill / 层级 | 职责定位 | 操作范围与硬边界 |
|---|---|---|
| **`bpu-ako-ab`**（入口 / `a, b, e`） | 两层循环总控、外层四类机会识别（`triage`）、Opportunity/Candidate/Negative 台账、工作区只读锁（`MANIFEST.sha256`）、三道门禁（`CORR/NOISE/HACK`）、双轨 E0→E1 分支编排与双 HTML 终验报告 | `solution/{model_patch.py, compile_opts.json}` 与全流程门禁；不重复实现 `.bc` 编辑器 |
| **`bpu-qat-bc-equiv-opt`**（`d` 层 `BC_EQUIV`） | **免 Export Pre-Convert QAT `.bc` 代数等价图变换**：Phase-1 E0（`E-REDUND`/`E-CSE`/`E-FUSE`/`bc_patch.py`）+ Phase-2 `ako/e1-opt` E1（`E1-COMMUTE`/`E1-RMSNORM`/`E1-MIXED-FUSE`） | 仅改 `convert()` 之前的 `hbir.*` + `qnt.*`，零 `HpcContext`，严禁碰 post-convert `.bc` |
| **`bpu-qat-bc-hpc-opt` v3.6**（`c, b` 层 `BC_HPC`） | **片上存储驻留 `HpcContext` 与单图调度**：8 MiB L1M-First、`in_layout=LsAny` + `tiling=[[1,1]]`、`--ref-hbm` IO/Debug/Baseline-L2M 锁定、Warm-Cache-First 单点 `lg=60`、OS-fd Compiler Remarks、Law 7 `BARRIER_RISK_OVERLAP` 与 `loo-ablate` | 仅改 pre-convert QAT `.bc` → 单入口 `.hbm`（已移除 `.hbo` 分段；默认不搜 L2M；严禁碰 post-convert `.bc`） |
| **`bpu-hwperf-analyzer`**（分析与实测底座） | 15 板安全上板（8×J6P + 3×J6H + 3×J6M + 1×S6P，含共享板 120s 空闲守卫）、动态主频采集、有效带宽/双分母 TOPS、1:1 ACU 1μs L1M/L2M 活区水位 + DDR 5 分类 Spill、单文件 All-in-One 交互 HTML | `HBM -> hwperf + occ.json + 四账合一 HTML`（只做初筛时可前置调用 `hb-analyzer-performance`） |

## 进度汇报纪律（飞书增量追加）

1. **开工即建进度报告**：优化任务启动时，先创建对应的飞书进度文档（使用 `lark-doc`）并立刻把文档链接汇报给用户，同时将 URL 记入 `plan.json`（`progress_doc_url`）与 `ITERATIONS.md`。
2. **先方法后长任务**：开工先用不超过 5 行说明所用技能、两层循环方案、多核确认与验收门禁，再启动耗时编译/上板。
3. **阶段进展即追加章节（追加不覆盖）**：每当完成以下节点之一，立即在飞书进度文档末尾追加对应章节，严禁覆盖历史，负结果与拦截同样保留：
   - 阶段 1「建立基线完成」；
   - 阶段 2「第 R 轮优化机会识别完成（Opportunity Register）」；
   - 阶段 3「内层优化尝试取得正向结果（门禁 PASS 且 `> 2×noise`）」；
   - 阶段 3e「整图回填验证完成」；
   - 阶段 4「第 R 轮总结（机会 × 手段矩阵 + 是否开 R+1 轮）」与「最终验收」。
4. **每节必含要素**：阶段名、指标前值 → 后值（**所有数字标 `[measured]` / `[estimated]` / `[unproven]`**）、门禁结论（`CORR/NOISE/HACK`）、编译 Provenance（`fresh|prebuilt`、命令、HBM SHA-256）、OE-bucket/`hviz` 证据链接与下一步行动。

---

## 完整执行手册（阶段 0 → 阶段 4）

### 阶段 0：准备、多核决策门与工作区冻结

1. **显式确认要素**：目标模型产物（PyTorch 源码 / pre-convert QAT `.bc` / 参考 `.hbm`）、授权板卡、**多核决策门**（多核拆分绝不预设，新场景启动时显式询问用户是否允许改变核数）、时间预算（默认 `24 h`）、是否允许改接口（默认 `False`）与等价轨道（默认高优 E0 → 后置独立 E1）。
2. **工作区初始化与只读锁**：

```bash
E=~/ako/<exp>
# 模式 A：PyTorch 后端（a/b/c/d 全层）
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
  --dir "$E" --name <exp> --backend pytorch \
  --board 10.64.61.147 --chip J6P --probe-live-freq --cores 0,1 \
  --runner-dir <runner_dir> --compile-jobs 32 \
  --defined-bytes <B> --total-macs <M>

# 模式 B：免重导出 pre-convert QAT .bc 后端（d -> c -> b 解耦流水线；支持 --seed-recipe / --recipe-kb 热启动）
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
  --dir "$E" --name <exp_qat> --backend qat_bc \
  --qat-bc /path/to/model_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --recipe-kb /path/to/recipes_kb \
  --board 10.68.6.101 --chip J6P --probe-live-freq --cores 0 \
  --runner-dir <runner_dir> --compile-jobs 16 --require-e0-bitwise

# 填好 shared/workloads/iface_spec.json 与 shared/reference/reference_runner.py 后锁定
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py --dir "$E" --lock-shared
```

### 阶段 1：建立同源可复现基线

```bash
cd "$E"
bash scripts/bench.sh baseline
git add -A && git commit -m "chore: [iter 0] baseline"
```

- 确认同源模型、同 HBDK 版本、同板、同默认 `eval_seed=101`（3-Seed `101,202,303`）；基线不可复现先修测量，绝不进入优化；
- 调用 `bpu-hwperf-analyzer` 生成基线 `occ.json`（L1M/L2M 活区水位 + DDR 5 分类）与 raw timeline；在 `ITERATIONS.md` 记录基线编译 Provenance 与 HBM SHA-256，并在飞书进度文档追加「基线」章节。

### 阶段 2：外层循环（第 R 轮）—— 四类瓶颈机会识别（`triage`）

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 1. 自动识别五类瓶颈机会（AAE-skew / TAE-idle / TAE-efficiency / memory-occupancy / pipeline，按 exposed_us 排序并附 L2 知识卡片）
python3 "$D" triage --workspace . --round 1 \
  --decoded-json build/baseline_*/decoded/r3/*.json \
  --occ-json build/baseline_*/occ_baseline.json \
  --append-iterations

# 2. qat_bc 后端：联合扫描 bpu-qat-bc-equiv-opt (d) 与 bpu-qat-bc-hpc-opt (b/c)，自动加载 L2 负向守卫
#    产出 Phase-1 纯 E0 主干队列 state/qat_bc_candidates.json（顺序 d -> b -> c）+ Phase-2 独立 E1 预规划
#    传 --compile-mode aidi 时额外输出 state/aidi_microgrid_wave.json（6-7 臂并行 Wave A）
python3 "$D" plan-qat-bc --workspace . \
  --perf-json build/baseline_*/decoded/r3/*.json \
  --occ-json build/baseline_*/occ_baseline.json \
  --compile-mode local --compiler-presets auto --sweep-balance 100,90

# 2b. 若 Wave A / local 微网格中 bal=90 相对 bal=100 净胜 > 2*noise，触发 Wave B 局部精搜 {85,88,91,92}：
python3 "$D" plan-balance-refine --workspace . --bal100-us <us100> --bal90-us <us90> --noise-us <noise>

# 2c. 独立查询 Layer-2 知识卡片推荐与可执行负向守卫规则：
python3 "$D" advise-kb --workspace . --model <model_name> --bottlenecks AAE-skew,TAE-idle
```

机会表字段规范与四类瓶颈路由详见 [`references/candidate-register.md`](references/candidate-register.md) 与 [`references/ab-playbook.md`](references/ab-playbook.md)。完成后在飞书进度文档追加「优化机会（第 R 轮）」章节。

### 阶段 3：内层循环 —— 单变量逐层尝试（`a/b/c/d` + `e` 切片先验→整图回填）

#### Phase-1（高优主干）：纯 E0（`0-byte Bit-Exact`）迭代与封板

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 1. 按 Opportunity Register 逐项单变量应用候选（L0/L1 切片先验通过后再回填 L3 整图）
python3 "$D" apply-step --workspace . --step 1
bash scripts/bench.sh iter-1
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --require-e0-bitwise

# 2. 立刻记账（Candidate Register / Negative Results）并 commit；无增益立刻回退：
#    git checkout <best_e0_sha> -- solution/

# 3. 批末复核、主干 E0 封板与强制写入全局 KB（reshuffle 新 seed + final +10 次纯计时）
git checkout <best_e0_sha> -- solution/
bash scripts/bench.sh reshuffle
bash scripts/bench.sh final
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --require-e0-bitwise
git add -A && git commit -m "feat: seal E0 0-byte winner"
git tag -f ako-e0-sealed
# [硬门禁] E0 实板验收通过后必须立即合入全局共享 KB 并自动重建 kb_portal.html：
# - 标准工作区：python3 "$D" export-recipes --workspace . --tier accepted --merge
# - AIDI 队列 / hbdk-model-opt 自定义工作区：python3 "$D" register-recipe --manifest ./state/e0_recipe_manifest.json
```

- **停止与切换规则**：每轮只改一个变量、只动一个层级；**连续 3 次无 `CANDIDATE`** 或 **同一机制连续 2 次门禁失败** 或达到 **24 h 预算** 立即停止该轴，重读 `prof.txt` / `shared/floor.json` 换层级或换机会（目标指标四象限 `moved/flat/wrong way` 见 [`references/loop-and-gates.md`](references/loop-and-gates.md)）。
- **整图回填硬门禁（`e` 层）**：强制开启 `--cache-dir` Warm-Cache-First 与 `--ref-hbm` 契约/Baseline-L2M 锁定，验 `0 CPU hbtl`、`unknown_location == 0`、3-Seed E0、段内指标 + 端到端延迟双达标，多区域组合须经 `apply_full_recipe.py loo-ablate` 边际裁决。

#### Phase-2（后置可选）：独立 E1 数学等价验证迭代分支（`ako/e1-opt`）

主干 E0 封板（自动打标 `ako-e0-sealed`）后，才可进入独立分支探索 **E1 数学等价变换**（`E1-COMMUTE` / `E1-RMSNORM` / `E1-MIXED-FUSE` 或 PyTorch 数学等价重写），主干 E0 产物保持 100% 纯净不污染：

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 0. 编译前先跑 3-Seed CPU HBIR E1 分支敏感度预筛（秒级剪枝有毒分支，生成 state/e1_safe_equiv_spec.json）：
python3 "$D" probe-e1 --workspace . --isolate-by-prefix

python3 "$D" init-e1-branch --workspace . --base-ref HEAD --branch ako/e1-opt \
  --e1-probe-json state/e1_sensitivity_probe.json
python3 "$D" apply-step --workspace . --step 1
bash scripts/bench.sh e1-iter-1
# E1 硬门禁：min_cos >= 0.999 且不低于基线、0 CPU hbtl、且相对 E0 封板最优净收益 > 2×noise
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --tier E1
# [硬门禁] E1 实板验收通过后同样必须合入全局共享 KB（生成独立 <model>__e1.{yaml,sh}，绝不覆盖 E0）：
# - 标准 worktree：python3 "$D" export-recipes --workspace <e0_ws> --e1-workspace <e1_ws> --tier accepted --merge
# - AIDI 队列 / hbdk-model-opt 自定义工作区：python3 "$D" register-recipe --manifest ./state/e1_recipe_manifest.json
```

### 阶段 4：轮末决策门、终验与双 HTML 交互报告交付

1. **外层轮末汇报与再识别确认（强制人工确认点）**：当前轮全部机会的 `a/b/c/d` 尝试完毕后，汇总「机会 × 手段」结果矩阵与当前总收益（延迟、有效带宽/TOPS、DDR/L2M、门禁结论与编译耗时），追加至飞书进度文档并**明确询问用户是否开启第 `R+1` 轮外层识别**；仅在用户同意后基于当前最优产物的最新 `prof.txt` / `occ.json` / timeline 开启 `triage --round <R+1>`。
2. **零 Agent 确定性配方包导出、多模型知识库增量合并与 4 层智能路由（`export-recipes --merge` + `match-recipe` + Gate G3.5）**：

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 导出已过门禁（accepted）的 E0（及可选 E1）自包含复现包（`ako_unified_driver.py report` 默认也会自动触发）：
# - 省略 --out-dir 时默认增量合并进全局共享 KB（AKO_RECIPE_KB -> ~/.ako/config.json -> OE-bucket）并自动重建 kb_portal.html
# - 即使显式指定项目目录 --out-dir ./deliverables/recipes，也会自动将通过门禁的非 mock 配方轻量合并反哺至全局 KB（除非传 --no-global-kb），并自动选择最新轮次封板 tag（ako-e0-sealed / ako-e0-r2-sealed / ako-e0-sealed-r2）
python3 "$D" export-recipes \
  --workspace . \
  --e1-workspace ../<exp>_e1 \
  --tier accepted --merge

# AIDI 队列 / hbdk-model-opt / 自定义脚本工作区（未跑 scripts/bench.sh）的 E0 / E1 优胜配方标准入库：
# 自动校验 E0(0-Byte) / E1(min_cos>=0.999) + >2×noise 门禁、提取 6 层 MLIR 拓扑指纹、生成标准 G1-G5 包并自动重建 kb_portal.html
python3 "$D" register-recipe --manifest ./state/recipe_manifest.json

# 面对任意新 .bc，自动匹配全局共享多模型配方知识库（省略 --kb 自动解析全局 KB）：
#   Tier 0 STRICT_REPRO (input_bc_sha256 命中)   -> 零 Agent 单编字节级复现
#   Tier 1 RETRAIN_REPLAY (6 层拓扑指纹全等)      -> 零 Agent 单编同结构重训复现（Gate G3.5 PASS）
#   Tier 2 WARM_START_AKO (4 维相似度 >= 0.60)    -> init_workspace.py --recipe-kb auto / --seed-recipe 热启动
#   Tier 3 COLD_START_AKO (< 0.60)               -> 标准冷启动 AKO
python3 "$D" match-recipe --bc /path/to/new_model_qat.bc --march nash-p

# 多端共享状态检查与轻量同步（容器 /workspace/ako_recipes_kb 镜像或本机 Mac ~/.ako/recipes_kb，默认跳过大体积 .bc/.hbm）：
python3 "$D" sync-kb --status
python3 "$D" sync-kb --direction pull

# 生成/刷新全局共享知识库交互式 hviz 管理门户（默认递增版本 kb_portal_r<N>.html 并刷新 portal_latest.json + 永久零缓存跳转入口 kb_portal_latest.html；export-recipes / register-recipe 写入全局 KB 时也会自动重建）：
python3 "$D" kb-portal --verify-hviz
# 回写页面导出的审阅标记与新建卡片草稿 JSON：
python3 "$D" kb-portal --apply-actions ./kb_review_actions_YYYY-MM-DD.json --verify-hviz

# 脱离 Agent/Skills 目录一键复现（G1 宿主净化 + G2 清单自检 + G3 工具链指纹 + G3.5 拓扑防呆 + G4 输出 SHA 强校验）：
"$AKO_RECIPE_KB"/<model>__e0.sh ./out/model.hbm

# 同结构重训（仅权重/min-max 变化）：单次编译直接复现（Gate G3.5 秒级核验拓扑与量化 Schema 放行；
# 若结构或量化 Schema 漂移则 Fail-Fast exit 7 并提示走 --seed-recipe 热启动，可用 ALLOW_TOPOLOGY_DRIFT=1 显式覆写）：
MODEL_BC=/path/to/model_retrain_qat.bc REF_HBM=/path/to/ref_retrain.hbm \
  "$AKO_RECIPE_KB"/<model>__e0.sh ./out/model_retrain.hbm
```

3. **收敛终验与双 HTML 互链交付**（详见 [`references/report-writing-guide.md`](references/report-writing-guide.md)）：

```bash
python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py report \
  --workspace . \
  --base-build build/baseline_* \
  --e0-build build/final_* \
  --final-build build/e1-final_* \
  --oe-bucket-dir /horizon-bucket/OE-bucket/users/qiang01.liu/<project>/ako_reports \
  --verify-playwright
```

默认产出两份互链、零外链单文件 HTML，统一持久化至 `/horizon-bucket/OE-bucket/users/<当前用户>/<project>/` 并经 Playwright 零报错 + `curl -sI` `HTTP 200 OK` 校验后以 `hviz` 静态链接交付（同时在飞书进度文档追加「最终验收」章节）：
- **交付物 A — 四账合一微架构剖析 HTML**：Baseline vs E0 Sealed Winner（vs 可选 E1 Winner）1μs 时间线、7 硬件单元、L1M/L2M 活区与 Tile 下钻；
- **交付物 B — AKO 优化分析与复盘总报告 HTML**（`scripts/build_ako_summary_report.py`）：8 大必含章节（执行摘要与 KPI / 部署契约与双口径公平拆账 / 全变体总对照表 / 单变量轨迹与 LOO 归因 / 微架构根因拆解 / 否决项与负面实证 / 编译与验证耗时账本 / 可复现清单与 3 项验收凭证）。

---

## 硬边界与常见反模式清单

| 事项 | 硬规则 |
|---|---|
| **严禁污染纯 Pre-Convert 主干；Post-Fold IR 严格隔离至可选 Stage 3.5 (`e0_pfir`)** | 默认 Stage 1–3 主干所有 `.bc` 改写与 `HpcContext` 100% 限定在 `convert()` 之前的 pre-convert QAT HBIR（封存 `<model>__e0`）；仅当显式开启 `--enable-post-fold` 时，才在 Stage 3 封存后启动子进程隔离的 `Stage 3.5`（锚定 `hbdk-fold-ddr-compose-subview`，零硬编码 `op_idx`），独立导出 `<model>__e0_pfir` 轨道并强制 Gate G3.8 自检与 `package-compiler-gaps` 反哺 |
| **高优 E0 → 后置独立 E1 分支** | Phase-1 主干只做 E0（全输出 `uint8` 0-byte N/N，3-Seed `101,202,303`）；E1 一律隔离至 `ako/e1-opt` 分支并单独建行过 `min_cos >= 0.999` 且不低于基线门禁；E2/E3 仅探索不验收 |
| **默认编译搜索收敛策略（v3.4）** | ① **默认取消 L2M 搜索**，L2M 参数严格锁定与 Baseline 等同（仅 `--allow-l2m-search` 显式 opt-in）；② **`b` 层默认启用 `B1/B2/B3_gated` 编译器 Preset + 紧凑 `lg×balance` 微网格**（`local` 4 步：`B1@lg60/bal100`、`full@lg60/bal100`、`bal=90`、`lg=36`；`aidi` 产出 Wave A 6–7 臂并发 + 条件 Wave B `{85,88,91,92}`）；`build.py` 强制净化宿主 `HBDK_*/DEV_B30_*` 环境并按 env 哈希分桶缓存；③ 严格禁用 L2 负向清单（`COMPRESS_ENABLE=1`、`VPU_PREFETCH/PRELOAD=1`、`TRANS_AAE_SHARE_PORT=0`、`warp>0` 时 `NATIVE_LOAD_TO_VIEW_DDR=1`、L2M=0 时 `balance<80`）；④ 全图必开 `--cache-dir`，SHA-256 相同 HBM 不重复上板 |
| **切片先验与不无限循环** | 内层先在 L0/L1 切片验证过门禁再回填整图（L3）；外层每轮结束后必须汇报收益并征得用户同意才开 `R+1` 轮 |
| **多核决策门与共用板红线** | 多核按新场景显式询问用户；一律真板实测，严禁 `RemoteBPU`；共用板（`10.64.61.25` / `10.103.122.120`）强制 120s 空闲守卫且一板一工单、不擅换板；`--mock-board` 仅限离线单测 |
| **封板必入全局 KB（E0 & E1 硬门禁）** | 任何通过实板验收的 E0（`0-Byte Bit-Exact`）或 E1（`min_cos >= 0.999` 且净收益 `> 2×noise`）优胜配方，**交付报告前必须入库全局共享 KB 并刷新 `kb_portal.html`**；标准工作区由 `ako_unified_driver.py report` 自动触发 `export-recipes --tier accepted --merge`，AIDI 队列 / `hbdk-model-opt` 自定义工作区必须运行 `ako_unified_driver.py register-recipe --manifest <m.json>`；未入库不得宣告封板完成 |
| **写范围与单变量纪律** | 只写 `solution/`、`ITERATIONS.md`、`trajectory/`、`state/`；`shared/` 与 `scripts/bench.sh` 只读锁定；每次迭代只改 1 个变量，bench 后立刻记账并 commit；负结果永不删除 |

## 参考文档与脚本索引

| 路径 | 何时查阅 / 作用 |
|---|---|
| `references/ab-playbook.md` | 按外层四类机会（`TAE-idle / TAE-efficiency / memory-occupancy / pipeline`）路由双后端 `a/b/c/d` 优化手段时 |
| `references/candidate-register.md` | 查阅 Opportunity Register、`OPP-ID` / `a-e` 层级 / `path_kind` 候选台账、机会×手段矩阵与 Negative Results 规范时 |
| `references/equivalence-gate.md` | 核对 E0/E1 等价门禁（3-Seed `101,202,303`、`min_cos>=0.999`）、L0–L3 切片阶梯、Provenance 与共用板红线时 |
| `references/loop-and-gates.md` | 核对 `bench.sh`、`result.txt`、`prof.txt` 合同、三道门（`CORR/NOISE/HACK`）、目标指标四象限与接口记账时 |
| `references/report-writing-guide.md` | 撰写最终交付物 B（8 章节总报告）、跨版本双口径拆账、负向复盘与 Playwright/HTTP 200 验收时 |
| `references/aidi-setup.md` | 配置 AIDI 开发机 venv、4 板公钥与 `aidi-inf-cli` 远程批量编译时 |
| `scripts/compiler_presets.py` | AKO v3.4 编译器 `explicit_env` 分层预设（`B1_SAFE_CORE` / `B2_GRAPH_CLEANUP` / 信号门控 `B3_CONDITIONAL`）、硬禁列表与宿主 env 净化器 |
| `scripts/l2_kb_advisor.py` | AKO v3.4 Layer-2 `knowledge_cards` 检索器与可执行负向守卫过滤引擎（`advise-kb`，自动接入 `triage` 与 `plan-qat-bc`） |
| `scripts/summarize_opportunities.py` | 外层循环自动识别瓶颈机会（含 **`TAE-cliff-0tops` 0-TOPS 算力悬崖 × 碎片化 `AAE`/`Warp2dSI16` 联合检测，支持 `debug=False` ACU `occ.json` 时间线回退**、`AAE-skew` 6 核偏斜、`exposed_us` 临界路径暴露时间、TAE gap ≥30 us 聚类与 L2 知识卡片关联） |
| `scripts/ako_unified_driver.py` | 统一驱动：`triage`、`plan-qat-bc`（v3.4 `d→b→c` + Preset + micro-grid + AIDI Wave A + L2 守卫）、`plan-balance-refine`（Wave B）、`advise-kb`、`probe-e1`（编译前 3-Seed E1 敏感度预筛）、`apply-step`、`init-e1-branch`、`match-recipe`、`export-recipes`、`register-recipe`、`sync-kb`、`kb-portal`、`report` |
| `scripts/kb_config.py` | 全局共享知识库解析器与多端同步引擎：按 `CLI > AKO_RECIPE_KB > ~/.ako/config.json > OE-bucket > /workspace/ako_recipes_kb > ~/.ako/recipes_kb` 自动定位，支持本地镜像与 `ssh tar` 拉推同步 |
| `scripts/build_kb_portal.py` | 共享知识库交互式 `hviz` 管理门户生成器（配合 `scripts/kb_portal_template.py`）：整合 Layer 1 已验证配方 + Layer 2 `knowledge_cards`，内嵌 YAML/SH/JSON/bc_patch（规避 `hviz` 452）、6 大视图与零后端变更闭环；`export-recipes` 自动触发重建 |
| `scripts/export_recipes.py` | 零 Agent 确定性配方导出器：门禁准入校验（`accepted`）、写入 6 层 `topology_fingerprint` 与紧凑 KB `signature`、支持 `--merge` 增量建库、冻结 `_shared_runtime/` |
| `scripts/repro_runner.py` | 零外部依赖复现执行器（打包至 `assets/_shared_runtime/`）：实现 G2 清单自检、G3 工具链指纹（exit 5）、G3.5 6 层拓扑与量化 Schema 防呆（exit 7）、G3.8 子进程 Post-Fold 锚点自检（exit 8）、G4 输出 SHA 强校验（exit 6）与 G5 覆盖重验回执 |
| `scripts/post_fold/` | AKO v3.6 可选 Stage 3.5 Post-Fold IR 引擎：`post_fold_driver.py`（子进程隔离 CAPI 锚点暂停/恢复与恒等验证）、`pfir_ir_utils.py`（N-D Guillotine ROI 几何与三大负向守卫 `PfirGuardError`）、`pfir_passes.py`（零硬编码 `PF-M1`/`PF-P7A`/`PF-H1`）、`pfir_forensics.py`（反汇编 2ms 窗口 × IR 联合规划） |
| `scripts/topology_fingerprint.py` | 零外部依赖 6 层 MLIR 拓扑与量化 Schema 指纹 + 紧凑 KB 结构签名提取器（区分权重/校准值变化 vs 结构/量化 Schema 漂移；冻结进 `_shared_runtime/`） |
| `scripts/recipe_matcher.py` | 多模型配方知识库路由器与安全种子剪枝器：硬过滤 + 4 层漏斗 + 4 维加权相似度 + 确定性 Tie-Breaker + 静态剪枝未命中 Region / 强制重锁新模型 Baseline L2M |
| `scripts/toolchain_probe.py` | Python / `hbdk4` 版本与核心二进制（`hbdk-opt`/`hbdk-lld`/`_mlir*.so`）确定性 `toolchain_digest` 探测器 |
| `scripts/init_workspace.py` | 创建工作区、动态主频换算 `floor.json`、支持 `--seed-recipe`/`--recipe-kb` 热启动、`--lock-shared` 冻结 `MANIFEST.sha256` |
| `scripts/check_gates.py` | 三道硬门禁（`CORR/NOISE/HACK`）与完整性校验，支持 `--require-e0-bitwise` 与 `--tier E1` |
| `scripts/build_ako_summary_report.py` | 生成交付物 B（零外链 8 章节 AKO 总结与复盘 HTML） |
