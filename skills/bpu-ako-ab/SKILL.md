---
name: bpu-ako-ab
description: Unified AKO-style iterate-and-gate optimization loop for Horizon BPU (J6P nash-p & S6P nash-starry-p across all 4 dev boards + dynamic on-board clock scaling) with a two-phase E0-first -> isolated `ako/e1-opt` branch architecture. Orchestrates BOTH (1) PyTorch / HBIR Python Level A & Level B rewrites (`--backend pytorch`) AND (2) export-free pre-convert QAT `.bc` optimization (`--backend qat_bc`) via TWO cleanly decoupled companion skills — `bpu-qat-bc-equiv-opt` (Phase-1 high-priority E0 `BC_EQUIV` on trunk, followed after E0 sealing by Phase-2 `E1-COMMUTE`/`E1-RMSNORM`/`E1-MIXED-FUSE` on an independent `ako/e1-opt` branch, strictly BEFORE `convert()`) + `bpu-qat-bc-hpc-opt` (`BC_HPC`: L1M/L2M block-level HpcContext, Pure-NHWC, baseline L2M lock, warm-cache-first single-point `lg=60` schedule optimization, forbidding post-convert `.bc` edits) — backed by `bpu-hwperf-analyzer` for safe board execution, 1:1 ACU L1M/L2M occupancy, and All-in-One HTML reporting. Trigger on: AKO, AKO4ALL, BPU 模型优化, A/B 级优化, E0/E1 分级优化, QAT bc 等价变换与统一调度, PyTorch 图改写, 编译选项, L1M/L2M 优化, 上板延迟迭代优化, 10.64.61.147, 10.68.6.101, 10.64.61.25, 10.103.122.120.
---

# bpu-ako-ab：BPU 双后端统一迭代优化与四组件解耦门禁调度器

将 AKO4ALL 的「**bench → profile → 单变量假设 → 修改 → 门禁验收（CORR / NOISE / HACK）→ commit**」工程纪律统一应用于 BPU 性能优化，原生调度两大优化后端与三个正交解耦的底层能力 Skill：

- **后端 1：`--backend pytorch`（有 PyTorch 源码与导出脚本）**
  - **Level A**：改 PyTorch 模型、量化配置、`horizon_plugin_pytorch` 融合算子或 HBIR Python 图（`solution/model_patch.py`）；
  - **Level B**：改 `compile()` 选项、pass 开关及授权边界接口（`solution/compile_opts.json`）。
- **后端 2：`--backend qat_bc`（仅有 pre-convert `qat.bc`，免重导出两阶段解耦寻优）**
  - **核心方法论纠正（严禁跳过 Level A 等价变换！）**：当没有 PyTorch 源码、只有 pre-convert `qat.bc` 时，**绝不能跳过 Level A 等价变换直接只调编译参数**！恰恰相反，在展开后的静态 SSA pre-convert QAT `.bc`（`hbir.*` + `qnt.*`）上，无需重跑漫长的 PyTorch `export`，反而能实施比 PyTorch 源码层更多、更精准的 `0-byte E0` 等价变换！
  - **解耦阶段 1 — `BC_EQUIV`（Level A，由独立 Skill `bpu-qat-bc-equiv-opt` 执行）**：
    通过 `solution/qat_bc_equiv_spec.json` 与模型专属钩子 `solution/bc_patch.py`，在 **`convert()` 之前的 pre-convert QAT `.bc`** 上执行：
    1. `E-REDUND`：静态区间证明有界的 `f16 clip(-65504, +65504)` 消除、`concat(const, dyn)` 编译期常量折叠、逐元素运算前移至 `hbir.tile` 之前（元素量最高缩减 `240×`）、互逆 `transpose`/重复 `FakeQuant`/恒等 `reshape` 消除；
    2. `E-CSE`：迭代量化感知全局 CSE 与展开循环不变量提升（消除跨 Diffusion 步完全重复的 Cross-Attention K/V 投影与 LayerNorm、跨 16 个 Block 重复构造的 `1.09 MB` Attention Mask、重复 `SiLU(t)` LUT 与重复 `x + pos_emb`）；
    3. `E-FUSE`：穿透 `constant [Out,In,1,1] -> fq(axis=0) -> reshape [Out,In] -> linear` 的同源 `1×1 Conv` / `Linear` 横向合批（静态合成单一权重常量与 per-channel `const_fake_quant`，贪心通道分块并做只读 `convert()` 预检守卫 Flash-SDPA 融合计数不降级）；
    4. `solution/bc_patch.py`：模型专属 pre-convert QAT `.bc` 代数降维钩子。
  - **解耦阶段 2 — `BC_HPC` + `B`（由独立 Skill `bpu-qat-bc-hpc-opt` v3.6 执行）**：
    通过 `solution/qat_bc_recipe.json` 与 `solution/compile_opts.json`，在干净的等价 QAT `.bc` 上叠加块级量化安全 `HpcContext`（8 MiB L1M-first / Adaptive，自动绑定 `in_layout=LsAny` + `out_layout=Ls16WxC` + 非切分哨兵 `tiling=[[1,1]]` 激活片上驻留；自动对 Law 7 `BARRIER_RISK_OVERLAP` 高重叠模块降权并细分块）、参考 HBM 端口剥离对齐、`debug` 形态对齐与编译器 Remark 可观测性（OS fd 级捕获 Flash-Attn/SDPA/QKV/Unfold 计数并透传至 `build.json`）：
    1. **默认取消 L2M 搜索，锁死与 Baseline 模型等同**：除非用户明确要求搜索 L2M，默认绝不改动 L2M 配额（自动继承 `ref_deploy.hbm` / baseline 的 `max_l2m_size`）；
    2. **`max_layer_group_size` 编译搜索仅测 `lg=60` 单值**：消除 `32/48/84` 多点冷缓存全图重编黑洞（端到端节省 `50%+` 编译耗时），并支持可选的 `enable_merge_layer` / `max_time_per_fc` / `debug` 显式透传。
  - **硬性红线（必须严格遵守）**：**`convert()` 后的 backend `.bc` 严禁触碰**（默认固化 `forbid_post_convert_bc_edit: true` 与 `--forbid-post-convert-edit`；所有 `.bc` 算子改写 100% 限定在 pre-convert QAT HBIR 层完成）。
- **统一实测与剖析底座：`bpu-hwperf-analyzer`**
  - 覆盖全部 **4 块开发板**：专属 J6P `10.64.61.147`（`/map`）、大内存 J6P `10.68.6.101`（`/userdata`）、共用 J6P `10.64.61.25`（`/tmp` + 120s 空闲守卫）、共用 S6P `10.103.122.120`（`/tmp` + 120s 空闲守卫）；
  - 支持 `--freq-hz` 或 `--probe-live-freq` 动态读取实测频率换算 `shared/floor.json`，批末一键输出 **Baseline vs Final 四账合一 + 1μs L1M/L2M 活区** 单文件 All-in-One HTML 报告并发布至 `OE-bucket + hviz`。

## 四组件职责边界总览

| Skill 名称 | 职责定位 | 操作阶段 / 输入输出 |
|---|---|---|
| `bpu-ako-ab` | 顶层迭代控制、工作区只读锁（`MANIFEST.sha256`）与三道硬门禁（`CORR / NOISE / HACK`） | 编排 `solution/` 单变量迭代与门禁判决 |
| `bpu-qat-bc-equiv-opt` | **免 Export Pre-Convert QAT `.bc` 代数等价图变换（`BC_EQUIV`）** | `pre-convert QAT .bc -> pre-convert QAT .bc`（零 `HpcContext`，绝不碰 post-convert `.bc`） |
| `bpu-qat-bc-hpc-opt` | **片上存储驻留 `HpcContext`、Pure-NHWC、端口剥离对齐与编译调度（`BC_HPC` / `B`）** | `pre-convert QAT .bc -> HBM`（默认 `--forbid-post-convert-edit`） |
| `bpu-hwperf-analyzer` | 4 板安全上板、动态主频采集、ACU 1:1 反汇编 L1M/L2M 水位与 All-in-One HTML | `HBM -> hwperf + 四账合一交互报告` |

## Stage P0：工作区初始化与冻结

### 模式 A：PyTorch Level A/B 工作区（`--backend pytorch`）

```bash
E=~/ako/<exp>
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
  --dir "$E" --name <exp> --backend pytorch \
  --board 10.64.61.147 --chip J6P --probe-live-freq --cores 0,1 \
  --runner-dir <runner_dir> --compile-jobs 32 \
  --defined-bytes <B> --total-macs <M>
```

### 模式 B：免重导出 QAT `.bc` 解耦工作区（`--backend qat_bc`）

```bash
E=~/ako/<exp_qat>
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
  --dir "$E" --name <exp_qat> --backend qat_bc \
  --qat-bc /path/to/model_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --board 10.68.6.101 --chip J6P --probe-live-freq --cores 0 \
  --runner-dir <runner_dir> --compile-jobs 16 --require-e0-bitwise
```

初始化后自动在 `solution/` 生成四份正交可编辑配置：
- `solution/qat_bc_equiv_spec.json` + `solution/bc_patch.py`（交给 `bpu-qat-bc-equiv-opt` 执行 `BC_EQUIV` 等价变换）
- `solution/qat_bc_recipe.json`（交给 `bpu-qat-bc-hpc-opt` 执行 `BC_HPC` 片上驻留）
- `solution/compile_opts.json`（`Level B` 编译旋钮）

填好 `shared/workloads/iface_spec.json` 与 `shared/reference/reference_runner.py` 后锁定评估夹具并跑基线：

```bash
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py --dir "$E" --lock-shared
cd "$E"
bash scripts/bench.sh baseline
git add -A && git commit -m "chore: [iter 0] baseline"
```

## Stage P1：高优 E0 主干迭代与封板（`BC_EQUIV(E0) -> BC_HPC -> B`）

AKO 默认采用 **「Phase 1 高优 E0 主干封板 → Phase 2 后置独立 E1 验证迭代分支」** 双轨架构：主干队列 `state/qat_bc_candidates.json` **100% 仅包含 E0（`0-byte Bit-Exact`）步骤**，绝不混入任何 E1 变换；扫描出的 E1 数学等价机会自动后置隔离在 `state/qat_bc_e1_candidates.json`。

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 1. 联合扫描 bpu-qat-bc-equiv-opt 与 bpu-qat-bc-hpc-opt：
#    - Phase 1 纯 E0 主干队列 -> state/qat_bc_candidates.json
#    - Phase 2 后置 E1 分支预规划 -> state/qat_bc_e1_candidates.json
python3 "$D" plan-qat-bc --workspace . \
  --perf-json build/baseline_*/decoded/r3/*.json \
  --occ-json build/baseline_*/occ_baseline.json

# 2. 在主干按序迭代高优 E0 候选（先 BC_EQUIV E0，再 BC_HPC，再单点 lg=60），强制 --require-e0-bitwise
python3 "$D" apply-step --workspace . --step 1
bash scripts/bench.sh iter-1
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --require-e0-bitwise
```

### 主干 E0 批末复核与封板

```bash
git checkout <best_e0_sha> -- solution/
bash scripts/bench.sh reshuffle
bash scripts/bench.sh final
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --require-e0-bitwise
git add -A && git commit -m "feat: seal E0 0-byte winner"
```

## Stage P2（后置可选）：独立 E1 数学等价验证迭代分支（`ako/e1-opt`）

在主干 E0 封板后，如需探索 **E1 数学等价优化**（如 `E1-COMMUTE` `Resize2d <-> 1×1 Conv` 低分辨率前移、`E1-RMSNORM` 手写分解态 `x*rsqrt(mean(x^2)+eps) -> hbir.rms_norm` 融合、`E1-MIXED-FUSE` 跨 `out_fq` 兄弟合批），使用 `init-e1-branch` 自动在 E0 封板提交上打标签 `ako-e0-sealed` 并切换到**独立的 Git 验证迭代分支 `ako/e1-opt`**（主干 E0 产物保持 100% 纯净不污染）：

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 1. 基于当前 E0 封板提交切出独立分支 ako/e1-opt，生成叠加在 E0 最优配置之上的单变量 E1 队列
python3 "$D" init-e1-branch --workspace . --base-ref HEAD --branch ako/e1-opt

# 2. 在独立分支 ako/e1-opt 上单变量验证 E1 候选（自动路由至 E1 门禁：cos>=0.999 且净收益必须超越 E0 最优！）
python3 "$D" apply-step --workspace . --step 1
bash scripts/bench.sh e1-iter-1
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --tier E1

# 3. 一键生成「Baseline vs E0 Sealed Winner vs E1 Branch Winner」三变体切换单文件 All-in-One HTML
python3 "$D" report \
  --workspace . \
  --base-build build/baseline_* \
  --e0-build build/final_* \
  --final-build build/e1-final_* \
  --oe-bucket-dir /horizon-bucket/OE-bucket/users/qiang01.liu/<project>/ako_reports \
  --verify-playwright
```

## Stage P3：最终分析报告撰写与交付规范

完成 `Stage P1`（及可选 `Stage P2`）后，默认输出**双 HTML 互链交付物**，统一持久化至 `/horizon-bucket/OE-bucket/users/<当前用户>/<project>/` 并以 `hviz` 静态链接交付（详细骨架、表头口径、防坑与可视化规范见 [`references/report-writing-guide.md`](references/report-writing-guide.md)）：

- **交付物 A — 四账合一微架构剖析 HTML**：由 `ako_unified_driver.py report` 自动生成（1μs 时间线、7 硬件单元、L1M/L2M 活区水位与 Tile 下钻）。
- **交付物 B — AKO 优化分析与复盘总报告 HTML**（由 `scripts/build_ako_summary_report.py` 及 `ako_unified_driver.py report` 自动生成零外链单文件 HTML，覆盖以下 8 个章节并与交付物 A 互链）：
  1. **执行摘要与 KPI 卡片**：明确主交付（E0 0-Byte 封板版）与可选 E1 备选，给出延迟双口径降幅、噪声倍数、`DDR/L2M`、3-Seed 精度与 `0 CPU hbtl` 结论；
  2. **部署契约、测试环境与公平口径**：芯片/板卡/绑核/实测主频、编译参数与 baseline L2M 锁定声明；**跨 HBDK 版本时强制拆开「原始参考 HBM」与「同版本同契约 Baseline」**，严禁把版本漂移混算为优化收益；
  3. **全变体总对照表**：Baseline / E0 Trunk / E1 Branch 统一列示 5-run `[min, max]`、DDR Load/Store/Total、L2M、SHA-256、3-Seed 精度与门禁判决；
  4. **单变量迭代轨迹与 LOO 边际归因**：基于 `ITERATIONS.md` 提炼单变量瀑布（目标指标四象限 `moved/flat/wrong way`）及多区域组合的整网 Leave-One-Out 消融证据；
  5. **微架构根因拆解**：7 硬件单元并集忙碌 Δ（`debug=False` 导致 `details` 为空时需从原始 `hwperf` log 解析并注明口径）、DDR 五分类 Spill、L1M/L2M 活区与 `load_ratio` 变化、模块级 Top 变化，并内链交付物 A；
  6. **否决项、负面实证与剪枝复盘**：如实记录切片赢但全图回归项、SHA-256 No-Op 剪枝轴、触发禁区或精度未达标项的具体数据与根因；
  7. **编译与验证耗时统计**：分阶段冷/暖缓存编译耗时、上板耗时与总墙钟成本复盘；
  8. **可复现交付清单与 3 项验收凭证**：全部产物的 OE-bucket DMP URI + `hviz` 链接、Git 封板 tag/SHA、一键复现命令，以及 `check_gates.py` + Playwright 零报错渲染 + `curl -sI` `HTTP 200 OK` 校验结果。

## 硬边界与合规红线

| 事项 | 规则 |
|---|---|
| **严禁碰 post-convert `.bc`** | 所有 `.bc` 算子改写 **100% 限定在 `convert()` 之前的 pre-convert QAT HBIR**；`convert()` 后仅允许官方端口剥离对齐与只读 `statistics()` |
| **高优 E0 → 后置独立 E1 分支** | 主干必须优先跑完并封板纯 E0（`0-byte Bit-Exact`）；E1 数学等价候选一律后置到独立分支 `ako/e1-opt` 验证，且必须在 E0 最优延迟之上继续通过 `2×noise` 净收益门与 `cos >= 0.999` 门禁 |
| **默认编译搜索收敛策略** | ① **默认取消 L2M 搜索**，L2M 编译参数严格与 baseline 模型等同（仅用户显式要求 `--allow-l2m-search` 时开启）；② **`max_layer_group_size` 仅搜索 `lg=60` 单一值** |
| **Skill 职责解耦** | 等价图变换走 `bpu-qat-bc-equiv-opt`（`qat_bc_equiv_spec.json` + `bc_patch.py`），`HpcContext` 走 `bpu-qat-bc-hpc-opt`（`qat_bc_recipe.json`），互不混杂 |
| **写范围锁定** | 只写 `solution/`、`ITERATIONS.md`、`trajectory/` 和 `state/`；`scripts/bench.sh` 与 `shared/` 锁定只读，篡改直接 `REJECT` |
| **单变量纪律** | 每轮只改一个变量；E0 模式开启 `--require-e0-bitwise` 校验逐字节 `diff_bytes == 0` |
| **四板守则与报告归档** | 严禁 `RemoteBPU`；共享板强制 120s 空闲守卫；分析报告按 `references/report-writing-guide.md` 输出零外链单文件 HTML，归档 `OE-bucket/users/<当前用户>/` 并经 Playwright 与 `hviz` HTTP 200 校验交付 |

## 参考文档索引

| 路径 | 何时查阅 |
|---|---|
| `references/ab-playbook.md` | 按 PROF 瓶颈单元路由 `pytorch` / `qat_bc` Level A/B 优化手段与单变量迭代顺序时 |
| `references/loop-and-gates.md` | 核对 `bench.sh`、`result.txt`、`prof.txt` 格式、三道门（`CORR / NOISE / HACK`）与目标指标四象限时 |
| `references/report-writing-guide.md` | 撰写最终 AKO 优化分析与复盘总报告（8 章节标准骨架、双口径拆账、负向复盘、耗时账本与 HTML 交付验收）时 |
| `references/aidi-setup.md` | 配置 AIDI 开发机 venv、4 块板卡公钥与 `aidi-inf-cli` 远程批量编译时 |
