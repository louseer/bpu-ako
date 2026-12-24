# Candidate Register, Opportunity Register & Negative Results 规范

在 `ITERATIONS.md` 与 `state/opportunities_r<N>.json` 中持续维护三张结构化台账，保证每轮单变量决策可审计、可追溯、绝不重复踩坑。

## 1. Opportunity Register（外层循环第 R 轮机会登记表）

由 `scripts/summarize_opportunities.py` 自动从 `prof_summary.json` / decoded `hwperf` JSON / `occ.json` 生成并写入 `state/opportunities_r<N>.json`（可加 `--append-iterations` 追加至 `ITERATIONS.md`）：

| 字段 | 说明 |
|---|---|
| `OPP-ID` | 唯一编号，格式 `O-R<轮次>-<序号>`（如 `O-R1-01`、`O-R2-02`） |
| `Round` | 所属外层识别轮次（`R1`, `R2`, …） |
| `Type` | 四大瓶颈类别之一：`TAE-idle` / `TAE-efficiency` / `memory-occupancy` / `pipeline` |
| `Location` | stage / segment / module / op 与目标切片边界 |
| `Metric Before` | 实测指标前值（如 `TAE_idle=48.2%`、`L1M_peak=3.8 MiB`、`DDR_RATIO=1.72`，必标 `[measured]`） |
| `Evidence` | `trajectory/*/prof.txt`、`prof_summary.json`、All-in-One HTML、`occ.json` 路径 |
| `Candidate Layers` | 预期尝试的内层层级序列（`a` PyTorch / `b` 编译选项 / `c` HpcContext / `d` Pre-Convert BC 等价） |
| `Est. Gain / Cost` | 预计收益与成本（必标 `[estimated]`），排序按 `预计收益 × 置信度 ÷ 成本` |
| `Status` | `OPEN` / `IN_PROGRESS` / `IMPROVED` / `EXHAUSTED` / `SKIPPED` |

## 2. Candidate Register（内层循环候选台账）

每次内层尝试（无论成功、无增益还是失败拦截）均在 bench 完成后立即登记并 `git commit`：

| 字段 | 说明 |
|---|---|
| `Iter` | 迭代编号（`iter-1`, `e1-iter-1` 等） |
| `OPP-ID` | 关联的外层机会编号（如 `O-R1-01`） |
| `Layer` | 内层尝试层级：`a`（PyTorch 等价）/ `b`（编译选项 `lg=60` 等）/ `c`（HpcContext）/ `d`（BC 等价变换）/ `e`（切片→整图回填） |
| `Path` | 优化路径分类：`ir-only` / `fresh-export` / `compile-knobs`（叠加收益单列，不混算） |
| `Tier` | 等价档位：`E0`（默认主干，全输出 `uint8` 0-byte N/N）或 `E1`（后置独立 `ako/e1-opt` 分支，单独建行） |
| `Slice Scope` | 验证粒度阶梯：`L0`（微图）/ `L1`（热点切片）/ `L2`（整层/阶段）/ `L3`（整图终验） |
| `Source` | `fresh`（新编，须记编译命令、wall/codegen、HBM SHA-256、wrapper exit）或 `prebuilt`（复用已有产物标「复测」） |
| `Target Metric` | 目标标量指标前值 → 后值，以及四象限判读（`moved` / `flat` / `wrong way`） |
| `Measured Latency` | 5-run 中位数与 `[min, max]`、相对当前最优变化（`[measured]`） |
| `Verdict` | `CANDIDATE` / `NO_GAIN` / `REJECT` / `SUSPECT` |

## 3. 机会 × 手段结果矩阵（轮末汇总表）

每轮外层所有机会的 `a/b/c/d` 尝试结束后，在 `ITERATIONS.md` 与飞书进度文档中汇总矩阵，再向用户汇报当前总收益并询问是否开启 `R+1` 轮：

| OPP-ID | 机会类型与位置 | a (PyTorch) | b (编译选项) | c (HpcContext) | d (BC 等价) | e (整图回填) | 本机会净收益 |
|---|---|---|---|---|---|---|---|
| `O-R1-01` | `memory-occupancy` / `backbone.stage2` | N/A（无源码） | `+lg60: -2.1%` | `L1M+LsAny: -1.4%` | `E-CSE+FUSE: -4.8%` | 整图 E0 PASS | `-8.1% [measured]` |

## 4. Negative Results（负结果与拦截台账 — 严禁删除）

所有 `NO_GAIN`、`REJECT`（含触发 7 大禁区、SHA-256 字节相同 No-Op、切片赢但整图 L2M 争用回归、精度不达标）**必须永久保留**在 `Negative Results` 表中，写清失败根因与物理机制，防止后续轮次或他人重复试错：

| Iter / OPP-ID | Layer / Tier | 机制与参数 | 实测结果 | 判定与根因 |
|---|---|---|---|---|
| `iter-x / O-R1-02` | `c / E0` | `8×MLP HpcContext` | 切片 `-15.7 us`，整图 `+1.51 ms` | `REJECT`：紧 12 MiB L2M 下引发 `+115 MiB` L2M 争用 |
