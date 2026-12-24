# BPU AKO 优化分析报告撰写与交付规范

本指南定义了 `bpu-ako-ab` 在完成 **Stage P1（E0 主干封板）** 与可选 **Stage P2（独立 `ako/e1-opt` 分支验证）** 后，如何撰写面向研发与决策层的**最终分析报告**。

---

## 1. 双交付物分工（互补不重复）

一次完整的 AKO 优化闭环默认交付两份互链的**零外部依赖单文件 HTML**（统一持久化至 `/horizon-bucket/OE-bucket/users/<当前用户>/<project>/` 并以 `hviz` 静态链接交付）：

| 交付物 | 生成方式 | 核心回答的问题 |
|---|---|---|
| **交付物 A：四账合一微架构剖析 HTML** | `ako_unified_driver.py report`（自动调用 `bpu-hwperf-analyzer`） | **微架构细节**：Baseline vs E0 Sealed Winner vs E1 Branch Winner 的 1μs 时间线、7 硬件单元泳道、L1M/L2M 活区水位、Tile 下钻与框选区间统计 |
| **交付物 B：AKO 优化分析与复盘总报告 HTML** | `ako_unified_driver.py report`（自动调用 `scripts/build_ako_summary_report.py` 汇总 `ITERATIONS.md`、`trajectory/`、`state/` 与 `prof_summary.json`） | **工程决策与归因**：最终推荐交付哪个版本、为什么选这些改动、每一轮净收益与硬件归因是什么、否决项为何回归、部署契约与精度门禁是否全部达标、编译与搜索耗时如何、如何一键复现 |

> 严禁将裸 `.md` 直接挂 `hviz` 链接交付，严禁把大体积 HTML/JSON 作为飞书附件发送。

---

## 2. 报告必含的 8 个标准章节

### 章节 1：执行摘要与核心结论（Executive Summary）

- **一句话交付结论**：明确主交付物（默认推荐 **E0 封板 `0-byte Bit-Exact`** 版本）；若独立 `ako/e1-opt` 分支存在额外收益，单列为「可选 E1 备选」，清晰说明额外加速量与精度代价，绝不与 E0 混淆。
- **顶部 KPI 卡片（6 项必含）**：
  1. **最终端到端中位数延迟**（ms / µs）及相对**同版本同契约 Baseline**、**原始部署参考 HBM** 的双口径降幅（绝对值 + 百分比）；
  2. **噪声与统计显著性**：5-run `[min, max]`、本批噪声 `noise_us = max - min`、`net_gain_us / (2 × noise_us)` 倍数；
  3. **DDR 访存总流量变化**：`Load / Store / Total (MiB)` 与 `DDR_RATIO`；
  4. **L2M 使用与配额锁定**：`L2M 流量 (MiB)` + 显式声明 `max_l2m_size` 严格锁定 baseline 配额（如 `12 MiB` 或 `0 MiB`）；
  5. **精度验收结论**：E0 明确写 **3-Seed（如 `101,202,303`）全端口 `diff_bytes == 0` Bit-Exact ✓**；E1 明确写**最差端口 `min cos_sim` 与 `max_abs`** 及 `reshuffle` 复测结果；
  6. **合规与运行时约束**：`0 CPU hbtl`、未触碰 post-convert `.bc`、单入口 HBM 契约一致。

### 章节 2：部署契约、测试环境与公平对比口径

让任何评审者一眼确认「没有作弊、没有口径漂移」：

- **硬件与软件基准**：芯片（J6P `nash-p` / S6P `nash-starry-p`）、板卡 IP、绑核（如 `bpu3 / Core 3` 或双核 `Core 0,1`）、实时采集的主频（`board_meta.json` `freq_hz`）、HBDK 编译与运行时版本号；
- **同版本基线 vs 原始参考 HBM 拆账（强制）**：
  - 当编译所用 HBDK 版本与官方参考 `.hbm` 版本不同时，**必须同时列出「原始参考 HBM（旧版本）」与「同版本同契约 Baseline（新版本未改动）」**；
  - 将「工具链版本差异」与「AKO 图改写 / `HpcContext` / 编译旋钮带来的净收益」彻底拆开记账，严禁把跨版本漂移混算为优化收益；
- **编译契约锁定清单**：`march`、`opt`、`balance`、`input_no_padding`、`output_no_padding`、`max_l2m_size`（标明继承自 `--ref-hbm`）、`enable_hpc`、`max_layer_group_size`、逐端口 IO `(name, dtype, shape)` 一致性核对；
- **红线自检勾选表**：
  - `shared/MANIFEST.sha256` 校验通过（`bench.sh` / `shared/` 只读未改）；
  - Pre-convert-only 约束（`forbid_post_convert_bc_edit=True`）；
  - 未使用 `RemoteBPU`；共享板已执行 120s 空闲守卫且 `/tmp` 临时目录已清理。

### 章节 3：全变体总对照表（Baseline / E0 Trunk / E1 Branch）

以一张主表汇总所有关键实板变体（按推荐交付顺序列示，优胜行高亮）：

| 变体名 | 所属轨道 / 层级 | 等价等级 | 5-Run 中位数 `[min, max]` | vs 同版本 Base | vs 参考 HBM | DDR Load / Store / Total (MiB) | L2M (MiB) | HBM SHA-256 (12) & 体积 | 3-Seed 精度 | 门禁结论 |
|---|---|---|---|---|---|---|---|---|---|---|
| `ref_deploy` | 官方参考（旧版 HBDK） | Ref | … | … | 0.00% | … | … | … | Ref | BASE |
| `baseline` | 同版本同契约基线 | E0 | … | 0.00% | … | … | … | … | 0-Byte BE ✓ | BASE |
| `e0_winner` | **主干 E0 封板**（`BC_EQUIV + BC_HPC + B`） | **E0** | … | **-X.XX%** | **-Y.YY%** | … | … | … | **0-Byte BE ✓** | **CANDIDATE ✓** |
| `e1_winner` | 独立分支 `ako/e1-opt`（可选） | E1 | … | … | … | … | … | … | `cos>=0.999` | CANDIDATE / NO_GAIN |

### 章节 4：单变量迭代轨迹与边际归因（Waterfall & LOO）

直接从 `ITERATIONS.md` 和 `trajectory/*/result.txt` 提炼，避免流水账，聚焦**因果证据**：

- **单变量瀑布表 / 图**：每轮列出 `Iter ID`、`Level (BC_EQUIV / BC_HPC / B)`、`单变量改动`、`预期瓶颈单元`、`目标指标前 -> 后（moved / flat / wrong way）`、`延迟增量 (µs / %)`、`门禁结果（CORR / NOISE / HACK）`、`保留/回退决策`；
- **多改动组合的 Leave-One-Out（LOO）消融证据**：若最终方案组合了多个 Pass 或多个 `HpcContext` 区域，必须展示消融对照，证明保留的每一项在**全图上板**口径下均贡献正收益（或零负干扰），而非仅在局部切片有效。

### 章节 5：微架构根因拆解（7 硬件单元 + 访存五分类 + 片上活区）

回答「**省下来的时间究竟从哪儿来**」：

1. **7 硬件单元并集忙碌时间对照**（`LOAD / STORE / TAE / TRANS / VAE / VPU / AAE`）：
   - 给出 Baseline vs Final 的各单元并集忙碌耗时（µs / ms）、占比与 Δ 变化；
   - **数据口径防坑**：若 HBM 以 `debug=False` 编译导致解码 JSON 的 `details` 为空，切勿直接引用 `0.00 us`，应从原始 `hwperf` core log 通过 `extract_mem_occupancy.py` 解析校准后的 7 单元并集耗时并注明来源；
2. **访存五分类与 Spill 拆解**：Weight Load / Temp Spill Load / ModelInput / Temp Spill Store / ModelOutput 的变化，解释激活 Spill 或重复权重/Mask 读取是如何下降的；
3. **L1M（8 MiB/核）与 L2M 活区水位变化**：
   - 汇总 L1M 峰值/均值/低水位 Spill 改善，以及 L2M 写生命周期数、`load_ratio` 复用率分布与 `4/6/8/12 MiB` 边际带宽收益率曲线（明确注明 UCP 甜点仅作系统级配额参考，单模型编译严格锁死 baseline L2M）；
4. **模块级 Top 加速 / 回归热点**：给出 Top 10 模块并集耗时变化（来自 `apply_full_recipe.py delta` 或 `bpu-hwperf-analyzer` 阶段四账表），并在章节顶部显著位置内链**交付物 A（四账合一交互 HTML）**供读者下钻。

### 章节 6：否决项、负面实证与剪枝复盘（Negative Results）

高质量工程报告**必须保留失败/回归项的实证数据**，防止后续重复踩坑：

- **切片有效但全图回归项**：如某类模块（例：紧 L2M 下的纯 MLP `HpcContext`）在孤立切片提速，但回填全图因 L2M 争用/DDR 溢出反而回归，写明具体回归量、DDR/L2M 增幅与已固化的门禁规则；
- **No-Op 零差异项**：通过 HBM SHA-256 去重确认字节完全一致的候选（如 `tiling=None` 下的 `L1M` vs `L2M`、`MemorySpace.Auto == Ddr`、无效环境变量），记录为已剪枝轴；
- **触发禁区 / 精度不达标项**：如 `hbir.warp` 破坏 Bit-Exact、空间 Halo 切分导致编译失败或性能倒退、E1 候选 `cos < 0.999` 或收益未超 E0 封板版等。

### 章节 7：编译与验证耗时统计（Time & Cost Accounting）

让团队清楚整个优化闭环的工程时间账本：

- **分阶段耗时表**：扫描与切片耗时、冷缓存全图编译 vs 暖缓存全图编译耗时（标出实际加速比，例如 `4.9×`）、单次上板 5-run `hwperf` + 3-Seed 精度验证耗时、总机器分钟与总墙钟耗时；
- **耗时优化措施复盘**：记录本次如何通过「Warm-Cache-First 缓存桶预热」「严格锁定 baseline L2M（不做无授权 L2M 搜索）」「单点 `lg=60`」「移除低 ROI `.hbo` 分段」节省编译开销。

### 章节 8：可复现交付清单与验收证据（Reproducibility & Sign-off）

- **持久化产物索引表（OE-bucket DMP URI + `hviz` HTTP 链接）**：
  - 最终交付 `.hbm`（E0 封板版 + 可选 E1 版）、对应 pre-convert `.bc`；
  - 配置文件快照（`solution/qat_bc_equiv_spec.json`、`solution/bc_patch.py`、`solution/qat_bc_recipe.json`、`solution/compile_opts.json`）；
  - **零 Agent 确定性复现包**（`deliverables/recipes/`：`index.json`、`<model>__<tier>.yaml`、`<model>__<tier>.sh`、`assets/_shared_runtime/`；由 `ako_unified_driver.py export-recipes` 生成，可脱离 Claude/Skills 接入 CI）；
  - 交付物 A（四账合一交互 HTML）与交付物 B（本优化分析报告 HTML）；
- **Git 锚点与一键复现命令**：记录 `ako-e0-sealed` tag / commit SHA、`ako/e1-opt` 分支 SHA，以及复现编译与上板验收的完整 CLI 命令；
- **交付前 3 项硬验收凭证**：
  1. `check_gates.py --workspace . --require-e0-bitwise`（及 E1 分支 `--tier E1`）最终 `VERDICT=CANDIDATE` 输出；
  2. Playwright 无头浏览器对 HTML 报告的零 Console/Page Error 渲染自检通过；
  3. 对所有对外给出的 `hviz` 链接执行 `curl -sI` 返回 `HTTP 200 OK`。

---

## 3. 写作红线（Anti-Patterns — 严禁出现）

1. **严禁跨版本混淆归因**：不得用旧版参考 HBM 直接减去新版优化 HBM 宣称全部为优化收益，必须有同版本同契约 Baseline 拆账；
2. **严禁以切片代全图**：切片实测收益只能标为「切片探索证据」，全图结论必须 100% 源自整网上板 5-run 中位数；
3. **严禁混写 E0 与 E1 精度**：凡 `diff_bytes > 0` 一律归为 E1 并如实报告 `min cos_sim`、`max_abs` 与最大误差端口；
4. **严禁编造或估算实测值**：未采集的数据明确写 `N/A` 并说明原因，绝不插值填表；
5. **严禁依赖外链资源**：HTML 报告必须 100% 内联 CSS / JS / SVG（零 CDN 外链），保证在 `hviz` 静态预览和离线浏览器中完整渲染。

---

## 4. HTML 排版与可视化建议

- **视觉层次**：顶部深色摘要横幅 + 6 格 KPI 卡片 → 锚点目录导航 → 章节卡片（浅色工程背景、等宽字体数字右对齐、正向收益用绿色徽章、回归用红色徽章、No-Op/中性用灰色徽章）；
- **必备内联 SVG 图表（按需选用）**：
  - 端到端延迟对比横向柱状图（标注 Baseline 线与 `2×noise` 显著性区间）；
  - 单变量迭代瀑布图（Iteration Waterfall）；
  - 7 硬件单元 Δ 忙碌时间双向柱状图（展示哪些单元缩短、哪些略增）；
  - 编译耗时分布条形图（冷缓存 vs 暖缓存对比）。
- **交互体验**：对照表支持按轨道/等价等级（`All / E0 / E1 / Rejected`）筛选；详细门禁日志与 JSON 配置放在可折叠 `<details>` 区块中，正文保持精炼可读。
