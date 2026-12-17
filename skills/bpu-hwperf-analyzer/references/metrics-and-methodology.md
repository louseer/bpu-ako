# 四账合一指标口径与算法方法学

`bpu-hwperf-analyzer` 通过统一的 `phase_classifier.py` 在同一套阶段划分与时间轴上对齐四笔核心硬件账本：

## 1. 账本一：整芯片多核去重有效带宽（L1 `.bc` 定义字节）
- **实测传输带宽（Transfer BW）**：`DDR bytes per run / latency`，包含 L1M/L2M 容量不足产生的临时激活 Spill 读写、对齐 Padding 以及多核 `repeat` 广播权重在各核侧的重复搬运。
- **定义字节有效带宽（Effective BW）**：解析编译前部署 `.bc` 中每条算子定义的最小必需张量字节，并对多核切分策略去重：
  - `repeat`：多核读取同一份广播常量/输入，整芯片仅计 **1 份**；
  - `split`：按各核分片实际字节求和；
  - `onlycore`：仅在指定核执行，按单核计。
- **流量放大比（Traffic Amplification）**：`实测 DDR 字节 / 定义字节`。当某阶段放大比显著 `> 1.15×` 时，直接结合账本二与账本三定位是权重未驻留 L2M 重读还是 L1M 溢出激活 Spill。

## 2. 账本二：ACU GPR 精确 DDR 五分类流量与 L2M 带宽（L2 反汇编）
通过 `hbrt4-disas --internal` 提取每个 `funcCall` 的寄存器表（跳过固定寄存器 `GPR 0=zero`、`GPR 1=0xffff`、`GPR 3=CoreBaseAddr`），将每条 `Load0..3` / `Store0..3` 64-bit 指令精确归入五类 DDR 流量及 L2M 流量：
1. **Weight / Const Load**：模型权重与常量表从 DDR 加载；
2. **Temp Activation Load (Spill Read)**：前序算子溢出写回 DDR 的中间激活被重新读回；
3. **ModelInput Load**：模型入口输入张量读取；
4. **Temp Activation Store (Spill Write)**：**最关键的片上容量告警信号**——算子融合块（LayerGroup）未能闭环在 8 MiB L1M 或 L2M 配额内，被迫把中间特征写回 DDR；
5. **ModelOutput Store**：模型出口输出张量写出。

## 3. 账本三：1μs 连续时间 L1M / L2M 精确活区占用率（L2 活区引擎）
- **槽位粒度**：L1M 每核 `8.0 MiB` 划分为 `65,536 × 128 B` 环形槽位；L2M 按 `64 B` 槽位追踪（整芯片上限 J6P `24 MiB`、S6P `12 MiB`）。
- **代际生命周期（Birth → Last-Read Death / Overwrite Kill）**：
  - 写入事件在 `[t_start, t_end]` 开启新代际（若上一代已存活，则在 `min(prev_death, t_start)` 截断释放，数学上严格保证任意时刻活区总和 `<=` 物理容量）；
  - 后续同槽位读取事件将 `death` 延长至 `max(death, t_read_end)`；
  - VPU/SPU 微码算子通过 `.horizon.debug_info` 层名绑定追踪 L1M 访问，提供 `--vpu-l1m {upper,lower,off}` 上下界包络，默认使用已死代际不复活的精确模式（`mode=2`）。
- **离线任意 L2M 配额 What-If 占用率与 Spill 推演（`l2m_whatif_simulator.py`）**：
  - 合并同一 `.hbm` 中所有 `category == Heap` 内存区域（同时覆盖 `region_5000 / Ddr` 与 `region_6000 / L2m`），完整展开 3D strided `(inner_b, sz0, sz1, s0, s1)` 64 B 槽位并同步记录每条槽位代际的精确活区区间 `slot_spans`（消除粗粒度外包矩形对分块渐进写/释张量的高估），经共读 Union-Find + 同世代重叠/相邻突发写聚合为 Tensor 级候选单元；
  - 复刻 HBDK4 `L2MPromoter::selectFeature`（仅对 `ld > 0` 有消费者单元排序，按执行时间周期口径 `allocScore = loaded_bytes / max(0.1, t_death - t_birth)` 降序，并对原编译已落 L2M 单元施加 `1.35×` 温和软平局校准以吸收静态 PerfModel 与实测耗时偏差、同时不阻碍跨配额容量解锁替换）与 64 B 对齐 2D 地址感知 First-Fit 在任意指定容量档位 `Q`（默认 J6P `0,2,4,6,8,12,16,20,24 MiB`，S6P `0,2,4,6,8,12 MiB`，支持 `--sim-l2m-quotas` 自定义）下重新装箱；
  - 对每个 `Q` 通过 `slot_spans` 差分数组积分同步输出 1μs 连续时间 L2M 占用率曲线、L2M 读写带宽曲线与 DDR 激活 Spill 曲线，并在原编译档位同时给出**流量误差 `err_pct_of_heap` + 占用率曲线 `occ_mae_mb` / `occ_pearson_r` 双重闭环自检**；支持从任意编译版本（`0M / 4M / 6M / 12M / 24M`）双向推演（缩容与扩容），在 HTML 报告中可一键切换查看全页联动曲线与 KPI。

## 4. 账本四：动态频率双分母 TOPS 与多核并行度
- **理论代价模型峰值分母（Cost-Model Peak）**：`4 TAE × 4096 MAC/cycle × 2 ops/MAC × freq_GHz`，反映相对于芯片硅片绝对算力上限的利用率。
- **实测微基准上限分母（Measured Microbench Limit）**：扣除流水线填充与指令发射开销后的同精度最高可达上限（随板端实测频率等比例缩放），用于判断算子是否已贴近硬件实测天花板。
- **MoE / 条件子设备优雅降级**：当模型包含条件执行子图导致静态反汇编指令条数与单次运行动态日志非 1:1 时，`run_hwperf_analyzer.py` 捕获 `AlignmentMismatchError` 自动回退至 L1 整芯片分析并在 HTML 顶部醒目提示降级原因，绝不中断流水线或产出错位曲线。
