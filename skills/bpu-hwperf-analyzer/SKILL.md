---
name: bpu-hwperf-analyzer
description: 'Standalone Horizon BPU (J6P nash-p, J6H nash-h, J6M nash-m & S6P nash-starry-p) read-only on-board benchmarking, multi-board pool scheduling (`board_pool.py`), multi-core HWPERF timeline & effective bandwidth / dual-denominator TOPS profiling, offline L2M What-If bandwidth simulation (`l2m_whatif_simulator.py`), and 1:1 B30 ACU/VPU instruction disassembly for 1-us L1M (8 MiB/core J6P/J6H/S6P, 6 MiB/core J6M) & L2M (24 MiB J6P/J6H / 12 MiB S6P; J6M has no L2M) live-range occupancy + 5-way DDR spill classification, producing a single-file zero-dependency All-in-One interactive HTML report (published via OE-bucket + hviz). ROUTING BOUNDARY: Use directly ONLY for standalone measurement, disassembly, or offline L2M What-If without optimization; whenever the user asks to optimize/speed up a model, enter via `bpu-ako-ab` (AKO unified entry, which invokes this skill internally). Dynamically queries live BPU clock frequency from board sysfs devfreq. Trigger on: 上板测速, hwperf, BPU 性能剖析, 有效带宽, 定义字节, 双分母 TOPS, L1M/L2M occupancy, 片上活区水位, HBM 反汇编联动, 激活写 DDR / spill 分析, 离线 L2M 带宽测算, What-If 测算, 四账合一报告, Tile 窗口下钻, 框选区间统计, J6H, nash-h, J6M, nash-m, 10.64.32.229, 10.64.32.237, 10.103.122.129, 10.64.32.115, 10.64.32.232, 10.64.61.147, 10.68.6.101, 10.64.61.25, 10.103.43.130, 10.64.32.133, 10.103.43.129, 10.64.32.91, 10.64.32.86, 10.64.32.90, 10.103.122.120.'
---

# bpu-hwperf-analyzer：BPU 整芯片与片上微架构四账合一性能剖析器

合并统一原 `bpu-offchip-perf`（板端安全实测 + 多核整芯片有效带宽 + 双分母 TOPS + Tile 窗口下钻）与 `bpu-onchip-mem-occupancy`（B30 64-bit ACU 反汇编 1:1 对齐 + 1μs L1M/L2M 精确活区占用率 + DDR 五分类流量与 Spill 诊断），原生覆盖 **J6P (`nash-p`)**、**J6H (`nash-h`)**、**J6M (`nash-m`)** 与 **S6P (`nash-starry-p`)** 全部 15 块开发板（8 J6P + 3 J6H + 3 J6M + 1 S6P），并支持从板端实时读取 BPU 运行频率自动换算峰值（兼容未来 J6P 提频版本）。

## 核心能力速览

1. **多板统一安全上板、动态选板调度 + 实时频率采集（`scripts/board_bench.sh` + `scripts/board_pool.py`）**：
   - 自动解析 `~/.horizon/.env.board` 与 `boards.json` 纳管全部 15 块开发板（8 块 J6P + 3 块 J6H + 3 块 J6M + 1 块 S6P）：
     - 专属 J6P Matrix B（千兆 / 常规首选）：`10.64.32.229`（`/map/oe-skill-test`，2 GiB ION，25G `/map`，`BPULib 2.2.20`）
     - 大内存 J6P Matrix B（10 GiB ION / `/tmp`）：`10.64.32.237`（`/tmp`，10 GiB ION，千兆；`/map` 仅剩 ~2.6G 切勿写入，`BPULib 2.2.20` / FW `1.1.30`）
     - 专属 J6P Matrix B（千兆 / 常规并行池）：`10.103.122.129`（`/map/oe-skill-test`，2 GiB ION，19G 可用，`BPULib 2.2.20` / FW `1.1.17`）
     - 超大内存 J6P Matrix B（大模型首选）：`10.64.32.115`（`/map/oe-skill-test`，**16 GiB ION**，25G `/map`，`BPULib 2.2.20`）
     - 专属 J6P Matrix B（常规并行池）：`10.64.32.232`（`/map/oe-skill-test`，2 GiB ION，25G `/map`，`BPULib 2.2.20`）
     - 大内存 J6P（5G 网口）：`10.68.6.101`（`/userdata/oe-skill-test`，5.79 GiB ION）
     - 专属 J6P：`10.64.61.147`（`/map/oe-skill-test`，2 GiB ION）
     - 专属 J6H Matrix B（`nash-h` / `b30h` / B30PA，3 核 1.5 GHz，8 MiB L1M，24 MiB L2M，4 TAE / 5 VAE / 6 AAE / 4 TRANS，2 VPU×2 EE×32 lanes，DDR 204 GB/s，2 GiB ION，1000Mb/s，J6P 底软）：`10.103.43.130`（`/map/oe-skill-test`，25G `/map`）、`10.64.32.133`（24G `/map`）、`10.103.43.129`（`/map` 仅剩 ~5.9G，注意空间）
     - 专属 J6M Matrix V1.1（`nash-m` / `b30g2` / B30GA，1 核 1.5 GHz，6 MiB L1M [12×4096]，物理无 L2M，3 TAE / 3 VAE / 3 AAE / 3 TRANS / 2 Load / 2 Store，2 VPU×1 EE×32 lanes [384/192/96 GOPS]，SFU=4，INT32 TAE 后处理，DDR 76.8 GB/s / QoS 40 GB/s/核 / CMN 52.8 GB/s，无 FP16 VAE / 无 BF16 VPU / 无 Scatter AAE，ION 1.62 GiB）：`10.64.32.91`（`/map/oe-skill-test`，24G `/map`）、`10.64.32.86`（11G `/map`）、`10.64.32.90`（7.4G `/map`）
     - 办公室共用 J6P：`10.64.61.25`（`/tmp`，8 GiB ION，强制连续 `>=120s` 全核空闲守卫 + `0.5s` 异己进程监控）
     - 办公室共用 S6P：`10.103.122.120`（`/tmp`，45 GiB ION，强制连续 `>=120s` 全核空闲守卫 + `0.5s` 异己进程监控）
   - 支持 `--board auto`（调用 `scripts/board_pool.py pick` 按池优先级/空闲/ION/磁盘/根分区/温度/网口自动选板，并自动加本地+板端双层软租约防并发抢板，退出/中断 `trap` 自动清理并释放租约；同一实验的 A/B 验收仍须锁定同板）以及 `board_pool.py status` / `release` / `export-agent-opt`（导出 `hbdk-agent-opt` `boards:` YAML）。
   - 多工单并发上板内置 `scripts/board_lock.py` 宿主机级全局优先级 + 跨工单公平轮转队列（`/tmp/bpu_board_queue_<uid>` + 板端 `/tmp/hbdk-agent-opt.board-lease` 联合互锁），自动回收死进程/僵尸进程票据、清洗尾引号 IP，并自动将 `10.68.6.101` 的默认远端目录修正为 `/userdata/oe-skill-test`、`10.64.32.237` 修正为 `/tmp`、共用板修正为 `/tmp`。
   - 自动读取板端 `/sys/devices/system/bpu/bpu0/devfreq/*/{cur_freq,max_freq,governor,available_frequencies}` 写出 `$OUT/board_meta.json`（当 `governor` 为 `performance`/`ondemand`/`simple_ondemand` 时自动取 `max(cur_freq, max_freq)` 防止闲时降频误判），下游无需手工传频率即可精准适配 1.50 GHz J6P、提频版 J6P 与 1.80 GHz S6P。
   - **红线约束**：严禁使用 `RemoteBPU`、`Hbm.feed(remote_ip=...)`、`Graph.perf(remote_ip=...)`。
2. **J6P + J6H + S6P 同构双层剖析（`scripts/run_hwperf_analyzer.py`）**：
   - **Layer 1（整芯片多核宏观层）**：解析 1..N 次 `hbdk4-perf` JSON 取中位数运行，结合部署 `.bc` 去重（`repeat/split/onlycore`）计算整芯片有效带宽、流量放大比、动态频率双分母 TOPS（理论代价模型峰值 & 实测微基准上限），自动抽取忙碌占比 `>=3%` 阶段的 3-Tile 微秒窗口。
   - **Layer 2（B30 ACU 64-bit 反汇编微观层，J6P/J6H 与 S6P 同时全开）**：提取 `.horizon.acu_elf`、`.horizon.debug_info` 与 `hbrt4-disas --internal` GPR 映射（自动探测并注入 `libbpu.so.2` 动态库搜索路径，自动跳过 `resizer_inst` 非 ACU 任务），与 `.core_0.log` 1:1 对齐（含 24-bit 时间戳反缠绕与多频时钟校准），输出 **1μs 连续时间 L1M（J6P/J6H/S6P 8 MiB/核、J6M 6 MiB/核，支持 VPU/SPU 三界切换）与 L2M（整芯片 J6P/J6H 24 MiB / S6P 12 MiB；J6M 无 L2M）精确活区曲线**、**离线任意 L2M 配额 What-If 占用率与 Spill 推演引擎（`scripts/l2m_whatif_simulator.py`，无需重编 HBM）**、**L2M `load_ratio` 复用率审计** 及 **DDR 五分类流量（Weight Load / Temp Spill Load / ModelInput / Temp Spill Store / ModelOutput）**。
   - **离线设置不同 L2M 配额推演占用率曲线（`--sim-l2m-quotas`）**：合并 `region_5000`（DDR Heap）与 `region_6000`（L2M Heap）统一重建 64B 槽位生命周期与张量聚合单元，复刻 HBDK4 `HbdkPromoteL2mPass`（`allocScore = loaded_bytes / lifetime` + 64B 对齐 2D 地址感知 First-Fit），无论原 `.hbm` 编译时是 `0M / 4M / 6M / 12M / 24M`，均支持向下缩容与向上外推（J6P/J6H 默认 `0,2,4,6,8,12,16,20,24 MiB`；S6P 默认 `0,2,4,6,8,12 MiB`；J6M 物理无 L2M 自动跳过 What-If 并返回 `supported=False`），同步产出对应配额的 **1μs L2M 占用率曲线、L2M 读写带宽曲线、DDR 激活 Spill 曲线与原编译档自检误差**。
   - **多顶层模块自动剥离与跨变体颜色严格一致**：`phase_classifier.py` 自动识别多个并列外层容器前缀，细分出清晰的模块语义阶段，且多变体合并时统一重映射全局调色板。
   - **零 `debug_info` 的 VPU & VAE 有效算力反汇编（`scripts/vpu_disas_engine.py`）**：即使生产编译剥离了 `.horizon.debug_info`（`details=[[]]`），仍从 `.core_0.log` 的 `Vpu0/Vpu1` 硬件事件与 HBM 内嵌 `.horizon.vpu_elf`（64-bit VPU ISA、后向循环行程推导、`CB0` 标量与 L1M 张量指针）+ `.horizon.acu_elf`（`Ipb32Vpu` / `Apb32Iaid` / `VAE` 触发链）1:1 对齐还原 VPU 真实忙碌时长、微秒级 VPU & VAE `GOPS` 单轴曲线、VPU `CB0` L1M 活区包络以及 Kernel 级有效算力与算术强度表。
   - **MoE / 条件子设备无感降级**：若条件分支导致静态与动态指令非 1:1 对齐，自动捕获 `AlignmentMismatchError` 无感回退至 L1 模式并在 HTML 顶部标注原因。
3. **单文件 All-in-One 零依赖全双向联动交互报告（`html/build_unified_html.py`）**：
   - 单个 HTML 同时内置：**多变体可点击对比表与一键切换**（含 TAE TOPS、VPU 忙碌与 GOPS、三档 MAC 利用率）、顶部 **「① 全局时间线 + 片上活区 + 单轴同步曲线」** 与 **「② Tile 微秒级窗口下钻（含一键跳回全局 L1M/L2M 窗口）」** 双视图 Tab；
   - **严格单 Y 轴设计 + VPU Kernel 拆解表**：消除双轴混排反模式，提供 `#compChartMode` 单轴切换（TAE 矩阵 `TOPS` / 核心单元忙碌率 `0–100%` / VPU & VAE 矢量 `GOPS`）、独立常驻 VPU & VAE 单轴算力画布 `#cvVpu` 以及 `#vpuKernelTable` 反汇编算子族拆解表；
   - **默认拖拽即框选自动放大（Brush-to-Zoom）**：在任意时间线或五联单轴曲线上直接鼠标左键拖拽，实时高亮预览框并在松手瞬间自动放大至所选微秒窗口，全页 KPI、7 硬件单元忙碌率、阶段四账表同步重算；
   - **全景缩略导航条（Overview Minimap）+ 多级缩放栈**：顶部常驻全长缩略条实时标示当前放大视窗（支持点击/拖拽平移），配合 `↩ 返回上一级 (Backspace)`、滚轮无级缩放、`Alt/Shift + 拖拽` 平移、以及切换「纯框选统计（不缩放）」双模式；
   - **~20,000 条 0.5μs 细粒度硬件指令泳道 + VPU/SPU L1M 三界切换 + 交互式 L2M 容量推演切换条（支持一键切换 `0M / 2M / 4M / 6M / 8M / 12M / 16M / 20M / 24M`，实时联动 L2M 占用率曲线、DDR Spill 曲线、顶部 KPI 与可点击扫描汇总表）**。

## 标准工作流

### Step 1：上板采集 `hwperf` 与实测频率（已有产物可跳过）

```bash
S=~/.claude/skills/bpu-hwperf-analyzer
bash "$S/scripts/board_bench.sh" \
  --board 10.64.61.147 \
  --hbm /path/to/model.hbm \
  --model <graph_name> --cores 0 \
  --inputs /path/to/inputs_dir \
  --runner-dir /path/to/runtime/aarch64_unknown_linux_gnu/nash \
  --out /path/to/exp_out --runs 5 --hwperf 1
```

### Step 2：一键解码、四账合一提取、生成 All-in-One HTML 并发布 `OE-bucket + hviz`

```bash
S=~/.claude/skills/bpu-hwperf-analyzer

# 若需解码板端原始 hwperf*.bin（务必使用 --hwperf-bins，内部自动加 --enable-log 生成 .core_0.log）：
python3 "$S/scripts/run_hwperf_analyzer.py" \
  --label baseline --display "Baseline (lg=default)" \
  --hbm /path/to/model.hbm \
  --hwperf-bins /path/to/exp_out/hwperf/out_r*/hwperf*.bin \
  --bc /path/to/model_convert.bc \
  --out-dir /path/to/exp_out/analysis_base

# 若需自定义离线推演的 L2M 配额档位（如增加 3M/10M/14M），追加 --sim-l2m-quotas：
python3 "$S/scripts/run_hwperf_analyzer.py" \
  --label opt_v1 --display "Optimized (lg=60 + HpcContext)" \
  --hbm /path/to/opt.hbm \
  --decoded /path/to/opt_out/decoded/r*/*.json \
  --hwperf-log /path/to/opt_out/hwperf/r3.core_0.log \
  --bc /path/to/opt_convert.bc \
  --sim-l2m-quotas 0,2,4,6,8,10,12,16,20,24 \
  --extra-bundle /path/to/exp_out/analysis_base/bundle_baseline.json \
  --out-dir /path/to/opt_out/analysis_opt \
  --oe-bucket-dir /horizon-bucket/OE-bucket/users/qiang01.liu/<project>/perf_reports \
  --verify-playwright
```

### Step 3：报告交付规范（硬性要求）
- 所有 `.hbm`、`.bc`、JSON 载荷与生成的 `.html` 统一持久化至 `/horizon-bucket/OE-bucket/users/<当前用户>/<project>/`（严禁写入其他用户目录，严禁将大体积 HTML/JSON 作为飞书附件上传）。
- 交付前对打印出的 `https://hviz.aidi.hobot.cc/file/static?filePath=...` 静态链接执行 `curl -sI` 确认返回 `HTTP 200 OK`（严禁用 `hviz` 直接链接裸 `.md` 文件）。

## 目录与模块说明

| 文件 | 作用 |
|---|---|
| `scripts/board_bench.sh` | 15 块 J6P/J6H/J6M/S6P 开发板统一安全上板（含 `--board auto`）、120s 空闲守卫、实时 `devfreq` 采集写 `board_meta.json` |
| `scripts/board_pool.py` | 多板并发探活看板（`status`）、按空闲/ION/磁盘/网口自动选板（`pick`）与 `hbdk-agent-opt` `boards:` YAML 导出（`export-agent-opt`） |
| `scripts/board_lock.py` | 宿主机级跨工单全局优先级 + 公平轮转板卡互斥队列（`status` / `run` / `acquire_board`）与安全 `remote_root` 自动映射 |
| `scripts/run_hwperf_analyzer.py` | 一键总编排（解码 → L1 → L2/自动降级 → 单文件多变体 HTML → Playwright → `OE-bucket`/`hviz`） |
| `scripts/chip_specs.py` | J6P/J6H/J6M/S6P 物理参数、`~/.horizon/.env.board` 解析、四级动态频率读取与双分母 TOPS 线性换算 |
| `scripts/phase_classifier.py` / `phase_rules.py` | L1 与 L2 共用的语义阶段分类器（JSON 规则 / MoE 预设 / `#hbdk.debug_info` `Mod` 零配置自动聚类） |
| `scripts/parse_hwperf_inputs.py` | Layer-1 整芯片与多核去重有效带宽、双分母 TOPS、3-Tile 放大窗口提取（兼容旧 4 文件 CLI） |
| `scripts/acu_disas_engine.py` | B30 64-bit ACU ELF/FlatBuffer 解析、GPR 映射、24-bit 时间戳自动校准、1μs 连续时间活区积分 |
| `scripts/vpu_disas_engine.py` | 零外部依赖 `.horizon.vpu_elf` 64-bit VPU ISA / 循环行程 / `CB0` 解码与 ACU `Ipb32Vpu`/`Apb32Iaid`/`VAE` 算力提取器 |
| `scripts/extract_mem_occupancy.py` | Layer-2 核心提取器（完整保留 `bpu-qat-bc-hpc-opt` 所需的全部导出符号与 CLI） |
| `scripts/l2m_whatif_simulator.py` | 离线任意 L2M 配额（0–24M J6P / 0–12M S6P / J6M 无 L2M）2D First-Fit 占用率与 DDR Spill 曲线推演引擎 |
| `html/build_unified_html.py` / `unified_template.py` | 零外部依赖单文件 All-in-One 融合 HTML 构建器 |
| `html/verify_html.py` | Playwright 无头浏览器渲染、视图切换与框选冒烟测试 |
| `scripts/scan_2ms_windows.py` | 只读 2ms 时间线窗口低算力（C1/C2/C3）扫描器，支持 `decoded.json` 与 `debug=False` ACU `occ.json` 回退及重复模块家族 `<prefix>.<idx>` 聚类 |
| `references/boards-and-peaks.md` | 15 块板卡配置、多板调度与租约规则、J6P/J6H/J6M/S6P 同构与差异、动态频率换算表 |
| `references/metrics-and-methodology.md` | 四账合一指标定义与算法方法学 |
| `references/b30_acu_isa_and_memory.md` | B30 64-bit ACU 指令位域与 24-bit 时间戳校准细节 |
