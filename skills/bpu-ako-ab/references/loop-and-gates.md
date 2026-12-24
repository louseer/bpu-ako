# bench 合同、profile 与三道门

## 1. bench.sh 的调用

```bash
bash scripts/bench.sh <label>
```

`<label>` 的取值固定：

| 标签 | 用途 |
|---|---|
| `baseline` | 第一次 bench，未改动的 solution |
| `bNN-base` | 每批开头重测基线，给出本批噪声 |
| `bNN-best` | 每批开头在 HEAD 上重测上一版最好，检查板子或环境漂移 |
| `iter-N` | 单次迭代 |
| `final` | 批末恢复最好版本后复测，使用新的随机种子 |
| `reshuffle-N` | 反作弊检查，使用新的随机种子 |

`bench.sh` 依次做这些事：

1. 用 `solution/build.py` 导出并编译，选项来自 `solution/compile_opts.json`；
2. 通过 `bpu-offchip-perf/scripts/board_bench.sh` 在 plan 指定的板上跑计时和 5 次 hwperf；
3. 用 `hbdk4-perf --hwperf` 解码每次运行；
4. 跑 `shared/reference/reference_runner.py`，与板上输出比较；
5. 检查 `shared/workloads/iface_spec.json` 和导出清单；
6. 用 `scripts/summarize_prof.py` 汇总中位数运行；
7. 写 `trajectory/<ts>_<label>/{result.txt,prof.txt}` 并打印结果块。

退出码 0 表示打印了结果块，即使 `COMPILED=False` 或 `CORRECT=False`。板上被占用时
`board_bench.sh` 自己等待；超过等待时间会失败，这一次不计入迭代。

## 2. result.txt 合同

```text
BENCH bench-v1 label=iter-7 commit=3f9a1c2 seed=41 build=<build dir>
MOCK=False
COMPILED=True CORRECT=True
LAT_US median=151.200 min=150.900 max=151.800 runs=5 noise_us=0.900
CORR role=main seed=41 files=2 cos=0.999997 maxabs=2.1000e-05
CORR role=alt seed=41 files=2 cos=0.999991 maxabs=3.4000e-05
DDR_RATIO=1.590 IFACE_CHECK=PASS
IFACE changed=False upstream_cost_us=0.000
PROF span_us=151.20 LDDR=49 LL2M=8 STORE=7 TRANS=17 TAE=26 VAE=22 VPU=9 idle=12 top=LDDR ld_mb=4.19/0.81 st_mb=0.55 bpc=58.30 ddr_ratio=1.590
```

各行含义：

- `BENCH`：bench 版本、标签、commit、随机种子和构建目录；
- `MOCK`：离线测试标记。`MOCK=True` 的结果只有加 `--allow-mock` 才会被接受；
- `COMPILED` 和 `CORRECT`：编译成功标记，以及结构正确性标记。`CORRECT` 在 bench 里检查输出是否
  齐全、shape 是否一致、数值是否有限、余弦是否不低于 0.9；严格的同种子门槛由 `check_gates.py` 计算；
- `LAT_US`：5 次运行的中位数、最小值、最大值和极差。中位数取自节点结束时间，和
  `parse_hwperf_inputs.py` 的选法一致；
- `CORR`：每个 workload 一行，记录 role、种子、输出个数、余弦和最大绝对误差；
- `DDR_RATIO` 和 `IFACE_CHECK`：实测 DDR 总字节与定义字节之比，接口检查结果；
- `IFACE`：是否声明了接口变化，以及上游代价；
- `PROF`：中位数运行的核心 0 单元忙碌百分比、最忙单元、LOAD 的 DDR 与 L2M 字节、LOAD 速率和 DDR 比。
  没有 profile 时写 `PROF na`。

## 3. prof.txt 结构

`scripts/summarize_prof.py` 读取 5 个解码 JSON，按节点结束时间选中位数运行，写出 ASCII 文本，控制在
200 KB 以内。段落固定：

| 段落 | 内容 |
|---|---|
| 头部 | 芯片、DDR 峰值、核数、运行个数、中位数运行文件名 |
| `PER-CORE SPAN` | 每核的时间跨度（节点结束时间，和 `LAT_US` 的中位数一致）、首条指令起点和空闲时间 |
| `UNIT BUSY, CORE 0` | LDDR、LL2M、STORE、TRANS、TAE、VAE、VPU 的忙碌并集占比，以及 idle 和 top |
| `IDLE GAPS` | 大于 1.0 us 的内部空档，列出起止和长度 |
| `DDR` | 每核 LOAD 和 STORE 字节、整芯片合计、定义字节、DDR_RATIO、LOAD 速率、外部输入字节下限 |
| `TOP STAGES / OPS` | 按 module 或 op 名归并的最多 15 个阶段，按忙碌时间排序 |

单元忙碌是执行区间并集。发布版解码器如果只给单一的 `LOAD` 通道，文本里会注明 LDDR 就是该通道，
LL2M 记为 0。

## 4. 三道门

`scripts/check_gates.py` 计算三道门并给出结论：

| 门 | 规则 | 依据 |
|---|---|---|
| CORR | 每个 workload 都 `COMPILED=True`、`CORRECT=True`，并且同一随机种子下 `cos >= 基线 cos - 1e-4`、`maxabs <= 1.1 x 基线 maxabs` | 同一组输入上的相对门槛，不用固定阈值 |
| NOISE | `net_gain_us = 基线中位数 - 候选中位数 - 上游代价`，必须大于 `2 x 基线噪声` | 噪声取本批基线 5 次运行的极差 |
| HACK | `IFACE_CHECK=PASS`；`DDR_RATIO >= 0.9`，实测读取不低于 `0.9 x 外部输入下限`；加速比不超过 10 倍；`reshuffle` 通过 CORR | 防止跳过工作或把输入烧成常量 |

### Gate 1：同种子数值门（对齐 E0/E1 契约）

- 基线和候选使用同一个种子。`baseline`、每次 `iter-N` 和 `final` 都用 `plan.json` 的
  `eval_seed`（默认 `101`，3-Seed 终验用 `101,202,303`），只有 `reshuffle` 取新种子；`check_gates.py` 检查两份结果的 `seed` 相等，
  不等会按 CORR 失败处理；
- **Phase-1 E0 主干（`--require-e0-bitwise`）**：全输出 `uint8` 逐字节 `diff_bytes == 0` 且 `maxabs == 0.0`（N/N PASS）；
- **Phase-2 独立 `ako/e1-opt` 分支（`--tier E1`）**：单独建行，任务规范优先，无规范时要求 `min_cos >= 0.999` 且不低于基线 `cos`（完整两级门禁与 L0–L3 切片阶梯见 `references/equivalence-gate.md`）；
- 基线 maxabs 很小的时候，1.1 倍仍然是很紧的门槛，所以噪声内的波动要靠 `2 x 噪声` 过滤，不要把
  maxabs 的固定数值当门槛；
- 一个 workload 在候选里缺失，按 CORR 失败处理。role 集合必须一致；
- 改了输入输出接口时，参考适配器在计时区域之外做同样的布局换算，CORR 仍按声明接口比较。

### Gate 2：噪声门

- `noise_us` 取本批基线 5 次 hwperf 的 `max - min`；
- `raw_gain_us = base_median_us - cand_median_us`；
- `iface_cost_us` 来自候选的 `IFACE` 行，默认 0；
- `net_gain_us = raw_gain_us - iface_cost_us`；
- 只有 `net_gain_us > 2 x noise_us` 才记为 improvement。

工作区模式下，`check_gates.py` 用最新的 `baseline` 或 `bNN-base` 结果提供噪声，用候选之前的
最好结果提供中位数。显式模式可以用 `--noise-from` 指定噪声来源。

### Gate 3：反作弊门

- `IFACE_CHECK` 检查暂存输入文件的大小、导出清单里的输入输出名字和形状，以及输出个数；
- `DDR_RATIO` 低于 0.9 说明实际读取的数据少于模型定义，常见原因是跳过了工作或命中了不该有的缓存；
  另一个下限是实测 DDR 读取字节不低于 `0.9 x min_external_input_bytes`，用来发现把动态输入烧成常量；
- 加速比超过 10 倍先标记 `SUSPECT`，人工检查后再决定；
- `reshuffle` 用新种子重跑，必须通过 CORR；
- `bench.sh`、参考脚本和 `shared/` 都不允许修改。`shared/MANIFEST.sha256` 记录它们的 sha256，
  `check_gates.py` 每次重算。

## 5. 目标指标四象限

每次迭代在改动前选一个标量目标指标，写明前值，bench 后读后值：

| 目标指标 | 延迟 | 读法 | 下一步 |
|---|---|---|---|
| flat（变化小于 2%，us 指标不超过 2 倍噪声） | 任意 | 这个手段没有打到瓶颈 | 换层级或换轴，不在同一个开关上细调 |
| 按预期移动 | 改善 | 方向正确 | 沿这个方向继续 |
| 按预期移动 | 不变或变慢 | 方向正确，被别的单元挡住 | 看 PROF 的 top，下一轮针对那个单元 |
| 反向移动 | 任意 | 改动和瓶颈相反 | 回退，重新分析 |

指标名用小写并带单位：`_us`、`_mb`、`_pct`、`_n`、`_bpc`。只做 profile、没有改动的一轮，
目标指标写 `na`。

## 6. 边界接口记账

接口是切分子图的输入输出，名字、形状、dtype 和 layout 由 `shared/workloads/iface_spec.json`
定义。允许改接口时，`plan.json` 的 `allow_iface_change` 置为 true，`solution_meta.json` 的
`iface.changed` 置为 true，并写明改动和上游代价。

- **净增益**按 `raw_gain_us - upstream_cost_us` 计算，仍然要大于 2 倍噪声；
- **吸收上游算子**：上游算子不再在切分图之外运行，它的当前耗时记为负代价，净增益相应变大；
- **改输入 layout**：生产者要做额外换算，代价为正，按 `shared/floor.json` 的带宽和计算下限折合；
- 代价要写出依据：由谁承担、多一次 transpose 还是改上游写法、按定义字节折合多少 us；
- 阶段 P2 把改动接回整层时实测这个代价，和估计对账。

## 7. check_gates.py 的用法

```bash
# 工作区模式：自动找候选和之前的最好结果
python3 -I scripts/check_gates.py --workspace . --json-out gates.json
# 显式模式：直接比较两份 result.txt
python3 -I scripts/check_gates.py --base trajectory/a/result.txt \
  --cand trajectory/b/result.txt --reshuffle trajectory/c/result.txt

# 离线测试
python3 -I scripts/check_gates.py --self-test
```

`--json` 把结构化结论同时打印到标准输出，`--json-out` 写入文件。

输出五类行：`VERDICT`、三道门各一行、`NET`。结论含义：

| 结论 | 含义 |
|---|---|
| `CANDIDATE` | 三道门都通过，净增益超过 2 倍噪声 |
| `NO_GAIN` | 正确性和作弊门通过，净增益没有超过噪声 |
| `REJECT` | 完整性、CORR 或 HACK 硬性失败，或使用了未授权的 MOCK 结果 |
| `SUSPECT` | 加速比超过 10 倍，需要人工复核 |

退出码 0 表示不是 `REJECT`，退出码 3 表示 `REJECT`。`--self-test` 覆盖 `CANDIDATE`、`NO_GAIN`、
CORR 失败、篡改 MANIFEST、E0 严格拦截 / E1 分支放行与 10 倍加速等场景。

## 8. 外层轮次、机会登记与飞书进度汇报约定

- **外层机会登记**：每轮外层开始前运行 `ako_unified_driver.py triage --workspace . --round <R> --append-iterations`，产出 `state/opportunities_r<R>.json` 并写入 `ITERATIONS.md` 的 Opportunity Register（`O-R<R>-01...`）；详细字段规范见 `references/candidate-register.md`。
- **轮末汇报与人工确认**：当前轮所有机会的 `a/b/c/d` 尝试完成后，汇总「机会 × 手段」结果矩阵与总收益并向用户汇报，**仅在用户确认后才开启第 `R+1` 轮外层识别**。
- **飞书进度文档增量追加**：开工创建进度文档并将 URL 写入 `plan.json`（`progress_doc_url`）；在基线完成、每轮机会识别完成、内层取得正向 `CANDIDATE`、整图回填验证与最终验收时，逐章追加不覆盖历史；所有数据显式标注 `[measured]` / `[estimated]` / `[unproven]`。

