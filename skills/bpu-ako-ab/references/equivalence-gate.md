# E0 / E1 等价门禁、L0–L3 切片先验阶梯与测量契约

## 1. 两级等价门禁（默认高优 E0 主干 → 后置独立 `ako/e1-opt` 分支 E1）

| 等价档位 | 术语定义 | 允许的优化手段 | 强制校验标准（3-Seed 默认 `101,202,303`） | 归属轨道 |
|---|---|---|---|---|
| **E0（默认硬门禁）** | **数值等价（0-Byte Bit-Exact）** | 纯布局、无损算子融合、同源兄弟合批、`E-CSE`/`E-REDUND`/`E-FUSE`、块级 `HpcContext`、单点 `lg=60`、0-CPU `replace_index_type`、端口契约对齐 | **全部输出 `uint8` 逐字节完全一致（`diff_bytes == 0`，`maxabs == 0.0`，N/N PASS）**；切片与整图各验一次；`check_gates.py --require-e0-bitwise` | **Phase-1 主干（封板 tag `ako-e0-sealed`）** |
| **E1（显式探索档）** | **数学等价（定点舍入重排）** | `E1-COMMUTE`（`Resize2d <-> 1×1 Conv`）、`E1-RMSNORM`（分解态→`hbir.rms_norm`）、`E1-MIXED-FUSE`（跨 `out_fq` 合批）、PyTorch 数学等价重写 | **单独建行，绝不混入 E0 主干**：任务规范优先；无任务规范时 **`min_cos >= 0.999` 且不低于基线 `cos`**，`0 CPU hbtl`，且须在 **E0 最优延迟之上继续获得 `> 2×noise` 净收益**；`check_gates.py --tier E1` | **Phase-2 独立分支 `ako/e1-opt`** |
| **E2 / E3** | 近似 / 精度有损变换 | 降精度、近似算子、结构剪枝等 | **仅作探索记录，不作 AKO 验收交付**；严禁静默并入主干 | 仅探索 |

- 随机输入默认 3-Seed `101,202,303`（`plan.json` 默认 `eval_seed: 101`），**无需向用户索要真实业务数据**即可跑通完整等价门禁；
- `reshuffle` 反作弊复测使用新随机种子，必须同步通过对应档位的 `CORR` 门禁。

## 2. L0 → L3 切片先验与整图回填阶梯（内层 `e` 层纪律）

严禁在整图冷缓存上盲目试错！内层每次 `a / b / c / d` 尝试均遵循「切片先验 → 整图回填」阶梯：

| 阶梯 | 粒度 | 用途与准出条件 |
|---|---|---|
| **L0** | 微图 / 单子模块 | 验证新机制是否触发 `b30-opt` / `Codegen Failed` 或 7 大禁区（秒级编译） |
| **L1** | 热点切片（`scan_and_slice_bc.py slice`） | 快速筛选 `a/b/c/d` 单变量候选；通过对应 E0/E1 门禁 + `> 2×noise` 收益后方准进入整图 |
| **L2** | 整层 / 完整子网 | 多区域组合或边界接口代价对账（确认无跨模块 `BARRIER_RISK_OVERLAP` 干扰） |
| **L3** | 整图整合与终验（`apply_full_recipe.py`） | 全图重编（强制开启 `--cache-dir` Warm-Cache-First + `--ref-hbm` 锁定基线 L2M），执行 1+5 hwperf（终验 +10 次纯计时）+ 3-Seed E0/E1 + `0 CPU hbtl` + `unknown_location == 0` + 必要时 `loo-ablate` 边际裁决 |

- **双指标验收**：整图回填必须同时核验「目标段内 idle / spill 缩减」与「端到端整网延迟净下降 > 2× 噪声」；若切片赢而整图未赢，先查跨段调度迁移、L2M 争用与接口边界代价，如实记入 `Negative Results`。

## 3. 测量、编译与共用板硬契约

1. **测量口径**：1 次预热 + 5 次 hwperf 中位数（终验追加 10 次纯计时）；每批开头重测基线得 `noise_us = max - min`；所有报告数字必须标注 `[measured]` / `[estimated]` / `[unproven]`。
2. **编译 Provenance**：每次编译记录 `source`（`fresh | prebuilt`）、完整编译命令、`wall/codegen` 耗时、HBM SHA-256、wrapper exit 与产物错误（wrapper 非 0 但 HBM 可加载标「产物可用、CI 待修」，不得算 clean）；SHA-256 相同的 HBM 不重复上板。
3. **编译铁律**：`max_layer_group_size` 必须作为 `compile()` 顶层关键字参数（禁放 `extra_params`），且默认仅测 `lg=60` 单值；L2M 默认严格锁死与 baseline 等同；严禁触碰 `convert()` 后的 backend `.bc`。
4. **多核决策门**：多核拆分不是默认选项；每个新模型/场景启动时显式询问用户是否允许改变核数，未获同意时保持原部署核数。
5. **共用板与安全红线**：一律真板实测（禁仿真充结论）；严禁 `RemoteBPU`、`Hbm.feed(remote_ip=...)`、`Graph.perf(remote_ip=...)`；共用板（`10.64.61.25` / `10.103.122.120`）强制 120s 空闲守卫且一板一工单，不擅自换板。
