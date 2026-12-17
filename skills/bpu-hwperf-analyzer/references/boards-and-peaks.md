# BPU 开发板清单、物理规格与板端动态频率口径

## 1. 四块开发板纳管清单（`~/.horizon/.env.board`）

| 板卡角色 | IP | 芯片 / March | 工作目录 | 空闲检查 (`IDLE_SPAN`) | 适用场景与 ION 限制 |
|---|---|---|---|---|---|
| 专属 J6P 开发板 | `10.64.61.147` | J6P (`nash-p`) | `/map/oe-skill-test` | `10 s` | 日常快速评测，单次 ION 约 2 GiB 上限 |
| 大内存专属 J6P 板 | `10.68.6.101` | J6P (`nash-p`) | `/userdata/oe-skill-test` | `10 s` | `> 2 GiB` 大模型（LLM / VLM / 42 GB 可用磁盘） |
| 办公室共用 J6P 板 | `10.64.61.25` | J6P (`nash-p`) | `/tmp` | **强制 `120 s`** | 多人共用，跑前 120s 全核 0 占用检查 + 跑中 `0.5s` 异己进程守卫 |
| 办公室共用 S6P 板 | `10.103.122.120` | S6P (`nash-starry-p`) | `/tmp` | **强制 `120 s`** | 多人共用，S6P 1.8 GHz / 12 MiB L2M / 273 GB/s DDR 评测 |

### 共用板红线规则
1. **严禁使用** `RemoteBPU`、`Hbm.feed(remote_ip=...)`、`Graph.perf(remote_ip=...)`，这些接口会抢全局锁并误删 `/tmp/verifier_*`。
2. 统一通过 `scripts/board_bench.sh` 执行：仅创建隔离目录 `${REMOTE_ROOT}/${USER}_bpu_${TAG}_${TS}`，跑中监控 `/sys/devices/system/bpu/bpu0..3/{ratio,users}`，有异己任务介入自动重跑一次，两次被介入标记 `VOID_TWICE`，跑完仅清理自己的隔离目录。

## 2. J6P 与 S6P 同构指令集及物理差异

J6P（`nash-p`）与 S6P（`nash-starry-p`）共享相同的 **B30 64-bit ACU 指令集** 与 28 个硬件执行引擎槽位，因此 **Layer-1（整芯片多核有效带宽 + 双分母 TOPS）** 与 **Layer-2（ACU 1:1 反汇编 + 1μs 片上 L1M/L2M 活区水位 + DDR 五分类流量）** 在两款芯片上同时原生开启。

| 规格项 | J6P (`nash-p`) | S6P (`nash-starry-p`) | J6P 提频版（示例 1.65 GHz） |
|---|---|---|---|
| BPU 核数 | 4 核 | 4 核 | 4 核 |
| 每核 L1M 容量 | `8.0 MiB` (`65536 × 128 B`) | `8.0 MiB` (`65536 × 128 B`) | `8.0 MiB` |
| **整芯片总 L2M 容量** | **`24.0 MiB`** | **`12.0 MiB`** | **`24.0 MiB`** |
| L2M 边际收益默认扫描档位 | `[4, 6, 8, 12]` MiB | `[2, 4, 6, 8, 12]` MiB | `[4, 6, 8, 12]` MiB |
| 整芯片 DDR 峰值带宽 | `204 GB/s` | `273 GB/s` | 按芯片实测配置 |
| 标称 BPU 频率 | `1.50 GHz` | `1.80 GHz` | 板端动态采集 |
| INT8/W4 单核理论峰值 TOPS | `49.2 TOPS` | `59.0 TOPS` | `round(32.768 × f_GHz, 1)` (`54.1`) |
| INT8/W4 单核微基准上限 TOPS | `47.4 TOPS` | `56.9 TOPS` | `47.4 × (f_actual / 1.50)` (`52.14`) |
| INT16×8 单核理论 / 微基准 TOPS | `24.6 / 23.0 TOPS` | `29.5 / 27.5 TOPS` | 按频率线性缩放 |
| INT16×16 单核理论 / 微基准 TOPS | `24.6 / 7.5 TOPS` | `29.5 / 8.7 TOPS` | 按频率线性缩放 |

## 3. 板端动态频率采集优先级链（兼容提频版 J6P）

`chip_specs.resolve_chip_spec()` 按以下四级优先级自动确定实际运行频率 `actual_freq_hz`：

1. **显式命令行覆写**：`--freq-hz <Hz>` 或 `--freq-ghz <GHz>`（仅在模拟异频假想实验时使用，常规实板分析无需手工指定）；
2. **`board_bench.sh` 实测元数据**：运行前自动读取 `/sys/devices/system/bpu/bpu0/devfreq/*/{cur_freq,max_freq,governor,available_frequencies}` 写入 `$OUT/board_meta.json`；当 `governor` 非 `userspace`/`powersave` 时自动取 `max(cur_freq, max_freq)` 避免推理前闲置态降频低估满载推理主频；
3. **历史会话日志回退**：自动扫描实验目录 `logs/session.txt` 中的 `devfreq=<Hz>`；
4. **实时 SSH 探测 / 芯片默认标称值**：指定 `--board <IP> --probe-live-freq` 时在线读取板端 `cur_freq`/`max_freq`，离线无日志时回退芯片标称值（J6P `1.50 GHz` / S6P `1.80 GHz`）。
