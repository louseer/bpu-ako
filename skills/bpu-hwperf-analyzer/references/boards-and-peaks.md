# BPU 开发板清单、物理规格与板端动态频率口径

## 1. 十五块开发板纳管清单（`~/.horizon/.env.board` + `~/.horizon/boards.json`，8 J6P + 3 J6H + 3 J6M + 1 S6P）

| 板卡角色 / 名称 | IP | 芯片 / March | 工作目录 | 空闲检查 (`IDLE_SPAN`) | ION carveout / 网口 / 适用场景 |
|---|---|---|---|---|---|
| 专属 J6P Matrix B（`j6p-32-229`） | `10.64.32.229` | J6P (`nash-p`) | `/map/oe-skill-test` | `10 s` | **常规模型（`<2 GiB`）首选**；2 GiB ION、千兆网口、25G `/map`、`BPULib 2.2.20` / FW `1.1.35` / UCP `3.18.2` |
| 大内存 J6P Matrix B（`j6p-32-237`） | `10.64.32.237` | J6P (`nash-p`) | `/tmp` | `10 s` | **大模型第二主力**；**10 GiB ION**、千兆网口；`/map` 仅剩 ~2.6G 切勿写入，统一 `/tmp`；`BPULib 2.2.20` / FW `1.1.30` |
| 专属 J6P Matrix B（`j6p-122-129`） | `10.103.122.129` | J6P (`nash-p`) | `/map/oe-skill-test` | `10 s` | 常规模型并行池成员；2 GiB ION、千兆网口、`/map` ~19G 可用、`BPULib 2.2.20` / FW `1.1.17` |
| 超大内存 J6P Matrix B（`j6p-32-115`） | `10.64.32.115` | J6P (`nash-p`) | `/map/oe-skill-test` | `10 s` | **超大模型（`>2 GiB` HBM）首选**；**16 GiB ION**、25G `/map`、`BPULib 2.2.20` / FW `1.1.35` / UCP `3.18.1`（100M 网口） |
| 专属 J6P Matrix B（`j6p-32-232`） | `10.64.32.232` | J6P (`nash-p`) | `/map/oe-skill-test` | `10 s` | 常规模型并行池成员；2 GiB ION、25G `/map`、`BPULib 2.2.20` / FW `1.1.35`（100M 网口，走 `board_bench.sh` 上传同源 runner） |
| 大内存 J6P（`j6p-6-101`） | `10.68.6.101` | J6P (`nash-p`) | `/userdata/oe-skill-test` | `10 s` | `5.79 GiB` ION、**5000 Mb/s 网口**；`BPULib 2.2.14` / FW `1.1.26`（当前常驻多人 `hbm_rpc_service`、`/userdata` 较满） |
| 专属 J6P（`j6p-61-147`） | `10.64.61.147` | J6P (`nash-p`) | `/map/oe-skill-test` | `10 s` | 2 GiB ION、千兆网口、`BPULib 2.2.11`（旧镜像，历史同板对照） |
| 办公室共用 J6P（`j6p-61-25`） | `10.64.61.25` | J6P (`nash-p`) | `/tmp` | **强制 `120 s`** | 8 GiB ION、多人共用，跑前 120s 全核 0 占用检查 + 跑中 `0.5s` 异己进程守卫 |
| 专属 J6H Matrix B（`j6h-43-130`） | `10.103.43.130` | J6H (`nash-h`) | `/map/oe-skill-test` | `10 s` | **J6H 池首选**；B30PA/b30h 3 核 1.5 GHz、8 MiB L1M、24 MiB L2M@110GB/s、2 GiB ION、千兆网口、25G `/map`、`BPULib 2.2.20` / FW `1.1.35`、J6P 底软 |
| 专属 J6H Matrix B（`j6h-32-133`） | `10.64.32.133` | J6H (`nash-h`) | `/map/oe-skill-test` | `10 s` | J6H 池成员；3 核 B30PA、2 GiB ION、千兆网口、24G `/map`（含他人文件勿动）、`BPULib 2.2.20` / FW `1.1.35` |
| 专属 J6H Matrix B（`j6h-43-129`） | `10.103.43.129` | J6H (`nash-h`) | `/map/oe-skill-test` | `10 s` | J6H 池成员；3 核 B30PA、2 GiB ION、千兆网口、`/map` 仅剩 ~5.9G（76% 已用，含他人目录勿动）、`BPULib 2.2.20` / FW `1.1.35` |
| 专属 J6M Matrix V1.1（`j6m-32-91`） | `10.64.32.91` | J6M (`nash-m`) | `/map/oe-skill-test` | `10 s` | **J6M 池首选**；B30GA 1 核 1.5 GHz、6 MiB L1M@1125MHz、无 L2M、1.62 GiB ION、千兆网口、24G `/map`、`BPULib 2.2.19` / FW `1.1.35` |
| 专属 J6M Matrix V1.1（`j6m-32-86`） | `10.64.32.86` | J6M (`nash-m`) | `/map/oe-skill-test` | `10 s` | J6M 池成员；1.62 GiB ION、千兆网口、11G `/map`（含他人目录勿动）、`BPULib 2.2.19` / FW `1.1.35` |
| 专属 J6M Matrix V1.1（`j6m-32-90`） | `10.64.32.90` | J6M (`nash-m`) | `/map/oe-skill-test` | `10 s` | J6M 池成员；1.62 GiB ION、千兆网口、7.4G `/map`（含他人目录勿动）、`BPULib 2.2.19` / FW `1.1.35` |
| 办公室共用 S6P（`s6p-122-120`） | `10.103.122.120` | S6P (`nash-starry-p`) | `/tmp` | **强制 `120 s`** | 45 GiB ION、2.5G 网口，S6P 1.8 GHz / 12 MiB L2M / 273 GB/s DDR 评测 |

### 多板动态调度与加固机制（`scripts/board_pool.py` + `scripts/board_bench.sh`）
- **同板 A/B 红线**：同一模型/优化实验的 Baseline 与 Candidate 必须锁定在同一块板上做 A/B 验收（不同载板与 `BPULib`/FW 不可跨板直接比绝对时延）。
- **排序优先级与健康门禁**：
  - 自动淘汰不可达、忙碌/已被租约占用、ION 不足、workdir 剩余空间不足、`/` 根分区剩余 `<0.5 GiB`（防止内存盘打满）或最高温度 `>85°C` 的节点；
  - 常规模型（`--min-ion-gb <= 2.0`）严格按 `BOARD_POOL_*` / `priority` 排序：J6P 池 `10.64.32.229` → `.237` → `.129` → `.115` → `.232` → `.101` → `.147` → 共享板；J6H 池（`--chip j6h`）`10.103.43.130` → `.32.133` → `.43.129`（priority 52/54/56）；J6M 池（`--chip j6m`）`10.64.32.91` → `.86` → `.90`；大模型（`>2.0 GiB`）优先剩余 ION 最大（`10.64.32.115` 16G → `.237` 10G → `10.68.6.101` 5.79G）；
  - 可用 `--prefer <ip>` 临时覆写默认偏好。
- **双层软租约防并发抢板**：`board_bench.sh --board auto` 启动时自动通过 `board_pool.py pick --claim-ttl <sec>` 原子写入本机租约（`~/.horizon/board_leases/<ip>.lease.json`），并在空闲守卫通过后于板端写带 TTL 的 `/tmp/.bpu_board_pool.lease` 跨宿主机防撞；脚本通过 `trap EXIT INT TERM` 自动停 `mon.sh`、清理本次隔离目录并释放双层租约。
- **统一空闲检测口径**：`board_pool.py` 与 `board_bench.sh`（`idle_once.sh` / `mon.sh`）共享同一套 BPU 进程匹配正则并过滤僵尸进程（`stat ~ ^Z`），不再因无关常驻 `python` HTTP 脚本（如 `10.64.61.147` 上的 `j6p_openai_server.py`）误判 BUSY。
- **常用命令**：`board_pool.py status --chip j6p|j6h|j6m|s6p`（含 `ROOT_FREE` 与 `LEASED` 状态）、`board_pool.py pick --chip j6p|j6h|j6m|s6p [--min-ion-gb G] [--count N] [--claim-ttl 1800]`、`board_pool.py release --board <ip>`、`board_pool.py export-agent-opt --chip j6p|j6h|j6m --only-healthy`（J6H/J6M 分别对应 `boards_j6h.yaml` / `boards_j6m.yaml`）。

### 共用板红线规则
1. **严禁使用** `RemoteBPU`、`Hbm.feed(remote_ip=...)`、`Graph.perf(remote_ip=...)`，这些接口会抢全局锁并误删 `/tmp/verifier_*`。
2. 统一通过 `scripts/board_bench.sh` 执行：仅创建隔离目录 `${REMOTE_ROOT}/${USER}_bpu_${TAG}_${TS}`，跑中监控 `/sys/devices/system/bpu/bpu0..3/{ratio,users}`，有异己任务介入自动重跑一次，两次被介入标记 `VOID_TWICE`，跑完仅清理自己的隔离目录。

## 2. J6P / J6H / J6M / S6P 同构指令集及物理差异

J6P（`nash-p`）、J6H（`nash-h`，J6P B30PA/nash-p 工程的 3 核版本，J6P 底软）、J6M（`nash-m`）与 S6P（`nash-starry-p`）共享 **B30 64-bit ACU 指令集**（J6M 为 B30GA，单核 6 MiB L1M、无 L2M），因此 **Layer-1（整芯片多核有效带宽 + 双分母 TOPS）** 与 **Layer-2（ACU 1:1 反汇编 + 1μs 片上 L1M/L2M 活区水位 + DDR 五分类流量）** 在四款芯片上同时原生开启。

| 规格项 | J6P (`nash-p`) | J6H (`nash-h`) | J6M (`nash-m`) | S6P (`nash-starry-p`) | J6P 提频版（示例 1.65 GHz） |
|---|---|---|---|---|---|
| BPU 核数 | 4 核 | **3 核**（B30PA/b30h，J6P 随机屏蔽 1/4 核） | **1 核**（B30GA） | 4 核 | 4 核 |
| 每核 L1M 容量 | `8.0 MiB` (`65536 × 128 B`) | `8.0 MiB` (`65536 × 128 B`) | `6.0 MiB`（12 bank @ 1125 MHz） | `8.0 MiB` (`65536 × 128 B`) | `8.0 MiB` |
| **整芯片总 L2M 容量** | **`24.0 MiB`** | **`24.0 MiB`** (@ 110 GB/s) | **`0`（无 L2M）** | **`12.0 MiB`** | **`24.0 MiB`** |
| L2M 边际收益默认扫描档位 | `[4, 6, 8, 12]` MiB | `[4, 6, 8, 12]` MiB | `[0]`（无 L2M） | `[2, 4, 6, 8, 12]` MiB | `[4, 6, 8, 12]` MiB |
| 整芯片 DDR 峰值带宽 | `204 GB/s` | `204 GB/s`（同 J6P B30PA DDR 子系统） | `76.8 GB/s`（单核 QoS 40 GB/s） | `273 GB/s` | 按芯片实测配置 |
| 标称 BPU 频率 | `1.50 GHz` | `1.50 GHz` | `1.50 GHz` | `1.80 GHz` | 板端动态采集 |
| TAE 引擎数 / 精度 | 4 × 4K MAC | 4 × 4K MAC | **3 × 4K MAC** | 4 × 4K MAC | 4 × 4K MAC |
| VPU 配置 | 2 × (2EE, 4SFU) @ 1.333 GHz | 2 × (2EE, 4SFU) @ 1.333 GHz | **2 × (1EE, 4SFU) @ 1.5 GHz** | 2 × (2EE, 4SFU) @ 1.6 GHz | 2 × (2EE, 4SFU) |
| VAE 峰值 | — | 5 VAE @ 1.5 GHz（同 J6P） | 3 VAE @ 1.5 GHz：int8 `288` / int16 `144 GOPS` | — | — |
| INT8/W4 单核理论峰值 TOPS | `49.2 TOPS` | `49.2 TOPS`（整芯片 3 核 `147.5 TOPS`） | `36.9 TOPS`（3 TAE @ 1.5 GHz） | `59.0 TOPS` | `round(32.768 × f_GHz, 1)` (`54.1`) |
| INT8/W4 单核微基准上限 TOPS | `47.4 TOPS` | `46.9 TOPS`（2026-12-29 板端校准：`.43.130` 1.5 GHz / HBDK4 4.14.4，K=2048/N=65536；J6P 同形状对照一致，≈wiki 47.4 的 99%） | `36.9 TOPS`（标称，待微基准校准） | `56.9 TOPS` | `47.4 × (f_actual / 1.50)` (`52.14`) |
| INT16×8 单核理论 / 微基准 TOPS | `24.6 / 23.0 TOPS` | `24.6 / 23.0 TOPS`（2026-12-29 J6H 板端校准 23.01，K=2048/N=32768/int8 输出） | `18.4 / 18.4 TOPS`（标称） | `29.5 / 27.5 TOPS` | 按频率线性缩放 |
| INT16×16 单核理论 / 微基准 TOPS | `24.6 / 7.5 TOPS` | `24.6 / 7.4 TOPS`（2026-12-29 J6H 板端校准 7.40，K=2048/N=16384/int8 输出） | `18.4 / 18.4 TOPS`（标称） | `29.5 / 8.7 TOPS` | 按频率线性缩放 |

## 3. 板端动态频率采集优先级链（兼容提频版 J6P）

`chip_specs.resolve_chip_spec()` 按以下四级优先级自动确定实际运行频率 `actual_freq_hz`：

1. **显式命令行覆写**：`--freq-hz <Hz>` 或 `--freq-ghz <GHz>`（仅在模拟异频假想实验时使用，常规实板分析无需手工指定）；
2. **`board_bench.sh` 实测元数据**：运行前自动读取 `/sys/devices/system/bpu/bpu0/devfreq/*/{cur_freq,max_freq,governor,available_frequencies}` 写入 `$OUT/board_meta.json`；当 `governor` 非 `userspace`/`powersave` 时自动取 `max(cur_freq, max_freq)` 避免推理前闲置态降频低估满载推理主频；
3. **历史会话日志回退**：自动扫描实验目录 `logs/session.txt` 中的 `devfreq=<Hz>`；
4. **实时 SSH 探测 / 芯片默认标称值**：指定 `--board <IP> --probe-live-freq` 时在线读取板端 `cur_freq`/`max_freq`，离线无日志时回退芯片标称值（J6P `1.50 GHz` / J6H `1.50 GHz` / J6M `1.50 GHz` / S6P `1.80 GHz`）。
