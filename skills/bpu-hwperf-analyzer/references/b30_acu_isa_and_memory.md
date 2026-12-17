# B30 同构 64-bit ACU 指令集与 HWPERF 时间戳校准规范

适用芯片：**J6P (`nash-p`)** 与 **S6P (`nash-starry-p`)**（共享 B30 架构 64-bit ACU 指令编码）。

## 1. 64-bit ACU 指令槽位映射（28 引擎 + Broadcast VAE）
每条 64-bit 指令字的 `[4:0]` 位编码目标执行引擎 `engine_id`：
- **TRANS (`Trans0..3`)**：`0, 2, 14, 16`
- **AAE (`Aae0..5`)**：`1, 3, 15, 17, 19, 22`
- **TAE (`Tae0..3`)**：`4, 5, 6, 20`
- **VAE (`Vae0..4` + Broadcast)**：`7, 13, 12, 23, 28` 及全通道广播 `29`
- **LOAD (`Load0..3`)**：`8, 9, 24, 25`
- **STORE (`Store0..3`)**：`10, 11, 26, 27`

## 2. L1M 与 DDR/L2M 寻址位域
- **LOAD / STORE 指令**：
  - `opcode = (w >> 5) & 0x7`：`opcode == 2` 为 1D 连续搬运，`opcode == 3` 为 2D 跨步搬运；
  - `gpr_id = (w >> 11) & 0x1F`：索引当前 `funcCall` 的 GPR 基址表，区分 `DDR (ModelInput/ModelOutput/Temp/Const)` 与 `L2m`；
  - **LOAD 的片上目标 L1M 槽位**：`l1m_slot = (w >> 51) & 0xFFFF`（128 B 单位）；
  - **STORE 的片上源 L1M 槽位**：`l1m_slot = (w >> 35) & 0xFFFF`（128 B 单位）；
  - 1D 字节长度：`((w >> 16) & 0x7FFFF) × 64`；2D 内层字节：`(((w >> 16) & 0x7FF) + 1) × 64`，外层行数：`(((w >> 27) & 0xFF) + 1)`。
- **TAE / VAE / TRANS / AAE 片上读写槽位**：
  - TAE 目的 L1M 槽位位于 `(w >> 46) & 0xFFFF`，源特征与权重缓冲分别位于 `(w >> 14) & 0xFFFF` 与 `(w >> 30) & 0xFFFF`；
  - TRANS / VAE / AAE 目的槽位位于 `(w >> 48) & 0xFFFF`，源槽位位于 `(w >> 16) & 0xFFFF`（双输入算子第二源位于 `(w >> 32) & 0xFFFF`）。

## 3. 24-bit HWPERF 时间戳反缠绕与多频时钟自动校准
- `.core_<c>.log` 中的硬件时间戳为 24-bit 无符号计数器（模 `2^24 = 16,777,216`）。
- **多执行口异步写回抖动处理**：当相邻事件出现轻微乱序回退 `0 < (prev_raw24 - r24) & 0xFFFFFF <= 65536` ticks 时，保持当前或上一周期而不误计正向进位；其余 `r24 < prev_raw24` 均识别为跨越 `2^24` 正向进位（`epoch += 1`）。
- **多频时钟自动校准**：对比展开后的总 `max_ticks` 与 `hbdk4-perf` JSON 的 `summary.performance["latency (us)"]`。当按默认 `1000 ticks/us` 换算的时长与 `latency (us)` 相对偏差 `> 1.5%` 时（例如 1.8 GHz S6P 或提频版 J6P 计数器跟随主频），自动采用 `ticks_per_us = max_ticks / target_latency_us` 线性校准至微秒时间轴。
