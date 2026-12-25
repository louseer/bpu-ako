# Level A（`pytorch` 源码 / `qat_bc` 免 Export 等价变换）与 Level B 优化手册

本手册对称覆盖 **`--backend pytorch`**（有 PyTorch 源码与导出脚本）与 **`--backend qat_bc`**（仅有 pre-convert QAT `.bc`，免重跑 `export`）双后端。

> **关键认知与硬边界**：
> 1. **绝不要因为「只有 `qat.bc`、没有 PyTorch 源码」就跳过 Level A 等价变换！** 在 `convert()` 之前的 pre-convert QAT `.bc`（`hbir.*` + `qnt.*`）上，通过独立解耦的 `bpu-qat-bc-equiv-opt`（`solution/qat_bc_equiv_spec.json` + `solution/bc_patch.py`），不仅免去了重跑 `export`，还能实施**比 PyTorch 源码层更多、更精准的 0-byte E0 等价图变换**（跨展开步全局 CSE、FakeQuant 感知同源投影静态合批、导出器隐式饱和 Clip 消除与 `tile` 前移降维）。
> 2. **严禁触碰 `convert()` 后的 `.bc`**：一切图改写与 `HpcContext` 标注 **100% 在 `convert()` 之前的 pre-convert QAT HBIR 层完成**；`convert()` 之后仅做官方标准端口剥离对齐与 `statistics()` 零 CPU 检查。
> 3. **职责解耦**：在 `qat_bc` 模式下，代数等价变换写 `solution/qat_bc_equiv_spec.json` / `solution/bc_patch.py`（由 `bpu-qat-bc-equiv-opt` 执行），片上存储驻留 `HpcContext` 写 `solution/qat_bc_recipe.json`（由 `bpu-qat-bc-hpc-opt` 执行），编译旋钮写 `solution/compile_opts.json`。

## 0. 外层五类瓶颈机会 → 内层 `a/b/c/d` 双后端路由矩阵（AKO v3.4）

> 先运行 `python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py triage --workspace . --round 1`（自动计算 6 核 `AAE-skew` 与 `exposed_us`，并关联 Layer-2 知识卡片）生成 Opportunity Register（`O-R1-01...`），再按所属机会类型路由对应内层手段（`--backend pytorch` 顺序 `a → b → c → d`；**`--backend qat_bc` 无源码跳过 `a`，v3.4 默认顺序为 `d → b → c`**；每次尝试均遵守 **`e` 切片先验 → 整图回填**）：

| 外层机会类型 | 关键判据（`prof.txt` / `occ.json` / timeline） | `a` PyTorch 源码等价 | `b` 编译选项（Preset B1/B2/B3 + `lg×balance` 微网格，L2M 锁死） | `c` Spill 门控 `HpcContext`（`bpu-qat-bc-hpc-opt` v3.6） | `d` Pre-Convert BC 等价（`bpu-qat-bc-equiv-opt`） |
|---|---|---|---|---|---|
| **`AAE-skew`**（6 核 AAE Warp 偏斜） | `aae_skew_ratio >= 2.0` 且 `max >= 500 us`，或 `exposed AAE >= 300 us` | 合并同尺寸 `grid_sample` / 消除大 2D 网格构造 | **Preset B1（`DEV_B30_DISABLE_WARP_SPLIT_AT_HW=0` + `HBDK_VPU_WARP2D_SI16_FAST=1`）+ `balance=90`**（条件触发 Wave B `{85,88,91,92}`） | 仅对非 warp 卷积溢出段使用（避开 warp 融合区） | 内置 **`E-HOMOG-1D`**（1D 可分离单应性网格因子分解，零 4D slice、严格左结合 IEEE-754 0B） |
| **`TAE-idle`**（TAE 闲置过高） | `TAE_idle >= 35%`；扫 TAE gap `>=30 us`、`<200 us` 聚类，按 `idle × 并发单元忙碌` 排序挑 Top 3–5 段 | 融合串行前端小算子、合并分支消除跨引擎同步 | 开启 `enable_hpc=True` + 单点 `max_layer_group_size=60`（顶层 kwarg，禁放 `extra_params`） | 细粒度 L1M-First 块级 `HpcContext`（`in_layout=LsAny` + `out_layout=Ls16WxC` + `tiling=[[1,1]]`；避开 Law 7 `BARRIER_RISK_OVERLAP`） | `E-REDUND`（消冗余 `f16 clip`、`tile` 前移降维）+ `E-CSE`（跨步复用循环不变投影）+ `replace_index_type` 消 `0 CPU hbtl` |
| **`TAE-efficiency`**（TAE 忙但有效 TOPS 低） | `TAE_busy >= 50%` 但 `ops / TAE_time` 偏低；小 pointwise / 退化小矩阵 / 未合批兄弟投影 | 合并兄弟 `Linear`/`Conv1x1`、提升循环不变量 | 验证 `enable_hpc=True` + `lg=60`（检查 OS-fd `compiler_remarks` 确认 Flash-Attn/SDPA 未降级） | 块级 Pure-NHWC `HpcContext`（严禁包裹纯 Linear/SwiGLU MLP 与 3D Token Generic 禁区） | **`E-FUSE`** 穿透 4D `reshape` 横向合批同源 `1×1 Conv` / `Linear`；后置独立 `ako/e1-opt` 分支验证 `E1-COMMUTE` |
| **`memory-occupancy`**（访存多但 L1M/L2M 占用低） | `DDR_RATIO >= 1.35` / `LDDR >= 35%` / `STORE >= 15%` 且 `L1M_peak < 5.5 MiB` 或高 Temp Spill | 融合逐元素链减少中间张量落盘、消重复读取 | 默认锁死 Baseline L2M（仅用户显式 `--allow-l2m-search` 才调）；配合 `analyze-l1m`/`analyze-l2m` 处方闭环 | `<=8` Conv 块绑定 `MemorySpace.L1M` + `in_layout=LsAny` + `tiling=[[1,1]]`；直连 `--l1m-prescription` 处方 | **`E-CSE`** 消除跨步重复 K/V 与 `1.09 MB` Mask；**`E-REDUND`** 将算子前移至 `hbir.tile` 之前 |
| **`pipeline` / other**（流水失衡 / 气泡 / 接口） | `TRANS >= 12%`、`VAE >= 20%`、`VPU >= 15%`、`idle >= 15%`、CPU fallback | 合并相邻 `permute/reshape`、`horizon_plugin_pytorch` 融合算子 | `--ref-hbm` 逐端口 IO 契约剥离对齐（省 `+410~850 us` VPU Cast） | 子图 Pure-NHWC + `hoist_shared_nhwc_view` 消往返转置 | `E-REDUND` 消互逆 `transpose` / 重复 `FQ` / 恒等 `reshape`；后置 `ako/e1-opt` 验证 `E1-RMSNORM` |

### 从 PROF 硬件单元 `top` 快速对照

| PROF top | 先看 | `--backend pytorch` 手段 | `--backend qat_bc` 解耦手段 |
|---|---|---|---|
| **LDDR** | 重复读取、同源小投影反复读激活 | Level A 合并兄弟 `Linear`/`Conv2d`；Level B 单点测 `lg=60`（L2M 默认锁死与 baseline 等同） | ① **`BC_EQUIV` (`E-CSE` + `E-FUSE`)** 消除跨步重复 K/V & 1.09 MB 重复 Mask 并静态合批同输入 `Linear`/`1×1 Conv`；② **`BC_HPC`** 块级 L1M/Adaptive `HpcContext`；③ Level B 单点评估 `max_layer_group_size=60`（默认取消 L2M 搜索，继承 baseline L2M） |
| **TRANS** | layout 往返链、未对齐切片、冗余 reshape | Level A 合并相邻 `permute/reshape`；边界 `hbir.block` | ① **`BC_EQUIV` (`E-REDUND`)** 消除互逆 `transpose` 与恒等 `reshape`；② **`BC_HPC`** 子图 Pure-NHWC + `hoist_shared_nhwc_view` |
| **STORE** | 激活溢出写回 DDR（Temp Spill Store） | Level A 融合逐元素链减少落盘 | ① **`BC_EQUIV` (`E-CSE` + `E-REDUND`)** 将运算移至 `hbir.tile` 之前消除大张量落盘；② **`BC_HPC`** `<=8` Conv 子块绑定 `MemorySpace.L1M` |
| **TAE** | 退化小矩阵调度、重复跨步投影、高分辨率 1×1 Conv | Level A 合并相邻小矩阵、提升循环不变量 | ① **`BC_EQUIV` (`E-CSE`)** 跨去噪步复用循环不变投影；② **`BC_EQUIV` (`E-FUSE`)** 穿透 4D `reshape` 合并 `adaLN` / `QKV`；③ 可选 `--allow-e1` 开启 `E-COMMUTE` |
| **VAE / VPU** | 逐元素冗余、导出器隐式 `clip(±65504)`、重复 LUT | Level A 用 `horizon_plugin_pytorch` 融合算子 | **`BC_EQUIV` (`E-REDUND` + `E-CSE` + `bc_patch.py`)**：消除有界 `f16 ±65504 clip`、下沉标量运算进 `concat(const, dyn)` 折叠常量半边、前移 `cast/sub/mul` 到 `hbir.tile` 之前、合并重复 `SiLU` LUT |
| **idle** | CPU `hbtl` 回退切碎 BPU 图、跨核同步空档 | Level A 替换不支持算子 | **`BC_EQUIV` / 编译前置**：开启 `replace_index_type: true` 在 pre-convert 层消除 `si64` 索引回退，严守 `0 CPU hbtl` |

## 1. 为什么 `qat_bc` 的 `BC_EQUIV` 能做比 PyTorch 更多的等价变换？

1. **跨步/跨模块展开后的全局 SSA 视图（`E-CSE`）**：
   - 在 PyTorch 源码中，多步迭代（例如 Diffusion 2-step `noise_pred_net.0` 与 `noise_pred_net.1`）或 16 个独立 `DiTBlock` 各自封装在模块内部，源码修改需要重构跨模块缓存签名并重跑量化导出；
   - 在 pre-convert QAT `.bc` 中，所有步与 Block 已展开在同一个基本块内，`bpu-qat-bc-equiv-opt` 的 `E-CSE` 直接通过常量 SHA256 内容签名与属性精确匹配，一键消除跨步完全相同的 Cross-Attention `c_add`、`to_k_c`、`kc_norm`、`to_v_c`、15 套重复的 `1.09 MB` Attention Mask、16 个重复 `SiLU(t)` LUT 以及 Transformer Encoder 每层重复的 `add1 == add2`（`x + pos_emb`）。
2. **穿透 4D 权重 Reshape 的量化精确同源合批（`E-FUSE`）**：
   - QAT `.bc` 中线性层权重标准形态为 `hbir.constant [Out,In,1,1] -> qnt.const_fake_quant(axis=0) -> hbir.reshape [Out,In] -> hbir.linear`；
   - 在 `E-CSE` 归一上游共享输入（如同一去噪步内 9 个 `adaLN` 共享同一个 `SiLU(t)` 输出）后，`E-FUSE` 自动验证输入 `FakeQuant` 一致且输出为 `no_out_fq`（如 `cast_type(f16)`）或同签名标量 `out_fq`，直接静态拼接权重数组与 `min/max` `ArrayAttr` 生成原生单算子，保证 **100% 0-byte E0 Bit-Exact**。
3. **消除导出器隐式注入的算子膨胀（`E-REDUND` & `bc_patch.py`）**：
   - 自动经静态区间分析 `[-65504, +65504]` 无损旁路 `horizon_plugin_pytorch` 注入的冗余 `f16 clip(-65504, +65504)`；
   - 将 `(concat(const_mask, tile(dyn_mask)) - 1.0) * 65504.0` 的常量左半边在编译期直接折叠为 `f16` 常量，并将动态右半边前移到 `hbir.tile` 之前的小张量上计算，计算与访存骤降两个数量级。

## 2. 单变量迭代顺序建议（`--backend qat_bc`，AKO v3.4 `d → b → c`）

1. **Iter 1（`d` 层 `BC_EQUIV` 纯减法 + 内置 E-BEV 通用 Pass）**：开启 `enable_redundancy_elim: true` + `enable_cse: true` + 命中的内置 E0 结构 Pass（`E-HOMOG-1D` / `E-SAT-CLIP` / `E-LN-PRE-TR` / `E-CAT-FLATTEN` / `E-ZERO-KEEPALIVE`，零硬编码 `Mod` 名）。
2. **Iter 2（`d` 层 `BC_EQUIV` 横向合批）**：开启 `enable_sibling_fusion: true`（先 `protect_attention_qkv: true`，若模型 Q/KV 后有 `LayerNorm` 隔离可在下一轮单变量测试 `protect_attention_qkv: false` 并核验 SDPA 计数不变）。
3. **Iter 3（`d` 层模型专属钩子，可选）**：若 `prof.txt` 仍显示特定静态网格或重复代数链，在 `solution/bc_patch.py` 编写针对性 pre-convert HBIR 等价重写并置 `enable_bc_patch: true`。
4. **Iter 4..7（`b` 层编译器 Preset + `lg×balance` 微网格，优先于手工 `HpcContext`）**：
   - **默认取消 L2M 搜索**：`max_l2m_mb` / `max_l2m_size` 严格继承 baseline；`build.py` 自动净化宿主 `HBDK_*/DEV_B30_*` 环境并按 env 哈希分桶缓存；
   - **`local` 模式 4 步**：`B1@lg60/bal100` → `B1+B2+B3_gated@lg60/bal100` → `bal=90` → `lg=36`（≥10k ops 补测 `lg=28`）；
   - **`aidi` 模式**：产出 `state/aidi_microgrid_wave.json`（6–7 臂并行 Wave A），若 `bal=90` 净胜 `bal=100` 超过 `2×noise`，调用 `plan-balance-refine` 触发 Wave B `{85,88,91,92}`（避开 `91→92` VPU 断崖与 `<80` L1M 饱和区）；
   - 自动受 Layer-2 知识卡片负向守卫过滤（`warp>0` 禁开 `NATIVE_LOAD_TO_VIEW_DDR=1`、严禁 `VPU_PREFETCH/PRELOAD=1` / `COMPRESS_ENABLE=1` / `TRANS_AAE_SHARE_PORT=0`）。
5. **Iter 8..K（`c` 层 Spill 门控 `BC_HPC` 片上驻留）**：仅当 `occ.json` 证实激活溢出 `>= 1.0 MiB`（或 `--force-hpc`）时，针对 Top-2 非 `BARRIER_RISK_OVERLAP` 4D Conv 块逐块叠加 L1M/Adaptive `HpcContext` 并经 `loo-ablate` 边际裁决；主干完成 `reshuffle + final` 后打标封板 `ako-e0-sealed`。
6. **Phase 2（后置独立 `ako/e1-opt` 分支，先 `probe-e1` 预筛再编板）**：
   - **先跑编译前 3-Seed CPU 预筛**：`ako_unified_driver.py probe-e1 --workspace . --isolate-by-prefix`，对 `E1-COMMUTE` / `E1-RMSNORM` / `E1-MIXED-FUSE` / `E-POSTNORM-F16` 在秒级剔除 `PRUNE_EARLY`（`<0.999`）并自动按模块前缀剥离有毒分支（写入 `state/e1_safe_equiv_spec.json`）；
   - 再执行 `ako_unified_driver.py init-e1-branch --workspace . --e1-probe-json state/e1_sensitivity_probe.json` 切出独立分支 `ako/e1-opt`，用 `check_gates.py --tier E1` 真板坚守 `min_cos >= 0.999` 且相对 E0 最优净增益 `> 2×noise`。

## 3. 迭代纪律

- 每次只改一个变量，先在 `ITERATIONS.md` 写明瓶颈单元与目标指标前值；
- E0 优化全程加 `--require-e0-bitwise` 校验逐字节 `diff_bytes == 0`；
- 结果不改善时立即 `git checkout <best_sha> -- solution/` 回退到当前最佳，连续 3 轮无 `CANDIDATE` 必须切换层级或优化轴。
