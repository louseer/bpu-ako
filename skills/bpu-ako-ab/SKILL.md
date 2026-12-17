---
name: bpu-ako-ab
description: Unified AKO-style iterate-and-gate optimization loop for Horizon BPU (J6P nash-p & S6P nash-starry-p across all 4 dev boards + dynamic on-board clock scaling). Orchestrates BOTH (1) PyTorch / HBIR Python Level A & Level B rewrites (`--backend pytorch`) AND (2) export-free pre-convert QAT `.bc` optimization (`--backend qat_bc`) via TWO cleanly decoupled companion skills — `bpu-qat-bc-equiv-opt` (`BC_EQUIV` Level A: Global Quant-Aware CSE, cross-step loop-invariant hoisting, 4D-reshape-aware sibling Conv1x1/Linear fusion, bounded f16 ±65504 clip / tile-hoist / const-concat folding, and `solution/bc_patch.py`, strictly BEFORE `convert()`) + `bpu-qat-bc-hpc-opt` (`BC_HPC`: L1M/L2M block-level HpcContext, Pure-NHWC, schedule sweeps, stage `.hbo link`, forbidding post-convert `.bc` edits) — backed by `bpu-hwperf-analyzer` for safe board execution, 1:1 ACU L1M/L2M occupancy, and All-in-One HTML reporting. Trigger on: AKO, AKO4ALL, BPU 模型优化, A/B 级优化, QAT bc 等价变换与统一调度, PyTorch 图改写, 编译选项, L1M/L2M 优化, 上板延迟迭代优化, 10.64.61.147, 10.68.6.101, 10.64.61.25, 10.103.122.120.
---

# bpu-ako-ab：BPU 双后端统一迭代优化与四组件解耦门禁调度器

将 AKO4ALL 的「**bench → profile → 单变量假设 → 修改 → 门禁验收（CORR / NOISE / HACK）→ commit**」工程纪律统一应用于 BPU 性能优化，原生调度两大优化后端与三个正交解耦的底层能力 Skill：

- **后端 1：`--backend pytorch`（有 PyTorch 源码与导出脚本）**
  - **Level A**：改 PyTorch 模型、量化配置、`horizon_plugin_pytorch` 融合算子或 HBIR Python 图（`solution/model_patch.py`）；
  - **Level B**：改 `compile()` 选项、pass 开关及授权边界接口（`solution/compile_opts.json`）。
- **后端 2：`--backend qat_bc`（仅有 pre-convert `qat.bc`，免重导出两阶段解耦寻优）**
  - **核心方法论纠正（严禁跳过 Level A 等价变换！）**：当没有 PyTorch 源码、只有 pre-convert `qat.bc` 时，**绝不能跳过 Level A 等价变换直接只调编译参数**！恰恰相反，在展开后的静态 SSA pre-convert QAT `.bc`（`hbir.*` + `qnt.*`）上，无需重跑漫长的 PyTorch `export`，反而能实施比 PyTorch 源码层更多、更精准的 `0-byte E0` 等价变换！
  - **解耦阶段 1 — `BC_EQUIV`（Level A，由独立 Skill `bpu-qat-bc-equiv-opt` 执行）**：
    通过 `solution/qat_bc_equiv_spec.json` 与模型专属钩子 `solution/bc_patch.py`，在 **`convert()` 之前的 pre-convert QAT `.bc`** 上执行：
    1. `E-REDUND`：静态区间证明有界的 `f16 clip(-65504, +65504)` 消除、`concat(const, dyn)` 编译期常量折叠、逐元素运算前移至 `hbir.tile` 之前（元素量最高缩减 `240×`）、互逆 `transpose`/重复 `FakeQuant`/恒等 `reshape` 消除；
    2. `E-CSE`：迭代量化感知全局 CSE 与展开循环不变量提升（消除跨 Diffusion 步完全重复的 Cross-Attention K/V 投影与 LayerNorm、跨 16 个 Block 重复构造的 `1.09 MB` Attention Mask、重复 `SiLU(t)` LUT 与重复 `x + pos_emb`）；
    3. `E-FUSE`：穿透 `constant [Out,In,1,1] -> fq(axis=0) -> reshape [Out,In] -> linear` 的同源 `1×1 Conv` / `Linear` 横向合批（静态合成单一权重常量与 per-channel `const_fake_quant`，贪心通道分块并做只读 `convert()` 预检守卫 Flash-SDPA 融合计数不降级）；
    4. `solution/bc_patch.py`：模型专属 pre-convert QAT `.bc` 代数降维钩子。
  - **解耦阶段 2 — `BC_HPC` + `B`（由独立 Skill `bpu-qat-bc-hpc-opt` 执行）**：
    通过 `solution/qat_bc_recipe.json` 与 `solution/compile_opts.json`，在干净的等价 QAT `.bc` 上叠加块级量化安全 `HpcContext`（8 MiB L1M-first / Adaptive）、参考 HBM 端口剥离对齐与编译调度收敛寻优：
    1. **默认取消 L2M 搜索，锁死与 Baseline 模型等同**：除非用户明确要求搜索 L2M，默认绝不改动 L2M 配额（自动继承 `ref_deploy.hbm` / baseline 的 `max_l2m_size`）；
    2. **`max_layer_group_size` 编译搜索仅测 `lg=60` 单值**：消除 `32/48/84` 多点冷缓存全图重编黑洞（端到端节省 `50%+` 编译耗时）。
  - **硬性红线（必须严格遵守）**：**`convert()` 后的 backend `.bc` 严禁触碰**（默认固化 `forbid_post_convert_bc_edit: true` 与 `--forbid-post-convert-edit`；所有 `.bc` 算子改写 100% 限定在 pre-convert QAT HBIR 层完成）。
- **统一实测与剖析底座：`bpu-hwperf-analyzer`**
  - 覆盖全部 **4 块开发板**：专属 J6P `10.64.61.147`（`/map`）、大内存 J6P `10.68.6.101`（`/userdata`）、共用 J6P `10.64.61.25`（`/tmp` + 120s 空闲守卫）、共用 S6P `10.103.122.120`（`/tmp` + 120s 空闲守卫）；
  - 支持 `--freq-hz` 或 `--probe-live-freq` 动态读取实测频率换算 `shared/floor.json`，批末一键输出 **Baseline vs Final 四账合一 + 1μs L1M/L2M 活区** 单文件 All-in-One HTML 报告并发布至 `OE-bucket + hviz`。

## 四组件职责边界总览

| Skill 名称 | 职责定位 | 操作阶段 / 输入输出 |
|---|---|---|
| `bpu-ako-ab` | 顶层迭代控制、工作区只读锁（`MANIFEST.sha256`）与三道硬门禁（`CORR / NOISE / HACK`） | 编排 `solution/` 单变量迭代与门禁判决 |
| `bpu-qat-bc-equiv-opt` | **免 Export Pre-Convert QAT `.bc` 代数等价图变换（`BC_EQUIV`）** | `pre-convert QAT .bc -> pre-convert QAT .bc`（零 `HpcContext`，绝不碰 post-convert `.bc`） |
| `bpu-qat-bc-hpc-opt` | **片上存储驻留 `HpcContext`、Pure-NHWC、端口剥离对齐与编译调度（`BC_HPC` / `B`）** | `pre-convert QAT .bc -> HBM`（默认 `--forbid-post-convert-edit`） |
| `bpu-hwperf-analyzer` | 4 板安全上板、动态主频采集、ACU 1:1 反汇编 L1M/L2M 水位与 All-in-One HTML | `HBM -> hwperf + 四账合一交互报告` |

## Stage P0：工作区初始化与冻结

### 模式 A：PyTorch Level A/B 工作区（`--backend pytorch`）

```bash
E=~/ako/<exp>
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
  --dir "$E" --name <exp> --backend pytorch \
  --board 10.64.61.147 --chip J6P --probe-live-freq --cores 0,1 \
  --runner-dir <runner_dir> --compile-jobs 32 \
  --defined-bytes <B> --total-macs <M>
```

### 模式 B：免重导出 QAT `.bc` 解耦工作区（`--backend qat_bc`）

```bash
E=~/ako/<exp_qat>
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py \
  --dir "$E" --name <exp_qat> --backend qat_bc \
  --qat-bc /path/to/model_qat.bc \
  --ref-hbm /path/to/deploy_ref.hbm \
  --board 10.68.6.101 --chip J6P --probe-live-freq --cores 0 \
  --runner-dir <runner_dir> --compile-jobs 16 --require-e0-bitwise
```

初始化后自动在 `solution/` 生成四份正交可编辑配置：
- `solution/qat_bc_equiv_spec.json` + `solution/bc_patch.py`（交给 `bpu-qat-bc-equiv-opt` 执行 `BC_EQUIV` 等价变换）
- `solution/qat_bc_recipe.json`（交给 `bpu-qat-bc-hpc-opt` 执行 `BC_HPC` 片上驻留）
- `solution/compile_opts.json`（`Level B` 编译旋钮）

填好 `shared/workloads/iface_spec.json` 与 `shared/reference/reference_runner.py` 后锁定评估夹具并跑基线：

```bash
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/init_workspace.py --dir "$E" --lock-shared
cd "$E"
bash scripts/bench.sh baseline
git add -A && git commit -m "chore: [iter 0] baseline"
```

## Stage P1：自主单变量迭代与门禁闭环（`BC_EQUIV -> BC_HPC -> B`）

```bash
D=~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py

# 1. 同时扫描 bpu-qat-bc-equiv-opt (E-CSE / E-REDUND / E-FUSE) 与 bpu-qat-bc-hpc-opt (Regime 1-4)，生成单变量队列
python3 "$D" plan-qat-bc --workspace . \
  --perf-json build/baseline_*/decoded/r3/*.json \
  --occ-json build/baseline_*/occ_baseline.json

# 2. 按序应用单变量候选（先 BC_EQUIV 等价减法/合批，再 BC_HPC，再 B 编译参数），上板实测并过门禁
python3 "$D" apply-step --workspace . --step 1
bash scripts/bench.sh iter-1
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --require-e0-bitwise
```

### 批末复核与一键生成单文件 All-in-One 对比 HTML

```bash
git checkout <best_sha> -- solution/
bash scripts/bench.sh reshuffle
bash scripts/bench.sh final
python3 -I ~/.claude/skills/bpu-ako-ab/scripts/check_gates.py --workspace . --require-e0-bitwise

python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py report \
  --workspace . \
  --oe-bucket-dir /horizon-bucket/OE-bucket/users/qiang01.liu/<project>/ako_reports \
  --verify-playwright
```

## 硬边界与合规红线

| 事项 | 规则 |
|---|---|
| **严禁碰 post-convert `.bc`** | 所有 `.bc` 算子改写 **100% 限定在 `convert()` 之前的 pre-convert QAT HBIR**；`convert()` 后仅允许官方端口剥离对齐与只读 `statistics()` |
| **默认编译搜索收敛策略** | ① **默认取消 L2M 搜索**，L2M 编译参数严格与 baseline 模型等同（仅用户显式要求 `--allow-l2m-search` 时开启）；② **`max_layer_group_size` 仅搜索 `lg=60` 单一值** |
| **Skill 职责解耦** | 等价图变换走 `bpu-qat-bc-equiv-opt`（`qat_bc_equiv_spec.json` + `bc_patch.py`），`HpcContext` 走 `bpu-qat-bc-hpc-opt`（`qat_bc_recipe.json`），互不混杂 |
| **写范围锁定** | 只写 `solution/`、`ITERATIONS.md`、`trajectory/` 和 `state/`；`scripts/bench.sh` 与 `shared/` 锁定只读，篡改直接 `REJECT` |
| **单变量纪律** | 每轮只改一个变量；E0 模式开启 `--require-e0-bitwise` 校验逐字节 `diff_bytes == 0` |
| **四板守则与归档** | 严禁 `RemoteBPU`；共享板强制 120s 空闲守卫；产物归档 `OE-bucket/users/<当前用户>/` 并经 `hviz` HTTP 200 校验交付 |
