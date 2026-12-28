# Closeout: AKO v3.6 — Post-Fold IR 尾段寻优（Stage 3.5）与双轨零 Agent 复现闭环

- **变更编号 (Change ID)**: `2026-12-28-ako-post-fold-deep-explore`
- **工作仓库 / 分支**: `/Users/horizon/projects/bpu-ako` (`feat/ako-v35-deep-explore`, base `107d144`)
- **关联组件**: `bpu-ako-ab` (AKO v3.6) · `bpu-hwperf-analyzer` · `bpu-qat-bc-hpc-opt`（`bpu-qat-bc-equiv-opt` 保持 100% 零改动纯 Pre-Convert 正交边界）
- **当前状态**: Phase A / B / C 代码实现、全量单测、真工具链 + 真 `.bc` 实证与五端同步全部完成，待人类工程师结项签核

---

## 1. 交付摘要与架构不变量核验

本次变更按已签核的 `spec.md` 完成了 **Post-Fold IR 反汇编 × `bpu-hwperf-analyzer` 2ms 窗口取证 × `deep-explore` Stage 3.5 尾段寻优 × 双轨零 Agent 确定性复现（`<model>__e0` + `<model>__e0_pfir`）** 的全链路工程落地，严格兑现四项核心架构承诺：

1. **Pre-Convert 主干 100% 零污染**：默认 `deep-explore`（未显式传 `--enable-post-fold`）完全不触发任何 Post-Fold 快照或后端 `.bc` 改写；开启 `--enable-post-fold` 时，先在 Stage 3 末尾将纯 Pre-Convert 优胜者固化为 `pre_convert_champion`（用于导出标准 `<model>__e0` 并作为 Stage 4 `E1` 的唯一分叉基座），随后才在独立 `STAGE_3P5_POST_FOLD_TAIL` 评估最多 4 个正交 `E0_PFIR` 候选臂并执行顺序 Post-Fold LOO 消融。
2. **100% 声明式零 `op_idx` 硬编码**：`pfir_spec.json` 仅持久化结构化策略开关、模块前缀白名单（`allow_mod_prefixes`）与容量上限（`max_lg_l1m_bytes = 6815744`）；所有死分片 `hbdk.store`、块对齐 Guillotine `Compose` 重建、同 LG 同源 `hbdk.load` / `store->check->load` 旁路与无 L1M 冲突的异构簇交错均在运行期动态模式匹配完成；任何含 `op_idx` / `target_op_indices` 的规格输入均被 `GUARD-NO-HARDCODED-OP-IDX` 立即拦截。
3. **子进程隔离 CAPI 锚点与 Gate G3.8 (`exit 8`)**：针对 `libHBDKPythonCAPI.so` 中 `hbdkParseCLOptions` 进程级静态命中计数器的运行期约束，`self-check`、`snapshot`、`resume` 与 `hbdk-post-sched` 预检全部在独立子进程执行；`resume` 在解析 `b30-opt --start-opt-after=hbdk-fold-ddr-compose-subview` 后立即调用 `parse_cl([])` 复位全局选项再解析 `convert-to-hbm`。复现阶段新增 **Gate G3.8**，当工具链升级移除锚点 Pass 时立即以退出码 `8` 阻断并引导回退至同模型的纯 Pre-Convert `<model>__e0.sh`。
4. **三大负向禁区硬编码守卫 (`PfirGuardError`)**：内置 `GUARD-NO-GLOBAL-LGE-ERASE`（严禁全图擦除 `hbdk.layer_group_end`）、`GUARD-NO-BLIND-L1M-RELOC`（严禁盲目搬移 L1M 偏移）与 `GUARD-NO-SPEC-ONLY-L2M`（严禁将非 L2M 物理槽位标记为 L2M），从根源阻断历史上导致栈溢出或负收益的反模式。

---

## 2. 分阶段模块落地清单与代码规模检查

所有新增及修改模块均通过模块化行数检查（单文件 `< 800` 行）：

| 阶段 | 文件路径 | 行数 / 变更 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **Phase A** | `skills/bpu-hwperf-analyzer/scripts/scan_2ms_windows.py` | `491` 行（新增） | 只读 2ms 时间线窗口（C1/C2/C3 准则）、`>200 us` 0-TOPS 悬崖与 `<prefix>.<idx>` 重复模块家族聚类；兼容 `decoded.json` 与 `debug=False` 紧凑 5 元组 `occ.json` |
| **Phase A** | `skills/bpu-ako-ab/scripts/post_fold/__init__.py` | `18` 行（新增） | 导出 `PFIR_SPEC_SCHEMA`、`DEFAULT_ANCHOR_PASS`、`EXIT_ANCHOR_UNSUPPORTED = 8` |
| **Phase A** | `skills/bpu-ako-ab/scripts/post_fold/pfir_ir_utils.py` | `422` 行（新增） | 四大 `PfirGuardError` 守卫、N-D 超矩形求交/差集/块对齐 Guillotine 剖分、65536-block (`8 MiB`) 精确 L1M 扫描线水位计算与拓扑排序 |
| **Phase A** | `skills/bpu-ako-ab/scripts/post_fold/post_fold_driver.py` | `516` 行（新增） | 子进程隔离 `self-check` (Gate G3.8) / `snapshot` / `resume` / `post-sched-check` 驱动（惰性加载 `ctypes` + `parse_cl([])` 复位） |
| **Phase A** | `skills/bpu-ako-ab/scripts/post_fold/pfir_passes.py` | `762` 行（新增） | `PF-M1` 嵌套 `Compose+Subview` ROI 反推与死分片擦除、`PF-P7A` 6.5 MiB 水位门控下同 LG `load` CSE / `store->check->load` 旁路、`PF-H1` 异构簇交错与子进程 `hbdk-post-sched` 失败字节级回滚 |
| **Phase A** | `skills/bpu-ako-ab/scripts/post_fold/pfir_forensics.py` | `162` 行（新增） | 联动 2ms 硬件窗口报告与静态 Post-Fold IR 扫描，自动合成最多 4 个正交 Stage 3.5 候选臂（支持 `debug=False` 自动回退 `discovered_mod_prefixes`） |
| **Phase B** | `skills/bpu-qat-bc-hpc-opt/scripts/apply_full_recipe.py` | 修改 | 新增 `--stop-before-compile`，在写出合法 Pre-Compile `model_convert.bc` 后干净停驻，供 Stage 3.5 快照复用 |
| **Phase B** | `skills/bpu-ako-ab/scripts/toolchain_probe.py` | 修改 | 大小写无关捕获 `_mlir_libs/libHBDKPythonCAPI.so` SHA-256 指纹，支持 PEP 420 namespace package `hbdk4.__path__` 定位 |
| **Phase B** | `skills/bpu-ako-ab/scripts/export_recipes.py` | 修改 | 冻结 `assets/_shared_runtime/pfir/`，支持 `--tier e0_pfir` 与 `register_recipe_from_manifest` 双轨导出 `<model>__e0_pfir.{yaml,sh}` |
| **Phase B** | `skills/bpu-ako-ab/scripts/repro_runner.py` & `recipe_matcher.py` | 修改 | 落地 Gate G3.8 锚点自检、5 子进程零 Agent 确定性复现流水线、工具链漂移自动回退 `e0` 及 `--seed-recipe` 自动剥离 `stage3_post_fold` |
| **Phase C** | `skills/bpu-ako-ab/scripts/deep_explore/{checkpoint_store.py, policy_engine.py, backends.py, runner.py}` | 修改 | SQLite `pfir_spec_json` 自动迁移、`STAGE_3P5_POST_FOLD_TAIL` 四臂评估 + 同板 `C-X-C` 复测 + `build_pfir_loo_ablation_specs` 顺序消融，保留双轨优胜者 |
| **Phase C** | `skills/bpu-ako-ab/scripts/compiler_gap_packager.py` & `ako_unified_driver.py` | 修改 | 新增 `gap-b30-nested-compose-roi-dce` 与 `gap-b30-acu-chk-hetero-window` C++ 根因模板、CLI `--enable-post-fold` / `--tier e0_pfir` / `--deep-explore-summary` |
| **Tests** | `skills/bpu-ako-ab/tests/test_ako_v36_post_fold.py` | `911` 行（新增） | 覆盖 Phase A/B/C 全链路、守卫拦截、LOO 消融、SQLite 迁移、5 子进程复现与 Gap 规格书生成的综合单测套件 |

---

## 3. 真实工具链与 `dt_3in1` 真 `.bc` 端到端实证 (`dev5090-034`)

在 `dev5090-034` 使用真实 `~/venvs/ako/bin/python3`（`hbdk4 4.16.1a2+fb7d03e`）与 `dt_3in1` 真实产物完成了零 Mock 实证：

- **工具链 CAPI 指纹捕获 `[measured]`**：`toolchain_probe.py` 准确识别 PEP 420 命名空间包下的 `hbdk4/compiler/_mlir_libs/libHBDKPythonCAPI.so`（`sha256:481048312587091df8c3ac7cb4c37b4b7566f35c59280e3b719d0de0995dd933`）并纳入 `toolchain_digest`（共 12 个核心编译器二进制）。
- **Gate G3.8 子进程锚点自检 `[measured]`**：`post_fold_driver.py self-check` 在 `nash-p` (`mbpu=b30p`) 与 `nash-starry-p` (`mbpu=b30g`) 下均精确枚举 82 个 `b30-opt` Pass，定位 `hbdk-fold-ddr-compose-subview` 位于索引 `61/82` 并返回 `status="G3.8_PASS"`。
- **2ms 窗口取证与 4 臂零硬编码合成 `[measured]`**：对 `dt_3in1` 生产 `debug=False` 剖析产物 `occ_w1_e1_hist_r11_r05mem.json` + `champ_post_fold_subview.bc` 运行 `pfir_forensics.py`：
  - `timeline_source = "acu_occ_fallback"`，`span_us = 45746.5 us` `[measured]`；
  - 自动标记 `10` 个低算力窗口（触发 `C1_low_tae_duty` + `C3_no_unit_saturated`）与 `3` 个 `>200 us` 的 0-TOPS 悬崖 `[measured]`；
  - 自动合成全部 4 个正交候选臂：`S3P5_PF_M1`、`S3P5_PF_P7A`、`S3P5_PF_H1`、`S3P5_PF_M1_P7A`。
- **249-LG 真 `.bc` 变换与真实 `hbdk-post-sched` 校验 `[measured]`**：对 `champ_post_fold_subview.bc`（249 个 LayerGroup）运行 `pfir_passes.py apply`：
  - `PF-M1` 自动穿透嵌套 `Compose` 树 `1` 棵，擦除无下游消费者的死分片 `hbdk.store` `16` 个、配套 `hbdk.check` `16` 个、死 `hbdk.compose` `19` 个，并将 `21` 个存活 `hbdk.load` 无损重连至精简源张量 `[measured]`；
  - `PF-P7A` 在静态扫描中识别 `5` 处同 LG `hbdk.store -> hbdk.check -> hbdk.load` 往返旁路候选 `[measured]`；
  - `PF-H1` 自动完成 `4` 对零跨簇依赖、L1M 物理块零交集的 `conv=0` VPU LG 与紧邻纯 `TAE` LG 前移交错，通过 MLIR `module.operation.verify()`，且独立子进程运行真实 `hbdk-post-sched` 返回 `post_sched_ok = true` `[measured]`。

---

## 4. 实证阶段捕获并修复的 3 项真实边界问题

1. **B30 Post-Fold IR 中 `hbdk.store -> hbdk.check -> hbdk.load` 依赖链识别**：真实 B30 IR 中下游 `hbdk.load` 绑定的 DDR SSA Token 来自紧随 `hbdk.store` 的 `hbdk.check` 结果而非 `hbdk.store` 本体。已在 `pfir_passes.py` 中同时登记 `seen_stores[store_op.results[0]]` 与 `seen_stores[chk_op.results[0]]` 并补充回归单测。
2. **生产态 `occ.json` 紧凑 5 元组事件格式与 `debug=False` 模块前缀回退**：`bpu-hwperf-analyzer` 生产 `occ.json` 将事件存储为紧凑数组 `[unit_idx, seg_idx, start_us, end_us, extra]`，且 `debug=False` 下 `segments` 仅含全局段名。已在 `scan_2ms_windows.py` 原生支持紧凑 5 元组解码，并在 `pfir_forensics.py` 增加当窗口存在低效悬崖但 `occ.json` 无细粒度 `Mod` 名时自动回退采用 IR 扫描发现的 `discovered_mod_prefixes`。
3. **精简宿主机 Python 无 `_ctypes` 兼容与静态类型收敛**：将 `post_fold_driver.py` 的 `import ctypes` 改为在 `_load_capi_lib()` 与 `parse_cl()` 内惰性导入；同时修复 `repro_runner.py` 与 `topology_fingerprint.py` 的 `mypy` 类型收窄告警。

---

## 5. 机器门禁、单测覆盖率与多端同步审计 (Machine Gates)

- [x] **静态检查 (`ruff` & `mypy`)**：全量新增与修改文件 `ruff check` **0 issues**，`mypy --ignore-missing-imports` **0 issues** `[measured]`。
- [x] **全套 4 技能单元测试 (`sync_skills.sh test`)**：`bpu-ako-ab` (`62` tests) + `bpu-qat-bc-equiv-opt` (`13` tests) + `bpu-hwperf-analyzer` (`18` tests) 共 **93 个测试全部 PASS (`OK`)** `[measured]`。
- [x] **新模块测试覆盖率 (`>= 80%`)**：新增核心模块（`scan_2ms_windows.py` + `post_fold/*`）总计 `1434 / 1682` 可执行语句被覆盖，综合覆盖率 **85.3%** `[measured]`。
- [x] **安全与模块化红线审计**：全仓密钥/私钥扫描 `SECRETS_FOUND: 0`；全部 6 个新增生产脚本均严格 `< 800` 行（最大 `pfir_passes.py` `762` 行）；纯 Pre-Convert `bpu-qat-bc-equiv-opt` 代码树零污染。
- [x] **五端技能镜像同步 (`sync-skills-fleet`)**：`local` / `rtx5090` / `lq5090-docker` / `dev5090-034` / `bd4090` 五端哈希一致对齐。

## 人类工程师确认 (Human sign-off)

- [ ] 确认代码实现与架构隔离：`Stage 3.5 (POST_FOLD_TAIL)` 作为 Opt-in 尾段运行，未污染纯 Pre-Convert 主干（`<model>__e0` 与 `E1` 分叉基座保持纯净），且全部新增模块符合模块化与零硬编码规范
- [ ] 确认零 Agent 双轨复现与 Gate G3.8 防呆：`<model>__e0_pfir.{yaml,sh}` 具备完整子进程隔离 `self-check / snapshot / resume` 链路，工具链锚点漂移时可按退出码 `8` 安全回退至 `<model>__e0.sh`
- [ ] 确认真工具链与 `dt_3in1` 真 `.bc` 实证结论认可：`dev5090-034` 上 `hbdk4 4.16.1a2` Gate G3.8、`occ.json` 2ms 窗口取证、`PF-M1`/`PF-H1` 真 IR 变换与 `hbdk-post-sched` 校验及 85.3% 单测覆盖率满足验收标准
- [ ] 批准本次变更结项（签核同步后可按需合入 `feat/ako-v35-deep-explore`）
<!-- 人类补充: -->
