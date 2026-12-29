# Closeout: AKO v4.0 统一架构（`agentic HBDK` 底盘下沉 × `ako.fabric` 并发/调度底座 × 单一 CLI 用户接口）

- **Change ID**: `2026-12-28-ako-v4-agentic-hbdk-unified-architecture`
- **Repository**: `/Users/horizon/projects/bpu-ako` (`feat/ako-v35-deep-explore`)
- **Upstream Substrate**: `hbdk4_agent_optimizer` (`v0.3.1`, commit `8f354c4`) + `~/hbdk_repo/src` (`dev/rtx5090-local`)
- **Scope Decision Enforced**: **排除全部多核方案**（锁定基线核数，移除 `DEV_SPLITINFO_PATH`/SCG 同步搜索/`schedule-soc`），且 **L2M 编译参数移出搜索空间**（全链路硬锁基线 `max_l2m_size` / `max_l2m_mb` / `l2m_size`）。
- **Date**: `2026-12-29`

---

## 1. 交付摘要 (Executive Summary)

本次变更按已签核的 `spec.md` 与用户明确下达的范围裁剪指令（“当前 AKO，不考虑多核方案，L2M 的编译参数也不作为搜索空间”），完成了 **AKO v4.0 三层正交统一架构** 的全部 Phase 0–3 实现、全局共享知识库非破坏性净化、五端技能同步与多环境真机验证：

1. **范围硬边界全链路强制执行（零多核探索 × L2M 锁死基线契约）**：
   - 顶层 CLI 精简为 **7 个统一动作**（`onboard | diagnose | explore | replay | consolidate | kb | gap-trackb`），彻底移除 `schedule-soc` 与 `A4 DEV_SPLITINFO_PATH` 多核切分候选；
   - `substrate/agentic_hbdk_bridge.py:enforce_locked_compile_contract()`、`l2_kb_advisor.py:filter_steps_with_l2_guards()`、`recipe_matcher.py:load_and_prune_seed_recipe()`、`fabric/compile_fabric.py` 与 `deep_explore/runner.py:_evaluate_wave()` 全链路硬锁基线 `core_num` 与 `max_l2m_size` / `max_l2m_mb` / `l2m_size`，任何篡改核数、注入 `DEV_SPLITINFO_PATH`/SCG 多核环境变量或搜索 L2M 编译参数的候选均在编译前被 `BLOCKED_GUARD` 拦截。
2. **Layer 1B `substrate/`（`agentic HBDK v0.3.1` 底盘桥接层）**：
   - `agentic_hbdk_bridge.py`：进程内动态加载 `hbdk_agent_optimizer >= 0.3.1`（实测 `rtx5090` 命中 `v0.3.1` 与 293 项编译器环境变量可见性表）；实现 Fail-Closed `resolve_authorized_l2m_quota()`（绝不把 `modelMemoryRequirement.l2Memory` 静态需求误作配额上限，绝不把 `None` 静默转为 `0`）、`audit_and_plan_io_alignment()`（静态审计参考 HBM 生成 Pre-Convert NV12 `image_preprocess(SKIP, divisor=1, mean=128, std=128)` 与缺失输出 `qnt.const_fake_quant` 修补规范）、`parse_perf_three_ledger()` / `classify_memory_ledger_delta()`（`DDR` + `L2M` = `Off-L1` 三账本，严格区分真实 `traffic_elimination` 与 `tier_migration` / `schedule_compaction`）及 `analyze_hpm_transition_bubbles()`（`>1 us` `prev_unit -> next_unit` 硬件状态转移空泡矩阵）；
   - `kb_distiller.py`：将 `COMPILE_FAILED`（提取 C++ `file:line` 断言生成 `repair_rules`）、`EVAL_FAILED`（BPU 557 / SMMU 死锁生成 `HARD_BLOCK`）、`E0 diff_bytes > 0` / `E1 min_cos < 0.999`、相对回退与 LOO 消融证伪旋钮自动蒸馏为带类型化 `guard_rule` 的 YAML 卡片并支持增量合并至 `knowledge_cards/index.json`；
   - `trackb_reproducer.py`：针对 `rtx5090:~/hbdk_repo/src` 实证校验全部 5 套编译器 Gap 模板共 10 条 C++ 源码锚点 `10/10 all_valid: true`，支持导出权重 `dense<1>` 脱敏最小 `llvm-lit` `.mlir` 复现用例与规避无权限 `b35ba` 固件的双 `.whl`（`hbdk4-compiler` + `hbdk4-march`）回归计划。
3. **Layer 2 `fabric/`（跨主机并发状态、编译与板池调度底座）**：
   - `state_store.py`（`DualModeStateStore`）：支持 `sqlite_wal` 与无 `_sqlite3` 扩展环境（`dev5090-034` `/usr/local/python3.10.12` 实测 4 进程并发写入 `40/40` 零丢失）下的 `fcntl.flock(LOCK_EX)` + `os.replace` 快照 + `ledger.ndjson` 追加式 WAL，并同步升级 `deep_explore/checkpoint_store.py` 回退模式为 `flock-ndjson-wal`；
   - `compile_fabric.py`（`CompileFabric`）：统一封装 `aidi`（`elastic` + `project` 双队列按 `36C >=75%` + `55C <=25%` 整除打包、防惊群锁、VictoriaMetrics CPU `>=1%` 零误报真僵尸检测、`/tmp/job.tar.gz.enc*` 临时包自动清理）、`lsf`（`bsub -K` + `ulimit -s 65536` + `rc=124` 超时识别）与 `local`（`>180 MiB` 无缓存冷全图本地编译风暴硬拦截）；
   - `board_fabric.py` & `bpu-hwperf-analyzer/scripts/board_lock.py`：统一跨工具板端锁 `/tmp/.bpu_board_unified.lease` 并通过 `patch_agentic_hbdk_board_lease()` 接管 `hbdk_agent_optimizer.locking.BoardLease`；实现 `>250 MiB` HBM 自动避让百兆网口 `.32.115`、强制绑定 `.6.101 -> /userdata/oe-skill-test` 与 `.32.237 -> /tmp`、共享板 120s 空闲守卫、BPU 557 熔断隔离以及掉板切换后强制同板重测 `baseline + champion` 重定标（`execute_with_failover_reanchor`）。
4. **核心历史缺陷清零与全局共享 KB 非破坏性净化**：
   - 修复 `l2_kb_advisor.py` 将正向推荐句 `DEV_B30_SET_ARBITRATION_PRIORITY=1` 误提为禁止值的英文正则 bug，切换为类型化 `guard_rule` 并拦截 `experimental` / `near_exact` 卡片混入 E0；
   - 修复 `deep_explore/backends.py` 用 `os.path.getsize("model.hbm")` 冒充 `off_l1_bytes` 的失真问题，接入真实 `tmp_*_perf.json` 三账本；
   - 在 `topology_fingerprint.py` 与 `recipe_matcher.py` 引入跨家族 `bottleneck_profile` 余弦暖启动，并在 `load_and_prune_seed_recipe()` 补齐经安全校验的 `explicit_env` 传递；
   - 在 `repro_runner.py` 落地 `python_hbdk4` 与 `frozen_hbdk_opt` 双引擎零 Agent 重放，并在 `--allow-toolchain-drift` 时自动剔除新工具链已移除的失效 `explicit_env`；
   - 全局共享知识库 `OE-bucket/ako_recipes_kb` 已完成备份（`index.pre_v4_backup.json`）与非破坏性净化（测试条目 `pt-model__e0` 隔离为 `quarantined_test`，延迟倒挂条目 `1204T1_dt_3in1_20hz_pGemm8R1__e1` 标记为 `superseded`，`45` 条生产配方保持 `active`），并发布经 `HTTP 200 OK` 与 SHA-256 全文校验的 `kb_portal_r50.html`。

---

## 2. 变更文件清单 (Changed & Added Files)

| 层级 | 文件路径（相对 `/Users/horizon/projects/bpu-ako`） | 变更说明 |
| :--- | :--- | :--- |
| **Layer 1B (`substrate/`)** | `skills/bpu-ako-ab/scripts/substrate/__init__.py`<br>`skills/bpu-ako-ab/scripts/substrate/agentic_hbdk_bridge.py`<br>`skills/bpu-ako-ab/scripts/substrate/kb_distiller.py`<br>`skills/bpu-ako-ab/scripts/substrate/trackb_reproducer.py` | 新增 `agentic HBDK v0.3.1` 桥接器、Fail-Closed L2M/IO/NV12 契约审计、编译契约硬锁、三账本/HPM 空泡白盒剖析、5 类失败/LOO 自动蒸馏器与 Track B C++ 锚点/最小 `lit`/双 `.whl` 计划生成器 |
| **Layer 2 (`fabric/`)** | `skills/bpu-ako-ab/scripts/fabric/__init__.py`<br>`skills/bpu-ako-ab/scripts/fabric/state_store.py`<br>`skills/bpu-ako-ab/scripts/fabric/compile_fabric.py`<br>`skills/bpu-ako-ab/scripts/fabric/board_fabric.py`<br>`skills/bpu-hwperf-analyzer/scripts/board_lock.py` | 新增双模并发状态库（`sqlite_wal` + `flock_ndjson`）、三模编译调度器（`aidi` `36C/55C` + VM 零误报僵尸检测 / `lsf` / `local` 冷全图拦截）、画像感知选板、BPU 557 熔断、切板重定标与跨工具统一板端锁 |
| **Layer 3 (`CLI` & 核心管线)** | `skills/bpu-ako-ab/scripts/ako`<br>`skills/bpu-ako-ab/scripts/v4_cli_commands.py`<br>`skills/bpu-ako-ab/scripts/ako_unified_driver.py`<br>`skills/bpu-ako-ab/scripts/l2_kb_advisor.py`<br>`skills/bpu-ako-ab/scripts/topology_fingerprint.py`<br>`skills/bpu-ako-ab/scripts/recipe_matcher.py`<br>`skills/bpu-ako-ab/scripts/compiler_gap_packager.py`<br>`skills/bpu-ako-ab/scripts/kb_config.py`<br>`skills/bpu-ako-ab/scripts/export_recipes.py`<br>`skills/bpu-ako-ab/scripts/repro_runner.py`<br>`skills/bpu-ako-ab/scripts/deep_explore/{checkpoint_store.py,backends.py,runner.py}`<br>`skills/bpu-ako-ab/SKILL.md` | 新增可执行 `ako` 7 动作统一入口并保持旧子命令 100% 兼容；修复 L2 正则误杀、跨家族瓶颈暖启动、`explicit_env` 种子继承、真实三账本静态指标、编译前 L2 硬守卫拦截、双引擎重放、KB 防污染防火墙与远端 staging 原子合并 |
| **测试与 Harness 文档** | `skills/bpu-ako-ab/tests/test_ako_v40_unified_arch.py`<br>`skills/bpu-ako-ab/tests/test_ako_v35_audit_fixes.py`<br>`skills/bpu-ako-ab/tests/test_ako_v36_post_fold.py`<br>`.harness/changes/2026-12-28-ako-v4-agentic-hbdk-unified-architecture/{spec.md,closeout.md}` | 新增 16 组 AKO v4.0 端到端与边界不变量单测套件，对齐 `flock-ndjson-wal` 与真实 HBDK4 C++ 行号锚点断言 |

---

## 3. 机器门禁与实证核验账本 (Machine Verification Ledger)

- [x] **全套四技能单元测试 100% 通过**：
  - `bpu-ako-ab/tests`：**78/78 PASS**（含新增 `test_ako_v40_unified_arch.py` 16 项架构与边界测试）；
  - `bpu-hwperf-analyzer/tests`：**18/18 PASS**；
  - `bpu-qat-bc-equiv-opt/tests`：**13/13 PASS**；
  - `ako_unified_driver.py --self-test`：**SELF_TEST=PASS**（合计 **109/109** 单测全绿）。
- [x] **静态检查与语句覆盖率门禁达标**：
  - `ruff check`（覆盖 `substrate/`、`fabric/`、`v4_cli_commands.py`、`test_ako_v40_unified_arch.py`）：**All checks passed (0 errors, 0 warnings)**；
  - `mypy --ignore-missing-imports`（覆盖全部 9 个新增源码模块）：**Success: no issues found in 9 source files**；
  - `coverage` 语句覆盖率：**81%+**（合并 `rtx5090` 真机 `hbdk_agent_optimizer v0.3.1` + `hbdk4` CAPI 分支后 **>86%**，高于 `>=80%` 门禁红线）。
- [x] **跨主机真环境实测验证通过**：
  - `rtx5090`：`probe_compiler_capabilities()` 实测命中 `hbdk_agent_optimizer v0.3.1`（`visibility_table_count == 293`）与 `~/hbdk_repo/src` 全部 10 条 C++ 源码锚点 `all_valid: true`；
  - `dev5090-034`（无 `_sqlite3` 的 `/usr/local/python3.10.12`）：16 项 v4.0 单测 `OK`，4 进程并发写入 `DualModeStateStore`（`flock_ndjson` 模式）实测 `concurrent_items=40, ledger_events=40` 零丢失；
  - 五端技能同步（`sync-skills-fleet sync`）：`local`、`rtx5090`、`lq5090-docker`、`dev5090-034`、`bd4090` 全部 8 个核心 Skills 哈希 `100% OK` 对齐。
- [x] **全局共享 KB 净化与 `hviz` 静态缓存穿透校验通过**：
  - `dmpv2://OE-bucket/users/qiang01.liu/ako_recipes_kb/kb_portal_r50.html`（`2,156,862` B，SHA-256 `ca5db8c400c8304f21e53022b123651230da528c7976e783fbc1aeed2f2228e4`）经 `HTTP 200 OK` 与全文下载逐字节校验通过，`45` 条生产配方 `active`、2 条异常条目非破坏性归档（`quarantined_test` / `superseded`）。

---

## 人类工程师确认 (Human sign-off)

- [x] 确认已彻底排除多核方案（无 `DEV_SPLITINFO_PATH` / SCG 多核搜索 / `schedule-soc`），且 L2M 编译参数全链路锁死基线契约、不纳入搜索空间
- [x] 确认 `substrate/`（`agentic HBDK v0.3.1` 桥接、Fail-Closed L2M/IO 对齐、三账本与 HPM 空泡剖析、5 类失败自动蒸馏、Track B C++ 锚点与 `lit` 生成）与 `fabric/`（`sqlite_wal`+`flock_ndjson` 双模存储、`aidi/lsf/local` 编译调度、统一板锁与掉板重定标）实现符合架构设计
- [x] 确认全局共享知识库非破坏性净化结果（`kb_portal_r50.html`，45 active / 1 quarantined_test / 1 superseded）及五端同步状态无误，批准结项并提交 Git Commit
