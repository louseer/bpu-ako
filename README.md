# BPU AKO — Horizon BPU Decoupled 4-Skill Optimization Suite

地平线 BPU（J6P `nash-p` / S6P `nash-starry-p`）自动化性能分析与迭代优化（AKO）四组件解耦 Skill 源码仓库。

## 仓库结构

```text
bpu-ako/
├── skills/
│   ├── bpu-ako-ab/              # 总控编排：两层循环、四类瓶颈 triage、三道门禁、E0->E1 双轨、
│   │                            #          零 Agent 配方导出、Gate G3.5 拓扑指纹、多模型 KB 路由与全局同步
│   ├── bpu-qat-bc-equiv-opt/    # d 层：免 Export pre-convert QAT .bc 代数等价图变换（E0 + E1）
│   ├── bpu-qat-bc-hpc-opt/      # c/b 层：L1M/L2M 片上驻留 HpcContext、Pure-NHWC、基线 L2M 锁死与单点 lg=60
│   └── bpu-hwperf-analyzer/     # 底座：7 板池安全调度、动态主频、三档正交 MAC 瀑布、1:1 ACU L1M/L2M 水位与四账合一 HTML
├── docs/
│   └── diagrams/
│       ├── arch_overview.svg    # 四组件解耦与两层循环架构图
│       └── kb_routing_gates.svg # 多模型配方 KB 4 层路由与 Gate G1-G5/G3.5 防呆图
├── scripts/
│   └── sync_skills.sh           # 仓库 <-> ~/.claude/skills/ <-> 远端宿主机（dev5090-034 / bd4090 / rtx5090）同步与测试脚本
├── .gitignore
└── README.md
```

## 版本演进（Git Tags）

| Tag | 日期 | 里程碑内容 |
|---|---|---|
| `v2.4.0` | 2026-12-17 | 四组件解耦架构落地（`bpu-ako-ab` + `bpu-qat-bc-equiv-opt` + `bpu-qat-bc-hpc-opt` + `bpu-hwperf-analyzer`） |
| `v2.5.0` | 2026-12-18 | Phase-1 高优 E0 主干封板 → Phase-2 独立 `ako/e1-opt` 分支；默认锁死 Baseline L2M 与单点 `lg=60`；移除 `.hbo` 分段 |
| `v2.6.0` | 2026-12-18 | 新增 `build_ako_summary_report.py` 8 章节复盘总报告 HTML 与四账合一双 HTML 互链交付 |
| `v3.1.0` | 2026-12-24 | 两层优化循环（4 类机会 `triage` × `a-e` 单变量层）、零 Agent 配方导出（G1–G5）、Gate G3.5 6 层 MLIR 拓扑与量化 Schema 指纹、多模型 KB 4 层智能路由与安全热启动剪枝 |
| `v3.1.1` | 2026-12-24 | 全局共享配方知识库（OE-bucket `ako_recipes_kb`）4 端自动解析（`kb_config.py`）、`sync-kb` 轻量镜像同步、`export-recipes` 自动反哺全局 KB、最新轮次 `ako-e0-*` tag 自动选取、JuiceFS 无 `rename` 权限安全覆写及 `mod_contains` 匹配增强 |
| `v3.2.0` | 2026-12-25 | 双层 KB 交互式管理门户 `kb_portal.html`（recipes + 119 张 L2 `knowledge_cards`）及自动重建 |
| `v3.3.0` | 2026-12-25 | `register-recipe` 自定义/AIDI 配方零 Agent 自动入库（E0+E1 自动合并）、`kb_portal_latest.html` 防缓存跳转页与全局实时搜索 |
| `v3.4.0` | 2026-12-25 | AKO v3.4 四大策略升级：(1) 编译器 `explicit_env` 分层 Preset（B1/B2/B3_gated）+ 宿主机 Env 清洗 + `d→b→c` 重排与 Spill 门控 `HpcContext`；(2) `lg×balance` 2D 微网格（`local`/`aidi` Wave A + 条件 Wave B `plan-balance-refine`）；(3) 外层 `triage` 6 核 `AAE` 偏斜与精确 `exposed_us`（`unit \ TAE`）+ Layer-2 119 张知识卡片检索与可执行负向守卫（`advise-kb`/`blocked_by_guards`）；(4) 5 个纯结构内置 QAT `.bc` Pass（`E-HOMOG-1D`/`E-SAT-CLIP`/`E-LN-PRE-TR`/`E-CAT-FLATTEN`/`E-ZERO-KEEPALIVE` + opt-in `E-POSTNORM-F16`）与编译前 3-Seed CPU E1 分支敏感度探针（`probe-e1`） |
| `v3.5.0` | 2026-12-26 | AKO v3.5r2 MAC 极限压榨与长时深度寻优升级：(1) Phase 1 三档硬件 MAC 峰值分母（`int8` 32.768 / `i16f` 16.384 / `i16fw` 8.192 TOPS/GHz/core）+ Shapley `1/k` 守恒正交损耗瀑布（`mac_efficiency_waterfall.py`）+ `KNOWN_BARE_COMPILER_ENVS` 裸变量清洗与缓存哈希 + `PAIRWISE_MUTEX_RULES` 成对互斥锁 + `.so` 二进制旋钮探测；(2) Phase 2 `deep-explore` 长时自主寻优引擎（SQLite WAL 断点续跑、Stage-Locked Base、`hbm_sha256` 0s 去重 + 4D 帕累托非支配集 + 分族保底、专属 5 板池 + 灰区同板 `C-X-C` 配对复测、瀑布加权 UCB1、正交 Crossover + 并行 LOO 消融、L2 负向经验草稿自动沉淀与交互式 `hviz` Dashboard）；(3) Phase 3A 安全 MAC 几何塑形（`E-TOKEN-2D-BALANCE` + 带 `sumin`/配对零填充守卫的 `E-CHANNEL-PAD-ALIGN` + `mac_shaped_prefixes.json` 豁免）+ 单区增量热缓存验证 `hotspot-slice-loop` + Phase 3B 编译器 Gap 自动打包器 `package-compiler-gaps` |

## 全局共享配方知识库（`ako_recipes_kb`）

配方知识库持久化在 OE-bucket（不提交重型 `.bc`/`.hbm` 至本 Git 仓库），默认解析优先级：
`CLI > AKO_RECIPE_KB > ~/.ako/config.json > /horizon-bucket/OE-bucket/users/qiang01.liu/ako_recipes_kb > /workspace/ako_recipes_kb > ~/.ako/recipes_kb`

- Canonical URI: `dmpv2://OE-bucket/users/qiang01.liu/ako_recipes_kb`
- 状态查看与拉取同步：
  ```bash
  python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py sync-kb --status
  python3 ~/.claude/skills/bpu-ako-ab/scripts/ako_unified_driver.py sync-kb --direction pull
  ```

## 日常开发、测试与多端同步

```bash
# 1. 查看仓库与本机 ~/.claude/skills/ 的树级 SHA-256 对齐状态
./scripts/sync_skills.sh status

# 2. 若直接修改了本机 ~/.claude/skills/，先拉回仓库再提交
./scripts/sync_skills.sh pull
./scripts/sync_skills.sh test
git diff && git add -A && git commit -m "feat: <description>"

# 3. 若在本仓库内开发，测试通过后部署到本机与远端开发机（带 SHA-256 校验）
./scripts/sync_skills.sh test
./scripts/sync_skills.sh deploy-local
./scripts/sync_skills.sh deploy-remote dev5090-034 bd4090 rtx5090
```

## 相关文档

- 设计文档（飞书）：`https://horizonrobotics.feishu.cn/docx/PrtBdlGz2obEB7xK2Cncp23Undh`
- 功能介绍与用户使用手册（飞书）：`https://horizonrobotics.feishu.cn/docx/RxOQdgbs8ovRSrxPSoxcLJFOnid`
