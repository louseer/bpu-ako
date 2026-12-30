#!/usr/bin/env python3
"""Phase 3B Compiler Gap Packager (`compiler_gap_packager.py`) for `hbdk_repo` `feature-flow`.

Consumes `detected_compiler_gaps` emitted by `mac_efficiency_waterfall.py` and scaffolds
ready-to-review `.harness/changes/<date>-<slug>/spec.md` documents grounded in exact
HBDK4 C++ source anchors (`R-08` & `R-09`) while keeping `## 人类工程师确认 (Human sign-off)`
strictly unticked (`[ ]`) for `harness-hviz-sync` interactive human approval.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GAP_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "gap-seed-i16f-hilo-weight-reuse": {
        "slug": "i16f-hilo-weight-l1m-reuse",
        "title": "B30P I16F Hi/Lo ConvAdd Weight L1M Residency & K-Tile Co-Scheduling",
        "cpp_anchors": [
            "hbdk/lib/Conversion/HbirPartition/PostQuantPatterns/Int16ConvPatterns.cpp:218-236",
            "hbdk/lib/Dialect/B30/IR/Target/B30ConvConfig.cpp:1-80",
        ],
        "design_constraints": [
            "Hi/Lo 累加依赖链：`Int16ConvPatterns.cpp:218-236` 将 `si16×si8` 拆为 `HiConv = Conv2dOp(X_hi, W)` 与 `LoConv = ConvAddOp(X_lo, W, sumin=HiConv << 8)`，二者存在严格数据依赖，必须在同一 `hbdk.fusion` / LayerGroup 内紧邻调度，共享同一块 L1M 权重 buffer。",
            "严禁调用 `reorderByTile` 做 K 维重排对齐：依据 KB 负向卡片 `neg-b5977d1f35fb`（曾造成 `+5.346 ms` 灾难性回退），Hi/Lo 必须直接复用原始共享 `qnt.const_fake_quant` 权重 SSA 值。",
            "L1M 驻留门控：仅当单 `K_tile <= 512`（单 tile 权重 `<= 256 KiB`）且受显式开关 `HBDK_I16F_KEEP_KTILE_FUSED=1` 控制时锁定 Hi/Lo 同驻 L1M，防止挤占激活双缓冲；L2M 配额严格保持与基线一致（不纳入搜索）。",
        ],
    },
    "gap-codegen-snapshot-warm-replay": {
        "slug": "codegen-snapshot-contract-replay",
        "title": "CodegenSnapshot Contract-Verified Subgraph Warm Replay for Micro-Arch Sweeps",
        "cpp_anchors": [
            "hbdk/lib/Transforms/CodegenPass/CodegenChoice.cpp:1-120",
            "hbdk/include/hbdk/Support/EnvVarSetup.h:1-120",
        ],
        "design_constraints": [
            "显式重放契约头校验（防御 `neg-0dc7e98d157f`）：序列化快照必须写入 `replay_contract = sha256(hbdk_git_sha, march, core_num, max_l2m_size, subgraph_io_layouts, subgraph_io_memory_spaces)`，任意字段不匹配立即 Fail-Closed 回退常规 DP 编译。",
            "环境变量分桶隔离：`KNOWN_BARE_COMPILER_ENVS`（含 `CODEGEN_MAX_TILING_NUM` 等）与 `HBDK_*`/`DEV_B30_*` 共同计入缓存键，杜绝跨实验串桶。",
        ],
    },
    "gap-b30-tae-dp-early-prune": {
        "slug": "b30-tae-tiling-dp-early-prune",
        "title": "CodegenChoice B30 TAE Tiling DP Dominated-State Pruning & Cost Fidelity",
        "cpp_anchors": [
            "hbdk/lib/Transforms/CodegenPass/CodegenChoice.cpp:199-280",
            "hbdk/lib/Dialect/B30/IR/Target/B30PerfConfig.cpp:2002-2018",
        ],
        "design_constraints": [
            "针对单核大 LayerGroup（`lg >= 36`）在 `CodegenChoice.cpp:199-280` 中的枚举瓶颈，在不改变 `max_l2m_size` 基线契约的前提下引入支配态提前剪枝（Dominated Tiling State Pruning）。",
            "校准 `B30PerfConfig.cpp:2002-2018` 静态带宽效率系数与实板 HPM 三账本的一致性，保持默认关闭（Opt-In）与 `E0 0-Byte Bit-Exact`。",
        ],
    },
    "gap-b30-nested-compose-roi-dce": {
        "slug": "b30-nested-compose-roi-dce",
        "title": "HbdkFoldDdrComposeSubview Recursive Multi-Level Compose & Subview ROI Store DCE",
        "cpp_anchors": [
            "hbdk/lib/Transforms/HbdkFoldDdrComposeSubviewPass.cpp:127-364",
        ],
        "design_constraints": [
            "递归穿透多层 DDR `hbdk.compose` 树与零偏移/局部偏移透明 `hbdk.subview` 包装，将下游所有 `hbdk.load` 真实消费的 N-D ROI 逆向投影到叶子 `hbdk.store` 分片；剪除零消费者死分片写入。",
            "绝对保护任何非 `hbdk.load` 消费者（`hbdk.native_store`、`hbdk.barrier`、`hbdk.layer_group_end`、0-result `b30.check` 等），一旦缓冲区存在不透明逃逸立即跳过该树。",
            "严禁篡改基线 `max_l2m_size` 或开启 `alloc_l2m_only_for_specified=True`；保持 `E0 0-Byte Bit-Exact`。",
        ],
    },
    "gap-b30-acu-chk-hetero-window": {
        "slug": "b30-acu-chk-hetero-window",
        "title": "B30 ACU Check Dependency Relaxation & VPU-TAE Heterogeneous Overlap Scheduling",
        "cpp_anchors": [
            "hbdk/include/hbdk/Transforms/CodeGen/HbdkPostSchedStrategy.h:43-55",
            "hbdk/lib/Dialect/B30Vpu/IR/B30VpuPerf.cpp:1875-1925",
            "hbdk/lib/Dialect/B30/IR/Target/B30PerfConfig.cpp:2002-2018",
        ],
        "design_constraints": [
            "缩小 ACU `CHK` / `SET` 屏障粒度：对零跨簇 SSA 数据依赖且 8 MiB L1M 物理块生命周期完全不相交的 `conv=0` VPU 簇与紧邻纯 `TAE` 簇，允许跨簇流水重叠执行，消除 VPU 主导悬崖区 `TAE 0-TOPS` 停顿。",
            "严禁盲目重分配已搜索完成的 `allocated_info` L1M 字节偏移（防御 `+5,100.7 us` Bank 失配负向结果）与全图擦除 `layer_group_end`（防御 `+239.8 us` Load 端口争用）。",
            "默认通过显式环境变量门控（Opt-In）启用，并保持 `E0 0-Byte Bit-Exact` 硬件输出逐字节一致。",
        ],
    },
    "gap-i16f-ffn-per-op-splitk-l1m-guard": {
        "slug": "i16f-ffn-per-op-splitk-l1m-guard",
        "title": "I16F FFN Per-Op L1M-Spill & Max-FP24-Chunk Guarded Split-K (`Track B2-3`)",
        "cpp_anchors": [
            "hbdk/lib/Dialect/B30Fusion/Transforms/Patterns/Opt/I16FFfnSplitKPatterns.cpp:220-260",
            "hbdk/lib/Dialect/B30/IR/Target/ConvConfig.cpp:170-188",
        ],
        "design_constraints": [
            "`I16FFfnSplitKPatterns.cpp:226` 当前仅按全局标量 `HBDK_I16F_FFN_SPLIT_K_SIZE` 判断 `hiddenSize <= splitK`，无法区分 L1M 溢出 FFN（如 ATE `2035x2048 = 8.34 MB > 8 MiB`）与 L1M 内 FFN（如 DiT `240x4096 = 1.97 MB`），导致拆分 ATE 到 `2x1024` 时顺带把 DiT 拆成 `4x1024` 并触发 B30P `FP24 sumin` E1 漂移（`0.99786`）。",
            "新增按算子门控：`HBDK_I16F_FFN_SPLIT_K_MAX_CHUNKS`（如 `3`）或 `HBDK_I16F_FFN_SPLIT_K_MIN_INTERMEDIATE_BYTES`（如 `4194304`），使溢出 FFN 拆 `2x1024`（拿满 `-1.1 ms`）而大 K 小 M FFN 保持 `<=2-3` 段（守住 `min_cos >= 0.9993`）。",
            "保持默认关闭（Opt-In），严禁触碰 L2M 配额或多核切分。",
        ],
    },
    "gap-vpu-warp2d-si16-fast-blockc": {
        "slug": "warp2d-si16-fast-blockc-gen",
        "title": "B30Vpu Warp2dSI16Fast Generalization Beyond C=4 (`blockC`, E0 Bit-Exact)",
        "cpp_anchors": [
            "hbdk/lib/Dialect/B30Vpu/IR/B30VpuPerf.cpp:1875-1925",
            "hbdk/include/hbdk/Support/EnvVarSetup.h:315-399",
        ],
        "design_constraints": [
            "当前 `HBDK_VPU_WARP2D_SI16_FAST=1` 仅命中 `C=4` 通道，遗漏 PV DT / BEV 模型中大量 `C=16/32/64` SI16 warp（`~1.28 ms` 暴露 VPU 热点）。",
            "将快路径按 `blockC` 泛化到 `C > 4`，严格保持 `E0 0-Byte Bit-Exact` 逐字节硬件等价，不改变基线 L2M 或核数契约。",
        ],
    },
    "gap-codegen-cache-op-scoped-env-key": {
        "slug": "codegen-cache-op-scoped-env-key",
        "title": "CodegenCache Operator-Scoped Env Var Hashing for 70-90% Env-Sweep Reuse",
        "cpp_anchors": [
            "hbdk/lib/Transforms/CodegenPass/CodegenCache.cpp:89-112",
            "hbdk/lib/Support/EnvVarSetup.cpp:497-505",
        ],
        "design_constraints": [
            "`CodegenCache.cpp:96` 当前无条件将全局 `EnvVarSetup::getEnvVarList()` 写入每个 LayerGroup 的 Blake3 key，导致只修改算子局部环境变量（如 `HBDK_I16F_FFN_SPLIT_K_SIZE`、`HBDK_VPU_WARP2D_SI16_FAST`、`HBDK_SDPA_*`）时全图 100% LG 缓存失效。",
            "引入显式 `EnvVarScope`（`Global` vs `I16FFfn` / `Warp2d` / `Sdpa` / `Softmax`），仅当 `func::FuncOp` 内包含匹配算子时才将该局部 env 写入 `getBinaryForLayerGroup` 哈希；对未声明 scope 的 env 严格 Fail-Closed 归为 `Global` 确保零错误复用。",
        ],
    },
}


def verify_all_template_anchors(hbdk_src_root: str) -> Dict[str, Any]:
    """Verify every C++ source anchor in `GAP_TEMPLATES` against a live `hbdk_repo/src` tree."""
    import sys as _sys

    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in _sys.path:
        _sys.path.insert(0, scripts_dir)
    from substrate.trackb_reproducer import verify_hbdk_cpp_anchors

    all_anchors: List[str] = []
    for tpl in GAP_TEMPLATES.values():
        all_anchors.extend(str(a) for a in (tpl.get("cpp_anchors") or []))
    return verify_hbdk_cpp_anchors(hbdk_src_root, all_anchors)


def _render_feature_flow_spec_md(
    *,
    gap: Mapping[str, Any],
    model_name: str,
    date_str: str,
) -> Tuple[str, str]:
    gap_id = str(gap.get("gap_id") or "gap-custom")
    ev_text = str(gap.get("evidence") or gap.get("evidence_metric") or "measured_in_mac_waterfall")
    cpp_hint = str(gap.get("target_cpp") or gap.get("hbdk_source_anchor") or "hbdk/lib/")
    tpl = GAP_TEMPLATES.get(gap_id, {
        "slug": re.sub(r"[^a-z0-9-]+", "-", gap_id.lower()).strip("-"),
        "title": f"HBDK4 Compiler Optimization for {gap_id}",
        "cpp_anchors": [cpp_hint],
        "design_constraints": [str(gap.get("recommendation") or "Follow E0 0-Byte Bit-Exact gate.")],
    })
    slug = str(tpl["slug"])
    anchors_md = "\n".join(f"- `{a}`" for a in tpl["cpp_anchors"])
    constraints_md = "\n".join(f"{i}. {c}" for i, c in enumerate(tpl["design_constraints"], start=1))

    md = f"""# Spec: {tpl['title']}

- **Change ID**: `{date_str}-{slug}`
- **Source AKO Gap ID**: `{gap_id}`
- **Trigger Model**: `{model_name}`
- **Measured Evidence**: {ev_text}
- **Target Repository**: `~/hbdk_repo` (isolated worktree required per `feature-flow`)

## 1. 背景与实测瓶颈 (Motivation & Measured Evidence)

AKO v3.5r2 四账合一 `mac_efficiency_waterfall` 在模型 `{model_name}` 上定位到编译器层根因瓶颈 `{gap_id}`（严重度：`{gap.get('severity', 'HIGH')}`）：
- 实测证据：`{ev_text}`
- 仅靠图级等价变换或环境变量无法消除该硬件级损耗，需在独立 worktree 中按 `feature-flow` 修改编译器 Pass。

## 2. C++ 源码锚点与硬性工程约束 (C++ Source Anchors & Safety Constraints)

### 源码锚点
{anchors_md}

### 硬性安全约束（源自全局 KB 负向卡片审计）
{constraints_md}

## 3. 验证与门禁计划 (Verification & Gate Plan)

1. 在 `rtx5090` 独立 worktree 构建单元测试（GoogleTest / FileCheck IR 测试，覆盖率 `>= 80%`）。
2. 在 `{model_name}` 上使用显式开关开启编译，验证 **E0 0-Byte Bit-Exact**（3-Seed `101, 202, 303` `diff_bytes == 0`）。
3. 在专属 J6P 板池执行同板 `Champ -> Cand -> Champ` 实测与 `bpu-hwperf-analyzer` 四账复核，确认 DDR 权重重读比或编译耗时按预期下降。
4. 通过 `~/.local/bin/hbdk-pack-mr` 生成跨网补丁包走 `gitlab.hochip.cc/hbdk/hbdk4` MR 流程。

## 人类工程师确认 (Human sign-off)

- [ ] 确认上述 C++ 源码定位与硬件依赖约束（含 `sumin` / `replay_contract` 防御规则）准确无误
- [ ] 确认显式环境变量门控命名与默认关闭（Opt-In）策略符合主仓规范
- [ ] 批准在独立 `hbdk_repo` worktree 启动 `feature-flow` 编码实现
"""
    return slug, md


def _extract_post_fold_gaps_from_deep_summary(
    deep_explore_summary: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Synthesize compiler-gap entries backed by Stage 3.5 Post-Fold on-board net gains."""
    if not isinstance(deep_explore_summary, Mapping):
        return []
    pf_champ = deep_explore_summary.get("post_fold_champion")
    if not isinstance(pf_champ, Mapping):
        return []
    pf_spec = pf_champ.get("pfir_spec") or {}
    net_gain = pf_champ.get("net_gain_vs_pre_convert_us")
    trial_id = pf_champ.get("trial_id")
    med_us = pf_champ.get("median_us")
    out: List[Dict[str, Any]] = []
    if pf_spec.get("enable_recursive_compose_dce"):
        out.append({
            "gap_id": "gap-b30-nested-compose-roi-dce",
            "severity": "HIGH",
            "evidence": (
                f"Stage 3.5 trial `{trial_id}` (`PF-M1` recursive nested DDR compose ROI DCE) "
                f"achieved -{net_gain} us net on-board gain ({med_us} us, E0 0-Byte Bit-Exact)."
            ),
        })
    if pf_spec.get("enable_l1m_disjoint_cluster_interleave") or pf_spec.get("enable_intra_lg_safe_cse_bypass"):
        out.append({
            "gap_id": "gap-b30-acu-chk-hetero-window",
            "severity": "HIGH",
            "evidence": (
                f"Stage 3.5 trial `{trial_id}` (`PF-H1`/`PF-P7A` post-fold window optimization) "
                f"achieved -{net_gain} us net on-board gain ({med_us} us, E0 0-Byte Bit-Exact)."
            ),
        })
    return out


def package_compiler_gaps(
    *,
    mac_waterfall: Mapping[str, Any],
    out_dir: str,
    model_name: str = "model",
    date_str: Optional[str] = None,
    deep_explore_summary: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Emit `.harness/changes/<date>-<slug>/spec.md` drafts for all detected compiler gaps."""
    d_str = date_str or _dt.date.today().strftime("%Y%m%d")
    gaps = list(mac_waterfall.get("detected_compiler_gaps") or [])
    existing_ids = {str(g.get("gap_id") or "") for g in gaps}
    for pf_g in _extract_post_fold_gaps_from_deep_summary(deep_explore_summary):
        if pf_g["gap_id"] not in existing_ids:
            gaps.append(pf_g)
            existing_ids.add(pf_g["gap_id"])
    os.makedirs(out_dir, exist_ok=True)
    emitted: List[Dict[str, Any]] = []

    for g in gaps:
        slug, md_txt = _render_feature_flow_spec_md(gap=g, model_name=model_name, date_str=d_str)
        change_dir = os.path.join(out_dir, f"{d_str}-{slug}")
        os.makedirs(change_dir, exist_ok=True)
        spec_path = os.path.join(change_dir, "spec.md")
        with open(spec_path, "w", encoding="utf-8") as fh:
            fh.write(md_txt)
        emitted.append({
            "gap_id": g.get("gap_id"),
            "change_id": f"{d_str}-{slug}",
            "spec_md_path": os.path.abspath(spec_path),
            "hviz_render_hint": (
                f"python3 ~/.claude/skills/harness-hviz-sync/scripts/harness_hviz_sync.py render --md {os.path.abspath(spec_path)}"
            ),
        })

    manifest_path = os.path.join(out_dir, "compiler_gaps_manifest.json")
    manifest = {
        "schema_version": "ako-compiler-gap-package-v1",
        "model_name": model_name,
        "specs": emitted,
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Package detected compiler gaps into unticked feature-flow spec.md drafts")
    ap.add_argument("--mac-waterfall", required=True, help="Path to mac_waterfall_<label>.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for .harness/changes/<date>-<slug>/spec.md")
    ap.add_argument("--model-name", default="model")
    ap.add_argument("--deep-explore-summary", default=None, help="Optional deep_explore_summary.json to include Stage 3.5 Post-Fold compiler gaps")
    args = ap.parse_args(argv)

    with open(args.mac_waterfall, encoding="utf-8") as fh:
        wf = json.load(fh)
    deep_sum = None
    if args.deep_explore_summary and os.path.isfile(args.deep_explore_summary):
        with open(args.deep_explore_summary, encoding="utf-8") as dfh:
            deep_sum = json.load(dfh)
    res = package_compiler_gaps(
        mac_waterfall=wf,
        out_dir=args.out_dir,
        model_name=args.model_name,
        deep_explore_summary=deep_sum,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
