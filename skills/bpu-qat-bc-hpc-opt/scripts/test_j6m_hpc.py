#!/usr/bin/env python3
"""Unit tests for J6M (nash-m / b30g2 / B30GA) support in bpu-qat-bc-hpc-opt & bpu-qat-bc-equiv-opt.

Verifies zero regression on J6P (8 MiB L1M, 24 MiB L2M) and S6P (8 MiB L1M, 12 MiB L2M) defaults.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import pytest

HPC_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
EQUIV_SCRIPTS_DIR = os.path.normpath(
    os.path.join(HPC_SCRIPTS_DIR, "..", "..", "bpu-qat-bc-equiv-opt", "scripts")
)
for _d in (HPC_SCRIPTS_DIR, EQUIV_SCRIPTS_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def _import_choose_adaptive_hpc_memory():
    """Import `qat_bc_graph_passes.choose_adaptive_hpc_memory`, stubbing `hbdk4` if absent on Mac."""
    if importlib.util.find_spec("hbdk4") is not None:
        from qat_bc_graph_passes import choose_adaptive_hpc_memory

        return choose_adaptive_hpc_memory

    stub_names = (
        "hbdk4",
        "hbdk4.compiler",
        "hbdk4.compiler._mlir_libs",
        "hbdk4.compiler._mlir_libs._mlir",
        "hbdk4.compiler._mlir_libs._mlir.ir",
        "hbdk4.compiler.ops",
    )
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for name in stub_names:
            sys.modules[name] = types.ModuleType(name)
        ir_mod = sys.modules["hbdk4.compiler._mlir_libs._mlir.ir"]
        for attr in (
            "ArrayAttr",
            "F32Type",
            "InsertionPoint",
            "IntegerAttr",
            "IntegerType",
            "Operation",
            "RankedTensorType",
            "StringAttr",
            "Value",
        ):
            setattr(ir_mod, attr, object)
        sys.modules["hbdk4.compiler.ops"].hbir = None  # type: ignore[attr-defined]
        from qat_bc_graph_passes import choose_adaptive_hpc_memory

        return choose_adaptive_hpc_memory
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


from apply_full_recipe import _resolve_j6m_l2m_guard  # noqa: E402
from fast_hpc_search import resolve_board_remote_workdir  # noqa: E402
from l1m_occupancy_analyzer import (  # noqa: E402
    CHIP_TOTAL_L2M_MB,
    DEFAULT_DEPLOY_L2M_MB,
    DEFAULT_LOW_WATERMARK_MB,
    DEFAULT_TARGET_L1M_MB,
    SINGLE_CORE_L1M_CAP_MB,
    audit_deployment_l2m_quota,
    classify_spill_and_prescribe,
    compute_no_halo_closed_loop_tiling,
    parse_occupancy_payload,
    resolve_l1m_l2m_thresholds,
)

choose_adaptive_hpc_memory = _import_choose_adaptive_hpc_memory()


def test_module_level_j6p_defaults_unchanged() -> None:
    assert SINGLE_CORE_L1M_CAP_MB == 8.0
    assert DEFAULT_LOW_WATERMARK_MB == 5.5
    assert DEFAULT_TARGET_L1M_MB == 6.8
    assert CHIP_TOTAL_L2M_MB == 24.0
    assert DEFAULT_DEPLOY_L2M_MB == 12.0


@pytest.mark.parametrize("chip_alias", ["j6m", "nash-m", "nash_m", "b30g2", "b30ga", "B30GA"])
def test_resolve_thresholds_j6m_by_chip(chip_alias: str) -> None:
    th = resolve_l1m_l2m_thresholds(chip=chip_alias)
    assert th["chip_key"] == "j6m"
    assert th["l1m_cap_mb"] == 6.0
    assert th["compiler_limit_mb"] == 5.40
    assert th["low_watermark_mb"] == 4.1
    assert th["target_l1m_mb"] == 5.1
    assert th["whole_chip_l2m_mb"] == 0.0
    assert th["default_deploy_l2m_mb"] == 0.0


def test_resolve_thresholds_j6m_by_occ_summary_l1m_cap() -> None:
    th = resolve_l1m_l2m_thresholds(occ_summary={"l1m_cap_mb": 6.0})
    assert th["chip_key"] == "j6m"
    assert th["target_l1m_mb"] == 5.1
    assert th["whole_chip_l2m_mb"] == 0.0


def test_resolve_thresholds_j6p_and_s6p() -> None:
    j6p = resolve_l1m_l2m_thresholds()
    assert j6p["chip_key"] == "j6p"
    assert j6p["l1m_cap_mb"] == 8.0
    assert j6p["compiler_limit_mb"] == 7.2
    assert j6p["low_watermark_mb"] == 5.5
    assert j6p["target_l1m_mb"] == 6.8
    assert j6p["whole_chip_l2m_mb"] == 24.0
    assert j6p["default_deploy_l2m_mb"] == 12.0

    s6p = resolve_l1m_l2m_thresholds(chip="s6p")
    assert s6p["chip_key"] == "s6p"
    assert s6p["l1m_cap_mb"] == 8.0
    assert s6p["compiler_limit_mb"] == 7.2
    assert s6p["low_watermark_mb"] == 5.5
    assert s6p["target_l1m_mb"] == 6.8
    assert s6p["whole_chip_l2m_mb"] == 12.0
    assert s6p["default_deploy_l2m_mb"] == 12.0


def test_closed_loop_tiling_j6m_vs_j6p() -> None:
    # With n_cur=10, l1m_max=2.55:
    #   J6M target=5.1 -> ceil(10 * 2.55 / 5.1) = 5
    #   J6P target=6.8 -> ceil(10 * 2.55 / 6.8) = 4
    n_j6m, st_j6m = compute_no_halo_closed_loop_tiling(10, 2.55, False, chip="j6m")
    n_j6p, st_j6p = compute_no_halo_closed_loop_tiling(10, 2.55, False)
    assert n_j6m == 5 and st_j6m == "OK_NO_HALO_SCALED"
    assert n_j6p == 4 and st_j6p == "OK_NO_HALO_SCALED"

    # Spatial halo still blocked on J6M
    n_blk, st_blk = compute_no_halo_closed_loop_tiling(10, 2.55, True, chip="j6m")
    assert n_blk is None and st_blk == "BLOCKED_SPATIAL_HALO_CONV"


def test_classify_long_skip_ddr_no_l2m_on_j6m() -> None:
    presc_j6m = classify_spill_and_prescribe(
        "m.enc", 3.2, 5.0, False, True, 120, whole_chip_l2m_mb=0.0, chip="j6m"
    )
    assert presc_j6m["category"] == "LONG_SKIP_DDR_NO_L2M"
    assert presc_j6m["low_watermark"] is True
    assert "no physical L2M" in presc_j6m["action"]
    assert "L2M fallback" not in presc_j6m["action"] or "never suggest L2M fallback" in presc_j6m["action"]
    assert presc_j6m["recipe_hint"]["has_l2m"] is False
    assert presc_j6m["recipe_hint"]["locked_deploy_l2m_mb"] == 0.0

    # J6P keeps LONG_SKIP_TO_L2M
    presc_j6p = classify_spill_and_prescribe("m.enc", 4.2, 5.0, False, True, 120)
    assert presc_j6p["category"] == "LONG_SKIP_TO_L2M"
    assert presc_j6p["recipe_hint"]["locked_deploy_l2m_mb"] == 12.0


def test_audit_deployment_l2m_quota_j6m() -> None:
    ok = audit_deployment_l2m_quota(0.0, chip="j6m")
    assert ok["compliant"] is True
    assert ok["status"] == "MATCHED_DEPLOY_QUOTA"
    assert ok["chip_total_l2m_mb"] == 0.0
    assert "no L2M" in ok["memory_hierarchy"]

    bad_pos = audit_deployment_l2m_quota(4.0, chip="j6m")
    assert bad_pos["compliant"] is False
    assert bad_pos["status"] == "OVER_DEPLOY_QUOTA"

    bad_none = audit_deployment_l2m_quota(None, chip="j6m")
    assert bad_none["compliant"] is False
    assert bad_none["status"] == "MISMATCH_NO_L2M_HARDWARE"


def test_choose_adaptive_hpc_memory_j6m_and_j6p() -> None:
    assert choose_adaptive_hpc_memory(None, march="nash-m") == "L1M"
    assert choose_adaptive_hpc_memory(None, march="b30g2") == "L1M"
    assert choose_adaptive_hpc_memory(12 * 1024 * 1024, march="nash-m") == "L1M"
    assert choose_adaptive_hpc_memory(None, whole_chip_l2m_mb=0.0) == "L1M"
    # Backward compatibility for J6P/S6P
    assert choose_adaptive_hpc_memory(None) == "L2M"
    assert choose_adaptive_hpc_memory(12 * 1024 * 1024) == "L2M"
    assert choose_adaptive_hpc_memory(0) == "L1M"
    assert choose_adaptive_hpc_memory(None, march="nash-p") == "L2M"
    assert choose_adaptive_hpc_memory(None, march="nash-starry-p") == "L2M"


def test_apply_full_recipe_j6m_l2m_guard_and_cache_subdirs() -> None:
    # J6M forces 0.0 when --ref-hbm is omitted and overrides max_l2m_size_none
    mb, none_flag = _resolve_j6m_l2m_guard("nash-m", None, None, max_l2m_size_none=True)
    assert mb == 0.0 and none_flag is False

    mb_g2, _ = _resolve_j6m_l2m_guard("b30g2", None, None, max_l2m_size_none=False)
    assert mb_g2 == 0.0

    with pytest.raises(ValueError, match="no physical L2M"):
        _resolve_j6m_l2m_guard("nash-m", 4.0, None, max_l2m_size_none=False)

    # J6P untouched
    mb_j6p, none_j6p = _resolve_j6m_l2m_guard("nash-p", None, None, max_l2m_size_none=True)
    assert mb_j6p is None and none_j6p is True

    # Confirm b30g2 and b30gua are included in flat cache subdir detection
    src = Path(HPC_SCRIPTS_DIR, "apply_full_recipe.py").read_text(encoding="utf-8")
    assert '"b30g2"' in src and '"b30gua"' in src


def test_fast_hpc_search_board_workdir_resolution() -> None:
    j6m_dir = resolve_board_remote_workdir("root@10.64.32.91", "smoke", pid=1234)
    assert j6m_dir == "/map/oe-skill-test/oe_hpc_smoke_1234"

    j6p_101_dir = resolve_board_remote_workdir("root@10.68.6.101", "smoke", pid=1234)
    assert j6p_101_dir == "/userdata/oe-skill-test/oe_hpc_smoke_1234"

    fallback_dir = resolve_board_remote_workdir("root@192.0.2.250", "smoke", pid=1234)
    assert fallback_dir == "/tmp/oe_hpc_smoke_1234"


def test_parse_occupancy_payload_autodetects_j6m() -> None:
    payload = {
        "bin_us": 50.0,
        "summary": {
            "label": "j6m_test",
            "latency_us": 1000.0,
            "l1m_cap_mb": 6.0,
            "l1m_avg_mb": 3.5,
            "l1m_p95_mb": 5.0,
            "l1m_peak_mb": 5.3,
            "l2m_cap_mb": 0.0,
            "l2m_peak_mb": 0.0,
        },
        "curves": {
            "l1m_max": [3.5, 4.5],
            "ddr_st_act": [10.0, 10.0],
            "l2m_max": [0.0, 0.0],
            "l2m_ld": [0.0, 0.0],
            "l2m_st": [0.0, 0.0],
        },
        "segments": [],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf)
        path = tf.name
    try:
        parsed = parse_occupancy_payload(path)
        assert parsed["chip_key"] == "j6m"
        assert parsed["l1m_cap_mb"] == 6.0
        assert parsed["low_watermark_threshold_mb"] == 4.1
        assert parsed["low_watermark_bins"] == 1
        assert parsed["l2m_quota_audit"]["compliant"] is True
        assert parsed["l2m_quota_audit"]["chip_total_l2m_mb"] == 0.0
    finally:
        os.unlink(path)


def test_equiv_opt_mac_topology_and_e1_warnings() -> None:
    from equiv_passes_fusion import get_march_fusion_warnings
    from equiv_passes_mac_shaping import resolve_b30_mac_topology

    topo_j6m = resolve_b30_mac_topology("nash-m")
    assert topo_j6m["chip_key"] == "j6m"
    assert topo_j6m["tae_engines_per_core"] == 3
    assert topo_j6m["vpu_ees_per_instance"] == 1
    assert topo_j6m["has_fp24_vae"] is False
    assert topo_j6m["l1m_per_core_mb"] == 6.0
    assert topo_j6m["whole_chip_l2m_mb"] == 0.0

    topo_j6p = resolve_b30_mac_topology("nash-p")
    assert topo_j6p["tae_engines_per_core"] == 4
    assert topo_j6p["has_fp24_vae"] is True

    warns_j6m = get_march_fusion_warnings("b30ga", enable_rmsnorm=True, enable_mixed_out_fq=True)
    assert len(warns_j6m) == 2
    assert any("FP24/FP16-VAE" in w for w in warns_j6m)
    assert get_march_fusion_warnings("nash-p", enable_rmsnorm=True, enable_mixed_out_fq=True) == []
