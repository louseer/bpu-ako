#!/usr/bin/env python3
"""Unit tests for J6H (nash-h / b30h / B30PA 3-core) support in bpu-qat-bc-hpc-opt.

Verifies J6H 3-core B30PA thresholds (8 MiB L1M/core, 24 MiB whole-chip L2M, 3-core UCP
layout (12.0, 0.0, 12.0)), flat `b30h/` cache detection, L2M non-blocking guard, board
remote workdir resolution, and `scan_and_slice_bc.py analyze-l1m --chip j6h` CLI wiring.
"""
from __future__ import annotations

import os
import sys
from unittest import mock

import pytest

HPC_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if HPC_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, HPC_SCRIPTS_DIR)

import apply_full_recipe as afr  # noqa: E402
import scan_and_slice_bc as ssb  # noqa: E402
from fast_hpc_search import resolve_board_remote_workdir  # noqa: E402
from l1m_occupancy_analyzer import (  # noqa: E402
    DEFAULT_J6H_UCP_BOOT_L2M_LAYOUT_MB,
    audit_deployment_l2m_quota,
    resolve_l1m_l2m_thresholds,
)


@pytest.mark.parametrize(
    "chip_alias",
    ["j6h", "J6H", "nash-h", "nash_h", "b30h", "B30H", "BPU_MARCH_BPU30H"],
)
def test_resolve_thresholds_j6h_aliases(chip_alias: str) -> None:
    th = resolve_l1m_l2m_thresholds(chip=chip_alias)
    assert th["chip_key"] == "j6h"
    assert th["num_cores"] == 3
    assert th["l1m_cap_mb"] == 8.0
    assert th["compiler_limit_mb"] == 7.2
    assert th["low_watermark_mb"] == 5.5
    assert th["target_l1m_mb"] == 6.8
    assert th["whole_chip_l2m_mb"] == 24.0
    assert th["default_deploy_l2m_mb"] == 12.0
    assert th["ucp_boot_layout_mb"] == (12.0, 0.0, 12.0)
    assert DEFAULT_J6H_UCP_BOOT_L2M_LAYOUT_MB == (12.0, 0.0, 12.0)


def test_resolve_thresholds_j6h_from_occ_summary() -> None:
    th = resolve_l1m_l2m_thresholds(occ_summary={"march": "nash-h", "l1m_cap_mb": 8.0})
    assert th["chip_key"] == "j6h"
    assert th["num_cores"] == 3
    assert th["ucp_boot_layout_mb"] == (12.0, 0.0, 12.0)


def test_j6h_l2m_guard_allows_explicit_l2m_and_audit() -> None:
    l2m_mb, allow_none = afr._resolve_j6m_l2m_guard("nash-h", 12.0, None, False)
    assert allow_none is False
    assert l2m_mb == 12.0

    l2m_none, allow_none_true = afr._resolve_j6m_l2m_guard("b30h", None, None, True)
    assert allow_none_true is True
    assert l2m_none is None

    audit = audit_deployment_l2m_quota(
        configured_l2m_mb=12.0,
        target_deploy_l2m_mb=12.0,
        chip="nash-h",
    )
    assert audit["chip_total_l2m_mb"] == 24.0
    assert audit["ucp_boot_layout_mb"] == [12.0, 0.0, 12.0]
    assert audit["compliant"] is True
    assert audit["status"] == "MATCHED_DEPLOY_QUOTA"


def test_apply_full_recipe_flat_cache_includes_b30h() -> None:
    src = open(os.path.join(HPC_SCRIPTS_DIR, "apply_full_recipe.py"), encoding="utf-8").read()
    assert '"b30h"' in src


@pytest.mark.parametrize("board_ip", ["10.103.43.130", "10.64.32.133", "10.103.43.129"])
def test_j6h_board_remote_workdir_routes_to_map(board_ip: str) -> None:
    wd = resolve_board_remote_workdir(f"root@{board_ip}", "j6h_test", pid=4242)
    assert wd == "/map/oe-skill-test/oe_hpc_j6h_test_4242"


def test_scan_and_slice_analyze_l1m_passes_chip_and_optional_thresholds() -> None:
    parser = ssb.build_parser()
    args = parser.parse_args(["analyze-l1m", "--bc", "/tmp/fake.bc", "--chip", "nash-h"])
    assert args.chip == "nash-h"
    assert args.low_watermark_mb is None
    assert args.target_l1m_mb is None

    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {"summary": {}, "prescriptions": [], "l2m_audit": {}}

    with mock.patch("l1m_occupancy_analyzer.run_tri_source_l1m_analysis", side_effect=_fake_run), \
         mock.patch("l1m_occupancy_analyzer.print_analysis_report"):
        ssb.cmd_analyze_l1m(args)

    assert captured["chip"] == "nash-h"
    assert captured["low_watermark_mb"] is None
    assert captured["target_l1m_mb"] is None
