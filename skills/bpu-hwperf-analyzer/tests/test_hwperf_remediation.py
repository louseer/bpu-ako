#!/usr/bin/env python3
"""Regression tests for Track 4 remediation in `bpu-hwperf-analyzer` & `sync_skills.sh`.

Covers:
  - HWPERF-01: `board_lock.py` fail-closed remote lease unless `allow_local_only=True`,
               corrupt `queue_state_v1.json` backup, `ssh_user` validation, `resolve_remote_root` safety.
  - HWPERF-02: `build_unified_html.py` escaping `</script>`/`<!--`/`<script` + single-pass
               placeholder replacement; `unified_template.py` `escHtml()` across dynamic fields
               (incl. `<triton_inline>` VPU kernel names).
  - HWPERF-03: `board_pool.py` `shlex.quote(workdir)` in `_render_probe_cmd`, `chip_specs.py`
               custom `env_path` isolation & shell-quoted `--shell-exports`, `board_bench.sh` input guards.
  - HWPERF-04: `board_pool.py` `_lease_mutex` locking on local lease write/release + `board_bench.sh`
               `board_lock.py run --remote-lease` & failure log retrieval.
  - HWPERF-05: `board_lock.BOARD_SAFE_REMOTE_ROOT` derived from `chip_specs.DEFAULT_BOARDS`.
  - HWPERF-06: `scan_2ms_windows.py` real `hbdk4-perf` schema (`inst_type`, `start_time (us)`,
               `working_time (us)`, `summary.performance["latency (us)"]`) + chip-aware J6M 24.576 TOPS/GHz.
  - HWPERF-07: `mac_efficiency_waterfall.py` spill ratio denominator includes `l2m_ld_mb`/`l2m_st_mb`,
               multi-core L2 fallback preserves `ops_core[1:]` and flags `core0_only=True`.
  - HWPERF-08: `sync_skills.sh` atomic staging + junk exclusions + 4-skill test coverage.
  - HWPERF-09: `exact_concurrency_apportion` O(N log N) sweep-line conservation & performance on 20k intervals;
               `unified_template.py` rAF throttling & O(log N) binary search tooltip helpers.
  - HWPERF-10: `extract_mem_occupancy.py` / `l2m_whatif_simulator.py` zero byte loss on sub-50ns straddling
               transfers & non-Heap L2m separation; `acu_disas_engine.py` backward jitter & non-negative interval guard.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

SKILL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(SKILL_DIR, "scripts")
HTML_DIR = os.path.join(SKILL_DIR, "html")
REPO_ROOT = os.path.abspath(os.path.join(SKILL_DIR, "..", ".."))
for p in (SCRIPTS_DIR, HTML_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestHwperfRemediation(unittest.TestCase):
    def test_hwperf01_hwperf05_board_lock_fail_closed_corrupt_backup_and_safe_roots(self) -> None:
        import board_lock as bl
        import chip_specs as cs

        # HWPERF-05: BOARD_SAFE_REMOTE_ROOT stays consistent with chip_specs.DEFAULT_BOARDS
        for ip, info in cs.DEFAULT_BOARDS.items():
            if info.get("workdir"):
                self.assertEqual(bl.BOARD_SAFE_REMOTE_ROOT.get(ip), info["workdir"])

        # Never allow /map on protected boards (.237, .101, .61.25, .122.120)
        for protected_ip in ("10.64.32.237", "10.68.6.101", "10.64.61.25", "10.103.122.120"):
            resolved = bl.resolve_remote_root(protected_ip, "/map/unsafe_dir")
            self.assertFalse(resolved.startswith("/map"), f"{protected_ip} allowed /map: {resolved}")

        # Corrupt queue_state_v1.json is backed up to .corrupt.* instead of silently discarded
        with tempfile.TemporaryDirectory() as td:
            st_p = os.path.join(td, "queue_state_v1.json")
            with open(st_p, "w", encoding="utf-8") as fh:
                fh.write("{corrupt json!!!")
            with bl._locked_state(td) as state:
                self.assertIsInstance(state, dict)
            backups = [fn for fn in os.listdir(td) if ".corrupt." in fn]
            self.assertEqual(len(backups), 1)

        # Invalid ssh_user rejected before invoking ssh
        with self.assertRaises(ValueError):
            bl.RemoteBoardFlock("10.64.32.229", ssh_user="root;id")

        # acquire_board(also_remote_lease=True) fails closed unless allow_local_only=True
        with tempfile.TemporaryDirectory() as td:
            orig_cls = bl.RemoteBoardFlock

            class _FailingRemote:
                def __init__(self, *a, **kw):
                    self.last_error = "mock ssh unreachable"

                def acquire(self, *a, **kw):
                    return False

                def release(self):
                    pass

            bl.RemoteBoardFlock = _FailingRemote
            try:
                with self.assertRaises(RuntimeError):
                    with bl.acquire_board(
                        "10.64.32.229",
                        campaign="t1",
                        queue_dir=td,
                        also_remote_lease=True,
                        allow_local_only=False,
                    ):
                        pass
                # With allow_local_only=True it degrades explicitly
                with bl.acquire_board(
                    "10.64.32.229",
                    campaign="t2",
                    queue_dir=td,
                    also_remote_lease=True,
                    allow_local_only=True,
                ) as lease:
                    self.assertIsNotNone(lease)
            finally:
                bl.RemoteBoardFlock = orig_cls

    def test_hwperf02_unified_html_xss_and_triton_inline_escaping(self) -> None:
        import build_unified_html as buh
        import unified_template as ut

        # Template defines escHtml and applies it to kName (<triton_inline>), r.seg, vr.display
        self.assertIn("function escHtml(", ut.HTML_TEMPLATE)
        self.assertIn("${escHtml(kName)}", ut.HTML_TEMPLATE)
        self.assertIn("${escHtml(r.seg)}", ut.HTML_TEMPLATE)
        self.assertIn("${escHtml(vr.display)}", ut.HTML_TEMPLATE)

        # Single-pass placeholder substitution + script/comment escaping in build_unified_html
        minimal_entry = {
            "key": "v0",
            "display": "</script><!--<script>alert(1)</script>",
            "l1": {
                "chip_spec": {
                    "chip_key": "j6p", "name": "J6P", "freq_hz": 1_500_000_000, "freq_ghz": 1.5,
                    "whole_chip_l2m_mb": 24.0, "ddr_peak_gbps": 204.0,
                },
                "n_cores": 1,
                "latency_us": 1000.0,
                "latency_ms": 1.0,
                "noise_us": 1.0,
                "t_start": 0.0,
                "t_end": 1000.0,
                "ddr_load_bytes": [5 * 1048576],
                "ddr_store_bytes": [5 * 1048576],
                "defined_bytes_wholechip": 5 * 1048576,
                "units": ["TAE"],
                "seg_order": ["<triton_inline>"],
                "segments": [],
                "events": [],
                "tile_windows": [],
                "tile_anchor_unit": "TAE",
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_p = os.path.join(td, "report.html")
            buh.generate_all_in_one_html(
                variants=[minimal_entry],
                out_path=out_p,
                title="Evil __REPORT_JSON__ <script>alert(2)</script>",
            )
            with open(out_p, encoding="utf-8") as fh:
                html_txt = fh.read()
            # Title must NOT contain expanded JSON payload or raw <script>
            title_chunk = html_txt.split("<title>", 1)[1].split("</title>", 1)[0]
            self.assertIn("__REPORT_JSON__", title_chunk)
            self.assertNotIn("<script>", title_chunk)
            self.assertNotIn("</script><!--<script>alert(1)</script>", html_txt)

    def test_hwperf03_hwperf04_pool_specs_and_board_bench_hardening(self) -> None:
        import board_pool as bp
        import chip_specs as cs

        # board_pool._render_probe_cmd safely quotes paths with spaces & shell metacharacters
        cmd = bp._render_probe_cmd("/tmp/dir with space;id")
        self.assertIn("'/tmp/dir with space;id'", cmd)
        self.assertNotIn('wd="/tmp/dir', cmd)

        # chip_specs custom env_path loads custom board without leaking sibling workspace files
        with tempfile.TemporaryDirectory() as td:
            custom_env = os.path.join(td, "custom.env")
            with open(custom_env, "w", encoding="utf-8") as fh:
                fh.write("BOARD_CUSTOM_IP=10.99.88.77\n")
            res = cs.parse_env_board_file(custom_env)
            self.assertEqual(set(res.keys()), set(cs.DEFAULT_BOARDS.keys()))
            with open(os.path.join(SCRIPTS_DIR, "chip_specs.py"), encoding="utf-8") as fh:
                src_cs = fh.read()
            self.assertIn("shlex.quote", src_cs)
            self.assertIn("_validate_shell_safe_field", src_cs)

        # board_pool local lease mutex write + release roundtrip
        with tempfile.TemporaryDirectory() as td:
            bp.write_local_lease("10.64.32.229", ttl_s=60, holder="holder_test", token="tok1", lease_dir=td)
            lp = bp._local_lease_path("10.64.32.229", lease_dir=td)
            self.assertTrue(os.path.isfile(lp))
            with open(lp, encoding="utf-8") as fh:
                doc = json.load(fh)
            self.assertEqual(doc["holder"], "holder_test")
            self.assertTrue(bp.release_local_lease("10.64.32.229", token="tok1", lease_dir=td))
            self.assertFalse(os.path.exists(lp))

        # board_bench.sh rejects invalid IPv4 cleanly before SSH
        bench_sh = os.path.join(SCRIPTS_DIR, "board_bench.sh")
        p = subprocess.run(
            ["bash", bench_sh, "--board", "10.0.0.1;id", "--hbm", "/tmp/x.hbm", "--out-dir", "/tmp/o"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(p.returncode, 0)
        with open(bench_sh, encoding="utf-8") as fh:
            bench_src = fh.read()
        self.assertIn("board_lock.py", bench_src)
        self.assertIn("--remote-lease", bench_src)
        self.assertIn("dmesg_", bench_src)

    def test_hwperf06_scan_2ms_windows_real_hbdk4_perf_schema_and_j6m_peak(self) -> None:
        import scan_2ms_windows as s2w

        real_decoded = {
            "summary": {
                "model info": {"BPU march": "nash-m"},
                "performance": {"latency (us)": 4000.0},
            },
            "details": [[
                {"inst_type": "TAE", "start_time (us)": 0.0, "working_time (us)": 1800.0, "ops": 3.0e10, "module_name": "Mod=backbone.stage0"},
                {"inst_type": "VPU", "start_time (us)": 2000.0, "working_time (us)": 1500.0, "ops": 0.0, "module_name": "Mod=head.blocks.0.attn"},
                {"inst_type": "VAE", "start_time (us)": 2100.0, "working_time (us)": 1400.0, "ops": 0.0, "module_name": "Mod=head.blocks.1.attn"},
            ]],
        }
        rep = s2w.scan_timeline_windows(decoded_doc=real_decoded, window_us=2000.0, freq_ghz=1.5)
        self.assertEqual(rep["timeline_source"], "decoded_details")
        self.assertEqual(rep["chip_key"], "j6m")
        self.assertAlmostEqual(rep["int8_tops_per_ghz"], 24.576, places=3)
        self.assertAlmostEqual(rep["peak_tops"], 1.5 * 24.576, places=3)
        self.assertGreaterEqual(rep["flagged_window_count"], 1)
        self.assertIn("head.blocks", rep["allow_mod_prefixes"])

    def test_hwperf07_hwperf09_waterfall_spill_denom_multicore_and_sweep_perf(self) -> None:
        import mac_efficiency_waterfall as mew
        import unified_template as ut

        # HWPERF-07: spill ratio denominator includes L2M traffic
        r_ld, r_st, _ = mew._extract_spill_ratios(
            {
                "summary": {
                    "ddr_ld_total_mb": 50.0,
                    "l2m_ld_mb": 50.0,
                    "ddr_ld_act_mb": 25.0,
                    "ddr_st_total_mb": 20.0,
                    "l2m_st_mb": 80.0,
                    "ddr_st_act_mb": 10.0,
                }
            }
        )
        self.assertAlmostEqual(r_ld, 0.25, places=6)
        self.assertAlmostEqual(r_st, 0.10, places=6)

        # HWPERF-07: multi-core L2 fallback preserves asymmetric ops_core[1:] & sets core0_only=True
        l1 = {
            "chip_spec": {"chip_key": "j6p", "freq_hz": 1_500_000_000},
            "n_cores": 2,
            "latency_us": 1000.0,
            "units": [],
            "segments": [
                {
                    "seg": "stage0",
                    "tae_dtype": "int8",
                    "ops_core": [10e9, 30e9],
                    "ops_wholechip": 40e9,
                }
            ],
            "events": [],
        }
        l2 = {
            "units": ["TAE", "LOAD"],
            "summary": {"latency_us": 1000.0},
            "segments": [],
            "events": [[0, 0, 0.0, 800.0, 8], [1, 0, 800.0, 1000.0, 8]],
        }
        wf = mew.analyze_mac_waterfall(l1, l2)
        self.assertTrue(wf["whole_chip"]["core0_only"])
        self.assertIsNotNone(wf["whole_chip"]["multicore_skew_caveat"])
        # Mean of [10G, 30G] = 20G per core -> ideal_mac_us == 20e9 / (32.768 * 1.5 * 1e6)
        self.assertAlmostEqual(wf["whole_chip"]["ideal_mac_us"], 20e9 / (32.768 * 1.5 * 1e6), places=2)

        # HWPERF-09: O(N log N) sweep-line exact conservation & sub-500ms runtime on 20k intervals
        idle = [(float(i * 10), float(i * 10 + 6)) for i in range(10000)]
        u1 = [(float(i * 10), float(i * 10 + 4)) for i in range(10000)]
        u2 = [(float(i * 10 + 2), float(i * 10 + 5)) for i in range(10000)]
        t0 = time.perf_counter()
        shares, bubble = mew.exact_concurrency_apportion(idle, {"LOAD": u1, "VAE": u2})
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertAlmostEqual(shares["LOAD"] + shares["VAE"] + bubble, 60000.0, places=3)
        self.assertAlmostEqual(shares["LOAD"], 30000.0, places=3)
        self.assertAlmostEqual(shares["VAE"], 20000.0, places=3)
        self.assertAlmostEqual(bubble, 10000.0, places=3)

        # HWPERF-09: unified_template has rAF throttling + binary search helpers
        for sym in ("scheduleCanvasRedraw", "scheduleHoverTooltip", "findEventAt", "findLaneEventAt"):
            self.assertIn(sym, ut.HTML_TEMPLATE)

    def test_hwperf08_sync_skills_atomic_and_four_skills(self) -> None:
        with open(os.path.join(REPO_ROOT, "scripts", "sync_skills.sh"), encoding="utf-8") as fh:
            sync_sh = fh.read()
        self.assertIn("atomic_copy_dir", sync_sh)
        self.assertIn("bpu-qat-bc-hpc-opt", sync_sh)
        self.assertIn("__pycache__", sync_sh)

    def test_hwperf10_sub50ns_byte_conservation_and_acu_jitter_guard(self) -> None:
        import acu_disas_engine as ade
        import l2m_whatif_simulator as l2w
        import numpy as np

        # Sub-50ns straddling transfer [9.995, 10.005] (dur=0.01us < 0.05us) loses 0 bytes!
        arr = np.zeros(4, dtype=np.float64)
        l2w._add_interval_bytes(arr, 9.995, 10.005, 1000.0, bin_us=10, n_bins=4)
        self.assertAlmostEqual(float(arr.sum()), 1000.0, places=6)
        self.assertAlmostEqual(float(arr[0]), 500.0, places=6)
        self.assertAlmostEqual(float(arr[1]), 500.0, places=6)

        # Verify extract_mem_occupancy separates non_heap_l2m_bytes from heap_events_by_reg
        with open(os.path.join(SCRIPTS_DIR, "extract_mem_occupancy.py"), encoding="utf-8") as fh:
            src_occ = fh.read()
        self.assertIn("non_heap_l2m_bytes", src_occ)
        self.assertNotIn('if cat == "Heap" or loc == "L2m":', src_occ)

        # ACU disas engine: 100k-tick backward jitter does NOT trigger +2^24 epoch jump and never emits end < start
        with tempfile.TemporaryDirectory() as td:
            log_p = os.path.join(td, "jitter.core_0.log")
            t0 = 500_000
            with open(log_p, "w", encoding="utf-8") as fh:
                fh.write(f"ReportJobId1 {t0}\n")
                fh.write(f"Load0Start {t0 + 200_000}\n")
                # 100,000-tick backward async writeback jitter on End -> must stay same epoch & clamp end >= start
                fh.write(f"Load0End {t0 + 100_000}\n")
                fh.write(f"Tae0Start {t0 + 250_000}\n")
                fh.write(f"Tae0End {t0 + 1_700_000}\n")
            hw_ivs, max_us, tpu = ade.parse_hwperf_log_calibrated(log_p, target_latency_us=1000.0)
            # First timed event is Load0Start at t0+200k; last is Tae0End at t0+1.7M -> span=1.5M ticks / 1000us = 1500 ticks/us
            self.assertAlmostEqual(tpu, 1500.0, places=1)
            self.assertAlmostEqual(max_us, 1000.0, places=2)
            s_l, e_l = hw_ivs["Load0"][0]
            self.assertGreaterEqual(e_l, s_l)


if __name__ == "__main__":
    unittest.main()
