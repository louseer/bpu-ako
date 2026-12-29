#!/usr/bin/env python3
"""Unit and integration tests for the unified bpu-hwperf-analyzer skill."""
import json
import os
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
HTML_DIR = os.path.join(SKILL_ROOT, "html")
for _p in (SCRIPTS_DIR, HTML_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class TestChipSpecsAndDynamicFrequency(unittest.TestCase):
    def test_j6p_and_s6p_baseline_specs(self):
        import chip_specs

        j6p = chip_specs.resolve_chip_spec("j6p")
        s6p = chip_specs.resolve_chip_spec("s6p")

        self.assertEqual(j6p["chip_key"], "j6p")
        self.assertEqual(j6p["march_perf"], "nash-p")
        self.assertAlmostEqual(j6p["whole_chip_l2m_mb"], 24.0)
        self.assertAlmostEqual(j6p["ddr_peak_gbps"], 204.0)
        self.assertAlmostEqual(j6p["freq_ghz"], 1.5)
        self.assertAlmostEqual(j6p["tae_denom"]["int8"]["cost_model_peak"], 49.2, places=1)
        self.assertAlmostEqual(j6p["tae_denom"]["int8"]["measured_limit"], 47.4, places=1)

        self.assertEqual(s6p["chip_key"], "s6p")
        self.assertEqual(s6p["march_perf"], "nash-starry-p")
        self.assertAlmostEqual(s6p["whole_chip_l2m_mb"], 12.0)
        self.assertAlmostEqual(s6p["ddr_peak_gbps"], 273.0)
        self.assertAlmostEqual(s6p["freq_ghz"], 1.8)
        self.assertAlmostEqual(s6p["tae_denom"]["int8"]["cost_model_peak"], 59.0, places=1)
        self.assertAlmostEqual(s6p["tae_denom"]["int8"]["measured_limit"], 56.9, places=1)
        self.assertEqual(s6p["default_l2m_quotas_mb"], [2.0, 4.0, 6.0, 8.0, 12.0])

    def test_j6m_baseline_spec(self):
        import chip_specs

        j6m = chip_specs.resolve_chip_spec("j6m")
        self.assertEqual(j6m["chip_key"], "j6m")
        self.assertEqual(j6m["march_perf"], "nash-m")
        self.assertEqual(j6m["march_compile"], "nash_m")
        self.assertEqual(j6m["bpu_arch"], "B30GA")
        self.assertEqual(j6m["internal_march"], "b30g2")
        self.assertEqual(j6m["num_cores"], 1)
        self.assertAlmostEqual(j6m["l1m_per_core_mb"], 6.0)
        self.assertEqual(j6m["l1m_banks"], 12)
        self.assertEqual(j6m["l1m_bank_depth"], 4096)
        self.assertAlmostEqual(j6m["whole_chip_l2m_mb"], 0.0)
        self.assertEqual(j6m["default_l2m_quotas_mb"], [0.0])
        self.assertAlmostEqual(j6m["ddr_peak_gbps"], 76.8)
        self.assertAlmostEqual(j6m["ddr_qos_per_core_gbps"], 40.0)
        self.assertAlmostEqual(j6m["cmn_bus_peak_gbps"], 52.8)
        self.assertAlmostEqual(j6m["freq_ghz"], 1.5)
        self.assertEqual(j6m["tae_engines_per_core"], 3)
        self.assertEqual(j6m["vae_engines_per_core"], 3)
        self.assertEqual(j6m["aae_engines_per_core"], 3)
        self.assertEqual(j6m["trans_engines_per_core"], 3)
        self.assertEqual(j6m["load_engines_per_core"], 2)
        self.assertEqual(j6m["store_engines_per_core"], 2)
        self.assertEqual(j6m["vpu_sfu_per_vpu"], 4)
        self.assertEqual(j6m["tae_postprocess_mode"], "int32")
        self.assertFalse(j6m["vae_supports_fp16"])
        self.assertFalse(j6m["vpu_supports_bf16"])
        self.assertFalse(j6m["aae_has_scatter"])
        self.assertAlmostEqual(j6m["int8_tops_per_ghz"], 24.576)
        # 3 TAE * 4096 MAC * 2 ops * 1.5 GHz = 36.864 -> 36.9 TOPS; INT16x8 = 18.4; INT16x16 (4-pass) = 9.2
        self.assertAlmostEqual(j6m["tae_denom"]["int8"]["cost_model_peak"], 36.9, places=1)
        self.assertAlmostEqual(j6m["tae_denom"]["int16x8"]["cost_model_peak"], 18.4, places=1)
        self.assertAlmostEqual(j6m["tae_denom"]["int16x16"]["cost_model_peak"], 9.2, places=1)
        self.assertAlmostEqual(j6m["tae_denom"]["int16x16"]["measured_limit"], 5.6, places=1)
        # VPU: 2 VPU * 1 EE * 32 fp32 SIMD lanes @ 1.5 GHz -> 384 / 192 / 96 GOPS
        self.assertEqual(j6m["vpu_denom"]["vpu_num"], 2)
        self.assertEqual(j6m["vpu_denom"]["ees_per_vpu"], 1)
        self.assertEqual(j6m["vpu_denom"]["lanes_per_ee"], 32)
        self.assertAlmostEqual(j6m["vpu_denom"]["fp16_fma_gops"], 384.0, places=1)
        self.assertAlmostEqual(j6m["vpu_denom"]["fp16_alu_gops"], 192.0, places=1)
        self.assertAlmostEqual(j6m["vpu_denom"]["fp32_alu_gops"], 96.0, places=1)
        # March aliases (including longest-prefix safety & rejecting bare b30g)
        self.assertEqual(chip_specs.normalize_chip_key("nash_m"), "j6m")
        self.assertEqual(chip_specs.normalize_chip_key("b30ga"), "j6m")
        self.assertEqual(chip_specs.normalize_chip_key("b30g2"), "j6m")
        self.assertEqual(chip_specs.normalize_chip_key("BPU_MARCH_BPU30G2"), "j6m")
        self.assertEqual(chip_specs.normalize_chip_key("b30gua"), "s6p")
        self.assertEqual(chip_specs.normalize_chip_key("BPU_MARCH_BPU30GUA"), "s6p")
        self.assertEqual(chip_specs.normalize_chip_key("b30pa"), "j6p")
        self.assertEqual(chip_specs.normalize_chip_key("BPU_MARCH_BPU30P"), "j6p")
        with self.assertRaises(ValueError):
            chip_specs.normalize_chip_key("b30g")
        # J6P / S6P invariance
        j6p = chip_specs.resolve_chip_spec("j6p")
        s6p = chip_specs.resolve_chip_spec("s6p")
        self.assertEqual(j6p["num_cores"], 4)
        self.assertEqual(j6p["bpu_arch"], "B30PA")
        self.assertEqual(j6p["internal_march"], "b30p")
        self.assertEqual(j6p["vae_engines_per_core"], 5)
        self.assertEqual(j6p["aae_engines_per_core"], 6)
        self.assertEqual(j6p["vpu_denom"]["ees_per_vpu"], 2)
        self.assertEqual(j6p["vpu_denom"]["lanes_per_ee"], 32)
        self.assertAlmostEqual(j6p["tae_denom"]["int16x16"]["cost_model_peak"], 12.3, places=1)
        self.assertEqual(s6p["num_cores"], 4)
        self.assertEqual(s6p["bpu_arch"], "B30PA")
        self.assertEqual(s6p["internal_march"], "b30gua")
        self.assertEqual(s6p["vae_engines_per_core"], 5)
        self.assertEqual(s6p["aae_engines_per_core"], 6)
        self.assertEqual(s6p["vpu_denom"]["ees_per_vpu"], 2)
        self.assertEqual(s6p["vpu_denom"]["lanes_per_ee"], 32)
        self.assertAlmostEqual(s6p["tae_denom"]["int16x16"]["cost_model_peak"], 14.7, places=1)

    def test_j6h_baseline_spec(self):
        import chip_specs

        j6h = chip_specs.resolve_chip_spec("j6h")
        self.assertEqual(j6h["chip_key"], "j6h")
        self.assertEqual(j6h["march_perf"], "nash-h")
        self.assertEqual(j6h["march_compile"], "nash_h")
        self.assertEqual(j6h["bpu_arch"], "B30PA")
        self.assertEqual(j6h["internal_march"], "b30h")
        self.assertEqual(j6h["num_cores"], 3)
        self.assertAlmostEqual(j6h["l1m_per_core_mb"], 8.0)
        self.assertEqual(j6h["l1m_banks"], 32)
        self.assertEqual(j6h["l1m_bank_depth"], 2048)
        self.assertAlmostEqual(j6h["whole_chip_l2m_mb"], 24.0)
        self.assertEqual(j6h["default_l2m_quotas_mb"], [4.0, 6.0, 8.0, 12.0])
        self.assertAlmostEqual(j6h["ddr_peak_gbps"], 204.0)
        self.assertAlmostEqual(j6h["ddr_qos_per_core_gbps"], 51.2)
        self.assertAlmostEqual(j6h["cmn_bus_peak_gbps"], 204.0)
        self.assertAlmostEqual(j6h["freq_ghz"], 1.5)
        self.assertEqual(j6h["tae_engines_per_core"], 4)
        self.assertEqual(j6h["vae_engines_per_core"], 5)
        self.assertEqual(j6h["aae_engines_per_core"], 6)
        self.assertEqual(j6h["trans_engines_per_core"], 4)
        self.assertEqual(j6h["load_engines_per_core"], 4)
        self.assertEqual(j6h["store_engines_per_core"], 4)
        self.assertEqual(j6h["vpu_sfu_per_vpu"], 16)
        self.assertEqual(j6h["tae_postprocess_mode"], "fp24")
        self.assertTrue(j6h["vae_supports_fp16"])
        self.assertTrue(j6h["vpu_supports_bf16"])
        self.assertTrue(j6h["aae_has_scatter"])
        # Per-core same B30PA TAE/VPU as J6P: 4 TAE @ 1.5 GHz -> 49.2 / 24.6 / 12.3 TOPS
        self.assertAlmostEqual(j6h["tae_denom"]["int8"]["cost_model_peak"], 49.2, places=1)
        # Calibrated 2026-12-29 on J6H boards (1.5 GHz, HBDK4 4.14.4, K=2048 microbench)
        self.assertAlmostEqual(j6h["tae_denom"]["int8"]["measured_limit"], 46.9, places=1)
        self.assertAlmostEqual(j6h["tae_denom"]["int16x8"]["cost_model_peak"], 24.6, places=1)
        self.assertAlmostEqual(j6h["tae_denom"]["int16x8"]["measured_limit"], 23.0, places=1)
        self.assertAlmostEqual(j6h["tae_denom"]["int16x16"]["cost_model_peak"], 12.3, places=1)
        self.assertAlmostEqual(j6h["tae_denom"]["int16x16"]["measured_limit"], 7.4, places=1)
        # VPU: 2 VPU * 2 EE * 32 fp32 SIMD lanes @ 1.333 GHz -> 682.5 / 341.25 / 170.62 GOPS
        self.assertEqual(j6h["vpu_denom"]["vpu_num"], 2)
        self.assertEqual(j6h["vpu_denom"]["ees_per_vpu"], 2)
        self.assertEqual(j6h["vpu_denom"]["lanes_per_ee"], 32)
        self.assertAlmostEqual(j6h["vpu_denom"]["fp16_fma_gops"], 682.5, places=1)
        self.assertAlmostEqual(j6h["vpu_denom"]["fp16_alu_gops"], 341.25, places=1)
        self.assertAlmostEqual(j6h["vpu_denom"]["fp32_alu_gops"], 170.62, places=1)
        for alias in ("j6h", "nash-h", "nash_h", "b30h", "BPU_MARCH_BPU30H"):
            self.assertEqual(chip_specs.normalize_chip_key(alias), "j6h", msg=alias)
        # B30PA remains the 4-core J6P project identifier
        self.assertEqual(chip_specs.normalize_chip_key("b30pa"), "j6p")

        # J6P / J6M / S6P invariance
        j6p = chip_specs.resolve_chip_spec("j6p")
        j6m = chip_specs.resolve_chip_spec("j6m")
        s6p = chip_specs.resolve_chip_spec("s6p")
        self.assertEqual(j6p["num_cores"], 4)
        self.assertEqual(j6p["internal_march"], "b30p")
        self.assertEqual(j6m["num_cores"], 1)
        self.assertEqual(j6m["internal_march"], "b30g2")
        self.assertEqual(s6p["num_cores"], 4)
        self.assertEqual(s6p["internal_march"], "b30gua")

    def test_j6p_higher_clock_variant_dynamic_scaling(self):
        import chip_specs

        # Simulate a future higher-frequency J6P variant running at 1.65 GHz (+10%)
        j6p_boost = chip_specs.resolve_chip_spec("j6p", freq_hz=1_650_000_000)
        self.assertAlmostEqual(j6p_boost["freq_ghz"], 1.65)
        self.assertEqual(j6p_boost["freq_source"], "explicit")
        # 4096 MAC * 4 TAE * 2 ops * 1.65 GHz = 54.0672 TOPS
        self.assertAlmostEqual(j6p_boost["tae_denom"]["int8"]["cost_model_peak"], 54.07, places=1)
        self.assertAlmostEqual(j6p_boost["tae_denom"]["int16x8"]["cost_model_peak"], 27.03, places=1)
        # Measured limit scales linearly by 1.65 / 1.50 = 1.1x -> 47.4 * 1.1 = 52.14
        self.assertAlmostEqual(j6p_boost["tae_denom"]["int8"]["measured_limit"], 52.14, places=1)

    def test_auto_read_frequency_from_board_meta_and_session_log(self):
        import chip_specs

        with tempfile.TemporaryDirectory() as tmp:
            meta_path = os.path.join(tmp, "board_meta.json")
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"chip": "j6p", "bpu_freq_hz": 1_700_000_000, "governor": "performance"}, fh)
            spec = chip_specs.resolve_chip_spec("j6p", search_dir=tmp)
            self.assertAlmostEqual(spec["freq_ghz"], 1.7)
            self.assertEqual(spec["freq_source"], "board_meta")

        with tempfile.TemporaryDirectory() as tmp2:
            logs_dir = os.path.join(tmp2, "logs")
            os.makedirs(logs_dir)
            with open(os.path.join(logs_dir, "session.txt"), "w", encoding="utf-8") as fh:
                fh.write("post bpu0 devfreq=1620000000 clk_rate=\n")
            spec2 = chip_specs.resolve_chip_spec("s6p", search_dir=tmp2)
            self.assertAlmostEqual(spec2["freq_ghz"], 1.62)
            self.assertEqual(spec2["freq_source"], "session_txt")

    def test_fifteen_boards_inventory_and_pool_ranking(self):
        import board_pool
        import chip_specs

        b_ded = chip_specs.resolve_board_config("10.64.61.147")
        b_lrg = chip_specs.resolve_board_config("10.68.6.101")
        b_sh_j = chip_specs.resolve_board_config("10.64.61.25")
        b_sh_s = chip_specs.resolve_board_config("10.103.122.120")
        b_m1 = chip_specs.resolve_board_config("10.64.32.229")
        b_237 = chip_specs.resolve_board_config("10.64.32.237")
        b_129 = chip_specs.resolve_board_config("10.103.122.129")
        b_xl = chip_specs.resolve_board_config("10.64.32.115")
        b_m2 = chip_specs.resolve_board_config("10.64.32.232")

        self.assertFalse(b_ded["is_shared"])
        self.assertTrue(b_ded["workdir"].startswith("/map"))
        self.assertFalse(b_lrg["is_shared"])
        self.assertTrue(b_lrg["workdir"].startswith("/userdata"))
        self.assertTrue(b_sh_j["is_shared"])
        self.assertEqual(b_sh_j["idle_span_s"], 120)
        self.assertTrue(b_sh_s["is_shared"])
        self.assertEqual(b_sh_s["chip_key"], "s6p")

        for nb in (b_m1, b_129, b_xl, b_m2):
            self.assertEqual(nb["chip_key"], "j6p")
            self.assertFalse(nb["is_shared"])
            self.assertEqual(nb["workdir"], "/map/oe-skill-test")
        self.assertAlmostEqual(b_xl["ion_carveout_gb"], 16.0)
        # Restored 10.64.32.237 (10 GiB ION, /tmp only) and 10.103.122.129 (2 GiB ION, 1G NIC)
        self.assertFalse(b_237["is_shared"])
        self.assertAlmostEqual(b_237["ion_carveout_gb"], 10.0)
        self.assertEqual(b_237["workdir"], "/tmp")
        self.assertEqual(b_237["priority"], 15)
        self.assertEqual(b_237["pool_rank"], 1)
        self.assertFalse(b_129["is_shared"])
        self.assertAlmostEqual(b_129["ion_carveout_gb"], 2.0)
        self.assertEqual(b_129["workdir"], "/map/oe-skill-test")
        self.assertEqual(b_129["nic_speed_mbps"], 1000)
        self.assertEqual(b_129["priority"], 25)
        self.assertEqual(b_129["pool_rank"], 2)

        # J6M (nash-m) boards: B30GA 1 core, 1.62 GiB ION, /map/oe-skill-test, dedicated
        for idx, (ip, expected_prio) in enumerate(
            (("10.64.32.91", 60), ("10.64.32.86", 65), ("10.64.32.90", 70))
        ):
            jb = chip_specs.resolve_board_config(ip)
            self.assertEqual(jb["chip_key"], "j6m")
            self.assertFalse(jb["is_shared"])
            self.assertEqual(jb["workdir"], "/map/oe-skill-test")
            self.assertAlmostEqual(jb["ion_carveout_gb"], 1.62, places=2)
            self.assertEqual(jb["nic_speed_mbps"], 1000)
            self.assertEqual(jb["priority"], expected_prio)
            self.assertEqual(jb["pool_rank"], idx)

        # J6H (nash-h) boards: 3-core B30PA, 2.0 GiB ION, /map/oe-skill-test, dedicated
        for idx, (ip, expected_prio) in enumerate(
            (("10.103.43.130", 52), ("10.64.32.133", 54), ("10.103.43.129", 56))
        ):
            hb = chip_specs.resolve_board_config(ip)
            self.assertEqual(hb["chip_key"], "j6h")
            self.assertFalse(hb["is_shared"])
            self.assertEqual(hb["workdir"], "/map/oe-skill-test")
            self.assertAlmostEqual(hb["ion_carveout_gb"], 2.0, places=2)
            self.assertEqual(hb["nic_speed_mbps"], 1000)
            self.assertEqual(hb["priority"], expected_prio)
            self.assertEqual(hb["pool_rank"], idx)
        self.assertEqual(len(chip_specs.list_boards()), 15)

        # board_lock safe remote roots for the 3 J6H IPs
        import board_lock

        for ip in ("10.103.43.130", "10.64.32.133", "10.103.43.129"):
            self.assertEqual(board_lock.resolve_remote_root(ip), "/map/oe-skill-test")
            self.assertEqual(
                board_lock.resolve_remote_root(ip, "/map/oe-skill-test/exp1"),
                "/map/oe-skill-test/exp1",
            )

        # Verify pure ranking honors pool priority:
        #   - Even when legacy 5G-NIC 10.68.6.101 is IDLE with ample disk, regular models (<2G)
        #     still prefer dedicated pool order .229 -> .237 -> .129 -> .115 -> .232 before .101 -> .147.
        #   - Large models (>2G) prefer highest ION free: .115 (16G) -> .237 (10G) -> .101 (5.79G).
        #   - Boards with low root_free_gb (<0.5G) or overheating (>85C) are excluded automatically.
        mock_statuses = [
            {"name": "j6p-32-229", "board_ip": "10.64.32.229", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 23.0, "root_free_gb": 8.8, "nic_speed_mbps": 1000, "priority": 10, "pool_rank": 0, "max_temp_c": 30.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-32-237", "board_ip": "10.64.32.237", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 10.0, "disk_free_gb": 7.9, "root_free_gb": 7.9, "nic_speed_mbps": 1000, "priority": 15, "pool_rank": 1, "max_temp_c": 35.0, "workdir": "/tmp"},
            {"name": "j6p-122-129", "board_ip": "10.103.122.129", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 19.0, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 25, "pool_rank": 2, "max_temp_c": 34.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-32-115", "board_ip": "10.64.32.115", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 16.0, "disk_free_gb": 20.0, "root_free_gb": 4.9, "nic_speed_mbps": 100, "priority": 20, "pool_rank": 3, "max_temp_c": 33.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-32-232", "board_ip": "10.64.32.232", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 23.0, "root_free_gb": 9.2, "nic_speed_mbps": 100, "priority": 30, "pool_rank": 4, "max_temp_c": 30.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-6-101", "board_ip": "10.68.6.101", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 5.79, "disk_free_gb": 30.0, "root_free_gb": 2.3, "nic_speed_mbps": 5000, "priority": 40, "pool_rank": 5, "max_temp_c": 30.0, "workdir": "/userdata/oe-skill-test"},
            {"name": "j6p-61-147", "board_ip": "10.64.61.147", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 10.3, "root_free_gb": 0.2, "nic_speed_mbps": 1000, "priority": 50, "pool_rank": 6, "max_temp_c": 33.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-hot", "board_ip": "10.64.32.250", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 16.0, "disk_free_gb": 25.0, "root_free_gb": 9.0, "nic_speed_mbps": 1000, "priority": 5, "pool_rank": 0, "max_temp_c": 92.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-61-25", "board_ip": "10.64.61.25", "chip_key": "j6p", "is_shared": True, "reachable": False, "idle": False, "ion_free_gb": 0.0, "disk_free_gb": 0.0, "root_free_gb": 0.0, "nic_speed_mbps": 1000, "priority": 80, "pool_rank": 7, "max_temp_c": None, "workdir": "/tmp"},
        ]
        pick_reg = board_pool.rank_and_select(mock_statuses, count=1, min_ion_gb=1.0, min_disk_gb=2.0)
        self.assertEqual(pick_reg[0]["board_ip"], "10.64.32.229")

        pick_big = board_pool.rank_and_select(mock_statuses, count=3, min_ion_gb=3.5, min_disk_gb=2.0)
        self.assertEqual(
            [x["board_ip"] for x in pick_big],
            ["10.64.32.115", "10.64.32.237", "10.68.6.101"],
        )

        pick_all = board_pool.rank_and_select(mock_statuses, count=10, min_ion_gb=1.0, min_disk_gb=2.0)
        # .147 filtered out by root_free_gb=0.2 < 0.5; j6p-hot filtered out by temp=92C > 85C
        self.assertEqual(
            [x["board_ip"] for x in pick_all],
            [
                "10.64.32.229",
                "10.64.32.237",
                "10.103.122.129",
                "10.64.32.115",
                "10.64.32.232",
                "10.68.6.101",
            ],
        )

        # J6M pool ranking: .91 -> .86 -> .90 by configured pool_rank
        j6m_statuses = [
            {"name": "j6m-32-91", "board_ip": "10.64.32.91", "chip_key": "j6m", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 1.62, "disk_free_gb": 24.2, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 60, "pool_rank": 0, "max_temp_c": 41.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6m-32-86", "board_ip": "10.64.32.86", "chip_key": "j6m", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 1.62, "disk_free_gb": 11.1, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 65, "pool_rank": 1, "max_temp_c": 42.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6m-32-90", "board_ip": "10.64.32.90", "chip_key": "j6m", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 1.62, "disk_free_gb": 7.4, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 70, "pool_rank": 2, "max_temp_c": 41.0, "workdir": "/map/oe-skill-test"},
        ]
        pick_j6m = board_pool.rank_and_select(j6m_statuses, count=3, min_ion_gb=1.0, min_disk_gb=2.0)
        self.assertEqual(
            [x["board_ip"] for x in pick_j6m],
            ["10.64.32.91", "10.64.32.86", "10.64.32.90"],
        )

        # J6H pool ranking: .43.130 -> .32.133 -> .43.129 by configured pool_rank;
        # tight-disk .43.129 (~5.9G free) is dropped when min_disk_gb > 6.
        j6h_statuses = [
            {"name": "j6h-43-130", "board_ip": "10.103.43.130", "chip_key": "j6h", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 25.0, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 52, "pool_rank": 0, "max_temp_c": 35.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6h-32-133", "board_ip": "10.64.32.133", "chip_key": "j6h", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 23.9, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 54, "pool_rank": 1, "max_temp_c": 35.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6h-43-129", "board_ip": "10.103.43.129", "chip_key": "j6h", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 5.9, "root_free_gb": 3.4, "nic_speed_mbps": 1000, "priority": 56, "pool_rank": 2, "max_temp_c": 35.0, "workdir": "/map/oe-skill-test"},
        ]
        pick_j6h = board_pool.rank_and_select(j6h_statuses, count=3, min_ion_gb=1.0, min_disk_gb=2.0)
        self.assertEqual(
            [x["board_ip"] for x in pick_j6h],
            ["10.103.43.130", "10.64.32.133", "10.103.43.129"],
        )
        pick_j6h_big = board_pool.rank_and_select(j6h_statuses, count=3, min_ion_gb=1.0, min_disk_gb=6.0)
        self.assertEqual(
            [x["board_ip"] for x in pick_j6h_big],
            ["10.103.43.130", "10.64.32.133"],
        )

        # Explicit --prefer overrides default pool priority
        pick_pref = board_pool.rank_and_select(
            mock_statuses, count=1, min_ion_gb=1.0, min_disk_gb=2.0, prefer=("10.68.6.101",)
        )
        self.assertEqual(pick_pref[0]["board_ip"], "10.68.6.101")

        ao_entries = board_pool.build_agent_opt_boards(pick_all[:3])
        self.assertEqual(ao_entries[0]["role"], "primary")
        self.assertEqual(ao_entries[1]["role"], "secondary")
        self.assertEqual(ao_entries[0]["host"], "10.64.32.229")
        self.assertEqual(ao_entries[0]["remote_tmp_root"], "/map/oe-skill-test/hbdk_agent_opt_board")
        self.assertEqual(ao_entries[1]["host"], "10.64.32.237")
        self.assertEqual(ao_entries[1]["remote_tmp_root"], "/tmp/hbdk_agent_opt_board")
        self.assertEqual(ao_entries[2]["host"], "10.103.122.129")
        self.assertEqual(ao_entries[2]["remote_tmp_root"], "/map/oe-skill-test/hbdk_agent_opt_board")

    def test_board_pool_local_soft_lease_and_regex_parity(self):
        import board_pool

        # 1. Verify local soft-lease prevents double-claiming and releases cleanly with token guard
        with tempfile.TemporaryDirectory() as ldir:
            lease = board_pool.write_local_lease(
                "10.64.32.229", ttl_s=300, holder="test@host:1", token="tok_abc", lease_dir=ldir
            )
            self.assertEqual(lease["token"], "tok_abc")
            active = board_pool.read_local_lease("10.64.32.229", lease_dir=ldir)
            self.assertIsNotNone(active)
            with self.assertRaises(RuntimeError):
                board_pool.write_local_lease(
                    "10.64.32.229", ttl_s=300, holder="other@host:2", token="tok_xyz", lease_dir=ldir
                )
            # Wrong token must not release
            self.assertFalse(board_pool.release_local_lease("10.64.32.229", token="wrong", lease_dir=ldir))
            self.assertIsNotNone(board_pool.read_local_lease("10.64.32.229", lease_dir=ldir))
            # Correct token releases
            self.assertTrue(board_pool.release_local_lease("10.64.32.229", token="tok_abc", lease_dir=ldir))
            self.assertIsNone(board_pool.read_local_lease("10.64.32.229", lease_dir=ldir))

        # 2. Verify board_bench.sh and board_pool.py share the exact unified BPU process regex
        bench_path = os.path.join(SCRIPTS_DIR, "board_bench.sh")
        with open(bench_path, encoding="utf-8") as fh:
            bench_txt = fh.read()
        self.assertIn(board_pool.BPU_PROC_MATCH_RE, bench_txt)
        self.assertIn(board_pool.BPU_PROC_EXCLUDE_RE, bench_txt)
        self.assertNotIn("dnn_|python", bench_txt)

    def test_host_global_board_lock_priority_fairness_and_remote_root(self):
        import board_lock

        # 1. Board IP sanitization & safe remote-root mapping
        self.assertEqual(board_lock.sanitize_board_ip("10.64.32.115'"), "10.64.32.115")
        self.assertEqual(
            board_lock.resolve_remote_root("10.68.6.101", "/map/oe-skill-test"),
            "/userdata/oe-skill-test",
        )
        self.assertEqual(
            board_lock.resolve_remote_root("10.64.61.25", "/map/oe-skill-test"),
            "/tmp",
        )
        self.assertEqual(
            board_lock.resolve_remote_root("10.64.32.229", "/map/oe-skill-test"),
            "/map/oe-skill-test",
        )
        self.assertEqual(
            board_lock.resolve_remote_root("10.64.32.237", "/map/oe-skill-test"),
            "/tmp",
        )
        self.assertEqual(
            board_lock.resolve_remote_root("10.103.122.129"),
            "/map/oe-skill-test",
        )
        for j6m_ip in ("10.64.32.91", "10.64.32.86", "10.64.32.90"):
            self.assertEqual(board_lock.resolve_remote_root(j6m_ip), "/map/oe-skill-test")
            self.assertEqual(
                board_lock.resolve_remote_root(j6m_ip, "/map/oe-skill-test"),
                "/map/oe-skill-test",
            )

        # 2. Priority + Campaign Fair-Share ticket selection + Dead PID reaping
        with tempfile.TemporaryDirectory() as qdir:
            pid = os.getpid()
            ticks = board_lock._proc_start_ticks(pid) or 1
            state = {
                "next_ticket_id": 6,
                "waiters": [
                    {"ticket_id": 1, "board": "10.64.32.115", "pid": 99999991, "start_ticks": 999999, "priority": 1, "campaign": "dead_camp", "model": "m", "label": "l", "kind": "bench", "state": "holding", "enqueued_at": 1.0, "acquired_at": 1.0},
                    {"ticket_id": 2, "board": "10.64.32.115", "pid": pid, "start_ticks": ticks, "priority": 30, "campaign": "flood", "model": "m1", "label": "l1", "kind": "bench", "state": "waiting", "enqueued_at": 10.0, "acquired_at": None},
                    {"ticket_id": 3, "board": "10.64.32.115", "pid": pid, "start_ticks": ticks, "priority": 30, "campaign": "flood", "model": "m1", "label": "l2", "kind": "bench", "state": "waiting", "enqueued_at": 11.0, "acquired_at": None},
                    {"ticket_id": 4, "board": "10.64.32.115", "pid": pid, "start_ticks": ticks, "priority": 30, "campaign": "starved", "model": "m2", "label": "l1", "kind": "bench", "state": "waiting", "enqueued_at": 12.0, "acquired_at": None},
                    {"ticket_id": 5, "board": "10.64.32.115", "pid": pid, "start_ticks": ticks, "priority": 20, "campaign": "perception33", "model": "m3", "label": "l1", "kind": "bench", "state": "waiting", "enqueued_at": 13.0, "acquired_at": None},
                ],
                "campaign_turns": {},
            }

            # Dead holder PID 99999991 must be reaped automatically
            reaped = board_lock._reap_dead_in_state(state, "10.64.32.115")
            self.assertEqual(reaped, 1)

            # Urgent priority=20 wins first
            self.assertEqual(board_lock._pick_next_ticket_in_state(state, "10.64.32.115", fair_share=True), 5)
            state["waiters"] = [w for w in state["waiters"] if w["ticket_id"] != 5]

            # Next at priority=30: flood's ticket 2 was enqueued earlier when neither has been served yet
            self.assertEqual(board_lock._pick_next_ticket_in_state(state, "10.64.32.115", fair_share=True), 2)
            state["waiters"] = [w for w in state["waiters"] if w["ticket_id"] != 2]
            state["campaign_turns"] = {"10.64.32.115": {"flood": 100.0}}

            # Now flood has last_served_at=100.0 while starved has 0.0 -> starved's ticket 4 beats flood's ticket 3!
            self.assertEqual(board_lock._pick_next_ticket_in_state(state, "10.64.32.115", fair_share=True), 4)

            # Context manager end-to-end acquire & release
            with board_lock.acquire_board(
                "10.68.6.101'", campaign="ota22_guikong", model="dt_stage1", label="base", kind="bench", queue_dir=qdir, poll_s=0.05
            ) as lease_info:
                self.assertEqual(lease_info["board"], "10.68.6.101")
                self.assertEqual(lease_info["remote_root"], "/userdata/oe-skill-test")
                st_in = board_lock.queue_status(qdir)
                self.assertIsNotNone(st_in["boards"]["10.68.6.101"]["holder"])
            st_after = board_lock.queue_status(qdir)
            self.assertIsNone(st_after["boards"].get("10.68.6.101", {}).get("holder"))


class TestPhaseClassifier(unittest.TestCase):
    def test_json_rules_and_auto_mod_clustering(self):
        import phase_classifier

        with tempfile.TemporaryDirectory() as tmp:
            rules_file = os.path.join(tmp, "rules.json")
            with open(rules_file, "w", encoding="utf-8") as fh:
                json.dump(
                    [
                        {"name": "attn_qkv", "match": ["q_proj", "k_proj", "v_proj"]},
                        {"name": "mlp_ffn", "match": ["gate_proj", "down_proj"]},
                    ],
                    fh,
                )
            fn, order = phase_classifier.build_layer_classifier(rules_path=rules_file, layer_names=[])
            self.assertEqual(fn("model_input_0"), "IO / input-output")
            self.assertEqual(fn('#hbdk.debug_info<{"OP":"conv","Mod":"layers.0.self_attn.q_proj"}>'), "attn_qkv")
            self.assertEqual(fn('#hbdk.debug_info<{"OP":"conv","Mod":"layers.0.mlp.down_proj"}>'), "mlp_ffn")
            self.assertEqual(fn('#hbdk.debug_info<{"OP":"add","Mod":"layers.0.norm"}>'), "other")
            self.assertEqual(order, ["IO / input-output", "attn_qkv", "mlp_ffn", "other"])

        # Zero-config Mod prefix auto clustering
        sample_layers = [
            "model_input_0",
            '#hbdk.debug_info<{"OP":"conv","Mod":"net.backbone.stage1.conv1"}>',
            '#hbdk.debug_info<{"OP":"conv","Mod":"net.backbone.stage1.conv2"}>',
            '#hbdk.debug_info<{"OP":"conv","Mod":"net.backbone.stage2.conv1"}>',
            '#hbdk.debug_info<{"OP":"linear","Mod":"net.head.cls"}>',
        ]
        auto_fn, auto_order = phase_classifier.build_layer_classifier(rules_path=None, layer_names=sample_layers)
        self.assertEqual(auto_fn("model_input_0"), "IO / input-output")
        self.assertIn(auto_fn(sample_layers[1]), auto_order)
        self.assertNotEqual(auto_fn(sample_layers[1]), auto_fn(sample_layers[4]))


class TestAcuDisasAndClockCalibration(unittest.TestCase):
    def test_hwperf_24bit_unwrap_and_s6p_clock_calibration(self):
        import acu_disas_engine as ade

        # Simulate a log running on a 1.8 GHz hwperf tick clock (1800 ticks per us)
        # Span = 20,000 us -> 36,000,000 ticks (crosses 2^24 = 16,777,216 twice!)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "sim.core_0.log")
            t0 = 1000
            ticks_6ms = 10_800_000
            ticks_10ms = 18_000_000   # crosses 1st 2^24 wrap
            ticks_15ms = 27_000_000
            ticks_20ms = 36_000_000   # crosses 2nd 2^24 wrap
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(f"ReportJobId130 {t0}\n")
                fh.write(f"Load0Start {(t0 + 1800) & 0xFFFFFF}\n")
                # Minor -2 tick async out-of-order jitter
                fh.write(f"Tae0Start {(t0 + 1798) & 0xFFFFFF}\n")
                fh.write(f"Vae0Start {(t0 + ticks_6ms) & 0xFFFFFF}\n")
                fh.write(f"Load0End {(t0 + ticks_10ms) & 0xFFFFFF}\n")
                fh.write(f"Vae0End {(t0 + ticks_15ms) & 0xFFFFFF}\n")
                fh.write(f"Tae0End {(t0 + ticks_20ms) & 0xFFFFFF}\n")

            hw_ivs, max_t_us, ticks_per_us = ade.parse_hwperf_log_calibrated(
                log_path, target_latency_us=20000.0
            )
            self.assertAlmostEqual(ticks_per_us, 1800.0, places=1)
            self.assertAlmostEqual(max_t_us, 20000.0, places=2)
            self.assertEqual(len(hw_ivs["Load0"]), 1)
            self.assertAlmostEqual(hw_ivs["Load0"][0][0], 1.0, places=2)
            self.assertAlmostEqual(hw_ivs["Load0"][0][1], 10000.0, places=1)

    def test_live_occupancy_respects_physical_capacity_and_strict_bounds(self):
        import acu_disas_engine as ade

        # 8 MiB = 65536 slots of 128 B. Write [0, 32768) at t=0..10, read at t=20..30,
        # then overwrite [0, 32768) at t=40..50.
        events = [
            (0.0, 10.0, True, 0, 32768, "layerA"),
            (20.0, 30.0, False, 0, 32768, "layerA"),
            # A strict VPU extension after death (35..38) should NOT revive dead generation when mode==2
            (35.0, 38.0, 2, 0, 32768, ""),
            (40.0, 50.0, True, 0, 32768, "layerB"),
        ]
        curve = ade.exact_live_occupancy(events, n_slots=65536, bytes_per_slot=128, t_end_us=60.0)
        self.assertLessEqual(float(curve.max()), 8.0)
        self.assertAlmostEqual(float(curve[15]), 4.0, places=2)  # alive between write and read
        self.assertAlmostEqual(float(curve[36]), 0.0, places=2)  # strict read did not revive dead buffer

    def test_backward_compatible_exports_for_qat_bc_hpc_opt(self):
        import extract_mem_occupancy as emo

        for sym in (
            "read_elf_sections",
            "read_elf_funccalls",
            "parse_disas_registers",
            "parse_hwperf_log",
            "exact_live_occupancy",
            "main",
        ):
            self.assertTrue(hasattr(emo, sym), f"Missing backward-compat symbol: {sym}")


class TestL1WholeChipAndUnifiedHtml(unittest.TestCase):
    def test_l1_dedup_floor_and_all_in_one_html_generation(self):
        import build_unified_html
        import parse_hwperf_inputs

        with tempfile.TemporaryDirectory() as tmp:
            # Build synthetic 2-core decoded hwperf JSONs
            decoded_paths = []
            for r_idx in range(3):
                lat = 100.0 + (r_idx - 1) * 0.5
                core_rows = [
                    {
                        "inst_type": "LOAD",
                        "start_time (us)": 0.0,
                        "working_time (us)": 30.0,
                        "source_layer_names": '#hbdk.debug_info<{"OP":"conv","Mod":"backbone.conv1"}>',
                    },
                    {
                        "inst_type": "TAE",
                        "start_time (us)": 25.0,
                        "working_time (us)": 50.0,
                        "source_layer_names": '#hbdk.debug_info<{"OP":"conv","Mod":"backbone.conv1"}>',
                    },
                    {
                        "inst_type": "STORE",
                        "start_time (us)": 75.0,
                        "working_time (us)": lat - 75.0,
                        "source_layer_names": '#hbdk.debug_info<{"OP":"conv","Mod":"head.out"}>',
                    },
                ]
                doc = {
                    "details": [core_rows, core_rows],
                    "summary": {
                        "performance": {"latency (us)": lat},
                        "DDR access data": {
                            "DDR bytes per run": 3145728,
                            "DDR loaded bytes per run": 2097152,
                            "DDR stored bytes per run": 1048576,
                            "Total Transfer bytes per run": 3145728,
                        },
                        "interval info": {
                            "interval time (ms)": 0.01,
                            "interval number": 10,
                            "interval ddr loading bandwidth (megabytes/s)": [20000] * 10,
                            "interval ddr storing bandwidth (megabytes/s)": [10000] * 10,
                        },
                    },
                    "coreSummaryGroup": [
                        {
                            "performance": {"latency (us)": lat},
                            "DDR access data": {
                                "DDR bytes per run": 3145728,
                                "DDR loaded bytes per run": 2097152,
                                "DDR stored bytes per run": 1048576,
                                "Total Transfer bytes per run": 3145728,
                            },
                        }
                        for _ in range(2)
                    ],
                }
                p = os.path.join(tmp, f"r{r_idx+1}.json")
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(doc, fh)
                decoded_paths.append(p)

            l1_payload = parse_hwperf_inputs.build_l1_payload(
                hbm_key="demo_net",
                decoded_paths=decoded_paths,
                chip="s6p",
                freq_hz=1_800_000_000,
            )
            self.assertEqual(l1_payload["n_cores"], 2)
            self.assertAlmostEqual(l1_payload["chip_spec"]["whole_chip_l2m_mb"], 12.0)
            self.assertGreater(len(l1_payload["tile_windows"]), 0)

            out_html = os.path.join(tmp, "unified_report.html")
            build_unified_html.generate_all_in_one_html(
                variants=[
                    {
                        "key": "s6p_base",
                        "display": "S6P Base (100 us)",
                        "l1": l1_payload,
                        "l2": None,  # Verify graceful L1-only mode (e.g. MoE conditional sub-device)
                        "degrade_reason": "MoE conditional sub-device (static/dynamic non-1:1)",
                    }
                ],
                title="Demo All-in-One Report",
                out_path=out_html,
            )
            self.assertTrue(os.path.isfile(out_html))
            with open(out_html, encoding="utf-8") as fh:
                html_text = fh.read()
            self.assertIn("Demo All-in-One Report", html_text)
            self.assertIn("tabGlobalView", html_text)
            self.assertIn("tabTileView", html_text)
            self.assertIn("MoE conditional sub-device", html_text)

            # Test top-level run_hwperf_analyzer orchestrator (auto-degrade to L1 when disas absent)
            import run_hwperf_analyzer as rha

            fake_hbm = os.path.join(tmp, "dummy.hbm")
            with open(fake_hbm, "wb") as fh:
                fh.write(b"\x7fELFdummy")
            bundle = rha.analyze_one_variant(
                label="orch_demo",
                display="Orchestrator Demo",
                hbm_path=fake_hbm,
                out_dir=os.path.join(tmp, "orch_out"),
                decoded_jsons=decoded_paths,
                chip="j6p",
                freq_hz=1_650_000_000,
                disas_bin="/nonexistent/hbrt4-disas",
            )
            self.assertEqual(bundle["key"], "orch_demo")
            self.assertIsNone(bundle["l2"])
            self.assertIsNotNone(bundle["degrade_reason"])
            self.assertAlmostEqual(bundle["l1"]["chip_spec"]["freq_ghz"], 1.65)
            hviz_url = rha.build_hviz_url("/horizon-bucket/OE-bucket/users/qiang01.liu/demo/report.html")
            self.assertEqual(
                hviz_url,
                "https://hviz.aidi.hobot.cc/file/static?filePath=dmpv2%3A%2F%2FOE-bucket%2Fusers%2Fqiang01.liu%2Fdemo%2Freport.html",
            )


class TestL2mWhatIfSimulator(unittest.TestCase):
    def test_whatif_unified_ddr_and_l2m_heap_scales_both_down_and_up(self):
        import build_unified_html
        import l2m_whatif_simulator as l2s

        # Construct a synthetic model compiled at 4 MiB L2M with 3 overlapping Heap tensors:
        #   - Tensor A (2 MiB, high reuse: 1 write + 3 reads) located in L2m
        #   - Tensor B (3 MiB, medium reuse: 1 write + 2 reads) located in Ddr (spilled at 4M)
        #   - Tensor C (4 MiB, 1 write + 1 read) located in Ddr (spilled at 4M)
        # All 3 live concurrently during [10..60 us], so total peak Heap live = 9 MiB.
        mib = 1024 * 1024
        heap_events = {
            ("region_6000", "L2m"): [
                # (seq, t_s, t_e, is_store, addr_b, unit_b, sz0, sz1, s0, s1, tot_b)
                (1,  10.0, 15.0, True,  0, 2 * mib, 1, 1, 0, 0, 2 * mib),
                (4,  25.0, 30.0, False, 0, 2 * mib, 1, 1, 0, 0, 2 * mib),
                (5,  40.0, 45.0, False, 0, 2 * mib, 1, 1, 0, 0, 2 * mib),
                (6,  55.0, 60.0, False, 0, 2 * mib, 1, 1, 0, 0, 2 * mib),
            ],
            ("region_5000", "Ddr"): [
                # Tensor B: lifetime seq 2..20 (score 6M/18 = 0.333M/seq); Tensor C: lifetime seq 3..50 (score 4M/47 = 0.085M/seq)
                (2,  12.0, 18.0, True,  0,       3 * mib, 1, 1, 0, 0, 3 * mib),
                (3,  14.0, 20.0, True,  4 * mib, 4 * mib, 1, 1, 0, 0, 4 * mib),
                (10, 35.0, 40.0, False, 0,       3 * mib, 1, 1, 0, 0, 3 * mib),
                (20, 50.0, 58.0, False, 0,       3 * mib, 1, 1, 0, 0, 3 * mib),
                (50, 52.0, 62.0, False, 4 * mib, 4 * mib, 1, 1, 0, 0, 4 * mib),
            ],
        }
        suite = l2s.build_l2m_whatif_suite(
            heap_events,
            reg_sizes={("region_6000", "L2m"): 4 * mib, ("region_5000", "Ddr"): 8 * mib},
            compiled_l2m_mb=4.0,
            whole_chip_l2m_mb=12.0,
            latency_us=100.0,
            bin_us=10,
            n_bins=10,
            non_heap_ddr_bytes=10 * mib,  # e.g., 10 MiB weights + IO
            actual_l2m_bytes=8 * mib,     # Tensor A: 2M st + 6M ld = 8M
            quotas_mb=[0.0, 2.0, 4.0, 6.0, 12.0],
        )

        self.assertEqual(suite["n_tensor_units"], 3)
        self.assertAlmostEqual(suite["unattributed_load_mb"], 0.0)
        # Total Heap traffic = A(2+6) + B(3+6) + C(4+4) = 25 MiB
        self.assertAlmostEqual(suite["total_heap_mb"], 25.0, places=2)

        # At 0M: L2M peak = 0, DDR Spill Store = 2+3+4 = 9 MiB, DDR total = 10 + 25 = 35 MiB
        q0 = suite["by_quota"]["0"]
        self.assertAlmostEqual(q0["l2m_peak_mb"], 0.0)
        self.assertAlmostEqual(q0["ddr_st_act_mb"], 9.0, places=2)
        self.assertAlmostEqual(q0["ddr_total_mb"], 35.0, places=2)

        # At 2M: only Tensor A (2 MiB, highest allocScore) fits -> saves 8 MiB, peak = 2.0 MiB
        q2 = suite["by_quota"]["2"]
        self.assertAlmostEqual(q2["l2m_peak_mb"], 2.0, places=2)
        self.assertAlmostEqual(q2["ddr_saved_vs_0m_mb"], 8.0, places=2)
        self.assertAlmostEqual(q2["ddr_st_act_mb"], 7.0, places=2)

        # At 6M: Tensor A (2M) + Tensor B (3M) fit (5 MiB <= 6 MiB) -> saves 8+9 = 17 MiB
        q6 = suite["by_quota"]["6"]
        self.assertAlmostEqual(q6["l2m_peak_mb"], 5.0, places=2)
        self.assertAlmostEqual(q6["ddr_saved_vs_0m_mb"], 17.0, places=2)
        self.assertAlmostEqual(q6["ddr_st_act_mb"], 4.0, places=2)

        # At 12M (extrapolated UP beyond compiled 4M!): all 3 fit (9 MiB <= 12 MiB) -> 100% Heap covered, 0 Spill!
        q12 = suite["by_quota"]["12"]
        self.assertAlmostEqual(q12["l2m_peak_mb"], 9.0, places=2)
        self.assertAlmostEqual(q12["heap_covered_pct"], 100.0, places=1)
        self.assertAlmostEqual(q12["ddr_st_act_mb"], 0.0, places=2)
        self.assertAlmostEqual(q12["ddr_total_mb"], 10.0, places=2)
        self.assertEqual(len(q12["curves"]["l2m_avg"]), 10)
        self.assertLessEqual(max(q12["curves"]["l2m_max"]), 12.0)

        # Self-check at compiled 4M must match actual 8 MiB with 0% error
        self.assertIsNotNone(suite["validation_at_compiled"])
        self.assertAlmostEqual(suite["validation_at_compiled"]["err_pct_of_heap"], 0.0, places=1)

        # Verify HTML generation embeds l2_whatif cleanly with selector & table
        l2_dummy = {
            "summary": {
                "label": "sim_test",
                "march": "nash-starry-p",
                "latency_us": 100.0,
                "latency_ms": 0.1,
                "l1m_cap_mb": 8.0,
                "l2m_cap_mb": 4.0,
                "whole_chip_l2m_mb": 12.0,
                "l1m_avg_mb": 2.0,
                "l1m_peak_mb": 4.0,
                "l2m_avg_mb": q2["l2m_avg_mb"],
                "l2m_peak_mb": q2["l2m_peak_mb"],
                "l2m_avg_pct": 25.0,
                "l2m_peak_pct": 50.0,
                "ddr_total_mb": 27.0,
                "ddr_ld_wt_mb": 10.0,
                "ddr_ld_act_mb": 10.0,
                "ddr_ld_in_mb": 0.0,
                "ddr_st_act_mb": 7.0,
                "ddr_st_out_mb": 0.0,
                "l2m_ld_mb": 6.0,
                "l2m_st_mb": 2.0,
                "total_ops_g": 1.0,
                "comp_busy_us": 80.0,
                "n_acu_insts": 10,
            },
            "l2m_whatif": suite,
            "units": ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS", "AAE"],
            "seg_order": ["stage0"],
            "bin_us": 10,
            "n_bins": 10,
            "curves": {
                "l1m_avg": [2.0] * 10,
                "l1m_max": [4.0] * 10,
                "l2m_avg": q2["curves"]["l2m_avg"],
                "l2m_max": q2["curves"]["l2m_max"],
                "ddr_ld_wt": [10.0] * 10,
                "ddr_ld_act": q2["curves"]["ddr_ld_act"],
                "ddr_ld_in": [0.0] * 10,
                "ddr_st_act": q2["curves"]["ddr_st_act"],
                "ddr_st_out": [0.0] * 10,
                "l2m_ld": q2["curves"]["l2m_ld"],
                "l2m_st": q2["curves"]["l2m_st"],
                "tops": [10.0] * 10,
                "util_tae": [0.5] * 10,
                "util_vae": [0.2] * 10,
                "util_load": [0.4] * 10,
                "util_store": [0.3] * 10,
                "util_comp": [0.8] * 10,
            },
            "segments": [],
            "events": [[0, 0, 10.0, 60.0, 4]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_html = os.path.join(tmp, "whatif_test.html")
            build_unified_html.generate_all_in_one_html(
                variants=[{"key": "sim_test", "display": "WhatIf Demo", "l1": None, "l2": l2_dummy}],
                title="L2M What-If Test",
                out_path=out_html,
            )
            with open(out_html, encoding="utf-8") as fh:
                html_txt = fh.read()
            self.assertIn("l2mQuotaSel", html_txt)
            self.assertIn("l2mWhatIfStrip", html_txt)
            self.assertIn("l2mWhatIfTable", html_txt)
            self.assertIn('"l2_whatif":', html_txt)

    def test_whatif_slot_spans_and_3d_exact_occupancy_calibration(self):
        import acu_disas_engine as acu
        import l2m_whatif_simulator as l2s

        # Gradual tiled write + gradual tiled read on a 4 MiB tensor (4 x 1 MiB tiles):
        #   Tile 0: written [0..5us], read [20..25us]  (lives 25 us)
        #   Tile 1: written [5..10us], read [25..30us] (lives 25 us)
        #   Tile 2: written [10..15us], read [30..35us] (lives 25 us)
        #   Tile 3: written [15..20us], read [35..40us] (lives 25 us)
        # Exact average over [0..50us] = 4 tiles * 1 MiB * 25 us / 50 us = 2.00 MiB (trapezoid!).
        # Old coarse rectangle `[0..40us] x 4 MiB` would overestimate at 4 * 40 / 50 = 3.20 MiB (+60% error!).
        mib = 1024 * 1024
        l2m_evs_3d = []
        heap_evs = []
        seq = 1
        for k in range(4):
            t_ws, t_we = float(k * 5), float((k + 1) * 5)
            l2m_evs_3d.append((t_ws, t_we, True, k * mib, mib, 1, 0, mib, "", 1, 0))
            heap_evs.append((seq, t_ws, t_we, True, k * mib, mib, 1, 1, 0, 0, mib))
            seq += 1
        # One co-read spanning tiles 0..1 at t=[20..25] & tiles 2..3 at t=[30..35], plus per-tile tail reads
        for k in range(4):
            t_rs, t_re = float(20 + k * 5), float(25 + k * 5)
            l2m_evs_3d.append((t_rs, t_re, False, k * mib, mib, 1, 0, mib, "", 1, 0))
            heap_evs.append((seq, t_rs, t_re, False, k * mib, mib, 1, 1, 0, 0, mib))
            seq += 1
        # Also include a dead (unconsumed) 2 MiB store in DDR that must NOT be promoted (ld == 0)
        dead_ddr = [(seq + 1, 0.0, 2.0, True, 0, 2 * mib, 1, 1, 0, 0, 2 * mib)]

        n_slots = (4 * mib) // 64
        act_1us = acu.exact_live_occupancy(l2m_evs_3d, n_slots, 64, 50.0, is_l2m=True)
        act_bins = [
            round(sum(act_1us[b * 5 : (b + 1) * 5]) / 5.0, 3) for b in range(10)
        ]

        suite = l2s.build_l2m_whatif_suite(
            {("region_6000", "L2m"): heap_evs, ("region_5000", "Ddr"): dead_ddr},
            reg_sizes={("region_6000", "L2m"): 4 * mib, ("region_5000", "Ddr"): 2 * mib},
            compiled_l2m_mb=4.0,
            whole_chip_l2m_mb=12.0,
            latency_us=50.0,
            bin_us=5,
            n_bins=10,
            non_heap_ddr_bytes=0.0,
            actual_l2m_bytes=8 * mib,
            actual_l2m_avg_bin=act_bins,
            quotas_mb=[0.0, 4.0],
        )
        q4 = suite["by_quota"]["4"]
        # Exact trapezoid average (~1.96..2.04 MiB), NOT coarse rectangle (~3.20 MiB)!
        self.assertLess(abs(q4["l2m_avg_mb"] - 2.0), 0.15)
        val = suite["validation_at_compiled"]
        self.assertIsNotNone(val)
        self.assertLess(val["occ_mae_mb"], 0.05)
        self.assertGreater(val["occ_pearson_r"], 0.995)
        # Dead DDR store (ld == 0) must never be promoted
        self.assertEqual(q4["ddr_st_act_mb"], 2.0)

        # Verify 3D (sz1 > 1, s1 > 0) exact_live_occupancy marks both outer slices
        ev_3d = [
            (0.0, 2.0, True, 0, 512 * 1024, 1, 0, mib, "", 2, mib),
            (10.0, 12.0, False, 0, 512 * 1024, 1, 0, mib, "", 2, mib),
        ]
        occ_3d = acu.exact_live_occupancy(ev_3d, n_slots, 64, 20.0, is_l2m=True)
        # 2 slices * 0.5 MiB = 1.0 MiB live at t=5us (old 2D code would report only 0.5 MiB!)
        self.assertAlmostEqual(float(occ_3d[5]), 1.0, places=3)


class TestDebugFalseAndMacWaterfallUI(unittest.TestCase):
    def test_debug_false_effective_ops_3tier_waterfall_and_html_panel(self):
        import build_unified_html
        import mac_efficiency_waterfall as mew
        import parse_hwperf_inputs as phi

        with tempfile.TemporaryDirectory() as tmp:
            dec_path = os.path.join(tmp, "stripped_perf.json")
            stripped_doc = {
                "summary": {
                    "model info": {"BPU march": "nash-p"},
                    "performance": {
                        "latency (us)": 45747.1,
                        "latency (ms)": 45.75,
                        "BPU OPs per run (effective)": 570_256_810_368,
                        "original float ops": 570_256_810_368,
                    },
                    "DDR access data": {
                        "loaded bytes per run": 770_146_304,
                        "stored bytes per run": 170_508_288,
                        "l2 memory": 12_582_912,
                    },
                    "layer details": [],
                },
                "details": [[]],
            }
            with open(dec_path, "w", encoding="utf-8") as fh:
                json.dump(stripped_doc, fh)

            l1 = phi.build_l1_payload(
                hbm_key="w1_e1_demo",
                decoded_paths=[dec_path],
                chip="j6p",
                freq_hz=1_500_000_000,
            )
            self.assertAlmostEqual(l1["bpu_ops_effective"], 570_256_810_368.0, places=0)
            self.assertEqual(len(l1["segments"]), 1)
            self.assertAlmostEqual(l1["segments"][0]["ops_wholechip"], 570_256_810_368.0, places=0)

            # Inject 3-tier .bc breakdown (simulating post-convert I16F_CONV + I16W_CONV + INT8)
            tiers = {"int8": 478_615_000_000.0, "i16f": 140_109_100_000.0, "i16fw": 2_281_700_000.0}
            equiv_ops = tiers["int8"] + 2.0 * tiers["i16f"] + 4.0 * tiers["i16fw"]
            l1["segments"][0]["ops_by_tier_core"] = [tiers]
            l1["segments"][0]["ops_by_tier_wholechip"] = tiers
            l1["segments"][0]["equiv_int8_ops_core"] = [equiv_ops]
            l1["segments"][0]["equiv_int8_ops_wholechip"] = equiv_ops
            l1["equiv_int8_ops_wholechip"] = equiv_ops
            l1["ops_by_tier_wholechip"] = tiers

            l2_stripped = {
                "summary": {
                    "label": "w1_e1_demo",
                    "march": "nash-p",
                    "latency_us": 45747.1,
                    "latency_ms": 45.747,
                    "l1m_cap_mb": 8.0,
                    "l2m_cap_mb": 12.0,
                    "whole_chip_l2m_mb": 24.0,
                    "l1m_avg_mb": 3.09,
                    "l1m_avg_pct": 38.6,
                    "l1m_peak_mb": 6.66,
                    "l2m_avg_mb": 3.98,
                    "l2m_avg_pct": 33.2,
                    "l2m_peak_mb": 12.0,
                    "ddr_total_mb": 897.07,
                    "ddr_ld_total_mb": 734.46,
                    "ddr_ld_wt_mb": 444.27,
                    "ddr_ld_act_mb": 243.77,
                    "ddr_ld_in_mb": 46.42,
                    "ddr_st_total_mb": 162.61,
                    "ddr_st_act_mb": 144.20,
                    "ddr_st_out_mb": 18.41,
                    "l2m_ld_mb": 275.56,
                    "l2m_st_mb": 222.17,
                    "total_ops_g": 0.0,  # Simulate legacy zero ops_g on debug=False
                    "unit_busy_us": {"LOAD": 10976.9, "STORE": 3681.3, "TAE": 28992.0, "VAE": 21080.1, "VPU": 0.0, "TRANS": 9288.6, "AAE": 399.1},
                    "comp_busy_us": 36300.0,
                    "n_acu_insts": 263453,
                },
                "units": ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS", "AAE"],
                "seg_order": ["all (no debug_info)"],
                "bin_us": 4575,
                "n_bins": 10,
                "curves": {
                    "l1m_avg": [3.0] * 10,
                    "l1m_max": [6.5] * 10,
                    "l2m_avg": [4.0] * 10,
                    "l2m_max": [12.0] * 10,
                    "ddr_ld_wt": [10.0] * 10,
                    "ddr_ld_act": [5.0] * 10,
                    "ddr_ld_in": [1.0] * 10,
                    "ddr_st_act": [3.0] * 10,
                    "ddr_st_out": [0.4] * 10,
                    "l2m_ld": [6.0] * 10,
                    "l2m_st": [5.0] * 10,
                    "tops": [0.0] * 10,  # Legacy all-zero curve must be auto-backfilled!
                    "util_tae": [0.8, 0.7, 0.6, 0.9, 0.5, 0.0, 0.8, 0.7, 0.6, 0.7],
                    "util_vae": [0.4] * 10,
                    "util_load": [0.3] * 10,
                    "util_store": [0.1] * 10,
                    "util_comp": [0.85] * 10,
                },
                "segments": [
                    {
                        "seg": "all (no debug_info)",
                        "seg_idx": 0,
                        "t_start": 0.0,
                        "t_end": 45747.1,
                        "busy_us": 41615.8,
                        "tae_us": 28992.0,
                        "unit_us": {"TAE": 28992.0, "VAE": 21080.1, "LOAD": 10976.9, "STORE": 3681.3},
                        "ops_g": 0.0,
                        "tops": 0.0,
                    }
                ],
                "events": [
                    [2, 0, 0.0, 14000.0, 500],
                    [3, 0, 14002.0, 20000.0, 200],
                    [2, 0, 20005.0, 34997.0, 600],
                    [0, 0, 35000.0, 45747.1, 300],
                ],
            }

            wf = mew.analyze_mac_waterfall(l1, l2_stripped)
            wc = wf["whole_chip"]
            expected_ideal = (
                tiers["int8"] / 49.152e6 + tiers["i16f"] / 24.576e6 + tiers["i16fw"] / 12.288e6
            )
            self.assertAlmostEqual(wc["ideal_mac_us"], expected_ideal, places=2)
            self.assertAlmostEqual(wc["ideal_mac_us"], equiv_ops / 49.152e6, places=2)
            self.assertGreater(wc["effective_mac_util_pct"], 34.0)
            # Exact conservation: ideal + 4 loss factors == span_us
            conserved_sum = wc["effective_ideal_mac_us"] + sum(wc["factors_us"].values())
            self.assertAlmostEqual(conserved_sum, wc["span_us"], places=3)

            norm = build_unified_html._normalize_variant(
                {"key": "w1_e1_demo", "display": "E1 Demo", "l1": l1, "l2": l2_stripped}
            )
            self.assertAlmostEqual(norm["whole_tops_a"], 12.47, places=2)
            self.assertAlmostEqual(norm["equiv_int8_tops"], 16.79, places=2)
            self.assertGreater(max(norm["l2_curves"]["tops"]), 10.0)
            self.assertGreater(len(norm["tile_windows"]), 0)
            self.assertAlmostEqual(norm["mac_waterfall"]["whole_chip"]["effective_mac_util_pct"], 34.15, places=1)

            out_html = os.path.join(tmp, "wf_demo.html")
            build_unified_html.generate_all_in_one_html(
                variants=[{"key": "w1_e1_demo", "display": "E1 Demo", "l1": l1, "l2": l2_stripped}],
                title="Debug=False MAC Waterfall Demo",
                out_path=out_html,
            )
            with open(out_html, encoding="utf-8") as fh:
                html_str = fh.read()
            self.assertIn('id="macWfWrap"', html_str)
            self.assertIn("renderMacWaterfall()", html_str)
            self.assertIn('"effective_mac_util_pct":34.15', html_str)


def _pack_minimal_elf64(
    sections: list[tuple[str, int, int, bytes, int, int]],
    e_machine: int = 360,
) -> bytes:
    """Build a minimal valid little-endian ELF64 binary for unit-testing ELF/rela/symtab parsers.

    Each item in `sections` is `(name, sh_type, sh_addr, content_bytes, sh_link, sh_entsize)`.
    Section 0 is automatically emitted as SHT_NULL; `.shstrtab` is appended at the end.
    """
    import struct

    shstr_parts = [b"\x00"]
    sec_name_offs = []
    for name, *_ in sections:
        sec_name_offs.append(sum(len(p) for p in shstr_parts))
        shstr_parts.append(name.encode("utf-8") + b"\x00")
    shstr_name_off = sum(len(p) for p in shstr_parts)
    shstr_parts.append(b".shstrtab\x00")
    shstr_bytes = b"".join(shstr_parts)

    # ELF64 header = 64 bytes
    body = bytearray(64)
    sec_headers = []
    # Null section 0
    sec_headers.append(struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))

    for idx, ((_name, sh_type, sh_addr, data, sh_link, sh_entsize), name_off) in enumerate(
        zip(sections, sec_name_offs), start=1
    ):
        while len(body) % 8 != 0:
            body.append(0)
        off = len(body)
        body.extend(data)
        sec_headers.append(
            struct.pack(
                "<IIQQQQIIQQ",
                name_off,
                sh_type,
                0,
                sh_addr,
                off,
                len(data),
                sh_link,
                0,
                8,
                sh_entsize,
            )
        )

    while len(body) % 8 != 0:
        body.append(0)
    shstr_off = len(body)
    body.extend(shstr_bytes)
    sec_headers.append(
        struct.pack("<IIQQQQIIQQ", shstr_name_off, 3, 0, 0, shstr_off, len(shstr_bytes), 0, 0, 1, 0)
    )

    while len(body) % 8 != 0:
        body.append(0)
    e_shoff = len(body)
    for sh in sec_headers:
        body.extend(sh)

    shnum = len(sec_headers)
    shstrndx = shnum - 1
    elf_hdr = struct.pack(
        "<4sBBBBB7xHHIQQQIHHHHHH",
        b"\x7fELF",
        2,  # ELFCLASS64
        1,  # ELFDATA2LSB
        1,  # EV_CURRENT
        0,
        0,
        2,  # ET_EXEC
        e_machine,
        1,
        0,
        0,
        e_shoff,
        0,
        64,
        0,
        0,
        64,
        shnum,
        shstrndx,
    )
    body[:64] = elf_hdr
    return bytes(body)


class TestVpuDisasEngineAndZeroDebugEffectiveCompute(unittest.TestCase):
    def test_chip_specs_vpu_and_vae_peaks_scale_with_bpu_frequency(self):
        import chip_specs

        j6p = chip_specs.resolve_chip_spec("j6p")
        s6p = chip_specs.resolve_chip_spec("s6p")

        # J6P baseline: BPU=1.50 GHz, VPU=1.333 GHz, 2 VPU * 2 EE * 32 fp32 SIMD lanes (= 64 fp16 lanes/EE)
        self.assertIn("vpu_denom", j6p)
        self.assertAlmostEqual(j6p["vpu_freq_ghz"], 1.333, places=3)
        self.assertAlmostEqual(j6p["vpu_denom"]["fp16_fma_gops"], 682.5, delta=0.5)
        self.assertAlmostEqual(j6p["vpu_denom"]["fp16_alu_gops"], 341.25, delta=0.5)
        self.assertAlmostEqual(j6p["vpu_denom"]["fp32_alu_gops"], 170.62, delta=0.5)

        # S6P baseline: BPU=1.80 GHz, VPU=1.600 GHz -> 512 * 1.6 = 819.2 GFLOPS
        self.assertAlmostEqual(s6p["vpu_freq_ghz"], 1.600, places=3)
        self.assertAlmostEqual(s6p["vpu_denom"]["fp16_fma_gops"], 819.2, delta=0.5)
        self.assertAlmostEqual(s6p["vpu_denom"]["fp16_alu_gops"], 409.6, delta=0.5)
        self.assertAlmostEqual(s6p["vpu_denom"]["fp32_alu_gops"], 204.8, delta=0.5)

        # Boosted J6P (+10% BPU clock -> 1.65 GHz) scales VPU clock proportionally
        j6p_boost = chip_specs.resolve_chip_spec("j6p", freq_hz=1_650_000_000)
        self.assertAlmostEqual(
            j6p_boost["vpu_denom"]["fp16_fma_gops"],
            j6p["vpu_denom"]["fp16_fma_gops"] * 1.1,
            delta=0.8,
        )

    def test_pure_python_vpu_64bit_instruction_and_loop_decoder(self):
        import struct
        import vpu_disas_engine as vde

        # Construct a realistic Triton-inline 64-bit VPU instruction sequence with a backward loop:
        #   [0] mov %v1, %tid.x           : 0x00000201154008c1
        #   [1] mov %w0, %c3 (init=0)     : 0x000002e015400403
        #   [2] mov %v5, %w0              : 0x00000205154000e0
        #   [3] ld.l %v6, [%v3], 2        : (1<<53)|(32<<41)|(6<<32)|3 = 0x0020400600000003  (dn=1 -> 2 * 4B = 8B L1M read/lane)
        #   [4] fma.rn.fp16x2 %v7,...     : flag=3, op=6, pack=1 -> (3<<60)|(1<<45)|(6<<41) = 0x30002c0700000006 (4 FLOPs/lane)
        #   [5] add.rn.exp.fp16x2 %v7,... : flag=4, op=64, pack=1, is_sfu=1 -> (4<<60)|(64<<41)|(1<<31)|(1<<29) = 0x40008007a0000007 (2 ALU + 2 SFU = 4 FLOPs/lane)
        #   [6] st.l [%v2], %v7, 2        : (2<<53)|(33<<41)|(2<<32)|7 = 0x0040420200000007  (dn=2 -> 2 * 4B = 8B L1M store/lane)
        #   [7] add.s32 %v5, %v5, %c1     : 0x4000000500200805  (src0=%v5, src1=%c1 [1025 << 11 = 0x200800], step=CB[1]=2)
        #   [8] cmp.lt.setp.s32 %v8,%v5,%c2: 0x4300040801601005  (src0=%v5, src1=%c2 [1026 << 11 = 0x201000], limit=CB[2]=8 -> 4 iters!)
        #   [9] br %v0, -0x30 (back 6 insts -> target idx 3): flag=8, op_p2=1, off=-48 -> (8<<60)|(1<<30)|((-48)&0x3fffffff) = 0x800000007fffffd0
        #   [10] exit                     : 0x8c000000c0000000
        words = [
            0x00000201154008C1,
            0x000002E015400403,
            0x00000205154000E0,
            0x0020400600000003,
            0x30002C0700000006,
            0x40008007A0000007,
            0x0040420200000007,
            0x4000000500200805,
            0x4300040801601005,
            0x800000007FFFFFD0,
            0x8C000000C0000000,
        ]
        inst_bytes = struct.pack(f"<{len(words)}Q", *words)
        cb_map = {1: 2, 2: 8, 3: 0, 510: 4096, 511: 0}
        cfg_map = {
            0xF0003000: 6,    # warpSizeX = 64
            0xF0003004: 2 << 8,
            0xF0003020: 128,  # 128 threads total
            0xF0003024: 1,
            0xF0003028: 1,
            0xF0003030: 1,
            0xF0003034: 1,
            0xF0003038: 1,
        }
        profile = vde.estimate_vpu_kernel_profile(
            kernel_sym="_hb_net_vpu_inst_0",
            inst_bytes=inst_bytes,
            cb_map=cb_map,
            cfg_map=cfg_map,
        )
        self.assertEqual(profile["kernel_type"], "<triton_inline>")
        self.assertEqual(profile["loop_trip_count"], 4)
        # Per thread inside loop (4 iters):
        #   fma.fp16x2 (4) + add.exp.fp16x2 (4) + loop add.s32 (1) + cmp.lt (1) = 10 ops/iter -> 40 loop ops/thread
        #   ld.l 8B * 4 = 32B/thread * 128 threads = 4096 B; st.l 8B * 4 = 32B/thread * 128 = 4096 B
        self.assertGreaterEqual(profile["total_ops"], 128 * 4 * 8)
        self.assertEqual(profile["l1m_read_bytes"], 4096)
        self.assertEqual(profile["l1m_write_bytes"], 4096)
        self.assertEqual(profile["pointer_addrs"], [0, 4096])

        # Also verify quantized 3-pointer `safesoftmaxsi8split_2_32_32_2` (29 CB0 high args: 3 ptrs + 26 scalars)
        q_high_args = [
            6901248, 5448448, 6312960,       # 3 L1M pointers (out_hi, out_lo, in)
            1, 1, 48, 32, 1, 64,             # tensor size: batch=48, aligned_reduce=32*64=2048
            0, 0, 1024, 32, 32, 1,           # strides
            1, 1, 8, 2, 1, 32,               # num threads
            0, 0, 3, 1, 0, 5,                # log2 num threads
            2035,                            # scalars[24]: originalReduceSize = 2035
            0x47000000,                      # scalars[25]: bitcasted float out_scale (32768.0)
        ]
        q_cb = {511 - i: v for i, v in enumerate(q_high_args)}
        q_prof = vde.estimate_vpu_kernel_profile(
            kernel_sym="_hb_net_vpu_inst_1320_safesoftmaxsi8split_2_32_32_2",
            inst_bytes=b"",
            cb_map=q_cb,
            cfg_map=cfg_map,
        )
        self.assertEqual(q_prof["elements"], 48 * 2035)
        self.assertEqual(q_prof["total_ops"], 48 * 2035 * 8)
        self.assertEqual(q_prof["pointer_addrs"], [6901248, 5448448, 6312960])

    def test_acu_vae_64bit_op_and_tensor_size_decoder(self):
        import vpu_disas_engine as vde

        # Build 3 ACU 64-bit words for Vae0 (eng=7):
        #   1) Set foutSize (reg_idx=0x02): H=16 (15), W=32 (31), C=64 (63) -> 16*32*64 = 32,768 elems
        #   2) Set repeatInfo (reg_idx=0x04): rep=2 at bits[31:16]
        #   3) Trigger (sub=5, go=1) writing VaeCfg (reg_idx=0x10): func=1 (Eltwise), op=3 (MULADD -> 2 ops/elem)
        # Expected ops = 32,768 * 2 (rep) * 2 (MULADD) = 131,072 ops!
        def acu_word(eng: int, sub: int, reg_idx: int, val52: int) -> int:
            # reg_idx = ((sub & 3_or_reg_hi) << 4) | hi_nib; note in ACU encoding:
            # when sub != 5: sub = reg_idx >> 4, b6_hi = reg_idx & 0xF
            #Wait: in acu_disas_engine: b7 = (eng << 3) | sub; reg_idx = (sub << 4) | (b6 >> 4).
            # Wait! When sub == 5 (trigger!), what is reg_idx? Let's verify how ACU trigger word encodes VaeCfg!
            return ((eng & 0x1F) << 59) | ((sub & 0x7) << 56) | ((reg_idx & 0xF) << 52) | (val52 & ((1 << 52) - 1))

        fout_val = (15) | (31 << 16) | (63 << 32)
        rep_val = 2 << 16
        cfg_val = (1 << 36) | (3 << 32)  # func=1, op=3 (MULADD)
        words = [
            acu_word(7, 0, 0x02, fout_val),  # reg 0x02 = foutSize
            acu_word(7, 0, 0x04, rep_val),   # reg 0x04 = repeatInfo
            acu_word(7, 1, 0x00, cfg_val),   # reg 0x10 = VaeCfg
            acu_word(7, 5, 0x00, cfg_val),   # trigger Vae0!
        ]
        res = vde.decode_acu_vae_triggers_words(words)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["engine"], "Vae0")
        self.assertEqual(res[0]["elements"], 16 * 32 * 64 * 2)
        self.assertEqual(res[0]["ops"], 16 * 32 * 64 * 2 * 2)

    def test_end_to_end_debug_false_hbm_recovers_vpu_busy_gops_and_single_axis_html(self):
        import struct
        import build_unified_html
        import extract_mem_occupancy as emo

        # Build a synthetic stripped (debug=False, NO .horizon.debug_info, empty details=[[]]) HBM
        # containing both .horizon.acu_elf (1 Tae0 trigger + 1 Ipb32Vpu DESC1/TRIG for Vpu0 + 1 for Vpu1)
        # and .horizon.vpu_elf (rmsnormheadf16_4_128 + safesoftmaxf16_2_32_36_2)!
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Build .horizon.vpu_elf
            # Kernel 0: rmsnormheadf16_4_128 (batch=32, alignedR=256, actualR=256 -> 8192 elems * 6 ops = 49,152 ops)
            # CB0: [511]=0 (out L1M), [510]=16384 (in L1M), [509]=32768 (gamma L1M),
            #      followed by 10 head-op scalars at [508..499]: batch=32, alignedR=256, rcp, eps, actualR=256, stride=512, lb=4, lr=128, 2, 7
            cb0_pairs = [
                (0xF0016000 + 511 * 4, 0),
                (0xF0016000 + 510 * 4, 16384),
                (0xF0016000 + 509 * 4, 32768),
                (0xF0016000 + 508 * 4, 32),
                (0xF0016000 + 507 * 4, 256),
                (0xF0016000 + 506 * 4, 0x3B800000),
                (0xF0016000 + 505 * 4, 0x3727C5AC),
                (0xF0016000 + 504 * 4, 256),
                (0xF0016000 + 503 * 4, 512),
                (0xF0016000 + 502 * 4, 4),
                (0xF0016000 + 501 * 4, 128),
                (0xF0016000 + 500 * 4, 2),
                (0xF0016000 + 499 * 4, 7),
                (0xF0003000, 6),
                (0xF0003020, 128),
                (0xF0003024, 4),
                (0xF0003028, 1),
            ]
            cmd0_bytes = b"".join(struct.pack("<II", k, v) for k, v in cb0_pairs)
            inst0_bytes = struct.pack("<2Q", 0x30002C0100000001, 0x8C000000C0000000)

            # Kernel 1: Triton inline on Vpu1 (workgroup=256, no loop, 2 fp16x2 FMAs = 8 FLOPs/lane * 256 = 2048 ops)
            cb1_pairs = [
                (0xF0016000 + 511 * 4, 65536),
                (0xF0016000 + 510 * 4, 81920),
                (0xF0003000, 6),
                (0xF0003020, 256),
                (0xF0003024, 1),
                (0xF0003028, 1),
            ]
            cmd1_bytes = b"".join(struct.pack("<II", k, v) for k, v in cb1_pairs)
            inst1_bytes = struct.pack(
                "<5Q",
                0x0020400200000001,  # ld.l 8B
                0x30002C0300000002,  # fma.fp16x2 (4 FLOPs)
                0x30002C0300000003,  # fma.fp16x2 (4 FLOPs)
                0x0040420100000003,  # st.l 8B
                0x8C000000C0000000,  # exit
            )

            vpu_text = cmd0_bytes + cmd1_bytes + inst0_bytes + inst1_bytes
            off_cmd0 = 0
            off_cmd1 = len(cmd0_bytes)
            off_inst0 = off_cmd1 + len(cmd1_bytes)
            off_inst1 = off_inst0 + len(inst0_bytes)

            v_strs = [
                b"\x00",
                b"_hb_g_vpu_task_command_0\x00",
                b"_hb_g_vpu_task_command_1\x00",
                b"_hb_g_vpu_inst_0_rmsnormheadf16_4_128\x00",
                b"_hb_g_vpu_inst_1\x00",
            ]
            v_str_offs = []
            acc = 0
            for s in v_strs:
                v_str_offs.append(acc)
                acc += len(s)
            v_strtab = b"".join(v_strs)

            def elf_sym(name_off: int, info: int, val: int, sz: int) -> bytes:
                return struct.pack("<IBBHQQ", name_off, info, 0, 1, val, sz)

            v_symtab = b"".join([
                elf_sym(0, 0, 0, 0),
                elf_sym(v_str_offs[1], 0x11, off_cmd0, len(cmd0_bytes)),
                elf_sym(v_str_offs[2], 0x11, off_cmd1, len(cmd1_bytes)),
                elf_sym(v_str_offs[3], 0x12, off_inst0, len(inst0_bytes)),
                elf_sym(v_str_offs[4], 0x12, off_inst1, len(inst1_bytes)),
            ])
            # .rela.dyn mapping cmd0->sym3 (inst0) and cmd1->sym4 (inst1) with r_type=2 (R_VPU_PROGRAM_START)
            v_rela = struct.pack("<QQq", off_cmd0, (3 << 32) | 2, 0) + struct.pack(
                "<QQq", off_cmd1, (4 << 32) | 2, 0
            )
            vpu_elf = _pack_minimal_elf64(
                [
                    (".text", 1, 0, vpu_text, 0, 0),
                    (".strtab", 3, 0, v_strtab, 0, 0),
                    (".symtab", 2, 0, v_symtab, 2, 24),
                    (".rela.dyn", 4, 0, v_rela, 3, 24),
                ],
                e_machine=360,
            )

            # 2. Build .horizon.acu_elf (1 funcCall_0 with: 1 Tae0 trigger + Ipb32Vpu Vpu0 + Ipb32Vpu Vpu1)
            def ipb32_vpu(sel: int, byte_addr: int, data: int) -> int:
                return (31 << 59) | (12 << 52) | ((sel & 0xF) << 48) | (((byte_addr // 4) & 0x7FFF) << 32) | (data & 0xFFFFFFFF)

            tae_trig = (4 << 59) | (5 << 56)  # Tae0 trigger
            acu_words = [
                tae_trig,
                ipb32_vpu(1, 0x04, 0),  # word 1 (vaddr 8): Vpu0 slot 0 DESC1 -> rela to _hb_g_vpu_task_command_0
                ipb32_vpu(1, 0x100, 1), # word 2: Vpu0 slot 0 TRIG
                ipb32_vpu(2, 0x04, 0),  # word 3 (vaddr 24): Vpu1 slot 0 DESC1 -> rela to _hb_g_vpu_task_command_1
                ipb32_vpu(2, 0x100, 1), # word 4: Vpu1 slot 0 TRIG
                tae_trig,               # word 5: 2nd Tae0 [90..100us] so total trace span = 100000 ticks = 100.0 us
            ]
            acu_text = struct.pack(f"<{len(acu_words)}Q", *acu_words)
            # Separate .dynsym (linked by .rela.dyn) vs .symtab (with extra static constant_* symbols
            # shifting indices) to reproduce real HBDK linker layout!
            dyn_strs = [b"\x00", b"_hb_g_vpu_task_command_0\x00", b"_hb_g_vpu_task_command_1\x00"]
            dyn_offs = [0, len(dyn_strs[0]), len(dyn_strs[0]) + len(dyn_strs[1])]
            a_dynstr = b"".join(dyn_strs)
            a_dynsym = b"".join([
                elf_sym(0, 0, 0, 0),
                elf_sym(dyn_offs[1], 0x10, 0, 0),
                elf_sym(dyn_offs[2], 0x10, 0, 0),
            ])
            a_strs = [
                b"\x00",
                b"_hb_const_0\x00",
                b"_hb_const_1\x00",
                b"funcCall_0\x00",
            ]
            a_offs = []
            acc = 0
            for s in a_strs:
                a_offs.append(acc)
                acc += len(s)
            a_strtab = b"".join(a_strs)
            a_symtab = b"".join([
                elf_sym(0, 0, 0, 0),
                elf_sym(a_offs[1], 0x11, 0, 64),
                elf_sym(a_offs[2], 0x11, 64, 64),
                elf_sym(a_offs[3], 0x12, 0, len(acu_text)),
            ])
            # Section indices (1-based after null section 0):
            #   1: .text, 2: .dynstr, 3: .dynsym (sh_link=2), 4: .rela.dyn (sh_link=3 -> .dynsym!),
            #   5: .strtab, 6: .symtab (sh_link=5)
            a_rela = struct.pack("<QQq", 8, (1 << 32) | 9, 0) + struct.pack("<QQq", 24, (2 << 32) | 9, 0)
            acu_elf = _pack_minimal_elf64(
                [
                    (".text", 1, 0, acu_text, 0, 0),
                    (".dynstr", 3, 0, a_dynstr, 0, 0),
                    (".dynsym", 11, 0, a_dynsym, 2, 24),
                    (".rela.dyn", 4, 0, a_rela, 3, 24),
                    (".strtab", 3, 0, a_strtab, 0, 0),
                    (".symtab", 2, 0, a_symtab, 5, 24),
                ],
                e_machine=361,
            )

            top_hbm = _pack_minimal_elf64(
                [
                    (".horizon.acu_elf", 1, 0, acu_elf, 0, 0),
                    (".horizon.vpu_elf", 1, 0, vpu_elf, 0, 0),
                ],
                e_machine=0,
            )
            hbm_path = os.path.join(tmp, "stripped_vpu.hbm")
            with open(hbm_path, "wb") as fh:
                fh.write(top_hbm)

            # 3. Mock hbrt4-disas script (1 task, empty registers)
            fake_disas = os.path.join(tmp, "mock_disas.sh")
            with open(fake_disas, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/sh\necho 'core_id: 0'\necho '[tasks]:'\necho 'key: Instruction; funcCall_0'\n")
            os.chmod(fake_disas, 0o755)

            # 4. Build .core_0.log (1000 ticks/us): Tae0 [0..40us], Vpu0 [40..80us], Vpu1 [50..90us], Store0 [90..100us]
            # Union VPU busy = [40..90us] = 50.0 us!
            log_path = os.path.join(tmp, "run.core_0.log")
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("ReportJobId130 0\n")
                fh.write("Tae0Start 0\nTae0End 40000\n")
                fh.write("Vpu0Start 40000\nVpu1Start 50000\n")
                fh.write("Vpu0End 80000\nVpu1End 90000\n")
                fh.write("Tae0Start 90000\nTae0End 100000\n")

            # 5. Build stripped perf.json (details = [[]] -> completely empty!)
            pj_path = os.path.join(tmp, "perf.json")
            with open(pj_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "summary": {
                            "model info": {"BPU march": "nash-p"},
                            "performance": {
                                "latency (us)": 100.0,
                                "latency (ms)": 0.1,
                                "BPU OPs per run (effective)": 400_000_000,
                            },
                            "DDR access data": {
                                "DDR loaded bytes per run": 0,
                                "DDR stored bytes per run": 0,
                                "L2M loaded bytes per run": 0,
                                "L2M stored bytes per run": 0,
                                "l2 memory": 0,
                            },
                            "layer details": [],
                        },
                        "details": [[]],
                    },
                    fh,
                )

            occ = emo.extract_core_occupancy(
                hbm_path=hbm_path,
                hwperf_log_path=log_path,
                perf_json_path=pj_path,
                label="stripped_vpu_test",
                disas_bin=fake_disas,
                bin_us=10,
            )
            s = occ["summary"]
            # VPU busy time MUST be recovered from Vpu0 U Vpu1 = 50.0 us even when details=[[]]!
            self.assertAlmostEqual(s["vpu_busy_us"], 50.0, places=1)
            self.assertAlmostEqual(s["unit_busy_us"]["VPU"], 50.0, places=1)
            self.assertEqual(s["vpu_launches"], 2)
            # VPU ops = 49,152 (rmsnormheadf16) + 2,048 (triton fma) = 51,200 ops
            self.assertGreaterEqual(s["vpu_ops_m"], 0.05)
            self.assertGreater(s["vpu_active_gops"], 0.9)
            self.assertEqual(len(occ["vpu_breakdown"]), 2)
            self.assertIn("util_vpu", occ["curves"])
            self.assertIn("vpu_gops", occ["curves"])
            self.assertGreater(max(occ["curves"]["vpu_gops"]), 0.5)
            self.assertGreater(max(occ["curves"]["util_vpu"]), 0.9)

            # Verify unified HTML renders single-axis compute mode switcher + VPU kernel breakdown table
            out_html = os.path.join(tmp, "vpu_report.html")
            build_unified_html.generate_all_in_one_html(
                variants=[{"key": "vpu_demo", "display": "Stripped VPU Demo", "l1": None, "l2": occ}],
                title="VPU Disassembly Compute Report",
                out_path=out_html,
            )
            with open(out_html, encoding="utf-8") as fh:
                html_txt = fh.read()
            self.assertIn("compChartMode", html_txt)
            self.assertIn("vpuKernelTable", html_txt)
            self.assertIn("rmsnormheadf16_4_128", html_txt)


class TestJ6mHardwareIsolationAndGuards(unittest.TestCase):
    def test_l2m_whatif_simulator_disables_for_no_l2m_chip(self):
        import l2m_whatif_simulator as l2s

        self.assertEqual(l2s._default_whatif_quotas(0.0, 0.0, None), [0.0])
        res = l2s.build_l2m_whatif_suite(
            {},
            reg_sizes={},
            compiled_l2m_mb=0.0,
            whole_chip_l2m_mb=0.0,
            latency_us=100.0,
            bin_us=10,
            n_bins=10,
            non_heap_ddr_bytes=0.0,
            actual_l2m_bytes=0.0,
        )
        self.assertFalse(res["supported"])
        self.assertEqual(res["whole_chip_l2m_mb"], 0.0)
        self.assertEqual(res["quotas_mb"], [0.0])
        self.assertEqual(res["sweep_rows"], [])
        self.assertEqual(res["results_by_quota"], {})

    def test_vpu_disas_engine_respects_6mb_l1m_limit(self):
        import vpu_disas_engine as vde

        cfg_map = {
            0xF0003000: 6,
            0xF0003020: 128,
            0xF0003024: 1,
            0xF0003028: 1,
        }
        # Built-in kernel: pointer 7 MiB should be filtered out under 6 MiB limit, kept under 8 MiB
        in_6m = 5 * 1024 * 1024
        in_7m = 7 * 1024 * 1024
        high_args = [in_6m, in_7m] + [1, 1, 48, 32, 1, 64, 0, 0, 1024, 32, 32, 1, 1, 1, 8, 2, 1, 32, 0, 0, 3, 1, 0, 5, 2035]
        cb_map = {511 - i: v for i, v in enumerate(high_args)}
        p_j6m = vde.estimate_vpu_kernel_profile(
            kernel_sym="_hb_net_vpu_inst_1_safesoftmaxf16_2_32_32_2",
            inst_bytes=b"",
            cb_map=cb_map,
            cfg_map=cfg_map,
            l1m_max_bytes=6 * 1024 * 1024,
        )
        self.assertEqual(p_j6m["pointer_addrs"], [in_6m])
        p_j6p = vde.estimate_vpu_kernel_profile(
            kernel_sym="_hb_net_vpu_inst_1_safesoftmaxf16_2_32_32_2",
            inst_bytes=b"",
            cb_map=cb_map,
            cfg_map=cfg_map,
        )
        self.assertEqual(p_j6p["pointer_addrs"], [in_6m, in_7m])

        # Triton inline fallback path also respects l1m_max_bytes
        cb_triton = {511: 4 * 1024 * 1024, 510: 6 * 1024 * 1024 + 4096}
        t_j6m = vde.estimate_vpu_kernel_profile(
            kernel_sym="_hb_net_vpu_inst_2",
            inst_bytes=b"",
            cb_map=cb_triton,
            cfg_map=cfg_map,
            l1m_max_bytes=6 * 1024 * 1024,
        )
        self.assertEqual(t_j6m["pointer_addrs"], [4 * 1024 * 1024])

    def test_extract_mem_occupancy_j6m_3vae_broadcast_and_no_l2m_whatif(self):
        import struct
        import build_unified_html
        import extract_mem_occupancy as emo

        def acu_word(eng: int, sub: int, reg_idx: int, val52: int) -> int:
            return ((eng & 0x1F) << 59) | ((sub & 0x7) << 56) | ((reg_idx & 0xF) << 52) | (val52 & ((1 << 52) - 1))

        with tempfile.TemporaryDirectory() as tmp:
            # Broadcast VAE trigger (eng=29): foutSize 4x4x8 = 128 elems, MULADD (2 ops/elem), 3 VAEs -> 768 ops
            fout_val = 3 | (3 << 16) | (7 << 32)
            cfg_val = (1 << 36) | (3 << 32)
            acu_words = [
                acu_word(29, 0, 0x02, fout_val),
                acu_word(29, 1, 0x00, cfg_val),
                acu_word(29, 5, 0x00, cfg_val),
            ]
            acu_text = struct.pack(f"<{len(acu_words)}Q", *acu_words)

            def elf_sym(name_off: int, info: int, val: int, sz: int) -> bytes:
                return struct.pack("<IBBHQQ", name_off, info, 0, 1, val, sz)

            a_strtab = b"\x00funcCall_0\x00"
            a_symtab = elf_sym(0, 0, 0, 0) + elf_sym(1, 0x12, 0, len(acu_text))
            acu_elf = _pack_minimal_elf64(
                [
                    (".text", 1, 0, acu_text, 0, 0),
                    (".strtab", 3, 0, a_strtab, 0, 0),
                    (".symtab", 2, 0, a_symtab, 2, 24),
                ],
                e_machine=361,
            )
            top_hbm = _pack_minimal_elf64([(".horizon.acu_elf", 1, 0, acu_elf, 0, 0)], e_machine=0)
            hbm_path = os.path.join(tmp, "j6m_3vae.hbm")
            with open(hbm_path, "wb") as fh:
                fh.write(top_hbm)

            fake_disas = os.path.join(tmp, "mock_disas.sh")
            with open(fake_disas, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/sh\necho 'core_id: 0'\necho '[tasks]:'\necho 'key: Instruction; funcCall_0'\n")
            os.chmod(fake_disas, 0o755)

            # Only Vae0, Vae1, Vae2 events in log (NO Vae3 or Vae4!)
            log_path = os.path.join(tmp, "j6m.core_0.log")
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("ReportJobId130 0\n")
                fh.write("Vae0Start 1000\nVae1Start 1000\nVae2Start 1000\n")
                fh.write("Vae0End 5000\nVae1End 5000\nVae2End 5000\n")

            pj_path = os.path.join(tmp, "perf.json")
            with open(pj_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "summary": {
                            "model info": {"BPU march": "nash-m"},
                            "performance": {"latency (us)": 5.0, "latency (ms)": 0.005},
                            "DDR access data": {
                                "DDR loaded bytes per run": 0,
                                "DDR stored bytes per run": 0,
                                "L2M loaded bytes per run": 0,
                                "L2M stored bytes per run": 0,
                                "l2 memory": 0,
                            },
                            "layer details": [],
                        },
                        "details": [[]],
                    },
                    fh,
                )

            occ = emo.extract_core_occupancy(
                hbm_path=hbm_path,
                hwperf_log_path=log_path,
                perf_json_path=pj_path,
                label="j6m_3vae_test",
                disas_bin=fake_disas,
                bin_us=2,
            )
            s = occ["summary"]
            self.assertEqual(s["num_cores"], 1)
            self.assertEqual(s["bpu_arch"], "B30GA")
            self.assertEqual(s["internal_march"], "b30g2")
            self.assertEqual(s["vae_engines_per_core"], 3)
            self.assertEqual(s["tae_engines_per_core"], 3)
            self.assertEqual(s["aae_engines_per_core"], 3)
            self.assertAlmostEqual(s["ddr_qos_per_core_gbps"], 40.0)
            self.assertAlmostEqual(s["cmn_bus_peak_gbps"], 52.8)
            # 128 elems * 2 ops/elem * 3 VAEs = 768 ops -> active over 4 us = 0.192 GOPS -> 0.19 (NOT 5x = 0.32!)
            self.assertAlmostEqual(s["vae_active_gops"], 0.19, places=2)
            self.assertAlmostEqual(s["vae_whole_gops"], round(768 / (5.0 * 1e3), 2), places=2)
            self.assertFalse(occ["l2m_whatif"]["supported"])
            self.assertEqual(occ["l2m_whatif"]["whole_chip_l2m_mb"], 0.0)

            out_html = os.path.join(tmp, "j6m_report.html")
            build_unified_html.generate_all_in_one_html(
                variants=[{"key": "j6m_3vae", "display": "J6M 3-VAE", "l1": None, "l2": occ}],
                title="J6M Report",
                out_path=out_html,
            )
            with open(out_html, encoding="utf-8") as fh:
                html_txt = fh.read()
            self.assertIn("物理无 L2M", html_txt)
            self.assertIn('"supported":false', html_txt)
            self.assertNotIn("341.3", html_txt)
            self.assertIn("170.6", html_txt)

    def test_board_bench_syntax_and_idle_once_single_core(self):
        import subprocess

        bench_path = os.path.join(SCRIPTS_DIR, "board_bench.sh")
        chk = subprocess.run(["bash", "-n", bench_path], capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)

        with open(bench_path, encoding="utf-8") as fh:
            txt = fh.read()
        self.assertNotIn("for i in 0 1 2 3;", txt)
        self.assertIn("for b in /sys/devices/system/bpu/bpu*;", txt)
        self.assertIn("BOARD_NUM_CORES", txt)
        # J6M Matrix V1.1 runs BusyBox: forbid GNU-only `date +%s%N` and `find ... -delete`
        self.assertNotIn("date +%s%N", txt)
        self.assertNotIn("-delete", txt)

        # Verify idle_once.sh snippet works cleanly when only bpu0 exists
        with tempfile.TemporaryDirectory() as tmp:
            bpu0 = os.path.join(tmp, "bpu0")
            os.makedirs(bpu0)
            with open(os.path.join(bpu0, "ratio"), "w", encoding="utf-8") as fh:
                fh.write("0\n")
            with open(os.path.join(bpu0, "users"), "w", encoding="utf-8") as fh:
                fh.write("pid ratio\n")
            snippet = (
                'busy=""; us=""; '
                f'for b in "{tmp}"/bpu*; do '
                '[ -d "$b" ] || continue; bname=$(basename "$b"); '
                'r=$(cat "$b/ratio" 2>/dev/null); [ -z "$r" ] || [ "$r" = "0" ] || busy="$busy ${bname}.ratio=$r"; '
                'u=$(awk \'$1 ~ /^[0-9]+$/ {print $1":"$2}\' "$b/users" 2>/dev/null | tr \'\\n\' \' \'); '
                'us="$us ${bname}[${u% }]"; done; '
                'if [ -z "$busy" ]; then echo "IDLE users=$us"; else echo "BUSY$busy"; fi'
            )
            res = subprocess.run(["sh", "-c", snippet], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue(res.stdout.startswith("IDLE users= bpu0[]"), msg=res.stdout)

    def test_board_pool_export_j6m_fields_and_runtime(self):
        import board_pool
        import chip_specs

        j6m_boards = chip_specs.list_boards(chip="j6m")
        entries = board_pool.build_agent_opt_boards(j6m_boards)
        self.assertEqual(len(entries), 3)
        for e in entries:
            self.assertEqual(e["remote_runtime"], "/map/oe-skill-test/track_b_board")
            self.assertEqual(e["chip"], "j6m")
            self.assertEqual(e["max_cores"], 1)
            self.assertAlmostEqual(e["ion_carveout_gb"], 1.62, places=2)
        yaml_txt = board_pool._format_yaml_boards(entries)
        self.assertIn("remote_runtime: /map/oe-skill-test/track_b_board", yaml_txt)
        self.assertIn("chip: j6m", yaml_txt)
        self.assertIn("max_cores: 1", yaml_txt)

        # J6P export keeps /data/track_b_board and does not add J6M-only fields
        j6p_entries = board_pool.build_agent_opt_boards(chip_specs.list_boards(chip="j6p")[:1])
        self.assertEqual(j6p_entries[0]["remote_runtime"], "/data/track_b_board")
        self.assertNotIn("chip", j6p_entries[0])

    def test_board_pool_export_j6h_fields_and_runtime(self):
        import board_pool
        import chip_specs

        j6h_boards = chip_specs.list_boards(chip="j6h")
        self.assertEqual(
            [b["board_ip"] for b in j6h_boards],
            ["10.103.43.130", "10.64.32.133", "10.103.43.129"],
        )
        entries = board_pool.build_agent_opt_boards(j6h_boards)
        self.assertEqual(len(entries), 3)
        for e in entries:
            self.assertEqual(e["remote_runtime"], "/map/oe-skill-test/track_b_board")
            self.assertEqual(e["remote_tmp_root"], "/map/oe-skill-test/hbdk_agent_opt_board")
            self.assertEqual(e["chip"], "j6h")
            self.assertEqual(e["max_cores"], 3)
            self.assertAlmostEqual(e["ion_carveout_gb"], 2.0, places=2)
        yaml_txt = board_pool._format_yaml_boards(entries)
        self.assertIn("remote_runtime: /map/oe-skill-test/track_b_board", yaml_txt)
        self.assertIn("chip: j6h", yaml_txt)
        self.assertIn("max_cores: 3", yaml_txt)
        self.assertIn("ion_gb: 2.0", yaml_txt)

    def test_b30ga_sub7_ldst_go_trigger_and_decode_vae_n3(self):
        import struct
        import extract_mem_occupancy as emo
        import vpu_disas_engine as vde

        def acu_word(eng: int, sub: int, reg_idx: int, val52: int) -> int:
            return ((eng & 0x1F) << 59) | ((sub & 0x7) << 56) | ((reg_idx & 0xF) << 52) | (val52 & ((1 << 52) - 1))

        # Verify decode_acu_vae_triggers_words parameterizes n_vae=3 vs default 5
        fout_val = 3 | (3 << 16) | (7 << 32)  # 4*4*8 = 128 elems
        cfg_val = (1 << 36) | (3 << 32)  # MULADD = 2 ops/elem
        bcast_words = [
            acu_word(29, 0, 0x02, fout_val),
            acu_word(29, 1, 0x00, cfg_val),
            acu_word(29, 5, 0x00, cfg_val),
        ]
        tr_j6m = vde.decode_acu_vae_triggers_words(bcast_words, n_vae=3)
        tr_j6p = vde.decode_acu_vae_triggers_words(bcast_words)
        self.assertEqual(tr_j6m[0]["ops"], 128 * 2 * 3)
        self.assertEqual(tr_j6p[0]["ops"], 128 * 2 * 5)

        # Verify B30GA Load0 (eng=8) and Store0 (eng=10) GO triggers encoded with sub=7 (B30AcuOpDummy)
        with tempfile.TemporaryDirectory() as tmp:
            # Load0: reg 0x12 (inner=32B -> 0<<32, sz0=1->0, sz1=1->0 => 32B), reg 0x18 (gpr=0), then bank3+GO (sub=7)
            # Store0: reg 0x12 (32B), reg 0x18 (gpr=1), then bank3+GO (sub=7)
            acu_words = [
                acu_word(8, 1, 0x02, 0),
                acu_word(8, 1, 0x08, 0),
                acu_word(8, 7, 0x00, 1),
                acu_word(10, 1, 0x02, 0),
                acu_word(10, 1, 0x08, 1 << 32),
                acu_word(10, 7, 0x00, 1),
            ]
            acu_text = struct.pack(f"<{len(acu_words)}Q", *acu_words)

            def elf_sym(name_off: int, info: int, val: int, sz: int) -> bytes:
                return struct.pack("<IBBHQQ", name_off, info, 0, 1, val, sz)

            a_strtab = b"\x00funcCall_0\x00"
            a_symtab = elf_sym(0, 0, 0, 0) + elf_sym(1, 0x12, 0, len(acu_text))
            acu_elf = _pack_minimal_elf64(
                [
                    (".text", 1, 0, acu_text, 0, 0),
                    (".strtab", 3, 0, a_strtab, 0, 0),
                    (".symtab", 2, 0, a_symtab, 2, 24),
                ],
                e_machine=361,
            )
            top_hbm = _pack_minimal_elf64([(".horizon.acu_elf", 1, 0, acu_elf, 0, 0)], e_machine=0)
            hbm_path = os.path.join(tmp, "j6m_sub7.hbm")
            with open(hbm_path, "wb") as fh:
                fh.write(top_hbm)

            fake_disas = os.path.join(tmp, "mock_disas.sh")
            with open(fake_disas, "w", encoding="utf-8") as fh:
                fh.write(
                    "#!/bin/sh\n"
                    "echo 'core_id: 0'\n"
                    "echo 'key: Input; location: Ddr; reg_id: 0; name: region_0; size: 4096'\n"
                    "echo 'key: Output; location: Ddr; reg_id: 1; name: region_1; size: 4096'\n"
                    "echo '[tasks]:'\n"
                    "echo 'key: Instruction; funcCall_0'\n"
                )
            os.chmod(fake_disas, 0o755)

            perf_path = os.path.join(tmp, "perf.json")
            with open(perf_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "summary": {
                            "model info": {"BPU march": "nash-m"},
                            "performance": {"latency (us)": 20.0, "latency (ms)": 0.02},
                            "DDR access data": {
                                "DDR loaded bytes per run": 32,
                                "DDR stored bytes per run": 32,
                                "L2M loaded bytes per run": 0,
                                "L2M stored bytes per run": 0,
                                "l2 memory": 0,
                            },
                            "layer details": [],
                        },
                        "details": [[]],
                    },
                    fh,
                )

            log_path = os.path.join(tmp, "j6m_sub7.core_0.log")
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("ReportJobId130 0\n")
                fh.write("Load0Start 1000\nLoad0End 5000\n")
                fh.write("Store0Start 10000\nStore0End 15000\n")

            res = emo.extract_core_occupancy(
                hbm_path=hbm_path,
                perf_json_path=perf_path,
                hwperf_log_path=log_path,
                label="j6m_sub7_test",
                disas_bin=fake_disas,
                bin_us=5,
            )
            self.assertEqual(res["selfcheck"]["engine_alignment_mismatches"], {})
            self.assertEqual(res["selfcheck"]["ddr_load_diff_bytes"], 0)
            self.assertEqual(res["selfcheck"]["ddr_store_diff_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
