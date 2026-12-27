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

    def test_seven_boards_inventory_and_pool_ranking(self):
        import board_pool
        import chip_specs

        b_ded = chip_specs.resolve_board_config("10.64.61.147")
        b_lrg = chip_specs.resolve_board_config("10.68.6.101")
        b_sh_j = chip_specs.resolve_board_config("10.64.61.25")
        b_sh_s = chip_specs.resolve_board_config("10.103.122.120")
        b_m1 = chip_specs.resolve_board_config("10.64.32.229")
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

        for nb in (b_m1, b_xl, b_m2):
            self.assertEqual(nb["chip_key"], "j6p")
            self.assertFalse(nb["is_shared"])
            self.assertEqual(nb["workdir"], "/map/oe-skill-test")
        self.assertAlmostEqual(b_xl["ion_carveout_gb"], 16.0)

        # Verify pure ranking honors pool priority:
        #   - Even when legacy 5G-NIC 10.68.6.101 is IDLE with ample disk, regular models (<2G)
        #     still prefer new Matrix B 10.64.32.229 -> .115 -> .232 before .101 -> .147.
        #   - Large models (>2G) prefer highest ION free: .115 (16G) -> .101 (5.79G).
        #   - Boards with low root_free_gb (<0.5G) or overheating (>85C) are excluded automatically.
        mock_statuses = [
            {"name": "j6p-32-229", "board_ip": "10.64.32.229", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 23.0, "root_free_gb": 8.8, "nic_speed_mbps": 1000, "priority": 10, "pool_rank": 0, "max_temp_c": 30.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-32-115", "board_ip": "10.64.32.115", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 16.0, "disk_free_gb": 20.0, "root_free_gb": 4.9, "nic_speed_mbps": 100, "priority": 20, "pool_rank": 1, "max_temp_c": 33.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-32-232", "board_ip": "10.64.32.232", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 23.0, "root_free_gb": 9.2, "nic_speed_mbps": 100, "priority": 30, "pool_rank": 2, "max_temp_c": 30.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-6-101", "board_ip": "10.68.6.101", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 5.79, "disk_free_gb": 30.0, "root_free_gb": 2.3, "nic_speed_mbps": 5000, "priority": 40, "pool_rank": 3, "max_temp_c": 30.0, "workdir": "/userdata/oe-skill-test"},
            {"name": "j6p-61-147", "board_ip": "10.64.61.147", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 2.0, "disk_free_gb": 10.3, "root_free_gb": 0.2, "nic_speed_mbps": 1000, "priority": 50, "pool_rank": 4, "max_temp_c": 33.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-hot", "board_ip": "10.64.32.250", "chip_key": "j6p", "is_shared": False, "reachable": True, "idle": True, "ion_free_gb": 16.0, "disk_free_gb": 25.0, "root_free_gb": 9.0, "nic_speed_mbps": 1000, "priority": 5, "pool_rank": 0, "max_temp_c": 92.0, "workdir": "/map/oe-skill-test"},
            {"name": "j6p-61-25", "board_ip": "10.64.61.25", "chip_key": "j6p", "is_shared": True, "reachable": False, "idle": False, "ion_free_gb": 0.0, "disk_free_gb": 0.0, "root_free_gb": 0.0, "nic_speed_mbps": 1000, "priority": 80, "pool_rank": 5, "max_temp_c": None, "workdir": "/tmp"},
        ]
        pick_reg = board_pool.rank_and_select(mock_statuses, count=1, min_ion_gb=1.0, min_disk_gb=2.0)
        self.assertEqual(pick_reg[0]["board_ip"], "10.64.32.229")

        pick_big = board_pool.rank_and_select(mock_statuses, count=2, min_ion_gb=3.5, min_disk_gb=2.0)
        self.assertEqual([x["board_ip"] for x in pick_big], ["10.64.32.115", "10.68.6.101"])

        pick_all = board_pool.rank_and_select(mock_statuses, count=10, min_ion_gb=1.0, min_disk_gb=2.0)
        # .147 filtered out by root_free_gb=0.2 < 0.5; j6p-hot filtered out by temp=92C > 85C
        self.assertEqual(
            [x["board_ip"] for x in pick_all],
            ["10.64.32.229", "10.64.32.115", "10.64.32.232", "10.68.6.101"],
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


if __name__ == "__main__":
    unittest.main()
