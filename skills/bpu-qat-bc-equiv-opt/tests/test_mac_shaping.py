#!/usr/bin/env python3
"""TDD unit tests for AKO v3.5r2 Phase 3A MAC Shaping (`bpu-qat-bc-equiv-opt`):
  1. `E-TOKEN-2D-BALANCE`:
     - Exact factorization (`2035 -> 55x37`, 0 pad, geom_eff 0.25 -> >0.75).
     - Bounded tail-pad factorization for prime token counts (`2039 -> <=2% pad`, geom_eff >= 0.85).
  2. `E-CHANNEL-PAD-ALIGN` (R-05 strict guards):
     - Rejects `group > 1` (depthwise/grouped conv).
     - Rejects ops feeding residual `hbir.add` (`sumin` ConvAdd hardware fusion hazard).
     - Rejects weight byte growth `> 32 KiB` or `> 20%`.
     - Selects `PAIRED_ZERO_SLICE` (0 runtime `hbir.slice`) when single consumer is static 1x1 Conv/Linear,
       and proves exact 0-diff numerical equivalence via NumPy int32 accumulation.
  3. `R-06` `mac_shaped_prefixes.json` handoff so `bpu-qat-bc-hpc-opt` skips reshaped token prefixes.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EQUIV_SCRIPTS = os.path.join(SKILL_ROOT, "scripts")
HPC_SCRIPTS = os.path.abspath(os.path.join(SKILL_ROOT, "..", "bpu-qat-bc-hpc-opt", "scripts"))
for _d in (EQUIV_SCRIPTS, HPC_SCRIPTS):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import equiv_passes_mac_shaping as ms  # noqa: E402


class TestPhase3AMacShaping(unittest.TestCase):
    def test_token_2d_factorization_exact_and_prime_bounded_pad(self) -> None:
        # 2035 = 55 * 37 -> exact 0-pad 2D factorization lifting B30 4Hx16W fill > 0.75
        p_exact = ms.plan_token_2d_factorization(2035, c_in=512, k_out=512, max_pad_ratio=0.02)
        self.assertIsNotNone(p_exact)
        assert p_exact is not None
        self.assertEqual(p_exact["padded_tokens"], 2035)
        self.assertEqual(p_exact["pad_tokens"], 0)
        self.assertEqual(p_exact["h2d"] * p_exact["w2d"], 2035)
        self.assertGreater(p_exact["geom_eff_after"], 0.75)
        self.assertLessEqual(p_exact["geom_eff_before"], 0.26)

        # Prime token length 2039: within 2% pad budget (<= 2079), finds aligned H*W (e.g. 2048 = 64x32 -> eff 1.0!)
        p_prime = ms.plan_token_2d_factorization(2039, c_in=512, k_out=512, max_pad_ratio=0.02)
        self.assertIsNotNone(p_prime)
        assert p_prime is not None
        self.assertLessEqual(p_prime["pad_ratio"], 0.02)
        self.assertGreaterEqual(p_prime["geom_eff_after"], 0.85)

    def test_channel_pad_align_r05_guards_and_paired_zero_slice_bit_exactness(self) -> None:
        # 1. Reject residual `sumin` consumer (`neg-06ea223c9ec7` / ConvAdd break hazard)
        d_sumin = ms.evaluate_channel_pad_candidate(
            k_out=40,
            c_in=64,
            kh=1,
            kw=1,
            group=1,
            weight_elem_bytes=1,
            feeds_residual_add=True,
            single_consumer_kind="hbir.add",
        )
        self.assertFalse(d_sumin["accepted"])
        self.assertEqual(d_sumin["reject_reason"], "feeds_residual_sumin_add")

        # 2. Reject group > 1
        d_grp = ms.evaluate_channel_pad_candidate(
            k_out=40,
            c_in=40,
            kh=3,
            kw=3,
            group=40,
            weight_elem_bytes=1,
            feeds_residual_add=False,
            single_consumer_kind="hbir.conv",
        )
        self.assertFalse(d_grp["accepted"])
        self.assertEqual(d_grp["reject_reason"], "grouped_conv_unsupported")

        # 3. Reject excessive weight growth (> 32 KiB)
        d_heavy = ms.evaluate_channel_pad_candidate(
            k_out=225,  # pads to 256 (+31 channels)
            c_in=2048,  # 31 * 2048 * 1 = 63,488 B > 32,768 B cap!
            kh=1,
            kw=1,
            group=1,
            weight_elem_bytes=1,
            feeds_residual_add=False,
            single_consumer_kind="hbir.conv1x1",
        )
        self.assertFalse(d_heavy["accepted"])
        self.assertEqual(d_heavy["reject_reason"], "weight_growth_exceeds_cap")

        # 4. Accept Paired Zero-Slice when single consumer is static 1x1 Conv/Linear (0 runtime slice!)
        d_ok = ms.evaluate_channel_pad_candidate(
            k_out=40,   # pads to 64 (+24 channels; 40/32 -> 2 tiles @ 62.5% -> 64/32 = 100%!)
            c_in=128,   # 24 * 128 = 3,072 B << 32 KiB, but wait: 24/40 = 60% > 20%! Let's test 120 -> 128 (+8/120 = 6.7%)
            kh=1,
            kw=1,
            group=1,
            weight_elem_bytes=1,
            feeds_residual_add=False,
            single_consumer_kind="hbir.conv1x1",
        )
        self.assertFalse(d_ok["accepted"])  # 24/40 = 60% > 20% ratio cap!

        d_paired = ms.evaluate_channel_pad_candidate(
            k_out=116,  # pads to 128 (+12 channels = +10.3% <= 20%, +1536 B <= 32 KiB)
            c_in=128,
            kh=1,
            kw=1,
            group=1,
            weight_elem_bytes=1,
            feeds_residual_add=False,
            single_consumer_kind="hbir.conv1x1",
        )
        self.assertTrue(d_paired["accepted"])
        self.assertEqual(d_paired["mode"], "PAIRED_ZERO_SLICE")
        self.assertEqual(d_paired["padded_k_out"], 128)

        # Verify exact 0-diff bit-exactness of Paired Zero-Slice math:
        # Y_orig = W2[K2, 116] @ (ReLU(W1[116, 128] @ X[128, N] + b1[116])) + b2[K2]
        rng = np.random.default_rng(20261226)
        x = rng.integers(-64, 64, size=(128, 32), dtype=np.int32)
        w1 = rng.integers(-32, 32, size=(116, 128), dtype=np.int32)
        b1 = rng.integers(-100, 100, size=(116, 1), dtype=np.int32)
        w2 = rng.integers(-32, 32, size=(64, 116), dtype=np.int32)
        b2 = rng.integers(-100, 100, size=(64, 1), dtype=np.int32)

        y_orig = w2 @ np.maximum(w1 @ x + b1, 0) + b2
        w1_pad, b1_pad, w2_pad = ms.pad_paired_conv1x1_weights(w1, b1, w2, padded_k=128)
        y_pad = w2_pad @ np.maximum(w1_pad @ x + b1_pad, 0) + b2
        np.testing.assert_array_equal(y_orig, y_pad)

    def test_r06_mac_shaped_prefixes_handoff_filters_hpc_regions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            handoff_p = os.path.join(td, "mac_shaped_prefixes.json")
            ms.write_mac_shaped_prefixes(handoff_p, ["dit.blocks.0.mlp", "dit.blocks.1.mlp"])
            loaded = ms.load_mac_shaped_prefixes(handoff_p)
            self.assertEqual(loaded, ["dit.blocks.0.mlp", "dit.blocks.1.mlp"])

            regions = [
                {"name": "r0_shaped", "mod_prefixes": ["dit.blocks.0.mlp.fc1"]},
                {"name": "r1_spatial_backbone", "mod_prefixes": ["img_backbone.layer2"]},
            ]
            kept, skipped = ms.filter_hpc_regions_for_shaped_prefixes(regions, loaded)
            self.assertEqual([r["name"] for r in kept], ["r1_spatial_backbone"])
            self.assertEqual(skipped, ["r0_shaped"])

    def test_scan_uses_groupnum_and_i16_weight_elem_bytes_and_never_trusts_unshaped_prefixes(self) -> None:
        # Fake minimal HBIR module to test `groupNum` (>1 rejection) + i16 `weight_elem_bytes` (2 bytes/elem)
        class _FakeAttr:
            def __init__(self, val: int) -> None:
                self.value = val

        class _FakeNamedAttr:
            def __init__(self, name: str, val: int) -> None:
                self.name = name
                self.attr = _FakeAttr(val)

        class _FakeType:
            def __init__(self, shape, elem="f32") -> None:
                self.shape = shape
                self.element_type = elem

        class _FakeVal:
            def __init__(self, shape, owner=None, uses=None, elem="f32") -> None:
                self.type = _FakeType(shape, elem=elem)
                self.owner = owner
                self.uses = uses or []

        class _FakeOp:
            def __init__(self, name: str, out_sh, in_sh, w_sh, group_num: int = 1, elem: str = "si16", loc: str = '"Mod" : "head.conv"') -> None:
                self.name = name
                self.location = loc
                self.attributes = {"groupNum": _FakeAttr(group_num)}
                self.operands = [_FakeVal(in_sh, elem=elem), _FakeVal(w_sh, elem="si8")]
                self.results = [_FakeVal(out_sh, owner=self, elem=elem)]

        # Op 1: groupNum=40 depthwise conv (k_out=40) -> MUST be rejected due to groupNum > 1!
        dw_op = _FakeOp("hbir.conv", [1, 16, 16, 40], [1, 16, 16, 40], [40, 3, 3, 1], group_num=40)
        # Op 2: groupNum=1 conv with k_out=225 (+31 ch), c_in=600, i16w (2B/elem -> 31*600*2 = 37,200 B > 32,768 B!)
        heavy_i16w = _FakeOp("hbir.conv", [1, 16, 16, 225], [1, 16, 16, 600], [225, 1, 1, 600], group_num=1)
        heavy_i16w.operands[1] = _FakeVal([225, 1, 1, 600], elem="si16")

        class _FakeMod:
            class _Fn:
                class _Op:
                    class _Reg:
                        class _Blk:
                            operations = [dw_op, heavy_i16w]
                        blocks = [_Blk()]
                    regions = [_Reg()]
                op = _Op()
            functions = [_Fn()]

        scan_res = ms.scan_mac_shaping_opportunities(_FakeMod())
        self.assertEqual(scan_res["channel_pad_align_count"], 0)
        # Also verify `_erase_dead_ops` cleans orphaned producer chains in-place
        erased_calls = []

        class _DeadOp:
            def __init__(self, name: str, has_use: bool) -> None:
                self.name = name
                self.results = [type("R", (), {"uses": [1] if has_use else []})()]

            def erase(self) -> None:
                erased_calls.append(self.name)
                blk.operations.remove(self)

        blk = type("B", (), {"operations": []})()
        blk.operations = [_DeadOp("hbir.conv_orphan", False), _DeadOp("hbir.conv_live", True), _DeadOp("func.return", False)]
        removed = ms._erase_dead_ops(blk)
        self.assertEqual(removed, 1)
        self.assertEqual(erased_calls, ["hbir.conv_orphan"])

    def test_linear_3d_e0_safety_gate_requires_zero_pad_and_no_residual_sumin_add(self) -> None:
        class _Use:
            def __init__(self, owner) -> None:
                self.owner = owner

        class _Op:
            def __init__(self, name: str, children=()) -> None:
                self.name = name
                self.results = [type("Res", (), {"uses": [_Use(c) for c in children]})()]

        leaf_reshape = _Op("hbir.reshape")
        cast_no_add = _Op("hbir.cast_type", [leaf_reshape])
        fq_no_add = _Op("qnt.const_fake_quant")
        cast_to_add = _Op("hbir.cast_type", [_Op("hbir.add")])

        self.assertTrue(ms._linear_3d_is_e0_safe(_Op("hbir.linear", [fq_no_add]), pad_tokens=0))
        self.assertTrue(ms._linear_3d_is_e0_safe(_Op("hbir.linear", [cast_no_add]), pad_tokens=0))
        self.assertFalse(ms._linear_3d_is_e0_safe(_Op("hbir.linear", [fq_no_add]), pad_tokens=2))
        self.assertFalse(ms._linear_3d_is_e0_safe(_Op("hbir.linear", [cast_to_add]), pad_tokens=0))

        # Verify cycle protection and hop limit (`MAX_CONVADD_RESIDUAL_HOPS=4`)
        cyc_a = _Op("hbir.reshape")
        cyc_b = _Op("hbir.transpose", [cyc_a])
        cyc_a.results[0].uses = [_Use(cyc_b)]
        self.assertFalse(ms._reaches_residual_add(cyc_a, max_hops=4))

        deep_add = _Op("hbir.add")
        chain = deep_add
        for _ in range(5):
            chain = _Op("hbir.reshape", [chain])
        self.assertFalse(ms._reaches_residual_add(chain, max_hops=4))
        self.assertTrue(ms._reaches_residual_add(chain, max_hops=6))

    def test_token_2d_factorization_require_w16_aligned_blocks_unaligned_trans_regression(self) -> None:
        # Empirical J6P B30 `Ls16WxC` finding (`dt_3in1` w1_e1_v35_tok88_r11: +848.5us TRANS, +127.2MiB L2M):
        # unaligned `2035 -> 11x185` (`185 % 16 != 0`) forces `Ls16WxC <-> LsLinear` transposes at every reshape.
        # With `require_w16_aligned=True`, 0-pad `2035` is rejected, while <=2% pad selects `2048 = 16x128` (`128 % 16 == 0`, eff 0.9937)!
        self.assertIsNone(
            ms.plan_token_2d_factorization(2035, c_in=512, k_out=512, max_pad_ratio=0.0, require_w16_aligned=True)
        )
        p_w16 = ms.plan_token_2d_factorization(2035, c_in=512, k_out=512, max_pad_ratio=0.02, require_w16_aligned=True)
        self.assertIsNotNone(p_w16)
        assert p_w16 is not None
        self.assertEqual(p_w16["padded_tokens"], 2048)
        self.assertEqual(p_w16["w2d"] % ms.B30_W_TILE, 0)
        self.assertGreaterEqual(p_w16["geom_eff_after"], 0.99)

    def test_resolve_b30_mac_topology_j6h_and_fusion_warnings(self) -> None:
        import equiv_passes_fusion as epf  # noqa: E402

        for alias in ("j6h", "J6H", "nash-h", "nash_h", "b30h", "BPU_MARCH_BPU30H"):
            topo = ms.resolve_b30_mac_topology(alias)
            self.assertEqual(topo["chip_key"], "j6h", f"alias={alias}")
            self.assertEqual(topo["num_cores"], 3)
            self.assertEqual(topo["tae_engines_per_core"], 4)
            self.assertEqual(topo["vpu_ees_per_instance"], 2)
            self.assertTrue(topo["has_fp24_vae"])
            self.assertEqual(topo["l1m_per_core_mb"], 8.0)
            self.assertEqual(topo["whole_chip_l2m_mb"], 24.0)

        # J6P/J6M/S6P num_cores preserved
        self.assertEqual(ms.resolve_b30_mac_topology("nash-p")["num_cores"], 4)
        self.assertEqual(ms.resolve_b30_mac_topology("nash-m")["num_cores"], 1)
        self.assertEqual(ms.resolve_b30_mac_topology("nash-starry-p")["num_cores"], 4)

        # J6H shares B30PA FP24/FP16-VAE so emits no J6M-only fusion warnings
        self.assertEqual(
            epf.get_march_fusion_warnings("nash-h", enable_rmsnorm=True, enable_mixed_out_fq=True),
            [],
        )
        self.assertEqual(
            len(epf.get_march_fusion_warnings("nash-m", enable_rmsnorm=True, enable_mixed_out_fq=True)),
            2,
        )


if __name__ == "__main__":
    unittest.main()
