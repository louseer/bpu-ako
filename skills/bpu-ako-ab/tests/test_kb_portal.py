#!/usr/bin/env python3
"""Unit tests for build_kb_portal.py (AKO Shared Knowledge Base hviz HTML Portal)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

_SCRIPTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import build_kb_portal as _portal  # noqa: E402


def _make_sample_kb(root: str, *, with_cards: bool = True, xss_probe: bool = False) -> None:
    os.makedirs(os.path.join(root, "assets", "demo_m__e0"), exist_ok=True)
    title_probe = '</script><img src=x onerror="alert(1)">' if xss_probe else "demo_m"

    with open(os.path.join(root, "demo_m__e0.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"model_id: {title_probe}\ntier: e0\n")
    with open(os.path.join(root, "demo_m__e0.sh"), "w", encoding="utf-8") as fh:
        fh.write("#!/usr/bin/env bash\necho repro\n")
    with open(os.path.join(root, "assets", "demo_m__e0", "compile_opts.json"), "w", encoding="utf-8") as fh:
        json.dump({"max_layer_group_size": 60, "explicit_env": {"HBDK_POST_DP_LG_COALESCE": "1"}}, fh)
    with open(os.path.join(root, "assets", "demo_m__e0", "equiv_spec.json"), "w", encoding="utf-8") as fh:
        json.dump({"enable_cse": True}, fh)
    with open(os.path.join(root, "assets", "demo_m__e0", "hpc_recipe.json"), "w", encoding="utf-8") as fh:
        json.dump({"regions": [], "shared_nhwc_producers": []}, fh)
    with open(os.path.join(root, "assets", "demo_m__e0", "acceptance_receipt.json"), "w", encoding="utf-8") as fh:
        json.dump({"verdict": "CANDIDATE", "speedup": 1.25, "gates": {"noise": {"noise_us": 10.0}, "hack": {"ddr_ratio": 1.5}}}, fh)
    with open(os.path.join(root, "assets", "demo_m__e0", "recipe_resolved.json"), "w", encoding="utf-8") as fh:
        json.dump({"contract": {"chip": "J6P", "march": "nash-p", "cores": [0]}, "source_provenance": {"git_ref": "ako-e0-sealed"}}, fh)

    idx_doc = {
        "schema_version": "ako-recipe-index-v1",
        "exported_at_utc": "2026-12-25T05:00:00Z",
        "total_recipes": 1,
        "tiers_summary": {"e0": 1, "e1": 0},
        "recipes": [
            {
                "model_id": "demo_m",
                "tier": "e0",
                "backend": "qat_bc",
                "chip": "J6P",
                "march": "nash-p",
                "hbdk4_version": "4.16.1",
                "exported_at_utc": "2026-12-25T05:00:00Z",
                "acceptance_status": "ACCEPTED",
                "baseline_median_us": 10000.0,
                "final_median_us": 8000.0,
                "gain_pct": -20.0,
                "yaml_path": "demo_m__e0.yaml",
                "script_path": "demo_m__e0.sh",
                "asset_dir": "assets/demo_m__e0",
                "topology_sha256": "sha256:abcdef0123456789",
                "expected_hbm_sha256": "1122334455667788",
                "equiv_active_passes": {"enable_cse": True},
                "hpc_region_prefixes": [],
                "shared_nhwc_rules": [],
                "signature": {"op_count": 4200, "io_signature": {"input_count": 2, "output_count": 4}},
            }
        ],
    }
    with open(os.path.join(root, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(idx_doc, fh)

    if with_cards:
        kc = os.path.join(root, "knowledge_cards")
        os.makedirs(os.path.join(kc, "candidate_cards"), exist_ok=True)
        os.makedirs(os.path.join(kc, "families", "dt_family"), exist_ok=True)
        with open(os.path.join(kc, "candidate_cards", "CAND-1.yaml"), "w", encoding="utf-8") as fh:
            fh.write(f"id: CAND-1\ntitle: {title_probe}\n")
        with open(os.path.join(kc, "families", "dt_family", "README.md"), "w", encoding="utf-8") as fh:
            fh.write("# dt_family brief\n")
        kc_idx = {
            "schema_version": "ako-knowledge-cards-index-v1",
            "generated_at_utc": "2026-12-25T05:30:00Z",
            "counts": {"candidate_cards": 1},
            "families": {
                "dt_family": {
                    "label": "DT Family",
                    "description": "BEV + planning",
                    "digest_path": "families/dt_family/README.md",
                    "model_groups": ["dt_3in1"],
                    "models": ["demo_m"],
                    "related_families": [],
                    "default_tags": ["large_lg_fusion"],
                }
            },
            "models": {"demo_m": {"family": "dt_family", "group": "dt_3in1", "platform": "J6P", "march": "nash-p", "op_count": 4200}},
            "experiments": {"exp_demo": {"path": "/tmp/exp_demo", "mtime": "2026-12-25 05:00", "family": "dt_family", "has_kb_staging": True, "attached": True}},
            "cards": [
                {
                    "id": "CAND-1",
                    "kind": "candidate_cards",
                    "origin": "staging_L2",
                    "title": title_probe,
                    "bottleneck_class": "memory_bound",
                    "evidence_level": "C",
                    "numerical_tier": "bit_exact",
                    "families": ["dt_family", "generic_bpu"],
                    "card_path": "candidate_cards/CAND-1.yaml",
                    "observed_effect": "-20% on J6P",
                }
            ],
            "history": {
                "contracts": {
                    "path": "/tmp/CONTRACTS.md",
                    "sections": [
                        {
                            "heading": "## 1. demo",
                            "group": "dt_3in1",
                            "family": "dt_family",
                            "urls": ["https://horizonrobotics.feishu.cn/docx/ABC123`，来源"],
                        }
                    ],
                }
            },
        }
        with open(os.path.join(kc, "index.json"), "w", encoding="utf-8") as fh:
            json.dump(kc_idx, fh)
        with open(os.path.join(kc, "provenance.json"), "w", encoding="utf-8") as fh:
            json.dump({"generated_at_utc": "2026-12-25T05:30:00Z", "card_pools": [{"pool": kc, "origin": "shared:self", "yaml_files": 1, "cards": 1}]}, fh)


class TestBuildKbPortal(unittest.TestCase):
    def test_full_dual_layer_build_and_xss_safe_script_embedding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ako_portal_full_") as td:
            _make_sample_kb(td, with_cards=True, xss_probe=True)
            rep = _portal.build_kb_portal(kb_dir=td, bump_rev=True, sync_mirror=False)
            self.assertTrue(os.path.isfile(rep["out_html"]))
            self.assertTrue(rep["revision_html"] and os.path.isfile(rep["revision_html"]))
            self.assertEqual(rep["recipes_count"], 1)
            self.assertEqual(rep["cards_count"], 1)
            self.assertEqual(rep["families_count"], 1)
            self.assertEqual(rep["models_count"], 1)
            self.assertEqual(rep["experiments_count"], 1)
            html_txt = open(rep["out_html"], encoding="utf-8").read()
            # Ensure inline JSON escaped </script> so script tag cannot break out
            self.assertNotIn('</script><img src=x', html_txt)
            self.assertIn("\\u003c/script\\u003e", html_txt)
            # Ensure trailing Chinese punctuation stripped from contract URLs
            self.assertIn("https://horizonrobotics.feishu.cn/docx/ABC123", html_txt)
            self.assertNotIn("ABC123`，来源", html_txt)
            # Second bump-rev should increment to _r2.html and update portal_latest.json + kb_portal_latest.html
            rep2 = _portal.build_kb_portal(kb_dir=td, bump_rev=True, sync_mirror=False)
            self.assertTrue(rep2["revision_html"].endswith("kb_portal_r2.html"))
            self.assertTrue(os.path.isfile(rep2["latest_loader_html"]))
            self.assertTrue(os.path.isfile(rep2["latest_manifest_json"]))
            with open(rep2["latest_manifest_json"], encoding="utf-8") as fh:
                lm = json.load(fh)
            self.assertEqual(lm["revision_filename"], "kb_portal_r2.html")
            self.assertTrue(lm["hviz_revision_url"].endswith("kb_portal_r2.html"))

    def test_recipe_only_graceful_degradation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ako_portal_rec_only_") as td:
            _make_sample_kb(td, with_cards=False)
            rep = _portal.build_kb_portal(kb_dir=td, sync_mirror=False)
            self.assertEqual(rep["recipes_count"], 1)
            self.assertEqual(rep["cards_count"], 0)
            self.assertEqual(rep["models_count"], 1)
            self.assertTrue(os.path.isfile(rep["out_html"]))

    def test_apply_review_actions_writes_ledger_and_draft_yaml(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ako_portal_actions_") as td:
            _make_sample_kb(td, with_cards=True)
            actions_p = os.path.join(td, "actions.json")
            with open(actions_p, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "reviews": {"CAND-1": {"status": "Promote", "note": "Verified on 10.68.6.101"}},
                        "draft_cards": [
                            {
                                "kind": "negative_patterns",
                                "id": "neg-custom-01",
                                "yaml_text": "id: neg-custom-01\ntitle: Do not enable X\n",
                            }
                        ],
                    },
                    fh,
                )
            res = _portal.apply_review_actions(td, actions_p)
            self.assertEqual(res["applied_reviews"], 1)
            self.assertEqual(len(res["written_cards"]), 1)
            self.assertTrue(os.path.isfile(os.path.join(td, "knowledge_cards", "review_ledger.json")))
            self.assertTrue(os.path.isfile(os.path.join(td, "knowledge_cards", "negative_patterns", "neg-custom-01.yaml")))
            # Rebuild portal and ensure ledger is embedded
            rep = _portal.build_kb_portal(kb_dir=td, sync_mirror=False)
            txt = open(rep["out_html"], encoding="utf-8").read()
            self.assertIn("Verified on 10.68.6.101", txt)

    def test_v4_lifecycle_status_scope_badges_and_endpoints(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ako_portal_v4_") as td:
            _make_sample_kb(td, with_cards=True)
            idx_p = os.path.join(td, "index.json")
            idx_doc = json.load(open(idx_p, encoding="utf-8"))
            idx_doc["recipes"].extend(
                [
                    {
                        "model_id": "demo_m",
                        "tier": "e1",
                        "status": "superseded",
                        "superseded_by": "demo_m__e0",
                        "backend": "qat_bc",
                        "chip": "J6P",
                        "march": "nash-p",
                        "hbdk4_version": "4.16.1",
                        "acceptance_status": "ACCEPTED",
                        "baseline_median_us": 10000.0,
                        "final_median_us": 9200.0,
                        "gain_pct": -8.0,
                    },
                    {
                        "model_id": "pt-model",
                        "tier": "e0",
                        "status": "quarantined_test",
                        "quarantine_reason": "unit-test artifact",
                        "backend": "pytorch",
                        "chip": "J6P",
                        "march": "nash-p",
                        "hbdk4_version": "none",
                        "acceptance_status": "ACCEPTED",
                        "baseline_median_us": 200.0,
                        "final_median_us": 150.0,
                        "gain_pct": -25.0,
                    },
                ]
            )
            with open(idx_p, "w", encoding="utf-8") as fh:
                json.dump(idx_doc, fh)

            kc_p = os.path.join(td, "knowledge_cards", "index.json")
            kc_doc = json.load(open(kc_p, encoding="utf-8"))
            kc_doc["cards"].extend(
                [
                    {
                        "id": "CAND-SEED-MULTICORE-SPLIT-LG",
                        "kind": "candidate_cards",
                        "origin": "seed_L2",
                        "title": "Multicore split",
                        "families": ["generic_bpu"],
                    },
                    {
                        "id": "CAND-SEED-L2M-BUDGET",
                        "kind": "candidate_cards",
                        "origin": "seed_L2",
                        "title": "L2M budget sweep",
                        "families": ["generic_bpu"],
                    },
                    {
                        "id": "neg-distilled-01",
                        "kind": "negative_patterns",
                        "origin": "staging_L2",
                        "title": "Block bad env",
                        "families": ["generic_bpu"],
                        "guard_rule": {"type": "forbid_env_value", "env_key": "DEV_B30_ENABLE_VPU_PREFETCH", "value": "1"},
                    },
                ]
            )
            with open(kc_p, "w", encoding="utf-8") as fh:
                json.dump(kc_doc, fh)

            data = _portal.collect_portal_data(td)
            self.assertEqual(data["meta"]["active_recipes_count"], 1)
            self.assertEqual(data["meta"]["inactive_recipes_count"], 2)
            ep_names = [e["name"] for e in data["meta"]["endpoints"]]
            self.assertIn("bd4090", ep_names)
            # Quarantined pt-model must NOT pollute registered models list
            model_ids = [m["model_id"] for m in data["models"]]
            self.assertNotIn("pt-model", model_ids)

            cards_by_id = {c["id"]: c for c in data["cards"]}
            self.assertEqual(cards_by_id["CAND-SEED-MULTICORE-SPLIT-LG"]["v4_scope_status"], "excluded_multicore")
            self.assertEqual(cards_by_id["CAND-SEED-L2M-BUDGET"]["v4_scope_status"], "excluded_l2m_search")
            self.assertEqual(cards_by_id["neg-distilled-01"]["v4_scope_status"], "active")
            self.assertEqual(cards_by_id["neg-distilled-01"]["guard_rule"]["env_key"], "DEV_B30_ENABLE_VPU_PREFETCH")

            rep = _portal.build_kb_portal(kb_dir=td, bump_rev=True, sync_mirror=False)
            with open(rep["out_html"], encoding="utf-8") as fh:
                html_txt = fh.read()
            self.assertIn("view-compiler", html_txt)
            self.assertIn("ako onboard", html_txt)
            self.assertIn("SUPERSEDED", html_txt)
            self.assertIn("QUARANTINED", html_txt)


if __name__ == "__main__":
    unittest.main()
