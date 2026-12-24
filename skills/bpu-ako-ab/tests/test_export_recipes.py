#!/usr/bin/env python3
"""Unit & integration tests for zero-agent deterministic recipe export (`export-recipes`).

Covers all 5 Definition-of-Done gates:
  1. P0 bugfix verification: `solution/build.py` (`solution_build_qat_bc.py.tmpl`) non-mock build path
     (verifies `_load_json` works cleanly and writes `toolchain`, `input_bc_sha256`, `compiler_remarks`).
  2. Accepted-only admission gate: rejects `MOCK=True` / `REJECT` / unverified workspaces under `--tier accepted`,
     while cleanly exporting isolated E0 (`ako-e0-sealed`) + E1 (`ako/e1-opt` worktree), batch `--workspaces`,
     and `--backend pytorch` parameterized wrappers.
  3. Isolated zero-agent execution (`./<model>__e0.sh`): runs from a copied recipes dir completely detached from
     the workspace and `~/.claude/skills/`, verifying G1 host env scrubbing (`STRICT_CLEAN_ENV=1` exit 3 vs
     auto-scrub), G2 manifest tamper detection (exit 4), G3 toolchain drift fail-closed (exit 5),
     G4 exact SHA-256 verification (pass & mismatch exit 6), and G5 override mode (`MODEL_BC` / drift receipt).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import export_recipes as er  # noqa: E402
import toolchain_probe as tp  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _rmtree_force(path: str) -> None:
    """Remove directory tree even when `--lock-shared` set dirs/files read-only."""
    if not os.path.exists(path):
        return
    for root, dirs, files in os.walk(path):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for d in dirs:
            try:
                os.chmod(os.path.join(root, d), 0o700)
            except OSError:
                pass
        for f in files:
            try:
                os.chmod(os.path.join(root, f), 0o600)
            except OSError:
                pass
    shutil.rmtree(path)


def _write_fake_skill_scripts(base_dir: str) -> tuple[str, str]:
    """Create lightweight fake `bpu-qat-bc-equiv-opt` and `bpu-qat-bc-hpc-opt` scripts for offline end-to-end tests."""
    eq_dir = os.path.join(base_dir, "fake_equiv_skill")
    hpc_dir = os.path.join(base_dir, "fake_hpc_skill")
    os.makedirs(os.path.join(eq_dir, "scripts"), exist_ok=True)
    os.makedirs(os.path.join(hpc_dir, "scripts"), exist_ok=True)

    with open(os.path.join(eq_dir, "scripts", "equiv_passes_cse_redund.py"), "w", encoding="utf-8") as fh:
        fh.write("EQUIV_MARKER = 'cse_redund_v1'\n")
    with open(os.path.join(eq_dir, "scripts", "equiv_passes_fusion.py"), "w", encoding="utf-8") as fh:
        fh.write("FUSE_MARKER = 'fusion_v1'\n")
    with open(os.path.join(eq_dir, "scripts", "run_qat_bc_equiv.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "import argparse, json, os\n"
            "ap = argparse.ArgumentParser()\n"
            "sub = ap.add_subparsers(dest='cmd', required=True)\n"
            "sp = sub.add_parser('apply')\n"
            "sp.add_argument('--bc', required=True)\n"
            "sp.add_argument('--out-bc', required=True)\n"
            "sp.add_argument('--spec', required=True)\n"
            "sp.add_argument('--march', default='nash-p')\n"
            "sp.add_argument('--out-report', default=None)\n"
            "sp.add_argument('--patch-py', default=None)\n"
            "sp.add_argument('--verify-convert-preflight', action='store_true')\n"
            "sp.add_argument('--expected-max-hbtl', type=int, default=None)\n"
            "args = ap.parse_args()\n"
            "with open(args.bc, 'rb') as f: raw = f.read()\n"
            "with open(args.spec, encoding='utf-8') as f: spec = json.load(f)\n"
            "out_b = raw + b'|EQUIV:' + json.dumps(spec, sort_keys=True).encode('utf-8')\n"
            "os.makedirs(os.path.dirname(os.path.abspath(args.out_bc)), exist_ok=True)\n"
            "with open(args.out_bc, 'wb') as f: f.write(out_b)\n"
            "if args.out_report:\n"
            "    with open(args.out_report, 'w', encoding='utf-8') as f: json.dump({'ok': True}, f)\n"
        )

    with open(os.path.join(hpc_dir, "scripts", "qat_bc_hpc_editor.py"), "w", encoding="utf-8") as fh:
        fh.write("HPC_EDITOR_MARKER = 'v36'\n")
    with open(os.path.join(hpc_dir, "scripts", "qat_bc_graph_passes.py"), "w", encoding="utf-8") as fh:
        fh.write("GRAPH_PASS_MARKER = 'v36'\n")
    with open(os.path.join(hpc_dir, "scripts", "apply_full_recipe.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "import argparse, hashlib, json, os\n"
            "ap = argparse.ArgumentParser()\n"
            "sub = ap.add_subparsers(dest='cmd', required=True)\n"
            "sp = sub.add_parser('apply')\n"
            "sp.add_argument('--bc', required=True)\n"
            "sp.add_argument('--recipe', required=True)\n"
            "sp.add_argument('--out-qat', required=True)\n"
            "sp.add_argument('--out-conv', default=None)\n"
            "sp.add_argument('--out-hbm', default=None)\n"
            "sp.add_argument('--out-report', default=None)\n"
            "sp.add_argument('--ref-hbm', default=None)\n"
            "sp.add_argument('--march', default='nash-p')\n"
            "sp.add_argument('--opt', type=int, default=2)\n"
            "sp.add_argument('--balance', type=int, default=100)\n"
            "sp.add_argument('--jobs', type=int, default=16)\n"
            "sp.add_argument('--cache-dir', default=None)\n"
            "sp.add_argument('--forbid-post-convert-edit', action='store_true', default=True)\n"
            "sp.add_argument('--replace-index-type', action='store_true', default=False)\n"
            "sp.add_argument('--skip-regions', default=None)\n"
            "sp.add_argument('--enable-hpc', dest='enable_hpc', action='store_true', default=True)\n"
            "sp.add_argument('--disable-hpc', dest='enable_hpc', action='store_false')\n"
            "sp.add_argument('--max-layer-group-size', type=int, default=None)\n"
            "sp.add_argument('--debug', dest='debug', action='store_true', default=None)\n"
            "sp.add_argument('--no-debug', dest='debug', action='store_false')\n"
            "sp.add_argument('--enable-merge-layer', action='store_true', default=False)\n"
            "sp.add_argument('--max-time-per-fc', type=float, default=None)\n"
            "sp.add_argument('--max-l2m-mb', type=float, default=None)\n"
            "sp.add_argument('--alloc-l2m-only-for-specified', action='store_true', default=False)\n"
            "sp.add_argument('--print-l2m-search-report', action='store_true', default=False)\n"
            "sp.add_argument('--input-no-padding', action='store_true', default=False)\n"
            "sp.add_argument('--output-no-padding', action='store_true', default=False)\n"
            "args = ap.parse_args()\n"
            "with open(args.bc, 'rb') as f: bc_bytes = f.read()\n"
            "with open(args.recipe, encoding='utf-8') as f: rec = json.load(f)\n"
            "leaked = {k: os.environ[k] for k in sorted(os.environ) if k.startswith(('HBDK_', 'DEV_', 'XQENGINE_'))}\n"
            "payload = {\n"
            "    'bc_sha': hashlib.sha256(bc_bytes).hexdigest(),\n"
            "    'recipe': rec,\n"
            "    'lg': args.max_layer_group_size,\n"
            "    'enable_hpc': args.enable_hpc,\n"
            "    'march': args.march,\n"
            "    'leaked_env': leaked,\n"
            "}\n"
            "hbm_bytes = b'FAKE_HBM:' + json.dumps(payload, sort_keys=True).encode('utf-8')\n"
            "os.makedirs(os.path.dirname(os.path.abspath(args.out_qat)), exist_ok=True)\n"
            "with open(args.out_qat, 'wb') as f: f.write(bc_bytes)\n"
            "if args.out_conv:\n"
            "    with open(args.out_conv, 'wb') as f: f.write(b'CONV:' + bc_bytes)\n"
            "if args.out_hbm:\n"
            "    os.makedirs(os.path.dirname(os.path.abspath(args.out_hbm)), exist_ok=True)\n"
            "    with open(args.out_hbm, 'wb') as f: f.write(hbm_bytes)\n"
            "if args.out_report:\n"
            "    with open(args.out_report, 'w', encoding='utf-8') as f:\n"
            "        json.dump({'ok': True, 'compiler_remarks': {'detected_counts': {'flash_attention': 2}, 'unfolded_cnt': 0}}, f)\n"
        )
    return eq_dir, hpc_dir


def _write_traj_result(
    ws: str,
    dir_name: str,
    label: str,
    build_dir: str,
    median_us: float,
    noise_us: float = 1.0,
    cos: float = 1.0,
    maxabs: float = 0.0,
    diff_bytes: int = 0,
    mock: bool = False,
) -> None:
    tdir = os.path.join(ws, "trajectory", dir_name)
    os.makedirs(tdir, exist_ok=True)
    lo = median_us - noise_us / 2.0
    hi = median_us + noise_us / 2.0
    txt = (
        f"BENCH bench-v2 label={label} commit=abc1234 seed=101 build={build_dir}\n"
        f"MOCK={'True' if mock else 'False'}\n"
        f"COMPILED=True CORRECT=True\n"
        f"LAT_US median={median_us:.3f} min={lo:.3f} max={hi:.3f} runs=5 noise_us={noise_us:.3f}\n"
        f"CORR role=main seed=101 files=1 cos={cos:.6f} maxabs={maxabs:.6e} diff_bytes={diff_bytes}\n"
        f"DDR_RATIO=1.250 IFACE_CHECK=PASS\n"
        f"IFACE changed=False upstream_cost_us=0.000\n"
        f"PROF span_us={median_us:.2f} LDDR=10 LL2M=0 STORE=10 TRANS=10 TAE=50 VAE=10 VPU=10 idle=0 top=TAE ld_mb=10.00/0.00 st_mb=2.00 bpc=500.00 ddr_ratio=1.250\n"
    )
    with open(os.path.join(tdir, "result.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt)


class TestExportRecipesZeroAgent(unittest.TestCase):
    def test_toolchain_probe_deterministic(self):
        tc1 = tp.probe_toolchain(include_pytorch=False)
        tc2 = tp.probe_toolchain(include_pytorch=False)
        self.assertEqual(tc1["toolchain_digest"], tc2["toolchain_digest"])
        ok, diffs = tp.compare_toolchains(tc1, tc2)
        self.assertTrue(ok)
        self.assertEqual(diffs, [])

        drifted = dict(tc1, toolchain_digest="sha256:0000000000000000", hbdk4_version="9.9.9")
        ok2, diffs2 = tp.compare_toolchains(drifted, tc1)
        self.assertFalse(ok2)
        self.assertTrue(any("hbdk4_version" in d for d in diffs2))

    def test_non_mock_build_export_repro_and_all_five_gates(self):
        tmp = tempfile.mkdtemp()
        try:
            fake_runner = os.path.join(tmp, "fake_runner")
            os.makedirs(fake_runner)
            fake_bc = os.path.join(tmp, "model_v1_qat.bc")
            with open(fake_bc, "wb") as fh:
                fh.write(b"MLIR_QAT_BC_V1")
            fake_bc_v2 = os.path.join(tmp, "model_v2_qat.bc")
            with open(fake_bc_v2, "wb") as fh:
                fh.write(b"MLIR_QAT_BC_V2_RETRAINED")

            eq_skill, hpc_skill = _write_fake_skill_scripts(tmp)
            ws = os.path.join(tmp, "exp_zero_agent")

            # 1. Init workspace with fake companion skills & lock shared/
            subprocess.run(
                [
                    sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws, "--name", "demo-repro", "--backend", "qat_bc",
                    "--qat-bc", fake_bc, "--board", "10.68.6.101", "--chip", "J6P",
                    "--freq-hz", "1650000000", "--cores", "0", "--runner-dir", fake_runner,
                    "--qat-bc-equiv-skill-dir", eq_skill,
                    "--qat-bc-skill-dir", hpc_skill,
                    "--require-e0-bitwise",
                ],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"), "--dir", ws, "--lock-shared"],
                check=True,
            )

            # Configure E0 winner in solution/ (enabling both equiv & lg=60)
            eq_spec_p = os.path.join(ws, "solution", "qat_bc_equiv_spec.json")
            eq_spec = _read_json(eq_spec_p)
            eq_spec["enable_cse"] = True
            eq_spec["enable_redundancy_elim"] = True
            _write_json(eq_spec_p, eq_spec)

            opts_p = os.path.join(ws, "solution", "compile_opts.json")
            opts = _read_json(opts_p)
            opts["max_layer_group_size"] = 60
            _write_json(opts_p, opts)

            # 2. Run REAL (non-mock) solution/build.py -> tests P0 _load_json bugfix + toolchain provenance!
            build_e0 = os.path.join(ws, "build", "20261223_final")
            env_build = dict(os.environ, AKO_SKILL_DIR=SKILL_ROOT)
            subprocess.run(
                [
                    sys.executable, os.path.join(ws, "solution", "build.py"),
                    "--plan", os.path.join(ws, "plan.json"),
                    "--out", build_e0, "--label", "final", "--seed", "101",
                ],
                env=env_build,
                check=True,
            )
            bj = _read_json(os.path.join(build_e0, "build.json"))
            self.assertEqual(bj["compiler_remarks"]["detected_counts"]["flash_attention"], 2)
            self.assertTrue(bj["toolchain"]["toolchain_digest"].startswith("sha256:"))
            self.assertEqual(bj["input_bc_sha256"], _sha256_bytes(b"MLIR_QAT_BC_V1"))
            expected_hbm_sha = bj["hbm_sha256"]

            # 3. Verify Accepted-Only admission gate: MOCK=True trajectory MUST be rejected by --tier accepted
            _write_traj_result(ws, "20261223_000001_baseline", "baseline", build_e0, 200.0, mock=True)
            _write_traj_result(ws, "20261223_000002_final", "final", build_e0, 150.0, mock=True)
            with self.assertRaises(RuntimeError):
                er.export_recipes([ws], out_dir=os.path.join(tmp, "rejected_out"), tier_filter="accepted", allow_mock=False)

            # Replace with real non-mock board trajectories & commit/tag ako-e0-sealed
            shutil.rmtree(os.path.join(ws, "trajectory"))
            _write_traj_result(ws, "20261223_000001_baseline", "baseline", build_e0, 200.0, cos=1.0, maxabs=0.0, diff_bytes=0, mock=False)
            _write_traj_result(ws, "20261223_000002_final", "final", build_e0, 150.0, cos=1.0, maxabs=0.0, diff_bytes=0, mock=False)
            subprocess.run(["git", "config", "user.email", "ako@test.local"], cwd=ws, check=True)
            subprocess.run(["git", "config", "user.name", "AKO Test"], cwd=ws, check=True)
            subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
            subprocess.run(["git", "commit", "-m", "feat: seal E0"], cwd=ws, check=True)
            subprocess.run(["git", "tag", "ako-e0-sealed"], cwd=ws, check=True)

            # 4. Export recipes via ako_unified_driver.py export-recipes (with --bundle-source-bc)
            recipes_src = os.path.join(tmp, "exported_recipes")
            subprocess.run(
                [
                    sys.executable, os.path.join(SCRIPTS_DIR, "ako_unified_driver.py"),
                    "export-recipes",
                    "--workspace", ws,
                    "--out-dir", recipes_src,
                    "--tier", "accepted",
                    "--bundle-source-bc",
                ],
                check=True,
            )
            idx = _read_json(os.path.join(recipes_src, "index.json"))
            self.assertEqual(idx["total_recipes"], 1)
            self.assertEqual(idx["tiers_summary"]["e0"], 1)
            self.assertEqual(idx["recipes"][0]["expected_hbm_sha256"], expected_hbm_sha)

            # 5. Copy exported recipes into a totally isolated dir & DELETE original workspace + fake skills!
            isolated_recipes = os.path.join(tmp, "isolated_ci_runner", "recipes")
            shutil.copytree(recipes_src, isolated_recipes)
            _rmtree_force(ws)
            _rmtree_force(eq_skill)
            _rmtree_force(hpc_skill)

            sh_script = os.path.join(isolated_recipes, "demo-repro__e0.sh")
            self.assertTrue(os.stat(sh_script).st_mode & stat.S_IXUSR)

            clean_env = {
                k: v for k, v in os.environ.items()
                if not k.startswith(("HBDK_", "DEV_", "XQENGINE_", "B30_"))
                and k not in ("LD_PRELOAD", "PYTHONSTARTUP", "PYTHONPATH", "MAX_LAYER_GROUP_SIZE", "COMPRESS_ENABLE")
            }

            # 5a. --dry-run succeeds cleanly
            dry_p = subprocess.run([sh_script, "--dry-run"], env=clean_env, capture_output=True, text=True, check=True)
            dry_doc = json.loads(dry_p.stdout)
            self.assertTrue(dry_doc["dry_run"])
            self.assertTrue(dry_doc["toolchain_match"])

            # 5b. Strict Repro under polluted host env -> auto-scrubs (G1) & produces 100% EXACT SHA-256 (G4)!
            out_hbm_strict = os.path.join(tmp, "ci_out", "repro_strict.hbm")
            polluted_env = dict(
                clean_env,
                HBDK_FAKE_LEAK="1",
                DEV_B30_NOISE="on",
                MAX_LAYER_GROUP_SIZE="999",
                LD_PRELOAD="/nonexistent.so",
                COMPRESS_ENABLE="1",
            )
            repro_p = subprocess.run([sh_script, out_hbm_strict], env=polluted_env, capture_output=True, text=True, check=True)
            self.assertIn("G1 SCRUB", repro_p.stderr)
            self.assertIn("LD_PRELOAD", repro_p.stderr)
            self.assertIn("REPRO_VERIFY=EXACT_MATCH", repro_p.stdout)
            self.assertEqual(_sha256_bytes(_read_bytes(out_hbm_strict)), expected_hbm_sha)

            # 5c. Gate G1 STRICT_CLEAN_ENV=1 -> fail-closed exit 3 when host leaks HBDK_*/DEV_*/LD_PRELOAD
            strict_env_p = subprocess.run(
                [sh_script, os.path.join(tmp, "ci_out", "never.hbm")],
                env=dict(polluted_env, STRICT_CLEAN_ENV="1"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(strict_env_p.returncode, 3)
            self.assertIn("G1 FAIL", strict_env_p.stderr)
            self.assertIn("LD_PRELOAD", strict_env_p.stderr)

            # 5d. Gate G5 Override Mode: pass MODEL_BC=<v2> -> succeeds, builds distinct HBM, flags revalidation!
            out_hbm_v2 = os.path.join(tmp, "ci_out", "repro_v2.hbm")
            ov_p = subprocess.run(
                [sh_script, out_hbm_v2],
                env=dict(clean_env, MODEL_BC=fake_bc_v2),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("REPRO_VERIFY=OVERRIDE_BUILT", ov_p.stdout)
            receipt_v2 = _read_json(os.path.join(tmp, "ci_out", "repro_v2.repro_receipt.json"))
            self.assertTrue(receipt_v2["override_mode"])
            self.assertTrue(receipt_v2["requires_board_revalidation"])
            self.assertNotEqual(receipt_v2["output_hbm_sha256"], expected_hbm_sha)

            # 5e. Gate G2 Tamper Check (exit 4) & Gate G3 Toolchain Drift (exit 5)
            asset_dir = os.path.join(isolated_recipes, "assets", "demo-repro__e0")
            rec_json_p = os.path.join(asset_dir, "recipe_resolved.json")
            rec_doc = _read_json(rec_json_p)
            rec_doc["toolchain"]["toolchain_digest"] = "sha256:deadbeef"
            rec_doc["toolchain"]["hbdk4_version"] = "0.0.0-drifted"
            _write_json(rec_json_p, rec_doc)

            # Without re-sealing ASSET_MANIFEST -> Gate G2 catches tamper (exit 4)!
            g2_p = subprocess.run([sh_script, "--dry-run"], env=clean_env, capture_output=True, text=True, check=False)
            self.assertEqual(g2_p.returncode, 4)

            # Re-seal ASSET_MANIFEST so Gate G2 passes -> Gate G3 catches toolchain drift (exit 5)!
            er._write_sha_manifest(asset_dir, "ASSET_MANIFEST.sha256")
            g3_p = subprocess.run([sh_script, "--dry-run"], env=clean_env, capture_output=True, text=True, check=False)
            self.assertEqual(g3_p.returncode, 5)

            # With ALLOW_TOOLCHAIN_DRIFT=1 -> Gate G3 allows override dry-run!
            g3_ok = subprocess.run(
                [sh_script, "--dry-run"],
                env=dict(clean_env, ALLOW_TOOLCHAIN_DRIFT="1"),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(json.loads(g3_ok.stdout)["override_mode"])

            # 5f. Gate G4 Output SHA Mismatch (exit 6)
            rec_doc["toolchain"] = bj["toolchain"]
            rec_doc["acceptance"]["expected_hbm_sha256"] = "0" * 64
            _write_json(rec_json_p, rec_doc)
            er._write_sha_manifest(asset_dir, "ASSET_MANIFEST.sha256")
            g4_p = subprocess.run(
                [sh_script, os.path.join(tmp, "ci_out", "mismatch.hbm")],
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(g4_p.returncode, 6)
        finally:
            _rmtree_force(tmp)

    def test_dual_tier_e0_e1_worktree_and_pytorch_export(self):
        tmp = tempfile.mkdtemp()
        try:
            fake_runner = os.path.join(tmp, "fake_runner")
            os.makedirs(fake_runner)
            fake_bc = os.path.join(tmp, "m_qat.bc")
            with open(fake_bc, "wb") as fh:
                fh.write(b"BC_DUAL")
            eq_skill, hpc_skill = _write_fake_skill_scripts(tmp)

            ws_e0 = os.path.join(tmp, "ws_e0")
            ws_e1 = os.path.join(tmp, "ws_e1")
            for wdir, name, is_e1 in ((ws_e0, "dual-model", False), (ws_e1, "dual-model", True)):
                subprocess.run(
                    [
                        sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                        "--dir", wdir, "--name", name, "--backend", "qat_bc",
                        "--qat-bc", fake_bc, "--board", "10.68.6.101", "--chip", "J6P",
                        "--freq-hz", "1650000000", "--cores", "0", "--runner-dir", fake_runner,
                        "--qat-bc-equiv-skill-dir", eq_skill, "--qat-bc-skill-dir", hpc_skill,
                    ],
                    check=True,
                )
                subprocess.run(
                    [sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"), "--dir", wdir, "--lock-shared"],
                    check=True,
                )
                bdir = os.path.join(wdir, "build", "20261223_final")
                subprocess.run(
                    [
                        sys.executable, os.path.join(wdir, "solution", "build.py"),
                        "--plan", os.path.join(wdir, "plan.json"), "--out", bdir, "--label", "final", "--seed", "101",
                    ],
                    env=dict(os.environ, AKO_SKILL_DIR=SKILL_ROOT),
                    check=True,
                )
                if not is_e1:
                    _write_traj_result(wdir, "20261223_000001_baseline", "baseline", bdir, 200.0, cos=1.0, maxabs=0.0, diff_bytes=0)
                    _write_traj_result(wdir, "20261223_000002_final", "final", bdir, 160.0, cos=1.0, maxabs=0.0, diff_bytes=0)
                else:
                    _write_traj_result(wdir, "20261223_000001_baseline", "baseline", bdir, 160.0, cos=1.0, maxabs=0.0, diff_bytes=0)
                    _write_traj_result(wdir, "20261223_000002_e1-final", "e1-final", bdir, 140.0, cos=0.9996, maxabs=1e-3, diff_bytes=12)

            # Also test PyTorch backend workspace export + batch index
            ws_pt = os.path.join(tmp, "ws_pt")
            subprocess.run(
                [
                    sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"),
                    "--dir", ws_pt, "--name", "pt-model", "--backend", "pytorch",
                    "--board", "10.64.61.147", "--chip", "J6P", "--freq-hz", "1500000000",
                    "--cores", "0", "--runner-dir", fake_runner,
                ],
                check=True,
            )
            subprocess.run(
                [sys.executable, "-I", os.path.join(SCRIPTS_DIR, "init_workspace.py"), "--dir", ws_pt, "--lock-shared"],
                check=True,
            )
            bdir_pt = os.path.join(ws_pt, "build", "20261223_final")
            os.makedirs(bdir_pt, exist_ok=True)
            pt_hbm = os.path.join(bdir_pt, "model.hbm")
            with open(pt_hbm, "wb") as fh:
                fh.write(b"PT_FAKE_HBM")
            _write_json(
                os.path.join(bdir_pt, "build.json"),
                {
                    "backend": "pytorch",
                    "hbm": pt_hbm,
                    "hbm_sha256": _sha256_bytes(b"PT_FAKE_HBM"),
                    "toolchain": tp.probe_toolchain(include_pytorch=False),
                },
            )
            _write_traj_result(ws_pt, "20261223_000001_baseline", "baseline", bdir_pt, 300.0, cos=1.0, maxabs=0.0, diff_bytes=0)
            _write_traj_result(ws_pt, "20261223_000002_final", "final", bdir_pt, 250.0, cos=1.0, maxabs=0.0, diff_bytes=0)

            out_dir = os.path.join(tmp, "batch_recipes")
            idx = er.export_recipes([ws_e0, ws_pt], out_dir=out_dir, e1_workspace=ws_e1, tier_filter="accepted")
            self.assertEqual(idx["total_recipes"], 3)
            self.assertEqual(idx["tiers_summary"], {"e0": 2, "e1": 1})
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "dual-model__e0.sh")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "dual-model__e1.sh")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "pt-model__e0.sh")))
            with open(os.path.join(out_dir, "pt-model__e0.sh"), encoding="utf-8") as fh:
                pt_sh_text = fh.read()
            self.assertIn("MODEL_REPO_DIR", pt_sh_text)
            self.assertIn("CKPT_PATH", pt_sh_text)

            # Verify Deliverable B summary HTML auto-links deliverables/recipes/index.json in Section 8
            ws_recipes_dir = os.path.join(ws_e0, "deliverables", "recipes")
            er.export_recipes([ws_e0], out_dir=ws_recipes_dir, e1_workspace=ws_e1, tier_filter="accepted")
            import build_ako_summary_report as bsr

            html_doc = bsr.build_summary_html(e0_ws=ws_e0, e1_ws=ws_e1)
            self.assertIn("deliverables/recipes/index.json", html_doc)
            self.assertIn("export-recipes", html_doc)
        finally:
            _rmtree_force(tmp)


if __name__ == "__main__":
    unittest.main()
