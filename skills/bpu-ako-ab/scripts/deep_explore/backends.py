#!/usr/bin/env python3
"""Compile & Board Evaluation Backends for AKO v3.5r2 `deep-explore`.

Implements verified R-07, R-12, and Fail-Closed safeguards:
  - `build_aidi_worker_script`: injects `ulimit -s 65536 || true` + `OMP_STACKSIZE=64M`,
    preserves `HBDK_PYTHON`/`HBDK_PYTHONPATH`, and validates every `explicit_env` identifier.
  - `select_dedicated_boards`: defaults to `--no-shared-boards` (excludes shared `10.64.61.25`).
  - `parse_board_eval_from_result_dict`: Fail-Closed parser rejecting missing/negative `median_us`,
    `noise_us`, `ddr_ratio`, `COMPILED != True`, `CORRECT != True`, or `mock == True`.
  - `WorkspaceLocalCompileBackend`: per-arm `compile_batch_safe` fault isolation + clean restore
    (deleting newly created `solution/*.json` files that did not exist before).
  - `WorkspaceBenchBoardBackend`: stages trial `solution/*.json` AND verifies that the benched
    `build/<label>_<ts>/model.hbm` SHA-256 equals the candidate `hbm_sha256` (Fail-Closed).
"""
from __future__ import annotations

import contextlib
import dataclasses
import glob
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HWPERF_SCRIPTS = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "bpu-hwperf-analyzer", "scripts"))
POST_FOLD_DIR = os.path.join(SCRIPT_DIR, "post_fold")
for _p in (SCRIPT_DIR, HWPERF_SCRIPTS, POST_FOLD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ako_contracts as ac  # noqa: E402
import chip_specs  # noqa: E402
import compiler_presets as cp  # noqa: E402
import pfir_ir_utils as pfir_u  # noqa: E402
from deep_explore.checkpoint_store import TrialSpec  # noqa: E402

AIDI_STACK_ULIMIT_KB = 65536
AIDI_OMP_STACKSIZE = "64M"
GREY_ZONE_LO_NOISE_MULT = -3.0
GREY_ZONE_HI_NOISE_MULT = 1.5
FAIL_DIFF_BYTES_SENTINEL = 999_999_999
TRACKED_SOLUTION_JSONS = ("qat_bc_equiv_spec.json", "qat_bc_recipe.json", "compile_opts.json", "pfir_spec.json")


@dataclasses.dataclass(frozen=True)
class CompileArtifact:
    trial_id: str
    family: str
    hbm_path: str
    hbm_sha256: str
    tmp7_cycles: float = 0.0
    off_l1_bytes: int = 0
    sync_op_count: int = 0
    critical_bubble_cycles: float = 0.0


@dataclasses.dataclass(frozen=True)
class BoardEvalResult:
    trial_id: str
    board_ip: str
    median_us: float
    noise_us: float
    diff_bytes: int
    min_cos: float
    ddr_ratio: float
    mac_util_pct: float
    paired_recheck_used: bool = False
    waterfall_factors_us: Optional[Dict[str, float]] = None


def build_aidi_worker_script(
    *,
    python_bin: str,
    build_cmd: Sequence[str],
    explicit_env: Mapping[str, Any],
    jobs: int = 96,
    tier: str = "E0",
    allow_tight_retry_2: bool = False,
) -> str:
    """Render an AIDI worker shell wrapper enforcing R-07 stack ulimit & R-04 clean env."""
    _, clean_env = cp.validate_explicit_env(
        explicit_env, tier=tier, allow_tight_retry_2=allow_tight_retry_2
    )
    bare_list = " ".join(cp.KNOWN_BARE_COMPILER_ENVS)
    quoted_cmd = " ".join(shlex.quote(str(tok)) for tok in build_cmd)

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "# AKO v3.5r2 R-07: Prevent deep MLIR recursion SIGSEGV on AIDI/LSF workers",
        f"ulimit -s {AIDI_STACK_ULIMIT_KB} || true",
        f"export OMP_STACKSIZE={AIDI_OMP_STACKSIZE}",
        "export OMP_NUM_THREADS=1",
        "# AKO v3.5r2 R-04: Scrub bare & prefixed compiler knobs before injecting explicit_env",
        f"for _b in {bare_list}; do unset \"$_b\" || true; done",
        "while IFS='=' read -r _k _; do",
        "  case \"$_k\" in",
        "    HBDK_PYTHON|HBDK_PYTHONPATH) ;;",
        "    HBDK_*|DEV_B30_*|DEV_B30P_*|DEV_B30G_*|DEV_ENABLE_*|DEV_DISABLE_*) unset \"$_k\" || true ;;",
        "  esac",
        "done < <(env)",
        f"export AKO_COMPILE_JOBS={int(jobs)}",
    ]
    if python_bin:
        lines.append(f"export HBDK_PYTHON={shlex.quote(str(python_bin))}")
    for k, v in sorted(clean_env.items()):
        if not cp.is_valid_env_key_identifier(k):
            raise ValueError(f"Refusing unsafe shell env identifier: {k!r}")
        safe_v = str(v).replace("'", "'\"'\"'")
        lines.append(f"export {k}='{safe_v}'")
    lines.append(f"exec {quoted_cmd}")
    return "\n".join(lines) + "\n"


_CHIP_KEY_ALIASES = {
    "j6p": "j6p", "nash-p": "j6p", "nash_p": "j6p", "b30p": "j6p", "b30pa": "j6p", "bpu_march_bpu30p": "j6p",
    "j6h": "j6h", "nash-h": "j6h", "nash_h": "j6h", "b30h": "j6h", "bpu_march_bpu30h": "j6h",
    "j6m": "j6m", "nash-m": "j6m", "nash_m": "j6m", "b30g2": "j6m", "b30ga": "j6m", "bpu_march_bpu30g2": "j6m",
    "s6p": "s6p", "starry-p": "s6p", "nash-starry-p": "s6p", "nash_starry_p": "s6p", "b30gua": "s6p", "bpu_march_bpu30gua": "s6p",
    "j6e": "j6e", "nash-e": "j6e", "nash_e": "j6e", "b30g": "j6e", "bpu_march_bpu30g": "j6e",
}


def _normalize_chip_key_safe(chip: str) -> str:
    raw = str(chip or "j6p").strip().lower()
    if raw in _CHIP_KEY_ALIASES:
        return _CHIP_KEY_ALIASES[raw]
    try:
        return str(chip_specs.normalize_chip_key(raw)).strip().lower()
    except Exception:
        return raw


def select_dedicated_boards(
    *,
    chip: str = "j6p",
    allow_shared_boards: bool = False,
) -> List[Dict[str, Any]]:
    """Return eligible physical BPU boards for `deep-explore` (`--no-shared-boards` by default)."""
    target_chip = _normalize_chip_key_safe(chip)
    out: List[Dict[str, Any]] = []
    for ip, info in chip_specs.DEFAULT_BOARDS.items():
        if _normalize_chip_key_safe(str(info.get("chip_key") or "")) != target_chip:
            continue
        is_shared = bool(info.get("is_shared")) or ("shared" in str(info.get("role") or "").lower())
        if is_shared and not allow_shared_boards:
            continue
        out.append({"ip": ip, **info})
    return out


def parse_board_eval_from_result_dict(
    parsed: Mapping[str, Any],
    prof: Mapping[str, Any],
    *,
    trial_id: str,
    board_ip: str,
    board_meta: Optional[Mapping[str, Any]] = None,
    allow_mock: bool = False,
) -> BoardEvalResult:
    """Fail-Closed conversion from `check_gates.parse_result()` output to `BoardEvalResult`."""
    if parsed.get("mock") and not allow_mock:
        raise RuntimeError(f"Trial '{trial_id}' produced MOCK=True result under live board mode")
    if parsed.get("compiled") is not True or parsed.get("correct") is not True:
        raise RuntimeError(f"Trial '{trial_id}' failed build/correctness: {parsed.get('compiled')}/{parsed.get('correct')}")

    med_raw, noise_raw, ddr_raw = parsed.get("median_us"), parsed.get("noise_us"), parsed.get("ddr_ratio")
    if med_raw is None or float(med_raw) <= 0.0:
        raise RuntimeError(f"Trial '{trial_id}' missing positive median_us: {med_raw!r}")
    if noise_raw is None or float(noise_raw) < 0.0:
        raise RuntimeError(f"Trial '{trial_id}' missing valid noise_us: {noise_raw!r}")
    if ddr_raw is None or float(ddr_raw) < 0.0:
        raise RuntimeError(f"Trial '{trial_id}' missing valid ddr_ratio: {ddr_raw!r}")

    corr_map = parsed.get("corr") or {}
    if not isinstance(corr_map, Mapping) or not corr_map:
        raise RuntimeError(f"Trial '{trial_id}' missing CORR accuracy records in result.txt")

    cos_vals: List[float] = []
    diff_total = 0
    for role_rec in corr_map.values():
        c_v = role_rec.get("cos")
        cos_vals.append(float(c_v) if c_v is not None else 0.0)
        db_v = role_rec.get("diff_bytes")
        if db_v is not None:
            diff_total += int(db_v)
        elif c_v == 1.0 and (role_rec.get("maxabs") is None or float(role_rec["maxabs"]) == 0.0):
            diff_total += 0
        else:
            diff_total += FAIL_DIFF_BYTES_SENTINEL

    actual_ip = str((board_meta or {}).get("board_ip") or board_ip)
    tae_pct = float(((prof.get("core0") or {}).get("unit_pct") or {}).get("TAE") or 0.0)
    return BoardEvalResult(
        trial_id=trial_id,
        board_ip=actual_ip,
        median_us=float(med_raw),
        noise_us=float(noise_raw),
        diff_bytes=diff_total,
        min_cos=min(cos_vals) if cos_vals else 0.0,
        ddr_ratio=float(ddr_raw),
        mac_util_pct=tae_pct,
    )


class BaseBoardEvalBackend:
    """Base board evaluator providing automatic `Champ -> Cand -> Champ` grey-zone re-verification."""

    def measure_single(self, trial_id: str, board_ip: str, spec: Optional[TrialSpec] = None) -> BoardEvalResult:
        _ = (trial_id, board_ip, spec)
        raise NotImplementedError

    def evaluate_with_grey_zone_recheck(
        self,
        *,
        cand_trial_id: str,
        champ_trial_id: str,
        champ_median_us: float,
        champ_noise_us: float,
        board_ip: str,
        cand_spec: Optional[TrialSpec] = None,
        champ_spec: Optional[TrialSpec] = None,
    ) -> BoardEvalResult:
        first = self.measure_single(cand_trial_id, board_ip, spec=cand_spec)
        eff_noise = max(float(champ_noise_us), float(first.noise_us), 1.0)
        raw_gain = float(champ_median_us) - float(first.median_us)

        if GREY_ZONE_LO_NOISE_MULT * eff_noise <= raw_gain <= GREY_ZONE_HI_NOISE_MULT * eff_noise and cand_trial_id != champ_trial_id:
            c1 = self.measure_single(champ_trial_id, board_ip, spec=champ_spec)
            x1 = self.measure_single(cand_trial_id, board_ip, spec=cand_spec)
            c2 = self.measure_single(champ_trial_id, board_ip, spec=champ_spec)
            champ_anchor = 0.5 * (float(c1.median_us) + float(c2.median_us))
            paired_delta = champ_anchor - float(x1.median_us)
            adjusted_median = float(champ_median_us) - paired_delta
            paired_noise = max(abs(float(c1.median_us) - float(c2.median_us)) * 0.5, float(x1.noise_us))
            return dataclasses.replace(
                x1,
                median_us=round(adjusted_median, 3),
                noise_us=round(paired_noise, 3),
                paired_recheck_used=True,
            )
        return first


class MockCompileBackend:
    def __init__(self, compile_fn: Callable[[TrialSpec], CompileArtifact]) -> None:
        self._compile_fn = compile_fn

    def compile_batch(self, specs: Sequence[TrialSpec]) -> List[CompileArtifact]:
        return [self._compile_fn(s) for s in specs]

    def compile_batch_safe(self, specs: Sequence[TrialSpec]) -> Tuple[List[CompileArtifact], Dict[str, str]]:
        arts: List[CompileArtifact] = []
        errors: Dict[str, str] = {}
        for s in specs:
            try:
                arts.append(self._compile_fn(s))
            except Exception as exc:
                errors[s.trial_id] = f"{type(exc).__name__}: {exc}"
        return arts, errors


class MockBoardEvalBackend(BaseBoardEvalBackend):
    def __init__(
        self,
        *,
        measure_fn: Optional[Callable[[str, str], BoardEvalResult]] = None,
        spec_measure_fn: Optional[Callable[[TrialSpec, str], BoardEvalResult]] = None,
    ) -> None:
        self._measure_fn = measure_fn
        self._spec_measure_fn = spec_measure_fn
        self._spec_registry: Dict[str, TrialSpec] = {}

    def register_spec(self, spec: TrialSpec) -> None:
        self._spec_registry[spec.trial_id] = spec

    def measure_single(self, trial_id: str, board_ip: str, spec: Optional[TrialSpec] = None) -> BoardEvalResult:
        if spec is not None:
            self._spec_registry[trial_id] = spec
        if self._measure_fn is not None:
            return self._measure_fn(trial_id, board_ip)
        eff_spec = spec or self._spec_registry.get(trial_id)
        if self._spec_measure_fn is not None and eff_spec is not None:
            return self._spec_measure_fn(eff_spec, board_ip)
        raise RuntimeError(f"MockBoardEvalBackend has no handler for trial '{trial_id}'")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _snapshot_and_restore_solution(sol_dir: str) -> Iterator[None]:
    """Snapshot `solution/*.json` and restore exact prior state (removing newly created files)."""
    os.makedirs(sol_dir, exist_ok=True)
    backups: Dict[str, Optional[bytes]] = {}
    for fn in TRACKED_SOLUTION_JSONS:
        fp = os.path.join(sol_dir, fn)
        if os.path.isfile(fp):
            with open(fp, "rb") as bfh:
                backups[fn] = bfh.read()
        else:
            backups[fn] = None
    try:
        yield
    finally:
        for fn, raw_b in backups.items():
            fp = os.path.join(sol_dir, fn)
            if raw_b is not None:
                with open(fp, "wb") as rfh:
                    rfh.write(raw_b)
            elif os.path.isfile(fp):
                os.remove(fp)


def _normalize_env_tier(tier: str) -> str:
    t = str(tier or "E0").strip().upper()
    return "E0" if t in ("E0", "E0_PFIR") else t


def _stage_spec_into_solution(
    sol_dir: str,
    spec: TrialSpec,
    jobs: Optional[int] = None,
    *,
    chip_or_march: str = "j6p",
    clean_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    with open(os.path.join(sol_dir, "qat_bc_equiv_spec.json"), "w", encoding="utf-8") as fh:
        json.dump(spec.equiv_spec, fh, indent=2)
    with open(os.path.join(sol_dir, "qat_bc_recipe.json"), "w", encoding="utf-8") as fh:
        json.dump(spec.hpc_recipe, fh, indent=2)
    opts_payload = {**spec.compile_opts, **({"jobs": int(jobs)} if jobs is not None else {})}
    if clean_env is not None:
        opts_payload["explicit_env"] = dict(clean_env)
    with open(os.path.join(sol_dir, "compile_opts.json"), "w", encoding="utf-8") as fh:
        json.dump(opts_payload, fh, indent=2)
    pfir_path = os.path.join(sol_dir, "pfir_spec.json")
    if isinstance(spec.pfir_spec, Mapping) and pfir_u.has_active_pfir_pass(spec.pfir_spec):
        norm_pfir = pfir_u.validate_pfir_spec(spec.pfir_spec, chip_or_march=chip_or_march)
        with open(pfir_path, "w", encoding="utf-8") as fh:
            json.dump(norm_pfir, fh, indent=2)
    elif os.path.isfile(pfir_path):
        os.remove(pfir_path)
    return opts_payload


def _parse_static_l1_metrics(build_dir: str) -> Dict[str, Any]:
    """Extract genuine 3-ledger static metrics (`tmp_*_perf.json` via `agentic_hbdk_bridge`),
    replacing the legacy bug where `os.path.getsize('model.hbm')` was mistaken for `off_l1_bytes`.
    """
    import glob as _glob
    from substrate.agentic_hbdk_bridge import analyze_whitebox_diagnostics

    perf_cands = sorted(
        _glob.glob(os.path.join(build_dir, "tmp_*_perf.json*"))
        + _glob.glob(os.path.join(build_dir, "*_perf.json"))
    )
    if perf_cands:
        diag = analyze_whitebox_diagnostics(perf_json_path=perf_cands[-1])
        m = diag["static_l1_metrics"]
        if m.get("counters_measured") or float(m.get("tmp7_cycles") or 0.0) > 0.0:
            return {
                "tmp7_cycles": float(m["tmp7_cycles"]),
                "off_l1_bytes": int(m["off_l1_bytes"]),
                "sync_op_count": int(m["sync_op_count"]),
                "critical_bubble_cycles": float(m["critical_bubble_cycles"]),
            }

    rep_path = os.path.join(build_dir, "qat_apply_report.json")
    rep: Dict[str, Any] = {}
    if os.path.isfile(rep_path):
        with open(rep_path, encoding="utf-8") as fh:
            rep = json.load(fh)

    log_chunks: List[str] = []
    rem = rep.get("compiler_remarks")
    if isinstance(rem, Mapping):
        log_chunks.extend(str(x) for x in (rem.get("remark_excerpts") or []))
    elif rem:
        log_chunks.append(str(rem))

    clog = rep.get("compile_log")
    if isinstance(clog, str) and os.path.isfile(clog):
        with open(clog, encoding="utf-8", errors="replace") as lfh:
            log_chunks.append(lfh.read())

    combined = "\n".join(log_chunks)
    tmp7 = 0.0
    for m_re in re.finditer(r"total\s+cycles\s*[:=]\s*([0-9.]+)", combined, flags=re.IGNORECASE):
        tmp7 = max(tmp7, float(m_re.group(1)))
    off_l1_val = 0
    for m_ddr in re.finditer(r"(?:ddr|off[-_ ]?l1)\s+bytes[^\n:=]*[:=]\s*([0-9]+)", combined, flags=re.IGNORECASE):
        off_l1_val += int(m_ddr.group(1))
    sync_cnt = len(re.findall(r"b30\.sync|hbdk\.sync", combined))
    return {
        "tmp7_cycles": tmp7,
        "off_l1_bytes": int(off_l1_val),
        "sync_op_count": int(sync_cnt),
        "critical_bubble_cycles": 0.0,
    }


class WorkspaceLocalCompileBackend:
    """Real AKO workspace compiler with per-arm fault isolation & clean `solution/*.json` restore."""

    def __init__(
        self,
        workspace: str,
        jobs: int = 16,
        *,
        core_num: Optional[int] = None,
        chip: str = "j6p",
        allow_tight_retry_2: bool = False,
    ) -> None:
        self.workspace = os.path.abspath(workspace)
        self.jobs = int(jobs)
        self.core_num = int(core_num) if core_num is not None else None
        self.chip = str(chip or "j6p").strip()
        self.allow_tight_retry_2 = bool(allow_tight_retry_2)

    def _load_plan_doc(self) -> Dict[str, Any]:
        plan_p = os.path.join(self.workspace, "plan.json")
        if os.path.isfile(plan_p):
            with open(plan_p, encoding="utf-8") as fh:
                doc = json.load(fh)
            if isinstance(doc, dict):
                return doc
        return {}

    def _compile_one(self, sol_dir: str, spec: TrialSpec) -> CompileArtifact:
        plan_doc = self._load_plan_doc()
        eff_chip = str(plan_doc.get("chip") or self.chip or "j6p").strip()
        _, default_march = ac.normalize_chip_and_march(eff_chip)
        march_s = str(plan_doc.get("march_perf") or default_march).strip() or default_march
        eff_core_num = (
            self.core_num
            if self.core_num is not None
            else max(1, len(plan_doc.get("cores") or [0]))
        )
        eff_allow_tr2 = bool(self.allow_tight_retry_2 or spec.allow_tight_retry_2)
        child_env, _, clean_env = cp.scrub_and_apply_explicit_env(
            os.environ,
            spec.compile_opts.get("explicit_env"),
            tier=_normalize_env_tier(spec.tier),
            strict=True,
            allow_tight_retry_2=eff_allow_tr2,
        )
        opts_payload = _stage_spec_into_solution(
            sol_dir, spec, jobs=self.jobs, chip_or_march=march_s, clean_env=clean_env
        )
        bdir = os.path.join(self.workspace, "build", f"deep_{spec.trial_id}")
        build_py = os.path.join(sol_dir, "build.py")
        cmd = [sys.executable, build_py, "--out", bdir, "--label", spec.trial_id]
        subprocess.run(cmd, cwd=self.workspace, env=child_env, check=True)
        hbm_p = os.path.join(bdir, "model.hbm")

        # Persist sanitized effective_env into build.json for strict provenance parity
        bjson_p = os.path.join(bdir, "build.json")
        if os.path.isfile(bjson_p):
            with open(bjson_p, encoding="utf-8") as bfh:
                bdoc_eff = json.load(bfh)
            if isinstance(bdoc_eff, dict):
                bdoc_eff["effective_env"] = dict(clean_env)
                with open(bjson_p, "w", encoding="utf-8") as wfh:
                    json.dump(bdoc_eff, wfh, indent=2)

        # Legacy workspace compatibility: if `build.py` predates `pfir_spec.json`, run Stage 3.5 post-fold tail here
        if isinstance(spec.pfir_spec, Mapping) and pfir_u.has_active_pfir_pass(spec.pfir_spec):
            with open(build_py, encoding="utf-8", errors="replace") as bfh:
                build_src = bfh.read()
            if "pfir_spec.json" not in build_src:
                conv_bc = os.path.join(bdir, "model_convert.bc")
                if not os.path.isfile(conv_bc):
                    raise RuntimeError(f"Missing {conv_bc} needed for legacy-workspace Stage 3.5 post-fold tail")
                pf_driver = os.path.join(POST_FOLD_DIR, "post_fold_driver.py")
                pf_passes = os.path.join(POST_FOLD_DIR, "pfir_passes.py")
                pf_spec_p = os.path.join(sol_dir, "pfir_spec.json")
                anchor_s = str(spec.pfir_spec.get("anchor_pass") or pfir_u.DEFAULT_ANCHOR_PASS)
                snap_bc = os.path.join(bdir, "post_fold_snapshot.bc")
                mut_bc = os.path.join(bdir, "post_fold_mutated.bc")
                id_hbm = os.path.join(bdir, "post_fold_identity_check.hbm")
                tmp_hbm = os.path.join(bdir, "model_post_fold.tmp.hbm")
                common_flags = [
                    "--march", march_s,
                    "--opt", str(int(opts_payload.get("opt", 2))),
                    "--balance", str(int(opts_payload.get("balance", 100))),
                    "--jobs", str(int(self.jobs)),
                    "--core-num", str(int(eff_core_num)),
                    "--anchor-pass", anchor_s,
                    "--enable-hpc" if opts_payload.get("enable_hpc") is not False else "--disable-hpc",
                    "--no-debug" if opts_payload.get("debug") is False else "--debug",
                ]
                if opts_payload.get("max_layer_group_size") is not None:
                    common_flags.extend(["--max-lg-size", str(int(opts_payload["max_layer_group_size"]))])
                if opts_payload.get("max_l2m_size") is not None:
                    common_flags.extend(["--max-l2m-bytes", str(int(opts_payload["max_l2m_size"]))])
                elif opts_payload.get("max_l2m_mb") is not None:
                    common_flags.extend(["--max-l2m-bytes", str(int(float(opts_payload["max_l2m_mb"]) * 1024 * 1024))])
                subprocess.run(
                    [sys.executable, pf_driver, "snapshot", "--in-bc", conv_bc, "--out-bc", snap_bc, *common_flags],
                    cwd=self.workspace, env=child_env, check=True,
                )
                # Gate G3.8 identity-verify BEFORE replacing model.hbm so core_num / L2M contract cannot drift silently
                subprocess.run(
                    [sys.executable, pf_driver, "resume", "--in-bc", snap_bc, "--out-hbm", id_hbm, *common_flags],
                    cwd=self.workspace, env=child_env, check=True,
                )
                id_proc = subprocess.run(
                    [sys.executable, pf_driver, "identity-verify", "--ref-hbm", hbm_p, "--cand-hbm", id_hbm],
                    cwd=self.workspace, env=child_env, capture_output=True, text=True, check=False,
                )
                id_rep = json.loads(id_proc.stdout) if id_proc.stdout.strip().startswith("{") else {}
                if id_proc.returncode != 0 or not id_rep.get("ok"):
                    raise RuntimeError(
                        f"Legacy Stage 3.5 identity-verify failed for {spec.trial_id} "
                        f"(rc={id_proc.returncode}): {id_proc.stderr.strip() or id_rep}"
                    )
                subprocess.run(
                    [sys.executable, pf_passes, "apply", "--in-bc", snap_bc, "--out-bc", mut_bc, "--spec", pf_spec_p, "--march", march_s],
                    cwd=self.workspace, env=child_env, check=True,
                )
                subprocess.run(
                    [sys.executable, pf_driver, "resume", "--in-bc", mut_bc, "--out-hbm", tmp_hbm, *common_flags],
                    cwd=self.workspace, env=child_env, check=True,
                )
                os.replace(tmp_hbm, hbm_p)
                if os.path.isfile(bjson_p):
                    with open(bjson_p, encoding="utf-8") as bfh:
                        bdoc = json.load(bfh)
                    bdoc["hbm_sha256"] = _sha256_file(hbm_p)
                    bdoc["post_fold_stage3p5"] = True
                    bdoc["effective_env"] = dict(clean_env)
                    with open(bjson_p, "w", encoding="utf-8") as wfh:
                        json.dump(bdoc, wfh, indent=2)

        metrics = _parse_static_l1_metrics(bdir)
        return CompileArtifact(
            trial_id=spec.trial_id,
            family=spec.family,
            hbm_path=hbm_p,
            hbm_sha256=_sha256_file(hbm_p),
            **metrics,
        )

    def compile_batch_safe(self, specs: Sequence[TrialSpec]) -> Tuple[List[CompileArtifact], Dict[str, str]]:
        sol_dir = os.path.join(self.workspace, "solution")
        out: List[CompileArtifact] = []
        errors: Dict[str, str] = {}
        with _snapshot_and_restore_solution(sol_dir):
            for s in specs:
                try:
                    out.append(self._compile_one(sol_dir, s))
                except Exception as exc:
                    errors[s.trial_id] = f"{type(exc).__name__}: {exc}"
        return out, errors

    def compile_batch(self, specs: Sequence[TrialSpec]) -> List[CompileArtifact]:
        sol_dir = os.path.join(self.workspace, "solution")
        with _snapshot_and_restore_solution(sol_dir):
            return [self._compile_one(sol_dir, s) for s in specs]


class CompileFabricWorkspaceBackend:
    """`CompileFabric`-backed adapter for `DeepExploreRunner` (enforces mode & local size guards)."""

    def __init__(
        self,
        workspace: str,
        *,
        mode: str = "local",
        jobs: int = 16,
        core_num: Optional[int] = None,
        chip: str = "j6p",
        allow_tight_retry_2: bool = False,
        allow_cold_local_full_model: bool = False,
    ) -> None:
        from fabric.compile_fabric import CompileFabric, LOCAL_COLD_BC_SIZE_LIMIT_BYTES

        self.workspace = os.path.abspath(workspace)
        self._size_limit_bytes = LOCAL_COLD_BC_SIZE_LIMIT_BYTES
        self.fabric = CompileFabric(
            mode=mode,
            state_dir=os.path.join(self.workspace, "state", "fabric_state"),
            allow_cold_local_full_model=allow_cold_local_full_model,
        )
        self.mode = self.fabric.mode
        if self.mode != "local":
            raise RuntimeError(
                f"CompileFabric mode={self.mode!r} remote dispatch is not yet wired into DeepExploreRunner; "
                "use --compile-fabric local for local execution or run `ako_unified_driver.py plan-qat-bc --compile-mode aidi` "
                "to dispatch remote AIDI waves."
            )
        self._local = WorkspaceLocalCompileBackend(
            self.workspace,
            jobs=jobs,
            core_num=core_num,
            chip=chip,
            allow_tight_retry_2=allow_tight_retry_2,
        )

    def _enforce_local_bc_guard(self) -> None:
        if self.fabric.allow_cold_local_full_model:
            return
        plan_doc = self._local._load_plan_doc()
        bc_path = str(plan_doc.get("qat_bc") or plan_doc.get("input_bc") or "").strip()
        if bc_path and os.path.isfile(bc_path):
            size_b = os.path.getsize(bc_path)
            if size_b > self._size_limit_bytes:
                raise RuntimeError(
                    f"Local compile blocked by CompileFabric size guard: {bc_path} is {size_b} B > "
                    f"limit {self._size_limit_bytes} B; route to CompileFabric(mode='aidi')."
                )

    def compile_batch_safe(self, specs: Sequence[TrialSpec]) -> Tuple[List[CompileArtifact], Dict[str, str]]:
        self._enforce_local_bc_guard()
        return self._local.compile_batch_safe(specs)

    def compile_batch(self, specs: Sequence[TrialSpec]) -> List[CompileArtifact]:
        self._enforce_local_bc_guard()
        return self._local.compile_batch(specs)


def _verify_benched_hbm_sha(parsed: Mapping[str, Any], expected_sha: str, trial_id: str) -> None:
    """Verify the HBM actually benchmarked by `bench.sh` matches `expected_sha` (Fail-Closed)."""
    bench_build = str(parsed.get("build") or "").strip()
    if not bench_build or bench_build == "none":
        raise RuntimeError(f"result.txt missing valid build=<dir> for live trial '{trial_id}': {bench_build!r}")
    benched_hbm = os.path.join(bench_build, "model.hbm")
    if not os.path.isfile(benched_hbm):
        raise RuntimeError(f"Benched HBM missing at {benched_hbm} for trial '{trial_id}'")
    actual_sha = _sha256_file(benched_hbm)
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Benched HBM SHA mismatch for trial '{trial_id}': expected {expected_sha[:16]}, got {actual_sha[:16]}"
        )
    build_json_p = os.path.join(bench_build, "build.json")
    if os.path.isfile(build_json_p):
        with open(build_json_p, encoding="utf-8") as bfh:
            rec_sha = str((json.load(bfh) or {}).get("hbm_sha256") or "")
        if rec_sha and rec_sha != expected_sha:
            raise RuntimeError(
                f"build.json HBM SHA mismatch for trial '{trial_id}': expected {expected_sha[:16]}, got {rec_sha[:16]}"
            )


class WorkspaceBenchBoardBackend(BaseBoardEvalBackend):
    """Real AKO workspace board evaluator delegating to `scripts/bench.sh` with HBM SHA verification."""

    def __init__(
        self,
        workspace: str,
        allow_mock: bool = False,
        *,
        chip: str = "j6p",
        allow_tight_retry_2: bool = False,
    ) -> None:
        self.workspace = os.path.abspath(workspace)
        self.allow_mock = allow_mock
        self.chip = str(chip or "j6p").strip()
        self.allow_tight_retry_2 = bool(allow_tight_retry_2)

    def measure_single(self, trial_id: str, board_ip: str, spec: Optional[TrialSpec] = None) -> BoardEvalResult:
        bdir = os.path.join(self.workspace, "build", f"deep_{trial_id}")
        hbm_p = os.path.join(bdir, "model.hbm")
        if not os.path.isfile(hbm_p):
            raise RuntimeError(f"Compiled HBM missing for trial '{trial_id}' at {hbm_p}")
        expected_sha = _sha256_file(hbm_p)

        sol_dir = os.path.join(self.workspace, "solution")
        explicit_env = (spec.compile_opts.get("explicit_env") if spec is not None else None) or {}
        tier = _normalize_env_tier(spec.tier if spec is not None else "E0")
        eff_allow_tr2 = bool(self.allow_tight_retry_2 or (spec.allow_tight_retry_2 if spec is not None else False))
        env, _, clean_env = cp.scrub_and_apply_explicit_env(
            os.environ,
            explicit_env,
            tier=tier,
            strict=True,
            allow_tight_retry_2=eff_allow_tr2,
        )
        env["AKO_BOARD_IP"] = board_ip
        env["AKO_PREBUILT_HBM"] = hbm_p
        cmd = ["bash", os.path.join(self.workspace, "scripts", "bench.sh"), trial_id]
        with _snapshot_and_restore_solution(sol_dir):
            if spec is not None:
                _stage_spec_into_solution(sol_dir, spec, chip_or_march=self.chip, clean_env=clean_env)
            subprocess.run(cmd, cwd=self.workspace, env=env, check=True)

        cands = sorted(glob.glob(os.path.join(self.workspace, "trajectory", f"*_{trial_id}", "result.txt")))
        if not cands:
            raise RuntimeError(f"bench.sh did not emit trajectory/*_{trial_id}/result.txt")
        import check_gates as cg  # noqa: E402

        traj_dir = os.path.dirname(cands[-1])
        parsed = cg.parse_result(cands[-1])
        if not self.allow_mock:
            _verify_benched_hbm_sha(parsed, expected_sha, trial_id)

        prof_p = os.path.join(traj_dir, "prof_summary.json")
        meta_p = os.path.join(traj_dir, "board_meta.json")
        prof: Dict[str, Any] = {}
        bmeta: Dict[str, Any] = {}
        if os.path.isfile(prof_p):
            with open(prof_p, encoding="utf-8") as pfh:
                prof = json.load(pfh)
        if os.path.isfile(meta_p):
            with open(meta_p, encoding="utf-8") as mfh:
                bmeta = json.load(mfh)
        return parse_board_eval_from_result_dict(
            parsed, prof, trial_id=trial_id, board_ip=board_ip, board_meta=bmeta, allow_mock=self.allow_mock
        )
