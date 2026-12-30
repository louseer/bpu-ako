#!/usr/bin/env python3
"""Create or lock an AKO experiment workspace for the unified `bpu-ako-ab` skill.

Supports BOTH optimization backends under the same CORR / NOISE / HACK gates:
  - `--backend pytorch` (default): Level A PyTorch / HBIR Python rewrites + Level B compile options
  - `--backend qat_bc`: Export-free QAT `.bc` optimization orchestrated via `bpu-qat-bc-equiv-opt` + `bpu-qat-bc-hpc-opt`
    (pre-convert algebraic equivalence passes, L1M/L2M block-level HpcContext, baseline L2M lock, and single-point `lg=60` compile options)

Supports all 15 J6P / J6H / J6M / S6P development boards in `~/.horizon/.env.board` / `boards.json`
(including `--board auto` live pool selection via `board_pool.py`) and dynamically scales
compute peak TOPS from live on-board BPU clock frequency (`--freq-hz` / `--probe-live-freq`).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from typing import NoReturn, Optional

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(SKILL_ROOT, "scripts")
TEMPLATES = os.path.join(SKILL_ROOT, "templates")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import recipe_matcher as _recipe_matcher  # noqa: E402

HWPERF_SCRIPTS = os.path.abspath(
    os.path.join(SKILL_ROOT, "..", "bpu-hwperf-analyzer", "scripts")
)
if os.path.isdir(HWPERF_SCRIPTS) and HWPERF_SCRIPTS not in sys.path:
    sys.path.insert(0, HWPERF_SCRIPTS)

try:
    import chip_specs as _chip_specs  # type: ignore
except ImportError:
    _chip_specs = None

try:
    import board_pool as _board_pool  # type: ignore
except ImportError:
    _board_pool = None

BOARDS = {
    "10.64.32.229": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.237": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/tmp",
    },
    "10.103.122.129": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.115": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.232": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.61.147": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.68.6.101": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/userdata/oe-skill-test",
    },
    "10.64.61.25": {
        "chip": "J6P",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": True,
        "workdir": "/tmp",
    },
    "10.103.43.130": {
        "chip": "J6H",
        "march_perf": "nash-h",
        "march_compile": "nash_h",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.133": {
        "chip": "J6H",
        "march_perf": "nash-h",
        "march_compile": "nash_h",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.103.43.129": {
        "chip": "J6H",
        "march_perf": "nash-h",
        "march_compile": "nash_h",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 204.0,
        "whole_chip_l2m_mb": 24.0,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.91": {
        "chip": "J6M",
        "march_perf": "nash-m",
        "march_compile": "nash_m",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 76.8,
        "whole_chip_l2m_mb": 0.0,
        "tae_per_core": 3,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.86": {
        "chip": "J6M",
        "march_perf": "nash-m",
        "march_compile": "nash_m",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 76.8,
        "whole_chip_l2m_mb": 0.0,
        "tae_per_core": 3,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.64.32.90": {
        "chip": "J6M",
        "march_perf": "nash-m",
        "march_compile": "nash_m",
        "clock_ghz": 1.5,
        "ddr_peak_gbps": 76.8,
        "whole_chip_l2m_mb": 0.0,
        "tae_per_core": 3,
        "is_shared": False,
        "workdir": "/map/oe-skill-test",
    },
    "10.103.122.120": {
        "chip": "S6P",
        "march_perf": "nash-starry-p",
        "march_compile": "nash_starry_p",
        "clock_ghz": 1.8,
        "ddr_peak_gbps": 273.0,
        "whole_chip_l2m_mb": 12.0,
        "is_shared": True,
        "workdir": "/tmp",
    },
}

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def die(msg) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def compute_tops_from_ghz(clock_ghz: float, tae_per_core: int = 4):
    # TAE * 4096 MAC/cycle * 2 ops/MAC * freq_ghz / 1e3 = 8.192 * TAE * freq_ghz (INT8);
    # INT16 is half of INT8.
    tae = max(1, int(tae_per_core or 4))
    return round(8.192 * tae * clock_ghz, 1), round(4.096 * tae * clock_ghz, 1)


def resolve_board_and_clock(board_ip: str, chip_arg: str, freq_hz: Optional[int] = None, probe_live: bool = False):
    if board_ip == "auto":
        if _board_pool is None:
            die("--board auto requires companion bpu-hwperf-analyzer/scripts/board_pool.py")
        statuses = _board_pool.probe_pool(chip=chip_arg.lower())
        picked = _board_pool.rank_and_select(statuses, count=1, min_disk_gb=1.0)
        if not picked:
            die(f"--board auto could not find an idle healthy {chip_arg} board in the pool")
        board_ip = picked[0]["board_ip"]
        print(f"[board_pool] auto-selected {chip_arg} board: {board_ip} ({picked[0]['name']})")

    info = dict(BOARDS[board_ip]) if board_ip in BOARDS else None
    if info is None and _chip_specs is not None:
        bcfg = _chip_specs.resolve_board_config(board_ip)
        ck = bcfg["chip_key"].upper()
        base = _chip_specs.BASE_CHIP_SPECS[bcfg["chip_key"]]
        info = {
            "chip": ck,
            "march_perf": base["march_perf"],
            "march_compile": base["march_compile"],
            "clock_ghz": base["ref_freq_hz"] / 1e9,
            "ddr_peak_gbps": base["ddr_peak_gbps"],
            "whole_chip_l2m_mb": base["whole_chip_l2m_mb"],
            "tae_per_core": round(float(base.get("int8_tops_per_ghz", 32.768)) / 8.192),
            "is_shared": bcfg["is_shared"],
            "workdir": bcfg["workdir"],
        }
    if info is None:
        die(f"--board must be one of {', '.join(sorted(BOARDS))} (or 'auto' / configured in ~/.horizon/.env.board)")
    info["board_ip"] = board_ip
    if chip_arg.upper() != info["chip"]:
        die(f"board {board_ip} is a {info['chip']}, not {chip_arg}")

    freq_source = "chip_default"
    if freq_hz and freq_hz > 0:
        info["clock_ghz"] = round(freq_hz / 1e9, 4)
        freq_source = "explicit"
    elif probe_live and _chip_specs is not None:
        live = _chip_specs.probe_board_live_freq(board_ip)
        if live and live.get("bpu_freq_hz"):
            info["clock_ghz"] = round(live["bpu_freq_hz"] / 1e9, 4)
            freq_source = "live_board_sysfs"

    int8_t, int16_t = compute_tops_from_ghz(info["clock_ghz"], info.get("tae_per_core", 4))
    info["int8_tops"] = int8_t
    info["int16_tops"] = int16_t
    info["freq_source"] = freq_source

    ck_lo = info["chip"].lower()
    is_j6m = ck_lo == "j6m"
    c_spec = {}
    if _chip_specs is not None:
        try:
            c_spec = _chip_specs.resolve_chip_spec(ck_lo, freq_ghz=info["clock_ghz"])
        except Exception:
            c_spec = {}
    info["num_cores"] = int(c_spec.get("num_cores", 1 if is_j6m else 4))
    info["l1m_per_core_mb"] = float(c_spec.get("l1m_per_core_mb", 6.0 if is_j6m else 8.0))
    info["aae_engines_per_core"] = int(c_spec.get("aae_engines_per_core", 3 if is_j6m else 6))
    info["vae_engines_per_core"] = int(c_spec.get("vae_engines_per_core", 3 if is_j6m else 5))
    info["ddr_qos_per_core_gbps"] = (
        float(c_spec["ddr_qos_per_core_gbps"])
        if c_spec.get("ddr_qos_per_core_gbps") is not None
        else (40.0 if is_j6m else None)
    )
    info["cmn_bus_peak_gbps"] = (
        float(c_spec["cmn_bus_peak_gbps"])
        if c_spec.get("cmn_bus_peak_gbps") is not None
        else (52.8 if is_j6m else None)
    )
    info["internal_march"] = str(
        c_spec.get("internal_march")
        or ("b30g2" if is_j6m else ("b30gua" if ck_lo == "s6p" else "b30p"))
    )
    info["bpu_arch"] = str(c_spec.get("bpu_arch") or ("B30GA" if is_j6m else "B30PA"))
    return info


def read_template(name):
    with open(os.path.join(TEMPLATES, name), encoding="utf-8") as fh:
        return fh.read()


def render(name, mapping):
    text = read_template(name)
    for k, v in mapping.items():
        text = text.replace(f"@@{k}@@", str(v))
    left = re.findall(r"@@[A-Z0-9_]+@@", text)
    if left:
        die(f"unrendered placeholder(s) in {name}: {sorted(set(left))}")
    return text


def write_file(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(path, mode)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_entries(root):
    rels = []
    shared = os.path.join(root, "shared")
    for dirpath, dirnames, filenames in os.walk(shared):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__",))
        for f in sorted(filenames):
            if f == "MANIFEST.sha256":
                continue
            rels.append(os.path.relpath(os.path.join(dirpath, f), root))
    bench = os.path.join(root, "scripts", "bench.sh")
    if os.path.isfile(bench):
        rels.append(os.path.join("scripts", "bench.sh"))
    return sorted(rels)


def lock_shared(root):
    if not os.path.isdir(os.path.join(root, "shared")):
        die(f"{root} has no shared/; run create mode first")
    entries = manifest_entries(root)
    if not entries:
        die("shared/ is empty; stage the workloads and reference first")
    mpath = os.path.join(root, "shared", "MANIFEST.sha256")
    with open(mpath, "w", encoding="utf-8") as fh:
        for rel in entries:
            fh.write(f"{sha256_file(os.path.join(root, rel))}  {rel}\n")
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, "shared")):
        for d in dirnames:
            p = os.path.join(dirpath, d)
            os.chmod(p, os.stat(p).st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
        for f in filenames:
            p = os.path.join(dirpath, f)
            if os.path.islink(p):
                continue
            os.chmod(p, os.stat(p).st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
    bench = os.path.join(root, "scripts", "bench.sh")
    os.chmod(bench, os.stat(bench).st_mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
    print(f"locked shared/ and scripts/bench.sh over {len(entries)} files")
    print(f"manifest: {mpath}")
    return entries


def git_init(root):
    if os.path.isdir(os.path.join(root, ".git")):
        return False
    try:
        subprocess.run(["git", "init", "-q", root], check=True)
        return True
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"WARN: git init failed: {e}", file=sys.stderr)
        return False


def parse_cores(text):
    cores = []
    try:
        cores = [int(x) for x in text.split(",") if x.strip() != ""]
    except ValueError:
        die(f"--cores must look like 0,1 (got {text!r})")
    if not cores or len(set(cores)) != len(cores) or min(cores) < 0:
        die(f"--cores must be distinct non-negative integers (got {text!r})")
    return cores


def create(args):
    root = os.path.abspath(os.path.expanduser(args.dir))
    if not NAME_RE.match(args.name):
        die("--name must match [A-Za-z0-9][A-Za-z0-9_.-]*")
    info = resolve_board_and_clock(
        args.board, args.chip, freq_hz=args.freq_hz, probe_live=args.probe_live_freq
    )
    args.board = info["board_ip"]

    raw_cores = args.cores
    if raw_cores is None or str(raw_cores).strip() == "":
        raw_cores = "0" if info["num_cores"] == 1 else "0,1"
    cores = parse_cores(raw_cores)
    max_cores = int(info["num_cores"])
    if len(cores) > max_cores or any(c >= max_cores for c in cores):
        die(
            f"--cores {cores} exceeds {info['chip']} physical core count ({max_cores}; "
            f"valid indices 0..{max_cores - 1})"
        )
    runner = os.path.abspath(os.path.expanduser(args.runner_dir))
    if not os.path.isdir(runner):
        die(f"--runner-dir not found: {runner}")

    perf_dir = os.path.abspath(os.path.expanduser(args.perf_skill_dir))
    if not os.path.isdir(perf_dir):
        fallback = os.path.abspath(os.path.expanduser("~/.claude/skills/bpu-offchip-perf"))
        if os.path.isdir(fallback):
            perf_dir = fallback
        else:
            die(f"--perf-skill-dir not found: {perf_dir}")
    bench_tool = os.path.join(perf_dir, "scripts", "board_bench.sh")
    if not os.path.isfile(bench_tool):
        die(f"companion board_bench.sh not found at {bench_tool}")

    qat_bc_skill = os.path.abspath(os.path.expanduser(args.qat_bc_skill_dir))
    qat_bc_equiv_skill = os.path.abspath(os.path.expanduser(args.qat_bc_equiv_skill_dir))
    if args.backend == "qat_bc":
        if not os.path.isdir(qat_bc_skill):
            die(f"--qat-bc-skill-dir not found: {qat_bc_skill}")
        if not os.path.isdir(qat_bc_equiv_skill):
            die(f"--qat-bc-equiv-skill-dir not found: {qat_bc_equiv_skill}")

    if os.path.isdir(root) and os.listdir(root):
        if not args.force:
            die(f"{root} exists and is not empty; pass --force to write into it")
        if os.path.exists(os.path.join(root, "shared", "MANIFEST.sha256")):
            for dirpath, dirnames, filenames in os.walk(os.path.join(root, "shared")):
                for d in dirnames:
                    p = os.path.join(dirpath, d)
                    os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)
                for f in filenames:
                    p = os.path.join(dirpath, f)
                    if not os.path.islink(p):
                        os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)
            bench = os.path.join(root, "scripts", "bench.sh")
            if os.path.exists(bench):
                os.chmod(bench, os.stat(bench).st_mode | stat.S_IWUSR)
    os.makedirs(root, exist_ok=True)

    if args.compile_jobs < 1 or args.compile_jobs > 256:
        die("--compile-jobs must be between 1 and 256")
    if args.batch_cap < 1 or args.batch_cap > 256:
        die("--batch-cap must be between 1 and 256")

    if args.defined_bytes is not None and args.defined_bytes < 0:
        die("--defined-bytes must be non-negative")
    if args.total_macs is not None and args.total_macs < 0:
        die("--total-macs must be non-negative")

    n_cores = len(cores)
    mem_floor = (args.defined_bytes / (info["ddr_peak_gbps"] * 1e3)
                 if args.defined_bytes else None)
    mem_floor_qos = (
        args.defined_bytes / (info["ddr_qos_per_core_gbps"] * n_cores * 1e3)
        if (args.defined_bytes and info.get("ddr_qos_per_core_gbps"))
        else None
    )
    mem_floor_cmn = (
        args.defined_bytes / (info["cmn_bus_peak_gbps"] * 1e3)
        if (args.defined_bytes and info.get("cmn_bus_peak_gbps"))
        else None
    )
    compute_floor = (2.0 * args.total_macs / (info["int8_tops"] * n_cores * 1e6)
                     if args.total_macs else None)
    if mem_floor is not None and compute_floor is not None:
        floor_us = max(mem_floor, compute_floor)
    else:
        floor_us = mem_floor if mem_floor is not None else compute_floor

    def jnum(x):
        return "null" if x is None else json.dumps(round(x, 6))

    mapping = {
        "EXP": args.name,
        "BOARD": args.board,
        "CHIP": info["chip"],
        "CORES": ",".join(str(c) for c in cores),
        "DDR_PEAK": info["ddr_peak_gbps"],
        "INT8_PEAK": info["int8_tops"],
        "INT16_PEAK": info["int16_tops"],
        "DEFINED_BYTES": "null" if args.defined_bytes is None else args.defined_bytes,
        "TOTAL_MACS": "null" if args.total_macs is None else args.total_macs,
        "MEMORY_FLOOR_US": jnum(mem_floor),
        "COMPUTE_FLOOR_US": jnum(compute_floor),
        "FLOOR_US": jnum(floor_us),
        "MARCH_COMPILE": info["march_compile"],
        "MARCH_PERF": info["march_perf"],
        "COMPILE_JOBS": args.compile_jobs,
        "RUNNER_DIR": runner,
        "PERF_SKILL_DIR": perf_dir,
        "BATCH_CAP": args.batch_cap,
        "IFACE_CHANGED": "true" if args.allow_iface_change else "false",
        "BENCH_VERSION": "bench-v2",
    }

    levels = ["A", "B"] if args.backend == "pytorch" else ["BC_EQUIV", "BC_HPC", "B"]
    plan = {
        "exp": args.name,
        "model_name": args.name,
        "backend": args.backend,
        "bench_version": "bench-v2",
        "board": args.board,
        "chip": info["chip"],
        "march_perf": info["march_perf"],
        "march_compile": info["march_compile"],
        "clock_ghz": info["clock_ghz"],
        "freq_source": info["freq_source"],
        "whole_chip_l2m_mb": info["whole_chip_l2m_mb"],
        "ddr_peak_gbps": info["ddr_peak_gbps"],
        "int8_peak_tops_per_core": info["int8_tops"],
        "num_cores": info["num_cores"],
        "l1m_per_core_mb": info["l1m_per_core_mb"],
        "aae_engines_per_core": info["aae_engines_per_core"],
        "vae_engines_per_core": info["vae_engines_per_core"],
        "ddr_qos_per_core_gbps": info["ddr_qos_per_core_gbps"],
        "cmn_bus_peak_gbps": info["cmn_bus_peak_gbps"],
        "internal_march": info["internal_march"],
        "bpu_arch": info["bpu_arch"],
        "mem_floor_qos_us": round(mem_floor_qos, 6) if mem_floor_qos is not None else None,
        "mem_floor_cmn_us": round(mem_floor_cmn, 6) if mem_floor_cmn is not None else None,
        **({"baseline_l2m_mb": 0.0} if float(info["whole_chip_l2m_mb"]) == 0.0 else {}),
        "cores": cores,
        "levels": levels,
        "allow_iface_change": bool(args.allow_iface_change),
        "forbid_post_convert_bc_edit": True,
        "require_e0_bitwise": bool(args.require_e0_bitwise),
        "batch_cap": args.batch_cap,
        "compile_jobs": args.compile_jobs,
        "eval_seed": 101,
        "eval_seeds": [101, 202, 303],
        "correctness_mode": "E0" if args.require_e0_bitwise else "E0_FIRST_THEN_E1",
        "budget_hours": 24,
        "progress_doc_url": None,
        "runner_dir": runner,
        "perf_skill_dir": perf_dir,
        "qat_bc_equiv_skill_dir": qat_bc_equiv_skill if args.backend == "qat_bc" else None,
        "qat_bc_skill_dir": qat_bc_skill if args.backend == "qat_bc" else None,
        "source_qat_bc_origin": os.path.abspath(os.path.expanduser(args.qat_bc)) if (args.backend == "qat_bc" and args.qat_bc) else None,
        "source_ref_hbm_origin": os.path.abspath(os.path.expanduser(args.ref_hbm)) if (args.backend == "qat_bc" and args.ref_hbm) else None,
        "iface": {"changed": False, "change": "", "upstream_cost_us": 0.0},
        "stop": {
            "max_stall_iterations": 3,
            "max_consecutive_gate_fails_same_mechanism": 2,
            "budget_hours": 24,
        },
        "note": "march_perf is the hbdk4-perf spelling; march_compile is the Python compile() spelling.",
    }
    write_file(os.path.join(root, "plan.json"), json.dumps(plan, indent=2) + "\n")

    iface_spec = json.loads(render("iface_spec.json.tmpl", mapping))
    write_file(os.path.join(root, "shared", "workloads", "iface_spec.json"),
               json.dumps(iface_spec, indent=2) + "\n")
    floor = json.loads(render("floor.json.tmpl", mapping))
    per_workload = []
    for wl in iface_spec.get("workloads", []):
        db = wl.get("defined_bytes")
        macs = wl.get("macs")
        if not db and not macs:
            continue
        wf = db / (info["ddr_peak_gbps"] * 1e3) if db else None
        cf = 2.0 * macs / (info["int8_tops"] * n_cores * 1e6) if macs else None
        per_workload.append({
            "role": wl.get("role", "main"), "defined_bytes": db, "macs": macs,
            "memory_floor_us": round(wf, 6) if wf is not None else None,
            "compute_floor_us": round(cf, 6) if cf is not None else None,
            "floor_us": round(max([x for x in (wf, cf) if x is not None]), 6),
        })
    floor["workloads"] = per_workload
    floor["clock_ghz"] = info["clock_ghz"]
    floor["freq_source"] = info["freq_source"]
    floor["whole_chip_l2m_mb"] = info["whole_chip_l2m_mb"]
    floor["num_cores"] = info["num_cores"]
    floor["l1m_per_core_mb"] = info["l1m_per_core_mb"]
    floor["aae_engines_per_core"] = info["aae_engines_per_core"]
    floor["vae_engines_per_core"] = info["vae_engines_per_core"]
    floor["ddr_qos_per_core_gbps"] = info["ddr_qos_per_core_gbps"]
    floor["cmn_bus_peak_gbps"] = info["cmn_bus_peak_gbps"]
    floor["mem_floor_qos_us"] = round(mem_floor_qos, 6) if mem_floor_qos is not None else None
    floor["mem_floor_cmn_us"] = round(mem_floor_cmn, 6) if mem_floor_cmn is not None else None
    write_file(os.path.join(root, "shared", "floor.json"),
               json.dumps(floor, indent=2) + "\n")
    write_file(os.path.join(root, "shared", "reference", "reference_runner.py"),
               render("reference_runner.py.tmpl", mapping), mode=0o755)

    if args.backend == "qat_bc":
        qsrc_dir = os.path.join(root, "shared", "qat_source")
        os.makedirs(qsrc_dir, exist_ok=True)
        if args.qat_bc:
            src_bc = os.path.abspath(os.path.expanduser(args.qat_bc))
            if not os.path.isfile(src_bc):
                die(f"--qat-bc not found: {src_bc}")
            shutil.copy2(src_bc, os.path.join(qsrc_dir, "model_qat.bc"))
        if args.ref_hbm:
            src_ref = os.path.abspath(os.path.expanduser(args.ref_hbm))
            if not os.path.isfile(src_ref):
                die(f"--ref-hbm not found: {src_ref}")
            shutil.copy2(src_ref, os.path.join(qsrc_dir, "ref_deploy.hbm"))
        write_file(os.path.join(root, "solution", "build.py"),
                   render("solution_build_qat_bc.py.tmpl", mapping), mode=0o755)
        write_file(os.path.join(root, "solution", "qat_bc_equiv_spec.json"),
                   render("qat_bc_equiv_spec.json.tmpl", mapping))
        write_file(os.path.join(root, "solution", "bc_patch.py"),
                   render("solution_bc_patch.py.tmpl", mapping))
        write_file(os.path.join(root, "solution", "qat_bc_recipe.json"),
                   render("qat_bc_recipe.json.tmpl", mapping))
    else:
        write_file(os.path.join(root, "solution", "build.py"),
                   render("solution_build.py.tmpl", mapping), mode=0o755)
        write_file(os.path.join(root, "solution", "model_patch.py"),
                   render("solution_model_patch.py.tmpl", mapping))

    write_file(os.path.join(root, "solution", "compile_opts.json"),
               render("compile_opts.json.tmpl", mapping))
    meta = json.loads(read_template("solution_meta.json"))
    meta["exp"] = args.name
    meta["backend"] = args.backend
    meta["chip"] = info["chip"]
    meta["board"] = args.board
    write_file(os.path.join(root, "solution", "solution_meta.json"),
               json.dumps(meta, indent=2) + "\n")

    write_file(os.path.join(root, "scripts", "bench.sh"),
               render("bench.sh.tmpl", mapping), mode=0o755)
    write_file(os.path.join(root, "ITERATIONS.md"), render("ITERATIONS.md.tmpl", mapping))
    write_file(os.path.join(root, ".gitignore"), render("gitignore.tmpl", mapping))

    os.makedirs(os.path.join(root, "trajectory"), exist_ok=True)
    os.makedirs(os.path.join(root, "state"), exist_ok=True)
    write_file(os.path.join(root, "state", "seed"), "0\n")

    # Optional Recipe-Seeded AKO Warm-Start (`--seed-recipe` or `--recipe-kb`) for `qat_bc`
    seed_meta = None
    if args.backend == "qat_bc" and (args.seed_recipe or args.recipe_kb):
        staged_bc = os.path.join(root, "shared", "qat_source", "model_qat.bc")
        target_bc = staged_bc if os.path.isfile(staged_bc) else (
            os.path.abspath(os.path.expanduser(args.qat_bc)) if args.qat_bc else None
        )
        chosen_seed_path = args.seed_recipe
        match_doc = None
        if not chosen_seed_path and args.recipe_kb:
            if not target_bc or not os.path.isfile(target_bc):
                die("--recipe-kb requires --qat-bc pointing to an existing pre-convert QAT .bc file")
            match_doc = _recipe_matcher.match_bc_against_kb(
                bc_path=target_bc,
                kb_path=args.recipe_kb,
                march=info["march_perf"],
                allow_e1=bool(args.allow_e1_seed),
                allow_mock=bool(args.allow_mock_seed),
            )
            write_file(
                os.path.join(root, "state", "recipe_kb_match.json"),
                json.dumps(match_doc, indent=2, ensure_ascii=False) + "\n",
            )
            best = match_doc.get("best_match")
            decision = match_doc.get("decision")
            if best and decision in ("STRICT_REPRO", "RETRAIN_REPLAY", "WARM_START_AKO"):
                chosen_seed_path = best.get("resolved_json_abs_path")
                if decision in ("STRICT_REPRO", "RETRAIN_REPLAY"):
                    print(
                        f"[KB MATCH] decision={decision} ({best['model_id']}__{best['tier']}, score={best['score']}). "
                        f"Hint: zero-agent 1-compile replay is available via {best.get('script_abs_path')}; "
                        f"still staging seed recipe for AKO workspace."
                    )
                else:
                    print(
                        f"[KB MATCH] decision=WARM_START_AKO ({best['model_id']}__{best['tier']}, score={best['score']})"
                    )
            else:
                print(
                    f"[KB MATCH] decision=COLD_START_AKO (no recipe reached score >= {_recipe_matcher.WARM_START_THRESHOLD:.2f}); "
                    f"proceeding with clean cold-start AKO workspace."
                )

        if chosen_seed_path:
            seed_bundle, diff_report = _recipe_matcher.load_and_prune_seed_recipe(
                seed_recipe_path=chosen_seed_path,
                target_bc_path=target_bc,
                allow_e1_seed=bool(args.allow_e1_seed),
            )
            if match_doc is not None:
                seed_bundle["kb_match_decision"] = match_doc.get("decision")
                seed_bundle["kb_match_score"] = (match_doc.get("best_match") or {}).get("score")
            write_file(
                os.path.join(root, "state", "seed_recipe.json"),
                json.dumps(seed_bundle, indent=2, ensure_ascii=False) + "\n",
            )
            write_file(
                os.path.join(root, "state", "seed_recipe_diff.json"),
                json.dumps(diff_report, indent=2, ensure_ascii=False) + "\n",
            )
            seed_meta = {
                "source_model_id": seed_bundle["source_model_id"],
                "source_tier": seed_bundle["source_tier"],
                "source_recipe_json": seed_bundle["source_recipe_json"],
                "kb_match_decision": seed_bundle.get("kb_match_decision"),
                "kb_match_score": seed_bundle.get("kb_match_score"),
                "regions_kept": diff_report["regions_kept"],
                "regions_dropped": len(diff_report["regions_dropped"]),
                "l2m_relock_enforced": True,
            }
            plan["seed_recipe"] = seed_meta
            write_file(os.path.join(root, "plan.json"), json.dumps(plan, indent=2) + "\n")

    made_git = git_init(root)
    print(f"workspace: {root}")
    print(f"experiment: {args.name}  backend: {args.backend}  board: {args.board} ({info['chip']} @ {info['clock_ghz']} GHz [{info['freq_source']}])  cores: {mapping['CORES']}")
    print(f"march: perf={info['march_perf']} compile={info['march_compile']}  L2M={info['whole_chip_l2m_mb']} MiB")
    print(f"levels: {', '.join(levels)}  batch_cap: {args.batch_cap}  compile_jobs: {args.compile_jobs}")
    print(f"floor: memory={jnum(mem_floor)} us compute={jnum(compute_floor)} us floor={jnum(floor_us)} us")
    if seed_meta:
        print(
            f"seed_recipe: {seed_meta['source_model_id']}__{seed_meta['source_tier']} "
            f"(regions kept={seed_meta['regions_kept']} dropped={seed_meta['regions_dropped']}, baseline L2M re-lock enforced)"
        )
    if made_git:
        print("git: initialized")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="experiment directory")
    ap.add_argument("--name", help="experiment id, for example layernorm-cut")
    ap.add_argument("--backend", choices=("pytorch", "qat_bc"), default="pytorch",
                    help="optimization backend: pytorch (Level A/B) or qat_bc (export-free QAT .bc via bpu-qat-bc-hpc-opt)")
    ap.add_argument("--qat-bc", default=None, help="pre-convert QAT .bc path to stage when --backend qat_bc")
    ap.add_argument("--ref-hbm", default=None, help="optional reference deployment .hbm for IO contract alignment")
    ap.add_argument("--seed-recipe", default=None,
                    help="optional exported recipe (recipe_resolved.json / <model>__<tier>.yaml / asset dir) to warm-start qat_bc AKO")
    ap.add_argument("--recipe-kb", default=None,
                    help="optional multi-recipe KB directory, index.json, or 'auto' (resolves AKO_RECIPE_KB / ~/.ako/config.json / global OE-bucket KB)")
    ap.add_argument("--allow-e1-seed", action="store_true", default=False,
                    help="allow selecting/loading an E1 recipe as warm-start seed (default: E0 only)")
    ap.add_argument("--allow-mock-seed", action="store_true", default=False,
                    help="offline test only: allow matching mock recipes inside --recipe-kb")
    ap.add_argument(
        "--board",
        help="10.64.32.229 / 10.64.32.237 / 10.103.122.129 / 10.64.32.115 / 10.64.32.232 / 10.64.61.147 / 10.68.6.101 / 10.64.61.25 (J6P), 10.103.43.130 / 10.64.32.133 / 10.103.43.129 (J6H), 10.64.32.91 / 10.64.32.86 / 10.64.32.90 (J6M), 10.103.122.120 (S6P), or 'auto'",
    )
    ap.add_argument("--chip", help="J6P, J6H, J6M or S6P (J6M is 1 core: use --cores 0; J6H is 3 cores)")
    ap.add_argument("--freq-hz", type=int, default=None, help="explicit BPU clock in Hz (e.g. 1650000000 for boosted J6P)")
    ap.add_argument("--probe-live-freq", action="store_true", help="query live BPU devfreq from --board over SSH")
    ap.add_argument("--cores", default=None, help="BPU cores to use (default: 0 for 1-core J6M, 0,1 for J6P/J6H/S6P)")
    ap.add_argument("--runner-dir", help="hbdk4 aarch64_unknown_linux_gnu/nash runtime dir")
    ap.add_argument("--perf-skill-dir", default="~/.claude/skills/bpu-hwperf-analyzer",
                    help="companion bpu-hwperf-analyzer skill directory")
    ap.add_argument("--qat-bc-equiv-skill-dir", default="~/.claude/skills/bpu-qat-bc-equiv-opt",
                    help="companion bpu-qat-bc-equiv-opt skill directory (decoupled Level A BC_EQUIV)")
    ap.add_argument("--qat-bc-skill-dir", default="~/.claude/skills/bpu-qat-bc-hpc-opt",
                    help="companion bpu-qat-bc-hpc-opt skill directory (decoupled BC_HPC)")
    ap.add_argument("--compile-jobs", type=int, default=32, help="compile parallelism")
    ap.add_argument("--batch-cap", type=int, default=16, help="iterations per batch")
    ap.add_argument("--allow-iface-change", action="store_true")
    ap.add_argument("--require-e0-bitwise", action="store_true",
                    help="enforce strict 0-byte bitwise equality in check_gates.py")
    ap.add_argument("--defined-bytes", type=int, default=None)
    ap.add_argument("--total-macs", type=int, default=None)
    ap.add_argument("--lock-shared", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.dir))
    if args.lock_shared:
        lock_shared(root)
        return
    missing = [f"--{k}" for k, v in (("name", args.name), ("board", args.board),
                                     ("chip", args.chip), ("runner-dir", args.runner_dir))
               if not v]
    if missing:
        die("create mode needs " + ", ".join(missing))
    create(args)


if __name__ == "__main__":
    main()
