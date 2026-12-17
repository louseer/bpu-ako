#!/usr/bin/env python3
"""Chip specifications, 4-board inventory, and dynamic BPU frequency scaling.

J6P (nash-p) and S6P (nash-starry-p) share the homogeneous B30 64-bit ACU ISA.
Their hardware differences are parameterized here:
  - Whole-chip L2M capacity: J6P = 24.0 MiB, S6P = 12.0 MiB
  - Per-core L1M capacity:   8.0 MiB on both
  - Whole-chip DDR peak:     J6P = 204.0 GB/s (LLM allocation), S6P = 273.0 GB/s (DRAM spec)
  - BPU clock frequency:     queried dynamically from board `/sys/devices/system/bpu/bpu*/devfreq/*/cur_freq`
                             (supports higher-clock J6P variants; baseline defaults: J6P 1.5 GHz, S6P 1.8 GHz)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from typing import Any, Dict, Optional

# B30 TAE hardware MAC geometry: 4 TAE engines/core * 4096 INT8 MACs/cycle * 2 ops/MAC = 32768 ops/cycle
INT8_TOPS_PER_GHZ = 32.768
INT16_TOPS_PER_GHZ = 16.384

BASE_CHIP_SPECS: Dict[str, Dict[str, Any]] = {
    "j6p": {
        "chip_key": "j6p",
        "name": "J6P (nash-p)",
        "march_perf": "nash-p",
        "march_compile": "nash_p",
        "homogeneous_b30_acu": True,
        "l1m_per_core_mb": 8.0,
        "whole_chip_l2m_mb": 24.0,
        "default_core_l2m_mb": 12.0,
        "default_l2m_quotas_mb": [4.0, 6.0, 8.0, 12.0],
        "ddr_peak_gbps": 204.0,
        "ddr_may_exceed": False,
        "ref_freq_hz": 1_500_000_000,
        "ref_measured_limits_tops": {
            "int8": 47.4,
            "int16x8": 23.0,
            "int16x16": 7.5,
        },
    },
    "s6p": {
        "chip_key": "s6p",
        "name": "S6P (nash-starry-p)",
        "march_perf": "nash-starry-p",
        "march_compile": "nash_starry_p",
        "homogeneous_b30_acu": True,
        "l1m_per_core_mb": 8.0,
        "whole_chip_l2m_mb": 12.0,
        "default_core_l2m_mb": 12.0,
        "default_l2m_quotas_mb": [2.0, 4.0, 6.0, 8.0, 12.0],
        "ddr_peak_gbps": 273.0,
        "ddr_may_exceed": True,
        "ref_freq_hz": 1_800_000_000,
        "ref_measured_limits_tops": {
            "int8": 56.9,
            "int16x8": 27.5,
            "int16x16": 8.7,
        },
    },
}

DEFAULT_BOARDS: Dict[str, Dict[str, Any]] = {
    "10.64.61.147": {
        "board_ip": "10.64.61.147",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/map/oe-skill-test",
        "ion_carveout_gb": 2.0,
        "role": "Dedicated J6P (<2 GiB models)",
    },
    "10.68.6.101": {
        "board_ip": "10.68.6.101",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/userdata/oe-skill-test",
        "ion_carveout_gb": 6.21,
        "role": "Dedicated Large-ION J6P (>2 GiB HBM)",
    },
    "10.64.61.25": {
        "board_ip": "10.64.61.25",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": True,
        "idle_span_s": 120,
        "workdir": "/tmp",
        "ion_carveout_gb": 8.0,
        "role": "Shared Office J6P (120s idle guard)",
    },
    "10.103.122.120": {
        "board_ip": "10.103.122.120",
        "ssh_user": "root",
        "chip_key": "s6p",
        "is_shared": True,
        "idle_span_s": 120,
        "workdir": "/tmp",
        "ion_carveout_gb": 45.0,
        "role": "Shared Office S6P (120s idle guard)",
    },
}

MARCH_TO_CHIP = {
    "j6p": "j6p",
    "nash-p": "j6p",
    "nash_p": "j6p",
    "b30p": "j6p",
    "s6p": "s6p",
    "starry-p": "s6p",
    "nash-starry-p": "s6p",
    "nash_starry_p": "s6p",
}

DEVFREQ_LINE_RE = re.compile(r"devfreq=(\d{6,12})")


def normalize_chip_key(chip_or_march: str) -> str:
    cleaned = (chip_or_march or "").strip().lower()
    for prefix, mapped in MARCH_TO_CHIP.items():
        if cleaned == prefix or cleaned.startswith(prefix):
            return mapped
    raise ValueError(f"Unsupported chip/march {chip_or_march!r}; expected J6P (nash-p) or S6P (nash-starry-p)")


def parse_env_board_file(env_path: str = "~/.horizon/.env.board") -> Dict[str, Dict[str, Any]]:
    expanded = os.path.expanduser(env_path)
    boards = {ip: dict(cfg) for ip, cfg in DEFAULT_BOARDS.items()}
    if not os.path.isfile(expanded):
        return boards

    kv: Dict[str, str] = {}
    with open(expanded, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    suffixes = [
        ("", False),
        ("_NASH_P_LARGE", False),
        ("_NASH_P_SHARED", True),
        ("_STARRY_P_SHARED", True),
    ]
    for sfx, shared_default in suffixes:
        ip = kv.get(f"BOARD_IP{sfx}")
        if not ip:
            continue
        arch = kv.get(f"BPU_ARCH{sfx}") or kv.get(f"PLATFORM{sfx}") or "j6p"
        chip_key = normalize_chip_key(arch)
        prev = boards.get(ip, {})
        is_shared = prev.get("is_shared", shared_default or ("SHARED" in sfx))
        workdir = kv.get(f"BOARD_WORKDIR{sfx}") or prev.get("workdir") or "/tmp"
        boards[ip] = {
            **prev,
            "board_ip": ip,
            "ssh_user": kv.get(f"BOARD_USR{sfx}") or prev.get("ssh_user", "root"),
            "chip_key": chip_key,
            "is_shared": is_shared,
            "idle_span_s": 120 if is_shared else prev.get("idle_span_s", 10),
            "workdir": workdir,
        }
    return boards


def resolve_board_config(board_ip: str, env_path: str = "~/.horizon/.env.board") -> Dict[str, Any]:
    boards = parse_env_board_file(env_path)
    if board_ip in boards:
        return dict(boards[board_ip])
    raise ValueError(
        f"Unknown board IP {board_ip!r}. Known boards: {', '.join(sorted(boards))}"
    )


def _discover_freq_from_artifacts(search_dir: Optional[str]) -> Optional[tuple[int, str, Optional[str]]]:
    if not search_dir:
        return None
    abs_dir = os.path.abspath(search_dir)
    if os.path.isfile(abs_dir):
        abs_dir = os.path.dirname(abs_dir)

    candidates = [abs_dir, os.path.dirname(abs_dir)]
    for d in candidates:
        meta_file = os.path.join(d, "board_meta.json")
        if os.path.isfile(meta_file):
            try:
                with open(meta_file, encoding="utf-8") as fh:
                    meta = json.load(fh)
                hz = int(meta.get("bpu_freq_hz") or 0)
                if hz > 0:
                    return hz, "board_meta", meta.get("governor")
            except (OSError, ValueError, TypeError):
                pass

    for d in candidates:
        for rel in ("session.txt", os.path.join("logs", "session.txt"), os.path.join("bench", "logs", "session.txt")):
            sfile = os.path.join(d, rel)
            if os.path.isfile(sfile):
                try:
                    with open(sfile, encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                    matches = [int(m.group(1)) for m in DEVFREQ_LINE_RE.finditer(text)]
                    valid = [x for x in matches if x > 100_000_000]
                    if valid:
                        return max(valid), "session_txt", None
                except OSError:
                    pass
    return None


def probe_board_live_freq(board_ip: str, ssh_user: str = "root", timeout_s: int = 8) -> Optional[Dict[str, Any]]:
    """Query live BPU devfreq from a reachable board over non-interactive SSH."""
    remote_cmd = (
        "cat /sys/devices/system/bpu/bpu0/devfreq/*/cur_freq 2>/dev/null | head -1; "
        "cat /sys/devices/system/bpu/bpu0/devfreq/*/max_freq 2>/dev/null | head -1; "
        "cat /sys/devices/system/bpu/bpu0/devfreq/*/governor 2>/dev/null | head -1; "
        "cat /sys/devices/system/bpu/bpu0/devfreq/*/available_frequencies 2>/dev/null | head -1"
    )
    try:
        proc = subprocess.run(
            [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"ConnectTimeout={timeout_s}",
                f"{ssh_user}@{board_ip}",
                remote_cmd,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s + 3,
            check=False,
        )
        if proc.returncode != 0:
            return None
        lines = [ln.strip() for ln in proc.stdout.splitlines()]
        if not lines or not lines[0].isdigit():
            return None
        cur_hz = int(lines[0])
        max_hz = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else cur_hz
        gov = lines[2] if len(lines) > 2 and lines[2] else "unknown"
        avail = [int(x) for x in (lines[3].split() if len(lines) > 3 else []) if x.isdigit()]
        # Under ondemand/simple_ondemand, an idle probe right before load sees min_freq; use max_freq for active inference
        eff_hz = max(cur_hz, max_hz) if gov not in ("userspace", "powersave") else cur_hz
        return {
            "board_ip": board_ip,
            "bpu_freq_hz": eff_hz,
            "bpu_cur_freq_hz": cur_hz,
            "bpu_max_freq_hz": max_hz,
            "bpu_freq_ghz": round(eff_hz / 1e9, 4),
            "governor": gov,
            "available_frequencies_hz": avail,
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def compute_tae_denominators(base_spec: Dict[str, Any], actual_freq_hz: int) -> Dict[str, Dict[str, float]]:
    freq_ghz = actual_freq_hz / 1e9
    scale = actual_freq_hz / float(base_spec["ref_freq_hz"])
    ref_lim = base_spec["ref_measured_limits_tops"]
    int8_cost = round(INT8_TOPS_PER_GHZ * freq_ghz, 1)
    int16_cost = round(INT16_TOPS_PER_GHZ * freq_ghz, 1)
    return {
        "int8": {
            "cost_model_peak": int8_cost,
            "measured_limit": round(ref_lim["int8"] * scale, 2),
        },
        "int16x8": {
            "cost_model_peak": int16_cost,
            "measured_limit": round(ref_lim["int16x8"] * scale, 2),
        },
        "int16x16": {
            "cost_model_peak": int16_cost,
            "measured_limit": round(ref_lim["int16x16"] * scale, 2),
        },
    }


def resolve_chip_spec(
    chip_or_march: str,
    freq_hz: Optional[int] = None,
    freq_ghz: Optional[float] = None,
    search_dir: Optional[str] = None,
    board_ip: Optional[str] = None,
    probe_live: bool = False,
    ddr_peak_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Return an immutable resolved chip profile with frequency-scaled TOPS denominators."""
    chip_key = normalize_chip_key(chip_or_march)
    base = BASE_CHIP_SPECS[chip_key]

    resolved_hz: int = int(base["ref_freq_hz"])
    freq_source = "chip_default"
    governor: Optional[str] = None

    if freq_hz is not None and freq_hz > 0:
        resolved_hz = int(freq_hz)
        freq_source = "explicit"
    elif freq_ghz is not None and freq_ghz > 0:
        resolved_hz = int(round(freq_ghz * 1e9))
        freq_source = "explicit"
    else:
        found = _discover_freq_from_artifacts(search_dir)
        if found is not None:
            resolved_hz, freq_source, governor = found
        elif probe_live and board_ip:
            live = probe_board_live_freq(board_ip)
            if live is not None:
                resolved_hz = int(live["bpu_freq_hz"])
                freq_source = "live_ssh_devfreq"
                governor = live.get("governor")

    tae_denom = compute_tae_denominators(base, resolved_hz)
    ddr_peak = float(ddr_peak_override) if ddr_peak_override is not None else float(base["ddr_peak_gbps"])

    return {
        "chip_key": chip_key,
        "name": base["name"],
        "march_perf": base["march_perf"],
        "march_compile": base["march_compile"],
        "homogeneous_b30_acu": bool(base["homogeneous_b30_acu"]),
        "l1m_per_core_mb": float(base["l1m_per_core_mb"]),
        "whole_chip_l2m_mb": float(base["whole_chip_l2m_mb"]),
        "default_core_l2m_mb": float(base["default_core_l2m_mb"]),
        "default_l2m_quotas_mb": list(base["default_l2m_quotas_mb"]),
        "ddr_peak_gbps": ddr_peak,
        "ddr_may_exceed": bool(base["ddr_may_exceed"]),
        "freq_hz": resolved_hz,
        "freq_ghz": round(resolved_hz / 1e9, 4),
        "ref_freq_ghz": round(base["ref_freq_hz"] / 1e9, 4),
        "freq_source": freq_source,
        "governor": governor,
        "tae_denom": tae_denom,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect BPU chip specs and board configs")
    ap.add_argument("--board", default=None, help="Resolve a board IP from .env.board")
    ap.add_argument("--chip", default="j6p", help="j6p / nash-p / s6p / nash-starry-p")
    ap.add_argument("--freq-hz", type=int, default=None)
    ap.add_argument("--freq-ghz", type=float, default=None)
    ap.add_argument("--search-dir", default=None)
    ap.add_argument("--probe-live", action="store_true")
    ap.add_argument("--shell-exports", action="store_true", help="Print KEY=VALUE lines for board_bench.sh")
    args = ap.parse_args()

    if args.board:
        bcfg = resolve_board_config(args.board)
        spec = resolve_chip_spec(
            bcfg["chip_key"],
            freq_hz=args.freq_hz,
            freq_ghz=args.freq_ghz,
            search_dir=args.search_dir,
            board_ip=args.board,
            probe_live=args.probe_live,
        )
        if args.shell_exports:
            print(f"CHIP_KEY={bcfg['chip_key']}")
            print(f"BOARD_SSH_USER={bcfg['ssh_user']}")
            print(f"BOARD_IS_SHARED={'1' if bcfg['is_shared'] else '0'}")
            print(f"BOARD_IDLE_SPAN={bcfg['idle_span_s']}")
            print(f"BOARD_BASE_WORKDIR={bcfg['workdir']}")
            print(f"MARCH_PERF={spec['march_perf']}")
            return
        print(json.dumps({"board": bcfg, "chip_spec": spec}, indent=2, ensure_ascii=False))
        return

    spec = resolve_chip_spec(
        args.chip,
        freq_hz=args.freq_hz,
        freq_ghz=args.freq_ghz,
        search_dir=args.search_dir,
    )
    print(json.dumps(spec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
