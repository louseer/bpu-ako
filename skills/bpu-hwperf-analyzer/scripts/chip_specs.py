#!/usr/bin/env python3
"""Chip specifications, multi-board inventory (J6P x6 + S6P x1), and dynamic BPU frequency scaling.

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
from typing import Any, Dict, Optional, Tuple

# B30 TAE hardware MAC geometry: 4 TAE engines/core * 4096 INT8 MACs/cycle * 2 ops/MAC = 32768 ops/cycle
INT8_TOPS_PER_GHZ = 32.768
INT16_TOPS_PER_GHZ = 16.384

# B30 VPU hardware geometry per BPU core (`nash-p.jsonc` / `nash-starry-p.jsonc` + `B30VpuConfig.cpp`):
#   2 VPU instances/core (`Vpu0`, `Vpu1`) * 2 Execution Engines (EE)/VPU * 64 32-bit SIMD lanes/EE = 256 lanes/core
#   - FP16x2 FMA (`fma.rn.fp16x2`, 4 FLOPs/lane/cycle): 1024.0 GFLOPS per VPU GHz
#   - FP16x2 / INT16x2 ALU (`add/mul/sub.fp16x2`, 2 ops/lane/cycle): 512.0 GOPS per VPU GHz
#   - FP32 / INT32 Scalar ALU (1 op/lane/cycle): 256.0 GOPS per VPU GHz
VPU_INSTANCES_PER_CORE = 2
VPU_EES_PER_INSTANCE = 2
VPU_LANES_PER_EE = 64
VPU_FP16_FMA_GOPS_PER_GHZ = float(VPU_INSTANCES_PER_CORE * VPU_EES_PER_INSTANCE * VPU_LANES_PER_EE * 4)
VPU_FP16_ALU_GOPS_PER_GHZ = float(VPU_INSTANCES_PER_CORE * VPU_EES_PER_INSTANCE * VPU_LANES_PER_EE * 2)
VPU_FP32_ALU_GOPS_PER_GHZ = float(VPU_INSTANCES_PER_CORE * VPU_EES_PER_INSTANCE * VPU_LANES_PER_EE * 1)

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
        "ref_vpu_freq_hz": 1_333_000_000,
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
        "ref_vpu_freq_hz": 1_600_000_000,
        "ref_measured_limits_tops": {
            "int8": 56.9,
            "int16x8": 27.5,
            "int16x16": 8.7,
        },
    },
}

DEFAULT_BOARDS: Dict[str, Dict[str, Any]] = {
    "10.64.32.229": {
        "name": "j6p-32-229",
        "board_ip": "10.64.32.229",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/map/oe-skill-test",
        "ion_carveout_gb": 2.0,
        "nic_speed_mbps": 1000,
        "priority": 10,
        "bpulib_version": "2.2.20",
        "bpu_fw_version": "1.1.35",
        "role": "Dedicated J6P Matrix B (1G NIC, <2 GiB models, 25G /map)",
    },
    "10.64.32.115": {
        "name": "j6p-32-115",
        "board_ip": "10.64.32.115",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/map/oe-skill-test",
        "ion_carveout_gb": 16.0,
        "nic_speed_mbps": 100,
        "priority": 20,
        "bpulib_version": "2.2.20",
        "bpu_fw_version": "1.1.35",
        "role": "Dedicated XLarge-ION J6P Matrix B (16 GiB ION, >2 GiB HBM, 25G /map)",
    },
    "10.64.32.232": {
        "name": "j6p-32-232",
        "board_ip": "10.64.32.232",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/map/oe-skill-test",
        "ion_carveout_gb": 2.0,
        "nic_speed_mbps": 100,
        "priority": 30,
        "bpulib_version": "2.2.20",
        "bpu_fw_version": "1.1.35",
        "role": "Dedicated J6P Matrix B (<2 GiB models, 25G /map)",
    },
    "10.68.6.101": {
        "name": "j6p-6-101",
        "board_ip": "10.68.6.101",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/userdata/oe-skill-test",
        "ion_carveout_gb": 5.79,
        "nic_speed_mbps": 5000,
        "priority": 40,
        "bpulib_version": "2.2.14",
        "bpu_fw_version": "1.1.26",
        "role": "Dedicated Large-ION J6P (5G NIC, 5.79 GiB ION, >2 GiB HBM)",
    },
    "10.64.61.147": {
        "name": "j6p-61-147",
        "board_ip": "10.64.61.147",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": False,
        "idle_span_s": 10,
        "workdir": "/map/oe-skill-test",
        "ion_carveout_gb": 2.0,
        "nic_speed_mbps": 1000,
        "priority": 50,
        "bpulib_version": "2.2.11",
        "bpu_fw_version": "",
        "role": "Dedicated J6P (<2 GiB models)",
    },
    "10.64.61.25": {
        "name": "j6p-61-25",
        "board_ip": "10.64.61.25",
        "ssh_user": "root",
        "chip_key": "j6p",
        "is_shared": True,
        "idle_span_s": 120,
        "workdir": "/tmp",
        "ion_carveout_gb": 8.0,
        "nic_speed_mbps": 1000,
        "priority": 80,
        "bpulib_version": "2.2.20",
        "bpu_fw_version": "",
        "role": "Shared Office J6P (120s idle guard)",
    },
    "10.103.122.120": {
        "name": "s6p-122-120",
        "board_ip": "10.103.122.120",
        "ssh_user": "root",
        "chip_key": "s6p",
        "is_shared": True,
        "idle_span_s": 120,
        "workdir": "/tmp",
        "ion_carveout_gb": 45.0,
        "nic_speed_mbps": 2500,
        "priority": 80,
        "bpulib_version": "2.2.19",
        "bpu_fw_version": "",
        "role": "Shared Office S6P (120s idle guard)",
    },
}

# Backward-compatible alias used by older callers (e.g. init_workspace.py fallback)
CHIP_BASE_SPECS = BASE_CHIP_SPECS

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


def _merge_boards_json(boards: Dict[str, Dict[str, Any]], json_path: str) -> None:
    if not os.path.isfile(json_path):
        return
    try:
        with open(json_path, encoding="utf-8", errors="replace") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return
    raw_list = doc.get("boards") if isinstance(doc, dict) else None
    if not isinstance(raw_list, list):
        return
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        ip = str(item.get("ip") or item.get("board_ip") or "").strip()
        if not ip:
            continue
        arch = item.get("chip_key") or item.get("march_perf") or item.get("platform") or "j6p"
        try:
            chip_key = normalize_chip_key(str(arch))
        except ValueError:
            continue
        prev = boards.get(ip, {})
        is_shared = bool(item.get("is_shared", prev.get("is_shared", False)))
        idle_span = int(item.get("idle_span_s") or (120 if is_shared else prev.get("idle_span_s", 10)))
        ion_gb = item.get("ion_carveout_gb")
        if ion_gb is None and item.get("ion_carveout_bytes"):
            ion_gb = round(float(item["ion_carveout_bytes"]) / (1024 ** 3), 2)
        boards[ip] = {
            **prev,
            "name": str(item.get("name") or prev.get("name") or f"{chip_key}-{ip.split('.')[-1]}"),
            "board_ip": ip,
            "ssh_user": str(item.get("ssh_user") or prev.get("ssh_user") or "root"),
            "chip_key": chip_key,
            "is_shared": is_shared,
            "idle_span_s": idle_span,
            "workdir": str(item.get("workdir") or prev.get("workdir") or "/tmp"),
            "ion_carveout_gb": float(ion_gb) if ion_gb is not None else float(prev.get("ion_carveout_gb", 2.0)),
            "nic_speed_mbps": int(item.get("nic_speed_mbps") or prev.get("nic_speed_mbps") or 1000),
            "priority": int(item["priority"]) if item.get("priority") is not None else int(prev.get("priority", 50)),
            "bpulib_version": str(item.get("bpulib_version") or prev.get("bpulib_version") or ""),
            "bpu_fw_version": str(item.get("bpu_fw_version") or prev.get("bpu_fw_version") or ""),
            "role": str(item.get("note") or prev.get("role") or f"{chip_key.upper()} board"),
        }


def parse_env_board_file(env_path: str = "~/.horizon/.env.board") -> Dict[str, Dict[str, Any]]:
    expanded = os.path.expanduser(env_path)
    boards = {ip: dict(cfg) for ip, cfg in DEFAULT_BOARDS.items()}

    # Layer 1: sibling / OE-workspace boards.json (if present)
    env_dir = os.path.dirname(expanded)
    for jpath in (
        os.path.expanduser("~/.dsh/oe-skills/workspace/.horizon/boards.json"),
        os.path.join(env_dir, "boards.json"),
    ):
        _merge_boards_json(boards, jpath)

    # Layer 2: .env.board (supports ANY BOARD_IP<SUFFIX>=<ip> key dynamically!)
    candidate_env_paths = [
        os.path.expanduser("~/.dsh/oe-skills/workspace/.horizon/.env.board"),
        expanded,
    ]
    seen_paths = set()
    for p in candidate_env_paths:
        ap = os.path.abspath(p)
        if ap in seen_paths or not os.path.isfile(ap):
            continue
        seen_paths.add(ap)
        kv: Dict[str, str] = {}
        with open(ap, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()

        discovered_suffixes = []
        for k in kv:
            if k == "BOARD_IP":
                discovered_suffixes.append("")
            elif k.startswith("BOARD_IP_"):
                discovered_suffixes.append(k[len("BOARD_IP"):])

        for sfx in discovered_suffixes:
            ip = kv.get(f"BOARD_IP{sfx}", "").strip()
            if not ip:
                continue
            arch = (
                kv.get(f"BPU_ARCH{sfx}")
                or kv.get(f"BOARD_TYPE{sfx}")
                or kv.get(f"PLATFORM{sfx}")
                or "j6p"
            )
            try:
                chip_key = normalize_chip_key(arch)
            except ValueError:
                continue
            prev = boards.get(ip, {})
            is_shared = prev.get("is_shared", ("SHARED" in sfx))
            workdir = kv.get(f"BOARD_WORKDIR{sfx}") or prev.get("workdir") or "/tmp"
            ion_bytes_raw = kv.get(f"ION_CARVEOUT{sfx}")
            ion_gb = prev.get("ion_carveout_gb", 2.0)
            if ion_bytes_raw and ion_bytes_raw.isdigit():
                ion_gb = round(int(ion_bytes_raw) / (1024 ** 3), 2)
            boards[ip] = {
                **prev,
                "name": prev.get("name") or f"{chip_key}-{ip.split('.')[-2]}-{ip.split('.')[-1]}",
                "board_ip": ip,
                "ssh_user": kv.get(f"BOARD_USR{sfx}") or prev.get("ssh_user", "root"),
                "chip_key": chip_key,
                "is_shared": is_shared,
                "idle_span_s": 120 if is_shared else prev.get("idle_span_s", 10),
                "workdir": workdir,
                "ion_carveout_gb": ion_gb,
                "priority": int(prev.get("priority", 80 if is_shared else 50)),
                "bpulib_version": kv.get(f"BPULIB_VERSION{sfx}") or prev.get("bpulib_version", ""),
                "bpu_fw_version": prev.get("bpu_fw_version", ""),
            }

        # Layer 2b: Honor explicit BOARD_POOL_<CHIP> ordering if declared in .env.board
        for pool_key, chip_name in (
            ("BOARD_POOL_NASH_P", "j6p"),
            ("BOARD_POOL_STARRY_P", "s6p"),
        ):
            raw_pool = kv.get(pool_key, "").strip()
            if not raw_pool:
                continue
            for idx, item_ip in enumerate(x.strip() for x in raw_pool.split(",") if x.strip()):
                if item_ip in boards and boards[item_ip].get("chip_key") == chip_name:
                    boards[item_ip]["pool_rank"] = idx
    return boards


def list_boards(chip: Optional[str] = None, env_path: str = "~/.horizon/.env.board") -> list[Dict[str, Any]]:
    boards = parse_env_board_file(env_path)
    target_chip = normalize_chip_key(chip) if chip else None
    result = [
        dict(cfg)
        for cfg in boards.values()
        if target_chip is None or cfg.get("chip_key") == target_chip
    ]
    return result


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


def compute_vpu_denominators(base_spec: Dict[str, Any], actual_freq_hz: int) -> Tuple[int, Dict[str, float]]:
    scale = actual_freq_hz / float(base_spec["ref_freq_hz"])
    ref_vpu_hz = int(base_spec.get("ref_vpu_freq_hz") or base_spec["ref_freq_hz"])
    vpu_hz = int(round(ref_vpu_hz * scale))
    vpu_ghz = vpu_hz / 1e9
    return vpu_hz, {
        "vpu_num": VPU_INSTANCES_PER_CORE,
        "ees_per_vpu": VPU_EES_PER_INSTANCE,
        "lanes_per_ee": VPU_LANES_PER_EE,
        "fp16_fma_gops": round(VPU_FP16_FMA_GOPS_PER_GHZ * vpu_ghz, 2),
        "fp16_alu_gops": round(VPU_FP16_ALU_GOPS_PER_GHZ * vpu_ghz, 2),
        "fp32_alu_gops": round(VPU_FP32_ALU_GOPS_PER_GHZ * vpu_ghz, 2),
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
    vpu_hz, vpu_denom = compute_vpu_denominators(base, resolved_hz)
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
        "vpu_freq_hz": vpu_hz,
        "vpu_freq_ghz": round(vpu_hz / 1e9, 4),
        "freq_source": freq_source,
        "governor": governor,
        "tae_denom": tae_denom,
        "vpu_denom": vpu_denom,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect BPU chip specs and board configs")
    ap.add_argument("--board", default=None, help="Resolve a board IP from .env.board / boards.json")
    ap.add_argument("--list-boards", action="store_true", help="List all configured boards (optionally filtered by --chip)")
    ap.add_argument("--chip", default=None, help="j6p / nash-p / s6p / nash-starry-p")
    ap.add_argument("--freq-hz", type=int, default=None)
    ap.add_argument("--freq-ghz", type=float, default=None)
    ap.add_argument("--search-dir", default=None)
    ap.add_argument("--probe-live", action="store_true")
    ap.add_argument("--shell-exports", action="store_true", help="Print KEY=VALUE lines for board_bench.sh")
    args = ap.parse_args()

    if args.list_boards:
        print(json.dumps(list_boards(chip=args.chip), indent=2, ensure_ascii=False))
        return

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
        args.chip or "j6p",
        freq_hz=args.freq_hz,
        freq_ghz=args.freq_ghz,
        search_dir=args.search_dir,
    )
    print(json.dumps(spec, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
