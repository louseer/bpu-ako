#!/usr/bin/env python3
"""B30 ACU 64-bit disassembly, GPR memory-space parser, calibrated 24-bit HWPERF
timestamp unwrapping, and 1-us live-range occupancy engine.

Works across J6P (nash-p), J6H (nash-h), J6M (nash-m), and S6P (nash-starry-p) because
all share the homogeneous B30 ACU 64-bit instruction set and hardware engine slot encoding.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as _np  # type: ignore
    np: Any = _np
except ImportError:  # pragma: no cover - pure-stdlib fallback for python3 -I environments
    np = None

# B30 (J6P nash-p, J6H nash-h, J6M nash-m & S6P nash-starry-p) ACU 5-bit engine_id -> HWPERF unit name
HW_MAP_ENG: Dict[int, str] = {
    0: "Trans0", 2: "Trans1", 14: "Trans2", 16: "Trans3",
    1: "Aae0", 3: "Aae1", 15: "Aae2", 17: "Aae3", 19: "Aae4", 22: "Aae5",
    4: "Tae0", 5: "Tae1", 6: "Tae2", 20: "Tae3",
    7: "Vae0", 13: "Vae1", 12: "Vae2", 23: "Vae3", 28: "Vae4",
    8: "Load0", 9: "Load1", 24: "Load2", 25: "Load3",
    10: "Store0", 11: "Store1", 26: "Store2", 27: "Store3",
}
BROADCAST_VAE_ENG = 29

UNIT_GROUPS = ["LOAD", "STORE", "TAE", "VAE", "VPU", "TRANS", "AAE"]
UNIT_GROUP_IDX = {u: i for i, u in enumerate(UNIT_GROUPS)}

DEFAULT_TICKS_PER_US = 1000.0
CLOCK_CALIBRATION_REL_TOL = 0.015


def read_elf_sections(buf: bytes) -> Dict[str, Tuple[int, int, int]]:
    """Minimal ELF64 little-endian section header parser."""
    if len(buf) < 64 or buf[:4] != b"\x7fELF":
        raise ValueError("Input buffer is not a valid ELF64 file")
    e_shoff = struct.unpack_from("<Q", buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)
    shstr_off = struct.unpack_from("<Q", buf, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    shstr_sz = struct.unpack_from("<Q", buf, e_shoff + e_shstrndx * e_shentsize + 32)[0]
    shstr = buf[shstr_off : shstr_off + shstr_sz]
    secs: Dict[str, Tuple[int, int, int]] = {}
    for i in range(e_shnum):
        base = e_shoff + i * e_shentsize
        sh_name, _sh_type, _sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", buf, base)
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("utf-8", errors="replace")
        secs[name] = (sh_addr, sh_offset, sh_size)
    return secs


def read_elf_funccalls(acu_bytes: bytes, acu_secs: Dict[str, Tuple[int, int, int]]) -> List[Tuple[str, bytes]]:
    """Extract sorted list of `(funcCall_name, .text bytes)` from `.horizon.acu_elf`."""
    _, sym_off, sym_sz = acu_secs[".symtab"]
    _, str_off, str_sz = acu_secs[".strtab"]
    text_vaddr, text_off, _ = acu_secs[".text"]
    strtab = acu_bytes[str_off : str_off + str_sz]
    fcs: List[Tuple[int, str, bytes]] = []
    for pos in range(sym_off, sym_off + sym_sz, 24):
        st_name, st_info, _, _, st_value, st_size = struct.unpack_from("<IBBHQQ", acu_bytes, pos)
        if st_size == 0 or (st_info & 0xF) != 2:  # STT_FUNC = 2
            continue
        end = strtab.find(b"\x00", st_name)
        name = strtab[st_name:end].decode("utf-8", errors="replace")
        if "funcCall_" in name:
            file_off = text_off + (st_value - text_vaddr)
            fcs.append((st_value, name, acu_bytes[file_off : file_off + st_size]))
    fcs.sort(key=lambda x: x[0])
    return [(n, b) for _, n, b in fcs]


def parse_debug_info_index(dbg: bytes) -> Dict[str, Tuple[int, int]]:
    """Parse `.horizon.debug_info` FlatBuffer -> `{funcCall_name: (inst_vec_offset, inst_vec_len)}`."""
    def read_table(off: int) -> Tuple[int, List[int]]:
        vt_rel = struct.unpack_from("<i", dbg, off)[0]
        vt_off = off - vt_rel
        vt_sz, ob_sz = struct.unpack_from("<HH", dbg, vt_off)
        n = (vt_sz - 4) // 2
        fields = [struct.unpack_from("<H", dbg, vt_off + 4 + 2 * i)[0] for i in range(n)]
        return ob_sz, fields

    def read_str_at_field(tbl_off: int, f_off: int) -> str:
        rel = struct.unpack_from("<I", dbg, tbl_off + f_off)[0]
        s_off = tbl_off + f_off + rel
        slen = struct.unpack_from("<I", dbg, s_off)[0]
        return dbg[s_off + 4 : s_off + 4 + slen].decode("utf-8", errors="replace")

    root_off = struct.unpack_from("<I", dbg, 0)[0]
    _, rfs = read_table(root_off)
    vec_off = root_off + rfs[0] + struct.unpack_from("<I", dbg, root_off + rfs[0])[0]
    elem0 = vec_off + 4 + struct.unpack_from("<I", dbg, vec_off + 4)[0]
    _, efs = read_table(elem0)
    v3_ptr = elem0 + efs[3]
    v3_off = v3_ptr + struct.unpack_from("<I", dbg, v3_ptr)[0]
    v3_len = struct.unpack_from("<I", dbg, v3_off)[0]

    out: Dict[str, Tuple[int, int]] = {}
    for i in range(v3_len):
        p = v3_off + 4 + 4 * i
        fc_off = p + struct.unpack_from("<I", dbg, p)[0]
        _, fc_fs = read_table(fc_off)
        fc_name = read_str_at_field(fc_off, fc_fs[0])
        iv_ptr = fc_off + fc_fs[1]
        iv_off = iv_ptr + struct.unpack_from("<I", dbg, iv_ptr)[0]
        iv_len = struct.unpack_from("<I", dbg, iv_off)[0]
        out[fc_name] = (iv_off, iv_len)
    return out


def lookup_dbg_layer(dbg: bytes, iv_off: int, word_idx: int) -> str:
    p = iv_off + 4 + 4 * word_idx
    o = p + struct.unpack_from("<I", dbg, p)[0]
    vt_rel = struct.unpack_from("<i", dbg, o)[0]
    vt_off = o - vt_rel
    vt_sz, ob_sz = struct.unpack_from("<HH", dbg, vt_off)
    if ob_sz <= 4 or vt_sz < 10:
        return ""
    f2 = struct.unpack_from("<H", dbg, vt_off + 4 + 4)[0]
    if f2 == 0:
        return ""
    rel = struct.unpack_from("<I", dbg, o + f2)[0]
    s_off = o + f2 + rel
    slen = struct.unpack_from("<I", dbg, s_off)[0]
    return dbg[s_off + 4 : s_off + 4 + slen].decode("utf-8", errors="replace")


def parse_gpr_maps(
    hbm_path: str, disas_bin: str, core_id: int = 0
) -> Tuple[List[Dict[int, Tuple[str, str, str]]], int]:
    """Run `hbrt4-disas --internal` and parse per-funcCall GPR map + L2M capacity for target core."""
    env = os.environ.copy()
    resolved = shutil.which(disas_bin) or disas_bin
    real_bin = os.path.realpath(resolved)
    extra_libs = []
    for cand in (
        os.path.join(os.path.dirname(real_bin), "..", "lib"),
        os.path.join(os.path.dirname(real_bin), "..", "..", "..", "..", "compiler", "_mlir_libs"),
        os.path.dirname(real_bin),
        "/usr/local/lib/python3.10/dist-packages/hbdk4/compiler/_mlir_libs",
        "/usr/local/lib/python3.10/dist-packages/hbdk4/runtime/x86_64_unknown_linux_gnu/nash/lib",
        "/usr/ucp",
    ):
        ap = os.path.abspath(cand)
        if os.path.isdir(ap) and ap not in extra_libs:
            extra_libs.append(ap)
    if extra_libs:
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur_ld] if cur_ld else []))
    txt = subprocess.check_output(
        [disas_bin, "--internal", hbm_path], text=True, stderr=subprocess.DEVNULL, env=env
    )
    tasks_by_core: Dict[int, List[List[str]]] = defaultdict(list)
    cur_core = 0
    cur_regs: Optional[List[str]] = None
    in_tasks = False
    l2m_bytes = 0

    for line in txt.splitlines():
        m_l2 = re.search(r"location:L2m;\s*data size:(\d+)", line)
        if m_l2:
            l2m_bytes = max(l2m_bytes, int(m_l2.group(1)))
        m_core = re.match(r"^\s*core_id:\s*(\d+)", line)
        if m_core:
            if cur_regs is not None:
                tasks_by_core[cur_core].append(cur_regs)
                cur_regs = None
            cur_core = int(m_core.group(1))
            in_tasks = False
            continue
        if line.strip() == "[tasks]:":
            in_tasks = True
            continue
        if not in_tasks:
            continue
        if line.startswith("key: Instruction;"):
            if cur_regs is not None:
                tasks_by_core[cur_core].append(cur_regs)
            # Skip non-BPU resizer tasks (`jit_resizer_bpu` / `resizer_inst`) which have no ACU funcCall
            cur_regs = None if "resizer_inst" in line else []
        elif line.startswith("key: Register;") and cur_regs is not None:
            cur_regs.append(line)
    if cur_regs is not None:
        tasks_by_core[cur_core].append(cur_regs)

    tasks = tasks_by_core.get(core_id, [])
    res: List[Dict[int, Tuple[str, str, str]]] = []
    for t in tasks:
        gmap: Dict[int, Tuple[str, str, str]] = {}
        for k, line in enumerate(reversed(t), start=1):
            gpr = k if k <= 2 else k + 1  # GPR 0=zero, GPR 1=0xffff, GPR 3=CoreBaseAddr
            m_name = re.search(r"name:([^;]+);", line)
            m_cat = re.search(r"category:([^;]+);", line)
            m_loc = re.search(r"location:([^;]+);", line)
            name = m_name.group(1) if m_name else "Constant"
            cat = m_cat.group(1).strip() if m_cat else "Const"
            loc = m_loc.group(1).strip() if m_loc else "Const"
            gmap[gpr] = (name, cat, loc)
        res.append(gmap)
    return res, l2m_bytes


def parse_hwperf_log_calibrated(
    log_path: str,
    target_latency_us: Optional[float] = None,
    default_ticks_per_us: float = DEFAULT_TICKS_PER_US,
) -> Tuple[Dict[str, List[Tuple[float, float]]], float, float]:
    """Unwrap 24-bit signed HWPERF timestamps and auto-calibrate tick rate against `perf.json` latency.

    On J6P at 1 GHz HPM counter, 1000 ticks = 1 us. On S6P (1.8 GHz) or frequency-boosted J6P
    variants whose HPM tick tracks BPU or divided clock, comparing `max_raw_ticks` against
    `target_latency_us` automatically calibrates `ticks_per_us` when relative drift exceeds 1.5%.
    """
    raw_intervals: Dict[str, List[Tuple[int, int]]] = {
        name: [] for name in list(HW_MAP_ENG.values()) + ["Vpu0", "Vpu1"]
    }
    open_start: Dict[str, int] = {}
    prev_raw24: Optional[int] = None
    epoch = 0
    t0: Optional[int] = None
    max_ticks = 0

    with open(log_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            ev, val = parts[0], int(parts[1])
            if ev == "ReportJobId130" and t0 is None:
                t0 = val & 0xFFFFFF
                prev_raw24 = t0
                continue
            if ev == "InvalidFlag" or ev.startswith("ReportJobId") or ev.startswith("invalid("):
                continue
            r24 = val & 0xFFFFFF
            if prev_raw24 is None or t0 is None:
                t0 = r24
                prev_raw24 = r24
            backward = (prev_raw24 - r24) & 0xFFFFFF
            # Async writeback jitter is bounded (<= 262144 ticks, ~145-175 us), while sparse traces
            # can legitimately leap > 2^23 ticks forward (e.g. a 6 ms idle gap @ 1.8 GHz = 10.8M ticks).
            is_minor_jitter = 0 < backward <= (1 << 18)
            if is_minor_jitter:
                if r24 > prev_raw24 and epoch > 0:
                    t_abs = (epoch - 1) * (1 << 24) + r24
                else:
                    t_abs = epoch * (1 << 24) + r24
            else:
                if r24 < prev_raw24:
                    epoch += 1
                t_abs = epoch * (1 << 24) + r24
                prev_raw24 = r24
            rel_ticks = max(0, t_abs - t0)
            if rel_ticks > max_ticks:
                max_ticks = rel_ticks
            if ev.endswith("Start"):
                open_start[ev[:-5]] = rel_ticks
            elif ev.endswith("End"):
                u = ev[:-3]
                if u in raw_intervals:
                    s_tick = open_start.pop(u, rel_ticks)
                    raw_intervals[u].append((s_tick, max(s_tick, rel_ticks)))

    ticks_per_us = default_ticks_per_us
    if target_latency_us and target_latency_us > 0 and max_ticks > 0:
        uncalibrated_us = max_ticks / default_ticks_per_us
        rel_gap = abs(uncalibrated_us - target_latency_us) / target_latency_us
        if rel_gap > CLOCK_CALIBRATION_REL_TOL:
            ticks_per_us = max_ticks / target_latency_us

    inv_scale = 1.0 / ticks_per_us
    hw_intervals = {
        u: [(a * inv_scale, b * inv_scale) for a, b in ivs]
        for u, ivs in raw_intervals.items()
    }
    return hw_intervals, max_ticks * inv_scale, ticks_per_us


def parse_hwperf_log(
    log_path: str, target_latency_us: Optional[float] = None
) -> Tuple[Dict[str, List[Tuple[float, float]]], float]:
    """2-tuple wrapper preserving exact backward compatibility with `l2m_reuse_simulator.py`."""
    hw_ivs, max_t, _ = parse_hwperf_log_calibrated(log_path, target_latency_us=target_latency_us)
    return hw_ivs, max_t


class _FloatSeries(list):
    """Lightweight stdlib list wrapper providing `.mean()` and `.max()` when numpy is absent."""

    def max(self) -> float:
        return max(self) if self else 0.0

    def mean(self) -> float:
        return (sum(self) / len(self)) if self else 0.0

    def __getitem__(self, item):  # type: ignore[override]
        res = super().__getitem__(item)
        return _FloatSeries(res) if isinstance(item, slice) else res

    def __sub__(self, other):
        return _FloatSeries(a - b for a, b in zip(self, other))


def _expand_l2m_slot_ranges(ev: Tuple, n_slots: int, bytes_per_slot: int) -> List[Tuple[int, int]]:
    """Expand a 2D or 3D L2M event tuple into clipped `[lo, hi)` slot index ranges.

    Supports both legacy 2D tuples `(t_s, t_e, is_w, addr_b, inner_b, sz0, s0, ...)`
    and 3D tuples `(t_s, t_e, is_w, addr_b, inner_b, sz0, s0, tot_b, layer_str, sz1, s1)`.
    """
    addr_b, inner_b, sz0, s0 = ev[3], ev[4], ev[5], ev[6]
    if len(ev) >= 11:
        sz1, s1 = int(ev[9]), int(ev[10])
    else:
        sz1, s1 = 1, 0
    if inner_b <= 0 or sz0 <= 0 or sz1 <= 0:
        return []
    if sz0 == 1 or s0 <= inner_b:
        span0 = (sz0 - 1) * s0 + inner_b if sz0 > 1 else inner_b
        if sz1 == 1 or s1 <= span0:
            span = (sz1 - 1) * s1 + span0 if sz1 > 1 else span0
            lo = max(0, min(n_slots, addr_b // bytes_per_slot))
            hi = max(lo, min(n_slots, (addr_b + span + bytes_per_slot - 1) // bytes_per_slot))
            return [(lo, hi)] if hi > lo else []
        out: List[Tuple[int, int]] = []
        for j in range(sz1):
            a = addr_b + j * s1
            lo = max(0, min(n_slots, a // bytes_per_slot))
            hi = max(lo, min(n_slots, (a + span0 + bytes_per_slot - 1) // bytes_per_slot))
            if hi > lo:
                out.append((lo, hi))
        return out
    out = []
    for j in range(sz1):
        base_j = addr_b + j * s1
        for k in range(sz0):
            a = base_j + k * s0
            lo = max(0, min(n_slots, a // bytes_per_slot))
            hi = max(lo, min(n_slots, (a + inner_b + bytes_per_slot - 1) // bytes_per_slot))
            if hi > lo:
                out.append((lo, hi))
    return out


def exact_live_occupancy(
    events_list: List[Tuple],
    n_slots: int,
    bytes_per_slot: int,
    t_end_us: float,
    is_l2m: bool = False,
) -> Any:
    """Exact 1-us continuous-time live-range occupancy in MiB (mathematically <= capacity)."""
    nbins = int(t_end_us) + 4
    scale_mib = bytes_per_slot / (1024.0 * 1024.0)
    if n_slots <= 0 or not events_list:
        if np is not None:
            return np.zeros(int(t_end_us) + 1, dtype=np.float64)
        return _FloatSeries([0.0] * (int(t_end_us) + 1))

    events_sorted = sorted(events_list, key=lambda x: (x[0], 0 if (x[2] is True) else 1))
    if np is None:
        birth_l = [-1.0] * n_slots
        w_end_l = [-1.0] * n_slots
        death_l = [-1.0] * n_slots
        diff_l = [0] * (nbins + 1)

        def emit_py(b_val: float, d_val: float) -> None:
            b0 = max(0, min(nbins - 1, int(b_val)))
            d0 = max(0, min(nbins, int(d_val)))
            if d0 > b0:
                diff_l[b0] += 1
                diff_l[d0] -= 1

        for ev in events_sorted:
            t_s, t_e, is_w = ev[0], ev[1], ev[2]
            if not is_l2m:
                bs, be = ev[3], ev[4]
                ranges = [(max(0, min(n_slots, bs)), max(0, min(n_slots, be)))]
            else:
                ranges = _expand_l2m_slot_ranges(ev, n_slots, bytes_per_slot)
            for bs, be in ranges:
                for idx in range(bs, be):
                    if is_w is True:
                        if birth_l[idx] >= 0 and t_s >= w_end_l[idx]:
                            emit_py(birth_l[idx], min(death_l[idx], t_s))
                            birth_l[idx] = t_s
                            w_end_l[idx] = t_e
                            death_l[idx] = t_e
                        elif birth_l[idx] >= 0 and t_s < w_end_l[idx]:
                            w_end_l[idx] = max(w_end_l[idx], t_e)
                            death_l[idx] = max(death_l[idx], t_e)
                        else:
                            birth_l[idx] = t_s
                            w_end_l[idx] = t_e
                            death_l[idx] = t_e
                    elif birth_l[idx] >= 0:
                        if is_w != 2 or death_l[idx] >= t_s:
                            death_l[idx] = max(death_l[idx], t_e)

        for idx in range(n_slots):
            if birth_l[idx] >= 0:
                emit_py(birth_l[idx], death_l[idx])

        running = 0
        out_py = _FloatSeries()
        for k in range(int(t_end_us) + 1):
            running += diff_l[k]
            out_py.append(running * scale_mib)
        return out_py

    birth = np.full(n_slots, -1.0, dtype=np.float64)
    w_end = np.full(n_slots, -1.0, dtype=np.float64)
    death = np.full(n_slots, -1.0, dtype=np.float64)
    diff = np.zeros(nbins + 1, dtype=np.int64)

    def emit(b_arr: Any, d_arr: Any) -> None:
        b0 = np.clip(b_arr.astype(np.int64), 0, nbins - 1)
        d0 = np.clip(d_arr.astype(np.int64), 0, nbins)
        valid = d0 > b0
        if np.any(valid):
            np.add.at(diff, b0[valid], 1)
            np.add.at(diff, d0[valid], -1)

    for ev in events_sorted:
        t_s, t_e, is_w = ev[0], ev[1], ev[2]
        if not is_l2m:
            bs = max(0, min(n_slots, ev[3]))
            be = max(0, min(n_slots, ev[4]))
            ranges = [(bs, be)]
        else:
            ranges = _expand_l2m_slot_ranges(ev, n_slots, bytes_per_slot)

        for bs, be in ranges:
            if bs >= be:
                continue
            b_sl = birth[bs:be]
            d_sl = death[bs:be]
            w_sl = w_end[bs:be]
            if is_w is True:
                old_mask = (b_sl >= 0) & (t_s >= w_sl)
                if np.any(old_mask):
                    emit(b_sl[old_mask], np.minimum(d_sl[old_mask], t_s))
                conc_mask = (b_sl >= 0) & (t_s < w_sl)
                new_mask = ~conc_mask
                if np.any(new_mask):
                    b_sl[new_mask] = t_s
                    w_sl[new_mask] = t_e
                    d_sl[new_mask] = t_e
                if np.any(conc_mask):
                    w_sl[conc_mask] = np.maximum(w_sl[conc_mask], t_e)
                    d_sl[conc_mask] = np.maximum(d_sl[conc_mask], t_e)
            else:
                live = b_sl >= 0
                if is_w == 2:
                    live = live & (d_sl >= t_s)
                if np.any(live):
                    d_sl[live] = np.maximum(d_sl[live], t_e)

    live = birth >= 0
    if np.any(live):
        emit(birth[live], death[live])

    occ_slots = np.cumsum(diff[:-1])
    return occ_slots[: int(t_end_us) + 1] * (bytes_per_slot / (1024.0 * 1024.0))


def union_len(ivs: List[Tuple[float, float]]) -> float:
    if not ivs:
        return 0.0
    ivs_s = sorted(ivs)
    tot = 0.0
    cs, ce = ivs_s[0]
    for s, e in ivs_s[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            tot += ce - cs
            cs, ce = s, e
    return tot + (ce - cs)


def merge_timeline_events(
    raw_events: List[Tuple[int, int, float, float]], gap_us: float = 2.0
) -> List[List[float]]:
    by_key: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for ug, seg, s, e in raw_events:
        by_key[(ug, seg)].append((s, e))
    merged: List[List[float]] = []
    for (ug, seg), ivs in by_key.items():
        ivs.sort()
        cs, ce = ivs[0]
        cnt = 1
        for s, e in ivs[1:]:
            if s <= ce + gap_us:
                if e > ce:
                    ce = e
                cnt += 1
            else:
                merged.append([ug, seg, round(cs, 1), round(ce, 1), cnt])
                cs, ce, cnt = s, e, 1
        merged.append([ug, seg, round(cs, 1), round(ce, 1), cnt])
    merged.sort(key=lambda x: x[2])
    return merged
