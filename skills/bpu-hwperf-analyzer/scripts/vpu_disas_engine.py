#!/usr/bin/env python3
"""Pure-Python, zero-external-dependency B30 VPU & VAE binary disassembler and compute analyzer.

Extracts 1:1 hardware-aligned VPU kernel launches, L1M pointer ranges, algorithmic OP counts,
and VAE vector OP counts directly from HBM inner ELF sections (`.horizon.acu_elf` +
`.horizon.vpu_elf`), even on production `debug=False` stripped HBMs with zero `.horizon.debug_info`.
"""
from __future__ import annotations

import re
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ELF_MAGIC = b"\x7fELF"
SYM_ENTRY_BYTES = 24
RELA_ENTRY_BYTES = 24
STT_OBJECT = 1
STT_FUNC = 2

# ELF relocation types in Horizon ACU / VPU ELFs
R_ACU_VPU_TASK_COMMAND = 9
R_VPU_PROGRAM_START = 2

# B30pa / B30ga ACU -> VPU launch encodings
ACU_MISC_ENG = 31
ACU_IPB32_VPU_REG_IDX = 12
ACU_APB32_IAID_REG_IDX = 9
IPB_DESC_ADDR_LIMIT = 0x100
IPB_DESC_SLOT_STRIDE = 0x40
IPB_DESC1_OFFSET = 0x04
IPB_TRIG_ADDRS = (0x100, 0x104, 0x108, 0x10C)
APB_IAID_VPU_BASE = 0x2100000000
APB_IAID_VPU_STRIDE = 0x20000
APB_IAID_TRIG_OFFSET = 0x100

# B30 VPU task_command register keys (`B30VpuHostSideConfig.cpp`)
CB0_KEY_BASE = 0xF0016000
CB0_KEY_END = 0xF00167FC
CB0_TOTAL_SLOTS = 512
VPU_WARP_DESC0_KEY = 0xF0003000
VPU_WARP_DESC1_KEY = 0xF0003004
VPU_WG_SIZE_X_KEY = 0xF0003020
VPU_WG_SIZE_Y_KEY = 0xF0003024
VPU_WG_SIZE_Z_KEY = 0xF0003028
VPU_GROUP_NUM_X_KEY = 0xF0003030
VPU_GROUP_NUM_Y_KEY = 0xF0003034
VPU_GROUP_NUM_Z_KEY = 0xF0003038

# B30 VPU 64-bit ISA top-level 4-bit flags & register encoding ranges (`VPURegisterInfo.td`)
VPU_FLAG_MEM_CVT = 0x0
VPU_FLAG_TERNARY = 0x3
VPU_FLAG_VALU = 0x4
VPU_FLAG_CTRL_SALU = 0x8
VGPR_LIMIT = 192
TID_X_REG = 193
WGPR_BASE = 224
WGPR_LIMIT = 256
CGPR_BASE = 1024
CGPR_LIMIT = 1536
L1M_MAX_BYTES_PER_CORE = 8 * 1024 * 1024
DEFAULT_VPU_PTR_SPAN_BYTES = 4096
MAX_LOOP_TRIP_GUARD = 1_048_576

# B30 ACU VAE engine IDs (`acu_disas_engine.py`)
VAE_ENG_MAP: Dict[int, str] = {
    7: "Vae0",
    13: "Vae1",
    12: "Vae2",
    23: "Vae3",
    28: "Vae4",
}
BROADCAST_VAE_ENG = 29

VALU_UNARY_OPCODES = frozenset({32, 36, 42, 43, 44})
VALU_CMP_OPCODES = frozenset({2, 3, 65})
VALU_ARITH_OPCODES = frozenset({
    0, 1, 4, 5, 6, 7, 8, 9, 10, 11,
    33, 34, 35, 37, 38, 39, 40, 41,
    64, 66, 67, 68, 70,
})
ATOMIC_OPCODES = frozenset({50, 52, 53, 54, 55, 56, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75})

VPU_INST_SYM_RE = re.compile(r"_vpu_inst_(\d+)(?:_(.+))?$")


def _read_cstr(strtab: bytes, off: int) -> str:
    if off < 0 or off >= len(strtab):
        return ""
    end = strtab.find(b"\x00", off)
    raw = strtab[off:] if end < 0 else strtab[off:end]
    return raw.decode("utf-8", errors="replace")


def parse_elf_sections(buf: bytes) -> Dict[str, Tuple[int, int, int]]:
    """Parse ELF64 section headers into `{name: (sh_addr, sh_offset, sh_size)}`."""
    if len(buf) < 64 or buf[:4] != ELF_MAGIC:
        raise ValueError("Buffer is not a valid ELF64 image")
    e_shoff = struct.unpack_from("<Q", buf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", buf, 58)
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    shstr_off, shstr_sz = struct.unpack_from("<QQ", buf, shstr_hdr + 24)
    shstr = buf[shstr_off : shstr_off + shstr_sz]
    out: Dict[str, Tuple[int, int, int]] = {}
    for idx in range(e_shnum):
        base = e_shoff + idx * e_shentsize
        sh_name, _sh_type, _sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", buf, base)
        out[_read_cstr(shstr, sh_name)] = (sh_addr, sh_offset, sh_size)
    return out


def parse_elf_symbols_and_relas(
    elf_bytes: bytes,
    secs: Mapping[str, Tuple[int, int, int]],
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, str, int]]]:
    """Return `(symbols, relocations)` honouring ELF64 `sh_link` (`.dynsym` vs `.symtab`).

    In linked dynamic ELFs (`.horizon.acu_elf` and `.horizon.vpu_elf`), `.rela.dyn` has `sh_link`
    pointing to `.dynsym` (whose string table is `.dynstr`), whereas static functions (`funcCall_*`)
    live in `.symtab` (whose string table is `.strtab`). Resolving each `SHT_RELA` table through its
    exact `sh_link` symbol section avoids any index skew between `.dynsym` and `.symtab`.
    """
    if len(elf_bytes) < 64 or elf_bytes[:4] != ELF_MAGIC:
        return [], []
    e_shoff = struct.unpack_from("<Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum, _ = struct.unpack_from("<HHH", elf_bytes, 58)
    if e_shoff == 0 or e_shnum == 0:
        return [], []

    sec_headers: List[Tuple[int, int, int, int]] = []
    for idx in range(e_shnum):
        base = e_shoff + idx * e_shentsize
        _sh_name, sh_type, _sh_flags, _sh_addr, sh_offset, sh_size, sh_link, _sh_info = struct.unpack_from(
            "<IIQQQQII", elf_bytes, base
        )
        sec_headers.append((sh_type, sh_offset, sh_size, sh_link))

    sym_tables_by_shidx: Dict[int, List[Dict[str, Any]]] = {}
    for sh_idx, (sh_type, sym_off, sym_sz, str_shidx) in enumerate(sec_headers):
        if sh_type not in (2, 11):  # SHT_SYMTAB (2) or SHT_DYNSYM (11)
            continue
        if not (0 <= str_shidx < len(sec_headers)):
            continue
        _, str_off, str_sz, _ = sec_headers[str_shidx]
        strtab = elf_bytes[str_off : str_off + str_sz]
        tbl: List[Dict[str, Any]] = []
        for pos in range(sym_off, sym_off + sym_sz, SYM_ENTRY_BYTES):
            st_name, st_info, _other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", elf_bytes, pos)
            tbl.append({
                "name": _read_cstr(strtab, st_name),
                "type": st_info & 0xF,
                "shndx": st_shndx,
                "value": st_value,
                "size": st_size,
            })
        sym_tables_by_shidx[sh_idx] = tbl

    # Merge `.symtab` (preferred) + any `.dynsym`-only symbols for symbol lookups
    merged_symbols: List[Dict[str, Any]] = []
    seen_names: set[str] = set()
    for sh_idx, (sh_type, *_rest) in enumerate(sec_headers):
        if sh_type == 2 and sh_idx in sym_tables_by_shidx:
            for s in sym_tables_by_shidx[sh_idx]:
                merged_symbols.append(s)
                if s["name"]:
                    seen_names.add(s["name"])
    for sh_idx, (sh_type, *_rest) in enumerate(sec_headers):
        if sh_type == 11 and sh_idx in sym_tables_by_shidx:
            for s in sym_tables_by_shidx[sh_idx]:
                if not s["name"] or s["name"] not in seen_names:
                    merged_symbols.append(s)
                    if s["name"]:
                        seen_names.add(s["name"])

    relas: List[Tuple[int, int, str, int]] = []
    for sh_type, r_off, r_sz, sym_shidx in sec_headers:
        if sh_type != 4:  # SHT_RELA (4)
            continue
        linked_syms = sym_tables_by_shidx.get(sym_shidx, merged_symbols)
        for pos in range(r_off, r_off + r_sz, RELA_ENTRY_BYTES):
            off_val, r_info, r_addend = struct.unpack_from("<QQq", elf_bytes, pos)
            sym_idx = r_info >> 32
            r_type = r_info & 0xFFFFFFFF
            sym_name = linked_syms[sym_idx]["name"] if 0 <= sym_idx < len(linked_syms) else ""
            relas.append((off_val, r_type, sym_name, r_addend))
    return merged_symbols, relas


def _classify_kernel_symbol(kernel_sym: str) -> str:
    m = VPU_INST_SYM_RE.search(kernel_sym)
    if m:
        return m.group(2) if m.group(2) else "<triton_inline>"
    return kernel_sym or "<unknown_vpu_kernel>"


def _parse_task_command_words(cmd_bytes: bytes) -> Tuple[Dict[int, int], Dict[int, int]]:
    n_u32 = (len(cmd_bytes) // 8) * 2
    words = struct.unpack_from(f"<{n_u32}I", cmd_bytes, 0)
    cb_map: Dict[int, int] = {}
    cfg_map: Dict[int, int] = {}
    for key, val in zip(words[0::2], words[1::2]):
        if CB0_KEY_BASE <= key <= CB0_KEY_END:
            cb_map[(key - CB0_KEY_BASE) >> 2] = val
        elif 0xF0003000 <= key <= 0xF0003040:
            cfg_map[key] = val
    return cb_map, cfg_map


def _extract_high_cb_args(cb_map: Mapping[int, int]) -> List[int]:
    """Read contiguous arguments placed downward from `CB[511], CB[510], ...`."""
    args: List[int] = []
    idx = CB0_TOTAL_SLOTS - 1
    while idx >= 0 and idx in cb_map:
        args.append(int(cb_map[idx]))
        idx -= 1
    return args


def _sign_extend(val: int, bits: int) -> int:
    sign_bit = 1 << (bits - 1)
    return (val & (sign_bit - 1)) - (val & sign_bit)


def _decode_single_vpu_inst(w: int) -> Dict[str, Any]:
    """Decode one 64-bit B30 VPU instruction into per-lane OPs, memory bytes, and loop metadata."""
    flag = (w >> 60) & 0xF
    if flag == VPU_FLAG_VALU:
        opcode = (w >> 41) & 0xFF
        pack = (w >> 29) & 0x3
        is_sfu = (w >> 31) & 0x1
        lanes_mul = 2 if pack == 1 else 1
        src0 = w & 0x7FF
        src1 = (w >> 11) & 0x7FF
        dest = (w >> 32) & 0x1FF
        alu_ops = 0
        if opcode in VALU_ARITH_OPCODES or opcode in VALU_UNARY_OPCODES or opcode in VALU_CMP_OPCODES:
            alu_ops = lanes_mul
        sfu_ops = lanes_mul if is_sfu else 0
        return {
            "kind": "valu_cmp" if opcode in VALU_CMP_OPCODES else "valu",
            "opcode": opcode,
            "ops_per_lane": alu_ops + sfu_ops,
            "sfu_ops_per_lane": sfu_ops,
            "l1m_rd_per_lane": 0,
            "l1m_wr_per_lane": 0,
            "dest": dest,
            "src0": src0,
            "src1": src1,
            "cmp_mode": (w >> 22) & 0x7,
        }

    if flag == VPU_FLAG_TERNARY:
        op4 = (w >> 41) & 0xF
        pack = (w >> 45) & 0x3
        is_sfu = (w >> 56) & 0x1
        lanes_mul = 2 if pack == 1 else 1
        if op4 == 6:  # VFMA (`fma.fp16x2`) -> 2 mul + 2 add = 4 FLOPs/lane
            ops = 4
        elif op4 == 0:  # VMAD (`mad.s32` / `mad.s16x2`) -> 2 ops/element
            ops = 2 * lanes_mul
        else:  # VSELECT / VBITSEL / VSHUFFLE
            ops = lanes_mul
        if is_sfu:
            ops += lanes_mul
        return {
            "kind": "fma" if op4 == 6 else "ternary",
            "opcode": op4,
            "ops_per_lane": ops,
            "sfu_ops_per_lane": lanes_mul if is_sfu else 0,
            "l1m_rd_per_lane": 0,
            "l1m_wr_per_lane": 0,
            "dest": (w >> 32) & 0x1FF,
            "src0": w & 0x7FF,
            "src1": (w >> 11) & 0x7FF,
        }

    if flag == VPU_FLAG_MEM_CVT:
        opcode = (w >> 41) & 0xFF
        if opcode == 1:  # MOV / CVT / ReadSp
            from_t = (w >> 22) & 0xF
            to_t = (w >> 26) & 0xF
            pack = (w >> 55) & 0x3
            is_sp = ((w >> 11) & 0x1) == 1
            is_cvt = (not is_sp) and (from_t != to_t)
            return {
                "kind": "cvt" if is_cvt else "mov",
                "opcode": opcode,
                "ops_per_lane": (2 if pack == 1 else 1) if is_cvt else 0,
                "sfu_ops_per_lane": 0,
                "l1m_rd_per_lane": 0,
                "l1m_wr_per_lane": 0,
                "dest": (w >> 32) & 0xFF,
                "src0": w & 0x7FF,
                "is_sp": is_sp,
            }
        if opcode == 3:  # PRMT byte permute
            return {
                "kind": "prmt",
                "opcode": opcode,
                "ops_per_lane": 1,
                "sfu_ops_per_lane": 0,
                "l1m_rd_per_lane": 0,
                "l1m_wr_per_lane": 0,
            }
        if opcode == 32:  # LD_LOCAL (`ld.l`): multiLoadDataNum encodes `(dn_raw + 1)` 32-bit words
            dn_words = ((w >> 53) & 0xF) + 1
            return {
                "kind": "ld_l1m",
                "opcode": opcode,
                "ops_per_lane": 0,
                "sfu_ops_per_lane": 0,
                "l1m_rd_per_lane": dn_words * 4,
                "l1m_wr_per_lane": 0,
            }
        if opcode == 33:  # ST_LOCAL (`st.l`): imm4 encodes word count (`0` -> 1 word fallback, `1..4` -> words)
            dn_raw = (w >> 53) & 0xF
            dn_words = dn_raw if dn_raw >= 1 else 1
            return {
                "kind": "st_l1m",
                "opcode": opcode,
                "ops_per_lane": 0,
                "sfu_ops_per_lane": 0,
                "l1m_rd_per_lane": 0,
                "l1m_wr_per_lane": dn_words * 4,
            }
        if opcode in ATOMIC_OPCODES:
            space = (w >> 53) & 0x3
            pack = (w >> 55) & 0x3
            is_l1m = space == 3
            return {
                "kind": "atomic",
                "opcode": opcode,
                "ops_per_lane": 2 if pack == 1 else 1,
                "sfu_ops_per_lane": 0,
                "l1m_rd_per_lane": 4 if is_l1m else 0,
                "l1m_wr_per_lane": 4 if is_l1m else 0,
            }
        return {
            "kind": "mem_other",
            "opcode": opcode,
            "ops_per_lane": 0,
            "sfu_ops_per_lane": 0,
            "l1m_rd_per_lane": 0,
            "l1m_wr_per_lane": 0,
        }

    if flag == VPU_FLAG_CTRL_SALU:
        salu_op = (w >> 54) & 0xF
        if salu_op == 15:  # SALU INIT `%wK, imm32` (bit 51 inverted by PostEncodeSaluInitWSGPR)
            raw_dst = ((w ^ (1 << 51)) >> 46) & 0x3F
            imm32 = _sign_extend(w & 0xFFFFFFFF, 32)
            return {
                "kind": "salu_init",
                "ops_per_lane": 0,
                "sfu_ops_per_lane": 0,
                "l1m_rd_per_lane": 0,
                "l1m_wr_per_lane": 0,
                "w_reg": WGPR_BASE + (raw_dst & 0x1F),
                "imm32": imm32,
            }
        if salu_op == 0:
            op_p1 = (w >> 58) & 0x3
            op_p2 = (w >> 30) & 0x3
            if op_p1 == 0 and op_p2 == 1:  # BR `$cond, offset30` (byte offset relative to current PC)
                byte_off = _sign_extend(w & 0x3FFFFFFF, 30)
                return {
                    "kind": "br",
                    "ops_per_lane": 0,
                    "sfu_ops_per_lane": 0,
                    "l1m_rd_per_lane": 0,
                    "l1m_wr_per_lane": 0,
                    "byte_offset": byte_off,
                }
        return {
            "kind": "ctrl_or_salu",
            "ops_per_lane": 0,
            "sfu_ops_per_lane": 0,
            "l1m_rd_per_lane": 0,
            "l1m_wr_per_lane": 0,
        }

    return {
        "kind": "other",
        "ops_per_lane": 0,
        "sfu_ops_per_lane": 0,
        "l1m_rd_per_lane": 0,
        "l1m_wr_per_lane": 0,
    }


def _resolve_reg_const(reg_enc: int, cb_map: Mapping[int, int], reg_vals: Mapping[int, int]) -> Optional[int]:
    if CGPR_BASE <= reg_enc < CGPR_LIMIT:
        c_idx = reg_enc - CGPR_BASE
        if c_idx in cb_map:
            return _sign_extend(cb_map[c_idx], 32)
    if reg_enc in reg_vals:
        return reg_vals[reg_enc]
    return None


def _infer_loop_trip_counts(
    decoded: Sequence[Dict[str, Any]],
    cb_map: Mapping[int, int],
) -> Tuple[List[int], int]:
    """Propagate scalar/constant loop bounds to assign an execution multiplier to each instruction."""
    n = len(decoded)
    mult = [1] * n
    reg_vals: Dict[int, int] = {}
    max_trip = 1

    for idx, ins in enumerate(decoded):
        kind = ins["kind"]
        if kind == "salu_init":
            reg_vals[ins["w_reg"]] = ins["imm32"]
        elif kind == "mov" and not ins.get("is_sp"):
            val = _resolve_reg_const(ins["src0"], cb_map, reg_vals)
            if val is not None:
                reg_vals[ins["dest"]] = val

        if kind != "br" or ins["byte_offset"] >= 0:
            continue

        target_idx = max(0, idx + (ins["byte_offset"] // 8))
        if target_idx >= idx:
            continue

        trip = 1
        # Inspect induction step (`add` / `sub`) and bound (`cmp`) inside `[target_idx .. idx)`
        step_by_reg: Dict[int, int] = {}
        for k in range(target_idx, idx):
            dk = decoded[k]
            if dk["kind"] == "valu" and dk["opcode"] in (0, 1, 10, 11):
                if dk["dest"] == dk["src0"]:
                    s_val = _resolve_reg_const(dk["src1"], cb_map, reg_vals)
                    if s_val is not None and s_val != 0:
                        step_by_reg[dk["dest"]] = -s_val if dk["opcode"] in (10, 11) else s_val
        for k in range(idx - 1, target_idx - 1, -1):
            dk = decoded[k]
            if dk["kind"] != "valu_cmp":
                continue
            iv_reg = dk["src0"]
            lim_val = _resolve_reg_const(dk["src1"], cb_map, reg_vals)
            step_val = step_by_reg.get(iv_reg)
            init_val = reg_vals.get(iv_reg, 0)
            if lim_val is not None and step_val is not None and step_val != 0:
                span = lim_val - init_val
                if span > 0 and step_val > 0:
                    trip = max(1, min(MAX_LOOP_TRIP_GUARD, (span + step_val - 1) // step_val))
                    break
                if span < 0 and step_val < 0:
                    abs_st = abs(step_val)
                    trip = max(1, min(MAX_LOOP_TRIP_GUARD, (abs(span) + abs_st - 1) // abs_st))
                    break

        max_trip = max(max_trip, trip)
        for k in range(target_idx, idx + 1):
            mult[k] *= trip

    return mult, max_trip


def _total_launched_threads(cfg_map: Mapping[int, int], cb_map: Mapping[int, int]) -> int:
    wg_x = max(1, int(cfg_map.get(VPU_WG_SIZE_X_KEY) or 64))
    wg_y = max(1, int(cfg_map.get(VPU_WG_SIZE_Y_KEY) or 1))
    wg_z = max(1, int(cfg_map.get(VPU_WG_SIZE_Z_KEY) or 1))
    gn_x = max(1, int(cfg_map.get(VPU_GROUP_NUM_X_KEY) or 1))
    gn_y = max(1, int(cfg_map.get(VPU_GROUP_NUM_Y_KEY) or 1))
    gn_z = max(1, int(cfg_map.get(VPU_GROUP_NUM_Z_KEY) or 1))
    total = wg_x * wg_y * wg_z * gn_x * gn_y * gn_z
    # If Triton generated a guard `cmp.lt.setp.u32 %v, %tid.x, %c0`, clamp active threads to CB[0]
    if gn_x * gn_y * gn_z == 1 and wg_y == 1 and wg_z == 1:
        c0 = cb_map.get(0)
        if c0 is not None and 0 < c0 < wg_x and (wg_x - c0) <= 64:
            return int(c0)
    return total


def _estimate_builtin_kernel(
    ktype: str,
    high_args: Sequence[int],
    l1m_max_bytes: int = L1M_MAX_BYTES_PER_CORE,
) -> Optional[Dict[str, Any]]:
    """Decode exact tensor shapes, algorithmic OPs, and L1M pointers for HBDK built-in VPU ops."""
    low = ktype.lower()
    if (low.startswith("layernormhead") or low.startswith("rmsnormhead")) and len(high_args) >= 12:
        is_rms = low.startswith("rmsnormhead")
        ptr_cnt = len(high_args) - 10
        ptrs = [a for a in high_args[:ptr_cnt] if 0 <= a < l1m_max_bytes]
        scalars = high_args[ptr_cnt:]
        batch = max(1, scalars[0])
        aligned_r = max(1, scalars[1])
        actual_r = max(1, scalars[4]) if scalars[4] > 0 else aligned_r
        elems = batch * actual_r
        elem_b = 4 if "f32" in low else 2
        ops_per_elem = 6 if is_rms else 8
        in_out_b = batch * aligned_r * elem_b
        param_b = aligned_r * elem_b * (1 if is_rms else 2)
        return {
            "elements": elems,
            "total_ops": elems * ops_per_elem,
            "l1m_read_bytes": in_out_b + param_b,
            "l1m_write_bytes": in_out_b,
            "pointer_addrs": ptrs,
            "pointer_spans": [in_out_b] * min(2, len(ptrs)) + [aligned_r * elem_b] * max(0, len(ptrs) - 2),
        }

    if low.startswith("softmaxhead") and len(high_args) >= 11:
        ptr_cnt = len(high_args) - 8
        ptrs = [a for a in high_args[:ptr_cnt] if 0 <= a < l1m_max_bytes]
        scalars = high_args[ptr_cnt:]
        batch, aligned_r, actual_r = max(1, scalars[0]), max(1, scalars[1]), max(1, scalars[2])
        elems = batch * actual_r
        elem_b = 4 if "f32" in low else 2
        span_b = batch * aligned_r * elem_b
        return {
            "elements": elems,
            "total_ops": elems * 5,
            "l1m_read_bytes": span_b,
            "l1m_write_bytes": span_b + batch * 4,
            "pointer_addrs": ptrs,
            "pointer_spans": [span_b] * len(ptrs),
        }

    if low.startswith("safesoftmax") and len(high_args) >= 27:
        is_int_q = ("si8" in low) or ("si16" in low) or ("u8" in low) or ("ui8" in low) or ("ui16" in low)
        # Quantized SafeSoftmax appends 1 extra bitcasted float scale after `originalReduceSize` (26 scalars vs 25);
        # `split` variants have 3 L1M tensor pointers (`out_hi`, `out_lo`, `in`) instead of 2 (`out`, `in`).
        scalar_cnt = 26 if (is_int_q and len(high_args) >= 28) else 25
        ptr_cnt = len(high_args) - scalar_cnt
        ptrs = [a for a in high_args[:ptr_cnt] if 0 <= a < l1m_max_bytes]
        scalars = high_args[ptr_cnt:]
        # scalars[0..5] = sizes on 4 outside-layout axes + (sizeOnB, sizeOnR)
        sz_out = [max(1, x) for x in scalars[0:4]]
        sz_b = max(1, scalars[4])
        sz_r = max(1, scalars[5])
        aligned_reduce = sz_out[3] * sz_r
        raw_orig_reduce = scalars[24]
        orig_reduce = raw_orig_reduce if 0 < raw_orig_reduce <= aligned_reduce else aligned_reduce
        batch_elems = sz_out[0] * sz_out[1] * sz_out[2] * sz_b
        aligned_total = batch_elems * aligned_reduce
        elems = batch_elems * orig_reduce
        in_b = 1 if ("si8" in low or "u8" in low or "ui8" in low) else (4 if "f32" in low else 2)
        out_b = 2 if "split" in low else in_b
        ops_per_elem = 8 if is_int_q else 6
        rd_bytes = aligned_total * in_b
        wr_bytes = aligned_total * out_b
        return {
            "elements": elems,
            "total_ops": elems * ops_per_elem,
            "l1m_read_bytes": rd_bytes,
            "l1m_write_bytes": wr_bytes,
            "pointer_addrs": ptrs,
            "pointer_spans": (
                [aligned_total, aligned_total, rd_bytes][: len(ptrs)]
                if "split" in low
                else [max(rd_bytes, wr_bytes)] * len(ptrs)
            ),
        }

    if low.startswith("warp2d") and len(high_args) >= 17:
        ptr_cnt = len(high_args) - 14
        ptrs = [a for a in high_args[:ptr_cnt] if 0 <= a < l1m_max_bytes]
        sc = high_args[ptr_cnt:]
        in_bw, out_bw, blk_c, batch = max(1, sc[0]), max(1, sc[1]), max(1, sc[2]), max(1, sc[3])
        in_h, out_h, out_w = max(1, sc[4] + 1), max(1, sc[6]), max(1, sc[7])
        ch = blk_c * 2
        elems = batch * out_h * out_w * ch
        elem_b = 4 if "f32" in low else 2
        out_span = batch * out_h * (out_bw * 32) * ch * elem_b
        in_span = batch * in_h * (in_bw * 32) * ch * elem_b
        mv_span = batch * out_h * (out_bw * 32) * 2 * elem_b
        return {
            "elements": elems,
            "total_ops": elems * 14,
            "l1m_read_bytes": mv_span + min(in_span * 2, elems * 4 * elem_b),
            "l1m_write_bytes": out_span,
            "pointer_addrs": ptrs,
            "pointer_spans": [out_span, in_span, mv_span][: len(ptrs)],
        }

    if low.startswith("resize2d") and len(high_args) >= 12:
        ptr_cnt = len(high_args) - 10
        ptrs = [a for a in high_args[:ptr_cnt] if 0 <= a < l1m_max_bytes]
        sc = high_args[ptr_cnt:]
        blk_c, in_h, in_bw = max(1, sc[0]), max(1, sc[1]), max(1, sc[2])
        out_h, out_bw = max(1, sc[4]), max(1, sc[5])
        elem_b = 4 if "f32" in low else 2
        ch = blk_c * (1 if elem_b == 4 else 2)
        elems = out_h * (out_bw * 32) * ch
        out_span = elems * elem_b
        in_span = in_h * (in_bw * 32) * ch * elem_b
        return {
            "elements": elems,
            "total_ops": elems * 10,
            "l1m_read_bytes": min(in_span * 2, elems * 4 * elem_b),
            "l1m_write_bytes": out_span,
            "pointer_addrs": ptrs,
            "pointer_spans": [out_span, in_span][: len(ptrs)],
        }

    return None


def estimate_vpu_kernel_profile(
    *,
    kernel_sym: str,
    inst_bytes: bytes,
    cb_map: Mapping[int, int],
    cfg_map: Mapping[int, int],
    l1m_max_bytes: int = L1M_MAX_BYTES_PER_CORE,
) -> Dict[str, Any]:
    """Decode one VPU kernel launch into exact/estimated OPs, L1M R/W bytes, and L1M pointer spans."""
    ktype = _classify_kernel_symbol(kernel_sym)
    high_args = _extract_high_cb_args(cb_map)
    threads = _total_launched_threads(cfg_map, cb_map)

    builtin = _estimate_builtin_kernel(ktype, high_args, l1m_max_bytes=l1m_max_bytes)
    if builtin is not None:
        return {
            "kernel_sym": kernel_sym,
            "kernel_type": ktype,
            "threads": threads,
            "n_insts": len(inst_bytes) // 8,
            "loop_trip_count": 1,
            **builtin,
        }

    n_words = len(inst_bytes) // 8
    words = struct.unpack_from(f"<{n_words}Q", inst_bytes, 0) if n_words > 0 else ()
    decoded = [_decode_single_vpu_inst(w) for w in words]
    mults, max_trip = _infer_loop_trip_counts(decoded, cb_map)

    ops_per_thread = sum(d["ops_per_lane"] * m for d, m in zip(decoded, mults))
    rd_per_thread = sum(d["l1m_rd_per_lane"] * m for d, m in zip(decoded, mults))
    wr_per_thread = sum(d["l1m_wr_per_lane"] * m for d, m in zip(decoded, mults))

    total_ops = max(threads, ops_per_thread * threads)
    l1m_rd = rd_per_thread * threads
    l1m_wr = wr_per_thread * threads
    est_span = max(DEFAULT_VPU_PTR_SPAN_BYTES, l1m_rd, l1m_wr)
    ptrs = sorted({a for a in high_args if 0 <= a < l1m_max_bytes and (a % 32 == 0)})
    elems = max(threads, (l1m_wr or l1m_rd) // 2)

    return {
        "kernel_sym": kernel_sym,
        "kernel_type": ktype,
        "threads": threads,
        "n_insts": n_words,
        "loop_trip_count": max_trip,
        "elements": elems,
        "total_ops": total_ops,
        "l1m_read_bytes": l1m_rd,
        "l1m_write_bytes": l1m_wr,
        "pointer_addrs": ptrs,
        "pointer_spans": [min(est_span, l1m_max_bytes - p) for p in ptrs],
    }


def extract_acu_vpu_launches(
    *,
    hbm_bytes: bytes,
    hbm_secs: Mapping[str, Tuple[int, int, int]],
    acu_bytes: bytes,
    acu_secs: Mapping[str, Tuple[int, int, int]],
    funccalls: Sequence[Tuple[str, bytes]],
    l1m_max_bytes: int = L1M_MAX_BYTES_PER_CORE,
) -> Dict[str, List[Dict[str, Any]]]:
    """Align ACU `Ipb32Vpu` / `Apb32Iaid` triggers 1:1 with `Vpu0` and `Vpu1` kernel profiles."""
    empty: Dict[str, List[Dict[str, Any]]] = {"Vpu0": [], "Vpu1": []}
    if ".horizon.vpu_elf" not in hbm_secs or ".text" not in acu_secs:
        return empty

    _, vpu_off, vpu_sz = hbm_secs[".horizon.vpu_elf"]
    vpu_bytes = hbm_bytes[vpu_off : vpu_off + vpu_sz]
    vpu_secs = parse_elf_sections(vpu_bytes)
    if ".text" not in vpu_secs:
        return empty

    v_text_vaddr, v_text_off, _ = vpu_secs[".text"]
    v_syms, v_relas = parse_elf_symbols_and_relas(vpu_bytes, vpu_secs)
    v_sym_by_name = {s["name"]: s for s in v_syms if s["name"] and s["size"] > 0}

    # Map task_command symbol -> vpu_inst symbol via R_VPU_PROGRAM_START relocations inside task_command ranges
    cmd_bounds = [
        (s["value"], s["value"] + s["size"], s["name"])
        for s in v_syms
        if "_vpu_task_command_" in s["name"] and s["size"] > 0
    ]
    cmd_to_inst: Dict[str, str] = {}
    for r_off, r_type, sym_name, _ in v_relas:
        if r_type != R_VPU_PROGRAM_START or not sym_name:
            continue
        for lo, hi, cname in cmd_bounds:
            if lo <= r_off < hi:
                cmd_to_inst[cname] = sym_name
                break

    # Fallback index-based pairing `_vpu_task_command_<k>` -> `_vpu_inst_<k>[_<op>]`
    inst_by_idx: Dict[str, str] = {}
    for sname in v_sym_by_name:
        m = VPU_INST_SYM_RE.search(sname)
        if m:
            inst_by_idx[m.group(1)] = sname

    profile_cache: Dict[str, Dict[str, Any]] = {}

    def get_cmd_profile(cmd_name: str) -> Optional[Dict[str, Any]]:
        if cmd_name in profile_cache:
            return profile_cache[cmd_name]
        csym = v_sym_by_name.get(cmd_name)
        if not csym:
            return None
        iname = cmd_to_inst.get(cmd_name)
        if not iname:
            idx_tail = cmd_name.rsplit("_vpu_task_command_", 1)[-1]
            iname = inst_by_idx.get(idx_tail, "")
        isym = v_sym_by_name.get(iname) if iname else None
        c_off = v_text_off + (csym["value"] - v_text_vaddr)
        cmd_buf = vpu_bytes[c_off : c_off + csym["size"]]
        cb_map, cfg_map = _parse_task_command_words(cmd_buf)
        inst_buf = b""
        if isym:
            i_off = v_text_off + (isym["value"] - v_text_vaddr)
            inst_buf = vpu_bytes[i_off : i_off + isym["size"]]
        prof = estimate_vpu_kernel_profile(
            kernel_sym=iname or cmd_name,
            inst_bytes=inst_buf,
            cb_map=cb_map,
            cfg_map=cfg_map,
            l1m_max_bytes=l1m_max_bytes,
        )
        profile_cache[cmd_name] = prof
        return prof

    # Map ACU instruction virtual address -> `_vpu_task_command_<k>` via `.horizon.acu_elf` `.rela.dyn`
    a_syms, a_relas = parse_elf_symbols_and_relas(acu_bytes, acu_secs)
    acu_vaddr_to_cmd: Dict[int, str] = {
        r_off: sym_name
        for r_off, r_type, sym_name, _ in a_relas
        if r_type == R_ACU_VPU_TASK_COMMAND and "_vpu_task_command_" in sym_name
    }
    fc_vaddr_by_name = {s["name"]: s["value"] for s in a_syms if s["type"] == STT_FUNC}

    launches: Dict[str, List[Dict[str, Any]]] = {"Vpu0": [], "Vpu1": []}
    pending_slot_cmd: Dict[Tuple[int, int], str] = {}

    for fc_name, buf in funccalls:
        fc_base = fc_vaddr_by_name.get(fc_name, 0)
        words = struct.unpack_from(f"<{len(buf) // 8}Q", buf, 0)
        for wi, w in enumerate(words):
            eng = (w >> 59) & 0x1F
            if eng != ACU_MISC_ENG:
                continue
            reg_idx = (w >> 52) & 0x7F
            inst_vaddr = fc_base + wi * 8

            if reg_idx == ACU_IPB32_VPU_REG_IDX:
                sel = (w >> 48) & 0xF
                byte_addr = ((w >> 32) & 0x7FFF) * 4
                data = w & 0xFFFFFFFF
                for vpu_id in (0, 1):
                    if not (sel & (1 << vpu_id)):
                        continue
                    if byte_addr < IPB_DESC_ADDR_LIMIT and (byte_addr % IPB_DESC_SLOT_STRIDE) == IPB_DESC1_OFFSET:
                        slot = byte_addr // IPB_DESC_SLOT_STRIDE
                        cname = acu_vaddr_to_cmd.get(inst_vaddr)
                        if cname:
                            pending_slot_cmd[(vpu_id, slot)] = cname
                    elif data == 1 and byte_addr in IPB_TRIG_ADDRS:
                        slot = (byte_addr - IPB_TRIG_ADDRS[0]) // 4
                        cname = pending_slot_cmd.get((vpu_id, slot), "")
                        prof = get_cmd_profile(cname) if cname else None
                        launches[f"Vpu{vpu_id}"].append({
                            "func_call": fc_name,
                            "word_idx": wi,
                            "task_cmd": cname,
                            "profile": prof,
                        })
            elif reg_idx == ACU_APB32_IAID_REG_IDX:
                apb_addr = ((w >> 32) & 0xFFFFF) * 4
                rel = apb_addr - (APB_IAID_VPU_BASE & 0xFFFFFFFF)
                if rel >= 0:
                    vpu_id = rel // APB_IAID_VPU_STRIDE
                    off_in = rel % APB_IAID_VPU_STRIDE
                    if vpu_id in (0, 1):
                        cname = acu_vaddr_to_cmd.get(inst_vaddr)
                        if cname:
                            pending_slot_cmd[(int(vpu_id), 0)] = cname
                        elif off_in == APB_IAID_TRIG_OFFSET and (w & 0xFFFFFFFF) == 1:
                            c_cur = pending_slot_cmd.get((int(vpu_id), 0), "")
                            launches[f"Vpu{int(vpu_id)}"].append({
                                "func_call": fc_name,
                                "word_idx": wi,
                                "task_cmd": c_cur,
                                "profile": get_cmd_profile(c_cur) if c_cur else None,
                            })

    return launches


def _vae_tensor_elements(tsz_word: int) -> int:
    if tsz_word <= 0:
        return 0
    h = ((tsz_word & 0xFFF) | (((tsz_word >> 12) & 0xF) << 12)) + 1
    w = (((tsz_word >> 16) & 0xFFF) | (((tsz_word >> 28) & 0xF) << 12) | (((tsz_word >> 48) & 0xF) << 16)) + 1
    c = ((tsz_word >> 32) & 0x3FFF) + 1
    return h * w * c


def _vae_ops_per_elem(cfg_word: int) -> int:
    func = (cfg_word >> 36) & 0xF
    op = (cfg_word >> 32) & 0xF
    if func == 0:  # Misc / FetchLut setup -> 0 compute ops
        return 0
    if func == 1 and op == 3:  # Eltwise MULADD -> 2 ops/element
        return 2
    return 1


def decode_acu_vae_triggers_words(words: Sequence[int], n_vae: int = 5) -> List[Dict[str, Any]]:
    """Decode ACU 64-bit word stream for `Vae0..{n_vae-1}` and `VaeAll (29)` triggers and OP counts."""
    eff_n_vae = max(1, int(n_vae))
    valid_names = {f"Vae{k}" for k in range(eff_n_vae)}
    active_vae_map = {e: name for e, name in VAE_ENG_MAP.items() if name in valid_names}
    tracked_engs = set(active_vae_map.keys()) | {BROADCAST_VAE_ENG}
    regs: Dict[int, Dict[int, int]] = {e: {} for e in tracked_engs}
    triggers: List[Dict[str, Any]] = []

    for wi, w in enumerate(words):
        b7 = w >> 56
        eng = b7 >> 3
        if eng not in regs:
            continue
        sub = b7 & 0x7
        b6_hi = (w >> 52) & 0xF
        val52 = w & ((1 << 52) - 1)
        is_go = (sub & 4) != 0
        reg_idx = ((sub & 0x3) << 4) | b6_hi
        if eng == BROADCAST_VAE_ENG and not is_go:
            for ve in active_vae_map:
                regs[ve][reg_idx] = val52
            regs[eng][reg_idx] = val52
            continue
        regs[eng][reg_idx] = val52
        if not is_go:
            continue
        if eng == BROADCAST_VAE_ENG:
            for ve in active_vae_map:
                regs[ve][reg_idx] = val52

        r = regs[eng]
        cfg = r.get(0x10, 0)
        func = (cfg >> 36) & 0xF
        tsz = r.get(0x06, 0) if func == 5 else (r.get(0x02, 0) or r.get(0x06, 0))
        rep_raw = (r.get(0x04, 0) >> 16) & 0xFFFF
        rep = max(1, rep_raw)
        elems = _vae_tensor_elements(tsz) * rep
        ops_mul = _vae_ops_per_elem(cfg)
        bcast_scale = eff_n_vae if eng == BROADCAST_VAE_ENG else 1
        triggers.append({
            "word_idx": wi,
            "engine": "VaeAll" if eng == BROADCAST_VAE_ENG else active_vae_map[eng],
            "func": func,
            "op": (cfg >> 32) & 0xF,
            "elements": elems * bcast_scale,
            "ops": elems * ops_mul * bcast_scale,
        })

    return triggers


def summarize_vpu_kernels(
    aligned_launches: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Aggregate per-launch VPU profiles + HWPERF intervals into a ranked kernel breakdown table."""
    by_type: Dict[str, Dict[str, Any]] = {}
    for item in aligned_launches:
        prof = item.get("profile") or {}
        ktype = str(prof.get("kernel_type") or "<unknown_vpu_kernel>")
        dur_us = max(0.0, float(item["t_end"]) - float(item["t_start"]))
        ops = int(prof.get("total_ops") or 0)
        elems = int(prof.get("elements") or 0)
        rd_b = int(prof.get("l1m_read_bytes") or 0)
        wr_b = int(prof.get("l1m_write_bytes") or 0)
        vpu_u = str(item.get("unit") or "Vpu0")

        agg = by_type.get(ktype)
        if agg is None:
            agg = {
                "kernel": ktype,
                "calls": 0,
                "vpu0_calls": 0,
                "vpu1_calls": 0,
                "engine_us": 0.0,
                "ivs": [],
                "elements": 0,
                "ops": 0,
                "l1m_rd_bytes": 0,
                "l1m_wr_bytes": 0,
                "n_insts": int(prof.get("n_insts") or 0),
                "threads": int(prof.get("threads") or 0),
            }
            by_type[ktype] = agg

        agg["calls"] += 1
        if vpu_u == "Vpu0":
            agg["vpu0_calls"] += 1
        else:
            agg["vpu1_calls"] += 1
        agg["engine_us"] += dur_us
        agg["ivs"].append((float(item["t_start"]), float(item["t_end"])))
        agg["elements"] += elems
        agg["ops"] += ops
        agg["l1m_rd_bytes"] += rd_b
        agg["l1m_wr_bytes"] += wr_b

    rows: List[Dict[str, Any]] = []
    for agg in by_type.values():
        ivs = sorted(agg["ivs"])
        union_us = 0.0
        if ivs:
            cs, ce = ivs[0]
            for s, e in ivs[1:]:
                if s <= ce:
                    ce = max(ce, e)
                else:
                    union_us += ce - cs
                    cs, ce = s, e
            union_us += ce - cs
        eng_us = agg["engine_us"]
        ops = agg["ops"]
        tot_b = agg["l1m_rd_bytes"] + agg["l1m_wr_bytes"]
        # Effective GOPS across the core's dual-VPU union window (`ops / union_us`), plus per-engine GOPS
        union_gops = (ops / (union_us * 1e3)) if union_us > 1e-3 else 0.0
        l1m_bw_gbps = (tot_b / (union_us * 1e3)) if union_us > 1e-3 else 0.0
        arith_intensity = (ops / float(tot_b)) if tot_b > 0 else None
        rows.append({
            "kernel": agg["kernel"],
            "calls": agg["calls"],
            "vpu0_calls": agg["vpu0_calls"],
            "vpu1_calls": agg["vpu1_calls"],
            "union_us": round(union_us, 2),
            "engine_us": round(eng_us, 2),
            "avg_call_us": round(eng_us / max(1, agg["calls"]), 2),
            "elements_m": round(agg["elements"] / 1e6, 3),
            "ops_m": round(ops / 1e6, 3),
            "active_gops": round(union_gops, 2),
            "l1m_rd_mb": round(agg["l1m_rd_bytes"] / 1048576.0, 2),
            "l1m_wr_mb": round(agg["l1m_wr_bytes"] / 1048576.0, 2),
            "l1m_bw_gbps": round(l1m_bw_gbps, 2),
            "arith_intensity_ops_per_byte": round(arith_intensity, 2) if arith_intensity is not None else None,
            "n_insts": agg["n_insts"],
            "threads": agg["threads"],
        })

    rows.sort(key=lambda r: (r["union_us"], r["ops_m"]), reverse=True)
    return rows
