#!/usr/bin/env python3
"""Declarative Post-Fold IR E0 Optimization Passes (`pfir_passes.py`).

Zero-Agent runtime module (bundled into `assets/_shared_runtime/pfir/pfir_passes.py`).
Operates strictly on post-`hbdk-fold-ddr-compose-subview` backend snapshots with ZERO
hardcoded `op_idx`, function names, or model hashes.

Whitelisted E0 (`0-Byte Bit-Exact`) Passes:
  - `PF-M1` (`enable_recursive_compose_dce`): Recursive N-D DDR `hbdk.compose` + root
    `hbdk.subview` ROI projection and dead-tile `hbdk.store` cascade DCE.
  - `PF-P7A` (`enable_intra_lg_safe_cse_bypass`): Module-prefix-scoped intra-LG
    same-source `hbdk.load` CSE and `hbdk.store -> hbdk.load` bypass gated by exact
    65536-block L1M peak watermark (`< max_lg_l1m_bytes`, default `6.5 MiB`).
  - `PF-H1` (`enable_l1m_disjoint_cluster_interleave`): Conservative L1M-disjoint
    heterogeneous (`conv=0` VPU/DMA vs zero-dep pure-TAE) cluster interleave with
    SSA dominance & optional subprocess `hbdk-post-sched` precheck rollback.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import pfir_ir_utils as u  # noqa: E402
import post_fold_driver as pfd  # noqa: E402

MOD_LOC_RE = re.compile(r'"Mod"\s*:\s*"([^"]*)"')
BLOCK_EXTENT_RE = re.compile(r"block\s*=\s*\[([^\]]+)\]")
SPACE_NAME_RE = re.compile(r"space_name\s*=\s*(\d+)")
DDR_ADDR_RE = re.compile(r"\b(?:ddr|info_ddr)\s*=")

DCE_ERASE_WHITELIST = frozenset({
    "hbdk.compose",
    "hbdk.subview",
    "hbdk.view",
    "hbdk.broadcast",
    "hbdk.implicit_pad",
    "hbdk.check",
    "hbdk.store",
    "hbdk.load",
})
DCE_FORBIDDEN_OPS = frozenset({
    "hbdk.native_store",
    "hbdk.barrier",
    "hbdk.layer_group_end",
    "hbdk.view_ddr",
    "hbdk.send_data_sync",
    "hbdk.receive_data_sync",
    "hbdk.core_sync",
    "hbdk.sync",
    "hbdk.constant",
    "b30.constant",
})
NON_WRITER_OPS = frozenset({
    "hbdk.compose",
    "hbdk.subview",
    "hbdk.view",
    "hbdk.check",
    "hbdk.layer_group_end",
})


def _raw_op(op: Any) -> Any:
    return op.operation if hasattr(op, "operation") else op


def _raw_owner(use_or_val: Any) -> Any:
    owner = getattr(use_or_val, "owner", None)
    return _raw_op(owner) if owner is not None else None


def _type_shape(ty: Any) -> Tuple[int, ...]:
    if hasattr(ty, "shape"):
        return tuple(int(d) for d in ty.shape)
    return ()


def _value_space(val: Any) -> Optional[int]:
    ty_s = str(getattr(val, "type", ""))
    m = SPACE_NAME_RE.search(ty_s)
    return int(m.group(1)) if m else None


def _has_pinned_ddr_range(val: Any) -> bool:
    return bool(DDR_ADDR_RE.search(str(getattr(val, "type", ""))))


def _value_alloc_blocks(val: Any, *, chip_or_march: str = "j6p") -> List[Tuple[int, int]]:
    try:
        enc = val.type.encoding
        if enc is None:
            return []
        ai = [int(x.value) for x in enc["allocated_info"]]
        return u.allocated_info_block_ranges(ai, chip_or_march=chip_or_march)
    except Exception:
        return []


def _parse_block_shape(ty: Any, rank: int) -> Tuple[int, ...]:
    m = BLOCK_EXTENT_RE.search(str(ty))
    if not m:
        return (1,) * rank
    vals = [max(int(tok.strip().split(":")[0]), 1) for tok in m.group(1).split(",") if tok.strip()]
    if len(vals) != rank:
        return (1,) * rank
    return tuple(vals)


def _op_attr_int(op: Any, key: str) -> Optional[int]:
    rop = _raw_op(op)
    if key not in rop.attributes:
        return None
    try:
        return int(rop.attributes[key].value)
    except Exception:
        return None


def _op_attr_ints(op: Any, key: str) -> Optional[List[int]]:
    rop = _raw_op(op)
    if key not in rop.attributes:
        return None
    try:
        return [int(x.value) for x in rop.attributes[key]]
    except Exception:
        return None


def _op_mod_name(op: Any) -> str:
    loc_s = str(_raw_op(op).location)
    m = MOD_LOC_RE.search(loc_s)
    if not m:
        return ""
    mod = m.group(1)
    return mod[6:] if mod.startswith("layer.") else mod


def _iter_dag_blocks(module_op: Any) -> List[Tuple[str, Any]]:
    out: List[Tuple[str, Any]] = []
    top_ops = module_op.operation.regions[0].blocks[0].operations
    for fn_op in top_ops:
        rop = _raw_op(fn_op)
        if "sym_name" not in rop.attributes or not rop.regions:
            continue
        if len(rop.regions[0].blocks) == 0:
            continue
        fname = str(rop.attributes["sym_name"].value)
        blk = rop.regions[0].blocks[0]
        if any(_raw_op(o).name.startswith(("hbdk.", "b30")) for o in blk.operations):
            out.append((fname, blk))
    return out


def _collect_ddr_compose_roots(ops: Sequence[Any]) -> Tuple[List[Any], Set[Any], Dict[Any, Any]]:
    comp_ops: List[Any] = []
    for op in ops:
        rop = _raw_op(op)
        if rop.name != "hbdk.compose" or len(rop.results) != 1 or not rop.operands:
            continue
        rv = rop.results[0]
        if _value_space(rv) == u.MEM_DDR and not _has_pinned_ddr_range(rv) and _op_attr_int(rop, "axis") is not None:
            comp_ops.append(rop)
    comp_set = set(comp_ops)
    parent_of: Dict[Any, Any] = {}
    multi_parent: Set[Any] = set()
    for rop in comp_ops:
        for v in rop.operands:
            ow = _raw_owner(v)
            if ow in comp_set:
                if ow in parent_of and parent_of[ow] is not rop:
                    multi_parent.add(ow)
                parent_of[ow] = rop
    roots = [r for r in comp_ops if r not in parent_of and r not in multi_parent]
    return roots, comp_set - multi_parent, parent_of


def _extract_tree_leaves_and_loads(
    root: Any,
    comp_set: Set[Any],
    parent_of: Mapping[Any, Any],
) -> Optional[Dict[str, Any]]:
    root_val = root.results[0]
    root_shape = _type_shape(root_val.type)
    rank = len(root_shape)
    if rank == 0:
        return None
    leaves: List[Dict[str, Any]] = []
    seen_vals: Set[Any] = set()

    def _walk(node: Any, off: Tuple[int, ...]) -> bool:
        ax = _op_attr_int(node, "axis")
        if ax is None or ax < 0 or ax >= rank:
            return False
        cur = 0
        for v in node.operands:
            oshape = _type_shape(v.type)
            if len(oshape) != rank or _value_space(v) != u.MEM_DDR:
                return False
            c_off = tuple(off[a] + (cur if a == ax else 0) for a in range(rank))
            cur += oshape[ax]
            ow = _raw_owner(v)
            if ow in comp_set and parent_of.get(ow) is node:
                if not _walk(ow, c_off):
                    return False
            else:
                if v in seen_vals:
                    return False
                seen_vals.add(v)
                leaves.append({"val": v, "box": (c_off, oshape)})
        return cur == _type_shape(node.results[0].type)[ax]

    if not _walk(root, (0,) * rank) or not leaves:
        return None

    loads: List[Dict[str, Any]] = []
    stack: List[Tuple[Any, Tuple[int, ...]]] = [(root_val, (0,) * rank)]
    while stack:
        val, shift = stack.pop()
        for use in val.uses:
            uo = _raw_owner(use)
            if uo is None:
                return None
            if uo.name == "hbdk.subview":
                so, ss, st = _op_attr_ints(uo, "offsets"), _op_attr_ints(uo, "sizes"), _op_attr_ints(uo, "strides")
                if not so or not ss or (st and any(x != 1 for x in st)):
                    return None
                stack.append((uo.results[0], tuple(shift[a] + so[a] for a in range(rank))))
            elif uo.name == "hbdk.load":
                lo, ls, lst = _op_attr_ints(uo, "offsets"), _op_attr_ints(uo, "sizes"), _op_attr_ints(uo, "strides")
                if not lo or not ls or not lst or any(x != 1 for x in lst):
                    return None
                roi_off = tuple(shift[a] + lo[a] for a in range(rank))
                loads.append({"op": uo, "roi": (roi_off, tuple(ls)), "orig_offsets": tuple(lo)})
            else:
                return None
    if not loads:
        return None
    return {
        "root": root,
        "root_shape": root_shape,
        "block_shape": _parse_block_shape(root_val.type, rank),
        "leaves": leaves,
        "loads": loads,
    }


def _new_shaped_ddr_type(ir_mod: Any, proto_ty: Any, new_shape: Sequence[int], context: Any) -> Any:
    shape_prefix = "x".join(str(int(d)) for d in new_shape)
    ty_str = str(proto_ty)
    replaced = re.sub(r"^tensor<[^x>]+(?:x[^x>,]+)*(?=x[A-Za-z!])", f"tensor<{shape_prefix}", ty_str, count=1)
    return ir_mod.Type.parse(replaced, context=context)


def _emit_compose_node(
    ir_mod: Any,
    plan: Mapping[str, Any],
    anchor_op: Any,
    proto_ty: Any,
    leaf_vals: Sequence[Any],
    context: Any,
) -> Any:
    if "leaf" in plan:
        return leaf_vals[int(plan["leaf"])]
    children = [
        _emit_compose_node(ir_mod, ch, anchor_op, proto_ty, leaf_vals, context)
        for ch in plan["children"]
    ]
    rty = _new_shaped_ddr_type(ir_mod, proto_ty, plan["box"][1], context)
    i64 = ir_mod.IntegerType.get_signless(64, context)
    attrs = {na.name: na.attr for na in anchor_op.attributes if na.name != "axis"}
    attrs["axis"] = ir_mod.IntegerAttr.get(i64, int(plan["axis"]))
    with ir_mod.InsertionPoint(anchor_op):
        new_op = ir_mod.Operation.create(
            "hbdk.compose", results=[rty], operands=children, attributes=attrs, loc=anchor_op.location
        )
    return _raw_op(new_op).results[0]


def _rewire_ddr_load(ir_mod: Any, load_op: Any, new_src: Any, new_offs: Sequence[int], context: Any) -> bool:
    orig_offs = tuple(_op_attr_ints(load_op, "offsets") or ())
    if load_op.operands[0] == new_src and orig_offs == tuple(new_offs):
        return False
    i64 = ir_mod.IntegerType.get_signless(64, context)
    attrs = {na.name: na.attr for na in load_op.attributes if na.name != "offsets"}
    attrs["offsets"] = ir_mod.ArrayAttr.get([ir_mod.IntegerAttr.get(i64, int(v)) for v in new_offs])
    n_reg = len(load_op.regions)
    with ir_mod.InsertionPoint(load_op):
        new_op = ir_mod.Operation.create(
            "hbdk.load",
            results=[load_op.results[0].type],
            operands=[new_src],
            attributes=attrs,
            regions=n_reg,
            loc=load_op.location,
        )
    rop = _raw_op(new_op)
    load_op.results[0].replace_all_uses_with(rop.results[0])
    load_op.erase()
    return True


def _is_dead_tile_op(op: Any) -> bool:
    rop = _raw_op(op)
    nm = rop.name
    if nm in DCE_FORBIDDEN_OPS:
        return False
    if nm not in DCE_ERASE_WHITELIST and not nm.startswith("b30."):
        return False
    for reg in rop.regions:
        for blk in reg.blocks:
            if len(list(blk.operations)) > 0:
                return False
    if not rop.results or any(len(list(r.uses)) != 0 for r in rop.results):
        return False
    if nm == "hbdk.store":
        if len(rop.results) != 1 or _value_space(rop.results[0]) != u.MEM_DDR or _has_pinned_ddr_range(rop.results[0]):
            return False
    return True


def _run_dead_tile_dce(module_op: Any, max_rounds: int = 64) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for _ in range(max_rounds):
        erased_round = 0
        for _, blk in _iter_dag_blocks(module_op):
            for op in list(blk.operations):
                rop = _raw_op(op)
                if _is_dead_tile_op(rop):
                    nm = rop.name
                    rop.erase()
                    counts[nm] = counts.get(nm, 0) + 1
                    erased_round += 1
        if erased_round == 0:
            break
    return counts


def run_pf_m1_recursive_compose_dce(module_op: Any, dry_run: bool = False) -> Dict[str, Any]:
    """Execute or scan `PF-M1`: recursive N-D DDR compose ROI projection + dead-tile DCE."""
    from hbdk4.compiler import ir as ir_mod  # type: ignore

    context = module_op.context
    trees_matched = 0
    loads_rewired = 0
    dead_leaves_found = 0

    for _, blk in _iter_dag_blocks(module_op):
        ops = [_raw_op(o) for o in blk.operations]
        roots, comp_set, parent_of = _collect_ddr_compose_roots(ops)
        for root in roots:
            tree = _extract_tree_leaves_and_loads(root, comp_set, parent_of)
            if tree is None:
                continue
            leaf_boxes = [lf["box"] for lf in tree["leaves"]]
            acc_rois = [ld["roi"] for ld in tree["loads"]]
            proj = u.project_rois_to_leaf_subtrees(
                root_shape=tree["root_shape"],
                leaf_boxes=leaf_boxes,
                accessor_rois=acc_rois,
                block_shape=tree["block_shape"],
            )
            if proj is None:
                continue
            if not proj["dead_leaf_ids"] and len(proj["groups"]) <= 1 and len(tree["leaves"]) <= len(root.operands):
                continue
            trees_matched += 1
            dead_leaves_found += len(proj["dead_leaf_ids"])
            if dry_run:
                continue
            leaf_vals = [lf["val"] for lf in tree["leaves"]]
            proto_ty = root.results[0].type
            grp_vals = {
                g["group_id"]: _emit_compose_node(ir_mod, g["plan"], root, proto_ty, leaf_vals, context)
                for g in proj["groups"]
            }
            for ld_info, asgn in zip(tree["loads"], proj["accessor_plans"]):
                if _rewire_ddr_load(ir_mod, ld_info["op"], grp_vals[asgn["group_id"]], asgn["new_offsets"], context):
                    loads_rewired += 1

    erased_by_op = {} if dry_run else _run_dead_tile_dce(module_op)
    return {
        "trees_matched": trees_matched,
        "dead_leaves_found": dead_leaves_found,
        "loads_rewired": loads_rewired,
        "dce_erased_counts": erased_by_op,
    }


def _partition_lgs(ops: Sequence[Any]) -> List[Tuple[int, int]]:
    bounds: List[Tuple[int, int]] = []
    start = 0
    for idx, op in enumerate(ops):
        if op.name == "hbdk.layer_group_end":
            bounds.append((start, idx))
            start = idx + 1
    if start < len(ops):
        bounds.append((start, len(ops) - 1))
    return bounds


def _lg_matches_prefixes(ops: Sequence[Any], s: int, e: int, prefixes: Sequence[str]) -> bool:
    if not prefixes:
        return False
    for idx in range(s, e + 1):
        mod = _op_mod_name(ops[idx])
        if mod and any(mod == p or mod.startswith(p + ".") for p in prefixes):
            return True
    return False


def _estimate_lg_peak_l1m(
    ops: Sequence[Any],
    s: int,
    e: int,
    idx_map: Mapping[Any, int],
    *,
    chip_or_march: str = "j6p",
) -> int:
    lifetimes: List[Tuple[int, int, List[Tuple[int, int]]]] = []
    for i in range(s, e + 1):
        for r in ops[i].results:
            if _value_space(r) != u.MEM_L1M:
                continue
            blks = _value_alloc_blocks(r, chip_or_march=chip_or_march)
            if not blks:
                continue
            uses = [idx_map.get(_raw_owner(use), i) for use in r.uses]
            last_u = min(max([i, *uses]), e)
            lifetimes.append((i, last_u, blks))
    return u.compute_peak_l1m_bytes_for_lifetimes(lifetimes)


def _single_result_check(op: Any) -> Optional[Any]:
    if len(op.results) != 1:
        return None
    uses = list(op.results[0].uses)
    if len(uses) != 1:
        return None
    chk = _raw_owner(uses[0])
    if chk is None or chk.name != "hbdk.check" or len(chk.results) != 1:
        return None
    return chk


def _has_intervening_l1m_write(
    ops: Sequence[Any],
    start_idx: int,
    end_idx: int,
    target_blocks: Sequence[Tuple[int, int]],
    *,
    erased: Optional[Set[Any]] = None,
    chip_or_march: str = "j6p",
) -> bool:
    # Fail closed if target L1M allocation blocks are missing/unparseable.
    if not target_blocks:
        return True
    for idx in range(start_idx + 1, end_idx):
        op = ops[idx]
        if erased and op in erased:
            continue
        if op.name in NON_WRITER_OPS:
            continue
        for r in op.results:
            if _value_space(r) == u.MEM_L1M:
                r_blocks = _value_alloc_blocks(r, chip_or_march=chip_or_march)
                if not r_blocks or u.block_ranges_overlap(target_blocks, r_blocks):
                    return True
    return False


def run_pf_p7a_intra_lg_cse_bypass(
    module_op: Any,
    allow_mod_prefixes: Sequence[str],
    max_lg_l1m_bytes: int,
    dry_run: bool = False,
    *,
    chip_or_march: str = "j6p",
) -> Dict[str, Any]:
    """Execute or scan `PF-P7A`: module-scoped intra-LG load CSE & store->load bypass."""
    cse_merged = 0
    store_load_bypassed = 0
    eligible_lgs = 0

    for _, blk in _iter_dag_blocks(module_op):
        ops = [_raw_op(o) for o in blk.operations]
        idx_map = {op: i for i, op in enumerate(ops)}
        for s, e in _partition_lgs(ops):
            if not _lg_matches_prefixes(ops, s, e, allow_mod_prefixes):
                continue
            if _estimate_lg_peak_l1m(ops, s, e, idx_map, chip_or_march=chip_or_march) >= max_lg_l1m_bytes:
                continue
            eligible_lgs += 1
            seen_loads: Dict[Tuple[Any, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], str], Tuple[int, Any]] = {}
            seen_stores: Dict[Any, Tuple[int, Any, Any]] = {}
            erased: Set[Any] = set()
            to_erase: List[Any] = []
            for i in range(s, e + 1):
                op = ops[i]
                if op in erased:
                    continue
                if op.name == "hbdk.store" and len(op.operands) == 1 and len(op.results) == 1:
                    chk_s = _single_result_check(op)
                    if chk_s is not None and _value_space(op.operands[0]) == u.MEM_L1M:
                        seen_stores[op.results[0]] = (i, op, chk_s)
                        seen_stores[chk_s.results[0]] = (i, op, chk_s)
                elif op.name == "hbdk.load" and len(op.operands) == 1 and len(op.results) == 1:
                    chk_l = _single_result_check(op)
                    if chk_l is None:
                        continue
                    src = op.operands[0]
                    offs = tuple(_op_attr_ints(op, "offsets") or ())
                    szs = tuple(_op_attr_ints(op, "sizes") or ())
                    strs_raw = _op_attr_ints(op, "strides")
                    strs = tuple(strs_raw) if strs_raw is not None else ()
                    unit_strides = (strs_raw is None) or (len(strs) == len(offs) and all(x == 1 for x in strs))
                    if src in seen_stores and offs == (0,) * len(offs) and unit_strides:
                        st_i, st_op, chk_s = seen_stores[src]
                        if st_op not in erased and chk_s not in erased:
                            x_val = st_op.operands[0]
                            if str(x_val.type) == str(chk_l.results[0].type) and not _has_intervening_l1m_write(
                                ops,
                                st_i,
                                i,
                                _value_alloc_blocks(x_val, chip_or_march=chip_or_march),
                                erased=erased,
                                chip_or_march=chip_or_march,
                            ):
                                store_load_bypassed += 1
                                if not dry_run:
                                    chk_l.results[0].replace_all_uses_with(x_val)
                                    erased.update({chk_l, op})
                                    to_erase.extend([chk_l, op])
                                    rem_store_uses = [
                                        u_item for u_item in chk_s.results[0].uses
                                        if _raw_owner(u_item) not in erased
                                    ]
                                    if not rem_store_uses and not _has_pinned_ddr_range(src):
                                        erased.update({chk_s, st_op})
                                        to_erase.extend([chk_s, st_op])
                                        seen_stores.pop(st_op.results[0], None)
                                        seen_stores.pop(chk_s.results[0], None)
                                continue
                    lkey = (src, offs, szs, strs, str(chk_l.results[0].type))
                    if lkey in seen_loads:
                        prev_i, prev_chk = seen_loads[lkey]
                        if prev_chk not in erased and not _has_intervening_l1m_write(
                            ops,
                            prev_i,
                            i,
                            _value_alloc_blocks(prev_chk.results[0], chip_or_march=chip_or_march),
                            erased=erased,
                            chip_or_march=chip_or_march,
                        ):
                            cse_merged += 1
                            if not dry_run:
                                chk_l.results[0].replace_all_uses_with(prev_chk.results[0])
                                erased.update({chk_l, op})
                                to_erase.extend([chk_l, op])
                            continue
                    seen_loads[lkey] = (i, chk_l)
            # Defer actual MLIR `.erase()` calls until after scanning the LG so no `ops[idx]` is freed mid-pass.
            if not dry_run:
                for dead_op in to_erase:
                    dead_op.erase()

    return {
        "eligible_lgs": eligible_lgs,
        "cse_loads_merged": cse_merged,
        "store_load_bypassed": store_load_bypassed,
    }


def _check_ssa_dominance(ops: Sequence[Any]) -> bool:
    defined: Dict[Any, int] = {}
    for idx, op in enumerate(ops):
        for r in op.results:
            defined[r] = idx
    for idx, op in enumerate(ops):
        for v in op.operands:
            def_i = defined.get(v)
            if def_i is not None and def_i >= idx:
                return False
    return True


def run_pf_h1_disjoint_cluster_interleave(
    module_op: Any,
    dry_run: bool = False,
    *,
    chip_or_march: str = "j6p",
) -> Dict[str, Any]:
    """Execute or scan `PF-H1`: conservative L1M-disjoint `conv=0` / pure-TAE LG swap."""
    swaps = 0
    for _, blk in _iter_dag_blocks(module_op):
        ops = [_raw_op(o) for o in blk.operations]
        lgs = _partition_lgs(ops)
        if len(lgs) < 3:
            continue
        idx_map = {op: i for i, op in enumerate(ops)}
        def_lg: Dict[Any, int] = {}
        lg_meta: List[Dict[str, Any]] = []
        for k, (s, e) in enumerate(lgs):
            conv = sum(1 for i in range(s, e + 1) if ops[i].name == "b30.conv2d")
            vpu = sum(1 for i in range(s, e + 1) if ops[i].name.startswith("b30vpu."))
            is_ret = any("return" in ops[i].name for i in range(s, e + 1))
            blks: List[Tuple[int, int]] = []
            has_unalloc_l1m = False
            for i in range(s, e + 1):
                for r in ops[i].results:
                    def_lg[r] = k
                    if _value_space(r) == u.MEM_L1M:
                        r_blks = _value_alloc_blocks(r, chip_or_march=chip_or_march)
                        if not r_blks:
                            has_unalloc_l1m = True
                        else:
                            blks.extend(r_blks)
            lg_meta.append({
                "s": s, "e": e, "conv": conv, "vpu": vpu, "is_ret": is_ret,
                "blocks": u.merge_block_ranges(blks),
                "has_unalloc_l1m": has_unalloc_l1m,
            })

        k = 0
        while k + 1 < len(lg_meta) - 1:
            cur, nxt = lg_meta[k], lg_meta[k + 1]
            if cur["is_ret"] or nxt["is_ret"] or not (cur["conv"] == 0 and cur["vpu"] > 0):
                k += 1
                continue
            if not (nxt["conv"] > 0 and nxt["vpu"] == 0):
                k += 1
                continue
            has_dep = any(
                def_lg.get(v) == k for i in range(nxt["s"], nxt["e"] + 1) for v in ops[i].operands
            )
            cross_l1m = False
            for i in range(cur["s"], cur["e"] + 1):
                for r in ops[i].results:
                    if _value_space(r) != u.MEM_L1M:
                        continue
                    for use in r.uses:
                        oidx = idx_map.get(_raw_owner(use))
                        if oidx is not None and not (cur["s"] <= oidx <= cur["e"]):
                            cross_l1m = True
                            break
                    if cross_l1m:
                        break
                if cross_l1m:
                    break
            if (
                has_dep
                or cross_l1m
                or cur["has_unalloc_l1m"]
                or nxt["has_unalloc_l1m"]
                or u.block_ranges_overlap(cur["blocks"], nxt["blocks"])
            ):
                k += 1
                continue
            swaps += 1
            if not dry_run:
                anchor = ops[cur["s"]]
                for i in range(nxt["s"], nxt["e"] + 1):
                    ops[i].move_before(anchor)
            k += 2

        if swaps and not dry_run:
            new_ops = [_raw_op(o) for o in blk.operations]
            if not _check_ssa_dominance(new_ops):
                raise RuntimeError("PF-H1 cluster interleave violated SSA dominance")
    return {"interleaved_pairs": swaps}


def _verify_post_sched_subprocess(bc_path: str, march: str) -> Tuple[bool, str]:
    mbpu = pfd.resolve_internal_mbpu(march)
    probe_code = (
        "import sys; import hbdk4.compiler as hc; "
        "from hbdk4.compiler.passmanager import PassManager; "
        "from hbdk4.compiler.utils.default import default_context; "
        "import post_fold_driver as d; "
        f"d.parse_cl(['--mbpu={mbpu}']); "
        "m = hc.load(sys.argv[1]); "
        "pm = PassManager.parse('builtin.module(func.func(hbdk-post-sched))', context=default_context); "
        "d.parse_cl([]); pm.run(m.module)"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = THIS_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", probe_code, bc_path], env=env, capture_output=True, text=True)
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()[:400]


def scan_post_fold_bc(
    bc_path: str,
    allow_mod_prefixes: Optional[Sequence[str]] = None,
    *,
    march: str = "nash-p",
) -> Dict[str, Any]:
    import hbdk4.compiler as hc  # type: ignore

    m = hc.load(bc_path)
    m1 = run_pf_m1_recursive_compose_dce(m.module, dry_run=True)
    mods: Set[str] = set()
    total_lgs = 0
    for _, blk in _iter_dag_blocks(m.module):
        ops = [_raw_op(o) for o in blk.operations]
        total_lgs += len(_partition_lgs(ops))
        for op in ops:
            md = _op_mod_name(op)
            if md:
                mods.add(".".join(md.split(".")[:3]))
    eff_prefixes = list(allow_mod_prefixes) if allow_mod_prefixes is not None else sorted(mods)
    geom = u.get_l1m_geometry(march)
    p7a = run_pf_p7a_intra_lg_cse_bypass(
        m.module,
        eff_prefixes,
        geom["max_lg_l1m_bytes"],
        dry_run=True,
        chip_or_march=march,
    )
    h1 = run_pf_h1_disjoint_cluster_interleave(m.module, dry_run=True, chip_or_march=march)
    return {
        "bc_sha256": pfd.sha256_file(bc_path),
        "march": march,
        "total_lgs": total_lgs,
        "discovered_mod_prefixes": sorted(mods),
        "pf_m1": m1,
        "pf_p7a": p7a,
        "pf_h1": h1,
    }


def apply_post_fold_passes(
    *,
    in_bc: str,
    out_bc: str,
    raw_spec: Mapping[str, Any],
    march: str = "nash-p",
) -> Dict[str, Any]:
    spec = u.validate_pfir_spec(raw_spec, chip_or_march=march)
    os.makedirs(os.path.dirname(os.path.abspath(out_bc)), exist_ok=True)
    if not u.has_active_pfir_pass(spec):
        shutil.copyfile(in_bc, out_bc)
        return {"changed": False, "spec": spec, "out_bc_sha256": pfd.sha256_file(out_bc)}

    import hbdk4.compiler as hc  # type: ignore

    m = hc.load(in_bc)
    rep: Dict[str, Any] = {"spec": spec}
    if spec["enable_recursive_compose_dce"]:
        rep["pf_m1"] = run_pf_m1_recursive_compose_dce(m.module, dry_run=False)
    if spec["enable_intra_lg_safe_cse_bypass"]:
        rep["pf_p7a"] = run_pf_p7a_intra_lg_cse_bypass(
            m.module,
            spec["allow_mod_prefixes"],
            int(spec["max_lg_l1m_bytes"]),
            dry_run=False,
            chip_or_march=march,
        )

    pre_h1_tmp: Optional[str] = None
    if spec["enable_l1m_disjoint_cluster_interleave"]:
        if spec["verify_local_post_sched"]:
            fd, pre_h1_tmp = tempfile.mkstemp(prefix="ako_pre_h1_", suffix=".bc")
            os.close(fd)
            with open(pre_h1_tmp, "wb") as tf:
                m.module.write_bytecode(tf)
        rep["pf_h1"] = run_pf_h1_disjoint_cluster_interleave(m.module, dry_run=False, chip_or_march=march)

    m.module.operation.verify()
    with open(out_bc, "wb") as fh:
        m.module.write_bytecode(fh)
        fh.flush()
        os.fsync(fh.fileno())

    if pre_h1_tmp and os.path.isfile(pre_h1_tmp):
        try:
            if rep.get("pf_h1", {}).get("interleaved_pairs", 0) > 0:
                ok_sched, msg = _verify_post_sched_subprocess(out_bc, march)
                rep["pf_h1"]["post_sched_ok"] = ok_sched
                if not ok_sched:
                    rep["pf_h1"]["rolled_back_reason"] = msg
                    shutil.copyfile(pre_h1_tmp, out_bc)
        finally:
            os.unlink(pre_h1_tmp)

    in_sha = pfd.sha256_file(in_bc)
    out_sha = pfd.sha256_file(out_bc)
    rep["changed"] = in_sha != out_sha
    rep["in_bc_sha256"] = in_sha
    rep["out_bc_sha256"] = out_sha
    return rep


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Declarative Post-Fold IR E0 Pass Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_sc = sub.add_parser("scan")
    sp_sc.add_argument("--bc", "--in-bc", dest="bc", required=True)
    sp_sc.add_argument("--march", default="nash-p")
    sp_sc.add_argument("--out-json", default="")

    sp_ap = sub.add_parser("apply")
    sp_ap.add_argument("--bc", "--in-bc", dest="bc", required=True)
    sp_ap.add_argument("--out-bc", required=True)
    sp_ap.add_argument("--spec", required=True)
    sp_ap.add_argument("--march", default="nash-p")
    sp_ap.add_argument("--out-report", default="")

    args = ap.parse_args(argv)
    if args.cmd == "scan":
        res = scan_post_fold_bc(args.bc, march=args.march)
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as fh:
                fh.write(txt + "\n")
        else:
            print(txt)
        return 0

    try:
        raw_spec = json.load(open(args.spec, encoding="utf-8"))
        rep = apply_post_fold_passes(in_bc=args.bc, out_bc=args.out_bc, raw_spec=raw_spec, march=args.march)
    except u.PfirGuardError as exc:
        print(f"[PFIR GUARD FAIL] {exc}", file=sys.stderr)
        return pfd.EXIT_GUARD_VIOLATION

    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.out_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
        with open(args.out_report, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
