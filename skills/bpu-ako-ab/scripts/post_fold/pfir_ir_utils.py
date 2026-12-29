#!/usr/bin/env python3
"""Pure Geometry, 65536-Block L1M Simulator & Guard Validator (`pfir_ir_utils.py`).

Zero-Agent runtime module (pure Python 3.10+ stdlib; bundled into `_shared_runtime/pfir/`).
Provides:
  1. Hard guard validator (`validate_pfir_spec`) enforcing `GUARD-NO-GLOBAL-LGE-ERASE`,
     `GUARD-NO-BLIND-L1M-RELOC`, and `GUARD-NO-SPEC-ONLY-L2M`.
  2. Exact B30 `8 MiB` (`65536 blocks × 128B`) `allocated_info` interval math & peak
     L1M watermark sweep-line simulator.
  3. Multi-axis N-D DDR `hbdk.compose` ROI inverse projection & Guillotine tree planner
     with zero hardcoded `op_idx`.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

PFIR_SPEC_SCHEMA = "ako-pfir-spec-v1"
DEFAULT_ANCHOR_PASS = "hbdk-fold-ddr-compose-subview"

MEM_L1M = 1
MEM_L2M = 2
MEM_DDR = 3

L1M_SLICE_PER_BANK = 8
L1M_SLICE_HEIGHT = 2048
L1M_BLOCK_BYTES = 128
L1M_TOTAL_BLOCKS = 65536
L1M_TOTAL_BYTES = L1M_BLOCK_BYTES * L1M_TOTAL_BLOCKS
DEFAULT_MAX_LG_L1M_BYTES = int(6.5 * 1024 * 1024)  # 6,815,744 B

_J6M_MARCH_KEYS = frozenset({"j6m", "nash-m", "nash_m", "b30g2", "b30ga", "bpu_march_bpu30g2"})


def get_l1m_geometry(chip_or_march: str = "j6p") -> Dict[str, int]:
    """Return physical L1M bank/block geometry for J6M (6 MiB / 12 banks) vs J6P/J6H/S6P (8 MiB / 32 banks)."""
    key = str(chip_or_march or "j6p").strip().lower()
    if key in _J6M_MARCH_KEYS:
        return {
            "l1m_bytes": 6 * 1024 * 1024,
            "banks": 12,
            "slice_height": 4096,
            "total_blocks": 49152,
            "max_lg_l1m_bytes": int(4.8 * 1024 * 1024),
        }
    return {
        "l1m_bytes": 8 * 1024 * 1024,
        "banks": 32,
        "slice_height": 2048,
        "total_blocks": 65536,
        "max_lg_l1m_bytes": int(6.5 * 1024 * 1024),
    }

GUARD_NO_GLOBAL_LGE_ERASE = "GUARD-NO-GLOBAL-LGE-ERASE"
GUARD_NO_BLIND_L1M_RELOC = "GUARD-NO-BLIND-L1M-RELOC"
GUARD_NO_SPEC_ONLY_L2M = "GUARD-NO-SPEC-ONLY-L2M"
GUARD_NO_HARDCODED_OP_IDX = "GUARD-NO-HARDCODED-OP-IDX"

ALLOWED_PFIR_SPEC_KEYS = frozenset({
    "schema_version",
    "anchor_pass",
    "enable_recursive_compose_dce",
    "enable_intra_lg_safe_cse_bypass",
    "enable_l1m_disjoint_cluster_interleave",
    "allow_mod_prefixes",
    "max_lg_l1m_bytes",
    "verify_local_post_sched",
    "forbid_global_lge_erase",
    "forbid_l1m_offset_reloc",
    "forbid_spec_only_l2m",
    "allow_global_lge_erase",
    "allow_blind_l1m_reloc",
    "alloc_l2m_only_for_specified",
    "erase_global_layer_group_end",
    "relocate_allocated_l1m_offsets",
})


class PfirGuardError(ValueError):
    """Raised when a `pfir_spec` violates an empirically verified compiler safety law."""

    def __init__(self, message: str, *, guard_id: str = "GUARD-PFIR-SPEC") -> None:
        super().__init__(message)
        self.guard_id = guard_id


def default_pfir_spec(chip_or_march: str = "j6p") -> Dict[str, Any]:
    geom = get_l1m_geometry(chip_or_march)
    return {
        "schema_version": PFIR_SPEC_SCHEMA,
        "anchor_pass": DEFAULT_ANCHOR_PASS,
        "enable_recursive_compose_dce": False,
        "enable_intra_lg_safe_cse_bypass": False,
        "enable_l1m_disjoint_cluster_interleave": False,
        "allow_mod_prefixes": [],
        "max_lg_l1m_bytes": geom["max_lg_l1m_bytes"],
        "verify_local_post_sched": True,
        "forbid_global_lge_erase": True,
        "forbid_l1m_offset_reloc": True,
        "forbid_spec_only_l2m": True,
    }


def has_active_pfir_pass(spec: Optional[Mapping[str, Any]]) -> bool:
    if not spec:
        return False
    return any(
        bool(spec.get(k))
        for k in (
            "enable_recursive_compose_dce",
            "enable_intra_lg_safe_cse_bypass",
            "enable_l1m_disjoint_cluster_interleave",
        )
    )


def validate_pfir_spec(raw_spec: Any, *, chip_or_march: str = "j6p") -> Dict[str, Any]:
    """Validate and normalize `pfir_spec.json` (immutable return; Fail-Closed on guards)."""
    if not isinstance(raw_spec, Mapping):
        raise PfirGuardError("pfir_spec must be a JSON object")

    unknown = sorted(set(raw_spec.keys()) - ALLOWED_PFIR_SPEC_KEYS)
    if unknown:
        raise PfirGuardError(
            f"Unknown keys in pfir_spec (forbid hardcoded op_idx/hacks): {unknown}",
            guard_id=GUARD_NO_HARDCODED_OP_IDX,
        )

    if (
        raw_spec.get("forbid_global_lge_erase") is False
        or raw_spec.get("allow_global_lge_erase") is True
        or raw_spec.get("erase_global_layer_group_end") is True
    ):
        raise PfirGuardError(
            "GUARD-NO-GLOBAL-LGE-ERASE: erasing global hbdk.layer_group_end / layer_id chains "
            "triggers +239.8 us LIFO DDR read-port contention and is strictly forbidden.",
            guard_id=GUARD_NO_GLOBAL_LGE_ERASE,
        )
    if (
        raw_spec.get("forbid_l1m_offset_reloc") is False
        or raw_spec.get("allow_blind_l1m_reloc") is True
        or raw_spec.get("relocate_allocated_l1m_offsets") is True
    ):
        raise PfirGuardError(
            "GUARD-NO-BLIND-L1M-RELOC: bulk rewriting L1M allocated_info offsets triggers "
            "+5100.7 us B30 bank misalignment and is strictly forbidden.",
            guard_id=GUARD_NO_BLIND_L1M_RELOC,
        )
    if raw_spec.get("forbid_spec_only_l2m") is False or raw_spec.get("alloc_l2m_only_for_specified") is True:
        raise PfirGuardError(
            "GUARD-NO-SPEC-ONLY-L2M: alloc_l2m_only_for_specified disables native hbdk-promote-l2m "
            "multi-producer subtree promotion and is strictly forbidden.",
            guard_id=GUARD_NO_SPEC_ONLY_L2M,
        )

    geom = get_l1m_geometry(chip_or_march)
    max_l1m = int(raw_spec.get("max_lg_l1m_bytes", geom["max_lg_l1m_bytes"]))
    if max_l1m <= 0 or max_l1m > geom["l1m_bytes"]:
        raise PfirGuardError(
            f"max_lg_l1m_bytes={max_l1m} out of physical B30 L1M bounds (0, {geom['l1m_bytes']}] for {chip_or_march}"
        )

    prefixes_raw = raw_spec.get("allow_mod_prefixes") or []
    if not isinstance(prefixes_raw, (list, tuple)):
        raise PfirGuardError("allow_mod_prefixes must be a list of module prefix strings")
    prefixes = [str(p).strip() for p in prefixes_raw if str(p).strip()]
    for p in prefixes:
        if p.isdigit() or p.startswith("op="):
            raise PfirGuardError(f"Hardcoded op_idx selector '{p}' is forbidden in allow_mod_prefixes")

    base = default_pfir_spec(chip_or_march)
    return {
        **base,
        "schema_version": str(raw_spec.get("schema_version") or PFIR_SPEC_SCHEMA),
        "anchor_pass": str(raw_spec.get("anchor_pass") or DEFAULT_ANCHOR_PASS),
        "enable_recursive_compose_dce": bool(raw_spec.get("enable_recursive_compose_dce", False)),
        "enable_intra_lg_safe_cse_bypass": bool(raw_spec.get("enable_intra_lg_safe_cse_bypass", False)),
        "enable_l1m_disjoint_cluster_interleave": bool(
            raw_spec.get("enable_l1m_disjoint_cluster_interleave", False)
        ),
        "allow_mod_prefixes": prefixes,
        "max_lg_l1m_bytes": max_l1m,
        "verify_local_post_sched": bool(raw_spec.get("verify_local_post_sched", True)),
    }


def allocated_info_block_ranges(ai: Sequence[int], *, chip_or_march: str = "j6p") -> List[Tuple[int, int]]:
    """Convert 7-tuple B30 `allocated_info` into physical 128B block intervals `[start, end)`."""
    if len(ai) != 7:
        return []
    s = int(ai[0])
    us, uo, ubs = int(ai[4]), int(ai[5]), int(ai[6])
    if ubs <= 0 or s <= 0 or s > L1M_SLICE_PER_BANK:
        return []
    block_per_bank = L1M_SLICE_PER_BANK // s
    if block_per_bank <= 0:
        return []
    geom = get_l1m_geometry(chip_or_march)
    slice_height = geom["slice_height"]
    total_blocks = geom["total_blocks"]
    start = (
        (us // L1M_SLICE_PER_BANK) * block_per_bank * slice_height
        + uo * block_per_bank
        + (us % L1M_SLICE_PER_BANK) // s
    )
    end = start + ubs
    if end <= total_blocks:
        return [(start, end)]
    if ubs >= total_blocks:
        return [(0, total_blocks)]
    return [(start, total_blocks), (0, end - total_blocks)]


def merge_block_ranges(ranges: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    ordered = sorted((int(s), int(e)) for s, e in ranges if int(e) > int(s))
    if not ordered:
        return []
    merged: List[Tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def block_ranges_overlap(
    a: Sequence[Tuple[int, int]],
    b: Sequence[Tuple[int, int]],
) -> bool:
    for s1, e1 in a:
        for s2, e2 in b:
            if max(s1, s2) < min(e1, e2):
                return True
    return False


def compute_peak_l1m_bytes_for_lifetimes(
    lifetimes: Sequence[Tuple[int, int, Sequence[Tuple[int, int]]]],
) -> int:
    """Compute exact peak physical L1M footprint (bytes) across `(def_step, last_use_step, blocks)`."""
    if not lifetimes:
        return 0
    step_points: Set[int] = set()
    for def_s, end_s, blks in lifetimes:
        if blks and end_s >= def_s:
            step_points.add(int(def_s))
            step_points.add(int(end_s))
    peak_blocks = 0
    for step in sorted(step_points):
        active: List[Tuple[int, int]] = []
        for def_s, end_s, blks in lifetimes:
            if def_s <= step <= end_s:
                active.extend(blks)
        used = sum(e - s for s, e in merge_block_ranges(active))
        if used > peak_blocks:
            peak_blocks = used
    return peak_blocks * L1M_BLOCK_BYTES


def _prod(vals: Sequence[int]) -> int:
    acc = 1
    for v in vals:
        acc *= int(v)
    return acc


def bbox_of_leaf_ids(
    leaf_ids: Sequence[int],
    leaf_boxes: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    rank: int,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    offs = tuple(min(leaf_boxes[i][0][a] for i in leaf_ids) for a in range(rank))
    ends = tuple(max(leaf_boxes[i][0][a] + leaf_boxes[i][1][a] for i in leaf_ids) for a in range(rank))
    sizes = tuple(ends[a] - offs[a] for a in range(rank))
    return offs, sizes


def plan_guillotine_compose_tree(
    leaf_ids: Sequence[int],
    leaf_boxes: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    block_shape: Sequence[int],
    rank: int,
) -> Optional[Dict[str, Any]]:
    """Build an exact axis-aligned Guillotine `hbdk.compose` plan tiling `leaf_ids`."""
    memo: Dict[Tuple[int, ...], Optional[Dict[str, Any]]] = {}

    def _solve(lids: Sequence[int]) -> Optional[Dict[str, Any]]:
        key = tuple(sorted(lids))
        if key in memo:
            return memo[key]
        if len(lids) == 1:
            only = lids[0]
            res = {"leaf": only, "box": leaf_boxes[only]}
            memo[key] = res
            return res

        b_off, b_size = bbox_of_leaf_ids(lids, leaf_boxes, rank)
        best: Optional[Dict[str, Any]] = None
        for axis in range(rank):
            buckets: Dict[Tuple[int, int], List[int]] = {}
            for lid in lids:
                lo = leaf_boxes[lid][0][axis]
                hi = lo + leaf_boxes[lid][1][axis]
                buckets.setdefault((lo, hi), []).append(lid)
            if len(buckets) <= 1:
                continue
            cur = b_off[axis]
            ordered: List[List[int]] = []
            contiguous = True
            for lo, hi in sorted(buckets.keys()):
                if lo != cur:
                    contiguous = False
                    break
                ordered.append(buckets[(lo, hi)])
                cur = hi
            if not contiguous or cur != b_off[axis] + b_size[axis]:
                continue
            if not _groups_match_orthogonal_axes(ordered, leaf_boxes, b_off, b_size, axis, rank):
                continue
            children: List[Dict[str, Any]] = []
            valid_children = True
            for grp in ordered:
                sub = _solve(grp)
                if sub is None:
                    valid_children = False
                    break
                children.append(sub)
            if not valid_children:
                continue
            cand = {
                "axis": axis,
                "children": children,
                "box": (b_off, b_size),
                "n_groups": len(ordered),
                "block_extent": int(block_shape[axis]),
            }
            if best is None or _plan_rank_key(cand) < _plan_rank_key(best):
                best = cand
        memo[key] = best
        return best

    return _solve(list(leaf_ids))


def _groups_match_orthogonal_axes(
    ordered_groups: Sequence[Sequence[int]],
    leaf_boxes: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    b_off: Tuple[int, ...],
    b_size: Tuple[int, ...],
    split_axis: int,
    rank: int,
) -> bool:
    for grp in ordered_groups:
        g_off, g_size = bbox_of_leaf_ids(grp, leaf_boxes, rank)
        for ax in range(rank):
            if ax != split_axis and (g_off[ax] != b_off[ax] or g_size[ax] != b_size[ax]):
                return False
    return True


def _plan_rank_key(plan: Mapping[str, Any]) -> Tuple[int, int, int]:
    return (int(plan["n_groups"]), -int(plan["block_extent"]), int(plan["axis"]))


def project_rois_to_leaf_subtrees(
    *,
    root_shape: Sequence[int],
    leaf_boxes: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    accessor_rois: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    block_shape: Sequence[int],
) -> Optional[Dict[str, Any]]:
    """Project N-D load ROIs onto `leaf_boxes`, pruning dead leaves & grouping co-read subtrees."""
    rank = len(root_shape)
    if not leaf_boxes or not accessor_rois or rank == 0:
        return None
    if sum(_prod(sz) for _, sz in leaf_boxes) != _prod(root_shape):
        return None

    parent = list(range(len(leaf_boxes)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    acc_needed: List[List[int]] = []
    needed_all: Set[int] = set()
    for roi_off, roi_sz in accessor_rois:
        hit_leaves: List[int] = []
        inter_vol = 0
        for lid, (l_off, l_sz) in enumerate(leaf_boxes):
            spans = [
                min(roi_off[a] + roi_sz[a], l_off[a] + l_sz[a]) - max(roi_off[a], l_off[a])
                for a in range(rank)
            ]
            if all(sp > 0 for sp in spans):
                hit_leaves.append(lid)
                inter_vol += _prod(spans)
        if not hit_leaves or inter_vol != _prod(roi_sz):
            return None
        acc_needed.append(hit_leaves)
        needed_all.update(hit_leaves)
        for other in hit_leaves[1:]:
            _union(hit_leaves[0], other)

    grouped_lids: Dict[int, List[int]] = {}
    for lid in sorted(needed_all):
        grouped_lids.setdefault(_find(lid), []).append(lid)

    groups_out: List[Dict[str, Any]] = []
    acc_assignments: List[Dict[str, Any]] = [{} for _ in accessor_rois]
    for rep in sorted(grouped_lids.keys(), key=lambda r: min(grouped_lids[r])):
        lids = sorted(grouped_lids[rep])
        b_off, b_size = bbox_of_leaf_ids(lids, leaf_boxes, rank)
        if sum(_prod(leaf_boxes[i][1]) for i in lids) != _prod(b_size):
            return None
        plan = plan_guillotine_compose_tree(lids, leaf_boxes, block_shape, rank)
        if plan is None:
            return None
        gid = len(groups_out)
        groups_out.append({
            "group_id": gid,
            "leaf_ids": lids,
            "box_off": b_off,
            "box_size": b_size,
            "plan": plan,
        })
        for acc_idx, need in enumerate(acc_needed):
            if _find(need[0]) != rep:
                continue
            r_off, _ = accessor_rois[acc_idx]
            rel_off = tuple(r_off[a] - b_off[a] for a in range(rank))
            if any(rel_off[a] < 0 or rel_off[a] % int(block_shape[a]) != 0 for a in range(rank)):
                return None
            acc_assignments[acc_idx] = {"group_id": gid, "new_offsets": rel_off}

    dead_leaves = sorted(set(range(len(leaf_boxes))) - needed_all)
    return {
        "groups": groups_out,
        "accessor_plans": acc_assignments,
        "dead_leaf_ids": dead_leaves,
    }
