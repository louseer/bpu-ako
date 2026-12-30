#!/usr/bin/env python3
"""
topology_fingerprint.py — 6-Layer MLIR Topology & Quant-Schema Fingerprint +
Compact Structural Signature Extractor for Pre-Convert QAT HBIR (`.bc`) models.

Designed as a zero-external-dependency pure-Python stdlib module (with lazy
`hbdk4.compiler` import) so it can be frozen directly into exported zero-agent
recipe packages (`assets/_shared_runtime/topology_fingerprint.py`) and sealed
by `RUNTIME_MANIFEST.sha256`.

6-Layer Topology & Quant-Schema Invariants (Gate G3.5):
  Layer 1 — IO Contract: input/output names, shapes, dtypes (function version
            symbol name is intentionally ignored so v2 vs v4 retrains match).
  Layer 2 — Op Sequence: total op count & ordered `op.name` sequence.
  Layer 3 — SSA DAG Wiring: exact operand producer mapping (`arg:i` or
            `op:j:res_k`) for every operation including `func.return`.
  Layer 4 — Tensor Shapes/Dtypes & Module Paths: per-op result types and
            `#hbdk.track` / `Mod` location paths.
  Layer 5 — Structural Op Attributes: all attributes on non-`hbir.constant`,
            non-`qnt.*` ops; raw tensor weights on `hbir.constant` (`data`/
            `values`/`value`) are excluded while constant result shape/dtype
            remains locked in Layer 4.
  Layer 6 — Quantization Schema vs Calibration Separation: hashes `qnt.*`
            schema attributes (`bits`, `axis`, `dtype`, `narrowRange`,
            `illegal`, `blockSize`, etc.) plus calibration array lengths
            (catching per-tensor <-> per-channel drift), while EXCLUDING
            calibrated float values (`min`, `max`, `scales`, `zeros`).

Result:
  - Same-topology weights-only retrain (even with updated QAT calibration
    `min`/`max`/`scales`/`zeros` and new function symbol name) -> EXACT MATCH.
  - Any added/removed/reordered op, shape/dtype change, DAG rewiring, conv
    stride/padding/channel edit, or quantization bitwidth/axis/schema drift ->
    FAIL-FAST with structured per-layer diff diagnostics.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

FINGERPRINT_SCHEMA_VERSION = "bpu-ako-topology-fingerprint/v1"
SIGNATURE_SCHEMA_VERSION = "bpu-ako-bc-signature/v1"

CONSTANT_VALUE_ATTR_KEYS = frozenset({"data", "values", "value"})
QNT_CALIBRATION_ATTR_KEYS = frozenset({
    "min",
    "max",
    "scales",
    "scale",
    "zeros",
    "zero_point",
    "zero_points",
})

_MOD_RE = re.compile(r'"Mod"\s*:\s*"([^"]+)"')
_LAYER_NAME_RE = re.compile(r'layerName\s*=\s*"([^"]+)"')
_TENSOR_RE = re.compile(r"tensor<([^>]+)>")
_NUMERIC_SEG_RE = re.compile(r"^\d+$")
_BRACKET_IDX_RE = re.compile(r"\[\d+\]")
_MOCK_IR_PREFIX = b'{"__ako_mock_bc_ir__"'


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def normalize_mod_prefix(mod: str) -> str:
    """Normalize numeric ModuleList/layer indices in module paths to `*`.

    Examples:
      `decoder.layers.0.self_attn.q_proj` -> `decoder.layers.*.self_attn.q_proj`
      `neck.fpn_convs.3.conv`             -> `neck.fpn_convs.*.conv`
      `backbone.stage2.blocks[1].conv1`   -> `backbone.stage2.blocks[*].conv1`
    """
    if not mod:
        return ""
    cleaned = _BRACKET_IDX_RE.sub("[*]", mod.strip())
    parts = cleaned.split(".")
    norm_parts = ["*" if _NUMERIC_SEG_RE.match(p) else p for p in parts]
    return ".".join(norm_parts)


def parse_tensor_rank_and_dtype(type_str: str) -> Tuple[int, str]:
    """Extract tensor rank and element dtype from an MLIR tensor type string."""
    s = str(type_str or "").strip()
    m = _TENSOR_RE.search(s)
    if not m:
        return (0, s or "unknown")
    inner = m.group(1)
    # Strip trailing encoding/layout metadata after comma if present
    inner = inner.split(",")[0].strip()
    dims = [d.strip() for d in inner.split("x") if d.strip()]
    if not dims:
        return (0, "unknown")
    dtype = dims[-1]
    rank = max(0, len(dims) - 1)
    return (rank, dtype)


def _extract_mod_from_mlir_op(op: Any) -> str:
    """Extract `#hbdk.track` Mod path from either raw MLIR `ir.Operation` or overlay op."""
    loc = getattr(op, "location", None)
    if loc is not None:
        loc_s = str(loc)
        m = _MOD_RE.search(loc_s)
        if m:
            return m.group(1)
        m2 = _LAYER_NAME_RE.search(loc_s)
        if m2:
            return m2.group(1)
    track = getattr(op, "track_attr", None)
    if track is not None:
        if isinstance(track, dict):
            mod = track.get("Mod") or track.get("layerName") or ""
            if mod:
                return str(mod)
        else:
            ts = str(track)
            m = _MOD_RE.search(ts)
            if m:
                return m.group(1)
            m2 = _LAYER_NAME_RE.search(ts)
            if m2:
                return m2.group(1)
    return ""


def _qnt_attr_length_hint(attr_obj: Any, attr_str: str) -> Any:
    """Return structural cardinality of a calibration attribute without exposing its float values."""
    if isinstance(attr_obj, (list, tuple)):
        return len(attr_obj)
    try:
        # MLIR ArrayAttr / DenseElementsAttr supports len()
        if hasattr(attr_obj, "__len__") and not isinstance(attr_obj, (str, bytes)):
            return len(attr_obj)
    except Exception:
        pass
    s = attr_str.strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return 0
        return inner.count(",") + 1
    if "dense<" in s and "tensor<" in s:
        m = _TENSOR_RE.search(s)
        return f"dense_tensor<{m.group(1)}>" if m else "dense"
    return "scalar"


def _extract_qnt_bits(qnt_schema_attrs: Dict[str, Any]) -> Optional[str]:
    """Parse integer bitwidth string (e.g. '8', '16') from qnt.* schema attributes."""
    for key in ("bits", "bit_width", "bitWidth"):
        if key in qnt_schema_attrs:
            raw = str(qnt_schema_attrs[key])
            m = re.search(r"(\d+)", raw)
            if m:
                return m.group(1)
    dtype_raw = str(qnt_schema_attrs.get("dtype") or "")
    m = re.search(r"(?:si|ui|i|int|uint|f)(\d+)", dtype_raw)
    if m:
        return m.group(1)
    return None


def _collect_norm_prefixes(mod_counts: Dict[str, int], top_k: int = 64) -> List[str]:
    """Build a compact set of normalized hierarchical module prefixes (depth 2..4).

    Extends depth to 4 whenever a `*` wildcard appears at segment 2 or 3 (e.g.
    `backbone.stage2.layers.*.conv1` -> includes `backbone.stage2.layers.*`) and
    also records the full normalized path (up to depth 5) so sibling-module
    similarity distinguishes e.g. `backbone.stage2.layers.*.conv1` vs `...attn`.
    """
    prefix_weights: Dict[str, int] = collections.Counter()
    for mod, cnt in mod_counts.items():
        if not mod:
            continue
        norm = normalize_mod_prefix(mod)
        parts = norm.split(".")
        if len(parts) == 1:
            prefix_weights[parts[0]] += cnt
            continue
        has_wild = "*" in parts[:4]
        max_d = min(len(parts), 5 if has_wild else 3)
        for d in range(2, max_d + 1):
            pref = ".".join(parts[:d])
            prefix_weights[pref] += cnt
    ranked = sorted(prefix_weights.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:top_k]]


def _is_conv1x1_attr(op_name: str, attrs: Dict[str, str], operand_types: Sequence[str]) -> bool:
    if op_name not in ("hbir.conv", "hbir.conv2d"):
        return False
    # Check weight operand shape if available (typically operand 1)
    if len(operand_types) >= 2:
        w_str = str(operand_types[1])
        m = _TENSOR_RE.search(w_str)
        if m:
            dims = [d.strip() for d in m.group(1).split(",")[0].split("x")]
            # 4D conv weight in HBIR is [OC, KH, KW, IC] or [OC, IC, KH, KW]
            if len(dims) == 5:
                if (dims[1] == "1" and dims[2] == "1") or (dims[2] == "1" and dims[3] == "1"):
                    return True
    ks = str(attrs.get("kernel_size") or attrs.get("kernelSize") or "")
    if "[1, 1]" in ks or "[1,1]" in ks:
        return True
    return False


def build_fingerprint_and_signature_from_ops(
    inputs: Sequence[Tuple[str, str]],
    outputs: Sequence[Tuple[str, str]],
    ops_ir: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Pure-Python deterministic builder for 6-layer topology fingerprint + compact KB signature.

    Each entry in `ops_ir` is a dict:
      {
        "name": str,                     # e.g. "hbir.conv2d", "qnt.const_fake_quant"
        "operands": List[str],           # canonical producer refs ("arg:0", "op:3:0", ...)
        "result_types": List[str],       # MLIR type strings
        "mod": str,                      # `#hbdk.track` Mod path (may be "")
        "attrs": Dict[str, str],         # canonical attribute string map (excluding constant raw data)
        "qnt_calib_lens": Dict[str, Any] # optional calibration attr length hints for `qnt.*`
      }

    Returns `(fingerprint, compact_signature, sorted_raw_mod_paths)`.
    """
    io_in = [[str(n), str(t)] for n, t in inputs]
    io_out = [[str(n), str(t)] for n, t in outputs]
    io_digest = _sha256_canonical({"inputs": io_in, "outputs": io_out})

    op_seq: List[str] = []
    dag_edges: List[List[str]] = []
    tensor_mods: List[Tuple[List[str], str]] = []
    op_attrs_stream: List[Tuple[int, str, List[Tuple[str, str]]]] = []
    qnt_schema_stream: List[Tuple[int, str, List[Tuple[str, Any]]]] = []

    qnt_op_count = 0
    constant_op_count = 0
    mod_counts: Dict[str, int] = collections.Counter()
    non_const_op_seq: List[str] = []
    qnt_bits_hist: Dict[str, int] = collections.Counter()

    # Track consumer counts for lightweight equiv/HPC signals
    producer_consumers: Dict[str, int] = collections.Counter()
    op_result_types_by_idx: List[List[str]] = []
    op_names_by_idx: List[str] = []

    conv1x1_cnt = 0
    conv_any_cnt = 0
    linear_cnt = 0
    sdpa_cnt = 0
    warp_cnt = 0
    norm_cnt = 0
    resize2d_cnt = 0
    rsqrt_cnt = 0
    dup_fq_adjacent = 0

    for idx, rec in enumerate(ops_ir):
        name = str(rec.get("name") or "")
        operands = [str(o) for o in (rec.get("operands") or [])]
        res_types = [str(t) for t in (rec.get("result_types") or [])]
        mod = str(rec.get("mod") or "")
        raw_attrs = rec.get("attrs") or {}
        calib_lens = rec.get("qnt_calib_lens") or {}

        op_seq.append(name)
        dag_edges.append(operands)
        tensor_mods.append((res_types, mod))
        op_result_types_by_idx.append(res_types)
        op_names_by_idx.append(name)

        if mod:
            mod_counts[mod] += 1

        for ref in operands:
            producer_consumers[ref] += 1

        if name == "hbir.constant":
            constant_op_count += 1
            filtered = sorted(
                (str(k), str(v))
                for k, v in raw_attrs.items()
                if str(k) not in CONSTANT_VALUE_ATTR_KEYS
            )
            if filtered:
                op_attrs_stream.append((idx, name, filtered))
        elif name.startswith("qnt."):
            qnt_op_count += 1
            non_const_op_seq.append(name)
            schema_items: Dict[str, Any] = {}
            for k, v in raw_attrs.items():
                ks = str(k)
                if ks in QNT_CALIBRATION_ATTR_KEYS:
                    if ks not in calib_lens:
                        schema_items[f"__calib_len__:{ks}"] = _qnt_attr_length_hint(v, str(v))
                else:
                    schema_items[ks] = str(v)
            for ck, clen in calib_lens.items():
                schema_items[f"__calib_len__:{ck}"] = clen
            qnt_schema_stream.append((idx, name, sorted(schema_items.items())))
            bits_s = _extract_qnt_bits(schema_items)
            if bits_s:
                qnt_bits_hist[bits_s] += 1
            # Detect adjacent qnt.const_fake_quant -> qnt.const_fake_quant
            if name == "qnt.const_fake_quant" and operands:
                first_op = operands[0]
                if first_op.startswith("op:"):
                    parts = first_op.split(":")
                    if len(parts) >= 2 and parts[1].isdigit():
                        p_idx = int(parts[1])
                        if 0 <= p_idx < len(op_names_by_idx) and op_names_by_idx[p_idx] == "qnt.const_fake_quant":
                            dup_fq_adjacent += 1
        else:
            non_const_op_seq.append(name)
            filtered = sorted((str(k), str(v)) for k, v in raw_attrs.items())
            op_attrs_stream.append((idx, name, filtered))

            # Collect operand types for lightweight structural signals
            operand_types: List[str] = []
            for ref in operands:
                if ref.startswith("op:"):
                    parts = ref.split(":")
                    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                        p_i, r_i = int(parts[1]), int(parts[2])
                        if 0 <= p_i < len(op_result_types_by_idx) and 0 <= r_i < len(op_result_types_by_idx[p_i]):
                            operand_types.append(op_result_types_by_idx[p_i][r_i])
                            continue
                operand_types.append("")

            if "conv" in name:
                conv_any_cnt += 1
            if "sdpa" in name or "attention" in name:
                sdpa_cnt += 1
            if "warp" in name or "grid_sample" in name or name == "hbir.resize2d":
                warp_cnt += 1
            if "norm" in name or name == "hbir.rsqrt":
                norm_cnt += 1

            if _is_conv1x1_attr(name, {str(k): str(v) for k, v in raw_attrs.items()}, operand_types):
                conv1x1_cnt += 1
            elif name in ("hbir.linear", "hbir.matmul", "hbir.batch_matmul"):
                linear_cnt += 1
            elif name == "hbir.resize2d":
                resize2d_cnt += 1
            elif name == "hbir.rsqrt":
                rsqrt_cnt += 1

    # Count 4D fanout producers (multi-consumer 4D tensors relevant to shared_nhwc_producers)
    shared_4d_fanout = 0
    for ref, cnt in producer_consumers.items():
        if cnt < 2 or not ref.startswith("op:"):
            continue
        parts = ref.split(":")
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            p_i, r_i = int(parts[1]), int(parts[2])
            if 0 <= p_i < len(op_result_types_by_idx) and 0 <= r_i < len(op_result_types_by_idx[p_i]):
                rank, _ = parse_tensor_rank_and_dtype(op_result_types_by_idx[p_i][r_i])
                if rank == 4:
                    shared_4d_fanout += 1

    op_seq_digest = _sha256_canonical({"op_count": len(op_seq), "ops": op_seq})
    dag_edges_digest = _sha256_canonical(dag_edges)
    tensor_mod_digest = _sha256_canonical(tensor_mods)
    op_attrs_digest = _sha256_canonical(op_attrs_stream)
    qnt_schema_digest = _sha256_canonical(qnt_schema_stream)

    topology_sha256 = _sha256_canonical({
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "op_count": len(op_seq),
        "io_digest": io_digest,
        "op_seq_digest": op_seq_digest,
        "dag_edges_digest": dag_edges_digest,
        "tensor_mod_digest": tensor_mod_digest,
        "op_attrs_digest": op_attrs_digest,
        "qnt_schema_digest": qnt_schema_digest,
    })

    fingerprint: Dict[str, Any] = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "topology_sha256": topology_sha256,
        "op_count": len(op_seq),
        "io_digest": io_digest,
        "op_seq_digest": op_seq_digest,
        "dag_edges_digest": dag_edges_digest,
        "tensor_mod_digest": tensor_mod_digest,
        "op_attrs_digest": op_attrs_digest,
        "qnt_schema_digest": qnt_schema_digest,
        "qnt_op_count": qnt_op_count,
        "constant_op_count": constant_op_count,
        "unique_mod_count": len(mod_counts),
        "io_summary": {
            "input_count": len(io_in),
            "output_count": len(io_out),
            "inputs": io_in,
            "outputs": io_out,
        },
    }

    # Build compact KB signature (~1-2 KB)
    gram_counts: Dict[str, int] = collections.Counter()
    for i in range(len(non_const_op_seq) - 2):
        g = f"{non_const_op_seq[i]}>{non_const_op_seq[i + 1]}>{non_const_op_seq[i + 2]}"
        gram_counts[g] += 1
    top_3grams = dict(sorted(gram_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:64])

    denom_ops = float(max(len(non_const_op_seq), 1))
    i16_qnt_cnt = sum(v for k, v in qnt_bits_hist.items() if "16" in str(k))
    bottleneck_profile = {
        "conv_ratio": round(conv_any_cnt / denom_ops, 4),
        "matmul_sdpa_ratio": round((linear_cnt + sdpa_cnt) / denom_ops, 4),
        "warp_ratio": round(warp_cnt / denom_ops, 4),
        "i16_quant_ratio": round(i16_qnt_cnt / float(max(qnt_op_count, 1)), 4),
        "norm_ratio": round(norm_cnt / denom_ops, 4),
    }

    in_ranks_dtypes = [parse_tensor_rank_and_dtype(t) for _, t in io_in]
    out_ranks_dtypes = [parse_tensor_rank_and_dtype(t) for _, t in io_out]
    compact_signature: Dict[str, Any] = {
        "schema_version": SIGNATURE_SCHEMA_VERSION,
        "topology_sha256": topology_sha256,
        "op_count": len(op_seq),
        "io_signature": {
            "input_count": len(io_in),
            "output_count": len(io_out),
            "input_ranks": [r for r, _ in in_ranks_dtypes],
            "output_ranks": [r for r, _ in out_ranks_dtypes],
            "input_dtypes": [d for _, d in in_ranks_dtypes],
            "output_dtypes": [d for _, d in out_ranks_dtypes],
        },
        "norm_mod_prefixes": _collect_norm_prefixes(mod_counts, top_k=64),
        "op_3gram_top": top_3grams,
        "qnt_bits_hist": dict(sorted(qnt_bits_hist.items())),
        "bottleneck_profile": bottleneck_profile,
        "equiv_signals": {
            "conv1x1_count": conv1x1_cnt,
            "linear_count": linear_cnt,
            "resize2d_count": resize2d_cnt,
            "rsqrt_count": rsqrt_cnt,
            "dup_fq_adjacent": dup_fq_adjacent,
            "shared_4d_fanout": shared_4d_fanout,
        },
    }

    raw_mods = sorted(mod_counts.keys())
    return fingerprint, compact_signature, raw_mods


def _try_load_mock_ir_file(bc_path: str) -> Optional[Dict[str, Any]]:
    """Detect offline test-only mock BC IR JSON (`{\"__ako_mock_bc_ir__\": true, ...}`).

    Real MLIR bytecode `.bc` files begin with `ML\\xefR`, never `{`, so there is
    zero collision with production `.bc` binaries.
    """
    try:
        with open(bc_path, "rb") as fh:
            head = fh.read(len(_MOCK_IR_PREFIX))
        if not head.startswith(_MOCK_IR_PREFIX):
            return None
        with open(bc_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        if isinstance(doc, dict) and doc.get("__ako_mock_bc_ir__") is True:
            return doc
    except Exception:
        return None
    return None


def extract_bc_profile(bc_path: str) -> Dict[str, Any]:
    """Single-pass extraction returning `{fingerprint, signature, raw_mods}` for a pre-convert `.bc`."""
    if not os.path.isfile(bc_path):
        raise FileNotFoundError(f"BC file not found: {bc_path}")

    mock_doc = _try_load_mock_ir_file(bc_path)
    if mock_doc is not None:
        inputs = [(str(x[0]), str(x[1])) for x in (mock_doc.get("inputs") or [])]
        outputs = [(str(x[0]), str(x[1])) for x in (mock_doc.get("outputs") or [])]
        mock_ops: List[Dict[str, Any]] = list(mock_doc.get("ops") or [])
        fp, sig, raw_mods = build_fingerprint_and_signature_from_ops(inputs, outputs, mock_ops)
        return {"fingerprint": fp, "signature": sig, "raw_mods": raw_mods}

    try:
        from hbdk4.compiler import load as hbdk_load  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "hbdk4.compiler is required to extract MLIR topology fingerprint from real .bc files"
        ) from exc

    mod = hbdk_load(bc_path)
    if not mod.functions:
        raise ValueError(f"No functions found in BC module: {bc_path}")
    fn = mod.functions[0]
    blk = fn.op.regions[0].blocks[0]
    blk_args = list(blk.arguments)
    blk_ops = list(blk.operations)

    # Layer 1: IO contract (function symbol version name intentionally omitted)
    try:
        inputs = [(str(x.name), str(x.type)) for x in fn.flatten_inputs]
    except Exception:
        inputs = [(f"arg{i}", str(a.type)) for i, a in enumerate(blk_args)]
    try:
        outputs = [(str(x.name), str(x.type)) for x in fn.flatten_outputs]
    except Exception:
        outputs = []
        if blk_ops and str(blk_ops[-1].name) == "func.return":
            outputs = [(f"ret{i}", str(v.type)) for i, v in enumerate(blk_ops[-1].operands)]

    # Build SSA Value -> canonical producer reference map across ALL functions & nested regions
    val_to_ref: Dict[Any, str] = {}
    all_ops: List[Any] = []

    def _collect_region_ops(op_or_fn: Any, scope_tag: str) -> None:
        regions = getattr(op_or_fn, "regions", None) or ()
        for r_idx, reg in enumerate(regions):
            for b_idx, b in enumerate(getattr(reg, "blocks", ()) or ()):
                for arg_idx, arg in enumerate(getattr(b, "arguments", ()) or ()):
                    if arg not in val_to_ref:
                        val_to_ref[arg] = f"arg:{scope_tag}:{r_idx}:{b_idx}:{arg_idx}" if scope_tag != "f0:root" else f"arg:{arg_idx}"
                for sub_op in (getattr(b, "operations", ()) or ()):
                    all_ops.append(sub_op)
                    if getattr(sub_op, "regions", None):
                        _collect_region_ops(sub_op, f"{scope_tag}:op{len(all_ops)-1}")

    for fn_idx, cur_fn in enumerate(mod.functions):
        _collect_region_ops(cur_fn.op, "f0:root" if fn_idx == 0 else f"f{fn_idx}:root")

    ops_ir: List[Dict[str, Any]] = []
    for op_idx, op in enumerate(all_ops):
        op_name = str(op.name)
        operand_refs: List[str] = []
        for operand in op.operands:
            ref = val_to_ref.get(operand)
            if ref is None:
                ref = f"ext:{operand.type}"
            operand_refs.append(ref)

        res_types: List[str] = []
        for res_idx, res in enumerate(op.results):
            val_to_ref[res] = f"op:{op_idx}:{res_idx}"
            res_types.append(str(res.type))

        mod_path = _extract_mod_from_mlir_op(op)
        attrs: Dict[str, str] = {}
        qnt_calib_lens: Dict[str, Any] = {}
        for na in op.attributes:
            k = str(na.name)
            if op_name == "hbir.constant" and k in CONSTANT_VALUE_ATTR_KEYS:
                continue
            if op_name.startswith("qnt.") and k in QNT_CALIBRATION_ATTR_KEYS:
                qnt_calib_lens[k] = _qnt_attr_length_hint(na.attr, str(na.attr))
                continue
            attrs[k] = str(na.attr)

        ops_ir.append({
            "name": op_name,
            "operands": operand_refs,
            "result_types": res_types,
            "mod": mod_path,
            "attrs": attrs,
            "qnt_calib_lens": qnt_calib_lens,
        })

    fp, sig, raw_mods = build_fingerprint_and_signature_from_ops(inputs, outputs, ops_ir)
    return {"fingerprint": fp, "signature": sig, "raw_mods": raw_mods}


def extract_bc_topology_and_signature(bc_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Convenience wrapper returning `(topology_fingerprint, compact_signature)`."""
    prof = extract_bc_profile(bc_path)
    return prof["fingerprint"], prof["signature"]


def compare_topology_fingerprints(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Compare two 6-layer topology fingerprints and return `(is_match, structured_diffs)`."""
    if not expected or not actual:
        return False, ["missing topology_fingerprint (expected or actual is empty)"]

    exp_sha = expected.get("topology_sha256")
    act_sha = actual.get("topology_sha256")
    if exp_sha and act_sha and exp_sha == act_sha:
        return True, []

    diffs: List[str] = []
    if expected.get("io_digest") != actual.get("io_digest"):
        exp_io = expected.get("io_summary") or {}
        act_io = actual.get("io_summary") or {}
        diffs.append(
            f"Layer 1 [io_contract] drifted: "
            f"inputs {exp_io.get('input_count')}->{act_io.get('input_count')}, "
            f"outputs {exp_io.get('output_count')}->{act_io.get('output_count')}"
        )
    if expected.get("op_seq_digest") != actual.get("op_seq_digest"):
        diffs.append(
            f"Layer 2 [op_sequence] drifted: "
            f"op_count {expected.get('op_count')}->{actual.get('op_count')}"
        )
    if expected.get("dag_edges_digest") != actual.get("dag_edges_digest"):
        diffs.append("Layer 3 [ssa_dag_edges] drifted: operand producer wiring changed")
    if expected.get("tensor_mod_digest") != actual.get("tensor_mod_digest"):
        diffs.append(
            f"Layer 4 [tensor_shape_dtype_or_mod] drifted: "
            f"unique_mod_count {expected.get('unique_mod_count')}->{actual.get('unique_mod_count')}"
        )
    if expected.get("op_attrs_digest") != actual.get("op_attrs_digest"):
        diffs.append("Layer 5 [op_attributes] drifted: non-constant structural op attributes changed")
    if expected.get("qnt_schema_digest") != actual.get("qnt_schema_digest"):
        diffs.append(
            f"Layer 6 [qnt_schema] drifted: "
            f"qnt_op_count {expected.get('qnt_op_count')}->{actual.get('qnt_op_count')} "
            f"(bitwidth/axis/narrowRange/per-channel cardinality changed)"
        )

    if not diffs:
        diffs.append(f"topology_sha256 mismatch: expected={exp_sha} actual={act_sha}")
    return False, diffs


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Extract or compare 6-layer MLIR topology fingerprints for QAT .bc files.")
    ap.add_argument("--bc", required=True, help="Target pre-convert QAT .bc path")
    ap.add_argument("--compare-bc", default=None, help="Optional second .bc to diff against --bc")
    ap.add_argument("--out-json", default=None, help="Optional output JSON path")
    ap.add_argument("--include-signature", action="store_true", help="Include compact KB signature in output")
    args = ap.parse_args(argv)

    prof = extract_bc_profile(args.bc)
    if args.compare_bc:
        other = extract_bc_profile(args.compare_bc)
        ok, diffs = compare_topology_fingerprints(prof["fingerprint"], other["fingerprint"])
        out: Dict[str, Any] = {
            "topology_match": ok,
            "diffs": diffs,
            "expected": prof["fingerprint"],
            "actual": other["fingerprint"],
        }
        txt = json.dumps(out, indent=2, ensure_ascii=False)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as fh:
                fh.write(txt + "\n")
        print(txt)
        return 0 if ok else 7

    out_doc: Dict[str, Any] = {"fingerprint": prof["fingerprint"]}
    if args.include_signature:
        out_doc["signature"] = prof["signature"]
    txt = json.dumps(out_doc, indent=2, ensure_ascii=False)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
