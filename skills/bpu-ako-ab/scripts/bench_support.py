#!/usr/bin/env python3
"""Helpers used by scripts/bench.sh: accuracy comparison and the interface check.

compare
    Compare the board runner output with the PyTorch reference for every workload in
    shared/workloads/iface_spec.json. Prints one CORR line per workload and CORRECT=True|False.
    CORRECT is a structural sanity flag (outputs present, shapes match, values finite, cosine at
    least 0.9); the strict same-seed gate is applied later by check_gates.py against the baseline.

iface
    Check that the staged input files and the exported interface in build/manifest.json match
    shared/workloads/iface_spec.json. Prints IFACE_CHECK=PASS|FAIL and the IFACE line.

Usage:
  python3 -I bench_support.py compare --iface spec.json --reference ref/ --actual out/ --seed 7
  python3 -I bench_support.py iface --iface spec.json --manifest build/manifest.json \
      --inputs shared/workloads --plan plan.json --meta solution/solution_meta.json
"""
import argparse
import json
import math
import os
import sys

DTYPE_BYTES = {
    "float32": 4, "float16": 2, "bfloat16": 2, "float64": 8,
    "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4,
}


def tensor_bytes(spec):
    if spec.get("bytes") is not None:
        return int(spec["bytes"])
    n = 1
    for x in spec.get("shape", []):
        n *= int(x)
    return n * DTYPE_BYTES.get(spec.get("dtype", "float32"), 4)


def find_file(root, spec, role):
    """Locate an output file by declared name, trying role directories and both extensions."""
    name = spec.get("file") or (spec["name"] + ".bin")
    stem = os.path.splitext(name)[0]
    candidates = [
        os.path.join(root, role, name),
        os.path.join(root, name),
        os.path.join(root, role, stem + ".bin"),
        os.path.join(root, role, stem + ".npy"),
        os.path.join(root, stem + ".bin"),
        os.path.join(root, stem + ".npy"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    target = {name, stem + ".bin", stem + ".npy"}
    for dirpath, _dirnames, filenames in os.walk(root):
        for f in filenames:
            if f in target:
                return os.path.join(dirpath, f)
    return None


def load_raw_typed(path, spec):
    import numpy as np
    dtype = np.dtype(spec.get("dtype", "float32"))
    if path.endswith(".npy"):
        arr = np.load(path).astype(dtype, copy=False)
    else:
        arr = np.fromfile(path, dtype=dtype)
        count = 1
        for x in spec.get("shape", []):
            count *= int(x)
        if arr.size != count:
            raise ValueError(f"{path}: {arr.size} elements, interface says {count}")
    return np.ascontiguousarray(arr).reshape(-1)


def load_tensor(path, spec):
    import numpy as np
    return np.asarray(load_raw_typed(path, spec), dtype=np.float64).reshape(-1)


def cosine(a, b):
    import numpy as np
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cmd_compare(args):
    import numpy as np  # noqa: F401  (fail early with a clear error when numpy is absent)
    with open(args.iface, encoding="utf-8") as fh:
        iface = json.load(fh)
    workloads = iface.get("workloads", [])
    if not workloads:
        print("ERROR: iface_spec.json has no workloads", file=sys.stderr)
        return 2
    correct = True
    for wl in workloads:
        role = wl.get("role", "main")
        outputs = wl.get("outputs", [])
        if not outputs:
            correct = False
            print(f"ERROR: workload {role} declares no outputs", file=sys.stderr)
            continue
        cos_min = 1.0
        maxabs_max = 0.0
        diff_bytes_total = 0
        for spec in outputs:
            ref_path = os.path.join(args.reference, role,
                                    os.path.splitext(spec.get("file", spec["name"] + ".bin"))[0]
                                    + ".npy")
            if not os.path.isfile(ref_path):
                correct = False
                print(f"ERROR: reference missing {ref_path}", file=sys.stderr)
                continue
            act_path = find_file(args.actual, spec, role)
            if act_path is None:
                correct = False
                print(f"ERROR: board output missing for {role}/{spec['name']}", file=sys.stderr)
                continue
            ref_raw = load_raw_typed(ref_path, spec)
            act_raw = load_raw_typed(act_path, spec)
            if ref_raw.size != act_raw.size:
                correct = False
                print(f"ERROR: {role}/{spec['name']} size {act_raw.size} != {ref_raw.size}",
                      file=sys.stderr)
                continue
            ref_b = ref_raw.view(np.uint8)
            act_b = act_raw.view(np.uint8)
            diff_bytes_total += int(np.count_nonzero(ref_b != act_b))
            ref = np.asarray(ref_raw, dtype=np.float64)
            act = np.asarray(act_raw, dtype=np.float64)
            c = cosine(ref, act)
            d = float(np.max(np.abs(ref - act))) if ref.size else 0.0
            if not math.isfinite(c) or not math.isfinite(d):
                correct = False
            cos_min = min(cos_min, c)
            maxabs_max = max(maxabs_max, d)
        if cos_min < 0.9:
            correct = False
        print(f"CORR role={role} seed={args.seed} files={len(outputs)} "
              f"cos={cos_min:.6f} maxabs={maxabs_max:.4e} diff_bytes={diff_bytes_total}")
    print(f"CORRECT={correct}")
    return 0


def cmd_iface(args):
    with open(args.iface, encoding="utf-8") as fh:
        iface = json.load(fh)
    with open(args.plan, encoding="utf-8") as fh:
        plan = json.load(fh)
    meta = {}
    if args.meta and os.path.isfile(args.meta):
        with open(args.meta, encoding="utf-8") as fh:
            meta = json.load(fh)
    manifest = {}
    if args.manifest and os.path.isfile(args.manifest):
        with open(args.manifest, encoding="utf-8") as fh:
            manifest = json.load(fh)

    problems = []
    declared = bool((meta.get("iface") or {}).get("changed")
                    or (plan.get("iface") or {}).get("changed"))
    allowed = bool(plan.get("allow_iface_change"))
    cost = (meta.get("iface") or {}).get("upstream_cost_us")
    if cost is None:
        cost = (plan.get("iface") or {}).get("upstream_cost_us") or 0.0

    # Staged input files must exist and match their declared size.
    for wl in iface.get("workloads", []):
        for spec in wl.get("inputs", []):
            path = os.path.join(args.inputs, spec["file"])
            if not os.path.isfile(path):
                problems.append(f"input missing: {spec['file']}")
                continue
            want = tensor_bytes(spec)
            got = os.path.getsize(path)
            if got != want:
                problems.append(f"input {spec['file']} size {got} != {want}")

    # Exported interface must match the declared interface.
    want_in = []
    want_out = []
    for wl in iface.get("workloads", []):
        want_in += [(s["name"], tuple(s.get("shape", [])), s.get("dtype")) for s in wl.get("inputs", [])]
        want_out += [(s["name"], tuple(s.get("shape", [])), s.get("dtype")) for s in wl.get("outputs", [])]
    got_in = [(s.get("name"), tuple(s.get("shape", [])), s.get("dtype"))
              for s in manifest.get("inputs", [])]
    got_out = [(s.get("name"), tuple(s.get("shape", [])), s.get("dtype"))
               for s in manifest.get("outputs", [])]
    if manifest:
        if got_in != want_in:
            problems.append(f"inputs {got_in} != declared {want_in}")
        if got_out != want_out:
            problems.append(f"outputs {got_out} != declared {want_out}")
    else:
        problems.append("manifest.json missing; build.py did not declare the interface")

    if problems and declared and allowed and float(cost) > 0:
        print("IFACE_CHECK=PASS")
        print(f"IFACE changed=True upstream_cost_us={float(cost):.3f}")
        print("declared interface change: " + "; ".join(problems[:6]), file=sys.stderr)
        return 0
    status = "PASS" if not problems else "FAIL"
    print(f"IFACE_CHECK={status}")
    print(f"IFACE changed={'True' if declared else 'False'} upstream_cost_us={float(cost):.3f}")
    for p in problems[:8]:
        print("iface: " + p, file=sys.stderr)
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="compare board output with the PyTorch reference")
    c.add_argument("--iface", required=True)
    c.add_argument("--reference", required=True)
    c.add_argument("--actual", required=True)
    c.add_argument("--seed", default="0")
    c.set_defaults(func=cmd_compare)

    f = sub.add_parser("iface", help="check staged inputs and exported interface")
    f.add_argument("--iface", required=True)
    f.add_argument("--manifest", default=None)
    f.add_argument("--inputs", required=True)
    f.add_argument("--plan", default="plan.json")
    f.add_argument("--meta", default=None)
    f.set_defaults(func=cmd_iface)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
