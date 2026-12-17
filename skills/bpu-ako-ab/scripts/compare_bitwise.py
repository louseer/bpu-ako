#!/usr/bin/env python3
"""E0 bitwise gate: compare board outputs with a baseline/reference, byte for byte.

Usage:
  python3 -I compare_bitwise.py --iface shared/workloads/iface_spec.json \
      --reference shared/reference --actual trajectory/<ts>_iter-N/out

The reference directory contains one `.npy` per declared output (role/name.npy), the actual
directory contains the runner outputs (`.bin` or `.npy`). A workload passes only when every
declared output has identical dtype, shape and raw bytes. Prints one BITWISE line per workload
and exits 0 only when all workloads pass.

This is the E0 gate for closed-loop/safety models. E1 (relative cosine/maxabs) remains the
default in bench_support.py; do not mix the two in one acceptance decision.
"""
import argparse
import json
import os
import sys

import numpy as np

DTYPE_BYTES = {
    "float32": 4, "float16": 2, "bfloat16": 2, "float64": 8,
    "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4,
}


def find_file(root, spec, role):
    name = spec.get("file") or (spec["name"] + ".bin")
    stem = os.path.splitext(name)[0]
    for c in (os.path.join(root, role, name), os.path.join(root, name),
              os.path.join(root, role, stem + ".bin"), os.path.join(root, stem + ".bin"),
              os.path.join(root, role, stem + ".npy"), os.path.join(root, stem + ".npy")):
        if os.path.isfile(c):
            return c
    for dirpath, _dirnames, filenames in os.walk(root):
        for f in filenames:
            if f in (name, stem + ".bin", stem + ".npy"):
                return os.path.join(dirpath, f)
    return None


def load_array(path, spec):
    dtype = np.dtype(spec.get("dtype", "float32"))
    shape = tuple(int(x) for x in spec.get("shape", []))
    if path.endswith(".npy"):
        arr = np.load(path)
    else:
        arr = np.fromfile(path, dtype=dtype)
    if shape:
        if arr.size != int(np.prod(shape)):
            raise ValueError(f"{path}: {arr.size} elements, interface says {shape}")
        arr = arr.reshape(shape)
    return np.asarray(arr, dtype=dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--actual", required=True)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    iface = json.load(open(args.iface, encoding="utf-8"))
    workloads = iface.get("workloads", [])
    if not workloads:
        print("ERROR: iface_spec.json has no workloads", file=sys.stderr)
        return 2

    results = []
    all_ok = True
    for wl in workloads:
        role = wl.get("role", "main")
        workload_ok = True
        details = []
        for spec in wl.get("outputs", []):
            ref_path = os.path.join(args.reference, role,
                                    os.path.splitext(spec.get("file", spec["name"] + ".bin"))[0]
                                    + ".npy")
            act_path = find_file(args.actual, spec, role)
            if not os.path.isfile(ref_path) or act_path is None:
                workload_ok = False
                details.append({"name": spec["name"], "ok": False,
                                "reason": "missing reference or actual"})
                continue
            try:
                ref = load_array(ref_path, spec)
                act = load_array(act_path, spec)
                if ref.dtype != act.dtype or ref.shape != act.shape:
                    ok = False
                    reason = f"dtype/shape mismatch {ref.dtype}{ref.shape} vs {act.dtype}{act.shape}"
                else:
                    ok = ref.tobytes() == act.tobytes()
                    reason = "" if ok else "bytes differ"
                maxabs = float(np.max(np.abs(ref.astype(np.float64) - act.astype(np.float64)))) \
                    if ref.size else 0.0
                details.append({"name": spec["name"], "ok": ok, "reason": reason,
                                "max_abs_diff": maxabs})
                workload_ok = workload_ok and ok
            except Exception as e:  # noqa: BLE001 - report the exact failure
                details.append({"name": spec["name"], "ok": False, "reason": str(e)})
                workload_ok = False
        all_ok = all_ok and workload_ok
        results.append({"role": role, "ok": workload_ok, "outputs": details})
        print(f"BITWISE role={role} files={len(details)} all={workload_ok}")

    if args.json_out:
        json.dump({"E0": all_ok, "workloads": results}, open(args.json_out, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False)
    print(f"E0_BITWISE={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
