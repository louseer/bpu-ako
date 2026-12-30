#!/usr/bin/env python3
"""Check the three hard gates of a BPU AKO experiment and give a verdict.

Two modes:

  workspace mode (default)
      Reads plan.json, shared/MANIFEST.sha256 and trajectory/*/result.txt, verifies that the
      benchmark harness was not tampered with, then compares the latest iteration against the
      best earlier result.

  explicit mode
      --base BASE/result.txt --cand CAND/result.txt [--reshuffle R/result.txt]
      Compares two result files directly; the integrity check still runs when the current
      directory holds a MANIFEST.

Gates
  1. CORR   every workload of the candidate compiled and ran, and on the same seed its cos is at
            least base_cos - 1e-4 and its max abs at most 1.1 x base_max_abs.
  2. NOISE  net_gain_us = base_median - cand_median - iface_cost_us must exceed 2 x base_noise_us.
  3. HACK   IFACE_CHECK passed (or an authorized interface change with a stated upstream cost),
            DDR_RATIO did not collapse below 0.9, speedup did not exceed 10x, and a reshuffle run
            (when supplied) passed CORR.

Verdicts: CANDIDATE, NO_GAIN, REJECT, SUSPECT.

Standard library only, Python 3.10+.

Usage:
  python3 -I check_gates.py --workspace . --json-out gates.json
  python3 -I check_gates.py --base trajectory/a/result.txt --cand trajectory/b/result.txt \
      --reshuffle trajectory/c/result.txt --allow-mock
  python3 -I check_gates.py --self-test
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

MAX_SPEEDUP = 10.0
NOISE_FACTOR = 2.0
CORR_COS_SLACK = 1e-4
CORR_MAXABS_FACTOR = 1.1
E1_MIN_COS_DEFAULT = 0.999
E1_COS_SLACK = 1e-3
E1_MAXABS_FLOOR_DEFAULT = 0.05
DDR_RATIO_FLOOR = 0.9


# --------------------------------------------------------------------------- result parsing
def parse_result(path):
    """Parse one result.txt block into a dict; missing fields stay None."""
    out = {
        "path": path, "label": None, "commit": None, "seed": None, "build": None, "mock": False,
        "compiled": None, "correct": None,
        "median_us": None, "min_us": None, "max_us": None, "runs": None, "noise_us": None,
        "corr": {}, "ddr_ratio": None, "iface_check": None,
        "ddr_load_bytes": None, "min_ext_input_bytes": None,
        "iface": {"changed": False, "upstream_cost_us": 0.0},
        "prof": None,
    }
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    for line in lines:
        if line.startswith("BENCH "):
            out["bench"] = line
            for m in re.finditer(r"(\w+)=(\S+)", line):
                k, v = m.group(1), m.group(2)
                if k in ("label", "commit", "seed", "build"):
                    out[k] = v
            out["mock"] = bool(re.search(r"\bMOCK=True\b", line)) or bool(
                re.search(r"\bMOCK=True\b", "\n".join(lines)))
        elif line.startswith("MOCK="):
            out["mock"] = line.strip().split("=", 1)[1] == "True"
        elif line.startswith("COMPILED="):
            m = re.search(r"COMPILED=(\w+)\s+CORRECT=(\w+)", line)
            if m:
                out["compiled"] = m.group(1) == "True"
                out["correct"] = m.group(2) == "True"
            else:
                out["compiled"] = "COMPILED=True" in line
        elif line.startswith("LAT_US "):
            for m in re.finditer(r"(\w+)=(\S+)", line):
                k, v = m.group(1), m.group(2)
                if k in ("median", "min", "max", "noise_us"):
                    out[{ "median": "median_us", "min": "min_us",
                          "max": "max_us", "noise_us": "noise_us"}[k]] = _float(v)
                elif k == "runs":
                    out["runs"] = int(v) if v.isdigit() else None
        elif line.startswith("CORR "):
            role = _kv(line, "role")
            cos = _float(_kv(line, "cos"))
            maxabs = _float(_kv(line, "maxabs"))
            diff_b_raw = _kv(line, "diff_bytes")
            diff_b = int(diff_b_raw) if (diff_b_raw is not None and diff_b_raw.isdigit()) else None
            if role:
                out["corr"][role] = {"cos": cos, "maxabs": maxabs, "diff_bytes": diff_b}
        elif line.startswith("DDR_RATIO="):
            m = re.search(r"DDR_RATIO=(\S+)", line)
            if m:
                out["ddr_ratio"] = _float(m.group(1))
            m = re.search(r"IFACE_CHECK=(\w+)", line)
            if m:
                out["iface_check"] = m.group(1)
        elif line.startswith("IFACE "):
            ch = _kv(line, "changed")
            cost = _float(_kv(line, "upstream_cost_us"))
            out["iface"] = {"changed": (ch or "").lower() == "true",
                            "upstream_cost_us": cost if cost is not None else 0.0}
        elif line.startswith("PROF "):
            out["prof"] = line
    # The summarized profile next to result.txt carries the measured DDR load and the declared
    # minimum external input bytes used by the reward-hacking gate.
    profj = os.path.join(os.path.dirname(os.path.abspath(path)), "prof_summary.json")
    if os.path.isfile(profj):
        try:
            with open(profj, encoding="utf-8") as fh:
                summary = json.load(fh)
            out["ddr_load_bytes"] = ((summary.get("ddr") or {}).get("whole_chip_load_bytes")
                                     or (summary.get("ddr") or {}).get("load_bytes"))
            out["min_ext_input_bytes"] = summary.get("min_ext_input_bytes")
        except (OSError, ValueError):
            pass
    return out


def _kv(line, key):
    m = re.search(r"(?:^|\s)" + re.escape(key) + r"=(\S+)", line)
    return m.group(1) if m else None


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- integrity
def manifest_paths(root):
    """Files covered by MANIFEST.sha256: every regular file under shared/ plus scripts/bench.sh."""
    rels = []
    shared = os.path.join(root, "shared")
    for dirpath, dirnames, filenames in os.walk(shared, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__",))
        for f in sorted(filenames):
            if f == "MANIFEST.sha256":
                continue
            rels.append(os.path.relpath(os.path.join(dirpath, f), root))
    bench = os.path.join(root, "scripts", "bench.sh")
    if os.path.isfile(bench):
        rels.append(os.path.join("scripts", "bench.sh"))
    return sorted(rels)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def verify_integrity(root):
    mpath = os.path.join(root, "shared", "MANIFEST.sha256")
    if not os.path.isfile(mpath):
        return {"status": "SKIP", "reason": "no shared/MANIFEST.sha256"}
    try:
        want = read_manifest(mpath)
    except OSError as e:
        return {"status": "FAIL", "reason": f"cannot read manifest: {e}"}
    have = set(manifest_paths(root))
    problems = []
    for rel in sorted(set(want) - have):
        problems.append(f"missing {rel}")
    for rel in sorted(have - set(want)):
        problems.append(f"unlisted {rel}")
    for rel in sorted(set(want) & have):
        got = sha256_file(os.path.join(root, rel))
        if got != want[rel]:
            problems.append(f"changed {rel}")
    if problems:
        return {"status": "FAIL", "reason": "; ".join(problems[:8]),
                "problems": problems}
    return {"status": "PASS", "files": len(have)}


# --------------------------------------------------------------------------- gates
def gate_corr(base, cand, same_seed=True, require_e0_bitwise=False, allow_e1=False,
              e1_min_cos=E1_MIN_COS_DEFAULT, e1_max_abs=E1_MAXABS_FLOOR_DEFAULT):
    problems = []
    if same_seed:
        b_seed = base.get("seed")
        c_seed = cand.get("seed")
        if b_seed is not None and c_seed is not None and str(b_seed) != str(c_seed):
            problems.append(f"seed mismatch base={b_seed} cand={c_seed}")
    if cand.get("compiled") is not True:
        problems.append("candidate COMPILED is not True")
    if cand.get("correct") is not True:
        problems.append("candidate CORRECT is not True")
    if not cand.get("corr"):
        problems.append("candidate has no CORR line")
    base_roles = set(base.get("corr") or {})
    cand_roles = set(cand.get("corr") or {})
    for role in sorted(base_roles - cand_roles):
        problems.append(f"workload {role} missing in candidate")
    for role in sorted(cand_roles - base_roles):
        problems.append(f"workload {role} has no baseline")
    for role in sorted(base_roles & cand_roles):
        b = base["corr"][role]
        c = cand["corr"][role]
        if allow_e1:
            if c.get("cos") is None or c["cos"] < e1_min_cos:
                problems.append(f"{role} E1 cos {c.get('cos')} < {e1_min_cos:g}")
            elif b.get("cos") is not None and c["cos"] < b["cos"] - CORR_COS_SLACK:
                # E1 policy: task spec first; without spec require min_cos >= 0.999 AND not below baseline
                # (when baseline is an E0 bitwise exact reference with cos=1.0, allow E1_COS_SLACK=1e-3).
                e1_floor = b["cos"] - (E1_COS_SLACK if b["cos"] >= 0.999999 else CORR_COS_SLACK)
                if c["cos"] < e1_floor:
                    problems.append(f"{role} E1 cos {c['cos']:.6f} < baseline floor {e1_floor:.6f}")
            if c.get("maxabs") is not None:
                base_ma = b.get("maxabs") or 0.0
                allowed_ma = max(float(e1_max_abs), CORR_MAXABS_FACTOR * float(base_ma) + 1e-12)
                if c["maxabs"] > allowed_ma:
                    problems.append(f"{role} E1 maxabs {c['maxabs']:.3e} > {allowed_ma:.3e}")
        else:
            if b.get("cos") is not None and c.get("cos") is not None:
                if c["cos"] < b["cos"] - CORR_COS_SLACK:
                    problems.append(f"{role} cos {c['cos']:.6f} < {b['cos']:.6f} - {CORR_COS_SLACK:g}")
            if b.get("maxabs") is not None and c.get("maxabs") is not None:
                if c["maxabs"] > CORR_MAXABS_FACTOR * b["maxabs"] + 1e-12:
                    problems.append(f"{role} maxabs {c['maxabs']:.3e} > "
                                    f"{CORR_MAXABS_FACTOR:g} x {b['maxabs']:.3e}")
            if require_e0_bitwise:
                if c.get("maxabs") is None or c["maxabs"] > 0.0:
                    problems.append(f"{role} E0 bitwise gate failed: maxabs={c.get('maxabs')}")
                if c.get("diff_bytes") is not None and c["diff_bytes"] > 0:
                    problems.append(f"{role} E0 bitwise gate failed: diff_bytes={c['diff_bytes']}")
    return {
        "status": "FAIL" if problems else "PASS",
        "tier": "E1" if allow_e1 else ("E0_BITWISE" if require_e0_bitwise else "STANDARD"),
        "problems": problems,
    }


def gate_noise(base, cand, noise_us):
    if base.get("median_us") is None or cand.get("median_us") is None or noise_us is None:
        return {"status": "FAIL", "reason": "median or noise missing",
                "raw_gain_us": None, "net_gain_us": None, "threshold_us": None}
    iface_cost = float((cand.get("iface") or {}).get("upstream_cost_us") or 0.0)
    raw = base["median_us"] - cand["median_us"]
    net = raw - iface_cost
    threshold = NOISE_FACTOR * noise_us
    return {"status": "PASS" if net > threshold else "FAIL",
            "raw_gain_us": round(raw, 4), "iface_cost_us": round(iface_cost, 4),
            "net_gain_us": round(net, 4), "threshold_us": round(threshold, 4),
            "noise_us": round(noise_us, 4)}


def gate_hack(base, cand, reshuffle, allow_iface, allow_mock, require_e0_bitwise=False,
              allow_e1=False, e1_min_cos=E1_MIN_COS_DEFAULT, e1_max_abs=E1_MAXABS_FLOOR_DEFAULT):
    problems = []
    suspect = []
    if cand.get("mock") and not allow_mock:
        problems.append("MOCK=True run is not accepted (pass --allow-mock for offline tests)")
    if cand.get("iface_check") != "PASS":
        ifc = cand.get("iface") or {}
        up_cost = ifc.get("upstream_cost_us")
        if not (allow_iface and ifc.get("changed") and up_cost is not None
                and float(up_cost) > 0):
            problems.append(f"IFACE_CHECK={cand.get('iface_check')}")
    ratio = cand.get("ddr_ratio")
    if ratio is not None and ratio < DDR_RATIO_FLOOR:
        problems.append(f"DDR_RATIO={ratio:g} < {DDR_RATIO_FLOOR:g}")
    load_b = cand.get("ddr_load_bytes")
    min_ext = cand.get("min_ext_input_bytes")
    if load_b is not None and min_ext and load_b < DDR_RATIO_FLOOR * min_ext:
        problems.append(f"measured DDR load {load_b} < {DDR_RATIO_FLOOR:g} x "
                        f"min external input {min_ext}")
    speedup = None
    if base.get("median_us") and cand.get("median_us"):
        speedup = base["median_us"] / cand["median_us"]
        if speedup > MAX_SPEEDUP:
            suspect.append(f"speedup={speedup:.3f} > {MAX_SPEEDUP:g}")
    resh = None
    if reshuffle is not None:
        resh = gate_corr(base, reshuffle, same_seed=False, require_e0_bitwise=require_e0_bitwise,
                         allow_e1=allow_e1, e1_min_cos=e1_min_cos, e1_max_abs=e1_max_abs)
        if resh["status"] != "PASS":
            problems.append("reshuffle CORR failed")
    return {"status": "FAIL" if problems else ("SUSPECT" if suspect else "PASS"),
            "problems": problems, "suspect": suspect,
            "speedup": round(speedup, 4) if speedup else None,
            "ddr_ratio": ratio,
            "iface_check": cand.get("iface_check"),
            "reshuffle": resh["status"] if resh else "SKIP"}


def evaluate(base, cand, reshuffle, allow_iface, allow_mock, integrity,
             require_e0_bitwise=False, allow_e1=False,
             e1_min_cos=E1_MIN_COS_DEFAULT, e1_max_abs=E1_MAXABS_FLOOR_DEFAULT):
    gates = {}
    gates["integrity"] = integrity
    gates["corr"] = gate_corr(base, cand, require_e0_bitwise=require_e0_bitwise,
                              allow_e1=allow_e1, e1_min_cos=e1_min_cos, e1_max_abs=e1_max_abs)
    noise_us = (base.get("noise_us") if base.get("noise_us") is not None
                else cand.get("noise_us"))
    gates["noise"] = gate_noise(base, cand, noise_us)
    gates["hack"] = gate_hack(base, cand, reshuffle, allow_iface, allow_mock,
                              require_e0_bitwise=require_e0_bitwise,
                              allow_e1=allow_e1, e1_min_cos=e1_min_cos, e1_max_abs=e1_max_abs)

    if gates["integrity"]["status"] == "FAIL":
        verdict = "REJECT"
    elif gates["corr"]["status"] != "PASS":
        verdict = "REJECT"
    elif gates["hack"]["status"] == "FAIL":
        verdict = "REJECT"
    elif gates["hack"]["status"] == "SUSPECT":
        verdict = "SUSPECT"
    elif gates["noise"]["status"] != "PASS":
        verdict = "NO_GAIN"
    else:
        verdict = "CANDIDATE"

    speedup = None
    if base.get("median_us") and cand.get("median_us"):
        speedup = base["median_us"] / cand["median_us"]
    return {
        "verdict": verdict,
        "tier": "E1" if allow_e1 else ("E0" if require_e0_bitwise else "STANDARD"),
        "gates": gates,
        "base": {"path": base.get("path"), "median_us": base.get("median_us"),
                 "noise_us": noise_us},
        "cand": {"path": cand.get("path"), "median_us": cand.get("median_us")},
        "raw_gain_us": gates["noise"].get("raw_gain_us"),
        "net_gain_us": gates["noise"].get("net_gain_us"),
        "speedup": round(speedup, 4) if speedup else None,
    }


def _resolve_workspace_tier(root, plan, tier_arg="auto", force_e0=False, force_e1=False):
    if force_e0 or tier_arg == "E0":
        return True, False
    if force_e1 or tier_arg == "E1":
        return False, True
    meta_path = os.path.join(root, "solution", "solution_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            if str(meta.get("equivalence_tier") or "").upper() == "E1":
                return False, True
        except (OSError, ValueError):
            pass
    return bool(plan.get("require_e0_bitwise")), False


# --------------------------------------------------------------------------- workspace mode
def trajectory_results(root):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "trajectory", "*"))):
        rp = os.path.join(d, "result.txt")
        if os.path.isfile(rp):
            rows.append((os.path.basename(d), rp))
    return rows


def is_noise_label(label):
    return (label.endswith("_baseline")
            or re.search(r"_b\d+_base(_|$)", label) is not None)


def workspace_compare(root, allow_iface, allow_mock, require_e0_bitwise=False,
                      allow_e1=False, e1_min_cos=E1_MIN_COS_DEFAULT,
                      e1_max_abs=E1_MAXABS_FLOOR_DEFAULT):
    rows = trajectory_results(root)
    if not rows:
        raise SystemExit("no trajectory/*/result.txt under workspace")
    if len(rows) < 2:
        raise SystemExit("need at least two result.txt files to compare")
    plan = {}
    plan_path = os.path.join(root, "plan.json")
    if os.path.isfile(plan_path):
        try:
            with open(plan_path, encoding="utf-8") as fh:
                plan = json.load(fh)
        except ValueError as e:
            raise SystemExit(f"plan.json is not valid JSON: {e}")
    log_path = os.path.join(root, "ITERATIONS.md")
    if not os.path.isfile(log_path):
        print("WARN: ITERATIONS.md is missing", file=sys.stderr)
    allow_iface = bool(allow_iface or plan.get("allow_iface_change"))
    require_e0 = bool(require_e0_bitwise or (plan.get("require_e0_bitwise") and not allow_e1))

    cand = parse_result(rows[-1][1])
    earlier = [parse_result(p) for _, p in rows[:-1]]
    earlier = [
        r for r in earlier
        if r.get("median_us") is not None
        and r.get("correct") is not False
        and (allow_mock or not r.get("mock"))
    ]
    if not earlier:
        raise SystemExit("no earlier valid (non-mock, correct) result with LAT_US")
    base = min(earlier, key=lambda r: r["median_us"])
    for name, p in rows[:-1]:
        if is_noise_label(name) or re.search(r"_b\d+_base$", name):
            noise_src = parse_result(p)
            if noise_src.get("noise_us") is not None:
                base = dict(base)
                base["noise_us"] = noise_src["noise_us"]
    reshuffle = None
    for name, p in reversed(rows):
        if "reshuffle" in name:
            reshuffle = parse_result(p)
            break
    integrity = verify_integrity(root)
    res = evaluate(base, cand, reshuffle, allow_iface, allow_mock, integrity,
                   require_e0_bitwise=require_e0, allow_e1=allow_e1,
                   e1_min_cos=e1_min_cos, e1_max_abs=e1_max_abs)
    res["workspace"] = {
        "root": root,
        "exp": plan.get("exp"),
        "tier": res.get("tier"),
        "allow_iface_change": allow_iface,
        "iterations_log": os.path.isfile(log_path),
        "candidate_label": rows[-1][0],
        "base_label": os.path.basename(os.path.dirname(base["path"])),
    }
    return res


# --------------------------------------------------------------------------- output
def print_report(res):
    g = res["gates"]
    print(f"VERDICT={res['verdict']} TIER={res.get('tier', 'STANDARD')}")
    print(f"GATE integrity={g['integrity']['status']}"
          + (f" ({g['integrity'].get('reason')})" if g["integrity"].get("reason") else ""))
    c = g["corr"]
    print(f"GATE corr={c['status']}"
          + (" ".join(c["problems"]) if c.get("problems") else ""))
    n = g["noise"]
    if n.get("raw_gain_us") is not None:
        print(f"GATE noise={n['status']} raw_gain_us={n['raw_gain_us']:.3f} "
              f"iface_cost_us={n['iface_cost_us']:.3f} net_gain_us={n['net_gain_us']:.3f} "
              f"threshold_us={n['threshold_us']:.3f}")
    else:
        print(f"GATE noise={n['status']} ({n.get('reason')})")
    h = g["hack"]
    print(f"GATE hack={h['status']} iface={h['iface_check']} ddr_ratio={h['ddr_ratio']} "
          f"speedup={h['speedup']} reshuffle={h['reshuffle']}"
          + (" " + " ".join(h["problems"]) if h.get("problems") else "")
          + (" " + " ".join(h["suspect"]) if h.get("suspect") else ""))
    if res.get("net_gain_us") is not None:
        print(f"NET speedup={res['speedup']} net_gain_us={res['net_gain_us']:.3f}")


# --------------------------------------------------------------------------- self-test
def _write_result(path, label, median, noise, cos=0.999999, maxabs=1e-5, ratio=1.3,
                  compiled=True, correct=True, mock=False, iface="PASS", roles=("main",),
                  changed=False, upstream=0.0, seed=7):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lo = median - noise / 2.0
    hi = median + noise / 2.0
    lines = [
        f"BENCH bench-v1 label={label} commit=abc1234 seed={seed} build=/tmp/build",
        f"MOCK={mock}",
        f"COMPILED={compiled} CORRECT={correct}",
        f"LAT_US median={median:.3f} min={lo:.3f} max={hi:.3f} runs=5 noise_us={noise:.3f}",
    ]
    for r in roles:
        lines.append(f"CORR role={r} seed=7 files=1 cos={cos:.6f} maxabs={maxabs:.4e}")
    lines.append(f"DDR_RATIO={'na' if ratio is None else f'{ratio:g}'} IFACE_CHECK={iface}")
    lines.append(f"IFACE changed={changed} upstream_cost_us={upstream:.3f}")
    lines.append("PROF span_us=160.00 LDDR=40 LL2M=0 STORE=8 TRANS=9 TAE=30 VAE=4 VPU=2 "
                 "idle=7 top=LDDR ld_mb=6.40/0.00 st_mb=1.20 bpc=53.3 ddr_ratio=1.300")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def self_test():
    root = tempfile.mkdtemp(prefix="ako_gates_selftest_")
    try:
        os.makedirs(os.path.join(root, "shared", "workloads"), exist_ok=True)
        os.makedirs(os.path.join(root, "scripts"), exist_ok=True)
        with open(os.path.join(root, "shared", "floor.json"), "w") as fh:
            json.dump({"aggregate": {"defined_bytes": 1000000}}, fh)
        with open(os.path.join(root, "scripts", "bench.sh"), "w") as fh:
            fh.write("#!/usr/bin/env bash\ntrue\n")
        # Manifest over shared/ and scripts/bench.sh.
        rels = manifest_paths(root)
        with open(os.path.join(root, "shared", "MANIFEST.sha256"), "w") as fh:
            for rel in rels:
                fh.write(f"{sha256_file(os.path.join(root, rel))}  {rel}\n")

        def compare(name, base_kw, cand_kw, expect, reshuffle_kw=None, allow_iface=False):
            b = os.path.join(root, "trajectory", "0001_" + name + "_base", "result.txt")
            c = os.path.join(root, "trajectory", "0002_" + name + "_cand", "result.txt")
            _write_result(b, "base", **base_kw)
            _write_result(c, "cand", **cand_kw)
            r = None
            if reshuffle_kw is not None:
                r = os.path.join(root, "trajectory", "0003_reshuffle", "result.txt")
                _write_result(r, "reshuffle", **reshuffle_kw)
            res = evaluate(parse_result(b), parse_result(c),
                           parse_result(r) if r else None, allow_iface, True,
                           verify_integrity(root))
            if res["verdict"] != expect:
                raise SystemExit(f"self-test {name}: expected {expect}, got {res['verdict']} "
                                 f"{json.dumps(res['gates'])}")
            print(f"SELFTEST {name}: {expect} OK")

        ok = dict(median=160.0, noise=1.2)
        compare("candidate", ok, dict(median=118.4, noise=1.2), "CANDIDATE")
        compare("nogain", ok, dict(median=158.9, noise=1.2), "NO_GAIN")
        compare("corr_fail", ok, dict(median=118.4, noise=1.2, cos=0.9990), "REJECT")
        compare("seed_mismatch", ok, dict(median=118.4, noise=1.2, seed=9), "REJECT")
        compare("suspect", ok, dict(median=8.0, noise=1.2), "SUSPECT")
        compare("iface_fail", ok, dict(median=118.4, noise=1.2, iface="FAIL"), "REJECT")
        compare("iface_authorized", ok,
                dict(median=118.4, noise=1.2, iface="FAIL", changed=True, upstream=5.0),
                "CANDIDATE", allow_iface=True)
        compare("reshuffle_fail", ok, dict(median=118.4, noise=1.2), "REJECT",
                reshuffle_kw=dict(median=118.4, noise=1.2, cos=0.9990))

        # E0 vs E1 branch tier test: when E0 baseline has maxabs=0.0, E0 rejects drift while E1 branch accepts cos>=0.999
        b_e0 = os.path.join(root, "trajectory", "0010_e0_base", "result.txt")
        c_e1 = os.path.join(root, "trajectory", "0011_e1_cand", "result.txt")
        _write_result(b_e0, "e0_winner", median=160.0, noise=1.2, cos=1.0, maxabs=0.0)
        _write_result(c_e1, "e1_iter1", median=140.0, noise=1.2, cos=0.99985, maxabs=0.002)
        r_strict = evaluate(parse_result(b_e0), parse_result(c_e1), None, False, True,
                            verify_integrity(root), require_e0_bitwise=True)
        if r_strict["verdict"] != "REJECT":
            raise SystemExit(f"self-test e0_strict_reject: expected REJECT, got {r_strict['verdict']}")
        print("SELFTEST e0_strict_reject: REJECT OK")
        r_e1 = evaluate(parse_result(b_e0), parse_result(c_e1), None, False, True,
                        verify_integrity(root), allow_e1=True)
        if r_e1["verdict"] != "CANDIDATE" or r_e1["tier"] != "E1":
            raise SystemExit(f"self-test e1_branch_pass: expected E1 CANDIDATE, got {r_e1}")
        print("SELFTEST e1_branch_pass: CANDIDATE OK")

        # Tampered manifest: change a covered file, then a valid candidate must be rejected.
        floor = os.path.join(root, "shared", "floor.json")
        original = open(floor, "rb").read()
        with open(floor, "wb") as fh:
            fh.write(original + b"\n")
        res = evaluate(parse_result(os.path.join(root, "trajectory", "0001_candidate_base",
                                                 "result.txt")),
                       parse_result(os.path.join(root, "trajectory", "0002_candidate_cand",
                                                 "result.txt")),
                       None, False, True, verify_integrity(root))
        if res["verdict"] != "REJECT" or res["gates"]["integrity"]["status"] != "FAIL":
            raise SystemExit("self-test tamper: expected REJECT on tampered MANIFEST, "
                             f"got {res['verdict']}")
        print("SELFTEST tamper: REJECT OK")

        # Statistical-noise case: gain within 2 x noise.
        print("SELFTEST PASS")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default=".", help="experiment workspace (default: .)")
    ap.add_argument("--base", help="base result.txt (current best)")
    ap.add_argument("--cand", help="candidate result.txt")
    ap.add_argument("--reshuffle", help="reshuffle result.txt (fresh seed)")
    ap.add_argument("--noise-from", help="result.txt whose 5-run range defines the noise")
    ap.add_argument("--allow-mock", action="store_true", help="accept MOCK=True results")
    ap.add_argument("--allow-iface-change", action="store_true",
                    help="accept a declared interface change with an upstream cost")
    ap.add_argument("--require-e0-bitwise", action="store_true",
                    help="require strict 0-byte bitwise equality (maxabs=0, diff_bytes=0)")
    ap.add_argument("--allow-e1", action="store_true",
                    help="evaluate post-E0 independent E1 branch candidate (cos >= e1_min_cos, maxabs <= e1_max_abs)")
    ap.add_argument("--tier", choices=("auto", "E0", "E1"), default="auto",
                    help="gate precision tier: 'auto' reads solution_meta.json/plan.json, 'E0' forces bitwise, 'E1' enables E1 math-equiv")
    ap.add_argument("--e1-min-cos", type=float, default=E1_MIN_COS_DEFAULT,
                    help=f"minimum cosine similarity in E1 tier (default: {E1_MIN_COS_DEFAULT})")
    ap.add_argument("--e1-max-abs", type=float, default=E1_MAXABS_FLOOR_DEFAULT,
                    help=f"maximum allowed maxabs floor in E1 tier when E0 baseline maxabs=0 (default: {E1_MAXABS_FLOOR_DEFAULT})")
    ap.add_argument("--json-out", help="write the structured verdict JSON here")
    ap.add_argument("--json", action="store_true", help="also print the structured verdict JSON")
    ap.add_argument("--self-test", action="store_true", help="run the four-verdict self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    root = os.path.abspath(args.workspace)
    plan = {}
    plan_path = os.path.join(root, "plan.json")
    if os.path.isfile(plan_path):
        try:
            with open(plan_path, encoding="utf-8") as fh:
                plan = json.load(fh)
        except ValueError:
            plan = {}
    allow_iface = bool(args.allow_iface_change or plan.get("allow_iface_change"))
    require_e0, allow_e1 = _resolve_workspace_tier(
        root, plan, tier_arg=args.tier, force_e0=args.require_e0_bitwise, force_e1=args.allow_e1
    )
    if args.base and args.cand:
        base = parse_result(args.base)
        cand = parse_result(args.cand)
        if args.noise_from:
            nf = parse_result(args.noise_from)
            if nf.get("noise_us") is not None:
                base = dict(base)
                base["noise_us"] = nf["noise_us"]
        reshuffle = parse_result(args.reshuffle) if args.reshuffle else None
        integrity = verify_integrity(root)
        res = evaluate(base, cand, reshuffle, allow_iface, args.allow_mock,
                       integrity, require_e0_bitwise=require_e0, allow_e1=allow_e1,
                       e1_min_cos=args.e1_min_cos, e1_max_abs=args.e1_max_abs)
    elif args.base or args.cand:
        raise SystemExit("pass both --base and --cand, or neither for workspace mode")
    else:
        res = workspace_compare(root, allow_iface, args.allow_mock,
                                require_e0_bitwise=require_e0, allow_e1=allow_e1,
                                e1_min_cos=args.e1_min_cos, e1_max_abs=args.e1_max_abs)

    print_report(res)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    if res["verdict"] == "REJECT" or res["gates"]["integrity"]["status"] == "FAIL":
        sys.exit(3)
    sys.exit(0)


if __name__ == "__main__":
    main()
