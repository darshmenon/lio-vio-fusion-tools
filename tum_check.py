#!/usr/bin/env python3
"""Sanity-check TUM trajectories before scoring them (no ROS needed).
Usage: tum_check.py FILE.tum [FILE2.tum ...] [--max-gap S] [--max-jump M] [--json]
Findings: EMPTY, BAD_ROWS, NONMONOTONIC_TIME, DUPLICATE_TIME, TIME_GAP, POSE_JUMP, QUAT_NOT_UNIT, NAN_VALUES.
--json prints the shared doctor envelope (schema_version 1, see ros2-doctor-tools/docs/json_schema.md).
Exit code: 0 no errors, 1 at least one error finding, 2 could not read input."""
import argparse
import json
import sys

import numpy as np

VERSION = "0.1.0"


def load(path):
    rows, bad = [], 0
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            try:
                v = [float(x) for x in parts]
            except ValueError:
                bad += 1
                continue
            if len(v) != 8:
                bad += 1
                continue
            rows.append(v)
    return np.array(rows).reshape(-1, 8), bad


def F(code, severity, message, **evidence):
    return {"code": code, "severity": severity, "message": message, "evidence": evidence}


def check(a, bad=0, max_gap=1.0, max_jump=1.0):
    out = []
    if bad:
        out.append(F("BAD_ROWS", "error", f"{bad} rows are not 8 numbers", rows=bad))
    if len(a) == 0:
        out.append(F("EMPTY", "error", "no poses"))
        return out
    if not np.isfinite(a).all():
        out.append(F("NAN_VALUES", "error", "NaN or inf in the file", rows=int((~np.isfinite(a)).any(axis=1).sum())))
        a = a[np.isfinite(a).all(axis=1)]
    if len(a) < 2:
        return out
    dt = np.diff(a[:, 0])
    n_back = int((dt < 0).sum())
    if n_back:
        out.append(F("NONMONOTONIC_TIME", "error", f"time goes backwards {n_back} times", count=n_back, worst_s=float(dt.min())))
    n_dup = int((dt == 0).sum())
    if n_dup:
        out.append(F("DUPLICATE_TIME", "warn", f"{n_dup} repeated timestamps", count=n_dup))
    gaps = dt[dt > max_gap]
    if len(gaps):
        out.append(F("TIME_GAP", "warn", f"{len(gaps)} gaps longer than {max_gap} s", count=int(len(gaps)), max_s=float(gaps.max())))
    step = np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1)
    jumps = step[step > max_jump]
    if len(jumps):
        out.append(F("POSE_JUMP", "warn", f"{len(jumps)} position steps larger than {max_jump} m", count=int(len(jumps)), max_m=float(jumps.max())))
    qn = np.linalg.norm(a[:, 4:8], axis=1)
    off = np.abs(qn - 1.0) > 1e-2
    if off.any():
        out.append(F("QUAT_NOT_UNIT", "error", f"{int(off.sum())} quaternions are not unit length", count=int(off.sum()), worst_norm=float(qn[np.abs(qn - 1).argmax()])))
    return out


def envelope(findings, exit_code):
    sev = {f["severity"] for f in findings}
    status = "error" if "error" in sev else "warn" if "warn" in sev else "ok"
    return {"schema_version": 1, "tool": "tum_check", "version": VERSION, "status": status,
            "exit_code": exit_code, "findings": findings}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", nargs="+")
    p.add_argument("--max-gap", type=float, default=1.0)
    p.add_argument("--max-jump", type=float, default=1.0)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    findings = []
    for fn in a.files:
        try:
            arr, bad = load(fn)
        except OSError as e:
            print(f"cannot read {fn}: {e}", file=sys.stderr)
            if a.json:
                print(json.dumps(envelope([F("UNREADABLE", "error", str(e), file=fn)], 2)))
            return 2
        for f in check(arr, bad, a.max_gap, a.max_jump):
            f["evidence"]["file"] = fn
            findings.append(f)
    code = 1 if any(f["severity"] == "error" for f in findings) else 0
    if a.json:
        print(json.dumps(envelope(findings, code), indent=2))
    else:
        for f in findings:
            print(f"{f['severity'].upper():5} {f['code']:18} {f['evidence']['file']}: {f['message']}")
        if not findings:
            print("OK: no findings")
    return code


if __name__ == "__main__":
    sys.exit(main())
