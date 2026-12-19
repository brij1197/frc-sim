#!/usr/bin/env python3
"""Compare a run's diagnostics log against the golden baseline.

Only the `t= KE= ME= Bmax= n=[lo,hi]` lines are compared. The final
`done:` line holds wall-clock time and is ignored.

Usage:
  check_golden.py --exact golden/baseline_diag.txt run.txt
  check_golden.py --tol 0.01 golden/baseline_diag.txt run.txt
"""

import argparse
import re
import sys

LINE = re.compile(
    r"t=\s*([-\d.eE+]+)\s+KE=\s*([-\d.eE+]+)\s+ME=\s*([-\d.eE+]+)\s+"
    r"Bmax=\s*([-\d.eE+]+)\s+n=\[\s*([-\d.eE+]+),\s*([-\d.eE+]+)\]"
)
FIELDS = ["t", "KE", "ME", "Bmax", "nmin", "nmax"]


def parse(path):
    rows = []
    with open(path) as f:
        for raw in f:
            m = LINE.search(raw)
            if m:
                rows.append((raw.strip(), [float(x) for x in m.groups()]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--exact", action="store_true", help="every printed number must match exactly"
    )
    mode.add_argument(
        "--tol", type=float, help="max relative difference allowed, e.g. 0.01 for 1%%"
    )
    ap.add_argument("golden")
    ap.add_argument("run")
    a = ap.parse_args()

    g, r = parse(a.golden), parse(a.run)
    if not g:
        sys.exit(f"FAIL: no diagnostic lines found in {a.golden}")
    if len(g) != len(r):
        sys.exit(f"FAIL: {len(g)} diagnostic lines in golden, {len(r)} in run")

    failures = 0
    worst = 0.0
    for i, ((gline, gv), (rline, rv)) in enumerate(zip(g, r)):
        if a.exact:
            if gline != rline:
                failures += 1
                print(f"line {i}:\n  golden: {gline}\n  run:    {rline}")
            continue
        for name, x, y in zip(FIELDS, gv, rv):
            rel = abs(x - y) / max(abs(x), 1e-12)
            worst = max(worst, rel)
            if rel > a.tol:
                failures += 1
                print(f"line {i} {name}: golden={x} run={y} rel={rel:.3e}")

    if failures:
        sys.exit(f"FAIL: {failures} mismatch(es)")
    if a.exact:
        print(f"PASS: {len(g)} lines identical")
    else:
        print(f"PASS: {len(g)} lines, worst relative difference {worst:.3e}")


if __name__ == "__main__":
    main()
