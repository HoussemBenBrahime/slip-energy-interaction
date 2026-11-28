"""verify_step1.py - verification of Step 1.

Runs step1_straight.py for soils firm / sand / wet x pull 0 / 40 / 80 N in
parallel (one process each, OMP_NUM_THREADS=1, duration 4 s), prints one table
and four automatic checks. Every number comes from the runs' own output.

Usage:  python src/verify_step1.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
SOILS = ["firm", "sand", "wet"]
PULLS = [0, 40, 80]
DURATION = 4


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    procs = {}
    for soil in SOILS:
        for pull in PULLS:
            cmd = [sys.executable, str(SRC / "step1_straight.py"), "--soil", soil,
                   "--pull", str(pull), "--duration", str(DURATION)]
            procs[(soil, pull)] = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    res = {}
    for key, p in procs.items():
        out, _ = p.communicate()
        line = [l for l in out.splitlines() if l.startswith("RESULT_JSON: ")]
        if p.returncode != 0 or not line:
            print(f"RUN FAILED: soil={key[0]} pull={key[1]} (exit {p.returncode})\n{out}")
            continue
        res[key] = json.loads(line[-1][len("RESULT_JSON: "):])

    print(f"{'soil':<6}{'pull_N':>7}{'slip':>9}{'sinkage_mm':>12}{'power_W':>9}"
          f"{'wall_s':>8}  run_check")
    for soil in SOILS:
        for pull in PULLS:
            r = res.get((soil, pull))
            if r is None:
                print(f"{soil:<6}{pull:>7}   RUN FAILED")
                continue
            print(f"{soil:<6}{pull:>7}{r['slip']:>9.4f}{r['sinkage_mm']:>12.2f}"
                  f"{r['power']:>9.2f}{r['wall']:>8.1f}  {'PASS' if r['pass'] else 'FAIL'}")

    if len(res) != len(SOILS) * len(PULLS):
        print("\nCHECKS: FAIL (some runs did not finish)")
        return 1

    def slip(s, p): return res[(s, p)]["slip"]
    def sink(s, p): return res[(s, p)]["sinkage_mm"]
    def power(s, p): return res[(s, p)]["power"]

    checks = [
        ("(a) |slip| < 0.02 at pull 0 for every soil",
         all(abs(slip(s, 0)) < 0.02 for s in SOILS)),
        ("(b) slip increases with pull for every soil",
         all(slip(s, PULLS[i]) < slip(s, PULLS[i + 1])
             for s in SOILS for i in range(len(PULLS) - 1))),
        ("(c) sand sinkage > firm sinkage",
         all(sink("sand", p) > sink("firm", p) for p in PULLS)),
        ("(d) at the same pull, sand power > firm power",
         all(power("sand", p) > power("firm", p) for p in PULLS)),
    ]
    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
