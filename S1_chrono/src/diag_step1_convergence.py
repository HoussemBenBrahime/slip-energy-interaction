"""diag_step1_convergence.py - Step 1b diagnostic: time-step / grid convergence.

For sand and wet at pull 40 N, duration 10 s, runs three settings in parallel:
    base     step 1e-3, grid 0.02
    fine_dt  step 5e-4, grid 0.02
    fine_dx  step 1e-3, grid 0.01
From the logged CSVs, over the last 5 s: slip mean and std (100 Hz samples),
mean motor power (from logged E_motor), mean sinkage. Prints a table and
automatic checks per soil.

Usage:  python src/diag_step1_convergence.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from sim_core import ROOT, load_robot_config

SRC = Path(__file__).resolve().parent
SOILS = ["sand", "wet"]
SETTINGS = {"base": (1e-3, 0.02), "fine_dt": (5e-4, 0.02), "fine_dx": (1e-3, 0.01)}
PULL, DURATION, LAST = 40, 10, 5.0


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    procs = {}
    for soil in SOILS:
        for name, (step, grid) in SETTINGS.items():
            cmd = [sys.executable, str(SRC / "step1_straight.py"), "--soil", soil,
                   "--pull", str(PULL), "--duration", str(DURATION),
                   "--step", str(step), "--grid", str(grid), "--tag", f"conv_{name}"]
            procs[(soil, name)] = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    r = float(load_robot_config()["wheel"]["radius"])
    res = {}
    for (soil, name), p in procs.items():
        out, _ = p.communicate()
        line = [l for l in out.splitlines() if l.startswith("RESULT_JSON: ")]
        if p.returncode != 0 or not line:
            print(f"RUN FAILED: soil={soil} setting={name} (exit {p.returncode})\n{out}")
            continue
        wall = json.loads(line[-1][len("RESULT_JSON: "):])["wall"]
        d = pd.read_csv(ROOT / "data" / "step1" / f"straight_{soil}_pull{PULL}_conv_{name}.csv")
        e = d[d.t > DURATION - LAST + 1e-9]
        e0 = d[d.t <= DURATION - LAST + 1e-9].iloc[-1]
        w = e[["w_FL", "w_RL", "w_FR", "w_RR"]].mean(axis=1)
        slip = 1.0 - e.vx / (w * r)
        res[(soil, name)] = dict(
            slip=slip.mean(), slip_std=slip.std(),
            power=(e.E_motor.iloc[-1] - e0.E_motor) / (e.t.iloc[-1] - e0.t),
            sink=1000.0 * e.sinkage.mean(), wall=wall)

    print(f"Convergence check: pull {PULL} N, duration {DURATION} s, statistics over last {LAST:g} s")
    print(f"{'soil':<6}{'setting':<9}{'step':>8}{'grid':>6}{'slip':>9}{'slip_std':>10}"
          f"{'power_W':>9}{'sinkage_mm':>12}{'wall_s':>8}")
    for soil in SOILS:
        for name, (step, grid) in SETTINGS.items():
            x = res.get((soil, name))
            if x is None:
                print(f"{soil:<6}{name:<9}  RUN FAILED")
                continue
            print(f"{soil:<6}{name:<9}{step:>8g}{grid:>6g}{x['slip']:>9.4f}{x['slip_std']:>10.4f}"
                  f"{x['power']:>9.2f}{x['sink']:>12.2f}{x['wall']:>8.1f}")

    if len(res) != len(SOILS) * len(SETTINGS):
        print("\nALL CHECKS: FAIL (some runs did not finish)")
        return 1

    print()
    all_ok = True
    for soil in SOILS:
        b, ft, fx = (res[(soil, n)] for n in ("base", "fine_dt", "fine_dx"))
        d_dt, d_dx = ft["slip"] - b["slip"], fx["slip"] - b["slip"]
        p_dt, p_dx = ft["power"] / b["power"] - 1.0, fx["power"] / b["power"] - 1.0
        checks = [
            (f"(a) |slip(fine_dt) - slip(base)| < 0.02   [diff = {d_dt:+.4f}]", abs(d_dt) < 0.02),
            (f"(b) |slip(fine_dx) - slip(base)| < 0.02   [diff = {d_dx:+.4f}]", abs(d_dx) < 0.02),
            (f"(c) power within 10 % of base, both fine  [fine_dt {100 * p_dt:+.1f} %, "
             f"fine_dx {100 * p_dx:+.1f} %]", abs(p_dt) < 0.10 and abs(p_dx) < 0.10),
        ]
        for text, ok in checks:
            all_ok &= ok
            print(f"{'PASS' if ok else 'FAIL'}  {soil:<5} {text}")
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
