"""compare_steps123.py - key numbers of steps 1-3, unpatched vs patched SCM.

Report only. Reads the printed outputs of verify_step1.py,
diag_step1_steady.py, diag_step1_convergence.py, verify_step2.py and
verify_step3.py saved in
  logs/steps123_unpatched/   (conda PyChrono 10.0.0, env chrono)
  logs/steps123_patched/     (patched-v2 build, env chrono_patched2)
(same code and configs in both) and prints them side by side. No number is
computed here except the differences.

Usage:  python src/compare_steps123.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = {"unpatched": ROOT / "logs" / "steps123_unpatched", "patched": ROOT / "logs" / "steps123_patched"}


def lines(tag, name):
    return (DIRS[tag] / f"{name}.txt").read_text().splitlines()


def step1(tag):
    out = {}
    for l in lines(tag, "verify_step1"):
        p = l.split()
        if len(p) == 7 and p[0] in ("firm", "sand", "wet"):
            out[(p[0], int(p[1]))] = dict(slip=float(p[2]), sink=float(p[3]), power=float(p[4]))
    return out


def steady(tag):
    out, osc = {}, {}
    for l in lines(tag, "diag_step1_steady"):
        p = l.split()
        if len(p) == 9 and p[0] in ("sand", "wet"):
            out[p[0]] = dict(slip=float(p[1]), slip_std=float(p[2]), vx_std=float(p[4]))
        if len(p) == 5 and p[0] in ("sand", "wet") and p[0] not in osc:      # strongest period
            osc[p[0]] = dict(period=float(p[1]), amp=float(p[3]), dist=float(p[4]))
    return out, osc


def convergence(tag):
    out = {}
    for l in lines(tag, "diag_step1_convergence"):
        p = l.split()
        if len(p) == 9 and p[0] in ("sand", "wet"):
            out[(p[0], p[1])] = dict(slip=float(p[4]), slip_std=float(p[5]), power=float(p[6]),
                                     sink=float(p[7]))
    return out


def step2(tag):
    zones, turns = {}, {}
    for l in lines(tag, "verify_step2"):
        p = l.split()
        if len(p) == 6 and p[0] in ("before", "in_patch", "after"):
            zones[p[0]] = dict(soil=p[1], sink=float(p[3]), slip=float(p[4]), power=float(p[5]))
        if len(p) == 12 and p[0] in ("firm", "sand", "wet"):
            f = lambda s: float("nan") if s == "-" else float(s)
            turns[(p[0], p[1])] = dict(chi=f(p[2]), slip_in=float(p[6]), slip_out=float(p[7]),
                                       sink=float(p[8]), power=float(p[9]))
    return zones, turns


def step3(tag):
    txt = "\n".join(lines(tag, "verify_step3"))
    g = lambda pat: float(re.search(pat, txt).group(1))
    return {"true final heading [deg]": g(r"true final heading = ([-\d.]+) deg"),
            "gyro heading error [deg]": g(r"gyro-integrated = [-\d.]+ deg, error = ([-+\d.]+) deg"),
            "encoder-only heading error [deg]": g(r"encoder-only heading = [-\d.]+ deg, error = ([-+\d.]+) deg"),
            "true path length [m]": g(r"true path length = ([\d.]+) m"),
            "DR end error, encoders only [m]": g(r"encoders only\s+: end-position error = ([\d.]+) m"),
            "DR end error, encoders + gyro [m]": g(r"encoders \+ gyro\s+: end-position error = ([\d.]+) m"),
            "straight sand 40 N: meas vs true wheel speed [%]": g(r"difference = ([-+\d.]+) %")}


def main():
    U, P = "unpatched", "patched"
    print("KEY NUMBERS OF STEPS 1-3: unpatched (conda 10.0.0) vs patched (patched-v2 10.0.0)")
    print("columns: unpatched | patched | patched - unpatched")

    a, b = step1(U), step1(P)
    print("\nSTEP 1 straight, 0.5 m/s, 4 s (verify_step1.py)")
    print(f"{'soil':<6}{'pull_N':>7} |{'slip':^26}|{'sinkage_mm':^26}|{'power_W':^26}")
    for k in a:
        print(f"{k[0]:<6}{k[1]:>7} |" + "|".join(
            f"{a[k][q]:>8.{d}f}{b[k][q]:>8.{d}f}{b[k][q] - a[k][q]:>+9.{d}f} "
            for q, d in (("slip", 4), ("sink", 2), ("power", 2))))

    (a, ao), (b, bo) = steady(U), steady(P)
    print("\nSTEP 1b steadiness, pull 40 N, 0.5 m/s, last 6 s of 12 s (diag_step1_steady.py)")
    print(f"{'soil':<6} |{'slip_mean':^26}|{'slip_std':^26}|{'vx_std_m/s':^26}")
    for k in a:
        print(f"{k:<6} |" + "|".join(
            f"{a[k][q]:>8.4f}{b[k][q]:>8.4f}{b[k][q] - a[k][q]:>+9.4f} "
            for q in ("slip", "slip_std", "vx_std")))
    print(f"{'soil':<6} | strongest vx oscillation: period_s, amplitude_m/s, distance_per_period_m")
    for k in ao:
        print(f"{k:<6} | unpatched {ao[k]['period']:.3f} s, {ao[k]['amp']:.4f}, {ao[k]['dist']:.3f} m"
              f"   patched {bo[k]['period']:.3f} s, {bo[k]['amp']:.4f}, {bo[k]['dist']:.3f} m")

    a, b = convergence(U), convergence(P)
    print("\nSTEP 1b convergence, pull 40 N, last 5 s of 10 s (diag_step1_convergence.py)")
    print(f"{'soil':<6}{'setting':<9} |{'slip':^26}|{'slip_std':^26}|{'power_W':^26}")
    for k in a:
        print(f"{k[0]:<6}{k[1]:<9} |" + "|".join(
            f"{a[k][q]:>8.{d}f}{b[k][q]:>8.{d}f}{b[k][q] - a[k][q]:>+9.{d}f} "
            for q, d in (("slip", 4), ("slip_std", 4), ("power", 2))))

    (az, at), (bz, bt) = step2(U), step2(P)
    print("\nSTEP 2 patch run, pull 40 N, 0.5 m/s (verify_step2.py)")
    print(f"{'zone':<9}{'soil':<6} |{'slip':^26}|{'sinkage_mm':^26}|{'power_W':^26}")
    for k in az:
        print(f"{k:<9}{az[k]['soil']:<6} |" + "|".join(
            f"{az[k][q]:>8.{d}f}{bz[k][q]:>8.{d}f}{bz[k][q] - az[k][q]:>+9.{d}f} "
            for q, d in (("slip", 4), ("sink", 2), ("power", 2))))
    print("\nSTEP 2 turns, 0.4 m/s, pull 0 N, last 6 s of 12 s (verify_step2.py)")
    print(f"{'soil':<6}{'R_cmd':>6} |{'chi':^26}|{'slip_in':^26}|{'slip_out':^26}|{'power_W':^26}")
    for k in at:
        print(f"{k[0]:<6}{k[1]:>6} |" + "|".join(
            f"{at[k][q]:>8.{d}f}{bt[k][q]:>8.{d}f}{bt[k][q] - at[k][q]:>+9.{d}f} "
            for q, d in (("chi", 4), ("slip_in", 4), ("slip_out", 4), ("power", 2))))

    a, b = step3(U), step3(P)
    print("\nSTEP 3 turn firm R = 1 m, 12 s, drawbar 40 N; straight sand (verify_step3.py)")
    print(f"{'quantity':<50}{'unpatched':>10}{'patched':>10}{'difference':>12}")
    for k in a:
        print(f"{k:<50}{a[k]:>10.3f}{b[k]:>10.3f}{b[k] - a[k]:>+12.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
