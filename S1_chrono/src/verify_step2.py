"""verify_step2.py - verification of Step 2 (soft-patch field + skid-steer turns).

Runs in parallel (one process each, OMP_NUM_THREADS=1):
  * step2_patch.py once,
  * step2_turn.py for soils firm / sand / wet x radius 1.0, 2.0 m,
  * the same with radius 1e6 (straight reference).
Prints both tables and the automatic checks (a)-(g), and saves
results/figures/step2_patch.png and results/figures/step2_turn_paths.png.
Every number comes from the runs' own output / logged CSVs.

Usage:  python src/verify_step2.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_core import ROOT, WHEEL_NAMES, load_field_config

SRC = Path(__file__).resolve().parent
SOILS = ["firm", "sand", "wet"]
RADII = [1.0, 2.0]
STRAIGHT = 1e6
FIELD = "test_patch"
FIG_DIR = ROOT / "results" / "figures"


def launch(cmd, env):
    return subprocess.Popen([sys.executable] + cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def collect(proc, label):
    out, _ = proc.communicate()
    line = [l for l in out.splitlines() if l.startswith("RESULT_JSON: ")]
    if proc.returncode != 0 or not line:
        print(f"RUN FAILED: {label} (exit {proc.returncode})\n{out}")
        return None
    return json.loads(line[-1][len("RESULT_JSON: "):])


def plot_patch(patch):
    d = pd.read_csv(patch["csv"])
    power = sum(np.maximum(0.0, d[f"tau_{n}"] * d[f"w_{n}"]) for n in WHEEL_NAMES)
    field = load_field_config(FIELD)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(d.x, 1000.0 * d.sinkage, lw=1.0)
    axes[0].set_ylabel("sinkage, mean 4 wheels [mm]")
    axes[1].plot(d.x, power, lw=0.6, alpha=0.5, label="instantaneous (100 Hz)")
    axes[1].plot(d.x, power.rolling(100, center=True).mean(), lw=1.5, label="1 s moving mean")
    axes[1].set_ylabel("motor power [W]")
    axes[1].set_xlabel("true x of chassis [m]")
    axes[1].legend()
    for ax in axes:
        for i, (x0, x1, _, _, soil) in enumerate(field["patches"]):
            ax.axvspan(x0, x1, color="orange", alpha=0.2,
                       label=f"{soil} patch" if ax is axes[0] and i == 0 else None)
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title(f"Step 2: field '{FIELD}' (background {field['background']}), "
                      f"pull {patch['pull']:g} N")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "step2_patch.png", dpi=150)
    plt.close(fig)


def plot_turns(turns):
    fig, axes = plt.subplots(1, len(SOILS), figsize=(5 * len(SOILS), 5), sharex=True, sharey=True)
    colors = {1.0: "C0", 2.0: "C1", STRAIGHT: "C2"}
    th = np.linspace(0, 2 * np.pi, 400)
    for ax, soil in zip(axes, SOILS):
        for rad in RADII + [STRAIGHT]:
            res = turns[(soil, rad)]
            d = pd.read_csv(res["csv"])
            x0, y0 = res["start"]
            lab = "straight" if rad == STRAIGHT else f"R = {rad:g} m"
            ax.plot(d.x, d.y, color=colors[rad], lw=1.5, label=f"true path, {lab}")
            if rad == STRAIGHT:
                ax.plot([x0, x0 + 6], [y0, y0], color=colors[rad], ls="--", lw=1.0,
                        label="commanded, straight")
            else:
                ax.plot(x0 + rad * np.sin(th), y0 + rad * (1 - np.cos(th)),
                        color=colors[rad], ls="--", lw=1.0, label=f"commanded, {lab}")
        ax.set_title(soil)
        ax.set_xlabel("x [m]")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("y [m]")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Step 2: true x-y paths of the skid-steer turns (dashed = commanded, no-slip)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "step2_turn_paths.png", dpi=150)
    plt.close(fig)


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    p_patch = launch([str(SRC / "step2_patch.py"), "--field", FIELD], env)
    p_turn = {(s, rad): launch([str(SRC / "step2_turn.py"), "--soil", s,
                                "--radius", str(rad)], env)
              for s in SOILS for rad in RADII + [STRAIGHT]}
    patch = collect(p_patch, "patch")
    turns = {k: collect(p, f"turn soil={k[0]} radius={k[1]:g}") for k, p in p_turn.items()}

    # ---------------------------------------------------------- patch table
    print(f"PATCH RUN: field '{FIELD}', straight, pull 40 N, 0.5 m/s")
    if patch is not None:
        print(f"reached x_end: {patch['reached']}   wall time: {patch['wall']:.1f} s")
        print(f"{'zone':<10}{'soil':<8}{'time_s':>7}{'sinkage_mm':>12}{'slip':>9}{'power_W':>9}")
        for name in ("before", "in_patch", "after"):
            z = patch["zones"][name]
            if z is None:
                print(f"{name:<10}NO DATA")
                continue
            print(f"{name:<10}{'+'.join(z['soil']):<8}{z['duration']:>7.2f}"
                  f"{z['sinkage_mm']:>12.2f}{z['slip']:>9.4f}{z['power']:>9.2f}")

    # ---------------------------------------------------------- turn table
    print("\nTURN RUNS: speed 0.4 m/s, pull 0 N, 12 s, statistics over the last 6 s "
          "(left turn: left = inner, right = outer)")
    print(f"{'soil':<6}{'R_cmd_m':>9}{'chi':>8}{'R_true_m':>10}{'vx':>8}{'wz':>9}"
          f"{'slip_in':>9}{'slip_out':>10}{'sink_mm':>9}{'power_W':>9}{'wall_s':>8}  on_terrain")
    for s in SOILS:
        for rad in RADII + [STRAIGHT]:
            t = turns[(s, rad)]
            if t is None:
                print(f"{s:<6}{rad:>9g}   RUN FAILED")
                continue
            chi = "-" if t["chi"] is None else f"{t['chi']:.4f}"
            rtrue = "-" if t["true_radius"] is None else f"{t['true_radius']:.3f}"
            print(f"{s:<6}{rad:>9g}{chi:>8}{rtrue:>10}{t['vx']:>8.4f}{t['wz']:>9.4f}"
                  f"{t['slip_left']:>9.4f}{t['slip_right']:>10.4f}{t['sinkage_mm']:>9.2f}"
                  f"{t['power']:>9.2f}{t['wall']:>8.1f}  {t['inside']}")

    if patch is None or any(v is None for v in turns.values()) \
            or any(z is None for z in patch["zones"].values()):
        print("\nALL CHECKS: FAIL (some runs did not finish or a zone has no data)")
        return 1

    # ---------------------------------------------------------- figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_patch(patch)
    plot_turns(turns)
    print("\nfigures: results/figures/step2_patch.png, results/figures/step2_turn_paths.png")

    # ---------------------------------------------------------- checks
    zb, zp, za = (patch["zones"][k] for k in ("before", "in_patch", "after"))

    def T(s, rad):
        return turns[(s, rad)]

    def straight_slip(s):   # mean of the two sides of the straight run
        return 0.5 * (T(s, STRAIGHT)["slip_left"] + T(s, STRAIGHT)["slip_right"])

    checks = [
        ("(a) patch: sinkage in patch > 3 x sinkage before patch",
         zp["sinkage_mm"] > 3.0 * zb["sinkage_mm"]),
        ("(b) patch: power in patch > power before patch",
         zp["power"] > zb["power"]),
        ("(c) patch: sinkage after patch within 30 % of before patch",
         abs(za["sinkage_mm"] - zb["sinkage_mm"]) <= 0.30 * zb["sinkage_mm"]),
        ("(d) turns: chi > 1.0 for every soil and radius",
         all(T(s, rad)["chi"] > 1.0 for s in SOILS for rad in RADII)),
        ("(e) turns: |outer-side slip| at radius 1.0 > |slip| of the straight run, every soil",
         all(abs(T(s, 1.0)["slip_right"]) > abs(straight_slip(s)) for s in SOILS)),
        ("(f) turns: power at radius 1.0 > power straight, every soil",
         all(T(s, 1.0)["power"] > T(s, STRAIGHT)["power"] for s in SOILS)),
        ("(g) turns: chi at radius 1.0 >= chi at radius 2.0 - 0.05, every soil",
         all(T(s, 1.0)["chi"] >= T(s, 2.0)["chi"] - 0.05 for s in SOILS)),
    ]
    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
