"""diag_contact_length.py - report-only: contact-patch length of each wheel.

Same runs as diag_scm_shear.py (sand, 0.4 m/s, drawbar 60 N, 14 s, statistics
for t > 4 s), for
  in_rut      wheelbase 0.36 m, rear offset 0     (rear wheels in the front ruts)
  out_of_rut  wheelbase 0.36 m, rear offset 0.12 m
Every 10 ms the SCM nodes under each wheel (box of the wheel footprint,
x in [x_w - r - grid, x_w + r + grid], y over the wheel width) are read with
SCMTerrain.GetNodeInfo; a node is LOADED when sigma > 0. Per wheel:
  l_extent   (max - min) x of the loaded nodes            [m]
  l_columns  number of loaded grid columns * grid spacing [m]
             (= l_extent + one grid cell when the loaded columns are contiguous;
             with nodes every 0.02 m, l_extent underestimates a length l by one
             cell on average, l_columns does not)
  sinkage    TRUE sinkage under the wheel centre          [m]
Then the Janosi factor of the rear wheels,
  f = 1 - K / (i l) * (1 - exp(-i l / K)),
with K = janosi of the soil (configs/soils.yaml), i = measured slip of the run
and l = measured contact length. Nothing is checked; ground truth is used for
this diagnostic only.

Usage:  python src/diag_contact_length.py [--json results/tables/<name>.json]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import math
import multiprocessing as mp
import sys

import numpy as np

from diag_scm_shear import SOIL, SPEED, PULL, DURATION, T_STATS, SETTLE_T, RAMP_T

CASES = [("in_rut", 0.36, 0.0), ("out_of_rut", 0.36, 0.12)]
WHEELS = ["FL", "RL", "FR", "RR"]


def run_case(case):
    import pychrono as chrono
    from sim_core import SkidSteerSim
    name, wheelbase, rear_offset = case
    sim = SkidSteerSim(SOIL, terrain_size=(10, 3), start_xy=(-4, 0),
                       wheelbase=wheelbase, rear_offset=rear_offset)
    r, g, half_w = sim.wheel_radius, sim.grid, sim.wheel_width / 2.0
    w_target = SPEED / r
    vx, om = [], []
    ext, cols, sink = [], [], []
    pull_on = False
    for k in range(int(round(DURATION / sim.step))):
        ts = sim.time
        if ts < SETTLE_T:
            w = 0.0
        else:
            if not pull_on:
                sim.set_drawbar(PULL)
                pull_on = True
            w = w_target * min(1.0, (ts - SETTLE_T) / RAMP_T)
        sim.set_wheel_speeds(w, w)
        sim.advance()
        if (k + 1) % 10 == 0 and sim.time > T_STATS + 1e-9:
            vx.append(sim.body_velocity()[0])
            om.append(float(np.mean(sim.motor_speeds())))
            sink.append(sim.wheel_sinkages())
            e_row, c_row = [], []
            for wheel in sim.wheels:
                p = wheel.GetPos()
                i0, i1 = math.floor((p.x - r) / g) - 1, math.ceil((p.x + r) / g) + 1
                j0, j1 = math.ceil((p.y - half_w) / g), math.floor((p.y + half_w) / g)
                loaded = [i for i in range(i0, i1 + 1)
                          if any(sim.terrain.GetNodeInfo(chrono.ChVector3d(i * g, j * g, 0.0)).sigma > 0
                                 for j in range(j0, j1 + 1))]
                e_row.append((max(loaded) - min(loaded)) * g if loaded else 0.0)
                c_row.append(len(loaded) * g)
            ext.append(e_row)
            cols.append(c_row)
    vx, om = np.array(vx), np.array(om)
    ext, cols, sink = np.array(ext).mean(0), np.array(cols).mean(0), np.array(sink).mean(0)
    return {"case": name, "rear_offset": rear_offset, "samples": len(vx),
            "slip": float(1.0 - vx.mean() / (om.mean() * r)),
            "l_extent": dict(zip(WHEELS, map(float, ext))),
            "l_columns": dict(zip(WHEELS, map(float, cols))),
            "sinkage": dict(zip(WHEELS, map(float, sink)))}


def janosi_factor(slip, length, k):
    x = slip * length / k
    return 1.0 - (1.0 - math.exp(-x)) / x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    from sim_core import load_soil_config
    from logger import chrono_build_info
    k = float(load_soil_config(SOIL)["janosi"])
    with mp.get_context("spawn").Pool(len(CASES)) as pool:
        res = {r["case"]: r for r in pool.map(run_case, CASES)}
    b = chrono_build_info()
    print(f"chrono_build = {b['chrono_build']}, patch compiled in = {b['chrono_patch_sha256']}")
    print(f"contact-patch length: {SOIL}, {SPEED} m/s, drawbar {PULL:g} N, {DURATION:g} s, "
          f"mean for t > {T_STATS:g} s ({res['in_rut']['samples']} samples), REPORT ONLY")
    print(f"\n{'case':<12}{'slip':>8}  {'wheel':<6}{'l_extent_m':>11}{'l_columns_m':>13}{'sinkage_m':>11}")
    for name, _, _ in CASES:
        r = res[name]
        for wn in WHEELS:
            print(f"{name:<12}{r['slip']:>8.4f}  {wn:<6}{r['l_extent'][wn]:>11.4f}"
                  f"{r['l_columns'][wn]:>13.4f}{r['sinkage'][wn]:>11.4f}")
    print(f"\nfront = mean(FL, FR), rear = mean(RL, RR); Janosi factor "
          f"f = 1 - K/(i l) (1 - exp(-i l/K)), K = {k:g} m, i = slip of the run")
    print(f"{'case':<12}{'slip':>8}  {'axle':<6}{'l_extent_m':>11}{'l_columns_m':>13}{'sinkage_m':>11}"
          f"{'f(l_extent)':>13}{'f(l_columns)':>14}")
    for name, _, _ in CASES:
        r = res[name]
        r["axle"] = {}
        for axle, ws in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
            le = float(np.mean([r["l_extent"][w] for w in ws]))
            lc = float(np.mean([r["l_columns"][w] for w in ws]))
            sk = float(np.mean([r["sinkage"][w] for w in ws]))
            fe, fc = janosi_factor(r["slip"], le, k), janosi_factor(r["slip"], lc, k)
            r["axle"][axle] = {"l_extent": le, "l_columns": lc, "sinkage": sk,
                               "f_extent": fe, "f_columns": fc}
            print(f"{name:<12}{r['slip']:>8.4f}  {axle:<6}{le:>11.4f}{lc:>13.4f}{sk:>11.4f}"
                  f"{fe:>13.4f}{fc:>14.4f}")
    a, o = res["in_rut"]["axle"]["rear"], res["out_of_rut"]["axle"]["rear"]
    s_in, s_out = res["in_rut"]["slip"], res["out_of_rut"]["slip"]
    print(f"\nrear wheels, in rut vs out of rut: l_columns {a['l_columns']:.4f} vs {o['l_columns']:.4f} m; "
          f"slip {s_in:.4f} vs {s_out:.4f}")
    print("Janosi factor of the rear wheels at the OUT-OF-RUT slip with the IN-RUT length "
          f"(l_columns): {janosi_factor(s_out, a['l_columns'], k):.4f}  "
          f"(out of rut: {o['f_columns']:.4f}; in rut at its own slip: {a['f_columns']:.4f})")
    if args.json:
        json.dump({"janosi_K": k, "build": b, **res}, open(args.json, "w"), indent=1)
        print(f"\nresults written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
