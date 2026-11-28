"""step1_straight.py - Step 1: straight driving on SCM soil with drawbar pull.

Phases: settle (zero speed) -> ramp -> constant wheel speed = speed / radius.
The drawbar pull (constant rearward force, chassis local frame, at the chassis
centre) is switched on at the end of the settle phase.

Logs at 100 Hz to data/step1/straight_<soil>_pull<N>[_<tag>].csv and prints
true slip, sinkage, measured energy and a PASS/FAIL check.

Usage:  OMP_NUM_THREADS=1 python src/step1_straight.py --soil sand --pull 40
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

from sim_core import SkidSteerSim, WHEEL_NAMES, ROOT

SETTLE_T = 0.5   # s, zero wheel speed, robot settles into the soil
RAMP_T = 0.5     # s, linear ramp of the wheel speed
LOG_HZ = 100


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--soil", required=True, help="soil name in configs/soils.yaml")
    ap.add_argument("--speed", type=float, default=0.5, help="target speed, m/s")
    ap.add_argument("--duration", type=float, default=6.0, help="total sim time, s")
    ap.add_argument("--pull", type=float, default=0.0,
                    help="drawbar pull, N (rearward, chassis frame)")
    ap.add_argument("--tag", default="", help="optional suffix of the CSV name")
    ap.add_argument("--step", type=float, default=1e-3, help="time step, s")
    ap.add_argument("--grid", type=float, default=0.02, help="SCM grid spacing, m")
    args = ap.parse_args()

    sim = SkidSteerSim(args.soil, step=args.step, grid=args.grid)
    r = sim.wheel_radius
    w_target = args.speed / r
    n_steps = int(round(args.duration / sim.step))
    log_every = max(1, int(round(1.0 / (LOG_HZ * sim.step))))

    out_dir = ROOT / "data" / "step1"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"straight_{args.soil}_pull{args.pull:g}"
    if args.tag:
        name += f"_{args.tag}"
    csv_path = out_dir / f"{name}.csv"

    header = (["t", "x", "y", "yaw", "vx", "vy", "wz"]
              + [f"w_{n}" for n in WHEEL_NAMES]
              + [f"tau_{n}" for n in WHEEL_NAMES]
              + ["sinkage", "E_motor", "E_static"])
    rows = []
    wall0 = time.time()
    pull_on = False
    for k in range(n_steps):
        t = sim.time
        if t < SETTLE_T:
            w = 0.0
        else:
            if not pull_on:
                sim.set_external_force(-args.pull, 0.0, 0.0)
                pull_on = True
            w = w_target * min(1.0, (t - SETTLE_T) / RAMP_T)
        sim.set_wheel_speeds(w, w)
        sim.advance()
        if (k + 1) % log_every == 0:
            rows.append([sim.time, *sim.pose(), *sim.body_velocity(),
                         *sim.motor_speeds(), *sim.motor_torques(),
                         sim.sinkage(), sim.energy_motor, sim.energy_static])
    wall = time.time() - wall0

    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows([[f"{v:.6g}" for v in row] for row in rows])

    # ------------------------------------------------------------ evaluation
    # All numbers below are computed from the logged rows (true values).
    col = {h: i for i, h in enumerate(header)}
    drive = [row for row in rows if row[0] > SETTLE_T + 1e-9]
    start = [row for row in rows if row[0] <= SETTLE_T + 1e-9][-1]  # end of settle
    t_half = SETTLE_T + 0.5 * (args.duration - SETTLE_T)
    steady = [row for row in rows if row[0] > t_half + 1e-9]         # last half of driving

    def mean(rws, key):
        return sum(rw[col[key]] for rw in rws) / len(rws)

    vx = mean(steady, "vx")
    omega = sum(mean(steady, f"w_{n}") for n in WHEEL_NAMES) / 4.0
    slip = 1.0 - vx / (omega * r) if abs(omega) > 1e-9 else float("nan")
    sink_mm = 1000.0 * mean(steady, "sinkage")

    # distance = true path length over the driving phase
    dist, prev = 0.0, start
    for row in drive:
        dist += math.hypot(row[col["x"]] - prev[col["x"]], row[col["y"]] - prev[col["y"]])
        prev = row
    e_motor = rows[-1][col["E_motor"]] - start[col["E_motor"]]
    e_static = rows[-1][col["E_static"]] - start[col["E_static"]]
    e_total = e_motor + e_static
    j_per_m = e_total / dist if dist > 1e-6 else float("nan")
    # mean motor power over the steady window (from logged cumulative energy)
    first_steady = [row for row in rows if row[0] <= t_half + 1e-9][-1]
    p_motor = ((rows[-1][col["E_motor"]] - first_steady[col["E_motor"]])
               / (rows[-1][col["t"]] - first_steady[col["t"]]))

    ok = dist > 0.5 and e_total > 0 and (slip > 0.01 if args.pull > 0 else True)

    print(f"soil = {args.soil}   pull = {args.pull:g} N   speed cmd = {args.speed:g} m/s"
          f"   duration = {args.duration:g} s")
    print(f"soil source: {sim.soil['source']}")
    print(f"log: {csv_path.relative_to(ROOT)}  ({len(rows)} rows)")
    print(f"steady window: t in ({t_half:.2f}, {args.duration:.2f}] s (last half of driving phase)")
    print(f"steady speed (true vx)      : {vx:.4f} m/s")
    print(f"slip = 1 - vx/(omega*r)     : {slip:.4f}")
    print(f"sinkage (mean 4 wheels)     : {sink_mm:.2f} mm")
    print(f"distance (true, driving)    : {dist:.3f} m")
    print(f"energy (driving phase)      : {e_total:.2f} J  (motor {e_motor:.2f} + static {e_static:.2f})")
    print(f"energy per true metre       : {j_per_m:.2f} J/m")
    print(f"mean motor power (steady)   : {p_motor:.2f} W")
    print(f"wall time                   : {wall:.1f} s")
    print(f"CHECK: {'PASS' if ok else 'FAIL'}")
    print("RESULT_JSON: " + json.dumps({
        "soil": args.soil, "pull": args.pull, "speed": vx, "slip": slip,
        "sinkage_mm": sink_mm, "distance": dist, "energy": e_total,
        "j_per_m": j_per_m, "power": p_motor, "wall": wall, "pass": bool(ok)}))


if __name__ == "__main__":
    main()
