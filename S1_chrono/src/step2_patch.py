"""step2_patch.py - Step 2A: straight drive across a field with a soft patch.

Starts at x = x_start, settles, ramps, then drives straight at constant wheel
speed with a drawbar pull until the TRUE chassis x reaches x_end. Logs at
100 Hz to data/step2/patch_<field>[_<tag>].csv (step-1 columns plus
soil_under_robot) and prints mean sinkage, slip and motor power in three
zones defined on the TRUE x of the chassis.

Usage:  OMP_NUM_THREADS=1 python src/step2_patch.py
"""

import argparse
import csv
import json
import time

from sim_core import SkidSteerSim, WHEEL_NAMES, ROOT

SETTLE_T = 0.5   # s, zero wheel speed
RAMP_T = 0.5     # s, linear ramp of the wheel speed
LOG_HZ = 100

# Zones on the true chassis x [m]: (name, x_low, x_high)
ZONES = [("before", -float("inf"), -1.5),
         ("in_patch", -0.7, 0.7),
         ("after", 1.5, float("inf"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--field", default="test_patch", help="field in configs/field.yaml")
    ap.add_argument("--speed", type=float, default=0.5, help="target speed, m/s")
    ap.add_argument("--pull", type=float, default=40.0, help="drawbar pull, N")
    ap.add_argument("--x-start", type=float, default=-4.0)
    ap.add_argument("--x-end", type=float, default=4.0)
    ap.add_argument("--max-time", type=float, default=60.0, help="safety stop, s")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    sim = SkidSteerSim(None, field=args.field, start_xy=(args.x_start, 0.0))
    r = sim.wheel_radius
    w_target = args.speed / r
    log_every = max(1, int(round(1.0 / (LOG_HZ * sim.step))))

    header = (["t", "x", "y", "yaw", "vx", "vy", "wz"]
              + [f"w_{n}" for n in WHEEL_NAMES]
              + [f"tau_{n}" for n in WHEEL_NAMES]
              + ["sinkage", "E_motor", "E_static", "soil_under_robot"])
    col = {h: i for i, h in enumerate(header)}
    rows = []
    wall0 = time.time()
    pull_on = False
    k = 0
    reached = False
    while sim.time < args.max_time:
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
        k += 1
        if k % log_every == 0:
            x, y, yaw = sim.pose()
            rows.append([sim.time, x, y, yaw, *sim.body_velocity(),
                         *sim.motor_speeds(), *sim.motor_torques(),
                         sim.sinkage(), sim.energy_motor, sim.energy_static,
                         sim.soil_at(x, y)])
            if x >= args.x_end:
                reached = True
                break
    wall = time.time() - wall0

    out_dir = ROOT / "data" / "step2"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / (f"patch_{args.field}" + (f"_{args.tag}" if args.tag else "") + ".csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in row]
                      for row in rows])

    # ------------------------------------------------------------ evaluation
    # From the logged rows only. Zones exclude the settle and ramp phases.
    dt_log = log_every * sim.step
    zones = {}
    for name, lo, hi in ZONES:
        idx = [i for i, row in enumerate(rows)
               if lo < row[col["x"]] < hi and row[0] > SETTLE_T + RAMP_T + 1e-9]
        if len(idx) < 2:
            zones[name] = None
            continue
        z = [rows[i] for i in idx]
        vx = sum(row[col["vx"]] for row in z) / len(z)
        om = sum(row[col[f"w_{n}"]] for row in z for n in WHEEL_NAMES) / (4 * len(z))
        prev = rows[idx[0] - 1]   # sample just before the zone (energy baseline)
        zones[name] = {
            "duration": len(z) * dt_log,
            "soil": sorted({row[col["soil_under_robot"]] for row in z}),
            "sinkage_mm": 1000.0 * sum(row[col["sinkage"]] for row in z) / len(z),
            "slip": 1.0 - vx / (om * r),
            "power": (z[-1][col["E_motor"]] - prev[col["E_motor"]]) / (z[-1][0] - prev[0]),
        }

    print(f"field = {args.field}   pull = {args.pull:g} N   speed cmd = {args.speed:g} m/s"
          f"   x: {args.x_start:g} -> {args.x_end:g} m")
    print(f"log: {csv_path.relative_to(ROOT)}  ({len(rows)} rows)")
    print(f"reached x_end: {reached}   sim time = {sim.time:.2f} s   wall time = {wall:.1f} s")
    print(f"{'zone':<10}{'x_range':<18}{'soil':<8}{'time_s':>7}{'sinkage_mm':>12}"
          f"{'slip':>9}{'power_W':>9}")
    for name, lo, hi in ZONES:
        z = zones[name]
        rng = f"{lo:g} < x < {hi:g}"
        if z is None:
            print(f"{name:<10}{rng:<18}NO DATA")
            continue
        print(f"{name:<10}{rng:<18}{'+'.join(z['soil']):<8}{z['duration']:>7.2f}"
              f"{z['sinkage_mm']:>12.2f}{z['slip']:>9.4f}{z['power']:>9.2f}")
    print("RESULT_JSON: " + json.dumps({
        "field": args.field, "pull": args.pull, "reached": reached,
        "wall": wall, "csv": str(csv_path), "zones": zones}))


if __name__ == "__main__":
    main()
