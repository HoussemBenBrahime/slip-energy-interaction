"""step2_turn.py - Step 2B: skid-steer turning on uniform SCM soil.

Wheel commands come from the no-slip kinematic model (left turn for radius > 0):
    yaw_cmd = speed / radius
    w_left  = (speed - yaw_cmd * track / 2) / r
    w_right = (speed + yaw_cmd * track / 2) / r
Phases: settle 0.5 s, ramp 0.5 s (both sides ramp together, so the commanded
radius is constant), then constant commands. radius = 1e6 gives a straight
reference run.

Logs at 100 Hz to data/step2/turn_<soil>_R<radius>_pull<N>[_<tag>].csv and,
over the last 6 s, computes from the TRUE motion:
    chi         = commanded yaw rate / true yaw rate
    slip_side   = 1 - v_side / (w_side * r),  v_left = vx - wz*track/2,
                                              v_right = vx + wz*track/2
    true radius = vx / wz
    mean motor power

Usage:  OMP_NUM_THREADS=1 python src/step2_turn.py --soil sand --radius 1.0
"""

import argparse
import csv
import json
import time

from sim_core import SkidSteerSim, WHEEL_NAMES, ROOT

SETTLE_T = 0.5
RAMP_T = 0.5
LOG_HZ = 100
EVAL_T = 6.0           # s, statistics over the last EVAL_T seconds
STRAIGHT_RADIUS = 1e5  # |radius| above this is treated as a straight run


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--soil", required=True)
    ap.add_argument("--speed", type=float, default=0.4, help="m/s")
    ap.add_argument("--radius", type=float, required=True, help="m (1e6 = straight)")
    ap.add_argument("--duration", type=float, default=12.0, help="total sim time, s")
    ap.add_argument("--pull", type=float, default=0.0, help="drawbar pull, N")
    ap.add_argument("--terrain", type=float, nargs=2, default=[14.0, 12.0],
                    help="terrain size x y, m (centred at 0,0)")
    ap.add_argument("--start", type=float, nargs=2, default=[-3.0, -3.0],
                    help="start x y, m (heading +x)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    sim = SkidSteerSim(args.soil, terrain_size=tuple(args.terrain),
                       start_xy=tuple(args.start))
    r, track = sim.wheel_radius, sim.track
    yaw_cmd = args.speed / args.radius
    w_left = (args.speed - yaw_cmd * track / 2.0) / r
    w_right = (args.speed + yaw_cmd * track / 2.0) / r
    n_steps = int(round(args.duration / sim.step))
    log_every = max(1, int(round(1.0 / (LOG_HZ * sim.step))))

    header = (["t", "x", "y", "yaw", "vx", "vy", "wz"]
              + [f"w_{n}" for n in WHEEL_NAMES]
              + [f"tau_{n}" for n in WHEEL_NAMES]
              + ["sinkage", "E_motor", "E_static"])
    col = {h: i for i, h in enumerate(header)}
    rows = []
    wall0 = time.time()
    pull_on = False
    clipped = False
    for k in range(n_steps):
        t = sim.time
        if t < SETTLE_T:
            f = 0.0
        else:
            if not pull_on:
                sim.set_external_force(-args.pull, 0.0, 0.0)
                pull_on = True
            f = min(1.0, (t - SETTLE_T) / RAMP_T)
        wl, wr = sim.set_wheel_speeds(f * w_left, f * w_right)
        clipped |= (wl != f * w_left) or (wr != f * w_right)
        sim.advance()
        if (k + 1) % log_every == 0:
            rows.append([sim.time, *sim.pose(), *sim.body_velocity(),
                         *sim.motor_speeds(), *sim.motor_torques(),
                         sim.sinkage(), sim.energy_motor, sim.energy_static])
    wall = time.time() - wall0

    out_dir = ROOT / "data" / "step2"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"turn_{args.soil}_R{args.radius:g}_pull{args.pull:g}"
    if args.tag:
        name += f"_{args.tag}"
    csv_path = out_dir / f"{name}.csv"
    with open(csv_path, "w", newline="") as fh:
        wr_ = csv.writer(fh)
        wr_.writerow(header)
        wr_.writerows([[f"{v:.6g}" for v in row] for row in rows])

    # ------------------------------------------------------------ evaluation
    # From the logged rows only (true motion), last EVAL_T seconds.
    t0 = args.duration - EVAL_T
    ev = [row for row in rows if row[0] > t0 + 1e-9]
    base = [row for row in rows if row[0] <= t0 + 1e-9][-1]

    def mean(key):
        return sum(row[col[key]] for row in ev) / len(ev)

    vx, wz = mean("vx"), mean("wz")
    wl_m = 0.5 * (mean("w_FL") + mean("w_RL"))
    wr_m = 0.5 * (mean("w_FR") + mean("w_RR"))
    slip_left = 1.0 - (vx - wz * track / 2.0) / (wl_m * r)
    slip_right = 1.0 - (vx + wz * track / 2.0) / (wr_m * r)
    straight = abs(args.radius) >= STRAIGHT_RADIUS
    chi = None if straight else yaw_cmd / wz          # undefined for a straight run
    true_radius = None if straight else vx / wz
    power = (ev[-1][col["E_motor"]] - base[col["E_motor"]]) / (ev[-1][0] - base[0])
    sink_mm = 1000.0 * mean("sinkage")
    half_x, half_y = args.terrain[0] / 2.0, args.terrain[1] / 2.0
    margin = sim.wheelbase / 2.0 + sim.track / 2.0 + r
    inside = all(abs(row[col["x"]]) < half_x - margin and abs(row[col["y"]]) < half_y - margin
                 for row in rows)

    def fmt(v, spec):
        return "n/a (straight)" if v is None else format(v, spec)

    print(f"soil = {args.soil}   speed cmd = {args.speed:g} m/s   radius cmd = {args.radius:g} m"
          f"   pull = {args.pull:g} N   duration = {args.duration:g} s")
    print(f"commands: yaw_cmd = {yaw_cmd:.4g} rad/s, w_left = {w_left:.4f}, "
          f"w_right = {w_right:.4f} rad/s   clipped: {clipped}")
    print(f"log: {csv_path.relative_to(ROOT)}  ({len(rows)} rows)")
    print(f"evaluation window: last {EVAL_T:g} s   robot stayed on terrain: {inside}")
    print(f"true vx                  : {vx:.4f} m/s")
    print(f"true yaw rate            : {wz:.4f} rad/s")
    print(f"chi = yaw_cmd / yaw_true : {fmt(chi, '.4f')}")
    print(f"slip left (inner)        : {slip_left:.4f}")
    print(f"slip right (outer)       : {slip_right:.4f}")
    print(f"true turning radius      : {fmt(true_radius, '.3f')} m")
    print(f"sinkage (mean 4 wheels)  : {sink_mm:.2f} mm")
    print(f"mean motor power         : {power:.2f} W")
    print(f"wall time                : {wall:.1f} s")
    print("RESULT_JSON: " + json.dumps({
        "soil": args.soil, "radius": args.radius, "pull": args.pull,
        "speed_cmd": args.speed, "yaw_cmd": yaw_cmd, "vx": vx, "wz": wz, "chi": chi,
        "slip_left": slip_left, "slip_right": slip_right,
        "true_radius": true_radius, "sinkage_mm": sink_mm, "power": power,
        "wall": wall, "inside": inside, "clipped": clipped,
        "start": args.start, "csv": str(csv_path)}))


if __name__ == "__main__":
    main()
