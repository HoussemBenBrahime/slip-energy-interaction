"""diag_drift.py - report-only diagnostic: lateral drift on straight drives.

In step 7b the TRUE path drifted to negative y in every run while the
estimated path stayed straight. This script drives OPEN LOOP (equal wheel
speed commands on both sides, no controller, no EKF) on UNIFORM firm soil:
    5 s standstill, then 30 s at 0.4 m/s (0.5 s ramp), drawbar 0 or 60 N,
    initial heading 0 or 180 deg,
and, as the mirrored setup, the same runs at heading 0 with the left / right
wheel ORDER swapped: the wheel bodies and motors are created in the order
FR, RR, FL, RL instead of FL, RL, FR, RR (same geometry, same commands; only
the order in which the bodies enter the Chrono system changes). A geometric
mirror of the world is not needed for that: the robot, the soil and the
commands are already left / right symmetric.

Per run (TRUE values, evaluation only; nothing is checked or fixed):
  lat_m       lateral displacement over the drive, perpendicular to the
              INITIAL heading, positive to the robot's LEFT
  dy_world    the same displacement along world +y
  per_30m     lat_m scaled to 30 m of forward travel
  vy_mean     mean TRUE body-frame lateral velocity (left positive) [mm/s]
  yaw_deg     TRUE yaw change over the drive (positive = to the left)
  gyro_deg    gyro-integrated yaw change (raw) and with the standstill mean
              of the gyro removed (bias estimate from the 5 s standstill)
  tau_L/R     mean TRUE motor torque of the left / right wheels [N m]
Sensor seed 420000 + case index (split diag range; no run files are written,
the table goes to results/tables/diag_drift.json).

D21a (report only, non-blocking): the case h000_F60 again
    --rigid      on rigid ground (no SCM: flat fixed ChBodyEasyBox with an SMC
                 contact material), project build
    --case-only  only h000_F60 on SCM; run with the python of env chrono_src
                 to get the unpatched build
The results are appended to results/tables/diag_drift_d21a.json.

Usage:  python src/diag_drift.py [--rigid | --case-only]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
import sys

import numpy as np

SOIL, SPEED, DRIVE_S, STANDSTILL_S, RAMP_S = "firm", 0.4, 30.0, 5.0, 0.5
SEED_BASE = 420000
SWAPPED = ("FR", "RR", "FL", "RL")
CASES = [  # name, heading_deg, drawbar_N, swapped wheel order
    ("h000_F00", 0.0, 0.0, False), ("h000_F60", 0.0, 60.0, False),
    ("h180_F00", 180.0, 0.0, False), ("h180_F60", 180.0, 60.0, False),
    ("h000_F00_swap", 0.0, 0.0, True), ("h000_F60_swap", 0.0, 60.0, True),
]


def run_case(args):
    idx, (name, heading_deg, pull, swap), rigid = args
    import sim_core
    if swap:
        sim_core.WHEEL_NAMES = SWAPPED            # creation order of wheels and motors
    from sim_core import SkidSteerSim
    order = tuple(sim_core.WHEEL_NAMES)
    yaw0 = math.radians(heading_deg)
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    sim = SkidSteerSim(SOIL, terrain_size=(18.0, 4.0), start_xy=(-7.0 * c0, 0.0), start_yaw=yaw0,
                       rigid_ground=rigid)
    # gyro: the standard sensor model, read directly (true yaw rate + bias + noise)
    from sensors import Sensors, load_sensor_config
    sensors = Sensors(sim, load_sensor_config(), SEED_BASE + idx)
    tick = sensors.steps_per_tick
    left = [i for i, n in enumerate(order) if n.endswith("L")]
    right = [i for i, n in enumerate(order) if n.endswith("R")]
    w_target = SPEED / sim.wheel_radius
    gyro_still, gyro_drive, vy, tl, tr = [], [], [], [], []
    start = None
    n_ticks = int(round((STANDSTILL_S + DRIVE_S) / sensors.dt))
    for k in range(n_ticks):
        t = sim.time
        if t < STANDSTILL_S - 1e-9:
            w = 0.0
        else:
            if start is None:
                sim.set_drawbar(pull)
                start = sim.pose()
            w = w_target * min(1.0, (t - STANDSTILL_S) / RAMP_S)
        for fun in sim._speed_funs:               # same command on all four wheels
            fun.SetConstant(w)
        sim.cmd_w_left = sim.cmd_w_right = w
        for _ in range(tick):
            sim.advance()
        meas = sensors.read(sim.time)
        if start is None:
            gyro_still.append(meas["meas_gyro_z"])
        else:
            gyro_drive.append(meas["meas_gyro_z"])
            vy.append(sim.body_velocity()[1])
            tau = [m.GetMotorTorque() for m in sim.motors]
            tl.append(np.mean([tau[i] for i in left]))
            tr.append(np.mean([tau[i] for i in right]))
    x, y, yaw = sim.pose()
    dx, dy = x - start[0], y - start[1]
    fwd, lat = dx * c0 + dy * s0, -dx * s0 + dy * c0
    dyaw = (yaw - start[2] + math.pi) % (2 * math.pi) - math.pi
    bias = float(np.mean(gyro_still))
    return {"case": name + ("_rigid" if rigid else ""), "heading_deg": heading_deg, "drawbar_N": pull, "wheel_order": "".join(
                n + " " for n in order).strip(), "seed": SEED_BASE + idx,
            "forward_m": fwd, "lat_m": lat, "dy_world_m": dy, "per_30m": lat * 30.0 / fwd,
            "vy_mean_mm_s": 1e3 * float(np.mean(vy)), "yaw_deg": math.degrees(dyaw),
            "gyro_deg_raw": math.degrees(float(np.sum(gyro_drive)) * sensors.dt),
            "gyro_deg_debiased": math.degrees(float(np.sum(np.array(gyro_drive) - bias)) * sensors.dt),
            "gyro_bias_standstill_dps": math.degrees(bias),
            "tau_left": float(np.mean(tl)), "tau_right": float(np.mean(tr))}


def main():
    from sim_core import ROOT
    from logger import chrono_build_info
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    jobs = [(i, c, False) for i, c in enumerate(CASES)]
    if mode in ("--rigid", "--case-only"):
        jobs = [(1, CASES[1], mode == "--rigid")]            # h000_F60, same sensor seed
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(run_case, jobs)
    b = chrono_build_info()
    print(f"chrono_build = {b['chrono_build']}")
    print(f"LATERAL DRIFT, open loop, uniform {SOIL}, {SPEED} m/s, {STANDSTILL_S:g} s standstill + "
          f"{DRIVE_S:g} s drive, equal wheel commands; REPORT ONLY (left = robot's left, positive)")
    print(f"{'case':<15}{'head':>5}{'F_N':>5} {'order':<12}{'fwd_m':>7}{'lat_m':>9}{'dy_world':>9}"
          f"{'per_30m':>9}{'vy_mm/s':>9}{'yaw_deg':>9}{'gyro_raw':>9}{'gyro_deb':>9}{'bias_d/s':>9}"
          f"{'tau_L':>8}{'tau_R':>8}{'tauL-R':>8}")
    for r in res:
        print(f"{r['case']:<15}{r['heading_deg']:>5.0f}{r['drawbar_N']:>5.0f} {r['wheel_order']:<12}"
              f"{r['forward_m']:>7.2f}{r['lat_m']:>+9.4f}{r['dy_world_m']:>+9.4f}{r['per_30m']:>+9.4f}"
              f"{r['vy_mean_mm_s']:>+9.3f}{r['yaw_deg']:>+9.3f}{r['gyro_deg_raw']:>+9.3f}"
              f"{r['gyro_deg_debiased']:>+9.3f}{r['gyro_bias_standstill_dps']:>+9.4f}"
              f"{r['tau_left']:>8.4f}{r['tau_right']:>8.4f}{r['tau_left'] - r['tau_right']:>+8.4f}")
    if mode:
        out = ROOT / "results" / "tables" / "diag_drift_d21a.json"
        old = json.load(open(out)) if out.exists() else []
        key = f"{b['chrono_build']} / {'rigid ground' if mode == '--rigid' else 'SCM'}"
        json.dump([o for o in old if o["setup"] != key] + [{"setup": key, "build": b, "run": res[0]}],
                  open(out, "w"), indent=1)
        print(f"D21a, REPORT ONLY: {key}: lateral drift per 30 m {res[0]['per_30m']:+.4f} m, "
              f"tau_L - tau_R {res[0]['tau_left'] - res[0]['tau_right']:+.4f} N m "
              f"(tau_L {res[0]['tau_left']:.4f}, tau_R {res[0]['tau_right']:.4f})")
        return 0
    worst = max(abs(r["per_30m"]) for r in res)
    print(f"\nlargest |lateral drift| scaled to 30 m of travel: {worst:.4f} m (stop rule of the step: > 0.2 m)")
    json.dump({"build": b, "runs": res}, open(ROOT / "results" / "tables" / "diag_drift.json", "w"), indent=1)
    print("results written to results/tables/diag_drift.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
