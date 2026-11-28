"""verify_step3.py - verification of Step 3 (noisy sensors + run logger).

Runs (split "diag", one process each, OMP_NUM_THREADS=1):
  straight_s1a / straight_s1b  straight, sand, 6 s, drawbar default, seed 1 (twice)
  straight_s2                  same, seed 2
  still                        stationary, firm, 10 s, zero command, no drawbar
  turn                         turn, firm, radius 1 m, 12 s, drawbar default
then a sequential timing pair (straight run with / without sensors + logger),
prints the automatic checks (a)-(h) and saves
results/figures/step3_deadreckoning.png.

Runs of an earlier call of this script (data/diag/verify3_*) are deleted first
because RunLogger refuses to overwrite a run_id.

Usage:  python src/verify_step3.py
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sim_core import ROOT, WHEEL_NAMES, SkidSteerSim, load_robot_config
from sensors import Sensors, load_sensor_config
from logger import RunLogger, SPLIT_DIRS

SRC = Path(__file__).resolve().parent
DIAG = SPLIT_DIRS["diag"]
PREFIX = "verify3_"
SETTLE_T, RAMP_T = 0.5, 0.5
TURN_TERRAIN, TURN_START = (14.0, 12.0), (-3.0, -3.0)

RUNS = {
    "straight_s1a": dict(kind="straight", soil="sand", seed=1, duration=6.0, speed=0.5, drawbar=None),
    "straight_s1b": dict(kind="straight", soil="sand", seed=1, duration=6.0, speed=0.5, drawbar=None),
    "straight_s2":  dict(kind="straight", soil="sand", seed=2, duration=6.0, speed=0.5, drawbar=None),
    "still":        dict(kind="still", soil="firm", seed=1, duration=10.0, speed=0.0, drawbar=0.0),
    "turn":         dict(kind="turn", soil="firm", seed=1, duration=12.0, speed=0.4, radius=1.0,
                         drawbar=None),
}
REQUIRED_JSON = ["seed", "split", "soil", "field", "speed", "drawbar_N", "git_commit",
                 "config_sha256", "pychrono_version", "wall_start", "wall_end",
                 "finished_normally"]


# ====================================================================== one run
def run_one(name, spec, with_sensors=True):
    """Simulate one run. Returns dict(wall, keys). Phases: settle, ramp,
    constant command; the drawbar load is switched on after the settle."""
    kind = spec["kind"]
    if kind == "turn":
        sim = SkidSteerSim(spec["soil"], terrain_size=TURN_TERRAIN, start_xy=TURN_START)
    else:
        sim = SkidSteerSim(spec["soil"])
    r, track = sim.wheel_radius, sim.track
    drawbar = sim.default_drawbar_N if spec["drawbar"] is None else spec["drawbar"]
    if kind == "turn":
        yaw_cmd = spec["speed"] / spec["radius"]
        w_l = (spec["speed"] - yaw_cmd * track / 2.0) / r
        w_r = (spec["speed"] + yaw_cmd * track / 2.0) / r
    else:
        w_l = w_r = spec["speed"] / r

    wall0 = time.time()
    keys = []
    if with_sensors:
        sensors = Sensors(sim, load_sensor_config(), spec["seed"])
        x0, y0, yaw0 = sim.pose()
        log = RunLogger(PREFIX + name, "diag", {
            "seed": spec["seed"], "soil": spec["soil"], "speed": spec["speed"],
            "drawbar_N": drawbar, "kind": kind, "radius": spec.get("radius"),
            "duration": spec["duration"], "start_pose": [x0, y0, yaw0],
            "sensor_rate_hz": sensors.rate_hz})
        tick = sensors.steps_per_tick
    n_steps = int(round(spec["duration"] / sim.step))
    pull_on = False
    for k in range(n_steps):
        t = sim.time
        if t < SETTLE_T:
            f = 0.0
        else:
            if not pull_on:
                sim.set_drawbar(drawbar)
                pull_on = True
            f = min(1.0, (t - SETTLE_T) / RAMP_T)
        sim.set_wheel_speeds(f * w_l, f * w_r)
        sim.advance()
        if with_sensors and (k + 1) % tick == 0:
            meas = sensors.read(sim.time)
            log.log(sim, meas)
            keys = list(meas.keys())
    if with_sensors:
        log.close(finished=True)
    return {"wall": time.time() - wall0, "keys": keys}


def launch(name, with_sensors=True):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [sys.executable, str(SRC / "verify_step3.py"), "--one", name]
    if not with_sensors:
        cmd.append("--bare")
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def collect(proc, label):
    out, _ = proc.communicate()
    line = [l for l in out.splitlines() if l.startswith("RESULT_JSON: ")]
    if proc.returncode != 0 or not line:
        print(f"RUN FAILED: {label} (exit {proc.returncode})\n{out}")
        return None
    return json.loads(line[-1][len("RESULT_JSON: "):])


# ====================================================================== main
def main():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    DIAG.mkdir(parents=True, exist_ok=True)
    for p in DIAG.glob(PREFIX + "*"):
        p.unlink()

    procs = {name: launch(name) for name in RUNS}
    res = {name: collect(p, name) for name, p in procs.items()}
    if any(v is None for v in res.values()):
        print("\nALL CHECKS: FAIL (some runs did not finish)")
        return 1

    # timing pair, sequential (nothing else running), alternating, 2 repeats
    RUNS_T = ["time_with_1", "time_bare_1", "time_with_2", "time_bare_2"]
    t_with, t_bare = [], []
    for nm in RUNS_T:
        bare = "bare" in nm
        out = collect(launch(nm, with_sensors=not bare), nm)
        if out is None:
            print("\nALL CHECKS: FAIL (timing run did not finish)")
            return 1
        (t_bare if bare else t_with).append(out["wall"])

    df = {n: pd.read_parquet(DIAG / f"{PREFIX}{n}.parquet") for n in RUNS}
    meta = {n: json.load(open(DIAG / f"{PREFIX}{n}.json")) for n in RUNS}
    cfg = load_sensor_config()
    robot = load_robot_config()
    r, track = float(robot["wheel"]["radius"]), float(robot["track"])
    dt = 1.0 / float(cfg["rate_hz"])

    print("RUNS (data/diag/)")
    print(f"{'run':<14}{'kind':<10}{'soil':<6}{'seed':>5}{'dur_s':>7}{'drawbar_N':>11}"
          f"{'rows':>7}{'wall_s':>8}  finished")
    for n in RUNS:
        m = meta[n]
        print(f"{n:<14}{m['kind']:<10}{m['soil']:<6}{m['seed']:>5}{m['duration']:>7g}"
              f"{m['drawbar_N']:>11g}{len(df[n]):>7}{res[n]['wall']:>8.1f}  {m['finished_normally']}")
    print(f"\ncolumns of the parquet ({len(df['turn'].columns)}): {', '.join(df['turn'].columns)}")
    print(f"keys of Sensors.read() ({len(res['turn']['keys'])}): {', '.join(res['turn']['keys'])}")

    checks = []

    # ---------------------------------------------------------------- (a)
    meas_cols = [c for c in df["straight_s1a"].columns if c.startswith("meas_")]
    a, b, c2 = df["straight_s1a"], df["straight_s1b"], df["straight_s2"]
    same = all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in meas_cols)
    noisy_cols = [c for c in meas_cols if not c.startswith("meas_w_")]
    differ = [c for c in meas_cols if not np.array_equal(a[c].to_numpy(), c2[c].to_numpy())]
    print(f"\n(a) same seed: all {len(meas_cols)} meas_* columns identical: {same}")
    print(f"    different seed: {len(differ)} of {len(meas_cols)} meas_* columns differ: "
          f"{', '.join(differ)}")
    print("    (encoder columns meas_w_* have no random noise, only quantisation, so they do "
          "not depend on the seed)")
    checks.append(("(a) same seed -> identical meas_*; different seed -> different meas_*",
                   same and all(c in differ for c in noisy_cols)))

    # ---------------------------------------------------------------- (b)
    s = df["still"]
    gyro_expected = math.radians(float(cfg["gyro_z"]["noise_density_dps_sqrtHz"])) \
        * math.sqrt(float(cfg["rate_hz"]))
    gyro_std = s.meas_gyro_z.std()
    print(f"\n(b) stationary, firm, 10 s: mean ax = {s.meas_ax.mean():+.4f}, "
          f"mean ay = {s.meas_ay.mean():+.4f}, mean az = {s.meas_az.mean():.4f} m/s^2")
    print(f"    gyro std = {gyro_std:.6f} rad/s, expected density*sqrt(rate) = "
          f"{gyro_expected:.6f} rad/s, ratio = {gyro_std / gyro_expected:.3f}; "
          f"gyro mean (bias) = {math.degrees(s.meas_gyro_z.mean()):+.4f} deg/s")
    checks.append(("(b) stationary: |mean az - 9.81| < 0.05, |mean ax|,|mean ay| < 0.1, "
                   "gyro std within 20 % of expected",
                   abs(s.meas_az.mean() - 9.81) < 0.05 and abs(s.meas_ax.mean()) < 0.1
                   and abs(s.meas_ay.mean()) < 0.1
                   and abs(gyro_std / gyro_expected - 1.0) < 0.20))

    # ---------------------------------------------------------------- (c)
    w_meas = np.mean([a[f"meas_w_{n}"].mean() for n in WHEEL_NAMES])
    w_true = np.mean([a[f"true_w_{n}"].mean() for n in WHEEL_NAMES])
    print(f"\n(c) straight, sand, drawbar {meta['straight_s1a']['drawbar_N']:g} N: mean measured "
          f"wheel speed = {w_meas:.5f} rad/s, mean true motor speed = {w_true:.5f} rad/s, "
          f"difference = {100 * (w_meas / w_true - 1):+.3f} %")
    checks.append(("(c) mean measured wheel speed within 1 % of mean true motor speed",
                   abs(w_meas / w_true - 1.0) < 0.01))

    # ---------------------------------------------------------------- (d), (e)
    t = df["turn"]
    x0, y0, yaw0 = meta["turn"]["start_pose"]
    wl = 0.5 * (t.meas_w_FL + t.meas_w_RL).to_numpy()
    wr = 0.5 * (t.meas_w_FR + t.meas_w_RR).to_numpy()
    v_enc = r * (wl + wr) / 2.0                 # no-slip skid-steer kinematics
    wz_enc = r * (wr - wl) / track
    yaw_gyro = yaw0 + np.cumsum(t.meas_gyro_z.to_numpy()) * dt
    yaw_enc = yaw0 + np.cumsum(wz_enc) * dt
    yaw_true = np.unwrap(t.true_yaw.to_numpy())

    def integrate(yaw):   # midpoint heading over each sensor interval
        prev = np.concatenate(([yaw0], yaw[:-1]))
        mid = 0.5 * (prev + yaw)
        return x0 + np.cumsum(v_enc * np.cos(mid)) * dt, y0 + np.cumsum(v_enc * np.sin(mid)) * dt

    xe, ye = integrate(yaw_enc)
    xg, yg = integrate(yaw_gyro)
    xt, yt = t.true_x.to_numpy(), t.true_y.to_numpy()
    head_err = math.degrees(yaw_gyro[-1] - yaw_true[-1])
    err_enc = math.hypot(xe[-1] - xt[-1], ye[-1] - yt[-1])
    err_gyro = math.hypot(xg[-1] - xt[-1], yg[-1] - yt[-1])
    path_len = float(np.sum(np.hypot(np.diff(xt), np.diff(yt))))
    print(f"\n(d) turn, firm, R = 1 m, 12 s, drawbar {meta['turn']['drawbar_N']:g} N: "
          f"true final heading = {math.degrees(yaw_true[-1]):.2f} deg, gyro-integrated = "
          f"{math.degrees(yaw_gyro[-1]):.2f} deg, error = {head_err:+.2f} deg")
    print(f"    (encoder-only heading = {math.degrees(yaw_enc[-1]):.2f} deg, error = "
          f"{math.degrees(yaw_enc[-1] - yaw_true[-1]):+.2f} deg)")
    print(f"(e) dead reckoning, same run, true path length = {path_len:.3f} m:")
    print(f"    encoders only      : end-position error = {err_enc:.3f} m")
    print(f"    encoders + gyro    : end-position error = {err_gyro:.3f} m")
    checks.append(("(d) gyro-integrated heading within 5 deg of true heading at the end",
                   abs(head_err) < 5.0))
    checks.append(("(e) encoder-only dead reckoning ends > 1.0 m from the true end position",
                   err_enc > 1.0))

    # ---------------------------------------------------------------- (f)
    all_keys = sorted({k for v in res.values() for k in v["keys"]})
    bad = [k for k in all_keys if not (k.startswith("meas_") or k.startswith("cmd_"))]
    print(f"\n(f) keys of Sensors.read() starting with 'true_': "
          f"{[k for k in all_keys if k.startswith('true_')]}; "
          f"keys that are neither meas_* nor cmd_*: {bad}")
    checks.append(("(f) Sensors.read() returns no key starting with 'true_'",
                   len(all_keys) > 0 and not any(k.startswith("true_") for k in all_keys)))

    # ---------------------------------------------------------------- (g)
    missing = {n: [k for k in REQUIRED_JSON if k not in meta[n]] for n in RUNS}
    files_ok = all((DIAG / f"{PREFIX}{n}.{ext}").exists() for n in RUNS for ext in ("parquet", "json"))
    try:
        RunLogger(PREFIX + "turn", "diag", {"seed": 0, "soil": "firm", "speed": 0, "drawbar_N": 0})
        refuses = False
    except FileExistsError:
        refuses = True
    m = meta["turn"]
    print(f"\n(g) parquet + json exist for all {len(RUNS)} runs: {files_ok}; missing json fields: "
          f"{ {n: v for n, v in missing.items() if v} }")
    print(f"    json of the turn run: seed={m['seed']} split={m['split']} soil={m['soil']} "
          f"field={m['field']} speed={m['speed']} drawbar_N={m['drawbar_N']} "
          f"git_commit={m['git_commit'][:10]} (dirty={m['git_dirty']}) "
          f"pychrono_version={m['pychrono_version']}")
    print(f"    wall_start={m['wall_start']} wall_end={m['wall_end']} "
          f"finished_normally={m['finished_normally']} "
          f"config_sha256 files={sorted(m['config_sha256'])}")
    print(f"    RunLogger refuses to overwrite an existing run_id: {refuses}")
    checks.append(("(g) parquet + json exist in data/diag/, json has all fields",
                   files_ok and not any(missing.values())))

    # ---------------------------------------------------------------- (h)
    overhead = min(t_with) / min(t_bare) - 1.0
    print(f"\n(h) wall time, straight sand 6 s, sequential: with sensors + logger "
          f"{[round(x, 2) for x in t_with]} s, without {[round(x, 2) for x in t_bare]} s; "
          f"overhead (min vs min) = {100 * overhead:+.1f} %")
    checks.append(("(h) wall-time overhead of sensors + logger < 15 %", overhead < 0.15))

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(xt, yt, "k-", lw=2.0, label="true path")
    ax.plot(xe, ye, "C3--", lw=1.5, label=f"encoders only (end error {err_enc:.2f} m)")
    ax.plot(xg, yg, "C0-.", lw=1.5, label=f"encoders + gyro (end error {err_gyro:.2f} m)")
    for xs, ys, col in ((xt, yt, "k"), (xe, ye, "C3"), (xg, yg, "C0")):
        ax.plot(xs[-1], ys[-1], "o", color=col)
    ax.plot(x0, y0, "ks", label="start")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Step 3: dead reckoning, firm soil, commanded R = 1 m, "
                 f"drawbar {meta['turn']['drawbar_N']:g} N, 12 s")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = ROOT / "results" / "figures" / "step3_deadreckoning.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nfigure: {out.relative_to(ROOT)}")

    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":      # worker mode
        name = sys.argv[2]
        spec = RUNS["straight_s1a"] if name.startswith("time_") else RUNS[name]
        out = run_one(name, spec, with_sensors="--bare" not in sys.argv)
        print("RESULT_JSON: " + json.dumps(out))
        sys.exit(0)
    sys.exit(main())
