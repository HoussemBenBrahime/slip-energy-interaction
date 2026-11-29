"""verify_step5.py - verification of Step 5 (EKF localisation L0 / L1).

Replays the EKF on runs that were never used for tuning: the 30 MLP test runs
(the test list of v1's split, models/archive/split_v1.json; the same runs are
test runs in every later split) and the 6 diag runs of step 4b. Variants:
    L0, L1                     the two experiment modes (configs/ekf.yaml)
    odom_only   REFERENCE      encoders only, no gyro, no slip, nominal track
    L1_oracle   REFERENCE      L1 fed the TRUE smoothed slip with tiny variance
                               (implementation test only)
Then runs one new diag run with the EKF online in the simulation loop and
compares it with the offline replay of its log, and generates 8 new 90 s
heading-evaluation diag runs (seeds 200200-200207, 5 s standstill, excitation
policy, drawbar 40 N). Prints tables, the automatic checks and saves
results/figures/step5_tracks.png. Nothing is tuned here.

Checks (a), (b), (d), (f), (g), (h) are the original ones on the 36 runs.
Checks (c') and (e') are REVISED after the step 5 diagnosis (Houssem's
decision) and replace the original (c) and (e); the original heading numbers
on the 36 runs are still printed, report only.

Usage:  python src/verify_step5.py
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sim_core import ROOT, CONFIG_DIR, SkidSteerSim, load_robot_config, load_run_config
from logger import SPLIT_DIRS
from ekf import EKF, MODES, SENSOR_KEYS, CHI2_95_2DOF, containment_95, load_ekf_params

SRC = Path(__file__).resolve().parent
TRAIN_DIR, DIAG = SPLIT_DIRS["training"], SPLIT_DIRS["diag"]
ONLINE_ID = "verify5_online"
ONLINE = dict(soil="sand", radius=1.0, seed=200100, duration=30.0, speed=0.4, drawbar=40.0,
              terrain=(16.0, 16.0), start=(-2.0, -4.0))
SETTLE_T, RAMP_T = 0.5, 0.5
# 8 heading-evaluation runs (REVISED check e'): never used for tuning
HEADING_PREFIX = "verify5_heading_"
HEADING = dict(seed_base=200200, duration=90.0, drawbar=40.0, per_group=2,
               groups=[("firm", "firm", None), ("sand", "sand", None), ("wet", "wet", None),
                       ("field", None, "train_patches")])
VARIANTS = ["L0", "L1", "odom_only", "L1_oracle"]
GROUPS = ["firm", "sand", "wet", "field"]
STATE = ["x", "y", "theta", "v", "omega", "bg"]


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def oracle_slip(df):
    """TRUE slip, smoothed (centred 0.1 s) and clipped as the estimator labels;
    0 where undefined (wheels at rest). Reference variant L1_oracle only."""
    out = []
    for col in ("true_slip_left", "true_slip_right"):
        s = df[col].rolling(11, center=True, min_periods=11).mean().fillna(df[col]).fillna(0.0)
        out.append(s.clip(-0.5, 1.0).to_numpy())
    return np.stack(out, axis=1)


def replay_run(args):
    """Worker: all four variants on one logged run."""
    run_id, folder, group = args
    import torch
    torch.set_num_threads(1)
    from slip_estimator import SlipEstimator, slip_series, load_estimator_config
    robot = load_robot_config()
    r, track = float(robot["wheel"]["radius"]), float(robot["track"])
    df = pd.read_parquet(Path(folder) / f"{run_id}.parquet")
    meta = json.load(open(Path(folder) / f"{run_id}.json"))
    start = tuple(meta["start_pose"])
    xt, yt = df.true_x.to_numpy(), df.true_y.to_numpy()
    yaw_t = df.true_yaw.to_numpy()
    path = float(np.sum(np.hypot(np.diff(xt), np.diff(yt))))
    lam, var = slip_series(df, SlipEstimator(load_estimator_config()["version"]))
    out = {"run_id": run_id, "group": group, "path": path, "t": df.t.to_numpy(),
           "xt": xt, "yt": yt, "variants": {}}

    # kinematic floor: dead reckoning with TRUE forward speed and TRUE yaw
    # (heading), sideways velocity ignored - what a perfect unicycle filter could reach
    th_true = np.unwrap(yaw_t)
    xk = start[0] + np.cumsum(df.true_vx.to_numpy() * np.cos(th_true)) * 0.01
    yk = start[1] + np.cumsum(df.true_vx.to_numpy() * np.sin(th_true)) * 0.01
    out["floor_pct"] = 100.0 * math.hypot(xk[-1] - xt[-1], yk[-1] - yt[-1]) / path

    def summarise(xe, ye, th_end, Pxy=None, states=None, th_var=float("nan")):
        err = np.hypot(xe - xt, ye - yt)
        res = {"final": float(err[-1]), "rmse": float(np.sqrt(np.mean(err ** 2))),
               "heading_rmse_deg": (math.degrees(float(np.sqrt(np.mean(wrap(states[:, 2] - yaw_t) ** 2))))
                                    if states is not None else float("nan")),
               "heading_deg": math.degrees(wrap(th_end - yaw_t[-1])),
               "heading_std_deg": math.degrees(math.sqrt(th_var)) if th_var == th_var else float("nan"),
               "contain": float("nan"), "xe": xe, "ye": ye}
        if Pxy is not None:
            res["contain"] = containment_95(states, Pxy, xt, yt)
            res["Pxy"] = Pxy
        return res

    for mode in MODES:
        ekf = EKF(mode, load_ekf_params(mode), track, r)
        states, Pxy = ekf.run_offline(df, start, lam, var)
        out["variants"][mode] = summarise(states[:, 0], states[:, 1], states[-1, 2], Pxy, states,
                                          float(ekf.P[2, 2]))
    ekf = EKF("L1", load_ekf_params("L1"), track, r)
    states, Pxy = ekf.run_offline(df, start, oracle_slip(df), np.full((len(df), 2), 1e-10))
    out["variants"]["L1_oracle"] = summarise(states[:, 0], states[:, 1], states[-1, 2], Pxy, states)
    # odom_only: plain dead reckoning, encoders only (no gyro, no slip), nominal track
    dt = 0.01
    wl = 0.5 * (df.meas_w_FL + df.meas_w_RL).to_numpy()
    wr = 0.5 * (df.meas_w_FR + df.meas_w_RR).to_numpy()
    v, w = r * (wl + wr) / 2.0, r * (wr - wl) / track
    th = start[2] + np.cumsum(w) * dt
    th_prev = np.concatenate(([start[2]], th[:-1]))
    xe = start[0] + np.cumsum(v * np.cos(th_prev)) * dt
    ye = start[1] + np.cumsum(v * np.sin(th_prev)) * dt
    out["variants"]["odom_only"] = summarise(xe, ye, th[-1])
    return out


def run_online():
    """Worker: one new diag run with slip estimator + EKF (L0 and L1) in the loop."""
    import torch
    torch.set_num_threads(1)
    from sensors import Sensors, load_sensor_config
    from logger import RunLogger
    from slip_estimator import SlipEstimator, load_estimator_config
    o = ONLINE
    sim = SkidSteerSim(o["soil"], terrain_size=o["terrain"], start_xy=o["start"])
    r, track = sim.wheel_radius, sim.track
    yaw_cmd = o["speed"] / o["radius"]
    w_l = (o["speed"] - yaw_cmd * track / 2.0) / r
    w_r = (o["speed"] + yaw_cmd * track / 2.0) / r
    sensors = Sensors(sim, load_sensor_config(), o["seed"])
    est = SlipEstimator(load_estimator_config()["version"])
    x0, y0, yaw0 = sim.pose()          # known start pose (given to the EKF once)
    ekfs = {m: EKF(m, load_ekf_params(m), track, r) for m in MODES}
    for e in ekfs.values():
        e.reset(x0, y0, yaw0)
    log = RunLogger(ONLINE_ID, "diag", {
        "seed": o["seed"], "soil": o["soil"], "speed": o["speed"], "drawbar_N": o["drawbar"],
        "radius": o["radius"], "duration": o["duration"], "start_pose": [x0, y0, yaw0],
        "terrain_size": list(o["terrain"]), "purpose": "ekf_online_check"})
    tick = sensors.steps_per_tick
    pull_on = False
    for k in range(int(round(o["duration"] / sim.step))):
        t = sim.time
        if t < SETTLE_T:
            f = 0.0
        else:
            if not pull_on:
                sim.set_drawbar(o["drawbar"])
                pull_on = True
            f = min(1.0, (t - SETTLE_T) / RAMP_T)
        sim.set_wheel_speeds(f * w_l, f * w_r)
        sim.advance()
        if (k + 1) % tick == 0:
            meas = sensors.read(sim.time)
            slip = est.update(meas)                      # runs in BOTH modes (shared tool)
            lam, var = (slip[:2], slip[2:]) if slip is not None else (None, None)
            extra = {}
            for m, e in ekfs.items():
                state = e.step(meas, lam, var)           # only L1 uses lam / var
                extra.update({f"ekf_{m}_{n}": float(v) for n, v in zip(STATE, state)})
            log.log(sim, meas, extra)
    log.close(finished=True)


def heading_run_list():
    runs, idx = [], 0
    for name, soil, field in HEADING["groups"]:
        for j in range(HEADING["per_group"]):
            runs.append({"index": idx, "run_id": f"{HEADING_PREFIX}{name}_{j}", "group": name,
                         "soil": soil, "field": field, "group_index": j,
                         "seed": HEADING["seed_base"] + idx, "purpose": "ekf_heading_eval"})
            idx += 1
    return runs


def generate_heading_runs(pool):
    """8 new diag runs: excitation policy of gen_training.py, 90 s including the
    common standstill (configs/run.yaml), drawbar 40 N."""
    from gen_training import load_training_config, run_one
    cfg = load_training_config()
    cfg["duration_s"] = HEADING["duration"]
    cfg["policy"]["settle_s"] = float(load_run_config()["standstill_s"])
    cfg["drawbar_range_N"] = [HEADING["drawbar"], HEADING["drawbar"]]
    for p in DIAG.glob(HEADING_PREFIX + "*"):
        p.unlink()
    res = pool.map(run_one, [(run, cfg, "diag") for run in heading_run_list()])
    bad = [x for x in res if x["status"] != "done"]
    for x in bad:
        print(f"HEADING RUN FAILED: {x['run_id']}: {x['status']}\n{x.get('error', '')}")
    return not bad


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    import torch
    torch.set_num_threads(1)
    from slip_estimator import SlipEstimator, slip_series, load_estimator_config

    wall0 = time.time()
    ekf_cfg = yaml.safe_load(open(CONFIG_DIR / "ekf.yaml"))
    split = json.load(open(ROOT / "models" / "archive" / "split_v1.json"))
    robot = load_robot_config()
    r, track = float(robot["wheel"]["radius"]), float(robot["track"])

    # ---- online run (background) and replay of the 36 runs (parallel)
    for p in DIAG.glob(ONLINE_ID + ".*"):
        p.unlink()
    p_online = subprocess.Popen([sys.executable, str(SRC / "verify_step5.py"), "--online"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    jobs = []
    for rid in split["indist"]["test"]:
        jobs.append((rid, str(TRAIN_DIR), json.load(open(TRAIN_DIR / f"{rid}.json"))["group"]))
    diag_ids = sorted(p.stem for p in DIAG.glob("verify4b_*.json"))
    for rid in diag_ids:
        jobs.append((rid, str(DIAG), json.load(open(DIAG / f"{rid}.json"))["soil"]))
    if len(diag_ids) != 6:
        print(f"expected the 6 diag runs of step 4b in data/diag/, found {len(diag_ids)} "
              "(run verify_step4b.py first)\n\nALL CHECKS: FAIL")
        return 1
    with mp.get_context("spawn").Pool(24) as pool:
        if not generate_heading_runs(pool):
            print("\nALL CHECKS: FAIL")
            return 1
        results = pool.map(replay_run, jobs)
        hjobs = [(x["run_id"], str(DIAG), x["group"]) for x in heading_run_list()]
        hresults = pool.map(replay_run, hjobs)

    print(f"EKF PARAMETERS (configs/ekf.yaml, tuned on the {len(ekf_cfg['tuning']['tuning_run_ids'])} "
          f"'{ekf_cfg['tuning']['tuning_purpose']}' runs; sigma_gyro and q_bg fixed to the sensor values)")
    print(f"superseded tuning runs: {ekf_cfg['tuning']['superseded_tuning_runs']}")
    print(f"chi_cal = {ekf_cfg['chi_cal']:.4f}   s_cal (L0 only, D18) = {ekf_cfg['s_cal']:.4f}   fixed: " + ", ".join(
        f"{k} = {v:g}" for k, v in ekf_cfg["fixed"].items()))
    for m in MODES:
        print(f"{m}: " + ", ".join(f"{k} = {v:.5g}" for k, v in ekf_cfg[m].items())
              + f"   | tuning objective {ekf_cfg['tuning'][f'objective_{m}']:.5f}")

    # ---- per-run table
    print(f"\nPER RUN ({len(results)} runs: 30 MLP test runs + 6 diag runs of step 4b). "
          "final position error [m] / heading error [deg]")
    print(f"{'run':<18}{'group':<7}{'path_m':>7}" + "".join(
        f"{v + '_fin':>14}" for v in VARIANTS) + "".join(f"{v + '_hd':>9}" for v in ("L0", "L1")))
    for res in results:
        print(f"{res['run_id']:<18}{res['group']:<7}{res['path']:>7.2f}" + "".join(
            f"{res['variants'][v]['final']:>14.3f}" for v in VARIANTS) + "".join(
            f"{res['variants'][v]['heading_deg']:>+9.2f}" for v in ("L0", "L1")))

    # ---- per soil group table
    print("\nPER SOIL GROUP (means over runs; errors also as % of path length; "
          "contain95 = share of time the true position is inside the 95 % ellipse)")
    print(f"{'group':<7}{'variant':<24}{'runs':>5}{'path_m':>8}{'final_m':>9}{'final_%':>9}"
          f"{'rmse_m':>8}{'rmse_%':>8}{'|head|_deg':>11}{'max|head|':>10}{'contain95':>10}")
    summary = {}
    for g in GROUPS + ["all"]:
        rs = [x for x in results if g == "all" or x["group"] == g]
        for v in VARIANTS:
            vs = [x["variants"][v] for x in rs]
            paths = np.array([x["path"] for x in rs])
            fin = np.array([q["final"] for q in vs])
            rmse = np.array([q["rmse"] for q in vs])
            head = np.abs([q["heading_deg"] for q in vs])
            cont = np.mean([q["contain"] for q in vs])
            summary[(g, v)] = {"final_pct": float(np.mean(100 * fin / paths)),
                               "rmse_pct": float(np.mean(100 * rmse / paths)),
                               "contain": float(cont), "max_head": float(head.max())}
            label = v + (" (REFERENCE)" if v in ("odom_only", "L1_oracle") else "")
            print(f"{g:<7}{label:<24}{len(rs):>5}{paths.mean():>8.2f}{fin.mean():>9.3f}"
                  f"{np.mean(100 * fin / paths):>9.2f}{rmse.mean():>8.3f}"
                  f"{np.mean(100 * rmse / paths):>8.2f}{head.mean():>11.2f}{head.max():>10.2f}"
                  + (f"{cont:>10.3f}" if not math.isnan(cont) else f"{'-':>10}"))

    checks = []
    # (a)
    n_better = sum(x["variants"]["L1"]["final"] < x["variants"]["L0"]["final"] for x in results)
    worse = [x["run_id"] for x in results if not x["variants"]["L1"]["final"] < x["variants"]["L0"]["final"]]
    print(f"\n(a) L1 final position error < L0 in {n_better} of {len(results)} runs "
          f"({100 * n_better / len(results):.1f} %); not better in: {worse}")
    checks.append(("(a) L1 final position error < L0 in >= 80 % of the 36 runs",
                   len(results) == 36 and n_better >= 0.8 * len(results)))
    # (b)
    r0, r1 = summary[("all", "L0")]["rmse_pct"], summary[("all", "L1")]["rmse_pct"]
    print(f"(b) mean position RMSE: L0 {r0:.3f} % of path, L1 {r1:.3f} % of path, "
          f"ratio L1 / L0 = {r1 / r0:.3f}")
    checks.append(("(b) mean position RMSE (% of path) of L1 <= 0.75 x that of L0", r1 <= 0.75 * r0))
    # (c') REVISED after step 5 diagnosis (Houssem's decision); replaces the original (c)
    fo = summary[("all", "L1_oracle")]["final_pct"]
    print("(c') REVISED after step 5 diagnosis (Houssem's decision). Mean final error, % of path "
          "length, per soil group:")
    print(f"     {'group':<7}{'L1_oracle':>10}{'L1':>8}{'kinematic_floor':>17}   (floor = dead "
          "reckoning with TRUE forward speed and TRUE yaw, no sideways velocity)")
    oracle_better = True
    for g in GROUPS + ["all"]:
        floor = float(np.mean([x["floor_pct"] for x in results if g == "all" or x["group"] == g]))
        o, l1 = summary[(g, "L1_oracle")]["final_pct"], summary[(g, "L1")]["final_pct"]
        if g != "all":
            oracle_better &= o < l1
        print(f"     {g:<7}{o:>10.3f}{l1:>8.3f}{floor:>17.3f}")
    checks.append(("(c') REVISED: L1_oracle mean final error < L1 in every soil group, and "
                   "L1_oracle mean final error <= 1.2 % of path", oracle_better and fo <= 1.2))
    # (d)
    c0, c1 = summary[("all", "L0")]["contain"], summary[("all", "L1")]["contain"]
    print(f"(d) 95 %-ellipse containment: L1 {c1:.3f}, L0 {c0:.3f} (L0 reported only)")
    checks.append(("(d) L1 95 %-ellipse containment >= 0.80", c1 >= 0.80))
    # (e') REVISED after step 5 diagnosis (Houssem's decision); replaces the original (e)
    print(f"(e') REVISED after step 5 diagnosis (Houssem's decision). {len(hresults)} new "
          f"heading-evaluation diag runs (seeds {HEADING['seed_base']}-"
          f"{HEADING['seed_base'] + len(hresults) - 1}, {HEADING['duration']:g} s incl. "
          f"{load_run_config()['standstill_s']:g} s standstill, excitation policy, "
          f"drawbar {HEADING['drawbar']:g} N):")
    print(f"     {'run':<26}{'path_m':>7}" + "".join(
        f"{m + '_head_deg':>13}{m + '_std_deg':>12}{m + '_|err|/std':>13}{m + '_final_m':>12}"
        for m in MODES))
    e_ok = len(hresults) == 8
    mean_head = {}
    for m in MODES:
        mean_head[m] = float(np.mean([abs(x["variants"][m]["heading_deg"]) for x in hresults]))
    for x in hresults:
        line = f"     {x['run_id']:<26}{x['path']:>7.2f}"
        for m in MODES:
            q = x["variants"][m]
            ratio = abs(q["heading_deg"]) / q["heading_std_deg"]
            e_ok &= ratio < 3.0
            line += (f"{q['heading_deg']:>+13.2f}{q['heading_std_deg']:>12.2f}{ratio:>13.2f}"
                     f"{q['final']:>12.3f}")
        print(line)
    print("     mean |final heading error|: " + ", ".join(
        f"{m} {v:.2f} deg" for m, v in mean_head.items()))
    checks.append(("(e') REVISED: 8 new 90 s runs: mean |final heading error| < 3 deg for L0 and "
                   "L1, and |error| < 3 x EKF heading std in every run",
                   e_ok and all(v < 3.0 for v in mean_head.values())))
    # original (e), report only
    over = {v: [(x["run_id"], round(x["variants"][v]["heading_deg"], 2)) for x in results
                if abs(x["variants"][v]["heading_deg"]) >= 5.0] for v in MODES}
    print(f"     REPORT ONLY (original check e, the 36 runs with 0.5 s standstill): max |final "
          f"heading error| L0 {summary[('all', 'L0')]['max_head']:.2f} deg, "
          f"L1 {summary[('all', 'L1')]['max_head']:.2f} deg; runs at or above 5 deg: {over}")
    # D19, report only: heading RMSE over the whole run, and the tuned sigma_odo_w
    print("     REPORT ONLY (D19): heading RMSE over the whole run [deg], mean over runs: " + "; ".join(
        f"{g} " + ", ".join(
            f"{m} {np.mean([x['variants'][m]['heading_rmse_deg'] for x in results if g == 'all' or x['group'] == g]):.2f}"
            for m in MODES) for g in ["all"] + GROUPS)
          + f" | 8 heading runs: " + ", ".join(
            f"{m} {np.mean([x['variants'][m]['heading_rmse_deg'] for x in hresults]):.2f}" for m in MODES))
    print("     REPORT ONLY (D19): tuned sigma_odo_w [rad/s]: " + ", ".join(
        f"{m} {ekf_cfg[m]['sigma_odo_w']:.5g}" for m in MODES))

    # (f) online == offline
    out, _ = p_online.communicate()
    if p_online.returncode != 0:
        print(f"ONLINE RUN FAILED\n{out}\n\nALL CHECKS: FAIL")
        return 1
    d = pd.read_parquet(DIAG / f"{ONLINE_ID}.parquet")
    meta = json.load(open(DIAG / f"{ONLINE_ID}.json"))
    lam, var = slip_series(d, SlipEstimator(load_estimator_config()["version"]))
    diffs = {}
    for m in MODES:
        ekf = EKF(m, load_ekf_params(m), track, r)
        states, _ = ekf.run_offline(d, tuple(meta["start_pose"]), lam, var)
        online = d[[f"ekf_{m}_{n}" for n in STATE]].to_numpy()
        diffs[m] = float(np.max(np.abs(states - online)))
    fin = {m: math.hypot(d[f"ekf_{m}_x"].iloc[-1] - d.true_x.iloc[-1],
                         d[f"ekf_{m}_y"].iloc[-1] - d.true_y.iloc[-1]) for m in MODES}
    print(f"(f) online run {ONLINE_ID} (seed {meta['seed']}, {meta['soil']}, R {meta['radius']:g} m, "
          f"{meta['drawbar_N']:g} N, {len(d)} ticks): max |online - offline| over all states: "
          + ", ".join(f"{m} {v:.3e}" for m, v in diffs.items())
          + f"; online final position error: L0 {fin['L0']:.3f} m, L1 {fin['L1']:.3f} m")
    checks.append(("(f) online == offline: max difference in state < 1e-9",
                   all(v < 1e-9 for v in diffs.values())))

    # (g) tuning data
    tune_ids = ekf_cfg["tuning"]["tuning_run_ids"]
    purposes = {i: json.load(open(TRAIN_DIR / f"{i}.json")).get("purpose") for i in tune_ids}
    seeds = [json.load(open(TRAIN_DIR / f"{i}.json"))["seed"] for i in tune_ids]
    mlp_ids = set(split["indist"]["train"] + split["indist"]["val"] + split["indist"]["test"])
    eval_ids = {x["run_id"] for x in results} | {x["run_id"] for x in hresults} | {ONLINE_ID}
    want = ekf_cfg["tuning"]["tuning_purpose"]
    print(f"(g) tuning runs in configs/ekf.yaml: {len(tune_ids)}; purposes: "
          f"{sorted(set(purposes.values()))}; seeds {min(seeds)}..{max(seeds)}; also used by the "
          f"MLP (train/val/test): {len(set(tune_ids) & mlp_ids)}; also evaluated here: "
          f"{len(set(tune_ids) & eval_ids)}")
    checks.append((f"(g) tuning used only runs with purpose '{want}'",
                   len(tune_ids) == 12 and want == "ekf_tuning_v2"
                   and all(p == want for p in purposes.values())
                   and not set(tune_ids) & mlp_ids and not set(tune_ids) & eval_ids))

    # (h) timing of EKF.step (slip estimator not included)
    sensor_rows = d[list(SENSOR_KEYS)].to_dict("records")
    lam_l, var_l = lam.tolist(), var.tolist()
    timing = {}
    for m in MODES:
        ekf = EKF(m, load_ekf_params(m), track, r)
        ekf.reset(*meta["start_pose"])
        ts = np.empty(len(sensor_rows))
        for i, row in enumerate(sensor_rows):
            t0 = time.perf_counter()
            ekf.step(row, lam_l[i], var_l[i])
            ts[i] = time.perf_counter() - t0
        timing[m] = 1e3 * ts
    print(f"(h) EKF.step() time, torch/OMP threads = 1, {len(sensor_rows)} calls: " + ", ".join(
        f"{m} mean {v.mean():.4f} ms (p99 {np.percentile(v, 99):.4f} ms)" for m, v in timing.items()))
    checks.append(("(h) EKF step < 0.2 ms mean, single thread",
                   all(v.mean() < 0.2 for v in timing.values())))

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, g in zip(axes, ("sand", "wet")):
        res = next(x for x in results if x["group"] == g and x["run_id"].startswith("train_"))
        ax.plot(res["xt"], res["yt"], "k-", lw=2.0, label="true path")
        for v, col in (("L0", "C3"), ("L1", "C0")):
            q = res["variants"][v]
            ax.plot(q["xe"], q["ye"], color=col, lw=1.3,
                    label=f"{v} (final error {q['final']:.2f} m)")
            for i in range(499, len(res["t"]), 500):                    # every 5 s
                vals, vecs = np.linalg.eigh(q["Pxy"][i])
                ang = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
                w_, h_ = 2 * np.sqrt(CHI2_95_2DOF * vals[1]), 2 * np.sqrt(CHI2_95_2DOF * vals[0])
                ax.add_patch(Ellipse((q["xe"][i], q["ye"][i]), w_, h_, angle=ang,
                                     fill=False, color=col, lw=0.8, alpha=0.8))
                ax.plot(q["xe"][i], q["ye"][i], ".", color=col, ms=4)
        for i in range(499, len(res["t"]), 500):
            ax.plot(res["xt"][i], res["yt"][i], "k.", ms=6)
        ax.plot(res["xt"][0], res["yt"][0], "ks", ms=7, label="start")
        ax.set_aspect("equal")
        ax.set_title(f"{g}: test run {res['run_id']}, path {res['path']:.1f} m\n"
                     "95 % ellipses and dots every 5 s")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "step5_tracks.png", dpi=150)
    print(f"\nfigure: results/figures/step5_tracks.png   (verify wall time {time.time() - wall0:.0f} s)")

    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--online":
        run_online()
        sys.exit(0)
    sys.exit(main())
