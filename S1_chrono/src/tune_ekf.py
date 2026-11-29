"""tune_ekf.py - Step 5: tuning runs, chi_cal calibration and EKF noise tuning.

Settings: configs/ekf_tuning.yaml. Result: configs/ekf.yaml.

    python src/tune_ekf.py --generate    create the 12 tuning runs (needs a clean
                                         git tree; split "training", purpose and
                                         seeds from configs/ekf_tuning.yaml)
    python src/tune_ekf.py               calibrate chi_cal and tune L0 and L1

Only runs whose json carries the purpose given in configs/ekf_tuning.yaml
("ekf_tuning_v2") are used (asserted). They are generated with the excitation
policy of gen_training.py, start with the standstill of configs/run.yaml, and
are never used by the slip MLP; MLP test runs and diag runs are never read
here. sigma_gyro and q_bg are not tuned: they are fixed to the sensor values.

Method (identical for L0 and L1)
--------------------------------
chi_cal : one constant, least squares over all tuning runs (pooled soils) of
          the no-slip encoder yaw rate against the true yaw rate.
s_cal   : one constant (D18, used by L0 only), least squares over all tuning
          runs (pooled soils) of the true forward speed against the no-slip
          encoder forward speed: effective wheel-radius scale.
Stage 1 : random search, the same candidates (configs/ekf_tuning.yaml: number,
          seed, ranges) for both modes; objective (D19) = mean over tuning runs
          of [position RMSE / path length + heading RMSE in rad]. A heading
          error of theta rad makes the position drift theta m per m travelled,
          so both terms are on the same scale; no extra weight.
Stage 2 : q_pos from a fixed log-spaced grid by the 95 % ellipse containment rule
          (see configs/ekf_tuning.yaml).
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
import yaml

from sim_core import CONFIG_DIR, load_robot_config, load_run_config
from logger import SPLIT_DIRS, _git
from ekf import EKF, MODES, containment_95

TRAIN_DIR = SPLIT_DIRS["training"]


def load_tuning_config():
    with open(CONFIG_DIR / "ekf_tuning.yaml") as f:
        return yaml.safe_load(f)


def tuning_run_list(tcfg):
    runs, idx = [], 0
    for g in tcfg["runs"]["groups"]:
        for j in range(int(tcfg["runs"]["per_group"])):
            runs.append({"index": idx,
                         "run_id": f"{tcfg['runs']['id_prefix']}_{g['name']}_{idx:02d}",
                         "group": g["name"], "soil": g.get("soil"), "field": g.get("field"),
                         "group_index": j, "seed": int(tcfg["runs"]["seed_base"]) + idx,
                         "purpose": tcfg["runs"]["purpose"]})
            idx += 1
    return runs


def generate(tcfg):
    """Create the tuning runs with the excitation policy of gen_training.py."""
    from gen_training import load_training_config, run_one
    cfg = load_training_config()
    # every run starts with the common standstill (configs/run.yaml)
    cfg["policy"]["settle_s"] = float(load_run_config()["standstill_s"])
    todo = []
    for run in tuning_run_list(tcfg):
        js = TRAIN_DIR / f"{run['run_id']}.json"
        if js.exists() and json.load(open(js)).get("finished_normally"):
            continue
        for p in (js, TRAIN_DIR / f"{run['run_id']}.parquet"):
            if p.exists():
                p.unlink()
        todo.append(run)
    print(f"tune_ekf --generate: {len(todo)} tuning runs to create", flush=True)
    wall0 = time.time()
    if todo:
        with mp.get_context("spawn").Pool(min(len(todo), int(cfg["workers"]))) as pool:
            res = pool.map(run_one, [(r, cfg, "training") for r in todo])
        for r in res:
            if r["status"] != "done":
                print(f"  {r['run_id']}: {r['status']}\n{r.get('error', '')}")
        ok = sum(r["status"] == "done" for r in res)
        print(f"SUMMARY: {ok} of {len(todo)} tuning runs done, elapsed {time.time() - wall0:.0f} s")
        return 0 if ok == len(todo) else 1
    return 0


def load_tuning_runs(tcfg):
    """Tuning runs with their slip estimates (frozen estimator, run as online)."""
    from slip_estimator import SlipEstimator, slip_series
    import torch
    torch.set_num_threads(1)
    est = SlipEstimator(load_estimator_version())
    runs = []
    for run in tuning_run_list(tcfg):
        meta = json.load(open(TRAIN_DIR / f"{run['run_id']}.json"))
        assert meta["purpose"] == tcfg["runs"]["purpose"] and meta["split"] == "training" \
            and meta["finished_normally"], f"{run['run_id']} is not a valid tuning run"
        df = pd.read_parquet(TRAIN_DIR / f"{run['run_id']}.parquet")
        lam, var = slip_series(df, est)
        xt, yt = df.true_x.to_numpy(), df.true_y.to_numpy()
        runs.append({"run_id": run["run_id"], "group": run["group"], "df": df,
                     "start": tuple(meta["start_pose"]), "lam": lam, "var": var,
                     "xt": xt, "yt": yt, "yaw": df.true_yaw.to_numpy(),
                     "path": float(np.sum(np.hypot(np.diff(xt), np.diff(yt))))})
    return runs


def load_estimator_version():
    from slip_estimator import load_estimator_config
    return load_estimator_config()["version"]


def calibrate_chi(runs, r, track):
    """chi_cal = argmin sum (w_enc - chi * w_true)^2 over all tuning runs,
    w_enc = no-slip encoder yaw rate with the nominal track."""
    num = den = 0.0
    for run in runs:
        df = run["df"]
        w_enc = r * (0.5 * (df.meas_w_FR + df.meas_w_RR)
                     - 0.5 * (df.meas_w_FL + df.meas_w_RL)).to_numpy() / track
        w_true = df.true_wz.to_numpy()
        num += float(np.sum(w_enc * w_true))
        den += float(np.sum(w_true * w_true))
    return num / den


def calibrate_s(runs, r):
    """s_cal = argmin sum (v_true - s * v_enc)^2 over all tuning runs,
    v_enc = no-slip encoder forward speed r * mean(w), v_true = TRUE forward
    speed of the chassis (body frame). Calibration step, tuning runs only."""
    num = den = 0.0
    for run in runs:
        df = run["df"]
        v_enc = r * 0.25 * (df.meas_w_FL + df.meas_w_RL + df.meas_w_FR + df.meas_w_RR).to_numpy()
        v_true = df.true_vx.to_numpy()
        num += float(np.sum(v_enc * v_true))
        den += float(np.sum(v_enc * v_enc))
    return num / den


_RUNS = None        # tuning runs, loaded once per worker process


def _init_worker(tcfg):
    global _RUNS
    _RUNS = load_tuning_runs(tcfg)


def evaluate(args):
    """Objective and containment of one (mode, params) on the tuning runs."""
    mode, params, r, track = args
    ekf = EKF(mode, params, track, r)
    obj, cont, pos, head = [], [], [], []
    for run in _RUNS:
        states, Pxy = ekf.run_offline(run["df"], run["start"], run["lam"], run["var"])
        rmse = float(np.sqrt(np.mean((states[:, 0] - run["xt"]) ** 2
                                     + (states[:, 1] - run["yt"]) ** 2)))
        dth = (states[:, 2] - run["yaw"] + np.pi) % (2.0 * np.pi) - np.pi
        hrmse = float(np.sqrt(np.mean(dth ** 2)))                 # rad
        pos.append(rmse / run["path"])
        head.append(hrmse)
        obj.append(rmse / run["path"] + hrmse)
        cont.append(containment_95(states, Pxy, run["xt"], run["yt"]))
    return float(np.mean(obj)), float(np.mean(cont)), float(np.mean(pos)), float(np.mean(head))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generate", action="store_true", help="create the tuning runs and exit")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES),
                    help="modes to tune; the others keep their parameters from the existing "
                         "configs/ekf.yaml (e.g. --modes L1 after a new slip estimator: "
                         "L0 does not use lambda_hat)")
    args = ap.parse_args()
    tcfg = load_tuning_config()
    if args.generate:
        return generate(tcfg)

    wall0 = time.time()
    robot = load_robot_config()
    r, track = float(robot["wheel"]["radius"]), float(robot["track"])
    _init_worker(tcfg)
    runs = _RUNS
    chi_cal = calibrate_chi(runs, r, track)
    print(f"tuning runs: {len(runs)} ({', '.join(x['run_id'] for x in runs)})")
    s_cal = calibrate_s(runs, r)
    print(f"chi_cal (pooled soils) = {chi_cal:.4f}")
    print(f"s_cal (pooled soils, L0 only) = {s_cal:.4f}", flush=True)
    kept = [m for m in MODES if m not in args.modes]
    old = yaml.safe_load(open(CONFIG_DIR / "ekf.yaml")) if kept else None
    if kept:
        assert abs(float(old["chi_cal"]) - chi_cal) < 1e-9, "chi_cal changed: tuning runs differ"
        assert abs(float(old["s_cal"]) - s_cal) < 1e-9, "s_cal changed: tuning runs differ"
        assert old["tuning"]["tuning_run_ids"] == [x["run_id"] for x in runs]
        print(f"modes tuned now: {args.modes} (slip estimator {load_estimator_version()}); "
              f"kept unchanged from configs/ekf.yaml: {kept}", flush=True)

    fixed = {k: float(v) for k, v in tcfg["fixed"].items()}
    # sigma_gyro: fixed to the sensor value, density * sqrt(rate) (not tuned)
    from sensors import load_sensor_config
    scfg = load_sensor_config()
    fixed["sigma_gyro"] = float(np.radians(float(scfg["gyro_z"]["noise_density_dps_sqrtHz"]))
                                * np.sqrt(float(scfg["rate_hz"])))
    # q_bg: fixed to the sensor's bias random walk (not tuned)
    fixed["q_bg"] = float(scfg["gyro_z"]["bias_walk_rads_sqrts"])
    print(f"fixed to the sensor values: sigma_gyro = {fixed['sigma_gyro']:.6f} rad/s, "
          f"q_bg = {fixed['q_bg']:g} rad/s/sqrt(s)", flush=True)
    rng = np.random.default_rng(int(tcfg["search"]["seed"]))
    names = list(tcfg["search"]["ranges"])
    cands = []
    for _ in range(int(tcfg["search"]["n_candidates"])):
        c = {}
        for k in names:
            lo, hi = (float(v) for v in tcfg["search"]["ranges"][k])
            c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        cands.append(c)

    def full(c, q_pos):
        return {**c, "q_pos": float(q_pos), **fixed, "chi_cal": chi_cal, "s_cal": s_cal}

    q_lo, q_hi = (float(v) for v in tcfg["q_pos"]["range"])
    grid = [float(f"{v:.4g}") for v in np.geomspace(q_lo, q_hi, int(tcfg["q_pos"]["n_grid"]))]
    print(f"q_pos grid ({len(grid)} values, log-spaced in [{q_lo:g}, {q_hi:g}]): {grid}", flush=True)
    target = float(tcfg["q_pos"]["target"])
    result = {}
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker,
                                      initargs=(tcfg,)) as pool:
        for mode in kept:
            result[mode] = {"params": {k: float(v) for k, v in old[mode].items()},
                            **old["tuning"]["details"][mode]}
            print(f"{mode}: kept, objective {result[mode]['objective']:.5f}; "
                  + ", ".join(f"{k} = {v:.5g}" for k, v in result[mode]["params"].items()))
        for mode in args.modes:
            # stage 1: same candidates for both modes (q_pos does not change the objective)
            res = pool.map(evaluate, [(mode, full(c, 0.0), r, track) for c in cands])
            objs = np.array([x[0] for x in res])
            best = int(np.argmin(objs))
            # stage 2: q_pos by the containment rule
            res2 = pool.map(evaluate, [(mode, full(cands[best], q), r, track) for q in grid])
            conts = [x[1] for x in res2]
            ok = [i for i, c in enumerate(conts) if c >= target]
            iq = ok[0] if ok else len(grid) - 1
            result[mode] = {
                "params": {**cands[best], "q_pos": grid[iq]},
                "objective": float(objs[best]),
                "objective_position_part": float(res[best][2]),
                "objective_heading_part_rad": float(res[best][3]),
                "objective_median_of_candidates": float(np.median(objs)),
                "objective_worst_of_candidates": float(np.max(objs)),
                "best_candidate_index": best,
                "containment_95_tuning": float(conts[iq]),
                "containment_by_q_pos": {str(q): float(c) for q, c in zip(grid, conts)},
            }
            print(f"{mode}: best candidate #{best}: objective (mean of position RMSE / path + "
                  f"heading RMSE in rad) = {objs[best]:.5f} = {res[best][2]:.5f} + {res[best][3]:.5f} "
                  f"(median of {len(cands)}: {np.median(objs):.5f}); q_pos = {grid[iq]} "
                  f"-> containment on tuning runs {conts[iq]:.3f}", flush=True)
            print("    " + ", ".join(f"{k} = {v:.5g}" for k, v in result[mode]["params"].items()))

    out = {
        "_comment": "Written by src/tune_ekf.py - do not edit by hand. "
                    "Units: sigma_odo_v m/s, sigma_odo_w and sigma_gyro rad/s, q_v m/s/sqrt(s), "
                    "q_w and q_bg rad/s/sqrt(s), q_pos m/sqrt(s). "
                    "sigma_gyro and q_bg are fixed to the sensor values (not tuned).",
        "chi_cal": float(chi_cal),
        "s_cal": float(s_cal),
        "fixed": fixed,
        "L0": result["L0"]["params"],
        "L1": result["L1"]["params"],
        "tuning": {
            "objective": "mean over tuning runs of [position RMSE / path length + heading RMSE in rad] (D19)",
            "objective_L0": result["L0"]["objective"],
            "objective_L1": result["L1"]["objective"],
            "details": {m: {k: v for k, v in result[m].items() if k != "params"} for m in MODES},
            "n_candidates": int(tcfg["search"]["n_candidates"]),
            "search_seed": int(tcfg["search"]["seed"]),
            "ranges": {k: [float(v) for v in tcfg["search"]["ranges"][k]] for k in names},
            "q_pos_grid": grid, "q_pos_target": target,
            "tuning_run_ids": [x["run_id"] for x in runs],
            "tuning_purpose": tcfg["runs"]["purpose"],
            "tuning_standstill_s": float(load_run_config()["standstill_s"]),
            "superseded_tuning_runs": tcfg["runs"]["superseded"],
            "slip_estimator_version": load_estimator_version(),
            "slip_estimator_version_at_tuning": {
                **{m: (old["tuning"].get("slip_estimator_version_at_tuning", {}).get(
                    m, old["tuning"]["slip_estimator_version"])) for m in kept},
                **{m: load_estimator_version() for m in args.modes}},
            "modes_tuned_in_last_run": list(args.modes),
            "git_commit": _git("rev-parse", "HEAD"),
        },
    }
    with open(CONFIG_DIR / "ekf.yaml", "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(f"SUMMARY: wrote configs/ekf.yaml | chi_cal {chi_cal:.4f} | s_cal {s_cal:.4f} | objective L0 "
          f"{result['L0']['objective']:.5f}, L1 {result['L1']['objective']:.5f} | "
          f"{time.time() - wall0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
