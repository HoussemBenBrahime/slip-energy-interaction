"""energy_model.py - Step 6: predicted-energy model used by planner P1.

Model (per 1 s window):
    P_hat = P_static + v * (a[soil] + b * lambda_hat + c * kappa + d * F)
        v          commanded speed [m/s]
        soil       soil class under the robot
        lambda_hat mean slip estimate of the frozen slip_mlp (sides averaged)
        kappa      |commanded curvature| [1/m]
        F          drawbar load of the implement [N] (a known run setting)
    energy_per_metre = P_hat / (v * (1 - lambda_hat))      [J per true metre]
A "map-only" variant (b = 0, no lambda_hat term) is fitted the same way for
comparison.

Target of the fit: SENSOR power
    P_meas = sum over wheels max(0, meas_tau * meas_w) + P_static
never the true outcome energy (E_motor) - PROJECT_CONTEXT, P1 mechanism.

    python src/energy_model.py --generate   create the 24 energy-fit runs
                                            (clean git tree needed)
    python src/energy_model.py              fit and write models/energy_<version>.json

Later steps use EnergyModel (power / energy_per_metre).
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sim_core import ROOT, CONFIG_DIR, WHEEL_NAMES, load_robot_config, load_run_config
from logger import SPLIT_DIRS, _git

TRAIN_DIR = SPLIT_DIRS["training"]
MODELS_DIR = ROOT / "models"
RATE_HZ = 100.0


def _estimator_version():
    from slip_estimator import load_estimator_config
    return load_estimator_config()["version"]


def load_energy_config():
    with open(CONFIG_DIR / "energy.yaml") as f:
        return yaml.safe_load(f)


def run_list(ecfg):
    runs, idx = [], 0
    for g in ecfg["runs"]["groups"]:
        for j in range(int(ecfg["runs"]["per_group"])):
            runs.append({"index": idx,
                         "run_id": f"{ecfg['runs']['id_prefix']}_{g['name']}_{idx:02d}",
                         "group": g["name"], "soil": g.get("soil"), "field": g.get("field"),
                         "group_index": j, "seed": int(ecfg["runs"]["seed_base"]) + idx,
                         "purpose": ecfg["runs"]["purpose"]})
            idx += 1
    return runs


def split_runs(ecfg):
    """Fixed seeded split by run: (fit ids, held-out ids)."""
    rng = np.random.default_rng(int(ecfg["split"]["seed"]))
    runs = run_list(ecfg)
    groups = [g["name"] for g in ecfg["runs"]["groups"]]
    held = []
    for g in groups:                                   # one held-out run per group
        held.append(str(rng.choice([r["run_id"] for r in runs if r["group"] == g])))
    extra = int(ecfg["split"]["n_heldout"]) - len(groups)
    for g in rng.choice(groups, size=extra, replace=False):      # more, from distinct groups
        held.append(str(rng.choice([r["run_id"] for r in runs
                                    if r["group"] == g and r["run_id"] not in held])))
    fit = [r["run_id"] for r in runs if r["run_id"] not in held]
    return fit, sorted(held)


def generate(ecfg):
    """Create the energy-fit runs with the excitation policy of gen_training.py."""
    from gen_training import load_training_config, run_one
    cfg = load_training_config()
    cfg["policy"]["settle_s"] = float(load_run_config()["standstill_s"])   # common standstill
    todo = []
    for run in run_list(ecfg):
        js = TRAIN_DIR / f"{run['run_id']}.json"
        if js.exists() and json.load(open(js)).get("finished_normally"):
            continue
        for p in (js, TRAIN_DIR / f"{run['run_id']}.parquet"):
            if p.exists():
                p.unlink()
        todo.append(run)
    print(f"energy_model --generate: {len(todo)} energy-fit runs to create", flush=True)
    wall0 = time.time()
    if not todo:
        return 0
    with mp.get_context("spawn").Pool(min(len(todo), int(cfg["workers"]))) as pool:
        res = pool.map(run_one, [(r, cfg, "training") for r in todo])
    for r in res:
        if r["status"] != "done":
            print(f"  {r['run_id']}: {r['status']}\n{r.get('error', '')}")
    ok = sum(r["status"] == "done" for r in res)
    print(f"SUMMARY: {ok} of {len(todo)} energy-fit runs done, elapsed {time.time() - wall0:.0f} s")
    return 0 if ok == len(todo) else 1


def run_windows(run_id, ecfg, est=None, folder=TRAIN_DIR):
    """1 s windows of one run (driving phase only). One row per window with
    the model features, the sensor-power target and, FOR EVALUATION ONLY, the
    true outcome energy of the window."""
    from slip_estimator import SlipEstimator, slip_series, load_estimator_config
    robot = load_robot_config()
    r, track = float(robot["wheel"]["radius"]), float(robot["track"])
    p_static = float(robot["static_power"])
    standstill = float(load_run_config()["standstill_s"])
    n = int(round(float(ecfg["window_s"]) * RATE_HZ))
    df = pd.read_parquet(folder / f"{run_id}.parquet")
    if est is None:
        est = SlipEstimator(load_estimator_config()["version"])
    lam, _ = slip_series(df, est)                       # frozen slip_mlp, as online
    lam_mean = 0.5 * (lam[:, 0] + lam[:, 1])
    # sensor power: sum over wheels of max(0, meas_tau * meas_w)
    p_sens = sum(np.maximum(0.0, df[f"meas_tau_{w}"].to_numpy() * df[f"meas_w_{w}"].to_numpy())
                 for w in WHEEL_NAMES)
    v_cmd = r * 0.5 * (df.cmd_w_left.to_numpy() + df.cmd_w_right.to_numpy())
    yaw_cmd = r * (df.cmd_w_right.to_numpy() - df.cmd_w_left.to_numpy()) / track
    kappa = np.abs(yaw_cmd) / np.where(v_cmd > 1e-6, v_cmd, np.nan)
    t = df.t.to_numpy()
    e_true = (df.E_motor + df.E_static).to_numpy()      # TRUE outcome energy: evaluation only
    # Soil class under the robot from the TRUE position: allowed here because
    # this is an OFFLINE calibration of the energy model (the planner later
    # uses the soil map at the ESTIMATED position).
    soil = df.true_soil.to_numpy()
    # distance of the chassis to the terrain edge (true position): used only to
    # drop fit windows near the edge (D15)
    size = json.load(open(folder / f"{run_id}.json"))["terrain_size"]
    near = np.minimum(size[0] / 2 - df.true_x.abs().to_numpy(),
                      size[1] / 2 - df.true_y.abs().to_numpy()) < float(ecfg["edge_min_m"])
    start = int(np.searchsorted(t, standstill + 1e-9))  # first row after the standstill
    rows = []
    for i in range(start, len(df) - n + 1, n):
        sl = slice(i, i + n)
        vals, counts = np.unique(soil[sl], return_counts=True)
        rows.append({
            "run_id": run_id, "t0": float(t[i]) - 1.0 / RATE_HZ,
            "soil": str(vals[np.argmax(counts)]),
            "lambda_hat": float(np.mean(lam_mean[sl])),
            "v": float(np.mean(v_cmd[sl])),
            "kappa": float(np.mean(kappa[sl])),
            "F": float(df.drawbar_N.to_numpy()[sl].mean()),
            "P_meas": float(np.mean(p_sens[sl])) + p_static,
            "E_true_window": float(e_true[i + n - 1] - e_true[i - 1]),
            "n_rows_near_edge": int(near[sl].sum()),
        })
    return pd.DataFrame(rows)


def _windows_worker(args):
    import torch
    torch.set_num_threads(1)
    return run_windows(*args)


def all_windows(run_ids, ecfg):
    with mp.get_context("spawn").Pool(min(len(run_ids), 24)) as pool:
        return pd.concat(pool.map(_windows_worker, [(rid, ecfg) for rid in run_ids]),
                         ignore_index=True)


class EnergyModel:
    """Predicted power and energy per metre. coef: dict with a (per soil), b, c, d."""

    def __init__(self, coef: dict, p_static: float, lambda_prior: dict | None = None):
        # lambda_prior[soil]: median lambda_hat of the soil on the fit windows
        # (key "median_lambda_hat" of the model file); the prior slip of P1's cost map
        self.lambda_prior = {k: float(v) for k, v in (lambda_prior or {}).items()}
        self.a = {k: float(v) for k, v in coef["a"].items()}
        self.b, self.c, self.d = float(coef["b"]), float(coef["c"]), float(coef["d"])
        self.p_static = float(p_static)

    @classmethod
    def load(cls, version: str = "v1", variant: str = "full", models_dir: Path | None = None):
        info = json.load(open((models_dir or MODELS_DIR) / f"energy_{version}.json"))
        return cls(info[variant], info["p_static"], info.get("median_lambda_hat"))

    def power(self, soil, lambda_hat, kappa, F, v):
        """P_hat [W]. Arguments may be scalars or arrays (soil: name or array of names)."""
        a = self.a[soil] if isinstance(soil, str) else np.array([self.a[s] for s in soil])
        return self.p_static + v * (a + self.b * lambda_hat + self.c * kappa + self.d * F)

    def energy_per_metre(self, soil, lambda_hat, kappa, F, v):
        """Predicted energy per TRUE metre [J/m] = P_hat / (v * (1 - lambda_hat)):
        the cost planner P1 uses."""
        return self.power(soil, lambda_hat, kappa, F, v) / (v * (1.0 - lambda_hat))


def fit(win, soils, p_static, use_lambda=True):
    """Least squares of P_meas - P_static = v * (a[soil] + b*lambda + c*kappa + d*F)."""
    v = win.v.to_numpy()
    cols = [v * (win.soil == s).to_numpy() for s in soils]
    if use_lambda:
        cols.append(v * win.lambda_hat.to_numpy())
    cols += [v * win.kappa.to_numpy(), v * win.F.to_numpy()]
    X = np.stack(cols, axis=1)
    beta, *_ = np.linalg.lstsq(X, win.P_meas.to_numpy() - p_static, rcond=None)
    k = len(soils)
    coef = {"a": {s: float(beta[i]) for i, s in enumerate(soils)},
            "b": float(beta[k]) if use_lambda else 0.0,
            "c": float(beta[-2]), "d": float(beta[-1])}
    return coef


def mape(p_hat, p_meas):
    return float(100.0 * np.mean(np.abs(p_hat - p_meas) / p_meas))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generate", action="store_true", help="create the energy-fit runs and exit")
    args = ap.parse_args()
    ecfg = load_energy_config()
    if args.generate:
        return generate(ecfg)

    wall0 = time.time()
    version, soils = ecfg["version"], list(ecfg["soils"])
    p_static = float(load_robot_config()["static_power"])
    fit_ids, held_ids = split_runs(ecfg)
    for rid in fit_ids + held_ids:
        meta = json.load(open(TRAIN_DIR / f"{rid}.json"))
        assert meta["purpose"] == ecfg["runs"]["purpose"] and meta["split"] == "training" \
            and meta["finished_normally"], f"{rid} is not a valid energy-fit run"
    win = all_windows(fit_ids, ecfg)                    # FIT runs only
    # D15: windows with any row closer than edge_min_m to the terrain edge are not fitted
    bad = win[win.n_rows_near_edge > 0]
    print(f"rows excluded from the fit (chassis closer than {float(ecfg['edge_min_m']):g} m to the "
          f"terrain edge, D15): fit runs: {int(bad.n_rows_near_edge.sum())} rows near the edge in "
          f"{len(bad)} of {len(win)} windows; these windows ({len(bad) * int(round(float(ecfg['window_s']) * RATE_HZ))} "
          f"rows) are dropped  {bad.groupby('run_id').size().to_dict() if len(bad) else ''}")
    print("  (held-out and high-load runs are evaluation only: nothing is excluded there)")
    win = win[win.n_rows_near_edge == 0].reset_index(drop=True)
    print(f"energy-fit runs: {len(fit_ids)} fit / {len(held_ids)} held-out; "
          f"{len(win)} fit windows of {ecfg['window_s']} s; held-out: {held_ids}")
    out = {
        "version": version,
        "model": "P_hat = P_static + v * (a[soil] + b*lambda_hat + c*kappa + d*F); "
                 "energy_per_metre = P_hat / (v * (1 - lambda_hat))",
        "units": {"a": "N", "b": "N", "c": "N.m", "d": "-", "P": "W", "v": "m/s",
                  "kappa": "1/m", "F": "N"},
        "target": "sensor power: sum over wheels max(0, meas_tau*meas_w) + P_static "
                  "(never the true outcome energy)",
        "p_static": p_static, "window_s": float(ecfg["window_s"]), "soils": soils,
        "standstill_s": float(load_run_config()["standstill_s"]),
    }
    for variant, use_lambda in (("full", True), ("map_only", False)):
        coef = fit(win, soils, p_static, use_lambda)
        model = EnergyModel(coef, p_static)
        coef["fit_mape_pct"] = mape(model.power(win.soil.to_numpy(), win.lambda_hat.to_numpy(),
                                                win.kappa.to_numpy(), win.F.to_numpy(),
                                                win.v.to_numpy()), win.P_meas.to_numpy())
        out[variant] = coef
        print(f"{variant:<9}: a = " + ", ".join(f"{s} {coef['a'][s]:.3f}" for s in soils)
              + f" | b = {coef['b']:.3f} | c = {coef['c']:.3f} | d = {coef['d']:.4f} | "
              f"fit MAPE {coef['fit_mape_pct']:.2f} %")
    out.update({
        # median slip estimate per soil on the fit windows (used as the map default)
        "median_lambda_hat": {s: float(win.lambda_hat[win.soil == s].median()) for s in soils},
        "n_fit_windows": {s: int((win.soil == s).sum()) for s in soils},
        "fit_run_ids": fit_ids, "heldout_run_ids": held_ids,
        "fit_purpose": ecfg["runs"]["purpose"], "split_seed": int(ecfg["split"]["seed"]),
        "slip_estimator_version": _estimator_version(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain") != "",
    })
    json.dump(out, open(MODELS_DIR / f"energy_{version}.json", "w"), indent=1)
    print(f"SUMMARY: wrote models/energy_{version}.json | git {out['git_commit'][:10]} "
          f"dirty={out['git_dirty']} | {time.time() - wall0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
