"""verify_step4b.py - verification of Step 4b (frozen slip estimator v1).

Loads the frozen model (models/slip_mlp_v1.*), the baselines and LOSO models
(models/slip_v1_aux.pt) and the run split (models/split_v1.json), evaluates
them on the TEST runs only, generates 6 new diag runs for a dead-reckoning
test, prints the tables and automatic checks (a)-(g) and saves the figures.
Nothing is trained or tuned here.

From v2 on (step 4c) it also evaluates the closed-loop-style held-out test set
(24 runs, purpose "mlp_test_cl", never used for training, validation or any
choice): checks (i) and (j), with the archived v1 printed side by side.
From v3 on (D16) the limits of (i) and (j) are the old absolute limits scaled
by the ratio of the median true slip patched / unpatched per soil, computed
here from the two saved verify_step4a.py outputs; the old limits are printed
as report only.

Usage:  python src/verify_step4b.py
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from sim_core import ROOT, SkidSteerSim, load_robot_config, load_run_config
from logger import SPLIT_DIRS
from slip_estimator import (MODELS_DIR, N_BASE, SlipEstimator, SlipMLP, base_features,
                            load_estimator_config, make_windows, sha256_of_list)

SRC = Path(__file__).resolve().parent
DIAG = SPLIT_DIRS["diag"]
PREFIX = "verify4b_"
SETTLE_T, RAMP_T = 0.5, 0.5
DR_TERRAIN, DR_START = (16.0, 16.0), (-2.0, -4.0)
DR_RUNS = {f"{soil}_R{rad:g}": dict(soil=soil, radius=rad, seed=200000 + i, duration=30.0,
                                     speed=0.4, drawbar=40.0)
           for i, (soil, rad) in enumerate((s, r) for s in ("firm", "sand", "wet")
                                           for r in (1.0, 1.5))}
DRAWBAR_BINS = [(0, 25), (25, 50), (50, 80)]
# closed-loop-style test set: limits of checks (i) and (j), per soil under the robot
# OLD absolute limits (set on the unpatched simulator). From D16 on they are REPORT
# ONLY; the blocking limits are these values scaled by the ratio of the median true
# slip, patched / unpatched, per soil, read from the two verify_step4a outputs below.
CL_LIMIT_INSTANT_OLD = {"firm": 0.025, "sand": 0.025, "wet": 0.035}
CL_LIMIT_2S_OLD = {"firm": 0.015, "sand": 0.015, "wet": 0.025}
STEP4A_OUT = {"unpatched": ROOT / "logs" / "verify_step4a_unpatched.txt",
              "patched": ROOT / "logs" / "v3" / "verify_step4a.txt"}
CL_AVG_S = 2.0
GROUPS = ["firm", "sand", "wet", "field"]


def median_slip_4a(path):
    """Median true slip per soil from line (f) of a saved verify_step4a.py output."""
    import re
    line = [l for l in Path(path).read_text().splitlines()
            if l.startswith("(f) median true slip")]
    assert len(line) == 1, f"{path}: line (f) not found"
    return {s_: float(v) for s_, v in re.findall(r"(firm|sand|wet) ([\d.]+)", line[0])}


def scaled_cl_limits():
    """D16: limits of checks (i), (j) = old limit * median slip patched / unpatched,
    per soil, rounded to 3 decimals. Returns (ratio, limit_i, limit_j, medians)."""
    med = {k: median_slip_4a(p) for k, p in STEP4A_OUT.items()}
    ratio = {s_: med["patched"][s_] / med["unpatched"][s_] for s_ in CL_LIMIT_INSTANT_OLD}
    return (ratio, {s_: round(CL_LIMIT_INSTANT_OLD[s_] * ratio[s_], 3) for s_ in ratio},
            {s_: round(CL_LIMIT_2S_OLD[s_] * ratio[s_], 3) for s_ in ratio}, med)


# ====================================================================== diag runs
def run_one(name):
    """Worker: one constant-radius turn, logged with RunLogger (split diag)."""
    from sensors import Sensors, load_sensor_config
    from logger import RunLogger
    spec = DR_RUNS[name]
    sim = SkidSteerSim(spec["soil"], terrain_size=DR_TERRAIN, start_xy=DR_START)
    r, track = sim.wheel_radius, sim.track
    yaw_cmd = spec["speed"] / spec["radius"]
    w_l = (spec["speed"] - yaw_cmd * track / 2.0) / r
    w_r = (spec["speed"] + yaw_cmd * track / 2.0) / r
    sensors = Sensors(sim, load_sensor_config(), spec["seed"])
    x0, y0, yaw0 = sim.pose()
    log = RunLogger(PREFIX + name, "diag", {
        "seed": spec["seed"], "soil": spec["soil"], "speed": spec["speed"],
        "drawbar_N": spec["drawbar"], "radius": spec["radius"], "duration": spec["duration"],
        "start_pose": [x0, y0, yaw0], "terrain_size": list(DR_TERRAIN)})
    tick = sensors.steps_per_tick
    pull_on = False
    for k in range(int(round(spec["duration"] / sim.step))):
        t = sim.time
        if t < SETTLE_T:
            f = 0.0
        else:
            if not pull_on:
                sim.set_drawbar(spec["drawbar"])
                pull_on = True
            f = min(1.0, (t - SETTLE_T) / RAMP_T)
        sim.set_wheel_speeds(f * w_l, f * w_r)
        sim.advance()
        if (k + 1) % tick == 0:
            log.log(sim, sensors.read(sim.time))
    log.close(finished=True)


# ====================================================================== metrics
def metrics(y, mu, var=None):
    err = mu - y
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "r2": float(1.0 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
           "nll": float("nan"), "cov1": float("nan"), "cov2": float("nan"), "n": int(y.size)}
    if var is not None:
        sig = np.sqrt(var)
        out["nll"] = float(np.mean(0.5 * (np.log(var) + err ** 2 / var + np.log(2 * np.pi))))
        out["cov1"] = float(np.mean(np.abs(err) < sig))
        out["cov2"] = float(np.mean(np.abs(err) < 2 * sig))
    return out


def fmt(v, spec=".4f"):
    return "-" if (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def main():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from train_slip import RunCache, run_table

    torch.set_num_threads(1)
    cfg = load_estimator_config()
    version = cfg["version"]
    ratio, CL_LIMIT_INSTANT, CL_LIMIT_2S, med4a = scaled_cl_limits()     # D16
    files = {k: MODELS_DIR / v for k, v in {
        "pt": f"slip_mlp_{version}.pt", "json": f"slip_mlp_{version}.json",
        "aux": f"slip_{version}_aux.pt", "split": f"split_{version}.json"}.items()}
    if not all(p.exists() for p in files.values()):
        print(f"missing model files: {[str(p) for p in files.values() if not p.exists()]}"
              "\n\nALL CHECKS: FAIL")
        return 1

    # ---- start the 6 dead-reckoning diag runs in the background
    DIAG.mkdir(parents=True, exist_ok=True)
    for p in DIAG.glob(PREFIX + "*"):
        p.unlink()
    env = dict(os.environ, OMP_NUM_THREADS="1")
    procs = {n: subprocess.Popen([sys.executable, str(SRC / "verify_step4b.py"), "--one", n],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True) for n in DR_RUNS}

    est = SlipEstimator(version)
    info = est.info
    aux = torch.load(files["aux"], weights_only=True)
    split = json.load(open(files["split"]))
    table = run_table().set_index("run_id")
    cache = RunCache(cfg["labels"])
    n = est.n
    ms = info["metrics"]
    print(f"FROZEN MODEL: slip_mlp_{version}  window {est.window_s} s ({n} samples, "
          f"{n * N_BASE} inputs)  git {info['git_commit'][:10]} dirty={info['git_dirty']}  "
          f"trained {info['trained_utc']}")
    print("window search (validation NLL, lower is better): "
          + ", ".join(f"{w} s: {v['val_nll']:.4f}" for w, v in ms["window_search"].items())
          + f"  -> chosen {est.window_s} s")
    print(f"ridge baseline: alpha {ms['ridge_indist']['alpha']:g} (chosen on validation)")
    print(f"runs: train {len(split['indist']['train'])}, val {len(split['indist']['val'])}, "
          f"test {len(split['indist']['test'])}; LOSO folds: "
          + ", ".join(f"{h} (train {len(f['train'])}, val {len(f['val'])}, test {len(f['test'])})"
                      for h, f in split["loso"].items()))

    # ---- predictions on TEST runs
    def ridge_predict(X, mean, std, r):
        return ((X - mean) / std).astype(np.float64) @ r["W"].numpy() + r["b"].numpy()

    X, Y, meta = cache.dataset(split["indist"]["test"], n, with_meta=True)
    meta["group"] = table.loc[meta.run_id, "group"].to_numpy()
    meta["drawbar"] = table.loc[meta.run_id, "drawbar_N"].to_numpy()
    mu, var = est.predict(X)
    pred = {"indist": {"y": Y, "meta": meta, "mlp": (mu, var),
                       "linear": (ridge_predict(X, est.mean, est.std, aux["ridge_indist"]), None),
                       "zero": (np.zeros_like(Y), None)}}
    del X
    loso = {}
    for held, fold in split["loso"].items():
        a = aux["loso"][held]
        Xh, Yh, _ = cache.dataset(fold["test"], n, with_meta=True)
        model = SlipMLP(n * N_BASE, info["hidden"], info["logvar_clamp"])
        model.load_state_dict(a["state"])
        model.eval()
        mean, std = a["mean"].numpy(), a["std"].numpy()
        with torch.no_grad():
            m_, lv_ = model(torch.from_numpy((Xh - mean) / std))
        loso[held] = {"y": Yh, "mlp": (m_.numpy(), np.exp(lv_.numpy())),
                      "linear": (ridge_predict(Xh, mean, std, a["ridge"]), None),
                      "zero": (np.zeros_like(Yh), None)}
        del Xh

    # ---- metrics table
    print("\nMETRICS (test runs only). cov1/cov2 = share of |error| < 1 sigma / 2 sigma")
    head = (f"{'model':<8}{'split':<13}{'soil':<7}{'side':<5}{'n':>8}{'MAE':>8}{'RMSE':>8}"
            f"{'R2':>8}{'NLL':>8}{'cov1':>7}{'cov2':>7}")
    print(head)
    M = {}
    for model in ("mlp", "linear", "zero"):
        for g in GROUPS:
            sel = (pred["indist"]["meta"].group == g).to_numpy()
            for s, side in enumerate("LR"):
                p, v = pred["indist"][model]
                M[(model, "indist", g, side)] = metrics(
                    pred["indist"]["y"][sel, s], p[sel, s], None if v is None else v[sel, s])
        for held in loso:
            for s, side in enumerate("LR"):
                p, v = loso[held][model]
                M[(model, "loso", held, side)] = metrics(
                    loso[held]["y"][:, s], p[:, s], None if v is None else v[:, s])
    for (model, sp, soil, side), m in M.items():
        name = "indist_test" if sp == "indist" else "loso_heldout"
        print(f"{model:<8}{name:<13}{soil:<7}{side:<5}{m['n']:>8}{m['mae']:>8.4f}{m['rmse']:>8.4f}"
              f"{m['r2']:>8.3f}{fmt(m['nll'], '.3f'):>8}{fmt(m['cov1'], '.3f'):>7}"
              f"{fmt(m['cov2'], '.3f'):>7}")

    # ---- MAE: steady vs transient, and by drawbar bin (in-distribution test, both sides)
    meta, Yt = pred["indist"]["meta"], pred["indist"]["y"]

    def mae_sel(model, sel):
        return float(np.mean(np.abs(pred["indist"][model][0][sel] - Yt[sel]))) if sel.any() \
            else float("nan")

    print("\nMAE, in-distribution test, both sides pooled: steady (>= 0.5 s after a command "
          "change) vs transient")
    print(f"{'soil':<7}{'rows':<11}{'n':>8}{'mlp':>9}{'linear':>9}{'zero':>9}")
    for g in GROUPS + ["all"]:
        gsel = np.ones(len(meta), bool) if g == "all" else (meta.group == g).to_numpy()
        for lab, ssel in (("steady", meta.steady.to_numpy()), ("transient", ~meta.steady.to_numpy())):
            sel = gsel & ssel
            print(f"{g:<7}{lab:<11}{int(sel.sum()):>8}" + "".join(
                f"{mae_sel(m, sel):>9.4f}" for m in ("mlp", "linear", "zero")))
    print("\nMAE, in-distribution test, both sides pooled: by drawbar load of the run")
    print(f"{'soil':<7}{'drawbar_N':<11}{'runs':>5}{'n':>8}{'mlp':>9}{'linear':>9}{'zero':>9}")
    for g in GROUPS + ["all"]:
        gsel = np.ones(len(meta), bool) if g == "all" else (meta.group == g).to_numpy()
        for lo, hi in DRAWBAR_BINS:
            sel = gsel & (meta.drawbar >= lo).to_numpy() & (meta.drawbar < hi).to_numpy()
            print(f"{g:<7}{f'{lo}-{hi}':<11}{meta.run_id[sel].nunique():>5}{int(sel.sum()):>8}"
                  + "".join(f"{fmt(mae_sel(m, sel)):>9}" for m in ("mlp", "linear", "zero")))

    # ---- dead reckoning on the 6 new diag runs
    for name, p in procs.items():
        out, _ = p.communicate()
        if p.returncode != 0:
            print(f"RUN FAILED: {name}\n{out}\n\nALL CHECKS: FAIL")
            return 1
    robot = load_robot_config()
    r = float(robot["wheel"]["radius"])
    dt = 1.0 / 100.0
    dr, paths = {}, {}
    for name, spec in DR_RUNS.items():
        d = pd.read_parquet(DIAG / f"{PREFIX}{name}.parquet")
        m = json.load(open(DIAG / f"{PREFIX}{name}.json"))
        x0, y0, yaw0 = m["start_pose"]
        lam = np.zeros((len(d), 2))                     # no correction until the window is full
        lam[n - 1:] = est.predict(make_windows(base_features(d), n))[0]
        wl = 0.5 * (d.meas_w_FL + d.meas_w_RL).to_numpy()
        wr = 0.5 * (d.meas_w_FR + d.meas_w_RR).to_numpy()
        yaw = yaw0 + np.cumsum(d.meas_gyro_z.to_numpy()) * dt          # heading from the gyro
        mid = 0.5 * (np.concatenate(([yaw0], yaw[:-1])) + yaw)

        def integrate(v):
            return x0 + np.cumsum(v * np.cos(mid)) * dt, y0 + np.cumsum(v * np.sin(mid)) * dt

        xu, yu = integrate(r * (wl + wr) / 2.0)
        xc, yc = integrate(r * (wl * (1 - lam[:, 0]) + wr * (1 - lam[:, 1])) / 2.0)
        xt, yt = d.true_x.to_numpy(), d.true_y.to_numpy()
        late = d.t.to_numpy() > 2.0
        dr[name] = {
            "path": float(np.sum(np.hypot(np.diff(xt), np.diff(yt)))),
            "unc": math.hypot(xu[-1] - xt[-1], yu[-1] - yt[-1]),
            "cor": math.hypot(xc[-1] - xt[-1], yc[-1] - yt[-1]),
            "slip_true": (float(d.true_slip_left[late].mean()), float(d.true_slip_right[late].mean())),
            "slip_hat": (float(lam[late, 0].mean()), float(lam[late, 1].mean())),
            "edge": float(min(DR_TERRAIN[0] / 2 - np.abs(xt).max(), DR_TERRAIN[1] / 2 - np.abs(yt).max())),
        }
        paths[name] = (xt, yt, xu, yu, xc, yc)
    print("\nDEAD RECKONING on 6 new diag runs (seeds 200000-200005, drawbar 40 N, 0.4 m/s, 30 s): "
          "encoders + gyro heading,\nend-position error without / with the (1 - lambda_hat) "
          "correction of each side's speed")
    print(f"{'run':<11}{'path_m':>8}{'err_uncorr_m':>14}{'err_corr_m':>12}{'change_%':>10}"
          f"{'slipL_true':>12}{'slipL_hat':>11}{'slipR_true':>12}{'slipR_hat':>11}{'edge_m':>8}")
    for name, v in dr.items():
        print(f"{name:<11}{v['path']:>8.2f}{v['unc']:>14.3f}{v['cor']:>12.3f}"
              f"{100 * (v['cor'] / v['unc'] - 1):>+10.1f}{v['slip_true'][0]:>12.4f}"
              f"{v['slip_hat'][0]:>11.4f}{v['slip_true'][1]:>12.4f}{v['slip_hat'][1]:>11.4f}"
              f"{v['edge']:>8.2f}")
    mean_unc = float(np.mean([v["unc"] for v in dr.values()]))
    mean_cor = float(np.mean([v["cor"] for v in dr.values()]))
    n_better = sum(v["cor"] < v["unc"] for v in dr.values())
    print(f"mean error: uncorrected {mean_unc:.3f} m, corrected {mean_cor:.3f} m "
          f"({100 * (mean_cor / mean_unc - 1):+.1f} %); corrected is better in {n_better} of 6 runs")

    # ---- closed-loop-style held-out test set (purpose mlp_test_cl)
    import pandas as pd
    import gen_training_cl
    from logger import SPLIT_DIRS as _SD
    cl_ids = [x["run_id"] for x in gen_training_cl.build_run_list(
        gen_training_cl.load_cl_config(), ("test",))]
    cl_purposes = sorted({json.load(open(_SD["training"] / f"{i}.json"))["purpose"] for i in cl_ids})
    standstill = float(load_run_config()["standstill_s"])
    archive = MODELS_DIR / "archive"
    estimators = {version: est}
    if version != "v1" and (archive / "slip_mlp_v1.json").exists():
        estimators = {"v1": SlipEstimator("v1", models_dir=archive), version: est}

    def cl_eval(e):
        """Per-soil instantaneous MAE and MAE of 2 s averages on the mlp_test_cl runs."""
        inst, avg = [], []
        for rid in cl_ids:
            Xc, Yc, mc = cache.dataset([rid], e.n, with_meta=True)
            pc = e.predict(Xc)[0]
            for s_ in (0, 1):
                inst.append(pd.DataFrame({"soil": mc.true_soil.to_numpy(),
                                          "err": np.abs(pc[:, s_] - Yc[:, s_])}))
            d = pd.DataFrame({"bin": np.floor((mc.t.to_numpy() - standstill) / CL_AVG_S),
                              "soil": mc.true_soil.to_numpy(), "hL": pc[:, 0], "hR": pc[:, 1],
                              "yL": Yc[:, 0], "yR": Yc[:, 1]})
            d = d[d.bin >= 0]
            for _, b in d.groupby("bin"):
                if len(b) < 0.5 * CL_AVG_S * 100:          # at least half of the 2 s window valid
                    continue
                soil_ = b.soil.mode().iloc[0]
                avg.append({"soil": soil_, "err": abs(b.hL.mean() - b.yL.mean())})
                avg.append({"soil": soil_, "err": abs(b.hR.mean() - b.yR.mean())})
        inst, avg = pd.concat(inst, ignore_index=True), pd.DataFrame(avg)
        out = {}
        for soil_ in list(CL_LIMIT_INSTANT) + ["all"]:
            i_ = inst if soil_ == "all" else inst[inst.soil == soil_]
            a_ = avg if soil_ == "all" else avg[avg.soil == soil_]
            out[soil_] = {"inst": float(i_.err.mean()), "n_inst": len(i_),
                          "avg": float(a_.err.mean()), "n_avg": len(a_)}
        return out

    cl = {v: cl_eval(e) for v, e in estimators.items()}
    print(f"\nCLOSED-LOOP-STYLE HELD-OUT TEST SET: {len(cl_ids)} runs, purpose {cl_purposes}, "
          f"per soil under the robot, both sides. MAE of lambda_hat vs TRUE smoothed slip.")
    vs = list(cl)
    print(f"{'soil':<6}{'n_inst':>8}" + "".join(f"{v + '_instant':>12}" for v in vs)
          + f"{'limit':>8}{'n_2s':>7}" + "".join(f"{v + '_2s_avg':>12}" for v in vs) + f"{'limit':>8}")
    for soil_ in list(CL_LIMIT_INSTANT) + ["all"]:
        ref_ = cl[version][soil_]
        print(f"{soil_:<6}{ref_['n_inst']:>8}" + "".join(f"{cl[v][soil_]['inst']:>12.4f}" for v in vs)
              + f"{CL_LIMIT_INSTANT.get(soil_, float('nan')):>8.3f}{ref_['n_avg']:>7}"
              + "".join(f"{cl[v][soil_]['avg']:>12.4f}" for v in vs)
              + f"{CL_LIMIT_2S.get(soil_, float('nan')):>8.3f}")

    # ---- checks
    checks = []
    ind = split["indist"]
    overlap = (set(ind["train"]) & set(ind["val"])) | (set(ind["train"]) & set(ind["test"])) \
        | (set(ind["val"]) & set(ind["test"]))
    loso_leak = {h: sorted({table.loc[i, "soil"] for i in f["train"] + f["val"]} & {h})
                 for h, f in split["loso"].items()}
    loso_overlap = {h: len(set(f["train"] + f["val"]) & set(f["test"])) + len(set(f["train"]) & set(f["val"]))
                    for h, f in split["loso"].items()}
    loso_field = any(table.loc[i, "group"] == "field" for f in split["loso"].values()
                     for i in f["train"] + f["val"] + f["test"])
    true_cols = [c for c in info["raw_columns"] + info["input_names"] if "true_" in c]
    print(f"\n(a) in-distribution run ids in more than one of train/val/test: {len(overlap)}; "
          f"LOSO overlaps: {loso_overlap}; held-out soil found in its train/val: {loso_leak}; "
          f"field runs in LOSO: {loso_field}")
    print(f"    model raw input columns: {info['raw_columns']}; containing 'true_': {true_cols}")
    used = set(ind["train"] + ind["val"] + ind["test"]) | {
        i for f in split["loso"].values() for i in f["train"] + f["val"] + f["test"]}
    cl_leak = sorted(set(cl_ids) & used)
    print(f"    closed-loop-style test runs (mlp_test_cl) found in any split list: {cl_leak}")
    checks.append(("(a) splits disjoint by run, LOSO soil absent from its train/val, no true_ input",
                   not overlap and not any(loso_leak.values()) and not any(loso_overlap.values())
                   and not loso_field and not true_cols and not cl_leak
                   and cl_purposes == ["mlp_test_cl"]))

    ratios_b = {(g, s): M[("mlp", "indist", g, s)]["mae"] / M[("zero", "indist", g, s)]["mae"]
                for g in GROUPS for s in "LR"}
    print("(b) in-distribution test, MLP MAE / zero-slip MAE: "
          + ", ".join(f"{g}-{s} {v:.3f}" for (g, s), v in ratios_b.items()))
    checks.append(("(b) in-distribution test: MLP MAE <= 0.5 x zero-slip MAE, every soil group and side",
                   all(v <= 0.5 for v in ratios_b.values())))

    ratios_c = {}
    for held in loso:
        y = loso[held]["y"]
        ratios_c[held] = float(np.mean(np.abs(loso[held]["mlp"][0] - y)) / np.mean(np.abs(y)))
    print("(c) LOSO, MLP MAE / zero-slip MAE on the held-out soil (both sides): "
          + ", ".join(f"{h} {v:.3f}" for h, v in ratios_c.items())
          + "; per side: " + ", ".join(
              f"{h}-{s} {M[('mlp', 'loso', h, s)]['mae'] / M[('zero', 'loso', h, s)]['mae']:.3f}"
              for h in loso for s in "LR"))
    # (c) is REPORT ONLY from D14 on (docs/deviations.md): the experiment uses trained
    # soils only (D3, D11). The numbers are still printed; it does not block.
    report_only = [("(c) LOSO: MLP MAE < zero-slip MAE on every held-out soil",
                    all(v < 1.0 for v in ratios_c.values()))]

    mu, var = pred["indist"]["mlp"]
    err, sig = np.abs(mu - Yt), np.sqrt(var)
    cov1, cov2 = float(np.mean(err < sig)), float(np.mean(err < 2 * sig))
    print(f"(d) calibration, in-distribution test (all soils, both sides): 1-sigma coverage "
          f"{cov1:.4f}, 2-sigma coverage {cov2:.4f}")
    checks.append(("(d) calibration: 1-sigma coverage in [0.55, 0.80], 2-sigma in [0.88, 0.99]",
                   0.55 <= cov1 <= 0.80 and 0.88 <= cov2 <= 0.99))

    print(f"(e) dead reckoning: corrected better in {n_better} of 6 runs; mean error change "
          f"{100 * (mean_cor / mean_unc - 1):+.1f} %")
    checks.append(("(e) dead reckoning: corrected < uncorrected in >= 5 of 6 runs and mean error "
                   "drops >= 30 %", n_better >= 5 and mean_cor <= 0.70 * mean_unc))

    d = pd.read_parquet(DIAG / f"{PREFIX}sand_R1.parquet")
    rows = d[info["raw_columns"]].to_dict("records")[:2000 + n]
    est.reset()
    for row in rows[:n + 200]:                                  # fill the window + warm-up
        est.update(row)
    times = []
    for row in rows[n + 200:]:
        t0 = time.perf_counter()
        est.update(row)
        times.append(time.perf_counter() - t0)
    times = 1e3 * np.array(times)
    print(f"(f) inference, SlipEstimator.update(), batch 1, torch threads = "
          f"{torch.get_num_threads()}: mean {times.mean():.4f} ms, median {np.median(times):.4f} ms, "
          f"p99 {np.percentile(times, 99):.4f} ms, max {times.max():.4f} ms over {len(times)} calls")
    checks.append(("(f) MLP inference < 1 ms per call, single thread, batch size 1",
                   torch.get_num_threads() == 1 and times.mean() < 1.0))

    need = ["window_s", "input_names", "norm_mean", "norm_std", "metrics",
            "train_run_ids_sha256", "git_commit"]
    missing = [k for k in need if k not in info]
    sha_ok = info.get("train_run_ids_sha256") == sha256_of_list(ind["train"])
    est2 = SlipEstimator(version)
    ref_x = est.mean + est.std * np.random.default_rng(0).standard_normal(
        (4, n * N_BASE)).astype(np.float32)
    o1, o2 = est.predict(ref_x), est2.predict(ref_x)
    same = np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1])
    ref = info["reference_check"]
    ref_diff = max(float(np.max(np.abs(o1[0] - np.array(ref["mu"])))),
                   float(np.max(np.abs(o1[1] - np.array(ref["var"])))))
    print(f"(g) files: {', '.join(p.name + (' ok' if p.exists() else ' MISSING') for p in files.values())}; "
          f"missing json fields: {missing}; sha256 of the training run-id list matches the split "
          f"file: {sha_ok}")
    print(f"    two independent reloads give identical outputs: {same}; max difference to the "
          f"reference outputs stored at training time: {ref_diff:.2e}")
    checks.append(("(g) frozen files exist with all fields; reloading gives identical outputs",
                   not missing and sha_ok and same and ref_diff < 1e-5))

    # ---- (i), (j): closed-loop-style held-out test set (limits scaled, D16)
    print("(i)/(j) limits (D16): old limit * median true slip patched / unpatched, per soil, from "
          f"{STEP4A_OUT['patched'].relative_to(ROOT)} and {STEP4A_OUT['unpatched'].relative_to(ROOT)}")
    for s_ in ratio:
        print(f"    {s_:<5} median slip {med4a['patched'][s_]:.4f} / {med4a['unpatched'][s_]:.4f} = "
              f"ratio {ratio[s_]:.4f} | (i) {CL_LIMIT_INSTANT_OLD[s_]} -> {CL_LIMIT_INSTANT[s_]:.3f} | "
              f"(j) {CL_LIMIT_2S_OLD[s_]} -> {CL_LIMIT_2S[s_]:.3f}")
    ci = {s_: cl[version][s_]["inst"] for s_ in CL_LIMIT_INSTANT}
    cj = {s_: cl[version][s_]["avg"] for s_ in CL_LIMIT_2S}
    print("(i) mlp_test_cl runs, instantaneous MAE: " + ", ".join(
        f"{s_} {v:.4f} (limit {CL_LIMIT_INSTANT[s_]:.3f})" for s_, v in ci.items()))
    checks.append(("(i) closed-loop-style test: instantaneous MAE <= scaled limit per soil (D16): "
                   + ", ".join(f"{s_} {v:.3f}" for s_, v in CL_LIMIT_INSTANT.items()),
                   len(cl_ids) == 24 and all(v <= CL_LIMIT_INSTANT[s_] for s_, v in ci.items())))
    print(f"(j) mlp_test_cl runs, MAE of {CL_AVG_S:g} s averages: " + ", ".join(
        f"{s_} {v:.4f} (limit {CL_LIMIT_2S[s_]:.3f})" for s_, v in cj.items()))
    checks.append((f"(j) closed-loop-style test: MAE of 2 s averages <= scaled limit per soil (D16): "
                   + ", ".join(f"{s_} {v:.3f}" for s_, v in CL_LIMIT_2S.items()),
                   len(cl_ids) == 24 and all(v <= CL_LIMIT_2S[s_] for s_, v in cj.items())))
    # old absolute limits: REPORT ONLY (D16)
    report_only_d16 = [
        ("(i-old) closed-loop-style test: instantaneous MAE <= 0.025 firm / sand, <= 0.035 wet",
         len(cl_ids) == 24 and all(v <= CL_LIMIT_INSTANT_OLD[s_] for s_, v in ci.items())),
        ("(j-old) closed-loop-style test: MAE of 2 s averages <= 0.015 firm / sand, <= 0.025 wet",
         len(cl_ids) == 24 and all(v <= CL_LIMIT_2S_OLD[s_] for s_, v in cj.items()))]

    # ---- report only: MLP vs linear
    print("\nREPORT ONLY - MLP vs linear (ridge) MAE, both sides pooled:")
    print(f"{'split':<13}{'soil':<7}{'mlp':>9}{'linear':>9}{'linear/mlp':>12}")
    rel = []
    for sp, soils in (("indist", GROUPS), ("loso", list(loso))):
        for g in soils:
            a = np.mean([M[("mlp", sp, g, s)]["mae"] for s in "LR"])
            b = np.mean([M[("linear", sp, g, s)]["mae"] for s in "LR"])
            rel.append((sp, b / a))
            print(f"{'indist_test' if sp == 'indist' else 'loso_heldout':<13}{g:<7}{a:>9.4f}"
                  f"{b:>9.4f}{b / a:>12.3f}")
    within = all(abs(v - 1.0) <= 0.10 for _, v in rel)
    within_ind = all(abs(v - 1.0) <= 0.10 for sp, v in rel if sp == "indist")
    print(f"linear within 10 % of the MLP everywhere: {'YES' if within else 'NO'} "
          f"(in-distribution test only: {'YES' if within_ind else 'NO'})")

    # ---- figures
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), sharex=True, sharey=True)
    rng = np.random.default_rng(0)
    for ax, g in zip(axes, GROUPS):
        sel = np.flatnonzero((meta.group == g).to_numpy())
        sel = rng.choice(sel, size=min(4000, len(sel)), replace=False)
        for s, (side, col) in enumerate((("left", "C0"), ("right", "C1"))):
            ax.scatter(Yt[sel, s], mu[sel, s], s=3, alpha=0.3, color=col, label=side, rasterized=True)
        ax.plot([-0.3, 0.8], [-0.3, 0.8], "k--", lw=1)
        mae = np.mean([M[("mlp", "indist", g, s)]["mae"] for s in "LR"])
        ax.set_title(f"{g} (test runs, MAE {mae:.4f})")
        ax.set_xlabel("true slip (smoothed label)")
        ax.set_xlim(-0.3, 0.8)
        ax.set_ylim(-0.3, 0.8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("lambda_hat (MLP)")
    axes[0].legend(markerscale=4)
    fig.suptitle(f"Step 4b: slip estimator {version}, predicted vs true slip, in-distribution test runs "
                 f"(4000 random samples per soil group)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "step4b_pred_vs_true.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5))
    for ax, g in zip(axes, ("sand", "wet")):
        rid = next(i for i in ind["test"] if table.loc[i, "group"] == g)
        sel = (meta.run_id == rid).to_numpy()
        t = meta.t[sel].to_numpy()
        ax.plot(t, Yt[sel, 0], "k-", lw=1.0, label="true slip, left side (smoothed label)")
        ax.plot(t, mu[sel, 0], "C3-", lw=1.0, label="lambda_hat")
        ax.fill_between(t, mu[sel, 0] - 2 * sig[sel, 0], mu[sel, 0] + 2 * sig[sel, 0],
                        color="C3", alpha=0.2, label="+/- 2 sigma")
        ax.set_title(f"{g}: test run {rid}, drawbar {table.loc[rid, 'drawbar_N']:.0f} N")
        ax.set_ylabel("slip")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right")
    axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "step4b_timeseries.png", dpi=150)
    plt.close(fig)
    print("\nfigures: results/figures/step4b_pred_vs_true.png, results/figures/step4b_timeseries.png")

    print()
    for name, ok in sorted(checks + report_only + report_only_d16):
        if (name, ok) in report_only:
            print(f"REPORT ONLY (D14, not blocking): {'would pass' if ok else 'would FAIL'}  {name}")
        elif (name, ok) in report_only_d16:
            print(f"REPORT ONLY (D16, old absolute limit, not blocking): "
                  f"{'would pass' if ok else 'would FAIL'}  {name}")
        else:
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":
        run_one(sys.argv[2])
        sys.exit(0)
    sys.exit(main())
