"""verify_step7a.py - verification of Step 7a (closed-loop mission, P0, L0 / L1).

Runs, in parallel (split "diag", field / mission "test_mission", drawbar 60 N):
  condition A (L0, P0) and B (L1, P0) with the SAME three seeds (paired),
  plus one repeat of (A, first seed) for the reproducibility check.
Prints the per-run table, the automatic checks (a)-(g), the projected wall
time for 390 runs, and saves results/figures/step7a_missions.png.

Usage:  python src/verify_step7a.py
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import inspect
import json
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from sim_core import ROOT, load_field_config, load_run_config
from logger import SPLIT_DIRS

DIAG = SPLIT_DIRS["diag"]
TRAIN_DIR = SPLIT_DIRS["training"]
PREFIX = "verify7a_"
FIELD = MISSION = "test_mission"
DRAWBAR = 60.0
SEEDS = [400000, 400001, 400002]           # paired: A and B use the same seeds
CONDS = {"A": ("L0", "P0"), "B": ("L1", "P0")}
N_EXPERIMENT_RUNS, N_PARALLEL = 390, 24


def job_list():
    jobs = [(c, s, f"{PREFIX}{c}_{s}") for s in SEEDS for c in CONDS]
    jobs.append(("A", SEEDS[0], f"{PREFIX}A_{SEEDS[0]}_repeat"))
    return jobs


def worker(job):
    from mission import run_mission
    cond, seed, run_id = job
    L, P = CONDS[cond]
    try:
        run_mission(FIELD, MISSION, L, P, seed, DRAWBAR, "diag", run_id)
        return run_id, None
    except Exception:
        import traceback
        return run_id, traceback.format_exc()


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    torch.set_num_threads(1)

    DIAG.mkdir(parents=True, exist_ok=True)
    for p in DIAG.glob(PREFIX + "*"):
        p.unlink()
    jobs = job_list()
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        res = pool.map(worker, jobs)
    failed = [(rid, err) for rid, err in res if err]
    for rid, err in failed:
        print(f"RUN FAILED: {rid}\n{err}")
    if failed:
        print("\nALL CHECKS: FAIL")
        return 1

    meta = {rid: json.load(open(DIAG / f"{rid}.json")) for _, _, rid in jobs}
    data = {rid: pd.read_parquet(DIAG / f"{rid}.parquet") for _, _, rid in jobs}
    main_jobs = jobs[:-1]
    standstill = float(load_run_config()["standstill_s"])

    print(f"MISSIONS: field / mission '{MISSION}', drawbar {DRAWBAR:g} N, split diag, paired seeds "
          f"{SEEDS}; A = (L0, P0), B = (L1, P0)")
    print(f"{'run':<26}{'cond':<5}{'seed':>7}{'success':>8}{'goal_err_m':>11}{'est_err_m':>10}"
          f"{'path_m':>8}{'energy_J':>10}{'J_per_m':>9}{'time_s':>8}{'plans':>6}{'wall_s':>7}")
    for cond, seed, rid in jobs:
        o = meta[rid]["outcome"]
        print(f"{rid:<26}{cond:<5}{seed:>7}{str(o['success']):>8}{o['true_goal_error_m']:>11.3f}"
              f"{o['est_goal_error_m']:>10.3f}{o['true_path_length_m']:>8.2f}{o['energy_J']:>10.1f}"
              f"{o['energy_per_true_metre']:>9.2f}{o['mission_time_s']:>8.2f}{o['n_plans']:>6}"
              f"{meta[rid]['wall_time_s']:>7.0f}")
    print(f"{'condition':<10}{'mean_goal_err_m':>16}{'mean_path_m':>12}{'mean_energy_J':>14}"
          f"{'mean_J_per_m':>13}{'mean_time_s':>12}")
    means = {}
    for c in CONDS:
        os_ = [meta[rid]["outcome"] for cc, _, rid in main_jobs if cc == c]
        means[c] = float(np.mean([o["true_goal_error_m"] for o in os_]))
        print(f"{c:<10}{means[c]:>16.3f}{np.mean([o['true_path_length_m'] for o in os_]):>12.2f}"
              f"{np.mean([o['energy_J'] for o in os_]):>14.1f}"
              f"{np.mean([o['energy_per_true_metre'] for o in os_]):>13.2f}"
              f"{np.mean([o['mission_time_s'] for o in os_]):>12.2f}")
    walls = [meta[rid]["wall_time_s"] for _, _, rid in jobs]
    print(f"\nwall time per mission ({len(jobs)} running in parallel): mean {np.mean(walls):.0f} s, "
          f"max {np.max(walls):.0f} s. Projected for {N_EXPERIMENT_RUNS} runs at {N_PARALLEL} in "
          f"parallel: {N_EXPERIMENT_RUNS * np.mean(walls) / N_PARALLEL / 60:.0f} min "
          f"(= {N_EXPERIMENT_RUNS} x mean / {N_PARALLEL}; missions of this length, and assuming "
          f"the same per-run speed with {N_PARALLEL} processes)")

    checks = []
    # (a)
    status = {rid: meta[rid]["outcome"]["status"] for _, _, rid in main_jobs}
    print(f"\n(a) status of the 6 missions: {status}")
    checks.append(("(a) all 6 missions succeed (no timeout)",
                   len(main_jobs) == 6 and all(s == "success" for s in status.values())))
    # (b)
    print(f"(b) mean true final goal error: A = {means['A']:.3f} m, B = {means['B']:.3f} m")
    checks.append(("(b) mean true final goal error: B < A", means["B"] < means["A"]))
    # (c)
    c_ok, detail = True, []
    for s in SEEDS:
        a, b = data[f"{PREFIX}A_{s}"], data[f"{PREFIX}B_{s}"]
        a, b = a[a.t <= standstill + 1e-9], b[b.t <= standstill + 1e-9]
        cols = [c for c in a.columns if c.startswith("meas_")]
        same = len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in cols)
        c_ok &= same
        detail.append(f"seed {s}: {len(cols)} meas_* columns x {len(a)} rows identical = {same}")
    print(f"(c) paired seeds, standstill (t <= {standstill:g} s): " + "; ".join(detail))
    checks.append(("(c) same seed: meas_* of A and B identical during the 5 s standstill", c_ok))
    # (d)
    rms = {rid: float(np.sqrt(np.mean(data[rid].plan_path_dist.dropna() ** 2)))
           for _, _, rid in main_jobs}
    print("(d) RMS distance estimated pose -> current planned path [m]: "
          + ", ".join(f"{rid[len(PREFIX):]} {v:.4f}" for rid, v in rms.items()))
    checks.append(("(d) controller tracking: RMS distance to the planned path < 0.15 m",
                   all(v < 0.15 for v in rms.values())))
    # (e) slip estimator under smooth controller commands
    from slip_estimator import load_estimator_config, slip_labels, SlipEstimator
    from train_slip import RunCache, run_table
    ecfg = load_estimator_config()
    est = SlipEstimator(ecfg["version"])
    split = json.load(open(ROOT / "models" / f"split_{ecfg['version']}.json"))
    cache = RunCache(ecfg["labels"])
    table = run_table().set_index("run_id")
    # Reference: in-distribution test MAE of the CURRENT estimator version per
    # soil (all test runs of that soil group, as in verify_step4b.py).
    # Report only: the like-for-like reference, test runs with drawbar 50-80 N.
    ref, ref_high = {}, {}
    for soil in ("firm", "sand"):
        ids = [i for i in split["indist"]["test"] if table.loc[i, "group"] == soil]
        X, Y = cache.dataset(ids, est.n)
        ref[soil] = float(np.mean(np.abs(est.predict(X)[0] - Y)))
        ids_h = [i for i in ids if 50.0 <= table.loc[i, "drawbar_N"] <= 80.0]
        X, Y = cache.dataset(ids_h, est.n)
        ref_high[soil] = (float(np.mean(np.abs(est.predict(X)[0] - Y))), len(ids_h), len(ids))
    errs = {"firm": [], "sand": []}
    for _, _, rid in main_jobs:
        d = data[rid]
        y = slip_labels(d, ecfg["labels"])                 # TRUE smoothed slip (evaluation only)
        lam = d[["est_lambda_L", "est_lambda_R"]].to_numpy()
        ok = np.isfinite(y).all(axis=1) & np.isfinite(lam).all(axis=1) & (d.phase == "mission").to_numpy()
        for soil in errs:
            sel = ok & (d.true_soil == soil).to_numpy()
            errs[soil].append(np.abs(lam[sel] - y[sel]).ravel())
    e_ok = True
    print(f"(e) lambda_hat MAE vs TRUE smoothed slip on the 6 missions (mission phase, both "
          f"sides); reference = slip_mlp_{ecfg['version']} in-distribution test MAE per soil:")
    for soil in errs:
        e = np.concatenate(errs[soil])
        mae = float(e.mean())
        e_ok &= mae <= 1.5 * ref[soil]
        print(f"     {soil:<5} MAE {mae:.4f} over {len(e)} values; in-distribution test MAE "
              f"{ref[soil]:.4f} ({ref_high[soil][2]} test runs); ratio {mae / ref[soil]:.2f} (limit 1.5)")
        print(f"           REPORT ONLY, like-for-like: test MAE at drawbar 50-80 N = "
              f"{ref_high[soil][0]:.4f} ({ref_high[soil][1]} test runs); ratio "
              f"{mae / ref_high[soil][0]:.2f}")
    checks.append(("(e) lambda_hat MAE per soil <= 1.5 x the in-distribution test MAE of step 4b", e_ok))
    # (f)
    r1, r2 = f"{PREFIX}A_{SEEDS[0]}", f"{PREFIX}A_{SEEDS[0]}_repeat"
    same_out = meta[r1]["outcome"] == meta[r2]["outcome"]
    cols = [c for c in data[r1].columns]
    same_data = len(data[r1]) == len(data[r2]) and all(
        data[r1][c].equals(data[r2][c]) for c in cols)
    print(f"(f) {r1} vs {r2}: outcome dicts identical = {same_out}; all {len(cols)} logged "
          f"columns identical = {same_data}")
    checks.append(("(f) same seed + same condition run twice -> identical outcomes", same_out))
    # (g)
    import controller, planner, mission as mission_mod
    comp = {rid: meta[rid]["component_inputs"] for _, _, rid in jobs}
    keys = {c: sorted({k for m in comp.values() for k in m[c]}) for c in
            ("estimator", "ekf", "planner", "controller")}
    bad = {c: [k for k in ks if k.startswith("true_") or not k.startswith(("meas_", "cmd_", "est_", "plan_"))]
           for c, ks in keys.items()}
    src_true = {m.__name__: ("true_" in inspect.getsource(m) or "sim." in inspect.getsource(m))
                for m in (controller, planner)}
    try:
        mission_mod.guard("test", {"meas_gyro_z": 0.0, "true_x": 1.0}, {})
        guard_works = False
    except AssertionError:
        guard_works = True
    print("(g) inputs recorded at run time (all runs): "
          + "; ".join(f"{c}: {len(ks)} keys, forbidden {bad[c]}" for c, ks in keys.items()))
    print(f"    planner inputs {keys['planner']}, controller inputs {keys['controller']}; "
          f"source of controller.py / planner.py mentions 'true_' or the simulator: {src_true}; "
          f"guard rejects a dict containing a true_* key: {guard_works}")
    checks.append(("(g) no true_* input reaches estimator, EKF, planner or controller",
                   not any(bad.values()) and not any(src_true.values()) and guard_works))

    # ---- figure
    seed = SEEDS[0]
    field = load_field_config(FIELD)
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    for ax, c in zip(axes, CONDS):
        d, m = data[f"{PREFIX}{c}_{seed}"], meta[f"{PREFIX}{c}_{seed}"]
        for x0, x1, y0, y1, soil in field["patches"]:
            ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color="orange", alpha=0.2,
                    label=f"{soil} patch")
        ax.plot(d.true_x, d.true_y, "k-", lw=1.8, label="true path")
        ax.plot(d.est_x, d.est_y, "C3--", lw=1.3, label=f"estimated path ({m['L']})")
        ax.plot(*m["start_pose"][:2], "ks", label="start")
        ax.plot(*m["goal"], "g*", ms=14, label="goal")
        ax.plot(d.true_x.iloc[-1], d.true_y.iloc[-1], "ko")
        o = m["outcome"]
        ax.set_title(f"condition {c} = ({m['L']}, {m['P']}), seed {seed}: true goal error "
                     f"{o['true_goal_error_m']:.2f} m, {o['energy_per_true_metre']:.1f} J per true metre")
        ax.set_ylabel("y [m]")
        ax.set_ylim(-3.5, 3.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=5, loc="lower center")
    axes[1].set_xlabel("x [m]")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "step7a_missions.png", dpi=150)
    print("\nfigure: results/figures/step7a_missions.png")

    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
