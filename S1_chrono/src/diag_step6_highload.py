"""diag_step6_highload.py - extra validation of the energy model at high load.

REPORT ONLY, no refit: 4 NEW runs (split "training", purpose
"energy_check_highload", seeds 300124-300127, 60 s with the common standstill,
excitation policy of gen_training.py): 2 wet + 2 sand, drawbar 60-80 N.
Prints the MAPE of models/energy_<version>.json per soil and the predicted / true
energy ratio per run.

Usage:  python src/diag_step6_highload.py     (generation needs a clean git tree)
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import sys

import numpy as np

from sim_core import load_run_config
from logger import SPLIT_DIRS
from energy_model import EnergyModel, all_windows, load_energy_config, mape

TRAIN_DIR = SPLIT_DIRS["training"]
PURPOSE = "energy_check_highload"
RUNS = [{"index": i, "run_id": f"echeck_{soil}_{i}", "group": soil, "soil": soil, "field": None,
         "group_index": i, "seed": 300124 + i, "purpose": PURPOSE}
        for i, soil in enumerate(["wet", "wet", "sand", "sand"])]
DRAWBAR_RANGE = [60.0, 80.0]


def main():
    from gen_training import load_training_config, run_one
    cfg = load_training_config()
    cfg["policy"]["settle_s"] = float(load_run_config()["standstill_s"])
    cfg["drawbar_range_N"] = DRAWBAR_RANGE
    todo = [r for r in RUNS if not ((TRAIN_DIR / f"{r['run_id']}.json").exists() and json.load(
        open(TRAIN_DIR / f"{r['run_id']}.json")).get("finished_normally"))]
    if todo:
        with mp.get_context("spawn").Pool(len(todo)) as pool:
            res = pool.map(run_one, [(r, cfg, "training") for r in todo])
        for r in res:
            if r["status"] != "done":
                print(f"RUN FAILED: {r['run_id']}: {r['status']}\n{r.get('error', '')}")
                return 1
    ecfg = load_energy_config()
    info = json.load(open(TRAIN_DIR.parent.parent / "models" / f"energy_{ecfg['version']}.json"))
    ids = [r["run_id"] for r in RUNS]
    metas = {i: json.load(open(TRAIN_DIR / f"{i}.json")) for i in ids}
    assert all(m["purpose"] == PURPOSE for m in metas.values())
    assert not set(ids) & set(info["fit_run_ids"] + info["heldout_run_ids"])
    full = EnergyModel.load(ecfg["version"], "full")
    mapo = EnergyModel.load(ecfg["version"], "map_only")
    win = all_windows(ids, ecfg)
    a = (win.soil.to_numpy(), win.lambda_hat.to_numpy(), win.kappa.to_numpy(),
         win.F.to_numpy(), win.v.to_numpy())
    win["P_full"], win["P_map"] = full.power(*a), mapo.power(*a)

    print(f"HIGH-LOAD CHECK of energy_{ecfg['version']} (REPORT ONLY, no refit): "
          f"{len(ids)} new runs, purpose '{PURPOSE}', seeds "
          f"{min(m['seed'] for m in metas.values())}-{max(m['seed'] for m in metas.values())}, "
          f"drawbar {DRAWBAR_RANGE[0]:g}-{DRAWBAR_RANGE[1]:g} N")
    print(f"\nMAPE of P_hat vs P_meas over 1 s windows [%]")
    print(f"{'soil':<6}{'windows':>8}{'P_meas_mean_W':>15}{'mean_lambda_hat':>17}{'full':>8}{'map_only':>10}")
    for s in ["sand", "wet", "all"]:
        d = win if s == "all" else win[win.soil == s]
        print(f"{s:<6}{len(d):>8}{d.P_meas.mean():>15.2f}{d.lambda_hat.mean():>17.4f}"
              f"{mape(d.P_full.to_numpy(), d.P_meas.to_numpy()):>8.2f}"
              f"{mape(d.P_map.to_numpy(), d.P_meas.to_numpy()):>10.2f}")
    print(f"\n{'run':<15}{'soil':<6}{'drawbar_N':>10}{'mean_lambda_hat':>17}{'E_pred_J':>10}"
          f"{'E_true_J':>10}{'pred/true':>10}{'map_only/true':>15}{'J/m_pred':>10}{'J/m_true':>10}")
    w_s = float(info["window_s"])
    import pandas as pd
    for rid in ids:
        d = win[win.run_id == rid]
        ep, em, et = d.P_full.sum() * w_s, d.P_map.sum() * w_s, d.E_true_window.sum()
        # true distance over the same windows (evaluation only)
        df = pd.read_parquet(TRAIN_DIR / f"{rid}.parquet")
        drive = df[df.t > d.t0.min() + 1e-9]
        drive = drive[drive.t <= d.t0.max() + w_s + 1e-9]
        dist = float(np.sum(np.hypot(np.diff(drive.true_x), np.diff(drive.true_y))))
        epm_pred = float(np.mean(full.energy_per_metre(
            d.soil.to_numpy(), d.lambda_hat.to_numpy(), d.kappa.to_numpy(), d.F.to_numpy(),
            d.v.to_numpy())))
        print(f"{rid:<15}{metas[rid]['soil']:<6}{metas[rid]['drawbar_N']:>10.1f}"
              f"{d.lambda_hat.mean():>17.4f}{ep:>10.1f}{et:>10.1f}{ep / et:>10.4f}{em / et:>15.4f}"
              f"{epm_pred:>10.1f}{et / dist:>10.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
