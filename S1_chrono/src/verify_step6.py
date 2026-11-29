"""verify_step6.py - verification of Step 6 (predicted-energy model for P1).

Evaluates models/energy_<version>.json on the 6 HELD-OUT energy-fit runs (never used
in the fit), prints the tables and automatic checks (a)-(e), the report-only
comparison full model vs map-only model, and saves
results/figures/step6_energy_fit.png. Nothing is fitted or tuned here.

Usage:  python src/verify_step6.py
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys

import numpy as np

from sim_core import ROOT
from logger import SPLIT_DIRS
from energy_model import (MODELS_DIR, EnergyModel, all_windows, load_energy_config, mape,
                          run_list, split_runs)

TRAIN_DIR = SPLIT_DIRS["training"]
SOIL_COLORS = {"firm": "C2", "sand": "C1", "wet": "C0"}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ecfg = load_energy_config()
    version, soils = ecfg["version"], list(ecfg["soils"])
    info = json.load(open(MODELS_DIR / f"energy_{version}.json"))
    full = EnergyModel.load(version, "full")
    map_only = EnergyModel.load(version, "map_only")
    fit_ids, held_ids = info["fit_run_ids"], info["heldout_run_ids"]

    print(f"ENERGY MODEL energy_{version}  (git {info['git_commit'][:10]} dirty={info['git_dirty']})")
    print(f"  {info['model']}")
    print(f"  target: {info['target']}")
    print(f"  P_static = {info['p_static']:g} W, window {info['window_s']:g} s, fit on "
          f"{len(fit_ids)} runs ({sum(info['n_fit_windows'].values())} windows: "
          + ", ".join(f"{s} {n}" for s, n in info["n_fit_windows"].items()) + ")")
    print(f"{'variant':<10}" + "".join(f"{'a[' + s + ']':>10}" for s in soils)
          + f"{'b':>10}{'c':>10}{'d':>10}{'fit_MAPE_%':>12}")
    for variant in ("full", "map_only"):
        c = info[variant]
        print(f"{variant:<10}" + "".join(f"{c['a'][s]:>10.3f}" for s in soils)
              + f"{c['b']:>10.3f}{c['c']:>10.3f}{c['d']:>10.4f}{c['fit_mape_pct']:>12.2f}")
    print("  units: a [N], b [N], c [N.m], d [-]; median lambda_hat per soil on the fit windows: "
          + ", ".join(f"{s} {v:.4f}" for s, v in info["median_lambda_hat"].items()))

    win = all_windows(held_ids, ecfg)                     # HELD-OUT runs only
    args = (win.soil.to_numpy(), win.lambda_hat.to_numpy(), win.kappa.to_numpy(),
            win.F.to_numpy(), win.v.to_numpy())
    win["P_full"] = full.power(*args)
    win["P_map"] = map_only.power(*args)
    w_s = float(info["window_s"])
    checks = []

    # ---- (a)
    metas = {rid: json.load(open(TRAIN_DIR / f"{rid}.json")) for rid in fit_ids + held_ids}
    purposes = sorted({m["purpose"] for m in metas.values()})
    seeds = [m["seed"] for m in metas.values()]
    overlap = sorted(set(fit_ids) & set(held_ids))
    split_ok = (sorted(fit_ids), sorted(held_ids)) == tuple(sorted(x) for x in split_runs(ecfg))
    all_ids = {r["run_id"] for r in run_list(ecfg)}
    print(f"\n(a) fit runs: {len(fit_ids)}, held-out runs: {len(held_ids)} {held_ids}; purposes: "
          f"{purposes}; seeds {min(seeds)}..{max(seeds)}; runs in both lists: {overlap}; lists "
          f"match the seeded split of configs/energy.yaml: {split_ok}")
    checks.append(("(a) fit used only purpose 'energy_fit' runs; held-out runs not in fit",
                   purposes == ["energy_fit"] and not overlap and split_ok
                   and len(fit_ids) == 18 and len(held_ids) == 6
                   and set(fit_ids) | set(held_ids) == all_ids
                   and all(metas[r]["split"] == "training" for r in metas)))

    # ---- (b) + report-only comparison
    print(f"\n(b) held-out, {len(win)} windows of {w_s:g} s: MAPE of P_hat vs P_meas [%]")
    print(f"{'soil':<7}{'windows':>8}{'P_meas_mean_W':>15}{'full':>8}{'map_only':>10}"
          f"{'mean_lambda_hat':>17}")
    table = {}
    for s in soils + ["all"]:
        d = win if s == "all" else win[win.soil == s]
        table[s] = (mape(d.P_full.to_numpy(), d.P_meas.to_numpy()),
                    mape(d.P_map.to_numpy(), d.P_meas.to_numpy())) if len(d) else (float("nan"),) * 2
        print(f"{s:<7}{len(d):>8}{d.P_meas.mean():>15.2f}{table[s][0]:>8.2f}{table[s][1]:>10.2f}"
              f"{d.lambda_hat.mean():>17.4f}")
    checks.append(("(b) held-out MAPE of P_hat vs P_meas over 1 s windows <= 15 % overall",
                   table["all"][0] <= 15.0))

    # ---- (c)
    b, c = info["full"]["b"], info["full"]["c"]
    print(f"\n(c) full model: b = {b:.3f} N (slip term), c = {c:.3f} N.m (curvature term), "
          f"d = {info['full']['d']:.4f} (drawbar term)")
    checks.append(("(c) b > 0 and c >= 0", b > 0 and c >= 0))

    # ---- (d)
    print("\n(d) energy_per_metre at lambda_hat = median slip estimate of each soil, F = 40 N, "
          "v = 0.4 m/s, kappa = 0:")
    print(f"{'soil':<7}{'lambda_hat':>11}{'P_hat_W':>9}{'J_per_m_full':>14}{'J_per_m_map_only':>18}")
    epm = {}
    for s in soils:
        lam = info["median_lambda_hat"][s]
        epm[s] = full.energy_per_metre(s, lam, 0.0, 40.0, 0.4)
        # map-only: same slip in the distance term, no slip term in the power
        print(f"{s:<7}{lam:>11.4f}{full.power(s, lam, 0.0, 40.0, 0.4):>9.2f}{epm[s]:>14.2f}"
              f"{map_only.energy_per_metre(s, lam, 0.0, 40.0, 0.4):>18.2f}")
    checks.append(("(d) energy_per_metre: sand > firm", epm["sand"] > epm["firm"]))

    # ---- (e)
    e_pred = win.P_full.to_numpy() * w_s
    e_true = win.E_true_window.to_numpy()
    corr = float(np.corrcoef(e_pred, e_true)[0, 1])
    print(f"\n(e) predicted energy (P_hat x {w_s:g} s) vs TRUE outcome energy "
          f"(E_motor + E_static) per window: correlation = {corr:.4f} over {len(win)} held-out windows")
    print(f"{'run':<16}{'group':<7}{'drawbar_N':>10}{'windows':>8}{'E_pred_J':>10}{'E_true_J':>10}"
          f"{'pred/true':>10}{'E_sensor_J':>11}{'sensor/true':>12}")
    ratios, sens_ratios = [], []
    for rid in held_ids:
        d = win[win.run_id == rid]
        ep, et, es = d.P_full.sum() * w_s, d.E_true_window.sum(), d.P_meas.sum() * w_s
        ratios.append(ep / et)
        sens_ratios.append(es / et)
        print(f"{rid:<16}{metas[rid]['group']:<7}{metas[rid]['drawbar_N']:>10.1f}{len(d):>8}"
              f"{ep:>10.1f}{et:>10.1f}{ep / et:>10.4f}{es:>11.1f}{es / et:>12.4f}")
    print(f"mean ratio predicted / true = {np.mean(ratios):.4f}; mean ratio sensor power / true "
          f"= {np.mean(sens_ratios):.4f}")
    checks.append(("(e) predicted vs TRUE outcome energy: correlation >= 0.9 across held-out windows",
                   corr >= 0.9))

    # ---- report only
    print("\nREPORT ONLY - held-out MAPE [%], full model (with lambda_hat) vs map-only (b = 0):")
    print(f"{'soil':<7}{'full':>8}{'map_only':>10}{'difference':>12}")
    for s in soils + ["all"]:
        print(f"{s:<7}{table[s][0]:>8.2f}{table[s][1]:>10.2f}{table[s][0] - table[s][1]:>+12.2f}")
    diff = table["all"][0] - table["all"][1]
    if diff < -0.5:
        verdict = "YES - lambda_hat improves the power prediction"
    elif diff > 0.5:
        verdict = "NO - lambda_hat makes the power prediction worse"
    else:
        verdict = ("NO - lambda_hat does not change the power prediction materially "
                   "(difference within 0.5 percentage points)")
    print(f"Does lambda_hat improve the prediction of power? {verdict} "
          f"(overall {table['all'][0]:.2f} % vs {table['all'][1]:.2f} %).")
    print("Note: lambda_hat still enters energy_per_metre through the distance term "
          "1 / (1 - lambda_hat) in both variants.")

    # ---- figure
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for s in soils:
        d = win[win.soil == s]
        ax.scatter(d.P_meas, d.P_full, s=12, alpha=0.6, color=SOIL_COLORS[s],
                   label=f"{s} (n = {len(d)}, MAPE {table[s][0]:.1f} %)")
    lim = [0.0, 1.05 * max(win.P_meas.max(), win.P_full.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("measured sensor power P_meas per 1 s window [W]")
    ax.set_ylabel("predicted power P_hat [W]")
    ax.set_title(f"Step 6: energy model energy_{version}, 6 held-out runs "
                 f"(overall MAPE {table['all'][0]:.1f} %)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "step6_energy_fit.png", dpi=150)
    print("\nfigure: results/figures/step6_energy_fit.png")

    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
