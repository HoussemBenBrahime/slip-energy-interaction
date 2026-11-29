"""verify_step4a.py - verification of Step 4a (training dataset for the slip estimator).

Reads data/training_runs/ (written by gen_training.py), prints a summary and a
coverage table per soil group (firm, sand, wet, field), runs the automatic
checks (a)-(h) and saves results/figures/step4a_coverage.png.
Every number is computed from the logged parquet / json files.

Usage:  python src/verify_step4a.py
        python src/verify_step4a.py --train-dir data/archive_unpatched/training_runs \
                                    --figure results/figures/step4a_coverage_unpatched.png
            (same script and checks on an archived dataset; the experiment folder
            of check (h) is then the "experiment_runs" folder next to it)
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_core import ROOT, load_field_config
from logger import SPLIT_DIRS
from gen_training import load_training_config, build_run_list

TRAIN_DIR, EXP_DIR = SPLIT_DIRS["training"], SPLIT_DIRS["experiment"]
SOIL_COLORS = {"firm": "C2", "sand": "C1", "wet": "C0"}
PCT = [5, 50, 95]


def main():
    global TRAIN_DIR, EXP_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--figure", default=None)
    args = ap.parse_args()
    if args.train_dir:
        TRAIN_DIR = Path(args.train_dir).resolve()
        EXP_DIR = TRAIN_DIR.parent / "experiment_runs"
        print(f"dataset folder: {TRAIN_DIR}")
    cfg = load_training_config()
    runs = build_run_list(cfg)
    groups = [g["name"] for g in cfg["groups"]]
    uniform = [g["name"] for g in cfg["groups"] if g.get("soil")]

    # ------------------------------------------------------------ load
    frames, metas, missing = [], {}, []
    for run in runs:
        pq, js = TRAIN_DIR / f"{run['run_id']}.parquet", TRAIN_DIR / f"{run['run_id']}.json"
        if not (pq.exists() and js.exists()):
            missing.append(run["run_id"])
            continue
        metas[run["run_id"]] = json.load(open(js))
        d = pd.read_parquet(pq)
        d["run_id"], d["group"] = run["run_id"], run["group"]
        m = metas[run["run_id"]]
        d["edge_dist"] = np.minimum(m["terrain_size"][0] / 2 - d.true_x.abs(),
                                    m["terrain_size"][1] / 2 - d.true_y.abs())
        frames.append(d)
    if not frames:
        print("no training runs found\n\nALL CHECKS: FAIL")
        return 1
    df = pd.concat(frames, ignore_index=True)
    # outer-side slip: side with the larger commanded wheel speed; straight -> mean of both
    df["slip_outer"] = np.where(df.cmd_w_right > df.cmd_w_left, df.true_slip_right,
                                np.where(df.cmd_w_left > df.cmd_w_right, df.true_slip_left,
                                         0.5 * (df.true_slip_left + df.true_slip_right)))
    df["true_speed"] = np.hypot(df.true_vx, df.true_vy)
    val = df[df.label_valid]

    # ------------------------------------------------------------ summary
    def wall(m):
        return (datetime.fromisoformat(m["wall_end"]) - datetime.fromisoformat(m["wall_start"])
                ).total_seconds()

    print("SUMMARY PER GROUP")
    print(f"{'group':<7}{'runs':>5}{'finished':>9}{'rows':>9}{'valid_frac':>11}{'min_edge_m':>11}"
          f"{'drawbar_min':>12}{'drawbar_max':>12}{'run_wall_s_mean':>16}")
    for g in groups:
        ids = [r["run_id"] for r in runs if r["group"] == g and r["run_id"] in metas]
        d = df[df.group == g]
        dbar = [metas[i]["drawbar_N"] for i in ids]
        print(f"{g:<7}{len(ids):>5}{sum(metas[i]['finished_normally'] for i in ids):>9}{len(d):>9}"
              f"{d.label_valid.mean():>11.4f}{d.edge_dist.min():>11.2f}{min(dbar):>12.1f}"
              f"{max(dbar):>12.1f}{np.mean([wall(metas[i]) for i in ids]):>16.1f}")

    starts = [datetime.fromisoformat(m["wall_start"]) for m in metas.values()]
    ends = [datetime.fromisoformat(m["wall_end"]) for m in metas.values()]
    size_mb = sum(p.stat().st_size for p in TRAIN_DIR.glob("train_*")) / 1e6
    print(f"\ntotal wall time: {(max(ends) - min(starts)).total_seconds():.0f} s from first run "
          f"start to last run end; sum of the {len(metas)} run wall times = "
          f"{sum(wall(m) for m in metas.values()):.0f} s")
    print(f"dataset size: {len(df)} rows ({len(val)} with label_valid), {len(metas)} runs, "
          f"{size_mb:.1f} MB on disk (parquet + json)")
    commits = sorted({m["git_commit"][:10] for m in metas.values()})
    print(f"git commit(s) of the runs: {commits}")

    # ------------------------------------------------------------ (d) coverage
    print("\n(d) COVERAGE: percentiles 5 / 50 / 95 (true values; slip on label_valid rows only)")
    print(f"{'group':<7}{'quantity':<22}{'p5':>9}{'p50':>9}{'p95':>9}")
    cov_ok = True
    for g in groups:
        d, v = df[df.group == g], val[val.group == g]
        ids = [r["run_id"] for r in runs if r["group"] == g and r["run_id"] in metas]
        rows = [("true speed [m/s]", d.true_speed),
                ("|true yaw rate| [rad/s]", d.true_wz.abs()),
                ("drawbar per run [N]", pd.Series([metas[i]["drawbar_N"] for i in ids])),
                ("true_slip_left", v.true_slip_left),
                ("true_slip_right", v.true_slip_right)]
        for name, ser in rows:
            p = np.percentile(ser.dropna(), PCT) if len(ser.dropna()) else [np.nan] * 3
            cov_ok &= bool(np.all(np.isfinite(p)))
            print(f"{g:<7}{name:<22}{p[0]:>9.3f}{p[1]:>9.3f}{p[2]:>9.3f}")

    # ------------------------------------------------------------ checks
    checks = []

    seeds = [m["seed"] for m in metas.values()]
    not_fin = [i for i, m in metas.items() if not m["finished_normally"]]
    dirty = [i for i, m in metas.items() if m["git_dirty"] is not False]
    print(f"\n(a) runs found: {len(metas)} of {len(runs)} (missing: {missing}); not finished: "
          f"{not_fin}; dirty: {dirty}; seeds {min(seeds)}..{max(seeds)}, "
          f"{len(set(seeds))} distinct")
    checks.append(("(a) all 150 runs exist, finished_normally, dirty=False, seeds >= 100000",
                   len(runs) == 150 and not missing and not not_fin and not dirty
                   and min(seeds) >= 100000))

    n_close = int((df.edge_dist < 0.5).sum())
    print(f"(b) minimum distance to the terrain edge over all rows: {df.edge_dist.min():.2f} m; "
          f"rows closer than 0.5 m: {n_close} of {len(df)}")
    checks.append(("(b) robot stayed >= 0.5 m inside the terrain in 100 % of rows", n_close == 0))

    vf = df.groupby("group").label_valid.mean()
    print("(c) label_valid fraction: " + ", ".join(f"{g} {vf[g]:.4f}" for g in groups))
    checks.append(("(c) label_valid fraction >= 0.8 in every group", bool((vf >= 0.8).all())))

    checks.append(("(d) coverage table printed for every group (all percentiles finite)", cov_ok))

    p95 = {g: np.percentile(np.abs(np.concatenate([
        val[val.group == g].true_slip_left.to_numpy(),
        val[val.group == g].true_slip_right.to_numpy()])), 95) for g in uniform}
    print("(e) p95 of |true slip| (both sides, valid rows): "
          + ", ".join(f"{g} {p95[g]:.4f}" for g in uniform))
    checks.append(("(e) p95 of |true slip| > 0.08 in every uniform-soil group",
                   all(v > 0.08 for v in p95.values())))

    med = {g: val[val.group == g].slip_outer.median() for g in uniform}
    print("(f) median true slip (valid rows, outer side or straight): "
          + ", ".join(f"{g} {med[g]:.4f}" for g in uniform))
    checks.append(("(f) median true slip: sand > firm and wet > firm",
                   med["sand"] > med["firm"] and med["wet"] > med["firm"]))

    fld = df[df.group == "field"]
    field_name = next(g["field"] for g in cfg["groups"] if g.get("field"))
    patch_soils = sorted({p[4] for p in load_field_config(field_name)["patches"]})
    frac = fld.true_soil.value_counts(normalize=True)
    print(f"(g) field runs ({len(fld)} rows), share of rows per soil under the robot: "
          + ", ".join(f"{s} {frac.get(s, 0.0):.4f}" for s in sorted(frac.index)))
    checks.append(("(g) field runs: each patch soil in >= 10 % of field-run rows",
                   all(frac.get(s, 0.0) >= 0.10 for s in patch_soils)))

    def splits_in(folder):
        return [json.load(open(p)).get("split") for p in sorted(folder.glob("*.json"))]
    s_train, s_exp = splits_in(TRAIN_DIR), splits_in(EXP_DIR)
    print(f"(h) data/training_runs: {len(s_train)} json, splits {sorted(set(s_train))}; "
          f"data/experiment_runs: {len(s_exp)} json, splits {sorted(set(s_exp))}")
    checks.append(("(h) no 'training' file under data/experiment_runs/ and vice versa",
                   all(s == "training" for s in s_train) and all(s == "experiment" for s in s_exp)))

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    bins = np.linspace(-0.3, 0.8, 111)
    styles = {"firm": "C2", "sand": "C1", "wet": "C0", "field": "k"}
    for g in groups:
        v = val[val.group == g]
        both = np.concatenate([v.true_slip_left.to_numpy(), v.true_slip_right.to_numpy()])
        axes[0].hist(both, bins=bins, density=True, histtype="step", lw=1.6,
                     color=styles.get(g), label=f"{g} (n = {len(both)})")
    axes[0].set_xlabel("true slip, left and right sides (label_valid rows)")
    axes[0].set_ylabel("density")
    axes[0].set_title("True slip per soil group")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    sub = val.iloc[::25]       # every 25th valid row, for a readable scatter
    for soil, col in SOIL_COLORS.items():
        s = sub[sub.true_soil == soil]
        axes[1].scatter(s.drawbar_N, s.slip_outer, s=3, alpha=0.25, color=col, label=soil,
                        rasterized=True)
    axes[1].set_ylim(-0.3, 0.8)
    axes[1].set_xlabel("drawbar load [N]")
    axes[1].set_ylabel("true slip, outer side (or straight)")
    axes[1].set_title("Slip vs drawbar, coloured by soil under the robot (every 25th valid row)")
    leg = axes[1].legend(markerscale=5)
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    axes[1].grid(alpha=0.3)
    out = Path(args.figure).resolve() if args.figure else ROOT / "results" / "figures" / "step4a_coverage.png"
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
    sys.exit(main())
