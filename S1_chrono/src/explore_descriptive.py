"""explore_descriptive.py - EXPLORATORY - NOT PRE-REGISTERED.

Written AFTER the pre-registered analysis (src/analyze.py, unchanged) was
run on the experiment. Descriptive tables only: means and counts, no test,
no confidence interval, no decision. Every number comes from the logged
experiment runs (data/experiment_runs).

Per condition (Level 2; Level 3 per (soil, load) cell):
  - mean TRUE metres driven in sand / wet patches (logged outcome
    true_path_in_patches_m) and in the UNMAPPED patch of the field. The
    unmapped metres are computed here from the parquet with the rule of
    mission.py (segment between consecutive rows from the last standstill
    row on, attributed to its end row), end row = TRUE position inside the
    rectangle of the unmapped patch. Code check printed: the same rule with
    the rectangles of all patches against the logged sand + wet metres.
  - mean |along-track| and |cross-track| error (logged outcomes).
  - share of fields where P1 planned exactly the P0 path: the planned paths
    are not logged; they are re-computed offline from the logged inputs of
    the P1 run (src/diag_plan_replay.replay: cost map rebuilt sample by
    sample, planner called at every logged replan from the logged estimated
    pose with the cost map (P1) and without it (P0)). A field counts if the
    two paths are equal (np.array_equal) at EVERY replan of the run. For
    P1static the cost map gets no samples (prior only), as in mission.py.
    Printed with it: in how many runs the replay reproduces the logged
    n_points, length_m and plan_cost of every replan exactly, and in how
    many fields every logged column of the P1 run equals the P0 run of the
    same L (C vs A, D vs B, P1static vs B).

Usage:  python src/explore_descriptive.py
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import io
import json
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

import diag_plan_replay as rp
from logger import SPLIT_DIRS
from sim_core import ROOT

DATA = SPLIT_DIRS["experiment"]
rp.DIAG = DATA                    # replay() reads the runs from this folder
HEAD = "EXPLORATORY - NOT PRE-REGISTERED"
ORDER = ["A", "B", "C", "D", "P1static"]
P0_OF = {"C": "A", "D": "B", "P1static": "B"}


def cond_of(m):
    return "P1static" if m["P"] == "P1static" else m["condition"]


def rect_metres(meta, df, patch_idx):
    """mission.py rule; end row inside the rectangle of one of patch_idx."""
    i0 = max(int(np.argmax((df["phase"] == "mission").to_numpy())) - 1, 0)
    x, y = df["true_x"].to_numpy()[i0:], df["true_y"].to_numpy()[i0:]
    seg = np.hypot(np.diff(x), np.diff(y))
    inside = np.zeros(len(seg), bool)
    for k in patch_idx:
        x0, x1, y0, y1 = meta["field_def"]["patches"][k][:4]
        inside |= (x[1:] >= x0) & (x[1:] <= x1) & (y[1:] >= y0) & (y[1:] <= y1)
    return float(seg[inside].sum())


def one_run(run_id):
    meta = json.load(open(DATA / f"{run_id}.json"))
    o, c = meta["outcome"], cond_of(meta)
    df = pd.read_parquet(DATA / f"{run_id}.parquet")
    fd = meta["field_def"]
    row = {"run_id": run_id, "level": run_id[:2], "cond": c, "field": int(meta["seed"]),
           "cell": "L2" if run_id.startswith("L2_") else f"{fd['patch_soil_mode']}_{meta['drawbar_N']:g}N",
           "sand_m": o["true_path_in_patches_m"]["sand"], "wet_m": o["true_path_in_patches_m"]["wet"],
           "unmapped_m": rect_metres(meta, df, fd["unmapped"]),
           "rect_all_m": rect_metres(meta, df, range(len(fd["patches"]))),
           "abs_along": abs(o["along_track_error_m"]), "abs_cross": abs(o["cross_track_error_m"]),
           "replans": np.nan, "replans_same": np.nan, "same_path": np.nan, "replay_ok": np.nan,
           "cols_equal_P0": np.nan}
    if c in P0_OF:
        if c == "P1static":                       # prior only: the cost map gets no samples
            orig = rp.CostMap.add_sample
            rp.CostMap.add_sample = lambda self, s: None
            try:
                _, _, out = rp.replay(run_id)
            finally:
                rp.CostMap.add_sample = orig
        else:
            _, _, out = rp.replay(run_id)
        ev = meta["plan_events"]
        row["replay_ok"] = bool(len(ev) == len(out) and all(
            e["n_points"] == r["n_points"] and e["length_m"] == r["length_m"] and e["plan_cost"] == r["plan_cost"]
            for e, r in zip(ev, out)))
        row["replans"] = len(out)
        row["replans_same"] = sum(r["identical"] for r in out)
        row["same_path"] = bool(row["replans_same"] == len(out))
        p0_id = run_id.replace(f"_{c}_", f"_{P0_OF[c]}_")
        d0 = pd.read_parquet(DATA / f"{p0_id}.parquet")
        row["cols_equal_P0"] = bool(d0.shape == df.shape and all(d0[k].equals(df[k]) for k in d0.columns))
    return row


def table(d, P):
    P(f"{'cond':<9}{'runs':>5}{'sand_m':>9}{'wet_m':>9}{'unmapped_m':>11}{'|along|_m':>10}{'|cross|_m':>10}"
      f"{'same_path':>12}{'share':>7}{'replans_same':>14}{'replay_ok':>11}{'cols=P0':>9}")
    rows = []
    for c in ORDER:
        g = d[d["cond"] == c]
        if g.empty:
            continue
        r = {"cond": c, "runs": len(g), "sand_m": g["sand_m"].mean(), "wet_m": g["wet_m"].mean(),
             "unmapped_m": g["unmapped_m"].mean(), "abs_along_m": g["abs_along"].mean(),
             "abs_cross_m": g["abs_cross"].mean()}
        line = (f"{c:<9}{len(g):>5}{r['sand_m']:>9.3f}{r['wet_m']:>9.3f}{r['unmapped_m']:>11.3f}"
                f"{r['abs_along_m']:>10.3f}{r['abs_cross_m']:>10.3f}")
        if c in P0_OF:
            n_same, n = int(g["same_path"].sum()), len(g)
            r.update({"fields_same_path": n_same, "share_same_path": n_same / n,
                      "replans_same": int(g["replans_same"].sum()), "replans": int(g["replans"].sum()),
                      "replay_ok_runs": int(g["replay_ok"].sum()), "cols_equal_P0_fields": int(g["cols_equal_P0"].sum())})
            s1, s2 = f"{n_same} of {n}", f"{r['replans_same']}/{r['replans']}"
            s3, s4 = f"{r['replay_ok_runs']}/{n}", f"{r['cols_equal_P0_fields']}/{n}"
            line += f"{s1:>12}{n_same / n:>7.3f}{s2:>14}{s3:>11}{s4:>9}"
        else:
            line += f"{'-':>12}{'-':>7}{'-':>14}{'-':>11}{'-':>9}"
        P(line)
        rows.append(r)
    return rows


def main():
    buf = io.StringIO()

    def P(s=""):
        print(s)
        buf.write(s + "\n")

    ids = sorted(p.stem for p in DATA.glob("L[23]_*.json"))
    with get_context("spawn").Pool(24) as pool:
        d = pd.DataFrame(pool.map(one_run, ids, chunksize=4))
    P("=" * 100)
    P(HEAD)
    P("=" * 100)
    P(f"Descriptive tables only (means and counts over runs; no test, no interval, no decision). {len(d)} "
      f"experiment runs.")
    P("Columns: sand_m, wet_m = mean TRUE metres driven in sand / wet patches; unmapped_m = in the unmapped patch;")
    P("  |along|, |cross| = mean absolute along- / cross-track part of the true final goal error;")
    P("  same_path = fields where the P1 planned path equals the P0 path at EVERY replan (offline replay from the")
    P("  logged inputs of the P1 run), share = same_path / fields; replans_same = equal replans / all replans;")
    P("  replay_ok = runs where the replay reproduces the logged n_points, length_m, plan_cost of every replan;")
    P("  cols=P0 = fields where every logged column equals the P0 run of the same L (C vs A, D vs B, P1static vs B).")
    dev = (d["rect_all_m"] - d["sand_m"] - d["wet_m"]).abs()
    P(f"code check of the rectangle rule (all patches vs logged sand_m + wet_m): max |difference| "
      f"{dev.max():.6f} m over {len(d)} runs; runs with a difference > 0.01 m: {int((dev > 0.01).sum())}")
    out_rows = []
    d2 = d[d["level"] == "L2"]
    P(f"\n{HEAD} | LEVEL 2 (mixed fields, 60 N, {d2['field'].nunique()} fields)")
    out_rows += [dict(level="L2", cell="L2", **r) for r in table(d2, P)]
    d3 = d[d["level"] == "L3"]
    for cell in sorted(d3["cell"].unique(), key=lambda s: (s.split("_")[0], float(s.split("_")[1][:-1]))):
        g = d3[d3["cell"] == cell]
        P(f"\n{HEAD} | LEVEL 3 cell {cell} ({g['field'].nunique()} fields)")
        out_rows += [dict(level="L3", cell=cell, **r) for r in table(g, P)]
    out = ROOT / "results" / "tables" / "experiment"
    pd.DataFrame(out_rows).to_csv(out / "exploratory_descriptive.csv", index=False)
    d.to_csv(out / "exploratory_runs.csv", index=False)
    (out / "exploratory_report.txt").write_text(buf.getvalue())
    P("\nwritten: results/tables/experiment/exploratory_descriptive.csv, exploratory_runs.csv, "
      "exploratory_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
