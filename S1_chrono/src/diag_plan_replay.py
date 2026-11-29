"""diag_plan_replay.py - were the P0 and P1 planned paths identical at every
replan of a pilot field?  REPORT ONLY (pilot runs, split diag, discarded).

The planned paths are not stored in the logs. They are re-computed offline
from the LOGGED inputs of the P1 run only (meas_*, cmd_*, est_* columns of the
parquet, in order): the cost map is rebuilt sample by sample exactly as in
mission.py, and at every logged replan (plan_id increases) the planner is
called twice from the logged estimated pose: with the rebuilt cost map (P1)
and without a cost map (P0). The replay is checked against the plan events
logged at run time (n_points, length_m, plan_cost of every replan).
Also printed: whether the P0 run of the same L logged the same replans, and
whether every logged column of the two runs is identical.

Usage:  python src/diag_plan_replay.py [--seed 700001] [--prefix pilot]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd

from logger import SPLIT_DIRS
from mission import load_mission_config
from planner import GridPlanner
from cost_map import CostMap, PriorMap, load_cost_map_config
from energy_model import EnergyModel, load_energy_config
from sim_core import load_robot_config

DIAG = SPLIT_DIRS["diag"]


def replay(p1_id):
    meta = json.load(open(DIAG / f"{p1_id}.json"))
    df = pd.read_parquet(DIAG / f"{p1_id}.parquet")
    mcfg, ccfg = load_mission_config(), load_cost_map_config()
    planner = GridPlanner(meta["field_def"]["size"], mcfg["planner"])
    emodel = EnergyModel.load(load_energy_config()["version"], ccfg["energy_variant"])
    cmap = CostMap(PriorMap(meta["field_def"]["background"], meta["field_def"]["prior_patches"]), emodel,
                   meta["drawbar_N"], meta["speed"], planner.cell_centres(),
                   float(load_robot_config()["wheel"]["radius"]), ccfg)
    goal, tol = tuple(meta["goal"]), float(mcfg["goal_tolerance"])
    in_cols = [c for c in df.columns if c.startswith(("meas_", "cmd_"))]
    out, last_plan = [], 0
    for row in df[df["phase"] == "mission"].to_dict("records"):
        ex, ey, eth = row["est_x"], row["est_y"], row["est_theta"]
        if math.hypot(goal[0] - ex, goal[1] - ey) <= tol:
            break
        cmap.add_sample({**{c: row[c] for c in in_cols}, "est_x": ex, "est_y": ey,
                         "est_lambda_L": row["est_lambda_L"], "est_lambda_R": row["est_lambda_R"]})
        if row["plan_id"] > last_plan:
            last_plan = int(row["plan_id"])
            cost = cmap.planning_cost()
            p1 = planner.plan((ex, ey, eth), goal, cost_map=cost)
            c1 = float(planner.last_cost)
            p0 = planner.plan((ex, ey, eth), goal, cost_map=None)
            seg = np.hypot(np.diff(p1[:, 0]), np.diff(p1[:, 1]))
            out.append({"plan_id": last_plan, "t": row["t"], "identical": bool(np.array_equal(p0, p1)),
                        "max_dev": float(np.max(np.hypot(*(p0 - p1).T))) if p0.shape == p1.shape else float("nan"),
                        "n_points": len(p1), "length_m": float(seg.sum()), "plan_cost": c1,
                        "cost_ratio": float(cost.max() / cost.min())})
    return meta, df, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=700001)
    ap.add_argument("--prefix", default="pilot")
    a = ap.parse_args()
    print(f"PLAN REPLAY, field seed {a.seed} ({a.prefix} runs, split diag, DISCARDED). REPORT ONLY.")
    for p0c, p1c in (("A", "C"), ("B", "D")):
        p0_id, p1_id = f"{a.prefix}_{p0c}_{a.seed}", f"{a.prefix}_{p1c}_{a.seed}"
        meta, df1, rp = replay(p1_id)
        ev1 = meta["plan_events"]
        ok = len(ev1) == len(rp) and all(
            e["n_points"] == r["n_points"] and e["length_m"] == r["length_m"] and e["plan_cost"] == r["plan_cost"]
            for e, r in zip(ev1, rp))
        n_same = sum(r["identical"] for r in rp)
        diff = [r for r in rp if not r["identical"]]
        print(f"\n{p1c} (P1, {meta['L']}) = {p1_id} against P0 planned from the same estimated poses:")
        print(f"  replans logged {len(ev1)}, replayed {len(rp)}; replay reproduces the logged n_points, length_m "
              f"and plan_cost of every replan exactly: {ok}")
        print(f"  P1 path identical to the P0 path (np.array_equal) at {n_same} of {len(rp)} replans; "
              f"identical at EVERY replan: {n_same == len(rp)}")
        if diff:
            dv = [r["max_dev"] for r in diff if r["max_dev"] == r["max_dev"]]
            print(f"  different replans: plan_id {diff[0]['plan_id']} (t = {diff[0]['t']:.2f} s) to "
                  f"{diff[-1]['plan_id']} (t = {diff[-1]['t']:.2f} s); max point distance where the point "
                  f"counts match: {max(dv) if dv else float('nan'):.4f} m ({len(dv)} of {len(diff)} replans)")
        print(f"  max / min of the planner's cost map over the replans: first {rp[0]['cost_ratio']:.4f}, "
              f"largest {max(r['cost_ratio'] for r in rp):.4f}")
        m0 = json.load(open(DIAG / f"{p0_id}.json"))
        ev0 = m0["plan_events"]
        same_ev = len(ev0) == len(ev1) and all(
            e0["from_est"] == e1["from_est"] and e0["n_points"] == e1["n_points"]
            and e0["length_m"] == e1["length_m"] for e0, e1 in zip(ev0, ev1))
        df0 = pd.read_parquet(DIAG / f"{p0_id}.parquet")
        same_rows = df0.shape == df1.shape and all(
            df0[c].equals(df1[c]) for c in df0.columns)
        print(f"  logged run {p0c} = {p0_id}: {len(ev0)} replans; same from_est, n_points and length_m at every "
              f"replan as {p1c}: {same_ev}; every logged column of the two runs identical "
              f"({df0.shape[0]} vs {df1.shape[0]} rows): {same_rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
