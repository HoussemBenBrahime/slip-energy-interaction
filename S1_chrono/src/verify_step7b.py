"""verify_step7b.py - verification of Step 7b (planner P1 with online cost map).

Field / mission "test_p1" (development only): 40 x 16 m firm, a MAPPED sand
strip across the straight line and an UNMAPPED wet patch behind it; drawbar
from the mission definition (60 N). Split "diag", paired seeds 410000-410002.
Runs, in parallel, for every seed:
    A (L0, P0), B (L1, P0), C (L0, P1), D (L1, P1), S = (L1, P1static)
Blocking checks (a)-(f) use the planner alone and the B / D runs; A, C and
P1static are REPORT ONLY. Saves results/figures/step7b_paths.png.

Usage:  python src/verify_step7b.py
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import heapq
import inspect
import json
import math
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from sim_core import ROOT, load_field_config
from logger import SPLIT_DIRS

DIAG = SPLIT_DIRS["diag"]
PREFIX = "verify7b_"
FIELD = MISSION = "test_p1"
SEEDS = [410000, 410001, 410002]
CONDS = {"A": ("L0", "P0"), "B": ("L1", "P0"), "C": ("L0", "P1"), "D": ("L1", "P1"),
         "P1static": ("L1", "P1static")}
REPORT_ONLY = ("A", "C", "P1static")


def worker(job):
    from mission import run_mission, load_mission_config
    cond, seed, run_id = job
    L, P = CONDS[cond]
    try:
        drawbar = float(load_mission_config()["missions"][MISSION]["drawbar"])
        run_mission(FIELD, MISSION, L, P, seed, drawbar, "diag", run_id)
        return run_id, None
    except Exception:
        import traceback
        return run_id, traceback.format_exc()


def dijkstra_cost(cost, res, s, g):
    """Brute-force reference: Dijkstra without heuristic on the 8-connected
    grid, edge cost = edge length x mean cost of the two cells. Written
    independently of planner.py. Returns the minimum cost from cell s to g."""
    nx, ny = cost.shape
    dist = np.full((nx, ny), np.inf)
    dist[s] = 0.0
    heap = [(0.0, s)]
    done = np.zeros((nx, ny), dtype=bool)
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if done[i, j]:
            continue
        done[i, j] = True
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di or dj) and 0 <= a < nx and 0 <= b < ny and not done[a, b]:
                    nd = d + res * math.hypot(di, dj) * 0.5 * (cost[i, j] + cost[a, b])
                    if nd < dist[a, b]:
                        dist[a, b] = nd
                        heapq.heappush(heap, (nd, (a, b)))
    return float(dist[g])


def soil_lengths(d):
    """TRUE path length of the mission phase, in total and per true soil [m]."""
    m = d[d.phase == "mission"]
    seg = np.hypot(np.diff(m.true_x.to_numpy()), np.diff(m.true_y.to_numpy()))
    soil = m.true_soil.to_numpy()[1:]
    return float(seg.sum()), {s: float(seg[soil == s].sum()) for s in ("firm", "sand", "wet")}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    torch.set_num_threads(1)
    from mission import load_mission_config, guard
    from planner import GridPlanner
    from cost_map import CostMap, PriorMap, load_cost_map_config
    from energy_model import EnergyModel, load_energy_config
    import planner as planner_mod, cost_map as cost_map_mod

    mcfg = load_mission_config()
    ms = mcfg["missions"][MISSION]
    drawbar, cruise = float(ms["drawbar"]), float(mcfg["controller"]["cruise_speed"])
    field = load_field_config(FIELD)
    ccfg = load_cost_map_config()
    em = EnergyModel.load(load_energy_config()["version"], ccfg["energy_variant"])
    checks = []

    # ---------------- (a) A* vs brute-force Dijkstra, 5 random maps
    rng = np.random.default_rng(7)
    small = GridPlanner((9.0, 7.0), mcfg["planner"])
    print(f"(a) A* (P1) against brute-force Dijkstra, synthetic grid {small.nx} x {small.ny} cells "
          f"({small.res:g} m), 5 random cost maps (uniform 50-400 J/m per cell), random start / goal:")
    a_ok = True
    for k in range(5):
        cost = rng.uniform(50.0, 400.0, (small.nx, small.ny))
        s = (int(rng.integers(small.nx)), int(rng.integers(small.ny)))
        g = (int(rng.integers(small.nx)), int(rng.integers(small.ny)))
        small.plan((*small.centre(*s), 0.0), small.centre(*g), cost_map=cost)
        ref = dijkstra_cost(cost, small.res, s, g)
        rel = abs(small.last_cost - ref) / ref
        a_ok &= rel < 1e-9
        print(f"     map {k}: start cell {s}, goal cell {g}: A* cost {small.last_cost:.6f} J, "
              f"Dijkstra {ref:.6f} J, relative difference {rel:.2e}")
    checks.append(("(a) A*(P1) cost = brute-force Dijkstra cost on 5 random maps (rel. diff < 1e-9)", a_ok))

    # ---------------- (b) uniform cost map -> exactly P0's path
    big = GridPlanner(field["size"], mcfg["planner"])
    n_same, n_cases = 0, 50
    for k in range(n_cases):
        p = (rng.uniform(-big.x_lim, big.x_lim), rng.uniform(-big.y_lim, big.y_lim), 0.0)
        q = (rng.uniform(-big.x_lim, big.x_lim), rng.uniform(-big.y_lim, big.y_lim))
        c = float(rng.uniform(50.0, 400.0))
        p0 = big.plan(p, q, cost_map=None)
        p1 = big.plan(p, q, cost_map=np.full((big.nx, big.ny), c))
        n_same += p0.shape == p1.shape and np.array_equal(p0, p1)
    print(f"(b) P1 with a uniform cost map vs P0, field grid {big.nx} x {big.ny}, {n_cases} random "
          f"start / goal pairs and uniform cost values: identical paths (np.array_equal) in "
          f"{n_same} of {n_cases}")
    checks.append(("(b) P1 with a uniform cost map returns exactly P0's path", n_same == n_cases))
    for name, ok in checks:
        if not ok:
            print(f"\nFAIL  {name}\n\nALL CHECKS: FAIL (stopped at the first failing blocking check)")
            return 1

    # ---------------- missions
    DIAG.mkdir(parents=True, exist_ok=True)
    for p in DIAG.glob(PREFIX + "*"):
        p.unlink()
    jobs = [(c, s, f"{PREFIX}{c}_{s}") for s in SEEDS for c in CONDS]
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

    print(f"\nMISSIONS: field / mission '{MISSION}', start {ms['start'][:2]}, goal {ms['goal']}, "
          f"drawbar {drawbar:g} N, split diag, paired seeds {SEEDS}")
    print("conditions: " + ", ".join(f"{c} = ({L}, {P})" for c, (L, P) in CONDS.items())
          + f"; blocking checks use B and D; {', '.join(REPORT_ONLY)} are REPORT ONLY")
    print(f"prior cost per soil [J/m] (energy_per_metre(soil, lambda_prior, kappa 0, F {drawbar:g} N, "
          f"v {cruise:g} m/s)): " + ", ".join(
              f"{s} {em.energy_per_metre(s, em.lambda_prior[s], 0.0, drawbar, cruise):.2f} "
              f"(lambda_prior {em.lambda_prior[s]:.4f})" for s in ("firm", "sand", "wet")))
    print(f"{'run':<26}{'cond':<9}{'seed':>7}{'status':>9}{'sand_m':>8}{'wet_m':>7}{'path_m':>8}"
          f"{'energy_J':>10}{'goal_err_m':>11}{'success_true':>13}{'E_progress':>11}{'time_s':>8}"
          f"{'plans':>6}{'plan_ms':>8}{'wall_s':>7}")
    stats = {}
    for cond, seed, rid in jobs:
        o = meta[rid]["outcome"]
        total, by = soil_lengths(data[rid])
        pm = [e["plan_ms"] for e in meta[rid]["plan_events"]]
        stats[rid] = {"sand": by["sand"], "wet": by["wet"], "path": total, "plan_ms": pm,
                      "share_sand": by["sand"] / total}
        print(f"{rid:<26}{cond:<9}{seed:>7}{o['status']:>9}{by['sand']:>8.2f}{by['wet']:>7.2f}"
              f"{o['true_path_length_m']:>8.2f}{o['energy_J']:>10.1f}{o['true_goal_error_m']:>11.3f}"
              f"{str(o['success_true']):>13}{o['E_progress']:>11.2f}{o['mission_time_s']:>8.2f}"
              f"{o['n_plans']:>6}{np.mean(pm):>8.2f}{meta[rid]['wall_time_s']:>7.0f}")
    print(f"{'condition':<10}{'runs':>5}{'sand_m':>8}{'wet_m':>7}{'path_m':>8}{'energy_J':>10}"
          f"{'goal_err_m':>11}{'success_true':>13}{'E_progress':>11}{'time_s':>8}   (means)")
    for c in CONDS:
        ids = [rid for cc, _, rid in jobs if cc == c]
        os_ = [meta[r]["outcome"] for r in ids]
        print(f"{c:<10}{len(ids):>5}{np.mean([stats[r]['sand'] for r in ids]):>8.2f}"
              f"{np.mean([stats[r]['wet'] for r in ids]):>7.2f}"
              f"{np.mean([o['true_path_length_m'] for o in os_]):>8.2f}"
              f"{np.mean([o['energy_J'] for o in os_]):>10.1f}"
              f"{np.mean([o['true_goal_error_m'] for o in os_]):>11.3f}"
              f"{sum(o['success_true'] for o in os_):>10} / {len(os_)}"
              f"{np.mean([o['E_progress'] for o in os_]):>11.2f}"
              f"{np.mean([o['mission_time_s'] for o in os_]):>8.2f}")

    # ---------------- (c) online learning, one mission D
    rid = f"{PREFIX}D_{SEEDS[0]}"
    cm = np.load(DIAG / f"{rid}_costmap.npz")
    X, Y, learned, prior = cm["X"], cm["Y"], cm["cost"], cm["prior"]
    d = data[rid]
    m = d[d.phase == "mission"]
    visited = np.zeros(X.shape, dtype=bool)                 # cells the TRUE path went through
    for x, y in zip(m.true_x.to_numpy()[::5], m.true_y.to_numpy()[::5]):
        visited[big.cell(x, y)] = True
    true_soil = PriorMap(field["background"], field["patches"]).soil_grid(X, Y)   # evaluation only
    wet_ref = float(em.energy_per_metre("wet", em.lambda_prior["wet"], 0.0, drawbar, cruise))
    firm_ref = float(em.energy_per_metre("firm", em.lambda_prior["firm"], 0.0, drawbar, cruise))
    sel_wet, sel_firm = visited & (true_soil == "wet"), visited & (true_soil == "firm")
    obs = cm["observations"]
    in_wet = np.array([true_soil[big.cell(x, y)] == "wet" for x, y, _ in obs], dtype=bool)
    print(f"\n(c) online learning, mission {rid}: {len(obs)} observations "
          f"({meta[rid]['cost_map']['n_windows_skipped']} windows skipped); TRUE path in the unmapped "
          f"wet patch {stats[rid]['wet']:.2f} m; cells = cells crossed by the TRUE path")
    c_ok = bool(sel_wet.any() and sel_firm.any())
    if sel_wet.any():
        mw = float(learned[sel_wet].mean())
        print(f"     wet patch: {int(sel_wet.sum())} cells, prior (firm) {float(prior[sel_wet].mean()):.2f} "
              f"J/m, mean learned cost {mw:.2f} J/m, energy_per_metre(wet) {wet_ref:.2f} J/m, "
              f"difference {100 * (mw - wet_ref) / wet_ref:+.1f} % (limit 20 %)"
              + (f"; REPORT ONLY: mean observation o at estimated positions in the patch "
                 f"{float(obs[in_wet, 2].mean()):.2f} J/m ({int(in_wet.sum())} observations)"
                 if in_wet.any() else ""))
        c_ok &= abs(mw - wet_ref) <= 0.20 * wet_ref
    else:
        print("     wet patch: no cell crossed by the TRUE path")
    if sel_firm.any():
        mf = float(learned[sel_firm].mean())
        print(f"     firm cells on the driven path: {int(sel_firm.sum())} cells, mean learned cost "
              f"{mf:.2f} J/m, firm prior {firm_ref:.2f} J/m, difference "
              f"{100 * (mf - firm_ref) / firm_ref:+.1f} % (limit 10 %)")
        c_ok &= abs(mf - firm_ref) <= 0.10 * firm_ref
    checks.append(("(c) online learning (D): learned cost in the unmapped wet patch within 20 % of "
                   "energy_per_metre(wet), firm cells on the driven path within 10 % of the firm prior",
                   c_ok))

    # ---------------- (d) share of the TRUE path inside the sand strip, D < B
    d_ok = True
    print("(d) share of the TRUE path inside the sand strip, paired seeds:")
    for s in SEEDS:
        b, dd = stats[f"{PREFIX}B_{s}"], stats[f"{PREFIX}D_{s}"]
        d_ok &= dd["share_sand"] < b["share_sand"]
        print(f"     seed {s}: B {100 * b['share_sand']:.2f} % ({b['sand']:.2f} of {b['path']:.2f} m), "
              f"D {100 * dd['share_sand']:.2f} % ({dd['sand']:.2f} of {dd['path']:.2f} m)")
    checks.append(("(d) share of the TRUE path inside the sand strip: D < B for every seed", d_ok))

    # ---------------- (e) planning time
    e_ok = True
    print("(e) planning time per replan (cost-map assembly + A* + smoothing), wall clock:")
    for c in CONDS:
        pm = np.concatenate([stats[r]["plan_ms"] for cc, _, r in jobs if cc == c])
        if CONDS[c][1] == "P1":
            e_ok &= pm.mean() < 100.0
        print(f"     {c:<9}({CONDS[c][1]}): {len(pm)} replans, mean {pm.mean():.2f} ms, "
              f"p99 {np.percentile(pm, 99):.2f} ms, max {pm.max():.2f} ms")
    checks.append(("(e) planning time per replan < 100 ms (mean), P1 runs (C and D)", e_ok))

    # ---------------- (f) no ground truth into cost map / planner
    comp = {rid: meta[rid]["component_inputs"] for _, _, rid in jobs}
    keys = {c: sorted({k for mm in comp.values() for k in mm.get(c, [])}) for c in ("cost_map", "planner")}
    bad = {c: [k for k in ks if k.startswith("true_") or not k.startswith(("meas_", "cmd_", "est_", "plan_"))]
           for c, ks in keys.items()}
    src_true = {mod.__name__: ("true_" in inspect.getsource(mod) or "sim." in inspect.getsource(mod))
                for mod in (cost_map_mod, planner_mod)}
    tests = {}
    try:
        guard("cost_map", {"meas_gyro_z": 0.0, "true_x": 1.0}, {})
        tests["guard"] = False
    except AssertionError:
        tests["guard"] = True
    probe = CostMap(PriorMap.from_field(field), em, drawbar, cruise, big.cell_centres(), 0.1, ccfg)
    try:
        probe.add_sample({"meas_w_FL": 1.0, "true_" + "x": 0.0})
        tests["CostMap.add_sample"] = False
    except AssertionError:
        tests["CostMap.add_sample"] = True
    with_cm = sorted({c for c, _, rid in jobs if "cost_map" in comp[rid]})
    print(f"(f) inputs recorded at run time: cost_map ({', '.join(with_cm)} only): "
          f"{len(keys['cost_map'])} keys {keys['cost_map']}, forbidden {bad['cost_map']}; "
          f"planner: {keys['planner']}, forbidden {bad['planner']}")
    print(f"    source of cost_map.py / planner.py mentions 'true_' or the simulator: {src_true}; "
          f"a dict containing a true_* key is rejected by: {tests}")
    checks.append(("(f) no true_* input reaches the cost map or the planner (assert + test)",
                   bool(keys["cost_map"]) and not any(bad.values()) and not any(src_true.values())
                   and all(tests.values()) and with_cm == ["C", "D"]))

    # ---------------- figure
    seed = SEEDS[0]
    fig, axes = plt.subplots(4, 1, figsize=(14, 15), sharex=True)
    ext = [X.min() - big.res / 2, X.max() + big.res / 2, Y.min() - big.res / 2, Y.max() + big.res / 2]
    for ax, c in zip(axes, ("A", "B", "C", "D")):
        r_ = f"{PREFIX}{c}_{seed}"
        dd, mm = data[r_], meta[r_]
        im = ax.imshow(learned.T, origin="lower", extent=ext, cmap="YlOrBr", aspect="equal")
        for (x0, x1, y0, y1, soil), raw in zip(field["patches"], field["patches"]):
            mapped = (x0, x1, y0, y1, soil) in field["prior_patches"]
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "b-" if mapped else "b--", lw=1.6,
                    label=f"{soil} ({'MAPPED' if mapped else 'UNMAPPED'})")
        ax.plot(dd.true_x, dd.true_y, "k-", lw=1.8, label="true path")
        ax.plot(dd.est_x, dd.est_y, "c--", lw=1.2, label=f"estimated path ({mm['L']})")
        ax.plot(*mm["start_pose"][:2], "ks", label="start")
        ax.plot(*mm["goal"], "g*", ms=14, label="goal")
        o = mm["outcome"]
        ax.set_title(f"condition {c} = ({mm['L']}, {mm['P']}), seed {seed}: sand {stats[r_]['sand']:.1f} m, "
                     f"wet {stats[r_]['wet']:.1f} m, energy {o['energy_J']:.0f} J, true goal error "
                     f"{o['true_goal_error_m']:.2f} m   (background: cost map learned by D, same seed)",
                     fontsize=10)
        ax.set_ylabel("y [m]")
        ax.legend(fontsize=8, ncol=6, loc="lower center")
        fig.colorbar(im, ax=ax, label="cost [J/m]", pad=0.01)
    axes[-1].set_xlabel("x [m]")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "step7b_paths.png", dpi=130)
    print("\nfigure: results/figures/step7b_paths.png")

    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
