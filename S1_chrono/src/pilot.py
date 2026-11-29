"""pilot.py - pilot of the pre-registration (step 7c, part 5).

Split "diag". The pilot runs are DISCARDED from all results; they only feed
the sample-size rule (power_analysis.py) and the Level 3 feasibility rule.
    pilot        4 conditions x 6 mixed fields, 60 N, seeds 700000-700005
                 (field seed = sensor seed: the 4 conditions of a field share
                 the sensor noise)                          run ids pilot_<cond>_<seed>
    feasibility  wet fields, 80 N, conditions A and D, seeds 700100-700101
                                                            run ids feas_<cond>_<seed>
Finished runs are kept (resumable). Prints the per-run table, the per-field
errors and contrasts, the power analysis and the timeout rate at 80 N wet.
Nothing is written to docs/preregistration.md.

Usage:  python src/pilot.py
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import sys

import numpy as np

from logger import SPLIT_DIRS

DIAG = SPLIT_DIRS["diag"]
CONDS = {"A": ("L0", "P0"), "B": ("L1", "P0"), "C": ("L0", "P1"), "D": ("L1", "P1")}
PILOT = dict(prefix="pilot", seeds=list(range(700000, 700006)), mode="mixed", drawbar=60.0, conds="ABCD")
FEAS = dict(prefix="feas", seeds=[700100, 700101], mode="wet", drawbar=80.0, conds="AD")


def jobs_of(spec):
    return [(f"{spec['prefix']}_{c}_{s}", c, s, spec["mode"], spec["drawbar"])
            for s in spec["seeds"] for c in spec["conds"]]


def worker(job):
    run_id, cond, seed, mode, drawbar = job
    from mission import run_mission
    from field_gen import make_field
    try:
        field = make_field(seed, mode, drawbar)
        L, P = CONDS[cond]
        run_mission(field, None, L, P, seed, drawbar, "diag", run_id)
        return run_id, None
    except Exception:
        import traceback
        return run_id, traceback.format_exc()


def table(jobs, meta):
    print(f"{'run':<16}{'cond':<5}{'seed':>7}{'soils (U = unmapped)':>22}{'status':>9}{'E_progress':>11}"
          f"{'energy_J':>10}{'path_m':>8}{'goal_err':>9}{'along':>8}{'cross':>8}{'succ_1m':>8}"
          f"{'sand_m':>7}{'wet_m':>7}{'slip_patch':>11}{'time_s':>8}{'wall_s':>7}")
    for run_id, cond, seed, mode, drawbar in jobs:
        m = meta[run_id]
        o, fd = m["outcome"], m["field_def"]
        slip = "-" if o["true_slip_mean_in_patches"] is None else f"{o['true_slip_mean_in_patches']:.4f}"
        soils = ",".join(p[4] + ("U" if i in fd["unmapped"] else "") for i, p in enumerate(fd["patches"]))
        print(f"{run_id:<16}{cond:<5}{seed:>7}{soils:>22}{o['status']:>9}{o['E_progress']:>11.2f}"
              f"{o['energy_J']:>10.1f}{o['true_path_length_m']:>8.2f}{o['true_goal_error_m']:>9.3f}"
              f"{o['along_track_error_m']:>+8.3f}{o['cross_track_error_m']:>+8.3f}{str(o['success_true']):>8}"
              f"{o['true_path_in_patches_m']['sand']:>7.2f}{o['true_path_in_patches_m']['wet']:>7.2f}"
              f"{slip:>11}{o['mission_time_s']:>8.2f}{m['wall_time_s']:>7.0f}")


def main():
    DIAG.mkdir(parents=True, exist_ok=True)
    jobs = jobs_of(PILOT) + jobs_of(FEAS)
    todo = []
    for j in jobs:
        js = DIAG / f"{j[0]}.json"
        if js.exists() and "outcome" in json.load(open(js)):
            continue
        for p in DIAG.glob(j[0] + ".*"):
            p.unlink()
        todo.append(j)
    print(f"pilot: {len(jobs)} runs, {len(todo)} to run now", flush=True)
    if todo:
        with mp.get_context("spawn").Pool(min(len(todo), 28)) as pool:
            res = pool.map(worker, todo, chunksize=1)
        failed = [(r, e) for r, e in res if e]
        for r, e in failed:
            print(f"RUN FAILED: {r}\n{e}")
        if failed:
            return 1
    meta = {j[0]: json.load(open(DIAG / f"{j[0]}.json")) for j in jobs}

    print(f"\nPILOT RUNS (split diag, DISCARDED from all results): mixed fields, {PILOT['drawbar']:g} N. "
          "along / cross = along-track (positive = short of the goal) and cross-track (positive = left of "
          "the start->goal line) parts of the TRUE final goal error [m]; slip_patch = mean TRUE slip in patches")
    table(jobs_of(PILOT), meta)
    print("\nPER FIELD: E_progress [J/m], contrast I_f = D - C - B + A, and the error parts of A-D [m]")
    print(f"{'seed':>7}" + "".join(f"{'E_' + c:>9}" for c in CONDS) + f"{'I_f':>9}"
          + "".join(f"{'along_' + c:>9}" for c in CONDS) + "".join(f"{'cross_' + c:>9}" for c in CONDS)
          + f"{'timeouts':>9}")
    for s in PILOT["seeds"]:
        o = {c: meta[f"pilot_{c}_{s}"]["outcome"] for c in CONDS}
        i_f = o["D"]["E_progress"] - o["C"]["E_progress"] - o["B"]["E_progress"] + o["A"]["E_progress"]
        print(f"{s:>7}" + "".join(f"{o[c]['E_progress']:>9.2f}" for c in CONDS) + f"{i_f:>+9.3f}"
              + "".join(f"{o[c]['along_track_error_m']:>+9.3f}" for c in CONDS)
              + "".join(f"{o[c]['cross_track_error_m']:>+9.3f}" for c in CONDS)
              + f"{sum(o[c]['status'] != 'success' for c in CONDS):>9}")
    print(f"{'mean':>7}" + "".join(
        f"{np.mean([meta[f'pilot_{c}_{s}']['outcome']['E_progress'] for s in PILOT['seeds']]):>9.2f}"
        for c in CONDS) + f"{'':>9}" + "".join(
        f"{np.mean([meta[f'pilot_{c}_{s}']['outcome']['along_track_error_m'] for s in PILOT['seeds']]):>+9.3f}"
        for c in CONDS) + "".join(
        f"{np.mean([meta[f'pilot_{c}_{s}']['outcome']['cross_track_error_m'] for s in PILOT['seeds']]):>+9.3f}"
        for c in CONDS))
    print(f"{'mean||':>7}" + f"{'':>45}" + "".join(
        f"{np.mean([abs(meta[f'pilot_{c}_{s}']['outcome']['along_track_error_m']) for s in PILOT['seeds']]):>9.3f}"
        for c in CONDS) + "".join(
        f"{np.mean([abs(meta[f'pilot_{c}_{s}']['outcome']['cross_track_error_m']) for s in PILOT['seeds']]):>9.3f}"
        for c in CONDS) + "   (mean absolute values)")
    print()
    import power_analysis
    power_analysis.main()

    print(f"\nFEASIBILITY (split diag, DISCARDED): wet fields, {FEAS['drawbar']:g} N, conditions A and D")
    table(jobs_of(FEAS), meta)
    st = [meta[j[0]]["outcome"]["status"] for j in jobs_of(FEAS)]
    n_to = sum(s == "timeout" for s in st)
    print(f"timeout rate at {FEAS['drawbar']:g} N wet: {n_to} of {len(st)} runs = {100 * n_to / len(st):.0f} % "
          f"(statuses: {st}); rule: top load becomes 70 N if > 25 %  (computed only: the placeholder in "
          "docs/preregistration.md is NOT filled by this script)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
