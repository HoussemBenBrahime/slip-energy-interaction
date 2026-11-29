"""run_experiment.py - the pre-registered experiment (Levels 2 and 3).

Design from configs/experiment.yaml (docs/preregistration.md, section 5):
    Level 2  conditions A, B, C, D + reference P1static x n mixed fields, 60 N,
             seeds seed0 + k                    run ids L2_<cond>_<seed>
    Level 3  conditions A-D x {sand, wet} x loads x the SAME 8 field
             geometries (seeds 600000-600007)   run ids L3_<soil>_<load>N_<cond>_<seed>
Field seed = sensor seed: the conditions of a field share the sensor noise.
Split "experiment" (data/experiment_runs). Parallel, resumable: a run whose
json has an outcome is kept; everything else is (re)run.

Refuses to start unless (i) HEAD is the commit "Pre-registration FROZEN" and
that commit is the last one that changed docs/preregistration.md, (ii) the
working tree is clean, (iii) the pre-registration has no placeholder left and
(iv) its sha256 table matches the files.

    python src/run_experiment.py             run what is missing, then verify
    python src/run_experiment.py --verify    only print the verification
This script does NOT analyse anything (src/analyze.py does).
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import collections
import json
import multiprocessing as mp
import subprocess
import sys
import time

import yaml

from logger import SPLIT_DIRS
from sim_core import CONFIG_DIR, ROOT
import prereg_hashes

EXP = SPLIT_DIRS["experiment"]
FROZEN_SUBJECT = "Pre-registration FROZEN"
CONDS = {"A": ("L0", "P0"), "B": ("L1", "P0"), "C": ("L0", "P1"), "D": ("L1", "P1"),
         "P1static": ("L1", "P1static")}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def frozen_commit():
    """Hash of HEAD after checking the four start conditions; raises otherwise."""
    head, subject = git("rev-parse", "HEAD"), git("log", "-1", "--format=%s")
    if subject != FROZEN_SUBJECT:
        raise RuntimeError(f"HEAD is '{subject}', not '{FROZEN_SUBJECT}'")
    last = git("log", "-1", "--format=%H", "--", "docs/preregistration.md")
    if last != head:
        raise RuntimeError("HEAD is not the commit that last changed docs/preregistration.md")
    status = git("status", "--porcelain")
    if status:
        raise RuntimeError(f"working tree is not clean:\n{status}")
    if "PLACEHOLDER" in prereg_hashes.PREREG.read_text():
        raise RuntimeError("docs/preregistration.md still has a placeholder")
    ok, msgs, _ = prereg_hashes.check()
    if not ok:
        raise RuntimeError("pre-registration hash table does not match the files: " + "; ".join(msgs))
    return head


def jobs():
    """(run_id, level, cell, cond, seed, mode, drawbar) of every run of the design."""
    with open(CONFIG_DIR / "experiment.yaml") as f:
        cfg = yaml.safe_load(f)
    out = []
    l2 = cfg["level2"]
    for k in range(int(l2["n_fields"])):
        s = int(l2["seed0"]) + k
        out += [(f"L2_{c}_{s}", "L2", "L2", c, s, l2["patch_soil_mode"], float(l2["drawbar"]))
                for c in l2["conditions"]]
    l3 = cfg["level3"]
    for mode in l3["patch_soil_modes"]:
        for F in l3["drawbars"]:
            for s in l3["seeds"]:
                out += [(f"L3_{mode}_{float(F):g}N_{c}_{int(s)}", "L3", f"{mode}_{float(F):g}N", c, int(s),
                         mode, float(F)) for c in l3["conditions"]]
    return out, int(cfg["workers"])


def worker(job):
    run_id, level, cell, cond, seed, mode, drawbar = job
    from mission import run_mission
    from field_gen import make_field
    try:
        L, P = CONDS[cond]
        run_mission(make_field(seed, mode, drawbar), None, L, P, seed, drawbar, "experiment", run_id)
        return run_id, None
    except Exception:
        import traceback
        return run_id, traceback.format_exc()


def done(run_id):
    js = EXP / f"{run_id}.json"
    return js.exists() and "outcome" in json.load(open(js))


def verify(all_jobs, head):
    print("\nVERIFICATION OF THE EXPERIMENT RUNS (printed by code; no outcome is analysed here)")
    print(f"frozen commit (HEAD, '{FROZEN_SUBJECT}'): {head}")
    metas = {j[0]: json.load(open(EXP / f"{j[0]}.json")) for j in all_jobs if done(j[0])}
    missing = [j[0] for j in all_jobs if j[0] not in metas]
    print(f"runs of the design: {len(all_jobs)}; finished with an outcome: {len(metas)}; missing: {len(missing)}"
          + (f" {missing}" if missing else ""))
    print(f"{'level':<6}{'cell':<12}{'fields':>7}{'runs':>6}{'expected':>9}   statuses (per condition where not all success)")
    cells = collections.OrderedDict()
    for j in all_jobs:
        cells.setdefault((j[1], j[2]), []).append(j)
    tot = collections.Counter()
    for (level, cell), js in cells.items():
        st = collections.Counter(metas[j[0]]["outcome"]["status"] for j in js if j[0] in metas)
        tot.update(st)
        bad = collections.Counter(f"{j[3]}:{metas[j[0]]['outcome']['status']}" for j in js
                                  if j[0] in metas and metas[j[0]]["outcome"]["status"] != "success")
        print(f"{level:<6}{cell:<12}{len({j[4] for j in js}):>7}{sum(j[0] in metas for j in js):>6}{len(js):>9}   "
              f"{dict(st)}" + (f"  not success: {dict(bad)}" if bad else ""))
    print(f"all runs: statuses {dict(tot)}; timeouts {tot.get('timeout', 0)}, left_field {tot.get('left_field', 0)} "
          f"(both count as failures), runs that raised an error (no outcome): {len(missing)}")
    commits = collections.Counter((m["git_commit"], m["git_dirty"], m["split"], m["chrono_build"])
                                  for m in metas.values())
    for (c, d, s, b), n in commits.items():
        print(f"  git_commit {c}  git_dirty {d}  split {s}  build {b}: {n} runs")
    ok_commit = all(m["git_commit"] == head and m["git_dirty"] is False for m in metas.values())
    print(f"all runs: git_commit = frozen commit and git_dirty = False: {ok_commit}")
    extra = sorted(p.stem for p in EXP.glob("*.json") if p.stem not in {j[0] for j in all_jobs})
    print(f"json files in data/experiment_runs that are not in the design: {len(extra)}" + (f" {extra}" if extra else ""))
    exp_seeds = {int(m["seed"]) for m in metas.values()}
    other = collections.defaultdict(set)
    n_other = 0
    for p in (ROOT / "data").rglob("*.json"):
        if EXP in p.parents:
            continue
        try:
            m = json.load(open(p))
        except Exception:
            continue
        if isinstance(m, dict) and "seed" in m and m["seed"] is not None:
            n_other += 1
            other[str(p.parent.relative_to(ROOT / "data"))].add(int(m["seed"]))
    print(f"experiment seeds: {len(exp_seeds)} distinct, {min(exp_seeds)} to {max(exp_seeds)}; "
          f"other run jsons under data/: {n_other}")
    overlap_any = False
    for folder, seeds in sorted(other.items()):
        ov = sorted(exp_seeds & seeds)
        overlap_any |= bool(ov)
        print(f"  {folder:<28} {len(seeds):>5} distinct seeds, {min(seeds)} to {max(seeds)}; "
              f"overlap with the experiment seeds: {len(ov)}" + (f" {ov}" if ov else ""))
    print(f"no seed overlap with any other split: {not overlap_any}")
    return ok_commit and not missing and not overlap_any and not extra


def main():
    head = frozen_commit()
    all_jobs, workers = jobs()
    assert len({j[0] for j in all_jobs}) == len(all_jobs), "run ids are not unique"
    if "--verify" not in sys.argv:
        EXP.mkdir(parents=True, exist_ok=True)
        todo = [j for j in all_jobs if not done(j[0])]
        for j in todo:                               # leftovers of an interrupted run
            for p in EXP.glob(j[0] + ".*"):
                p.unlink()
            for p in EXP.glob(j[0] + "_costmap.npz"):
                p.unlink()
        print(f"experiment: {len(all_jobs)} runs in the design, {len(todo)} to run now, {workers} workers, "
              f"frozen commit {head}", flush=True)
        t0, failed = time.time(), []
        if todo:
            with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
                for k, (run_id, err) in enumerate(pool.imap_unordered(worker, todo, chunksize=1), 1):
                    if err:
                        failed.append(run_id)
                        print(f"RUN FAILED: {run_id}\n{err}", flush=True)
                    if k % 24 == 0 or k == len(todo):
                        print(f"  {k} of {len(todo)} done, {time.time() - t0:.0f} s", flush=True)
        print(f"runs that raised an error in this call: {len(failed)} {failed}")
    ok = verify(all_jobs, head)
    print(f"\nEXPERIMENT COMPLETE AND VERIFIED: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
