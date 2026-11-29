"""prereg_hashes.py - sha256 table of the pre-registration (section 8).

    python src/prereg_hashes.py            print the table (markdown rows)
    python src/prereg_hashes.py --check    compare the table in
                                           docs/preregistration.md with the files
"""

import hashlib
import re
import sys

from sim_core import ROOT

PREREG = ROOT / "docs" / "preregistration.md"
SRC = ("sim_core.py", "sensors.py", "logger.py", "slip_estimator.py", "ekf.py", "energy_model.py",
       "cost_map.py", "planner.py", "controller.py", "mission.py", "field_gen.py", "pilot.py",
       "power_analysis.py", "outcomes.py", "analyze.py", "run_experiment.py", "prereg_hashes.py")


def groups():
    return [
        ("Frozen models", ["models/slip_mlp_v3.pt", "models/slip_mlp_v3.json", "models/slip_v3_aux.pt",
                           "models/split_v3.json", "models/energy_v3.json"]),
        ("Configs", sorted(str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob("*.yaml"))),
        ("Simulator patch", ["patches/scm_kshear_reset_v2.patch"]),
        ("Source code (mission, pilot, sample size, experiment, analysis)", ["src/" + n for n in SRC]),
    ]


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def table():
    rows = ["| Group | File | sha256 |", "|---|---|---|"]
    for g, files in groups():
        rows += [f"| {g} | `{f}` | `{sha(f)}` |" for f in files]
    return "\n".join(rows)


def check():
    """(ok, messages): every file of groups() is in the table of the
    pre-registration with its current sha256, and the table lists no other file."""
    listed = dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", PREREG.read_text()))
    want = {f: sha(f) for _, files in groups() for f in files}
    msgs = [f"not in the table: {f}" for f in want if f not in listed]
    msgs += [f"hash differs: {f}" for f in want if f in listed and listed[f] != want[f]]
    msgs += [f"in the table but not expected: {f}" for f in listed if f not in want]
    return not msgs, msgs, len(want)


if __name__ == "__main__":
    if "--check" in sys.argv:
        ok, msgs, n = check()
        print(f"pre-registration hash table: {n} files, all match: {ok}" + "".join("\n  " + m for m in msgs))
        sys.exit(0 if ok else 1)
    print(table())
