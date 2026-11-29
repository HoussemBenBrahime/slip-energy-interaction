"""outcomes.py - PRIMARY outcome of the pre-registration (D22), per field.

Evaluation only: uses the TRUE position and the measured energy integrals of
the logged runs; nothing here is used by the robot software.

For a field f and the conditions c in A-D (same field, same sensor seed):
    progress  p_c(t) = (TRUE position - start) . u,  u = unit vector
                       start -> goal of the mission definition; mission phase
                       only (rows with phase == "mission")
    P_f  = min over the 4 conditions A-D of max_t p_c(t)
    t_c  = first logged time (100 Hz rows, no interpolation) with p_c(t) >= P_f
    e_c  = (E_motor + E_static at t_c, minus their value at the first mission
            row) / P_f                                               [J/m]
If P_f <= 0 the field is excluded (and reported by the caller).
Every condition is thus compared over the SAME progress P_f along the
start -> goal line. A further run of the same field (reference P1static) gets
e only if it reached P_f; P1static never enters P_f.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

CONDS = ("A", "B", "C", "D")
_COLS = ["t", "true_x", "true_y", "E_motor", "E_static", "phase"]


def progress_series(meta: dict, parquet_path) -> dict:
    """Mission-phase series of one run: time since mission start, progress p
    along start -> goal [m], energy since mission start [J]."""
    df = pd.read_parquet(parquet_path, columns=_COLS)
    m = df[df["phase"] == "mission"]
    sx, sy = float(meta["start_pose"][0]), float(meta["start_pose"][1])
    gx, gy = float(meta["goal"][0]), float(meta["goal"][1])
    line = math.hypot(gx - sx, gy - sy)
    ux, uy = (gx - sx) / line, (gy - sy) / line
    p = (m["true_x"].to_numpy() - sx) * ux + (m["true_y"].to_numpy() - sy) * uy
    e = (m["E_motor"] + m["E_static"]).to_numpy()
    t = m["t"].to_numpy()
    return {"t": t - t[0], "p": p, "E": e - e[0]}


def primary_outcome(runs: dict, data_dir) -> dict:
    """runs: {condition: run json dict} of ONE field; must contain A-D, may
    contain further conditions (reference). Returns
    {"P_f", "excluded", "e": {cond: J/m or None}, "t_c": {cond: s or None},
     "p_max": {cond: m}}."""
    missing = [c for c in CONDS if c not in runs]
    if missing:
        raise ValueError(f"field incomplete, missing conditions {missing}")
    series = {c: progress_series(m, Path(data_dir) / f"{m['run_id']}.parquet") for c, m in runs.items()}
    p_max = {c: float(s["p"].max()) for c, s in series.items()}
    p_f = min(p_max[c] for c in CONDS)
    out = {"P_f": p_f, "excluded": bool(p_f <= 0.0), "p_max": p_max,
           "e": {c: None for c in runs}, "t_c": {c: None for c in runs}}
    if out["excluded"]:
        return out
    for c, s in series.items():
        hit = np.nonzero(s["p"] >= p_f)[0]
        if len(hit) == 0:                    # only possible for a reference condition
            continue
        i = int(hit[0])
        out["e"][c] = float(s["E"][i] / p_f)
        out["t_c"][c] = float(s["t"][i])
    return out
