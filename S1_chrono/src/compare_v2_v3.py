"""compare_v2_v3.py - key numbers, unpatched (v2) vs patched (v3). Report only.

Reads the saved outputs of verify_step4b / 5 / 6 / 7a
  v2: logs/verify_step4b_v2.txt, verify_step5_v2.txt, verify_step6_v2.txt, verify_step7a_v2.txt
  v3: logs/v3/verify_step4b.txt, verify_step5.txt, verify_step6.txt, verify_step7a.txt
and the two energy models (models/archive/energy_v2.json, models/energy_v3.json).
No number is computed here except the energy per true metre, which is evaluated
with EnergyModel.energy_per_metre (full variant) at lambda_hat = the model's
median slip estimate of the soil, v = 0.4 m/s, kappa = 0, F = 40 and 70 N.

Usage:  python src/compare_v2_v3.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = {"v2": lambda n: ROOT / "logs" / f"{n}_v2.txt", "v3": lambda n: ROOT / "logs" / "v3" / f"{n}.txt"}
MODELS = {"v2": ROOT / "models" / "archive", "v3": ROOT / "models"}
SOILS = ["firm", "sand", "wet"]


def read(tag):
    out = {}
    L = LOG[tag]("verify_step4b").read_text().splitlines()
    for l in L:
        p = l.split()
        if len(p) == 5 and p[0] == "indist_test":
            out[("indist", p[1])] = float(p[2])
        if len(p) == 9 and p[0] in SOILS + ["all"] and p[1].isdigit() and p[5].isdigit():
            out[("cl_inst", p[0])], out[("cl_2s", p[0])] = float(p[3]), float(p[7])
        m = re.match(r"\(d\) calibration.*1-sigma coverage ([\d.]+), 2-sigma coverage ([\d.]+)", l)
        if m:
            out["cov1"], out["cov2"] = float(m.group(1)), float(m.group(2))
    for l in LOG[tag]("verify_step5").read_text().splitlines():
        p = l.split()
        if len(p) == 11 and p[1] in ("L0", "L1"):
            out[("rmse", p[1], p[0])], out[("contain", p[1], p[0])] = float(p[7]), float(p[10])
        m = re.match(r"chi_cal = ([\d.]+)", l)
        if m:
            out["chi_cal"] = float(m.group(1))
    for l in LOG[tag]("verify_step6").read_text().splitlines():
        p = l.split()
        if len(p) == 6 and p[0] == "all" and p[1] == "330":
            out["mape"] = float(p[3])
    sys.path.insert(0, str(ROOT / "src"))
    from energy_model import EnergyModel
    info = json.load(open(MODELS[tag] / f"energy_{tag}.json"))
    em = EnergyModel.load(tag, "full", MODELS[tag])
    for s in SOILS:
        out[("lam", s)] = info["median_lambda_hat"][s]
        for F in (40.0, 70.0):
            out[("jm", s, F)] = float(em.energy_per_metre(s, info["median_lambda_hat"][s], 0.0, F, 0.4))
    txt = LOG[tag]("verify_step7a").read_text()
    m = re.search(r"\(b\) mean true final goal error: A = ([\d.]+) m, B = ([\d.]+) m", txt)
    out["goalA"], out["goalB"] = float(m.group(1)), float(m.group(2))
    for s, v in re.findall(r"^\s+(firm|sand)\s+MAE ([\d.]+) over", txt, re.M):
        out[("lam_mae", s)] = float(v)
    return out


def main():
    a, b = read("v2"), read("v3")
    print("KEY NUMBERS: unpatched (v2, conda PyChrono 10.0.0) vs patched (v3, patched-v2 10.0.0)")
    print(f"{'quantity':<62}{'v2':>10}{'v3':>10}{'v3 - v2':>11}")

    def row(name, k, d=4):
        print(f"{name:<62}{a[k]:>10.{d}f}{b[k]:>10.{d}f}{b[k] - a[k]:>+11.{d}f}")
    for s in SOILS + ["field"]:
        row(f"slip MAE, in-distribution test, {s}", ("indist", s))
    for s in SOILS:
        row(f"slip MAE, closed-loop test, instantaneous, {s}", ("cl_inst", s))
    for s in SOILS:
        row(f"slip MAE, closed-loop test, 2 s averages, {s}", ("cl_2s", s))
    row("slip sigma calibration, 1-sigma coverage", "cov1")
    row("slip sigma calibration, 2-sigma coverage", "cov2")
    row("chi_cal", "chi_cal")
    for mode in ("L0", "L1"):
        for g in SOILS + ["field", "all"]:
            row(f"{mode} position RMSE, % of path, {g}", ("rmse", mode, g), 2)
    for mode in ("L0", "L1"):
        row(f"{mode} 95 % containment, all 36 runs", ("contain", mode, "all"), 3)
    row("energy model, held-out MAPE of P_hat vs P_meas [%]", "mape", 2)
    for F in (40.0, 70.0):
        for s in SOILS:
            row(f"J per true metre, {s}, F = {F:g} N (lambda_hat = model median)", ("jm", s, F), 2)
    for s in SOILS:
        row(f"   median lambda_hat used, {s}", ("lam", s))
    row("7a mean true goal error, A = (L0, P0) [m]", "goalA", 3)
    row("7a mean true goal error, B = (L1, P0) [m]", "goalB", 3)
    for s in ("firm", "sand"):
        row(f"7a lambda_hat MAE on the missions, {s}", ("lam_mae", s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
