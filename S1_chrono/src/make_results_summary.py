"""make_results_summary.py - writes results/RESULTS_SUMMARY.md.

No number is typed here: every number of the summary is read from the files
written by the pre-registered analysis (src/analyze.py, unchanged) in
results/tables/experiment/ (analysis_report.txt, level2_models.csv,
level2_descriptive.csv, level2_I_per_field.csv, level3_cells.csv,
level3_h2_regression.csv); the provenance is read from the run jsons in
data/experiment_runs and the deviation titles from docs/deviations.md.
No interpretation beyond the pre-registered decision rules.

Usage:  python src/make_results_summary.py
"""

import json
import re
import subprocess
import sys

import pandas as pd

from logger import SPLIT_DIRS
from sim_core import ROOT

T = ROOT / "results" / "tables" / "experiment"
DEC = "per-field contrasts (decision)"


def ci(r, k, d=3):
    return (f"{r[k + '_est']:+.{d}f} | {r[k + '_se']:.{d}f} | {r[k + '_lo95']:+.{d}f} to {r[k + '_hi95']:+.{d}f} | "
            f"{r[k + '_lo90']:+.{d}f} to {r[k + '_hi90']:+.{d}f}")


def main():
    rep = (T / "analysis_report.txt").read_text().splitlines()

    def line(start):
        hits = [s.strip() for s in rep if s.strip().startswith(start)]
        if len(hits) != 1:
            raise SystemExit(f"expected exactly one report line starting with {start!r}, found {len(hits)}")
        return hits[0]

    mod = pd.read_csv(T / "level2_models.csv")
    dec = mod[mod["analysis"] == DEC].set_index("outcome")
    mix = mod[mod["analysis"] != DEC].set_index("outcome")
    desc = pd.read_csv(T / "level2_descriptive.csv")
    i_f = pd.read_csv(T / "level2_I_per_field.csv")
    cells = pd.read_csv(T / "level3_cells.csv")
    h2 = pd.read_csv(T / "level3_h2_regression.csv").iloc[0]
    e, ln = dec.loc["e"], dec.loc["ln_e"]

    # provenance, from the run jsons
    metas = [json.load(open(p)) for p in sorted(SPLIT_DIRS["experiment"].glob("L[23]_*.json"))]
    commits = sorted({m["git_commit"] for m in metas})
    dirty = sorted({bool(m["git_dirty"]) for m in metas})
    statuses = pd.Series([m["outcome"]["status"] for m in metas]).value_counts().to_dict()
    n2, n3 = sum(m["run_id"].startswith("L2_") for m in metas), sum(m["run_id"].startswith("L3_") for m in metas)
    subj = subprocess.run(["git", "log", "-1", "--format=%s", commits[0]], capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() if len(commits) == 1 else "?"
    sha = subprocess.run(["git", "hash-object", "--no-filters", str(ROOT / "src" / "analyze.py")],
                         capture_output=True, text=True, cwd=ROOT).stdout.strip()
    sha_frozen = subprocess.run(["git", "rev-parse", f"{commits[0]}:S1_chrono/src/analyze.py"], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip() if len(commits) == 1 else "?"

    # deviations D1 - D23: titles from docs/deviations.md
    devs = {}
    for s in (ROOT / "docs" / "deviations.md").read_text().splitlines():
        m = re.match(r"### D(\d+)(?: \((F\d+)\))?\. (.*)", s)
        if m:
            devs[int(m.group(1))] = m.group(3) + (f" (also {m.group(2)})" if m.group(2) else "")
    missing = [k for k in range(1, 24) if k not in devs]

    o = []
    A = o.append
    A("# Results summary — paper S1, pre-registered analysis")
    A("")
    A("Written by `src/make_results_summary.py`. Every number is read from the output files of the")
    A("pre-registered analysis `src/analyze.py` (run unchanged; `results/tables/experiment/`). No")
    A("interpretation beyond the decision rules of `docs/preregistration.md`, section 7.")
    A("")
    A("## 1. H1 (primary): interaction of localisation and planner on `e`, Level 2")
    A("")
    A(f"- {line('LEVEL 2 (H1):')}")
    A(f"- {rep[[i for i, s in enumerate(rep) if s.startswith('LEVEL 2 (H1):')][0] + 1].strip()}")
    A(f"- {line('PRIMARY outcome e [J/m]:')}")
    A(f"- {line('condition means: A')}")
    A(f"- {line('per-field I_f:')}; smallest I_f {i_f['I_f'].min():+.3f}, largest {i_f['I_f'].max():+.3f} J/m "
      f"(no outlier removal)")
    A("")
    A("| Quantity (per-field contrasts, t with n - 1 df) | Estimate | SE | 95 % CI | 90 % CI |")
    A("|---|---|---|---|---|")
    A(f"| `I = D - C - B + A` [J/m] | {ci(e, 'I')} |")
    A(f"| `ln(D A / (C B))` | {ci(ln, 'I', 5)} |")
    A("")
    A(f"- ratio {line('ln scale (per-field contrasts):').split('ratio ', 1)[1]}")
    A(f"- {line('SESOI =')}")
    A(f"- **{line('DECISION:')}**")
    A("")
    A("Decision rule (pre-registration, section 7): synergy if the upper 95 % limit of `I` is < 0; antagonism if")
    A("the lower limit is > 0; equivalence (no interaction of relevant size) if the 90 % CI lies within +-SESOI;")
    A("otherwise inconclusive.")
    A("")
    A("Reported alongside, not used for the decision (mixed model `e ~ L * P + (1 | field)`):")
    A("")
    A(f"- {line('reported alongside, NOT used for the decision:')}")
    A("")
    A("| Mixed model, Wald | Estimate | SE | 95 % CI | 90 % CI |")
    A("|---|---|---|---|---|")
    m_e = mix.loc["e"]
    for k, name in (("I", "I (L:P)"), ("L_main", "L main"), ("P_main", "P main")):
        A(f"| {name} [J/m] | {ci(m_e, k)} |")
    A("")
    A("## 2. Main effects of L and P on `e` (secondary), Level 2")
    A("")
    A("| Effect (per-field contrasts, t) | Estimate [J/m] | SE | 95 % CI | 90 % CI |")
    A("|---|---|---|---|---|")
    A(f"| L (L1 - L0, averaged over P) | {ci(e, 'L_main')} |")
    A(f"| P (P1 - P0, averaged over L) | {ci(e, 'P_main')} |")
    A("")
    A("## 3. H2: interaction against slip, Level 3")
    A("")
    A(f"- {line('LEVEL 3 (H2):')}; fields excluded from the models: "
      f"{rep[[i for i, s in enumerate(rep) if s.startswith('LEVEL 3 (H2):')][0] + 1].split(':')[1].strip()}")
    A("")
    A("| Cell | Fields | Runs not `success` | Mean true slip in patches | `I_cell` [J/m] | SE | 95 % CI (t) |")
    A("|---|---|---|---|---|---|---|")
    for _, c in cells.iterrows():
        A(f"| {c['cell']} | {int(c['n_fields'])} | {int(c['not_success'])} | {c['slip']:.4f} | {c['I']:+.3f} | "
          f"{c['se']:.3f} | {c['lo95']:+.3f} to {c['hi95']:+.3f} |")
    A("")
    A(f"- Weighted least squares of the signed `I_cell` on slip (weights 1 / SE^2, {int(h2['n_cells'])} cells): "
      f"slope {h2['slope']:+.3f} J/m per unit slip, SE {h2['slope_se']:.3f}, 95 % CI {h2['slope_lo95']:+.3f} to "
      f"{h2['slope_hi95']:+.3f} (t with {int(h2['df'])} df); intercept {h2['intercept']:+.3f}.")
    A(f"- Mean Level 3 `I` (unweighted mean of the cell estimates): {h2['mean_I_level3']:+.4f} J/m.")
    A(f"- {line('mean Level 3 I (unweighted mean of the cell estimates)').split('; ', 1)[1]}")
    A(f"- **Decision: H2 supported: {bool(h2['H2_supported'])}.** Rule (section 7): H2 is supported if the slope's "
      f"95 % CI excludes 0 AND its sign equals the sign of the mean Level 3 `I`.")
    A("")
    A("## 4. Secondary outcomes, Level 2 (per-field contrasts, t)")
    A("")
    A("| Outcome | Fields | Mean A | Mean B | Mean C | Mean D | Contrast | Estimate | SE | 95 % CI | 90 % CI |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for y in [k for k in dec.index if k not in ("e", "ln_e")]:
        r = dec.loc[y]
        for j, (k, name) in enumerate((("I", "I"), ("L_main", "L main"), ("P_main", "P main"))):
            label = str(r["scale"]).replace("|", "\\|")          # a bare | would split the table cell
            head = (f"{label} | {int(r['n_fields'])} | {r['mean_A']:.3f} | {r['mean_B']:.3f} | "
                    f"{r['mean_C']:.3f} | {r['mean_D']:.3f}") if j == 0 else " |  |  |  |  | "
            A(f"| {head} | {name} | {ci(r, k)} |")
    A("")
    A("The mixed model of each outcome is in `results/tables/experiment/level2_models.csv`.")
    A("")
    A("Descriptive per condition (means over all runs; P1static = reference, not part of the hypotheses;")
    A("its `e` uses the `P_f` of A-D and exists only where it reached `P_f`, count `e` n):")
    A("")
    A("| Condition | Runs | Mean `e` | `e` n | Mean E_progress | Mean goal error [m] | Signed along [m] | "
      "Signed cross [m] | Mean abs. along [m] | Mean abs. cross [m] | Success within 1 m | Mean time [s] | "
      "Sand [m] | Wet [m] | Runs not `success` |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in desc.iterrows():
        A(f"| {r['cond']} | {int(r['runs'])} | {r['e_mean']:.3f} | {int(r['e_n'])} | {r['E_progress_mean']:.3f} | "
          f"{r['goal_err_mean']:.3f} | {r['along_signed_mean']:+.3f} | {r['cross_signed_mean']:+.3f} | "
          f"{r['abs_along_mean']:.3f} | {r['abs_cross_mean']:.3f} | {int(r['success_1m'])} | {r['time_mean']:.3f} | "
          f"{r['sand_m_mean']:.3f} | {r['wet_m_mean']:.3f} | {int(r['not_success'])} |")
    A("")
    A("Status `success` means that the ESTIMATED position reached the goal (pre-registration, section 3).")
    A("")
    A("## 5. Deviations D1-D23")
    A("")
    A("Titles from `docs/deviations.md` (full text, reasons and evidence there). All of D1-D22 were decided")
    A("before the freeze.")
    A("")
    for k in sorted(devs):
        A(f"- **D{k}.** {devs[k]}")
    if missing:
        A(f"- Numbers without an entry in `docs/deviations.md`: {', '.join('D%d' % k for k in missing)}.")
    A("")
    A("## 6. Provenance")
    A("")
    A(f"- Experiment runs: {len(metas)} ({n2} Level 2, {n3} Level 3), split "
      f"{sorted({m['split'] for m in metas})}; statuses {statuses}.")
    A(f"- `git_commit` of the runs: {commits} (\"{subj}\"); `git_dirty` values: {dirty}; simulator build(s): "
      f"{sorted({m['chrono_build'] for m in metas})}, PyChrono {sorted({m['pychrono_version'] for m in metas})}.")
    A(f"- `src/analyze.py` used for the analysis: git blob {sha}; in the frozen commit: {sha_frozen}; "
      f"identical: {sha == sha_frozen and sha != ''}.")
    A("- Analysis output: `results/tables/experiment/analysis_report.txt`; tables in the same folder; figures")
    A("  `results/figures/level2_interaction.png`, `results/figures/level3_h2.png`.")
    A("- Not pre-registered, descriptive only, kept apart: `results/tables/experiment/exploratory_report.txt`")
    A("  (heading \"EXPLORATORY - NOT PRE-REGISTERED\"); none of its numbers is used in this summary.")
    A("- The pilot and feasibility runs are not part of any number here.")
    (ROOT / "results" / "RESULTS_SUMMARY.md").write_text("\n".join(o) + "\n")
    print("\n".join(o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
