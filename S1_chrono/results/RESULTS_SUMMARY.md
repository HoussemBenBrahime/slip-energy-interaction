# Results summary — paper S1, pre-registered analysis

Written by `src/make_results_summary.py`. Every number is read from the output files of the
pre-registered analysis `src/analyze.py` (run unchanged; `results/tables/experiment/`). No
interpretation beyond the decision rules of `docs/preregistration.md`, section 7.

## 1. H1 (primary): interaction of localisation and planner on `e`, Level 2

- LEVEL 2 (H1): 30 fields, 150 runs (A: 30, B: 30, C: 30, D: 30, P1static: 30)
- fields excluded from the models: 0
- PRIMARY outcome e [J/m]: 30 complete fields, 120 runs; decision analysis = per-field contrasts, t with 29 df
- condition means: A 162.947, B 162.978, C 161.368, D 161.017
- per-field I_f: mean -0.3825, SD 1.4540 (n - 1); smallest I_f -7.480, largest +1.436 J/m (no outlier removal)

| Quantity (per-field contrasts, t with n - 1 df) | Estimate | SE | 95 % CI | 90 % CI |
|---|---|---|---|---|
| `I = D - C - B + A` [J/m] | -0.382 | 0.265 | -0.925 to +0.160 | -0.834 to +0.069 |
| `ln(D A / (C B))` | -0.00225 | 0.00153 | -0.00537 to +0.00087 | -0.00484 to +0.00035 |

- ratio D A / (C B) = 0.99775 (95 % CI 0.99464 to 1.00088)
- SESOI = 2 % of the mean e of A = 3.2589 J/m
- **DECISION: EQUIVALENCE (90 % CI within +-SESOI)**

Decision rule (pre-registration, section 7): synergy if the upper 95 % limit of `I` is < 0; antagonism if
the lower limit is > 0; equivalence (no interaction of relevant size) if the 90 % CI lies within +-SESOI;
otherwise inconclusive.

Reported alongside, not used for the decision (mixed model `e ~ L * P + (1 | field)`):

- reported alongside, NOT used for the decision: MixedLM REML (lbfgs), var(field) 68.8379, var(residual) 7.9111

| Mixed model, Wald | Estimate | SE | 95 % CI | 90 % CI |
|---|---|---|---|---|
| I (L:P) [J/m] | -0.382 | 1.027 | -2.395 to +1.630 | -2.072 to +1.307 |
| L main [J/m] | -0.160 | 0.514 | -1.167 to +0.846 | -1.005 to +0.685 |
| P main [J/m] | -1.770 | 0.514 | -2.776 to -0.763 | -2.615 to -0.925 |

## 2. Main effects of L and P on `e` (secondary), Level 2

| Effect (per-field contrasts, t) | Estimate [J/m] | SE | 95 % CI | 90 % CI |
|---|---|---|---|---|
| L (L1 - L0, averaged over P) | -0.160 | 0.136 | -0.439 to +0.119 | -0.392 to +0.072 |
| P (P1 - P0, averaged over L) | -1.770 | 0.869 | -3.547 to +0.007 | -3.246 to -0.294 |

## 3. H2: interaction against slip, Level 3

- LEVEL 3 (H2): 8 cells, 256 runs; fields excluded from the models: 0

| Cell | Fields | Runs not `success` | Mean true slip in patches | `I_cell` [J/m] | SE | 95 % CI (t) |
|---|---|---|---|---|---|---|
| sand_20N | 8 | 0 | 0.0915 | +0.635 | 0.495 | -0.535 to +1.806 |
| sand_40N | 8 | 0 | 0.1654 | +0.073 | 0.035 | -0.009 to +0.156 |
| sand_60N | 8 | 0 | 0.2346 | +0.308 | 0.296 | -0.391 to +1.007 |
| sand_80N | 8 | 0 | 0.3037 | -0.224 | 0.245 | -0.803 to +0.355 |
| wet_20N | 8 | 0 | 0.1270 | +0.016 | 0.063 | -0.133 to +0.165 |
| wet_40N | 8 | 0 | 0.2491 | +0.071 | 0.050 | -0.047 to +0.189 |
| wet_60N | 8 | 0 | 0.3895 | -0.720 | 0.741 | -2.471 to +1.032 |
| wet_80N | 8 | 0 | 0.5248 | -0.610 | 0.697 | -2.257 to +1.038 |

- Weighted least squares of the signed `I_cell` on slip (weights 1 / SE^2, 8 cells): slope -0.201 J/m per unit slip, SE 0.539, 95 % CI -1.520 to +1.118 (t with 6 df); intercept +0.098.
- Mean Level 3 `I` (unweighted mean of the cell estimates): -0.0562 J/m.
- slope CI excludes 0: False; sign(slope) = sign(mean I): True; H2 SUPPORTED: False
- **Decision: H2 supported: False.** Rule (section 7): H2 is supported if the slope's 95 % CI excludes 0 AND its sign equals the sign of the mean Level 3 `I`.

## 4. Secondary outcomes, Level 2 (per-field contrasts, t)

| Outcome | Fields | Mean A | Mean B | Mean C | Mean D | Contrast | Estimate | SE | 95 % CI | 90 % CI |
|---|---|---|---|---|---|---|---|---|---|---|
| E_progress [J/m] | 30 | 163.993 | 164.026 | 162.619 | 162.482 | I | -0.170 | 0.320 | -0.823 to +0.484 | -0.713 to +0.373 |
|  |  |  |  |  |  | L main | -0.052 | 0.342 | -0.751 to +0.648 | -0.632 to +0.529 |
|  |  |  |  |  |  | P main | -1.459 | 0.755 | -3.004 to +0.085 | -2.742 to -0.176 |
| \|along-track error\| [m] | 30 | 2.916 | 0.509 | 2.332 | 0.441 | I | +0.514 | 0.162 | +0.183 to +0.846 | +0.239 to +0.790 |
|  |  |  |  |  |  | L main | -2.149 | 0.310 | -2.784 to -1.514 | -2.677 to -1.621 |
|  |  |  |  |  |  | P main | -0.326 | 0.110 | -0.551 to -0.101 | -0.513 to -0.139 |
| \|cross-track error\| [m] | 30 | 0.640 | 0.773 | 0.669 | 0.776 | I | -0.025 | 0.029 | -0.084 to +0.033 | -0.074 to +0.023 |
|  |  |  |  |  |  | L main | +0.120 | 0.038 | +0.043 to +0.197 | +0.056 to +0.184 |
|  |  |  |  |  |  | P main | +0.016 | 0.017 | -0.019 to +0.052 | -0.013 to +0.046 |
| true final goal error [m] | 30 | 3.134 | 0.997 | 2.605 | 0.951 | I | +0.483 | 0.151 | +0.173 to +0.793 | +0.226 to +0.740 |
|  |  |  |  |  |  | L main | -1.895 | 0.295 | -2.499 to -1.291 | -2.397 to -1.393 |
|  |  |  |  |  |  | P main | -0.288 | 0.091 | -0.474 to -0.102 | -0.442 to -0.133 |
| mission time [s] | 30 | 100.637 | 107.866 | 101.150 | 106.692 | I | -1.687 | 0.524 | -2.758 to -0.616 | -2.577 to -0.797 |
|  |  |  |  |  |  | L main | +6.386 | 0.946 | +4.451 to +8.320 | +4.779 to +7.992 |
|  |  |  |  |  |  | P main | -0.331 | 0.261 | -0.864 to +0.202 | -0.774 to +0.112 |

The mixed model of each outcome is in `results/tables/experiment/level2_models.csv`.

Descriptive per condition (means over all runs; P1static = reference, not part of the hypotheses;
its `e` uses the `P_f` of A-D and exists only where it reached `P_f`, count `e` n):

| Condition | Runs | Mean `e` | `e` n | Mean E_progress | Mean goal error [m] | Signed along [m] | Signed cross [m] | Mean abs. along [m] | Mean abs. cross [m] | Success within 1 m | Mean time [s] | Sand [m] | Wet [m] | Runs not `success` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 30 | 162.947 | 30 | 163.993 | 3.134 | +2.916 | +0.215 | 2.916 | 0.640 | 1 | 100.637 | 4.814 | 4.686 | 0 |
| B | 30 | 162.978 | 30 | 164.026 | 0.997 | +0.509 | +0.289 | 0.509 | 0.773 | 17 | 107.866 | 4.819 | 4.803 | 0 |
| C | 30 | 161.368 | 30 | 162.619 | 2.605 | +2.327 | +0.226 | 2.332 | 0.669 | 2 | 101.150 | 4.600 | 3.625 | 0 |
| D | 30 | 161.017 | 30 | 162.482 | 0.951 | +0.430 | +0.279 | 0.441 | 0.776 | 18 | 106.692 | 4.616 | 3.687 | 0 |
| P1static | 30 | 160.867 | 30 | 162.339 | 0.968 | +0.450 | +0.270 | 0.450 | 0.787 | 18 | 106.682 | 4.509 | 3.750 | 0 |

Status `success` means that the ESTIMATED position reached the goal (pre-registration, section 3).

## 5. Deviations D1-D23

Titles from `docs/deviations.md` (full text, reasons and evidence there). All of D1-D22 were decided
before the freeze.

- **D1.** Every run tows a drawbar load (after step 2) — 2026-11-29
- **D2.** Seed ranges and clean-tree rule (before step 4a) — 2026-11-29
- **D3.** Level 3 scope restricted to trained soils (after step 4b) — 2026-11-29
- **D4.** 5 s standstill at the start of every run (after step 5 diagnosis) — 2026-11-29
- **D5.** sigma_gyro fixed to the sensor value (after step 5 diagnosis) — 2026-11-29
- **D6.** q_bg fixed to the sensor value (after the revised check e' failed) — 2026-11-29
- **D7.** Unicycle kinematic floor accepted (after step 5 diagnosis) — 2026-11-29
- **D8.** P1 cost definition and imperfect prior map (after step 6) — 2026-11-29
- **D9.** Slip estimator retrained as v2 with closed-loop-style data (after step 7a) — 2026-11-29
- **D10.** Step 4c check (j) failed on firm — accepted — 2026-11-29 (also F2)
- **D11.** Step 4c check (c) LOSO failed on firm — accepted — 2026-11-29 (also F3)
- **D12.** SCM shear-displacement flaw: patch Chrono SCM and re-run the pipeline — 2026-11-29
- **D13.** SCM patch v2 (per-wheel-pass shear reset) adopted; v1 rejected — 2026-11-29
- **D14.** Re-run of the pipeline on the patched simulator (v3): decisions taken BEFORE running — 2026-11-29
- **D15.** Step 4a check (b) failed on the v3 data — accepted; edge rows excluded from all training — 2026-11-29
- **D16.** Step 4b checks (i), (j): limits scaled by the median-slip ratio — decided BEFORE training v3 — 2026-11-29
- **D17.** Step 4b check (d) (calibration) failed for v3 — accepted — 2026-11-29 (also F6)
- **D18.** L0 strengthened: calibrated effective wheel radius; q_pos range extended — decided BEFORE pre-registration — 2026-11-29
- **D19.** Separate odometry noises and heading-aware tuning objective, both modes — 2026-11-29
- **D20.** Robot footprint in P1's cost map — 2026-11-29
- **D21.** Lateral drift diagnostic (step 7c, part 1) — 2026-11-29
- **D22.** Primary outcome and analysis of I changed before the freeze — 2026-11-29
- **D23.** Not used: the pre-registered analysis ran unchanged — 2026-11-30

## 6. Provenance

- Experiment runs: 406 (150 Level 2, 256 Level 3), split ['experiment']; statuses {'success': 406}.
- `git_commit` of the runs: ['bdb95dee580e49dec1ea31b8df0a74e5d22d46e9'] ("Pre-registration FROZEN"); `git_dirty` values: [False]; simulator build(s): ['patched-v2 10.0.0'], PyChrono ['10.0.0 (source build, tag 10.0.0, patch v2)'].
- `src/analyze.py` used for the analysis: git blob 79b9e52aadcc4f48bc7a1f3d8e5c7de37c60b9f5; in the frozen commit: 79b9e52aadcc4f48bc7a1f3d8e5c7de37c60b9f5; identical: True.
- Analysis output: `results/tables/experiment/analysis_report.txt`; tables in the same folder; figures
  `results/figures/level2_interaction.png`, `results/figures/level3_h2.png`.
- Not pre-registered, descriptive only, kept apart: `results/tables/experiment/exploratory_report.txt`
  (heading "EXPLORATORY - NOT PRE-REGISTERED"); none of its numbers is used in this summary.
- The pilot and feasibility runs are not part of any number here.
