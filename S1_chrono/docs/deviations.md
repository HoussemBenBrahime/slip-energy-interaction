# Deviations log — paper S1

A dated record of every change to the design or to a verification check after
it was first specified, and of every failed check that was accepted.
Each entry gives: **what** changed, **why**, **who decided**, and the **evidence**
(script output, commit). Nothing here changes a result after the fact; entries
are added when the decision is taken.

"Assistant" = the AI coding assistant used to write the code under
the author's direction (see README, "AI assistance"). "Houssem" = Houssem Ben Brahim.
Commit hashes refer to the git repository in `~/houssem_PHD_File`.

---

## Part A — Design decisions taken by Houssem

### D1. Every run tows a drawbar load (after step 2) — 2026-11-29

- **What:** every experiment run tows an implement modelled as a drawbar load
  (default 40 N, rearward along the heading). Level 3 varies soil × load.
  Slip is always averaged over at least 4 s.
- **Why:** without load, turning slip barely depends on the soil, so the soil
  factor would have almost no effect on slip.
- **Who decided:** Houssem.
- **Evidence:** `verify_step2.py`, turn runs at 0 N: chi differs between soils
  by only ~0.04 at 1 m radius (1.42 / 1.44 / 1.47) and outer-side slip stays
  at 0.05–0.07. Step 1b found a real 1.7–2 s speed oscillation, hence the 4 s
  averaging rule. Commit `d89e0a2`; `implement.drawbar_N` in `configs/robot.yaml`.

### D2. Seed ranges and clean-tree rule (before step 4a) — 2026-11-29

- **What:** training runs use seeds ≥ 100000, experiment runs 1–99999. Runs of
  split `training` or `experiment` refuse to start on a dirty git tree.
- **Why:** keep training and experiment data separable and every published run
  traceable to one commit.
- **Who decided:** Houssem.
- **Evidence:** refusal implemented and tested in `src/logger.py`; commit `0fb0bd6`.
- **Note:** seeds 2000xx (diag runs) and 3000xx / 3001xx (EKF tuning,
  energy fit) also lie above 100000; they are distinguished by split and by
  the `purpose` field of the run json, as specified by Houssem per step.

### D3. Level 3 scope restricted to trained soils (after step 4b) — 2026-11-29

- **What:** `slip_mlp_v1` is declared valid only on trained soils. Level 3
  varies soil × load within firm / sand / wet × 0–80 N. Estimator
  generalisation is reported as a limitation.
- **Why:** leave-one-soil-out results are poor on unseen soils.
- **Who decided:** Houssem.
- **Evidence:** `verify_step4b.py`: LOSO R² is negative on held-out sand
  (−0.07 / −0.03) and wet (−0.24 / −0.07), and the variance is overconfident
  (held-out wet: 1-sigma coverage 0.03–0.08). Commit `08cdfcc`.

### D4. 5 s standstill at the start of every run (after step 5 diagnosis) — 2026-11-29

- **What:** every run starts with a 5 s standstill for gyro-bias
  initialisation, identical in all conditions (`standstill_s: 5.0` in
  `configs/run.yaml`).
- **Why:** with the original 0.5 s standstill the gyro bias was not learned
  well enough; the original heading check (e) failed.
- **Who decided:** Houssem.
- **Evidence:** first `verify_step5.py` run: final heading error ≥ 5° in 6 runs
  (L0) and 5 runs (L1), all 60 s runs; the heading error correlated 0.80 with
  (remaining bias error × duration). Commit `01db79f`.

### D5. sigma_gyro fixed to the sensor value (after step 5 diagnosis) — 2026-11-29

- **What:** `sigma_gyro` = noise density × √rate = 0.002443 rad/s in both L0
  and L1; not tuned.
- **Why:** the position-RMSE tuning objective set it 2–3.5 times too large
  (0.0053 / 0.0085 rad/s), which slowed gyro-bias learning.
- **Who decided:** Houssem.
- **Evidence:** first tuning result in commit `ca7ee4d` (`configs/ekf.yaml`
  at that commit); design note commit `01db79f`.

### D6. q_bg fixed to the sensor value (after the revised check e' failed) — 2026-11-29

- **What:** `q_bg` (gyro-bias random walk) = `bias_walk_rads_sqrts` = 1e-4
  rad/s/√s in both L0 and L1; not tuned. Only `sigma_odo`, `q_v`, `q_w` (and
  `q_pos` by the containment rule) remain tuned. Step-5 metrics are
  development checks; paper localisation results come from Level 1 runs only.
- **Why:** the tuning objective does not constrain `q_bg`; the two modes landed
  at opposite ends (L0 1.0e-6, L1 2.5e-4), so L0's heading uncertainty was too
  small.
- **Who decided:** Houssem.
- **Evidence:** second `verify_step5.py` run: L0 on `verify5_heading_wet_1`,
  heading error 3.97° vs own std 1.25° (ratio 3.16 > 3). After the fix both
  modes report ~2.8–2.9° std at 90 s, largest ratio 1.42. Commit `1017a36`.

### D7. Unicycle kinematic floor accepted (after step 5 diagnosis) — 2026-11-29

- **What:** the unicycle model has a measured floor of ~0.7 % of path length
  from unmodelled sideways velocity; accepted and reported as a limitation.
  The motion model is not extended.
- **Why:** dead reckoning with the TRUE forward speed and TRUE yaw, ignoring
  sideways velocity, already ends 0.70 % of path length off.
- **Who decided:** Houssem.
- **Evidence:** diagnostic on the 36 runs (0.703 % without sideways velocity,
  0.011 % with it); "kinematic_floor" column of `verify_step5.py`
  (firm 0.718, sand 0.839, wet 0.606, field 0.614, all 0.703 %).

### D8. P1 cost definition and imperfect prior map (after step 6) — 2026-11-29

- **Finding (step 6):** lambda_hat does not improve the prediction of power.
  Held-out MAPE is 3.02 % with the lambda_hat term and 3.19 % without it
  (firm 2.52 / 2.54, sand 2.82 / 3.04, wet 3.65 / 3.89). Soil class, commanded
  speed, curvature and drawbar load already explain the power. At 40 N and
  0.4 m/s the model gives 111 J/m (firm), 140 J/m (sand), 120 J/m (wet).
- **What (decision):** lambda_hat matters through distance. P1's online cost
  observation is energy per TRUE metre = P_meas / (v_wheel * (1 - lambda_hat)),
  attributed to map cells at the ESTIMATED position. The prior soil map is
  imperfect (realistic farm maps); P1 discovers some soft areas online.
  Before Level 2, fields, missions and the analysis plan are pre-registered
  in `docs/preregistration.md` and not changed after.
- **Why:** with a perfect prior map and a power model that does not need
  lambda_hat, the localisation factor could reach the planner only weakly;
  an imperfect map makes the online observation (which needs both the
  estimated position and lambda_hat) the mechanism under test.
- **Who decided:** Houssem.
- **Evidence:** `verify_step6.py` output (report-only table); commit `5be175e`.

### D9. Slip estimator retrained as v2 with closed-loop-style data (after step 7a) — 2026-11-29

- **What failed:** step 7a check (e). In the closed-loop missions (seeds
  400000-400002, drawbar 60 N) the lambda_hat MAE of `slip_mlp_v1` was 0.0488
  on firm and 0.0368 on sand, i.e. 4.55x and 2.28x its step 4b in-distribution
  test MAE (limit 1.5x).
- **Cause:** distribution shift from the step commands of the training data
  to the smooth commands of the mission controller (long, almost straight
  driving; a 1 s ramp; commands that change slightly on every tick). The mean
  estimate stayed roughly right (bias +0.004 to +0.009 on firm) but the error
  standard deviation doubled and was not steady in time. On constant-command
  turns the same estimator was accurate (MAE 0.002-0.007), so long steady
  driving alone is not the cause.
- **Decision:** retrain the slip estimator as v2 with closed-loop-style
  training data added (pure pursuit following random waypoint routes). Same
  network, same procedure, same checks; only the data changes. The step 7a
  missions (seeds 400000+) are not used for training or tuning. `slip_mlp_v1`
  is archived under `models/archive/`, not deleted. The EKF L1 parameters and
  the energy model are then re-tuned / refitted with v2.
- **Who decided:** Houssem.
- **Evidence:** `logs/verify_step7a.txt` (first run) and the two diagnostics
  reported with it. The check was NOT changed.

### D12. SCM shear-displacement flaw: patch Chrono SCM and re-run the pipeline — 2026-11-29

- **Diagnosis (Houssem):** the 1.9 s speed / slip oscillation (first seen in
  step 1b, limiting the slip estimator in step 7a, D9) is a modelling flaw in
  Chrono SCM. `SCMTerrain` accumulates the Janosi shear displacement
  (`NodeRecord.kshear`) per grid node and never resets it after the contact
  ends, so a rear wheel rolling in the front wheel's rut mobilises shear
  strength without slip.
- **Evidence as supplied with the decision** (runs with this repository's
  `sim_core`; the assistant session that wrote this entry has no record of
  those runs, so they are reproduced in the repository by
  `src/diag_scm_shear.py` before anything is patched, see below):
  - distance travelled per oscillation ≈ 2 × wheelbase: 0.50 / 0.72 / 1.14 m
    for wheelbase 0.25 / 0.36 / 0.50 m, constant across speed and wheel
    radius, absent at 0 N;
  - with the rear wheels offset 12 cm out of the ruts (sand, 60 N, 0.4 m/s)
    the speed standard deviation drops from 0.025 to 0.002 m/s and the slip
    rises from 0.14 to 0.25.
- **Decision (Houssem):** patch SCM so that `kshear` restarts for every wheel
  pass (set to zero for a node when its contact ends), rebuild PyChrono
  10.0.0 in a separate conda environment (`chrono_patched`), verify the patch
  (`src/verify_scm_patch.py`), and re-run the whole pipeline (steps 1–7a).
  No other part of SCM is touched (sinkage, yield pressure and plastic memory
  are kept). The patch is stored as `patches/scm_kshear_reset.patch`; every
  run json records the Chrono build and the sha256 of the patch.
- **Consequences:** all data generated so far (`data/`) come from the
  unpatched build and are moved to `data/archive_unpatched/`; every number
  reported in steps 1–7a so far is superseded by the re-run. The uncommitted
  stage-3 work of steps 5/6 (v2) and the step 7a code are parked on the git
  branch `pre_scm_patch`.
- **Reproduction in the repository:** output of `src/diag_scm_shear.py`
  (unpatched build) is kept in `logs/diag_scm_shear_unpatched.txt` and
  `results/tables/scm_shear_unpatched.json`; the patch verification output is
  kept in `logs/verify_scm_patch.txt`.

### D13. SCM patch v2 (per-wheel-pass shear reset) adopted; v1 rejected — 2026-11-29

- **First verification (patch v1, `patches/scm_kshear_reset.patch`,
  `logs/verify_scm_patch.txt`):** checks (a)-(c) passed, (d) and (e) failed.
  v1 reset `kshear` of a node when its ray-cast hit was lost.
- **Build effect vs patch effect (`src/diag_scm_builds.py`,
  `logs/diag_scm_builds.txt`):** the unmodified tag 10.0.0 was built from
  source (env `chrono_src`) with the same compiler, flags, definitions and
  SIMD setting (off) as the patched builds. Slip of the source build minus
  the conda package: at most 0.00053 on the single wheel (0-20 N) and at most
  0.00094 on the four-wheel cases, i.e. **build effect <= 0.001 slip**. Patch
  v1 minus source build on the single wheel: +0.011 / +0.020 / +0.023 at
  10 / 15 / 20 N. The failure of (e) was therefore caused by patch v1, not by
  the build.
- **Flicker (`src/diag_scm_flicker.py`, `logs/diag_scm_flicker.txt`,
  instrumented but otherwise unmodified build,
  `patches/scm_flicker_diag_instrumentation.patch`):** a node is ray-hit by a
  body, missed for >= 1 step and hit again by the same body within 50 ms.
  Single wheel at 15 N, t >= 4 s: **500 events/s**, 147 /s on nodes in
  contact before and after the gap, **59 % of the contact nodes** (per-second
  sets; 69 % over the whole run). Four-wheel in-rut case: 102 events/s, none
  on nodes in contact on both sides, 19 % of the contact nodes. With v1 every
  such event restarted the shear displacement in the middle of a wheel pass.
- **Decision (Houssem):** v1 rule rejected. **Patch v2**
  (`patches/scm_kshear_reset_v2.patch`): every SCM node stores an identifier
  of the contactable that last loaded it (initially none); when a DIFFERENT
  contactable loads the node, `kshear` is set to 0 before the accumulation
  and the identifier is updated. The same contactable never resets `kshear`,
  even after missed steps. Nothing else in SCM is changed. Built in env
  `chrono_patched2` with the same flags as `chrono_src`.
- **Verification of v2 against `chrono_src`
  (`logs/verify_scm_patch_v2.txt`, thresholds unchanged):** (a), (b), (c),
  (e) pass - single wheel and four-wheel out-of-rut case are identical to the
  source build (difference 0.00000), oscillation gone (vx std 0.0251 ->
  0.0037 m/s). **(d) FAILED:** in-rut slip 0.2527 is not between the
  unpatched in-rut value (0.1357) and the out-of-rut value (0.2449); it is
  0.0078 above the out-of-rut value. The check is NOT edited; it is recorded
  as failed (F4 in Part C).
- **Explanation of (d) (Houssem):** the expectation behind (d) was wrong. SCM
  has no compaction-dependent strength gain, and by the Bekker-Janosi thrust
  equation a shorter contact patch needs more slip for the same thrust. In
  the rut the rear wheel only sinks about 9.4 mm below the surface left by
  the front wheel (total 22.7 mm, front 13.3 mm) instead of 20.3 mm into
  fresh soil.
- **Measured contact lengths (`src/diag_contact_length.py`,
  `logs/diag_contact_length.txt`, patched v2, report only):** rear wheels in
  rut 0.046 m (extent of loaded nodes; 0.066 m counting loaded 0.02 m grid
  columns) against 0.060 m (0.080 m) out of the rut; front wheels 0.050 m
  (0.070 m) and 0.048 m (0.068 m). Janosi factor
  f = 1 - K/(i l)(1 - exp(-i l / K)), K = 0.02 m, rear wheels: 0.242 (0.322)
  in rut at slip 0.2527, 0.292 (0.363) out of rut at slip 0.2449. The
  estimates given with the decision were about 0.044 m and 0.065 m.
- **Limitation (carried to the paper):** SCM has no compaction-dependent
  strength gain; with patch v2 a wheel in a rut gets no shear benefit from
  the earlier pass and, because of its shorter contact patch, needs slightly
  more slip than on fresh soil. Multi-pass effects of real soil are therefore
  not represented.
- **Consequences:** the project uses env `chrono_patched2` from now on
  (PROJECT_CONTEXT.md section 3); every run json records `chrono_build`
  ("patched-v2 10.0.0"), the patch file name and its sha256; training and
  experiment runs refuse to start on any other build (`configs/run.yaml`,
  `simulator`). All earlier data are in `data/archive_unpatched/`. The models
  in `models/` were fitted on unpatched data and are superseded by the
  re-run of the pipeline.
- **Choices of the assistant to be aware of:** (i) in v2 "hit by a different
  contactable" is implemented at the point of the shear accumulation, i.e.
  for a node LOADED by the contactable (after SCM's no-contact test), not for
  a bare ray-cast hit; the chassis has no collision shape, so only wheels can
  trigger it; (ii) check (a) uses the stage-1 numbers of the baseline build
  `chrono_src` (`results/tables/scm_shear_chrono_src.json`, written in step A
  before the v2 run), because the source build is not bit-identical to the
  conda package; (iii) Chrono's CMake enables Eigen's OpenMP only on a second
  configure; all source builds were configured twice so that their compile
  flags and definitions are identical.

### D14. Re-run of the pipeline on the patched simulator (v3): decisions taken BEFORE running — 2026-11-29

- **Decided by Houssem before any v3 run was generated:**
  1. `verify_step4b.py` check (c) (leave-one-soil-out: MLP MAE < zero-slip
     MAE on every held-out soil) becomes **REPORT ONLY**, because the
     experiment uses trained soils only (D3, D11). Its numbers are still
     printed. All other checks of all steps stay blocking and unchanged.
  2. Training data keeps the drawbar range 0-80 N. The load range of the
     experiment is set later, in the pre-registration, after the pilot.
  3. The pipeline is re-run with the same seeds, the same scripts and the
     same checks on the patched simulator (env `chrono_patched2`, D13). Model
     versions become v3 (`slip_mlp_v3`, `energy_v3`); v1 / v2 files are kept
     in `models/archive/`. chi_cal and BOTH EKF modes are re-tuned (same
     method, same budget, sigma_gyro and q_bg fixed). Step 7a check (e) uses
     the v3 in-distribution test MAE per soil as reference.
- **Note (Houssem):** on the patched simulator chi is about 1.61-1.67 for all
  soils and radii (step 2 re-run: unpatched 1.30-1.47, depending on radius).
  This makes L0's single calibrated chi more accurate, i.e. L0 is a stronger
  baseline than before.
- **Implementation:** check (c) is printed as "REPORT ONLY (D14, not
  blocking)" and is excluded from "ALL CHECKS"; committed before the v3 runs.
  The step 5 / 6 / 7a code parked on branch `pre_scm_patch` (tune_ekf
  `--modes`, energy-model version lookup, mission.py, planner.py,
  verify_step7a.py, field `test_mission`) is brought back to `main` in the
  same commit, without the v2 results (`configs/ekf.yaml`, figures).

### D15. Step 4a check (b) failed on the v3 data — accepted; edge rows excluded from all training — 2026-11-29

- **What failed:** `verify_step4a.py` check (b) ("robot stayed >= 0.5 m
  inside the terrain in 100 % of rows") on the v3 step-command data: run
  `train_firm_006` (seed 100006, drawbar 27.1 N) came within 0.395 m of the
  terrain edge for 2.5 s (t = 46.86-49.34 s; 249 of 900 000 rows). It stayed
  on the terrain and finished normally. All other 149 runs are >= 0.5 m
  inside (`logs/v3/verify_step4a.txt`).
- **Cause (Houssem; not tested by a separate run):** wider avoidance turns on
  the patched simulator (chi about 1.62; step 2 re-run), with the unchanged
  boundary rule (3 m zone, commanded radii 0.8 / 1.0 m).
- **Decision (Houssem):** accepted. The check is not changed. The data are not
  regenerated (same seeds and scripts as v1 / v2).
- **New general rule for ALL training:** rows with the chassis closer than
  0.5 m to the terrain edge are excluded from the training labels.
- **Implementation:** `labels.edge_min_m: 0.5` in `configs/estimator.yaml`
  and `edge_min_m: 0.5` in `configs/energy.yaml`. `train_slip.py`: the labels
  of such rows are set to NaN in the data loader (in-distribution train and
  validation runs and the LOSO folds); `energy_model.py`: a 1 s fit window
  containing such a row is dropped from the fit. Both print the number of
  excluded rows per run set. Evaluation (test runs, held-out and high-load
  energy runs, all verify scripts) excludes nothing (choice of the
  assistant, Part D).

### D16. Step 4b checks (i), (j): limits scaled by the median-slip ratio — decided BEFORE training v3 — 2026-11-29

- **Decided by Houssem before `slip_mlp_v3` was trained** (and before the v3
  closed-loop data were generated).
- **What:** the limits of `verify_step4b.py` checks (i) and (j) are scaled,
  per soil, by the ratio of the median true slip patched / unpatched from the
  two `verify_step4a.py` outputs (line (f)): firm 0.1247 / 0.0718, sand
  0.2527 / 0.1464, wet 0.3980 / 0.2685. New limits: (i) firm 0.043, sand
  0.043, wet 0.052; (j) firm 0.026, sand 0.026, wet 0.037.
- **Why:** P1's cost error depends on the slip error relative to slip; the old
  absolute limits were set on the unpatched physics with about 1.5-1.7 times
  less slip.
- **Implementation:** the scaled values are computed in `verify_step4b.py`
  from `logs/v3/verify_step4a.txt` and `logs/verify_step4a_unpatched.txt`
  (old limit x ratio, rounded to 3 decimals) and the ratio is printed. The old
  absolute limits (0.025 / 0.025 / 0.035 and 0.015 / 0.015 / 0.025) are
  printed next to them as REPORT ONLY. The unpatched output was produced by
  running the same `verify_step4a.py` on `data/archive_unpatched/training_runs`
  (new option `--train-dir`; all 8 checks pass there, medians 0.0718 /
  0.1464 / 0.2685 as recorded in step 4a).

### D18. L0 strengthened: calibrated effective wheel radius; q_pos range extended — decided BEFORE pre-registration — 2026-11-29

- **Why (Houssem):** on the patched physics L0 was much weaker than L1
  (step 5, v3: position RMSE 13.3 % of path against 0.64 %). Real robots
  calibrate their odometry, so a no-slip baseline without any calibration of
  the forward speed would be a straw man.
- **What:** L0 gets an effective wheel-radius scale `s_cal` (ONE constant,
  pooled soils), calibrated on the same 12 `ekf_tuning_v2` runs like
  `chi_cal`: L0 `v_side = s_cal * w_side * r`. L1 is unchanged (it uses
  lambda_hat). The `q_pos` search range is extended to [0.005, 0.5] for BOTH
  modes (L0 hit the old upper limit 0.12), same method and budget. Both
  modes are re-tuned; `verify_step5.py` and `verify_step7a.py` are re-run
  with no check changed.
- **Note (Houssem):** chi_cal is 1.893 on the tuning runs against about 1.62
  at 0 N in step 2, because the tuning runs carry 0-80 N drawbar load.
- **Implementation (choices of the assistant, Part D):** `s_cal` = least
  squares of the TRUE forward chassis speed against the no-slip encoder
  forward speed, `s = sum(v_enc * v_true) / sum(v_enc^2)`, all rows of the 12
  runs. The L0 yaw-rate odometry stays `r * (wR - wL) / (chi_cal * track)`,
  i.e. the effective track is `s_cal * chi_cal * track`, so that `s_cal` does
  not undo the chi calibration. `q_pos` grid: 10 log-spaced values over the
  range (the old grid also had 10 values).
- **Result of D18 alone:** `verify_step5.py` check (e') FAILED for L0 (mean
  |final heading error| 3.28 deg, limit 3; one wet run at 3.32 x the EKF
  heading std). Not accepted (D19). Evidence: `logs/v3/tune_ekf_d18.txt`,
  `logs/v3/verify_step5_d18.txt`, `logs/v3/verify_step7a_d18.txt`.

### D19. Separate odometry noises and heading-aware tuning objective, both modes — 2026-11-29

- **Why (Houssem):** the (e') failure after D18 is NOT accepted: a baseline
  with degraded heading would favour L1.
- **Rule (Houssem):** a fix after seeing a result is allowed only if it makes
  the comparison harder for the hypothesis (strengthens L0) and is applied
  identically to both modes.
- **What (applies to BOTH L0 and L1):**
  1. Separate odometry noise parameters `sigma_odo_v` (forward speed) and
     `sigma_odo_w` (yaw rate from the encoders) replace the shared
     `sigma_odo`.
  2. Tuning objective = mean over tuning runs of [position RMSE / path
     length + heading RMSE in radians]. A heading error of theta rad makes
     the position drift theta m per m travelled, so both terms are on the
     same scale; no extra weight.
  3. Budget: 100 random candidates for each mode (was 60), same ranges for
     both modes, same seed of the candidate generator. `sigma_odo_w` range
     [0.01, 2.0] rad/s, log-uniform. `q_pos` by the same containment rule,
     grid [0.005, 0.5].
  `s_cal` (forward speed only, least-squares formula of D18) and `chi_cal`
  are kept as implemented.
- **Implementation (choices of the assistant, Part D):** odometry noise
  covariance of z = [v, omega_odo]: L0 `diag(sigma_odo_v^2, sigma_odo_w^2)`;
  L1 the same diagonal plus the slip variance of each side propagated through
  J (as before). `sigma_odo_v` keeps the range of the old `sigma_odo`
  ([0.005, 0.2] m/s). Heading RMSE = RMS over all rows of a run of the wrapped
  difference between the estimated and the TRUE yaw.
- **Evidence:** `logs/v3/tune_ekf_d19.txt`, `logs/v3/verify_step5_d19.txt`,
  `logs/v3/verify_step7a_d19.txt`.

### D20. Robot footprint in P1's cost map — 2026-11-29

- **Why (Houssem):** in step 7b P1 planned the robot CENTRE next to costly
  cells (mean estimated |y| 2.48 m against the strip edge at 2.50 m), so the
  wheels were in the sand. Correctness fix; it works against the interaction
  hypothesis.
- **What:** before planning, each cell's cost becomes the maximum cost within
  the robot's half-width 0.30 m (dilation on the grid), for P1 and P1static.
  P0 unchanged. `verify_step7b.py` re-run, no check changed.
- **Implementation (assistant):** `footprint_half_width: 0.30` in
  `configs/cost_map.yaml`; with the 0.25 m grid the disc of 0.30 m covers the
  cell and its 4 edge neighbours (diagonals are 0.354 m away). The learned
  (undilated) map is kept and saved; the planner gets the dilated one.

### D21. Lateral drift diagnostic (step 7c, part 1) — 2026-11-29

- **D21a (Houssem): physical left yaw accepted as a simulator property.**
  Open loop on uniform firm soil the robot yaws to its own left: 0.23-0.25 m
  lateral drift per 30 m at 60 N, 0.02-0.06 m at 0 N, body-fixed (follows
  the heading), left wheel torque about 2 % above the right one, independent
  of the creation order of the wheels (`src/diag_drift.py`,
  `logs/v3/diag_drift.txt`). It is identical in all conditions, corrected in
  closed loop by gyro feedback, and favours no condition. Nothing is fixed.
  Report-only follow-up (`logs/v3/diag_drift_d21a.txt`), same case
  (heading 0, 60 N): rigid ground without SCM +1.10 m per 30 m
  (tau_L - tau_R = -0.024 N m); unpatched build `chrono_src` on SCM +0.33 m
  per 30 m (tau_L - tau_R = +0.045 N m). The left drift is therefore present
  without SCM and without the patch: it comes from the multibody / contact
  setup, not from SCM or the kshear patch. The cause inside that setup was
  not investigated.
- **D21b (Houssem): heading error from the gyro bias random walk accepted.**
  In missions the estimated heading ends 3-6 deg off the true heading
  (seed-dependent sign; `logs/v3/diag_drift_7b_logs.txt`), which gives most
  of the true goal error. The gyro model is NOT changed (changing it after
  seeing results would favour the L effect). Since D19, L0 and L1 differ
  only in forward distance. The pre-registration therefore splits the true
  final goal error into along-track error (along the start->goal line) and
  cross-track error (perpendicular), both secondary outcomes; along-track is
  the pre-specified secondary outcome for the L effect.

---

### D22. Primary outcome and analysis of I changed before the freeze — 2026-11-29

- **Decided by Houssem after the pilot and before any experiment run.** The
  pilot is discarded. Reason: a VALIDITY flaw, not the direction of an effect.
- **Primary outcome.** `E_progress` compares the conditions over different
  stretches of the field (in the pilot A and C stop 2-7 m short of the goal).
  New primary outcome, per field f and condition c: progress p_c(t) =
  projection of the TRUE position minus start onto the unit vector
  start -> goal (mission phase); P_f = min over A-D of max_t p_c(t); t_c =
  first time with p_c(t) >= P_f; e_c = (mission-phase energy E_motor +
  E_static at t_c) / P_f [J/m]. If P_f <= 0 the field is excluded and
  reported. `E_progress` becomes a secondary outcome. Code: `src/outcomes.py`.
- **Answers to the open points of the draft:** leaving the terrain = timeout
  (failure); along / cross-track errors analysed as absolute values, signed
  means also reported; Level 3 uses the SAME 8 field geometries (seeds
  600000-600007) in every (soil, load) cell, field is a random effect; SESOI
  from the pilot mean of A for n and from the Level 2 mean of A for the
  decision; H2: weighted regression (1 / SE^2) of the SIGNED I_cell on the
  mean measured true slip in patches, supported if the slope's 95 % CI
  excludes 0 AND its sign equals the sign of the mean Level 3 I.
- **Seeds.** Experiment seeds are 500000-699999; PROJECT_CONTEXT updated.
- **Confidence interval of I: correction of the error term (decided by
  Houssem on 2026-11-29 for consistency with the paired design and the
  sample-size rule, not for direction; question raised by the assistant
  while testing `src/analyze.py` on the pilot).** Applied everywhere:
  Level 2 CI of I and of ln(DA / CB) from the per-field contrasts
  (one-sample t, n - 1 df); Level 3 I_cell and its SE from the per-field
  contrasts of the 8 fields of the cell (t, 7 df), H2 regression weights
  1 / SE_cell^2; main effects of L and P from per-field contrasts; the
  random-intercept mixed model stays as a secondary table only. Background: the
  sample-size rule uses the SD of the per-field contrast I_f, but the model
  of the draft, `e ~ L * P + (1 | field)`, has a random intercept only: its
  SE of I also contains the field-to-field variation of the L and P effects
  and is several times larger, so n from the rule would not give the planned
  power. Decision: the 95 % / 90 % CI of I comes from the per-field
  contrasts (mean of I_f, SD / sqrt(n), t with n - 1 df); the mixed model is
  reported alongside and is not used for a decision. This choice was made
  after seeing pilot output; it changes the error term, not the estimate,
  and the decision rule is unchanged.
- **Field 700001 (pilot), report only** (`src/diag_plan_replay.py`,
  `logs/v3/diag_plan_replay_700001.txt`): the P1 planned path equals the P0
  path at every replan (C: 101 of 101, D: 122 of 122; the replay reproduces
  the logged plan events exactly), and every logged column of C equals A and
  of D equals B. The zero contrast of that field is therefore genuine.
- **Pre-freeze design fix: firm headland (decided by Houssem on 2026-11-29,
  not result-driven; it removes censoring and, if anything, helps L0).** A
  smoke run before the freeze (seed 900001, condition A, sand field, 20 N,
  split diag) ended with `left_field`: L0's calibrated radius underestimates
  distance at low load, the robot was 2.6 m past the goal at the terrain
  edge while its estimate was still 1.7 m before the goal. Fix: the
  SIMULATED terrain of a generated field is extended with firm soil, 10 m
  beyond each end in x and 5 m on each side in y (`headland` in
  `configs/fieldgen.yaml`; 60 x 30 m). Field, patches, start, goal, prior
  map, all conditions and the planner's 1.5 m edge margin (40 x 20 m field)
  are unchanged. `left_field` now means leaving the extended terrain and
  stays a failure. Smoke run repeated: status `success`, true final goal
  error 4.220 m (along -4.215 m, cross -0.200 m); wall time 199 s against
  201 s before; the two other smoke runs (D wet 20 N, P1static mixed 60 N)
  177 s against 185 s and 198 s against 198 s, same mission times. Fields
  of `configs/field.yaml` (steps 7a, 7b) have no headland. The pilot was run
  without the headland; no pilot run left the field.
- **Placeholders filled by their rules:** n = 30 (n_sup 3, n_tost 3 on the
  primary outcome, floor 30); top load 80 N (0 of 4 timeouts).

### D23. Not used: the pre-registered analysis ran unchanged — 2026-11-30

- Houssem reserved D23 for a BUG fix of `src/analyze.py` (code not doing what
  the frozen text says), should the analysis of the experiment crash or
  produce an output that does not match the pre-registration.
- **No fix was needed and none was made.** `src/analyze.py` (sha256 of the
  frozen hash table, `python src/prereg_hashes.py --check`: 38 files, all
  match) was run once on the 406 experiment runs from the clean tree at the
  frozen commit `bdb95de`; it finished without error and the assistant found
  no output that differs from section 7 of the pre-registration. Output:
  `logs/v3/analysis_experiment.txt` =
  `results/tables/experiment/analysis_report.txt`.
- There is therefore no deviation D23; the number is kept so that the list
  D1-D23 of the results summary is complete.

### D24. Soil parameters verified; `configs/soils.yaml` kept unchanged (after the results) — 2026-11-30

- **Verification by Houssem, reported when the repository was prepared for
  publication, after the analysis commit `7664dc8`:** "n, kc, kphi, c, phi
  checked against Wong (2008) Table 2.3 as reproduced in NASA
  TM-20250006958, Table 1 (all identical); the 38 % moisture clayey-soil
  row is the intended one (the 55 % row is stiffer, kphi 1262.53); janosi K
  (0.010-0.025 m) is an assumption, not from Table 2.3."
- **The verification is Houssem's.** The assistant did not check the values
  against the book or the NASA report.
- **`configs/soils.yaml` is unchanged.** It is one of the 38 frozen files of
  section 8 of the pre-registration and still says "TO BE VERIFIED BY
  HOUSSEM" in its `source` strings and header; that text describes the state
  at the freeze. The verification note is recorded here and in `README.md`
  instead. `python src/prereg_hashes.py --check`: 38 files, all match.
- **History of this entry.** The commit "Repository documentation"
  (`073f7e2`) had replaced "TO BE VERIFIED" in the `source` strings and the
  header comment of `configs/soils.yaml` (no soil value changed; checked by
  code), which made the hash check report 37 of 38. Houssem decided to keep
  the frozen configs byte-identical: the next commit ("Keep frozen configs
  unchanged; verification note in README/D24") restores the file from the
  frozen commit `bdb95de`. No run was made in between.
- No soil value was changed by the verification. The pre-registration text
  is frozen and is not edited: its sentence "All soil parameters still have
  to be verified against Wong (2008), Table 2.3" describes the state at the
  freeze.

## Part B — Changes to verification checks

### C1. Step 5 check (c) → (c') — 2026-11-29

- **Original:** L1_oracle mean final error < 1 % of path length.
- **Revised (c'):** L1_oracle mean final error < L1 mean final error in every
  soil group, and L1_oracle mean final error ≤ 1.2 % of path length; the
  kinematic floor is printed per group.
- **Why:** the original failed at 1.002 % because of the kinematic floor (D7),
  not because of an implementation error.
- **Who decided:** Houssem. Marked in code and output as "REVISED after step 5
  diagnosis (Houssem's decision)".
- **Evidence:** first `verify_step5.py` run (1.002 %); online = offline
  exactly (check f).

### C2. Step 5 check (e) → (e') — 2026-11-29

- **Original:** final heading error < 5° for L0 and L1 in every one of the 36 runs.
- **Revised (e'):** on 8 new 90 s runs (seeds 200200–200207, 5 s standstill):
  mean |final heading error| < 3° for L0 and for L1, and in every run
  |error| < 3 × the EKF's own heading standard deviation. The original numbers
  on the 36 runs are still printed, report only.
- **Why:** the 36 runs have only a 0.5 s standstill (see D4); a hard per-run
  limit is not reachable given the simulated gyro's bias random walk (~2.6°
  1-sigma over 85 s).
- **Who decided:** Houssem.
- **Evidence:** see D4 and D6. Final result: mean 1.94° (L0), 1.92° (L1),
  largest ratio 1.42. Report-only original check: max 6.92° (L0), 6.10° (L1).

### C3. Step 5 check (g): purpose string — 2026-11-29

- **What:** check (g) asserts purpose `ekf_tuning_v2` instead of `ekf_tuning`.
- **Why:** the tuning runs were regenerated with the 5 s standstill (D4). The
  first tuning runs (`ekftune_*`, seeds 300000–300011) are kept on disk and
  not used; this is recorded in `configs/ekf.yaml`.
- **Who decided:** Houssem (new runs and purpose name); the assistant adapted
  the check text accordingly.

### C4. Step 4b check (c) (LOSO) → report only — 2026-11-29

- **Original:** blocking check "LOSO: MLP MAE < zero-slip MAE on every
  held-out soil" (failed for v2 on firm, accepted as D11).
- **Revised:** report only from the v3 re-run on; decided before running
  (D14). Reason: the experiment uses trained soils only (D3, D11).

### C5. Step 4b checks (i), (j): limits scaled — 2026-11-29

- **Original:** (i) instantaneous MAE <= 0.025 firm / sand, <= 0.035 wet;
  (j) MAE of 2 s averages <= 0.015 firm / sand, <= 0.025 wet.
- **Revised (D16, decided before training v3):** old limit x median true slip
  patched / unpatched per soil: (i) 0.043 / 0.043 / 0.052; (j) 0.026 / 0.026 /
  0.037. The old limits are printed as report only.

---

## Part C — Failed checks that were accepted

### F1. Step 5 check (c') failed on firm — accepted — 2026-11-29

- **What:** (c') failed on firm by 0.04 % of path (oracle 0.787 % vs L1
  0.749 %); both at the kinematic floor 0.718 %; per-run 4/10 vs 6/10;
  accepted by Houssem as noise, check NOT changed.
- **Why accepted:** on firm soil slip is small and well estimated, so the
  oracle and L1 both sit on the kinematic floor; what is left (heading drift,
  sideways velocity) is not removed by knowing the true slip, so the ordering
  is decided by chance. The oracle is clearly better where slip matters
  (wet: 1.196 % vs 1.796 %), and its overall error (1.062 %) meets the 1.2 % limit.
- **Who decided:** Houssem.
- **Evidence:** `logs/verify_step5_final.txt` (final `verify_step5.py` output,
  "ALL CHECKS: FAIL" because of this one check). Mean final errors: 0.163 m
  (oracle) vs 0.154 m (L1) on ~20 m paths.

### D10 (F2). Step 4c check (j) failed on firm — accepted — 2026-11-29

- **What:** v2 check (j) failed on firm by 0.0005 (0.0155 vs 0.015); sand and
  wet pass; v2 firm improved from v1 0.0261.
- **Why accepted:** a lambda_hat error of ~0.015 changes P1's per-metre cost
  by ~1.5 %, far below the 25–30 % cost differences between soils.
- **Who decided:** Houssem. Check not changed.
- **Evidence:** `logs/verify_step4b_v2.txt`: MAE of 2 s averages on the 24
  `mlp_test_cl` runs: firm 0.0155 (limit 0.015), sand 0.0113 (limit 0.015),
  wet 0.0148 (limit 0.025); v1 on the same runs: 0.0261 / 0.0129 / 0.0169.

### D11 (F3). Step 4c check (c) LOSO failed on firm — accepted — 2026-11-29

- **What:** v2 check (c) LOSO failed on firm (ratio 1.057; v1 was 0.49).
- **Why accepted:** part of the trained-soils-only scope (D3); the experiment
  uses only trained soils; the full LOSO table is reported as a limitation in
  the paper.
- **Who decided:** Houssem. Check not changed.
- **Evidence:** `logs/verify_step4b_v2.txt`: LOSO MLP MAE / zero-slip MAE on
  the held-out soil: firm 1.057, sand 0.422, wet 0.702 (v1: 0.490 / 0.592 /
  0.622). Held-out R² (L / R): firm −0.888 / −0.831, sand 0.489 / 0.443,
  wet −0.521 / −0.339.

### F4. SCM patch verification check (d) failed — accepted — 2026-11-29

- **Check:** patched, rear offset 0: slip between the unpatched offset-0 and
  offset-0.12 values. **Result (patch v2):** 0.2527, bounds 0.1357 and 0.2449.
- **Decision (Houssem):** accepted, check not edited; the expectation was
  wrong (no compaction-dependent strength gain in SCM, shorter contact patch
  in the rut). Explanation and measured contact lengths: D13.

### F5. Step 4a check (b) failed on the v3 data — accepted — 2026-11-29

- **Check:** robot stayed >= 0.5 m inside the terrain in 100 % of rows.
  **Result:** minimum 0.395 m, 249 of 900 000 rows (one run).
- **Decision (Houssem):** accepted, check not changed, data not regenerated;
  edge rows are excluded from all training labels (D15).

### D17 (F6). Step 4b check (d) (calibration) failed for v3 — accepted — 2026-11-29

- **Check:** calibration: 1-sigma coverage in [0.55, 0.80], 2-sigma in
  [0.88, 0.99] (in-distribution test, all soils, both sides).
  **Result (slip_mlp_v3):** 1-sigma coverage 0.8397 > 0.80; 2-sigma 0.9667 in
  range. The estimator is under-confident on every soil and side (1-sigma
  0.82-0.88). v2: 0.7707 / 0.9471 (passed).
- **Decision (Houssem):** accepted; not recalibrated; check not changed.
- **Why accepted:** under-confidence makes L1 trust lambda_hat less, which
  works against the L1 hypothesis (conservative); the 1 / 2-sigma pattern
  reflects heavy-tailed errors, not a broken variance; EKF consistency is
  tested end-to-end by `verify_step5.py` check (d). Not recalibrated, because
  that would add a method step after seeing test results.
- **Evidence:** `logs/v3/verify_step4b.txt`.

### Note on accepted failures — 2026-11-29

From pre-registration (step 7b) on, pass criteria are fixed before running
and are not accepted after failure.

---

## Part D — Choices made by the assistant where the specification was open

These were reported to Houssem in the step reports; they are listed here so
that the record is complete. None changes a check.

| Date | Step | What | Why |
|---|---|---|---|
| 2026-11-28 | 1 | Soil values typed from memory of Wong (2008) Table 2.3; clayey soil uses the 38 % moisture row. | The book was not available; every value is marked "to be verified by Houssem" in `configs/soils.yaml`. **Still open.** |
| 2026-11-28 | 1 | Sinkage = mean SCM node sinkage under the four wheel centres; chassis centre 0.05 m above the axles. | Not specified. |
| 2026-11-29 | 3 | White-noise convention: per-sample std = density × √rate. Accelerometer noise/bias on all three axes; accelerometer reads the mean acceleration over each 10 ms interval. Encoders have quantisation only. | Not specified; avoids aliasing of 1 kHz contact chatter. |
| 2026-11-29 | 4a | Field training runs start inside a patch (margin 0 instead of 1.5 m), chosen on dry runs in the diag split before the dataset was generated. | With the first setting only 10.7 % of field rows were on sand (check g needs ≥ 10 %); the change gives 12.9 % / 19.0 %. |
| 2026-11-29 | 4a | Boundary rule also cuts the current segment when the robot enters the 3 m zone and uses only tight radii (0.8 / 1 m). | Otherwise the robot could cross the 0.5 m limit of check (b). |
| 2026-11-29 | 4a, 4b, 5 | Code committed before the runs / training / tuning runs ("committed before ..." commits). | Required by the clean-tree rule (D2) so that runs and the frozen model carry a clean commit. |
| 2026-11-29 | 4b | Model input = flattened 0.3 s window of 9 per-sample inputs; label smoothing window 11 samples. | Window chosen by validation NLL as specified; 0.1 s centred needs an odd length. |
| 2026-11-29 | 5 | Standstill update in the EKF (zero speed and yaw rate when commands and encoders are zero), identical in L0 and L1. | Without it the gyro bias is never observable. |
| 2026-11-29 | 5 | Position process noise `q_pos`, set in a second tuning stage by a 95 % containment rule, same rule for both modes. | The position-RMSE objective cannot set a covariance. |
| 2026-11-29 | 5 | `chi_cal` calibrated against the TRUE yaw rate of the tuning runs. | Calibration step, tuning runs only. |
| 2026-11-29 | 6 | Held-out split of the energy-fit runs is stratified: one run per group plus two more from distinct groups (seeded). Drawbar load F is used as a model feature as a known run setting. Window soil = majority soil under the robot (true position, offline calibration only). | Not specified; a plain random draw of 6 could leave a soil without a held-out run. |
| 2026-11-29 | 4b, 6 (v3) | D15 edge rule: applied to training / validation labels and energy FIT windows only; a fit window with any edge row is dropped whole; evaluation data are not filtered. `verify_step4a.py` got `--train-dir` / `--figure` to produce the unpatched 4a output for D16. | D15 says "training labels"; evaluation should see all rows. No saved unpatched 4a output existed. |
| 2026-11-29 | 5 (D18) | `s_cal` formula (least squares of true forward speed on encoder forward speed, all rows); L0 effective track = `s_cal * chi_cal * track` so the calibrated yaw rate is unchanged; `q_pos` grid = 10 log-spaced values in [0.005, 0.5]. | D18 gives the model `v_side = s_cal * w_side * r` and the range, not these details. |
| 2026-11-29 | 5 (D19) | Odometry noise covariance: `diag(sigma_odo_v^2, sigma_odo_w^2)` (L1: plus the propagated slip variance); `sigma_odo_v` range = old `sigma_odo` range; heading RMSE over all rows against the true yaw. `verify_step5.py` prints heading RMSE and `sigma_odo_w` (report only). | D19 names the two parameters and the objective, not the covariance form. |
| 2026-11-29 | 7b | Cost map: windows with mean wheel speed < 0.05 m/s or (1 − mean lambda_hat) < 0.05 are skipped (`configs/cost_map.yaml`); `CostMap` takes the planner's cell centres, the wheel radius and the config as extra arguments; the planner divides the cost map by its minimum internally (a uniform map is then exactly the P0 problem). Unmapped patches are marked `mapped: false` in `configs/field.yaml`. Check (c) uses the cells crossed by the TRUE path (wet: cell centre inside the patch; firm: cell centre on true firm soil) of mission D, first seed; the wet reference is `energy_per_metre(wet, lambda_prior[wet], 0, F, v)`. Check (e) times cost-map assembly + A* + smoothing. `lambda_prior` is read from the existing key `median_lambda_hat` of `energy_v3.json` (file not rewritten). D0 of `E_progress` = TRUE distance to the goal at the start of the mission phase. | The specification leaves these open. |
| 2026-11-29 | 7c (D20, D21) | Footprint dilation = maximum over the cells whose centre lies within 0.30 m of the cell centre (grid 0.25 m: the cell and its 4 neighbours). The D21 diagnostic was committed with its own message "D21: lateral drift diagnostic (accepted simulator property)"; `SkidSteerSim(rigid_ground=True)` exists for that diagnostic only. | D20 gives the half-width, not the cell rule; no commit message was given for D21. |
| 2026-11-29 | 7c (field generator) | `make_field`: the start heading points at the goal; geometry and soil labels come from two separate random streams of the seed, so the "mixed", "sand" and "wet" fields of one seed have the same patches; a rejected draw re-draws the whole patch set; generator test seeds 900000-900999; the field is passed to `run_mission` as a dict (mission `None`) and stored in the run json as `field_def`. | Not specified. |
| 2026-11-29 | 7c (mission outcomes) | New outcome keys: `along_track_error_m` (positive = short of the goal), `cross_track_error_m` (positive = left of the start->goal line), `true_path_in_patches_m`, `true_slip_mean_in_patches` (`None` if the robot never entered a patch). `true_success_radius` changed from 0.5 m to 1.0 m (`configs/mission.yaml`), descriptive only. | D21b and the pre-registration ask for these outcomes; signs and the `None` convention are not specified. |
| 2026-11-29 | 7c (pilot) | Print-only fix before the pre-registration commit: the per-run table of `src/pilot.py` crashed on a run with `true_slip_mean_in_patches = None`; it now prints "-". Found when preparing the smoke test (seed 900000, split diag, used only for "the code runs"); no mission code and no number is affected. The first smoke launch failed before any mission started (started from stdin, which the spawned workers cannot import) and was repeated from a script file. Field generator, mission changes and pilot scripts were committed with the own message "Step 7c: field generator, mission outcomes, pilot scripts". | Confirmed by Houssem on 2026-11-29: bugs found by the smoke test are fixed, re-tested and recorded before the pre-registration commit. No commit message was given for this code. |
| 2026-11-29 | D22 / freeze | Own choices in the frozen analysis: (1) e_c uses the first logged 100 Hz row with p_c >= P_f, no interpolation; start and unit vector from the mission definition; energy counted from the first mission row. (2) SESOI = 2 % of the mean of the PRIMARY outcome e of A (the draft said E_progress, which was the primary outcome then). (3) Formulas of the per-field main effects: L_f = (B + D - A - C) / 2, P_f = (C + D - A - B) / 2; the per-field method is also used for I of the secondary outcomes. (4) Mixed model reported alongside: MixedLM REML, optimisers tried in the order lbfgs, bfgs, powell, nm; fallback OLS with field fixed effects, labelled. (5) "Mean Level 3 I" = unweighted mean of the 8 cell estimates; the slope CI is the t interval of WLS. (6) `src/analyze.py --pilot-test` executes the P1static and Level 3 code paths with stand-ins made from pilot runs (D runs relabelled; artificial cells of 2 fields), all labelled "PILOT - DISCARDED - CODE TEST"; `results/pilot_test/` is git-ignored. (7) `src/power_analysis.py`: scipy's noncentral t returns NaN for large noncentrality (it printed n_sup = 9 and power "nan"); the defining integral is now used in that case (agrees with scipy to 1e-9 where scipy works; n_sup = 3; n = 30 in both cases). (8) `src/run_experiment.py`, `configs/experiment.yaml` and `src/prereg_hashes.py` are part of the frozen commit, because the runner must be in the commit it checks; run ids `L2_<cond>_<seed>` and `L3_<soil>_<load>N_<cond>_<seed>`. | Not specified, or needed to make the plan executable. |
| 2026-11-30 | Results | Additions after the freeze, none of them changes a frozen file: (1) `src/explore_descriptive.py`, asked for by Houssem, prints descriptive tables under the heading "EXPLORATORY - NOT PRE-REGISTERED" (no test, no interval). Own choices in it: Level 3 is tabulated per (soil, load) cell as well as Level 2; metres in the unmapped patch = true path inside the rectangle of the unmapped patch, segment rule of `mission.py` (code check against the logged sand + wet metres: difference 0 in all 406 runs); "P1 planned exactly the P0 path" = paths equal at EVERY replan in the offline replay of `src/diag_plan_replay.py` from the logged inputs of the P1 run (for P1static the cost map gets no samples); the comparison of all logged columns with the P0 run of the same L is printed next to it. (2) `src/make_results_summary.py` writes `results/RESULTS_SUMMARY.md` from the files written by `analyze.py` (no number is typed by hand). (3) The commit "Results: pre-registered analysis" also contains these two scripts and this file, not only `results/`. | The request names the tables, not these details; the summary must be reproducible by code. |
| 2026-11-30 | Publication | Own choices in the commit "Repository documentation": `README.md`, `LICENSE`, `CITATION.cff`, `.mailmap` and `environment.yml` are at the repository root (`~/houssem_PHD_File`), not in `S1_chrono/`; the `prefix:` line of the conda export is removed (local path); copyright holder of the MIT licence = Houssem Ben Brahim; `CITATION.cff` cites the paper as an unpublished manuscript, year 2026, without affiliations or ORCID; D24 and two lines of Part E were written. (In that commit the header comment and the three `source` strings of `configs/soils.yaml` were reworded; reverted in the next commit, see D24.) | The request names the files, not these details. |
| 2026-11-30 | Paper figure (not committed as a result) | Illustration figure tried on field 500022 (median I_f among the 23 fields where P1 changed the path, fixed rule); paths overlapped (L0/L1 differ only along-track), figure dropped per the pre-stated stop rule. | Decided by Houssem; the script and the figure files were deleted, nothing else changed. |

## Part E — Known limitations carried forward

- Soil parameters: n, kc, kphi, c, phi verified by Houssem on 2026-11-30 (D24); the Janosi K of each soil (0.010-0.025 m) is an assumption, not from Table 2.3.
- The slip estimator is valid only on trained soils (D3).
- The unicycle model has a ~0.7 % of path kinematic floor (D7).
- L0's position covariance is not consistent on wet soil (95 % containment
  0.473 in the final step 5 run); its errors are systematic.
- L1's checks (a) and (d) pass with little margin in the final step 5 run
  (30 of 36 runs, limit 80 %; containment 0.831, limit 0.80).
- The 36 runs used for step 5 checks (a), (b), (d) have the old 0.5 s standstill.
- The first two commits (`20b5967`, `196cc7d`) carry a placeholder author e-mail; `.mailmap` maps it to the real address. History is not rewritten.
