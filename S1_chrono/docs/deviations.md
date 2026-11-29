# Deviations log — paper S1

A dated record of every change to the design or to a verification check after
it was first specified, and of every failed check that was accepted.
Each entry gives: **what** changed, **why**, **who decided**, and the **evidence**
(script output, commit). Nothing here changes a result after the fact; entries
are added when the decision is taken.

"Assistant" = the coding assistant (Claude). "Houssem" = Houssem Ben Brahim.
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

---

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

## Part E — Known limitations carried forward

- Soil parameters not yet verified against the book (Part D, first row).
- The slip estimator is valid only on trained soils (D3).
- The unicycle model has a ~0.7 % of path kinematic floor (D7).
- L0's position covariance is not consistent on wet soil (95 % containment
  0.473 in the final step 5 run); its errors are systematic.
- L1's checks (a) and (d) pass with little margin in the final step 5 run
  (30 of 36 runs, limit 80 %; containment 0.831, limit 0.80).
- The 36 runs used for step 5 checks (a), (b), (d) have the old 0.5 s standstill.
- The git author e-mail is a placeholder; the real address is still needed.
