# Pre-registration — paper S1 (FROZEN)

**Title:** Do Slip-Aware Localisation and Energy-Aware Planning Interact on
Deformable Soil? A Terramechanics Simulation Study.
**Author:** Houssem Ben Brahim (ENET'Com Sfax, ESSE lab).
**Status:** FROZEN on 2026-11-29 by the commit "Pre-registration FROZEN",
before any experiment run. History: the draft was committed before the pilot
("Pre-registration draft (before pilot)"). After the pilot and before any
experiment run, Houssem changed the primary outcome and the analysis of `I`
for validity reasons (D22 in `docs/deviations.md`, summarised in section 10),
answered the open points of the draft, and the two placeholders were filled
by their written rules (section 6). The pilot runs are discarded.

## 1. Research question and hypotheses

A 4-wheel skid-steer robot drives point-to-point missions on deformable soil
(PyChrono + SCM) while towing an implement (drawbar load). Two components
are switched in a 2 x 2 design: localisation L (L0 / L1) and planner P
(P0 / P1). Question: do slip-aware localisation and energy-aware planning
interact?

- **H1 (primary).** Interaction contrast `I = D - C - B + A` on the primary
  outcome `e` (section 3), at 60 N on mixed fields (Level 2). Synergy if
  `I < 0`.
- **H2.** `|I|` grows with the measured slip (Level 3).
- **Secondary.** Main effect of P on `e`; effect of L on the true
  final error (pre-specified outcome for the L effect: along-track error,
  section 3).

## 2. Conditions

| Condition | Localisation | Planner |
|---|---|---|
| A | L0: EKF, wheel odometry assumes no slip (one calibrated wheel-radius scale `s_cal`, D18) | P0: shortest path |
| B | L1: EKF, odometry corrected with the estimated slip and its variance | P0 |
| C | L0 | P1: energy-aware path on the prior soil map + online cost map (footprint dilation, D20) |
| D | L1 | P1 |

Reference, not part of the hypotheses: **P1static** = (L1, P1 without online
updates); run on the Level 2 fields and reported descriptively.

Everything else is identical in all conditions: robot, soil, sensors, the
frozen slip estimator (runs in all conditions), controller, replanning
period, standstill, code. **Paired seeds:** the conditions of a field share
the field AND the sensor-noise seed (sensor seed = field seed), so they get
the same sensor noise sample at the same tick.

## 3. Outcomes

All outcomes use ground truth for evaluation only. The primary outcome is
computed by `src/outcomes.py` from the logged runs, the others by
`src/mission.py` at the end of each run.

- **Primary (D22): `e`, energy per metre of COMMON progress.** Per field `f`
  and condition `c` in A-D:
  - progress `p_c(t)` = projection of (TRUE position - start) onto the unit
    vector start -> goal of the mission definition, mission phase only;
  - `P_f` = min over the 4 conditions A-D of `max_t p_c(t)`;
  - `t_c` = first logged time (100 Hz, no interpolation) with
    `p_c(t) >= P_f`;
  - `e_c` = (mission-phase energy `E_motor + E_static` at `t_c`) / `P_f`
    [J/m]. Energy = sum over the 4 motors of the integral of
    max(0, tau * omega), plus static power x time, counted from the first
    row of the mission phase (end of the 5 s standstill).
  - If `P_f <= 0` the field is excluded from the models and reported.
  All four conditions of a field are thus compared over the same stretch of
  progress along the start -> goal line.
- **Secondary (continuous):**
  - `E_progress = E_mission / (D0 - true final goal error)` [J/m], `D0` =
    true distance to the goal at the start of the mission phase (primary
    outcome of the draft; undefined if `D0 - error <= 0`, such a field is
    left out of this outcome and reported);
  - true final goal error [m];
  - ALONG-TRACK error: its part along the unit vector start -> goal
    (positive = short of the goal);
  - CROSS-TRACK error: its part perpendicular to that line.
    Along- and cross-track errors are analysed as ABSOLUTE values; the
    signed means are also reported;
  - mission time [s];
  - metres driven in patches (true path, per soft soil), descriptive.
- **Descriptive only:** success within 1.0 m (true final goal error < 1.0 m).
- **End of a run:** the estimated position is within 0.3 m of the goal
  (status `success`), or the timeout (3 x straight distance / cruise speed),
  or the robot is about to leave the simulated terrain (`left_field`). **Timeouts and
  leaving the terrain count as failures**; all outcomes are still computed
  for them. Status `success` means that the ESTIMATED position reached the
  goal; it says nothing about the true position.

## 4. Known properties of the simulation (accepted before the pilot)

- **D21a, physical left yaw.** Open loop on uniform firm soil the robot yaws
  to its own left: 0.23-0.25 m lateral drift per 30 m at 60 N, 0.02-0.06 m at
  0 N; body-fixed; left wheel torque about 2 % above the right. Also present
  on rigid ground without SCM (1.10 m per 30 m) and on the unpatched build
  (0.33 m per 30 m), so it comes from the multibody / contact setup, not from
  SCM or its patch. Identical in all conditions, corrected in closed loop by
  gyro feedback, favours no condition. Not fixed.
- **D21b, heading error.** The gyro bias random walk of the sensor model
  gives a heading error of 3-6 deg over a mission (seed-dependent sign). The
  gyro model is not changed.
- **L0 and L1 differ only in forward distance.** Since D19 both modes take
  their heading from the gyro (tuned encoder yaw-rate noise 0.72 and
  0.69 rad/s). This is why the final error is split into along-track
  (distance) and cross-track parts, and why along-track error is the
  pre-specified outcome for the L effect.
- **Overshoot of L0 at low loads; extended terrain (D22).** At low loads
  L0's calibrated radius underestimates distance and overshoots the goal;
  final errors are measured on the extended terrain, uncensored. The
  simulated terrain is the 40 x 20 m field plus a firm headland of 10 m
  beyond each end in x and 5 m on each side in y (60 x 30 m). Field,
  patches, start, goal, prior map and the planner's area (1.5 m edge margin
  of the 40 x 20 m field) are unchanged and identical in all conditions.
  `left_field` means leaving this extended terrain and stays a failure.
  Pre-freeze smoke run (seed 900001, A, sand, 20 N, split diag): without the
  headland the run ended at the terrain edge (`left_field`, 2.6 m past the
  goal); with it, status `success`, true final goal error 4.22 m. The pilot
  was run without the headland; no pilot run left the field.
- The slip estimator is valid only on the trained soils (firm, sand, wet)
  and loads 0-80 N. The unicycle model has a kinematic floor of about 0.7 %
  of path. SCM has no compaction-dependent strength gain (D13). All soil
  parameters still have to be verified against Wong (2008), Table 2.3.

## 5. Designs

Fields come from `src/field_gen.py` (`make_field(seed, patch_soil_mode,
drawbar)`, settings `configs/fieldgen.yaml`): 40 x 20 m firm, 3 rectangular
soft patches, one of them (random) unmapped, a firm headland around the field
(section 4), prior map of the mapped patches
with every edge shifted by U[-0.75, 0.75] m, start (-17, y0), goal (17, y1).
Field seed = sensor seed.

- **Pilot:** 4 conditions x 6 mixed fields at 60 N, seeds 700000-700005,
  split `diag`. **DISCARDED from all results**; used only for the two rules
  of section 6. Feasibility runs for the Level 3 rule: wet fields at 80 N,
  conditions A and D, seeds 700100-700101, also discarded.
- **Level 2 (H1):** 4 conditions x `n` = 30 mixed fields at 60 N, seeds
  500000 ... 500029. P1static (L1) on the same fields. 150 runs.
- **Level 3 (H2):** 4 conditions x {sand, wet} fields x {20, 40, 60, 80} N
  x 8 fields. The SAME 8 field geometries (seeds 600000-600007) are used in
  every (soil, load) cell: `make_field` gives the same patches for the modes
  "sand" and "wet" of a seed, only the soil of the patches differs. The
  sensor seed is the field seed, so the sensor noise is also shared across
  cells. 256 runs.
- **Seeds.** Experiment seeds are 500000-699999 (PROJECT_CONTEXT updated);
  pilot 700000+, generator and code tests 900000+, training / tuning / fit /
  diag runs 100000-420005. `src/run_experiment.py` prints the check that no
  experiment seed is used in another split.
- The design is the file `configs/experiment.yaml`; the runs are made by
  `src/run_experiment.py` (split `experiment`, 24 parallel runs), which
  refuses to start unless HEAD is the frozen commit, the tree is clean and
  the hash table of section 8 matches the files.

## 6. Sample size and top load (placeholders of the draft, filled by rule)

- **Smallest effect size of interest:** SESOI = 2 % of the mean `e` of
  condition A. The sample-size rule uses the pilot mean of A; the decision
  (section 7) uses the Level 2 mean of A.
- **`n` (Level 2) = 30.** Rule (unchanged from the draft): from the pilot SD
  of the per-field contrast `I_f = D - C - B + A` on the primary outcome,
  `n = max(30, n_sup, n_tost)`, capped at 80, where `n_sup` = n for 80 %
  power to detect SESOI at alpha 0.05 two-sided (one-sample t test on `I_f`)
  and `n_tost` = n for 80 % power of the TOST equivalence test with bounds
  +-SESOI (alpha 0.05 per side, true effect 0); `src/power_analysis.py`.
  Computed on the 6 pilot fields with the primary outcome `e`
  (`logs/v3/power_analysis_d22.txt`): SD of `I_f` 0.630 J/m, pilot mean `e`
  of A 167.729 J/m, SESOI 3.355 J/m, `n_sup` = 3, `n_tost` = 3, so the floor
  of 30 decides.
- **Level 3 top load = 80 N.** Rule: 80 N; if the 80 N wet feasibility
  missions time out in more than 25 % of the runs, the top load becomes
  70 N. Pilot: 0 of 4 runs timed out.

## 7. Analysis

Implemented in `src/analyze.py`, written and tested on the pilot runs only
(outputs labelled "PILOT - DISCARDED - CODE TEST") before the experiment.

- **H1 (decision analysis, D22).** Per complete field
  `I_f = e_D - e_C - e_B + e_A`. `I` = mean of `I_f`, SE = SD(`I_f`) /
  sqrt(n), 95 % and 90 % confidence intervals with the t distribution
  (n - 1 df). This is the error term of the sample-size rule. Also on the
  log scale: the same with `ln(e)`, interaction = `ln(D A / (C B))`.
  **Decision:** synergy if the upper 95 % limit of `I` is < 0; antagonism if
  the lower limit is > 0; equivalence (no interaction of relevant size) if
  the 90 % CI lies within +-SESOI; otherwise inconclusive.
- **Reported alongside, not used for a decision:** the linear mixed model
  `e ~ L * P + (1 | field)` of the draft (statsmodels MixedLM, REML, L and P
  coded 0 / 1, Wald intervals with normal quantiles). In a complete design
  its estimate of `I` equals the mean of `I_f`; its SE differs because a
  random intercept leaves the field-to-field variation of the L and P
  effects in the residual. If MixedLM cannot be fitted, ordinary least
  squares with a fixed effect per field is reported instead and labelled.
- **Secondary.** Main effects by the same per-field method:
  `L_f = (B + D - A - C) / 2`, `P_f = (C + D - A - B) / 2`. The same analysis
  (I, L, P; mixed model alongside) with `E_progress`, |along-track error|,
  |cross-track error|, true final goal error and mission time as response.
  Per condition, descriptive: signed along / cross means, success within
  1.0 m, metres in patches, run statuses. P1static: descriptive only; its
  `e` uses the `P_f` of A-D and exists only where it reached `P_f`.
- **H2.** For each (soil, load) cell of Level 3: `I_cell` and its SE from
  the per-field contrasts of the cell (8 fields; field is the random unit).
  x = mean measured true slip in patches of the cell (mean over the runs of
  the 4 conditions that entered a patch). Weighted least squares of the
  SIGNED `I_cell` on x, weights 1 / SE^2; slope with 95 % CI (t). **H2 is
  supported if the slope's 95 % CI excludes 0 AND its sign equals the sign
  of the mean Level 3 `I`** (unweighted mean of the 8 cell estimates).
- A field with a missing run or with `P_f <= 0` is excluded from the models
  and listed. No outlier removal. All runs of Levels 2 and 3 are reported,
  including failures.

## 8. Fixed parameters

Code: the git commit "Pre-registration FROZEN". Simulator: PyChrono 10.0.0 built from source with
`patches/scm_kshear_reset_v2.patch` (conda env `chrono_patched2`). The cost
map parameters (`configs/cost_map.yaml`), the EKF parameters
(`configs/ekf.yaml`), the frozen slip estimator and the energy model are not
changed after freezing. sha256 of every frozen model, every config, the simulator patch and the
source files of a mission, the pilot, the sample-size rule, the experiment
runner and the analysis (`python src/prereg_hashes.py`; `--check` compares
this table with the files):

| Group | File | sha256 |
|---|---|---|
| Frozen models | `models/slip_mlp_v3.pt` | `a1d0cd3f6d4a8ddce27de494b201ecfbfb855025ef68265ac39a54a866787d8e` |
| Frozen models | `models/slip_mlp_v3.json` | `074343c00d8cbbec01e6af2ab52c40296ef31682d61b23478770a63aa4c53e0e` |
| Frozen models | `models/slip_v3_aux.pt` | `bb2497e60f721ac2bf4c887b409fd46a37192a68e914af2949fc114f18872a89` |
| Frozen models | `models/split_v3.json` | `eec5ed020b3120e5d976c07afa713c72a9a4cecb1b2c31acc104e544da7e1229` |
| Frozen models | `models/energy_v3.json` | `9d985a52fd0c2e52382baa5a697dd8ef97693a521d1f55fa039bb913844af2c2` |
| Configs | `configs/cost_map.yaml` | `997d9613bf8bb136c6b9fe9bdaa9bbc7adbfb27568af45f9dd24304b025aedec` |
| Configs | `configs/ekf.yaml` | `368947ab1aead03cef86d727c307adc14ff464dd1395bf54a4be63cd8725ea81` |
| Configs | `configs/ekf_tuning.yaml` | `30dd17d73002a2c2893fc126e079342a492bf62c8a6087f832c816afc2c60566` |
| Configs | `configs/energy.yaml` | `648c866a817966d746e20d1eccd022d9311e635cc68bf25660f88abe1b1a47e2` |
| Configs | `configs/estimator.yaml` | `4cef5851b21aad0c337315b64f4d2a8ec8be811a26c76c2a2f0f3f0cbee44490` |
| Configs | `configs/experiment.yaml` | `6f160def817c0efb6c8267d47a4a1d569d1d2de3eff2368f5672e67808c1f125` |
| Configs | `configs/field.yaml` | `e3991e644762ffca99c4841e6bbb3d49bb4494bee8c65169fc9f839a363a1fd5` |
| Configs | `configs/fieldgen.yaml` | `70b4fceba3ffcf012aefeb1e6cc1ae185f0021c6e681230cf19f4327fe06bfe2` |
| Configs | `configs/mission.yaml` | `ca96dbf6bd8d3e4a5832a28b53f8b0eefed38390830cb04f9c014d880c8c734a` |
| Configs | `configs/robot.yaml` | `7c6b139263890a529af81fa4b8d000297caccabea88ad0be2e8ba2a7acd1b5ab` |
| Configs | `configs/run.yaml` | `19260ac444fd3e2f0f61c880350529241f604f1996307fcfa02f128cab6457c3` |
| Configs | `configs/sensors.yaml` | `579ea1745ad688969197b0a4808434eb2e18e1338e8d54e167db33a27098de16` |
| Configs | `configs/soils.yaml` | `fcd4b333265907d293a31c77fffa3a06a4e35248193ca11916594a303a95b6ca` |
| Configs | `configs/training.yaml` | `8d5fdbf9fb875cc099e7e9330abdf64983f4e090766e04d621f02a5c82db1168` |
| Configs | `configs/training_cl.yaml` | `02980a1473b505caec6265093237c3127686bac83524a2370a97cee96f5f16e4` |
| Simulator patch | `patches/scm_kshear_reset_v2.patch` | `fe2bd42aef5c9668c07686d6d808e547e0593f5dffd39d0a75ee8986217ef838` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/sim_core.py` | `9e03a9b6032e3fda03439c62b2d2f41693b69d11ef509cac90889287a0b169c5` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/sensors.py` | `aa6d9274f68ba7fac6c2c8ea83007179eac6fa9d5793e3973d96b5f1058c8c49` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/logger.py` | `0c81ac289e5c48239995a0a47725aab97ce2ef3dd6d95212d429157cb3d18a0d` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/slip_estimator.py` | `324c6eb203ab5824f4dae76aba9304d3188c75b9efdd4200777e9833f10fb3ba` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/ekf.py` | `6565a2a6b292d18df608efee0037ebac6c0ea32a143d8cf01bfa27293e397532` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/energy_model.py` | `afac85234e4aad8e91e3902de4c67e78a8c29b91eb438535394acdd0beb3da76` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/cost_map.py` | `2894b68ef4c0fd80b0ebe3aee3137ffeed4a9ebedb13d16c54663eec8fcbefab` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/planner.py` | `801c1791957926bbf314e4ae54a294eef7643952ee10eb2bf63ba1a4a74c4123` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/controller.py` | `ff34a184bc0112aaecdacddb1b2a59ff5b46a026907bbadeaa153b88230448a0` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/mission.py` | `6f42e1dc4beca1b930192836e6632a74e5f123d69f32cd5318691a73f8618b03` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/field_gen.py` | `e54b4d138437072ac516d1815bc5963105b5c3167d2afa35b27579de801ea223` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/pilot.py` | `99730ddd3de7bb7ce79d6dcd678c6c35ec51dc74bd3f99d6ae23f8d46377c394` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/power_analysis.py` | `2c2ef734988b6780191308e7eac1d2dc41d8340e354a390e41c5e93775a6ab7b` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/outcomes.py` | `8ee7de318f8f9fa3e7b7bbdb9decfd0b1af8484c3d29f03bb384b44316b2c1df` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/analyze.py` | `c3bf911e857baa98dfb9d929cfdd5f624721149875eac6883ab3e9382f58a9c7` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/run_experiment.py` | `552bdcbd2f39d4e73effd1d2f399cc86eeb9cf4e774825b5dd6b949fb00e9f24` |
| Source code (mission, pilot, sample size, experiment, analysis) | `src/prereg_hashes.py` | `197b773e0706cae2031f6336e42641ba550e94a728d7835568fa32a40f537c1e` |

## 9. Deviation policy

After freezing, any change to code, configs, models, designs, outcomes or
analysis is logged in `docs/deviations.md` with date, reason and who
decided, and is reported in the paper. There is no result-based acceptance:
pass criteria and decision rules are fixed here and are not relaxed after a
result is seen. The pilot and feasibility runs are never included in a
result.

## 10. Changes between the draft and the frozen version

All made after the pilot (discarded) and before any experiment run; details
in `docs/deviations.md`, D22.

- Primary outcome `E_progress` -> `e` (energy per metre of common progress).
  Reason: validity. Conditions with L0 stop 2-7 m short of the goal while
  believing they arrived, so `E_progress` compared conditions over different
  stretches of the field. `E_progress` is kept as a secondary outcome.
- Confidence interval of `I`: from the per-field contrasts (t) instead of
  the random-intercept mixed model. Reason: consistency with the sample-size
  rule, which is based on the SD of `I_f`; the random-intercept model has a
  different, larger error term. The mixed model is reported alongside.
- Level 3 uses the same 8 field geometries in every cell; H2 criterion as in
  section 7; leaving the terrain counts as a timeout; absolute along / cross
  errors with signed means reported; experiment seeds 500000-699999.
- Firm headland around the field (section 4): removes the cut-off of the
  final error when L0 overshoots the goal at low loads. Decided before the
  freeze from a code smoke run, not from a result.
- `n` = 30 and top load 80 N filled by the rules of section 6.
