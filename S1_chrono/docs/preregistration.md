# Pre-registration — paper S1 (DRAFT, committed before any pilot run)

**Title:** Do Slip-Aware Localisation and Energy-Aware Planning Interact on
Deformable Soil? A Terramechanics Simulation Study.
**Author:** Houssem Ben Brahim (ENET'Com Sfax, ESSE lab).
**Status:** DRAFT. Written on 2026-11-29, committed before the pilot. Two
values are placeholders, each with the rule that will fill it (section 6):
`n` (Level 2) and the Level 3 top load. Nothing else is open, except the
points marked **TO CONFIRM (Houssem)**, which are specifications the
assistant had to add to make the plan unambiguous; they must be confirmed or
changed BEFORE the placeholders are filled and the document is frozen.

## 1. Research question and hypotheses

A 4-wheel skid-steer robot drives point-to-point missions on deformable soil
(PyChrono + SCM) while towing an implement (drawbar load). Two components
are switched in a 2 x 2 design: localisation L (L0 / L1) and planner P
(P0 / P1). Question: do slip-aware localisation and energy-aware planning
interact?

- **H1 (primary).** Interaction contrast `I = D - C - B + A` on the primary
  outcome `E_progress`, at 60 N on mixed fields (Level 2). Synergy if `I < 0`.
- **H2.** `|I|` grows with the measured slip (Level 3).
- **Secondary.** Main effect of P on `E_progress`; effect of L on the true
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

All outcomes use ground truth for evaluation only and are computed by
`src/mission.py` at the end of each run.

- **Primary:** `E_progress = E_mission / (D0 - true final goal error)` [J/m].
  `E_mission` = measured energy of the mission phase (sum over the 4 motors
  of the integral of max(0, tau * omega), plus static power x time), from the
  end of the 5 s standstill to the end of the run. `D0` = true distance to
  the goal at the start of the mission phase.
- **Secondary (continuous):**
  - true final goal error [m];
  - ALONG-TRACK error: its part along the unit vector start -> goal
    (positive = short of the goal);
  - CROSS-TRACK error: its part perpendicular to that line;
  - mission time [s];
  - metres driven in patches (true path, per soft soil).
- **Descriptive only:** success within 1.0 m (true final goal error < 1.0 m).
- **End of a run:** the estimated position is within 0.3 m of the goal
  (success), or the timeout (3 x straight distance / cruise speed), or the
  robot is about to leave the terrain. **Timeouts count as failures;
  `E_progress` is still computed** for them.
- **TO CONFIRM (Houssem):** (i) a run that leaves the terrain is treated like
  a timeout (failure, `E_progress` still computed); (ii) `E_progress` is
  undefined if `D0 - true final goal error <= 0`; such a run is reported and
  left out of the models (its field stays in); (iii) the along-track and
  cross-track errors are analysed as ABSOLUTE values (signed values are
  reported).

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
- The slip estimator is valid only on the trained soils (firm, sand, wet)
  and loads 0-80 N. The unicycle model has a kinematic floor of about 0.7 %
  of path. SCM has no compaction-dependent strength gain (D13). All soil
  parameters still have to be verified against Wong (2008), Table 2.3.

## 5. Designs

Fields come from `src/field_gen.py` (`make_field(seed, patch_soil_mode,
drawbar)`, settings `configs/fieldgen.yaml`): 40 x 20 m firm, 3 rectangular
soft patches, one of them (random) unmapped, prior map of the mapped patches
with every edge shifted by U[-0.75, 0.75] m, start (-17, y0), goal (17, y1).
Field seed = sensor seed.

- **Pilot:** 4 conditions x 6 mixed fields at 60 N, seeds 700000-700005,
  split `diag`. **DISCARDED from all results**; used only for the two rules
  of section 6. Feasibility runs for the Level 3 rule: wet fields at 80 N,
  conditions A and D, seeds 700100-700101, also discarded.
- **Level 2 (H1):** 4 conditions x `n` mixed fields at 60 N, seeds
  500000 ... 500000 + n - 1. P1static (L1) on the same fields.
- **Level 3 (H2):** 4 conditions x {sand, wet} fields x {20, 40, 60, TOP} N
  x 8 fields, seeds from 600000.
  **TO CONFIRM (Houssem):** every (soil, load) cell has its own 8 fields,
  seed = 600000 + 1000 * soil_index + 100 * load_index + k, soil_index
  0 = sand, 1 = wet, load_index 0-3 in increasing load, k = 0-7.
- **Note on seeds (TO CONFIRM, Houssem):** PROJECT_CONTEXT reserves seeds
  1-99999 for experiment runs and >= 100000 for training runs. The seeds
  above are >= 500000. They do not collide with any training, tuning, fit or
  diag seed used so far (100000-420005), and the split folder still
  separates the data; the rule in PROJECT_CONTEXT has to be updated to
  "experiment seeds 500000-699999".

## 6. Placeholders and their rules

- **Smallest effect size of interest:** SESOI = 2 % of the mean `E_progress`
  of condition A.
  **TO CONFIRM (Houssem):** the sample-size rule uses the pilot mean of A;
  the final decision (section 7) uses the Level 2 mean of A.
- **`n` (Level 2) = [PLACEHOLDER].** Rule: from the pilot SD of the per-field
  contrast `I_f = D - C - B + A` on `E_progress`,
  `n = max(30, n_sup, n_tost)`, capped at 80, where `n_sup` = n for 80 %
  power to detect SESOI at alpha 0.05 two-sided (one-sample t test on `I_f`)
  and `n_tost` = n for 80 % power of the TOST equivalence test with bounds
  +-SESOI (alpha 0.05 per side, true effect 0). Implemented in
  `src/power_analysis.py` (noncentral t).
- **Level 3 top load TOP = [PLACEHOLDER: 80 N or 70 N].** Rule: 80 N; if the
  80 N wet feasibility missions time out in more than 25 % of the runs, the
  top load becomes 70 N. Decided from the pilot only.

## 7. Analysis

- **H1.** Linear mixed model `E_progress ~ L * P + (1 | field)` on the
  Level 2 runs (L, P coded 0 / 1; the L:P coefficient is `I`), REML, 95 %
  confidence interval of `I`. Also on the log scale:
  `ln(E_progress) ~ L * P + (1 | field)`, interaction = `ln(D A / (C B))`.
  **Decision:** synergy if the upper 95 % limit of `I` is < 0; antagonism if
  the lower limit is > 0; equivalence (no interaction of relevant size) if
  the 90 % CI lies within +-SESOI; otherwise inconclusive.
- **Secondary.** P main effect and L main effect from the same model; the
  same model with |along-track error|, |cross-track error|, true final goal
  error and mission time as response; success within 1.0 m and metres in
  patches as descriptive tables per condition.
- **H2.** For each (soil, load) cell of Level 3: `I` and its standard error
  from the same mixed model fitted on the cell. x = mean measured true slip
  in patches of the cell (mean over the 4 conditions). Weighted least
  squares of `I` on x with weights 1 / SE^2; slope with 95 % CI.
  **TO CONFIRM (Houssem):** H2 is supported if the slope CI excludes 0 and
  its sign makes `|I|` grow with slip (same sign as the Level 2 estimate of
  `I`); the same regression with `|I|` as response is reported.
- No outlier removal. All runs of Levels 2 and 3 are reported, including
  failures.

## 8. Fixed parameters

Code: the git commit that adds this file ("Pre-registration draft (before
pilot)"). Simulator: PyChrono 10.0.0 built from source with
`patches/scm_kshear_reset_v2.patch` (conda env `chrono_patched2`). The cost
map parameters (`configs/cost_map.yaml`), the EKF parameters
(`configs/ekf.yaml`), the frozen slip estimator and the energy model are not
changed after freezing. sha256 of every frozen model, every config, the simulator patch and the
source files a mission runs through (computed by code from the files of
this commit):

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
| Configs | `configs/field.yaml` | `e3991e644762ffca99c4841e6bbb3d49bb4494bee8c65169fc9f839a363a1fd5` |
| Configs | `configs/fieldgen.yaml` | `c36d534bdaee7c331375d28c56b4b45582a212454763ab7a4da4e98d5e88901b` |
| Configs | `configs/mission.yaml` | `ca96dbf6bd8d3e4a5832a28b53f8b0eefed38390830cb04f9c014d880c8c734a` |
| Configs | `configs/robot.yaml` | `7c6b139263890a529af81fa4b8d000297caccabea88ad0be2e8ba2a7acd1b5ab` |
| Configs | `configs/run.yaml` | `19260ac444fd3e2f0f61c880350529241f604f1996307fcfa02f128cab6457c3` |
| Configs | `configs/sensors.yaml` | `579ea1745ad688969197b0a4808434eb2e18e1338e8d54e167db33a27098de16` |
| Configs | `configs/soils.yaml` | `fcd4b333265907d293a31c77fffa3a06a4e35248193ca11916594a303a95b6ca` |
| Configs | `configs/training.yaml` | `8d5fdbf9fb875cc099e7e9330abdf64983f4e090766e04d621f02a5c82db1168` |
| Configs | `configs/training_cl.yaml` | `02980a1473b505caec6265093237c3127686bac83524a2370a97cee96f5f16e4` |
| Simulator patch | `patches/scm_kshear_reset_v2.patch` | `fe2bd42aef5c9668c07686d6d808e547e0593f5dffd39d0a75ee8986217ef838` |
| Source code of a mission, the pilot and the sample-size rule | `src/sim_core.py` | `f3af2dddd1b8965cd4b5e3e16f3eb34851bff9877f960bc8649cc810eaa34ec2` |
| Source code of a mission, the pilot and the sample-size rule | `src/sensors.py` | `aa6d9274f68ba7fac6c2c8ea83007179eac6fa9d5793e3973d96b5f1058c8c49` |
| Source code of a mission, the pilot and the sample-size rule | `src/logger.py` | `0c81ac289e5c48239995a0a47725aab97ce2ef3dd6d95212d429157cb3d18a0d` |
| Source code of a mission, the pilot and the sample-size rule | `src/slip_estimator.py` | `324c6eb203ab5824f4dae76aba9304d3188c75b9efdd4200777e9833f10fb3ba` |
| Source code of a mission, the pilot and the sample-size rule | `src/ekf.py` | `6565a2a6b292d18df608efee0037ebac6c0ea32a143d8cf01bfa27293e397532` |
| Source code of a mission, the pilot and the sample-size rule | `src/energy_model.py` | `afac85234e4aad8e91e3902de4c67e78a8c29b91eb438535394acdd0beb3da76` |
| Source code of a mission, the pilot and the sample-size rule | `src/cost_map.py` | `2894b68ef4c0fd80b0ebe3aee3137ffeed4a9ebedb13d16c54663eec8fcbefab` |
| Source code of a mission, the pilot and the sample-size rule | `src/planner.py` | `801c1791957926bbf314e4ae54a294eef7643952ee10eb2bf63ba1a4a74c4123` |
| Source code of a mission, the pilot and the sample-size rule | `src/controller.py` | `ff34a184bc0112aaecdacddb1b2a59ff5b46a026907bbadeaa153b88230448a0` |
| Source code of a mission, the pilot and the sample-size rule | `src/mission.py` | `9ad2eefe81d9746dc5f53dacf828a4e8de787da8bb8b19fd16150f7ac5b03999` |
| Source code of a mission, the pilot and the sample-size rule | `src/field_gen.py` | `64a7b65d3f6d7d634ee53e594a90e600cf1dd92482a44268c9b042951a3ec806` |
| Source code of a mission, the pilot and the sample-size rule | `src/pilot.py` | `99730ddd3de7bb7ce79d6dcd678c6c35ec51dc74bd3f99d6ae23f8d46377c394` |
| Source code of a mission, the pilot and the sample-size rule | `src/power_analysis.py` | `dd4c341f13139f0437ae25189c7be8c6243501a051a0aa4f630942fbe5b9643f` |

## 9. Deviation policy

After freezing, any change to code, configs, models, designs, outcomes or
analysis is logged in `docs/deviations.md` with date, reason and who
decided, and is reported in the paper. There is no result-based acceptance:
pass criteria and decision rules are fixed here and are not relaxed after a
result is seen. The pilot and feasibility runs are never included in a
result.
