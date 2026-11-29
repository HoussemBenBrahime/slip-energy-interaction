PROJECT_CONTEXT.md — read this fully before doing anything

You are the coding assistant for Houssem Ben Brahim, PhD student (ENET'Com Sfax, ESSE lab). This project produces the simulation results of one research paper (S1). The results will be published, so correctness and honesty matter more than speed.

1. The research question (what all the code is for)

Paper S1: "Do Slip-Aware Localisation and Energy-Aware Planning Interact on Deformable Soil? A Terramechanics Simulation Study."

A small 4-wheel skid-steer agricultural robot drives on deformable soil in Project Chrono (PyChrono + SCM soil). We test two components in a 2 × 2 design:

Factor	Level 0	Level 1
L – localisation (EKF)	L0: wheel odometry assumes no slip	L1: odometry corrected with estimated slip λ̂ and its variance
P – planner	P0: shortest path	P1: energy-aware path using predicted energy

Four conditions per soil: A = L0P0, B = L1P0, C = L0P1, D = L1P1. Main result = interaction I = D − C − B + A (also ln(DA / CB)) on measured energy per true metre. I < 0 means the two components help each other (synergy).

A slip estimator (small MLP) runs identically in all four conditions. It is a shared tool, not a contribution. Only L1 and P1 use its output λ̂.
Measured energy E = Σ over 4 motors ∫ max(0, τ·ω) dt + static power × time. This is the outcome.
Predicted energy (used only inside P1) is a separate simple model P̂ = P_static + (c0 + c1·λ̂ + c2·softness)·v, fitted on training runs only. Never use the measured energy inside the planner (circularity).
The field: firm soil with a soft patch + a soil map. The planner replans from the estimated pose, which is how localisation affects energy.
Experiment levels: Level 1 (fixed planner, vary L), Level 2 (2 × 2 per soil), Level 3 (soil sweep, |I| vs measured slip). About 390 runs in total, paired seeds.
Analysis: linear mixed-effects model, 95 % confidence intervals.
Design decision (after step 2): without load, turning slip barely depends on soil. Every experiment run therefore tows an implement modelled as a drawbar load (default 40 N, rearward along the heading). Level 3 varies soil x load. Slip is always averaged over >= 4 s.
Seeds (changed with D22, 2026-11-29): experiment runs use seeds 500000–699999 (Level 2: 500000+, Level 3: 600000–600007); training, tuning, fit and diag runs use 100000–420005; the pilot 700000+; code tests 900000+. No experiment seed is used in another split (checked by src/run_experiment.py). Runs with split 'training' or 'experiment' refuse to start if the git working tree is dirty.
Estimator scope (after step 4b): slip_mlp_v1 is valid only on trained soils (LOSO R2 < 0 on unseen soils, overconfident variance). Level 3 therefore varies soil x load within firm/sand/wet x 0–80 N. Estimator generalisation is reported as a limitation.
EKF design (after step 5 diagnosis): (i) every run starts with a 5 s standstill for gyro-bias initialisation, identical in all conditions; (ii) sigma_gyro is fixed to the sensor value (density * sqrt(rate)), not tuned, in both L0 and L1; (iii) the unicycle model has a measured floor of ~0.7 % of path length from unmodelled sideways velocity; this is accepted and reported as a limitation; (iv) q_bg (gyro-bias random walk) is fixed to the sensor value bias_walk_rads_sqrts from configs/sensors.yaml, in both L0 and L1, not tuned. Step-5 metrics are development checks; paper localisation results come from Level 1 experiment runs only.
P1 mechanism: P1 plans on a soil map with a per-soil energy cost per metre. Online, it updates the cost of the soil class at the ESTIMATED position using lambda_hat, and replans from the estimated pose. The energy model is fitted on sensor-measurable power (meas_tau * meas_w), never on the true outcome energy.
P1 cost (after step 6): lambda_hat does not improve power prediction (held-out MAPE 3.02 % vs 3.19 %); it matters through distance. P1's online cost observation is energy per TRUE metre = P_meas / (v_wheel * (1 - lambda_hat)), attributed to map cells at the ESTIMATED position. The prior soil map is imperfect (realistic farm maps); P1 discovers some soft areas online. Before Level 2, fields, missions and the analysis plan are pre-registered in docs/preregistration.md and not changed after.
Primary outcome (D22, frozen pre-registration): e = energy per metre of COMMON progress along the start->goal line (src/outcomes.py), not energy per true metre; I = D − C − B + A on e, confidence interval from the per-field contrasts. docs/preregistration.md is FROZEN: any later change is a logged deviation.
2. Non-negotiable rules
Never invent, hard-code or "adjust" a result. Every number in a table or figure must be produced by code from logged data.
Ground truth vs. sensors. The robot's estimator, EKF and planner may only use what a real robot measures (wheel speeds, motor torques, IMU with noise, commands). True pose / true velocity from the simulator is used only for logging and evaluation.
Training data and experiment data never mix. data/training_runs/ is only for fitting the MLP and the energy model; data/experiment_runs/ is only for Levels 1–3.
All four conditions share the same robot, soil, controller and code; a factor switches exactly one component.
Do only the step you are asked to do. Do not start the next step, do not refactor unrelated files. When finished, stop and report.
Every step ends with a verification script or command and its real printed output. If a check fails, say so — do not change the check to make it pass.
Parameters live in YAML files in configs/, not hard-coded in scripts.
After a step passes, commit with git: git add -A && git commit -m "Step N: ...".
If something in this file seems wrong or impossible, stop and ask instead of guessing.
3. Environment
Server: Ubuntu, Intel Xeon E5-2680 v4 (28 cores / 56 threads), 99 GB RAM, no GPU.
Conda env chrono: Python 3.12, PyChrono 10.0.0, numpy, scipy, pandas, pyarrow, matplotlib, statsmodels, pyyaml, tqdm, torch (CPU).
Always run simulations with export OMP_NUM_THREADS=1 (one core per run; batches run ~24 processes in parallel).
Simulator (after the SCM patch, deviations D12 and D13): the project runs in conda env chrono_patched2, NOT in env chrono. It holds PyChrono 10.0.0 built from source (tag 10.0.0, commit 9faf13dd, Release, SIMD off, Python + Vehicle modules only) with patches/scm_kshear_reset_v2.patch applied (sha256 fe2bd42aef5c9668c07686d6d808e547e0593f5dffd39d0a75ee8986217ef838); same Python packages as env chrono. Why: stock SCM never resets the Janosi shear displacement (kshear) of a soil node, so rear wheels rolling in the front wheels' ruts got shear strength without slip, which caused a speed/slip oscillation with a distance of 2 x wheelbase. Patch v2 restarts kshear when a DIFFERENT contactable (wheel) loads the node; nothing else in SCM is changed. Every run json records chrono_build ("patched-v2 10.0.0"), the patch file and its sha256; training and experiment runs refuse to start on another build (configs/run.yaml, simulator). Other envs are kept for reference only: chrono (conda package, unpatched), chrono_src (unmodified source build, baseline of the patch verification), chrono_patched (rejected patch v1). Data from the unpatched simulator are in data/archive_unpatched/ and are never used again. Known limitation: SCM has no compaction-dependent strength gain (D13).
4. Folder structure (project root = ~/houssem_PHD_File/S1_chrono)
S1_chrono/
├── PROJECT_CONTEXT.md     ← this file
├── src/                   ← all Python code
├── configs/               ← YAML: robot, soils, run settings
├── data/
│   ├── training_runs/
│   └── experiment_runs/
├── models/                ← frozen slip estimator + energy model
├── results/{tables,figures}/
├── logs/
└── paper/
5. PyChrono 10 notes (already tested — follow them)
Soil: veh.SCMTerrain(sys, False), then SetSoilParameters(Kphi, Kc, n, cohesion, friction_deg, janosi, elastic_K, damping_R), then Initialize(sizeX, sizeY, delta), and AddActiveDomain(chassis_body, center, dims) for speed. Call terrain.Synchronize(t) and terrain.Advance(dt) before sys.DoStepDynamics(dt) each step.
Use ChSystemSMC, SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET), Z up.
Wheels must have a collision shape or SCM ignores them: ChBodyEasyCylinder(chrono.ChAxis_Y, r, w, density, True, True, ChContactMaterialSMC()). The chassis has no collision shape.
Motors: ChLinkMotorRotationSpeed, Initialize(wheel, chassis, ChFramed(pos, rot)). The motor turns about the frame's Z axis, so use rot = chassis_rot * QuatFromAngleX(-pi/2) to put Z along the axle (+Y). Positive speed then drives the robot forward (+X). Speed set with a ChFunctionConst and .SetConstant(w). Read with GetMotorAngleDt() and GetMotorTorque().
PyYAML reads 1515.04e3 as a string. Convert soil values with float().
External loads: idx = body.AddAccumulator(), every step EmptyAccumulator(idx) then AccumulateForce(idx, force, point, True) (local frame).
Physics fact found in testing: on flat soil, driving straight with no load, SCM slip is ~0 (realistic for a light robot). Slip comes from drawbar load (implement), skid-steer turns, slopes and soft soil. The experiment paths must include these.
6. Soil parameters

From Wong, Theory of Ground Vehicles, 4th ed., 2008, Table 2.3. Keep the source string in the YAML; Houssem verifies values against the book. Conditions: firm (sandy loam, LLL), sand (dry sand, LLL), wet (clayey soil, Thailand).

7. Build steps (do them one at a time, only when asked)
Robot + SCM soil, straight driving, drawbar pull, true slip and measured energy.
Skid-steer turning + soft-patch field; slip depends on soil and turn.
Sensors with noise (encoders, IMU) + data logger (parquet).
Training runs → train the slip MLP (λ̂, σ² per side), leave-one-soil-out check, freeze.
EKF L0 and L1.
Fit the predicted-energy model for P1 on training runs.
Planners P0 / P1 + pure-pursuit controller (identical for all).
Batch runner (parallel, paired seeds, resumable).
Analysis script: tables, figures, mixed model, interaction I.