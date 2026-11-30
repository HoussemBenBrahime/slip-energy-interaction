# Do Slip-Aware Localisation and Energy-Aware Planning Interact on Deformable Soil?

Code, pre-registration and results of a terramechanics simulation study
(paper S1) by Houssem Ben Brahim, Moez Ghariani and Abdelhakim Haddad.

## Question

A small 4-wheel skid-steer robot tows an implement over deformable soil
(Project Chrono, SCM soil model). Two components are switched in a 2 x 2
design:

| Condition | Localisation | Planner |
|---|---|---|
| A | L0: EKF, wheel odometry assumes no slip | P0: shortest path |
| B | L1: EKF, odometry corrected with the estimated slip | P0 |
| C | L0 | P1: energy-aware path (prior soil map + online cost map) |
| D | L1 | P1 |

Do the two components interact? The interaction contrast is
`I = D - C - B + A` on the primary outcome `e`, the energy per metre of
common progress along the start-goal line; `I < 0` would mean synergy.
Hypotheses, outcomes, sample size and decision rules were pre-registered and
frozen before the experiment
([S1_chrono/docs/preregistration.md](S1_chrono/docs/preregistration.md)).

## Result

**H1: EQUIVALENCE** — no interaction of relevant size. On 30 mixed fields at
60 N drawbar load, `I` = -0.38 J/m, 95 % CI [-0.93, +0.16]. The 90 % CI
[-0.83, +0.07] lies within the smallest effect size of interest of
+-3.26 J/m (2 % of the mean `e` of condition A), which is the pre-registered
rule for equivalence.

**H2 (the interaction grows with slip): not supported.** Over 8 (soil, load)
cells the slope of `I` on the measured slip is -0.20 J/m per unit slip,
95 % CI [-1.52, +1.12].

All numbers, including main effects and secondary outcomes, are in
[S1_chrono/results/RESULTS_SUMMARY.md](S1_chrono/results/RESULTS_SUMMARY.md),
which is written by code from the analysis output. The experiment is 406
simulation runs, all made from the frozen commit (tag `prereg-frozen`).

## Where things are

| Path | Content |
|---|---|
| `S1_chrono/docs/preregistration.md` | The frozen pre-registration |
| `S1_chrono/docs/deviations.md` | Every design decision, changed check, accepted failure and deviation (D1-D24) |
| `S1_chrono/results/RESULTS_SUMMARY.md` | Results of the pre-registered analysis |
| `S1_chrono/results/tables/experiment/` | Analysis tables (per run, per field, models) and the separate exploratory tables |
| `S1_chrono/results/figures/` | Figures |
| `S1_chrono/src/` | All Python code |
| `S1_chrono/configs/` | All parameters (YAML) |
| `S1_chrono/models/` | Frozen slip estimator and energy model |
| `S1_chrono/patches/` | Patches to Project Chrono's SCM terrain |
| `S1_chrono/PROJECT_CONTEXT.md` | Working rules and background of the project |
| `environment.yml` | Conda environment (without PyChrono, see below) |

Tags: `prereg-frozen` is the commit of the frozen pre-registration and of
all experiment runs; `results-v1` is the commit of the pre-registered
analysis.

**Run data are not in git** because of their size (`S1_chrono/data/`, one
parquet time series and one json per run, and `S1_chrono/logs/`). They will
be archived separately. Every run json records the git commit, the config
hash and the simulator build it was made with.

## Environment

Linux, conda. The project runs in the conda environment `chrono_patched2`:
Python 3.12 with numpy, scipy, pandas, pyarrow, matplotlib, statsmodels,
pyyaml and CPU-only PyTorch.

```bash
conda env create -f environment.yml
```

`environment.yml` is the export of that environment without build strings.
PyTorch was installed with pip from the PyTorch CPU wheel index; if
`torch==...+cpu` is not found, add
`--extra-index-url https://download.pytorch.org/whl/cpu`. PyChrono is not in
the file: it is built from source with a patch.

## Building the patched PyChrono

The simulator is Project Chrono tag `10.0.0` (commit `9faf13dd`) with
`S1_chrono/patches/scm_kshear_reset_v2.patch` applied. Stock SCM never
resets the shear displacement of a soil node, so a rear wheel rolling in the
rut of a front wheel gets shear strength without slip; the patch restarts
the shear displacement when a different wheel loads the node and changes
nothing else (deviations D12 and D13).

```bash
conda activate chrono_patched2
git clone --branch 10.0.0 --depth 1 https://github.com/projectchrono/chrono.git
cd chrono
git apply /path/to/repo/S1_chrono/patches/scm_kshear_reset_v2.patch

cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
  -DCH_ENABLE_MODULE_PYTHON=ON -DCH_ENABLE_MODULE_VEHICLE=ON \
  -DCH_ENABLE_MODULE_IRRLICHT=OFF -DCH_ENABLE_MODULE_VSG=OFF -DCH_ENABLE_MODULE_POSTPROCESS=OFF \
  -DCH_ENABLE_MODULE_MULTICORE=OFF -DCH_ENABLE_MODULE_SENSOR=OFF -DCH_ENABLE_MODULE_FSI=OFF \
  -DCH_ENABLE_MODULE_PARSERS=OFF -DCH_ENABLE_MODULE_MODAL=OFF -DCH_ENABLE_MODULE_PARDISO_MKL=OFF \
  -DCH_ENABLE_MODULE_MUMPS=OFF -DCH_ENABLE_MODULE_CASCADE=OFF -DCH_ENABLE_MODULE_MATLAB=OFF \
  -DCH_ENABLE_MODULE_DEM=OFF -DCH_ENABLE_MODULE_FMI=OFF -DCH_ENABLE_MODULE_ROS=OFF \
  -DCH_ENABLE_MODULE_SYNCHRONO=OFF -DCH_ENABLE_MODULE_CSHARP=OFF -DCH_ENABLE_MODULE_PERIDYNAMICS=OFF \
  -DBUILD_DEMOS=OFF -DBUILD_BENCHMARKING=OFF -DBUILD_TESTING=OFF -DCH_USE_SIMD=OFF \
  -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python"
# run the same cmake command a second time: Chrono enables Eigen's OpenMP
# only on the second configure (deviations D13)
ninja -C build
ninja -C build install
```

These are the flags of the project build (Release, SIMD off, Python and
Vehicle modules only; compiler, CMake, Ninja, SWIG and Eigen come from the
conda environment). Two more steps make the build usable by the code:

```bash
# 1. let Python find the installed module
echo "$CONDA_PREFIX/share/chrono/python" > "$CONDA_PREFIX/lib/python3.12/site-packages/chrono_patched.pth"

# 2. build marker: training and experiment runs refuse to start without it
cat > "$CONDA_PREFIX/share/chrono/S1_BUILD_INFO.json" <<'EOF'
{"chrono_build": "patched-v2 10.0.0", "patch_sha256": "fe2bd42aef5c9668c07686d6d808e547e0593f5dffd39d0a75ee8986217ef838", "patch_file": "scm_kshear_reset_v2.patch", "chrono_commit": "9faf13dd8f1128dd75ed233a9627027b0422c3f7", "pychrono_version": "10.0.0 (source build, tag 10.0.0, patch v2)"}
EOF

python S1_chrono/src/check_install.py
```

## Rerunning

Always from `S1_chrono/`, one core per run:

```bash
cd S1_chrono
export OMP_NUM_THREADS=1
```

Batches use 24 parallel processes (`configs/experiment.yaml`, `workers`).
Runs of the splits `training` and `experiment` refuse to start if the git
tree is dirty or the simulator is not the patched build.

**The analysis only** (needs the archived run data in
`data/experiment_runs/`):

```bash
python src/analyze.py                # pre-registered analysis -> results/tables/experiment, results/figures
python src/explore_descriptive.py    # exploratory descriptive tables, not pre-registered
python src/make_results_summary.py   # results/RESULTS_SUMMARY.md
```

**The experiment** (406 runs, about 70 minutes on 24 cores). The runner
refuses to start unless HEAD is the frozen commit, the tree is clean and the
hashes of the frozen files match:

```bash
git checkout prereg-frozen
python src/run_experiment.py           # resumable; ends with the verification
python src/run_experiment.py --verify  # verification only
```

**The whole pipeline**, in the order it was built. Each generator needs a
clean tree; each step has a `verify_step*.py` script that prints its checks.
The frozen models in `models/` are the result of these steps, so they need
not be repeated to rerun the experiment.

```bash
python src/gen_training.py            # training runs (open loop)
python src/gen_training_cl.py         # training runs (closed-loop style)
python src/train_slip.py              # slip estimator -> models/slip_mlp_v3.*
python src/tune_ekf.py --generate     # EKF tuning runs
python src/tune_ekf.py                # EKF L0 / L1 -> configs/ekf.yaml
python src/energy_model.py --generate # energy-fit runs
python src/energy_model.py            # energy model for P1 -> models/energy_v3.json
python src/pilot.py                   # pilot (discarded from all results)
python src/power_analysis.py          # sample-size rule on the pilot
python src/run_experiment.py          # the experiment (from the frozen commit)
python src/analyze.py                 # the pre-registered analysis
```

`python src/prereg_hashes.py --check` compares the frozen files (models,
configs, simulator patch, source code) with the hash table of the
pre-registration; on `main` all 38 match.

## Soil parameters

Soil values are in `S1_chrono/configs/soils.yaml`, a frozen file that is
kept byte-identical to the pre-registration and therefore still carries the
remark "TO BE VERIFIED". Verification note (deviations D24): n, kc, kphi, c, phi checked against Wong (2008) Table 2.3 as reproduced in NASA TM-20250006958, Table 1 (all identical);
the 38 % moisture clayey-soil row is the intended one (the 55 % row is stiffer, kphi 1262.53);
janosi K (0.010-0.025 m) is an assumption, not from Table 2.3.

## Known limitations

Listed in `S1_chrono/docs/deviations.md`, Part E, and in section 4 of the
pre-registration. In short: simulation only; the slip estimator is valid
only on the three trained soils and loads of 0-80 N; SCM has no
compaction-dependent strength gain; the Janosi shear modulus of each soil is
an assumption.

## AI assistance

Code, tests and documentation were written with an AI coding assistant
(Anthropic Claude) under the direction of the authors, who designed the
study, decided every deviation and checked all results. Commits made with
the assistant carry its co-author line in the history.

## Licence and citation

Our code is under the MIT licence ([LICENSE](LICENSE)). The files in
`S1_chrono/patches/` modify Project Chrono, which is BSD-3-Clause; its
notice is kept in `LICENSE`. To cite, see [CITATION.cff](CITATION.cff).
