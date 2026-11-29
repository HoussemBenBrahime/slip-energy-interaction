"""logger.py - run logger: one parquet (data) + one json (metadata) per run.

    log = RunLogger(run_id, split, meta)     # split: training | experiment | diag
    ...
    log.log(sim, meas)                       # once per sensor tick (100 Hz)
    ...
    log.close(finished=True)

Training and experiment data never mix (PROJECT_CONTEXT rule 3): the split
decides the folder, and an existing run_id is never overwritten.

Columns of the parquet
----------------------
t
true_*   ground truth, for evaluation only: x, y, yaw, vx, vy, wz,
         w_<wheel> (true motor speeds), slip_left, slip_right, sinkage, soil
meas_*, cmd_*   exactly the dict returned by Sensors.read()
E_motor, E_static   measured energy integrals [J]
drawbar_N           drawbar load currently applied [N]
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pychrono as chrono

from sim_core import ROOT, CONFIG_DIR, WHEEL_NAMES, load_run_config

SPLIT_DIRS = {
    "training": ROOT / "data" / "training_runs",
    "experiment": ROOT / "data" / "experiment_runs",
    "diag": ROOT / "data" / "diag",
}

# Keys every run must describe in `meta` (soil or field: at least one).
REQUIRED_META = ("seed", "speed", "drawbar_N")

# Below this wheel speed [rad/s] the true slip is undefined (logged as NaN).
SLIP_MIN_W = 0.1


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _pychrono_version() -> str:
    """PyChrono version. The conda package has no pip metadata and no
    __version__, so fall back to the conda-meta record of the environment."""
    if BUILD_MARKER.exists():                 # PyChrono built from source (see chrono_build_info)
        return json.loads(BUILD_MARKER.read_text()).get("pychrono_version", "unknown")
    try:
        from importlib.metadata import version
        return version("pychrono")
    except Exception:
        pass
    for p in sorted((Path(sys.prefix) / "conda-meta").glob("pychrono-*.json")):
        try:
            rec = json.loads(p.read_text())
            return f"{rec['version']} ({rec['build']})"
        except Exception:
            continue
    return str(getattr(chrono, "__version__", "unknown"))


PATCH_FILE = ROOT / "patches" / "scm_kshear_reset_v2.patch"   # patch of the project build
BUILD_MARKER = Path(sys.prefix) / "share" / "chrono" / "S1_BUILD_INFO.json"


def chrono_build_info() -> dict:
    """Which Chrono build is running.

    A PyChrono built from source with patches/scm_kshear_reset.patch carries a
    marker file <env>/share/chrono/S1_BUILD_INFO.json written at install time
    (build name, sha256 of the applied patch, Chrono commit). Without the
    marker the build is the unpatched conda package.
    Returns chrono_build ("conda 10.0.0", "source 10.0.0", "patched 10.0.0",
    "patched-v2 10.0.0"), chrono_patch_sha256 (patch compiled into the build,
    None if unpatched), chrono_patch_file (its file name in patches/) and
    patch_file_sha256 (sha256 of that file in this repository)."""
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    if BUILD_MARKER.exists():
        m = json.loads(BUILD_MARKER.read_text())
        # the marker names the patch file it was built with (None: source build without patch)
        name = m.get("patch_file", PATCH_FILE.name)
        return {"chrono_build": m["chrono_build"], "chrono_patch_sha256": m["patch_sha256"],
                "chrono_commit": m.get("chrono_commit"), "chrono_patch_file": name,
                "patch_file_sha256": sha(PATCH_FILE.parent / name) if name else None}
    repo_sha = sha(PATCH_FILE)
    return {"chrono_build": f"conda {_pychrono_version().split(' ')[0]}",
            "chrono_patch_sha256": None, "chrono_commit": None, "chrono_patch_file": None,
            "patch_file_sha256": repo_sha}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunLogger:
    """Collects 100 Hz rows of one run and writes <run_id>.parquet / .json.

    run_id : unique name of the run (file stem)
    split  : "training", "experiment" or "diag"
    meta   : dict with at least seed, speed, drawbar_N and soil and/or field;
             any further entries are stored as given.
    """

    def __init__(self, run_id: str, split: str, meta: dict):
        if split not in SPLIT_DIRS:
            raise ValueError(f"split must be one of {sorted(SPLIT_DIRS)}, got '{split}'")
        missing = [k for k in REQUIRED_META if k not in meta]
        if missing or not ("soil" in meta or "field" in meta):
            raise ValueError(f"meta needs {REQUIRED_META} and 'soil' or 'field'; missing {missing}")
        self.run_id = run_id
        self.split = split
        self.dir = SPLIT_DIRS[split]
        self.parquet_path = self.dir / f"{run_id}.parquet"
        self.json_path = self.dir / f"{run_id}.json"
        for p in (self.parquet_path, self.json_path):
            if p.exists():
                raise FileExistsError(f"run_id '{run_id}' already exists: {p}")
        # Published data must be reproducible from a commit: training and
        # experiment runs refuse to start on a dirty (or unreadable) git tree.
        # Diag runs are allowed, the json then records git_dirty = True.
        git_commit = _git("rev-parse", "HEAD")
        git_status = _git("status", "--porcelain")
        git_dirty = git_status != ""          # "unknown" (git failed) counts as dirty
        if split in ("training", "experiment") and (git_dirty or git_commit == "unknown"):
            raise RuntimeError(
                f"split '{split}' refuses to start: git working tree is dirty or "
                f"git is unavailable. Commit first.\n{git_status}")
        build = chrono_build_info()
        if split in ("training", "experiment") and build["chrono_patch_sha256"] is not None \
                and build["chrono_patch_sha256"] != build["patch_file_sha256"]:
            raise RuntimeError(
                f"split '{split}' refuses to start: the patch compiled into this PyChrono build "
                f"({build['chrono_patch_sha256']}) is not patches/{build['chrono_patch_file']} "
                f"({build['patch_file_sha256']}).")
        want = load_run_config().get("simulator", {})
        if split in ("training", "experiment") and (
                build["chrono_build"] != want.get("chrono_build")
                or build["chrono_patch_file"] != want.get("patch_file")):
            raise RuntimeError(
                f"split '{split}' refuses to start: this is Chrono build '{build['chrono_build']}' "
                f"(patch {build['chrono_patch_file']}), the project simulator is "
                f"'{want.get('chrono_build')}' (patch {want.get('patch_file')}, conda env "
                f"{want.get('conda_env')}), see configs/run.yaml.")
        self.dir.mkdir(parents=True, exist_ok=True)

        self.meta = dict(meta)
        self.meta.setdefault("soil", None)
        self.meta.setdefault("field", None)
        self.meta.update({
            "run_id": run_id,
            "split": split,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            # sha256 of every YAML in configs/ (all config files a run can use)
            "config_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(CONFIG_DIR.glob("*.yaml"))},
            "pychrono_version": _pychrono_version(),
            **build,
            "wall_start": _now(),
            "wall_end": None,
            "finished_normally": False,
        })
        self._rows = []
        self._closed = False

    def log(self, sim, meas: dict, extra: dict | None = None):
        """Append one row: true state of `sim` (evaluation only) + the sensor
        dict `meas` from Sensors.read(). `extra` adds further columns
        (e.g. label_valid for training runs)."""
        x, y, yaw = sim.pose()
        vx, vy, wz = sim.body_velocity()
        w = sim.motor_speeds()
        w_left, w_right = 0.5 * (w[0] + w[1]), 0.5 * (w[2] + w[3])
        half, r = sim.track / 2.0, sim.wheel_radius
        row = {
            "t": sim.time,
            "true_x": x, "true_y": y, "true_yaw": yaw,
            "true_vx": vx, "true_vy": vy, "true_wz": wz,
        }
        for name, wi in zip(WHEEL_NAMES, w):
            row[f"true_w_{name}"] = wi
        row["true_slip_left"] = (1.0 - (vx - wz * half) / (w_left * r)
                                 if abs(w_left) > SLIP_MIN_W else float("nan"))
        row["true_slip_right"] = (1.0 - (vx + wz * half) / (w_right * r)
                                  if abs(w_right) > SLIP_MIN_W else float("nan"))
        row["true_sinkage"] = sim.sinkage()
        row["true_soil"] = sim.soil_at(x, y)
        row.update(meas)
        row["E_motor"] = sim.energy_motor
        row["E_static"] = sim.energy_static
        row["drawbar_N"] = sim.drawbar_N
        if extra:
            row.update(extra)
        self._rows.append(row)

    def close(self, finished: bool = True):
        """Write the parquet and the json. finished=False marks a run that
        stopped early (error, robot left the field, ...)."""
        if self._closed:
            return
        self._closed = True
        self.meta["wall_end"] = _now()
        self.meta["finished_normally"] = bool(finished)
        self.meta["n_rows"] = len(self._rows)
        pd.DataFrame(self._rows).to_parquet(self.parquet_path, index=False)
        with open(self.json_path, "w") as f:
            json.dump(self.meta, f, indent=2)
