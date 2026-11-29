"""gen_training_cl.py - Step 4c: closed-loop-style training data for slip estimator v2.

Settings: configs/training_cl.yaml. The robot drives like in a mission:

* the SAME controller as the missions (src/controller.py, pure pursuit, with
  the acceleration and curvature limits of configs/mission.yaml),
* following random waypoint routes: straight legs of 4-15 m, a turn at every
  waypoint, one speed (0.2-0.6 m/s) per leg,
* a straight path to the current waypoint is re-drawn every replan period,
  exactly as planner P0 does in a mission,
* drawbar 0-80 N per run, and the common standstill (configs/run.yaml) first.

DATA GENERATION ONLY: the controller follows the TRUE pose here and no
estimator or EKF is used. This is acceptable because the policy only produces
training data; it is never used in an experiment run.

Two run sets (configs/training_cl.yaml): "train" (purpose mlp_train_cl, seeds
100150-100269) and "test" (purpose mlp_test_cl, seeds 100270-100293, a
held-out test set never used for training, validation or any choice).

Usage:  python src/gen_training_cl.py                  (needs a clean git tree)
        python src/gen_training_cl.py --split diag --only 1   (smoke test)
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import traceback

import numpy as np
import yaml

from sim_core import CONFIG_DIR, SkidSteerSim, load_field_config, load_run_config

POLICY_STREAM = 2000     # SeedSequence spawn_key of the route RNG (sensors: 0-2, gen_training: 1000)


def load_cl_config():
    with open(CONFIG_DIR / "training_cl.yaml") as f:
        return yaml.safe_load(f)


def build_run_list(cfg, which=("train", "test")):
    """Runs of the requested sets: dicts (run_id, set, group, soil, field, seed, purpose)."""
    runs = []
    for name in which:
        s, idx = cfg["sets"][name], 0
        for g in s["groups"]:
            for j in range(int(g["runs"])):
                seed = int(s["seed_base"]) + idx
                runs.append({"run_id": f"{s['id_prefix']}_{g['name']}_{seed}", "set": name,
                             "group": g["name"], "soil": g.get("soil"), "field": g.get("field"),
                             "group_index": j, "seed": seed, "purpose": s["purpose"]})
                idx += 1
    return runs


class WaypointDriver:
    """Random waypoint route followed with the mission controller (see module doc)."""

    def __init__(self, rcfg, mcfg, rng, half_x, half_y, patches, track, r, dt):
        from controller import PurePursuit
        self.rc, self.rng = rcfg, rng
        self.x_lim = half_x - float(rcfg["edge_margin_m"])
        self.y_lim = half_y - float(rcfg["edge_margin_m"])
        self.patches = patches
        self.ctrl = PurePursuit(mcfg["controller"], track, r, dt)
        self.replan = float(mcfg["planner"]["replan_period"])
        self.spacing = float(mcfg["planner"]["path_spacing"])
        self.wp = None
        self.next_plan_t = -1.0
        self.n_legs = 0

    def _new_waypoint(self, x, y, yaw):
        lo, hi = (float(v) for v in self.rc["leg_length_m"])
        for _ in range(500):
            if self.patches and self.rng.random() < float(self.rc["patch_target_prob"]):
                x0, x1, y0, y1, _ = self.patches[self.rng.integers(len(self.patches))]
                wx, wy = self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)
            else:
                length = self.rng.uniform(lo, hi)
                ang = yaw + self.rng.uniform(-math.pi, math.pi)
                wx, wy = x + length * math.cos(ang), y + length * math.sin(ang)
            if abs(wx) <= self.x_lim and abs(wy) <= self.y_lim \
                    and lo <= math.hypot(wx - x, wy - y) <= hi:
                return float(wx), float(wy)
        return 0.0, 0.0                              # fallback: the field centre

    def command(self, t, x, y, yaw):
        """Wheel commands for the TRUE pose (x, y, yaw) - data generation only."""
        if self.wp is None or math.hypot(self.wp[0] - x, self.wp[1] - y) \
                <= float(self.rc["waypoint_tol_m"]):
            self.wp = self._new_waypoint(x, y, yaw)
            self.ctrl.v = float(self.rng.uniform(*self.rc["speed_range"]))   # speed of this leg
            self.next_plan_t = t
            self.n_legs += 1
        if t >= self.next_plan_t - 1e-9:             # straight path pose -> waypoint, as planner P0
            dist = math.hypot(self.wp[0] - x, self.wp[1] - y)
            n = max(1, int(math.ceil(dist / self.spacing)))
            f = np.linspace(0.0, 1.0, n + 1)[:, None]
            self.ctrl.set_path(np.array([[x, y]]) + f * np.array([[self.wp[0] - x, self.wp[1] - y]]))
            self.next_plan_t += self.replan
        return self.ctrl.command(x, y, yaw)


def run_one(args):
    """Worker: simulate and log one run."""
    run, cfg, split = args
    wall0 = time.time()
    try:
        from sensors import Sensors, load_sensor_config
        from logger import RunLogger

        with open(CONFIG_DIR / "mission.yaml") as f:      # controller / replan settings
            mcfg = yaml.safe_load(f)
        standstill = float(load_run_config()["standstill_s"])
        rng = np.random.default_rng(np.random.SeedSequence(run["seed"], spawn_key=(POLICY_STREAM,)))
        drawbar = float(rng.uniform(*cfg["drawbar_range_N"]))
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        patches = []
        if run["field"] is not None:
            field = load_field_config(run["field"])
            size, patches = field["size"], field["patches"]
            x0, x1, y0, y1, _ = patches[run["group_index"] % len(patches)]
            m = float(cfg["start"]["field_patch_margin_m"])
            start = (float(rng.uniform(x0 - m, x1 + m)), float(rng.uniform(y0 - m, y1 + m)))
            sim = SkidSteerSim(None, field=run["field"], start_xy=start, start_yaw=yaw0)
        else:
            size = [float(v) for v in cfg["terrain_size"]]
            b = float(cfg["start"]["uniform_box_half_m"])
            start = (float(rng.uniform(-b, b)), float(rng.uniform(-b, b)))
            sim = SkidSteerSim(run["soil"], terrain_size=tuple(size), start_xy=start, start_yaw=yaw0)
        half_x, half_y = size[0] / 2.0, size[1] / 2.0

        sensors = Sensors(sim, load_sensor_config(), run["seed"])
        tick = sensors.steps_per_tick
        driver = WaypointDriver(cfg["route"], mcfg, rng, half_x, half_y, patches,
                                sim.track, sim.wheel_radius, sensors.dt)
        log = RunLogger(run["run_id"], split, {
            "seed": run["seed"], "soil": run["soil"], "field": run["field"],
            "speed": [float(v) for v in cfg["route"]["speed_range"]], "drawbar_N": drawbar,
            "group": run["group"], "duration": float(cfg["duration_s"]),
            "terrain_size": [float(v) for v in size], "start_pose": [start[0], start[1], yaw0],
            "standstill_s": standstill, "policy": "closed-loop style (gen_training_cl.py)",
            "sensor_rate_hz": sensors.rate_hz, "purpose": run["purpose"], "set": run["set"]})

        r = sim.wheel_radius
        w_l = w_r = 0.0
        finished = True
        for k in range(int(round(float(cfg["duration_s"]) / sensors.dt))):
            sim.set_wheel_speeds(w_l, w_r)
            for _ in range(tick):
                sim.advance()
            t = sim.time
            meas = sensors.read(t)
            if t >= standstill - 1e-9:
                if sim.drawbar_N != drawbar:
                    sim.set_drawbar(drawbar)
                # TRUE pose: allowed here, data-generation policy only.
                w_l, w_r = driver.command(t, *sim.pose())
            w = sim.motor_speeds()
            valid = abs(0.5 * (w[0] + w[1]) * r) > 0.05 and abs(0.5 * (w[2] + w[3]) * r) > 0.05
            log.log(sim, meas, {"label_valid": bool(valid)})
            x, y, _ = sim.pose()
            if abs(x) > half_x - 0.3 or abs(y) > half_y - 0.3:
                finished = False
                break
        log.close(finished=finished)
        return {"run_id": run["run_id"], "status": "done" if finished else "left_terrain",
                "wall": time.time() - wall0, "rows": log.meta["n_rows"], "legs": driver.n_legs}
    except Exception:
        return {"run_id": run["run_id"], "status": "failed", "wall": time.time() - wall0,
                "rows": 0, "error": traceback.format_exc()}


def main():
    from logger import SPLIT_DIRS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default=None, help="override the split (use 'diag' for tests)")
    ap.add_argument("--only", type=int, default=None, help="only the first N runs of every group")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_cl_config()
    split = args.split or cfg["split"]
    workers = args.workers or int(cfg["workers"])
    runs = build_run_list(cfg)
    if args.only is not None:
        runs = [r for r in runs if r["group_index"] < args.only]
    out_dir = SPLIT_DIRS[split]
    todo, skipped = [], 0
    for run in runs:
        pq, js = out_dir / f"{run['run_id']}.parquet", out_dir / f"{run['run_id']}.json"
        if pq.exists() and js.exists() and json.load(open(js)).get("finished_normally"):
            skipped += 1
            continue
        for p in (pq, js):
            if p.exists():
                p.unlink()
        todo.append(run)
    print(f"gen_training_cl: split '{split}', {len(runs)} runs requested "
          f"({sum(r['set'] == 'train' for r in runs)} train, {sum(r['set'] == 'test' for r in runs)} "
          f"test), {skipped} already finished, {len(todo)} to run, {workers} workers", flush=True)
    wall0 = time.time()
    results = []
    if todo:
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(run_one, [(r, cfg, split) for r in todo]), 1):
                results.append(res)
                if res["status"] != "done":
                    print(f"  {res['run_id']}: {res['status']}\n{res.get('error', '')}", flush=True)
                if i % 24 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} runs done, elapsed {time.time() - wall0:.0f} s", flush=True)
    n_done = sum(r["status"] == "done" for r in results)
    print(f"SUMMARY: requested {len(runs)}, skipped {skipped}, done {n_done}, left_terrain "
          f"{sum(r['status'] == 'left_terrain' for r in results)}, failed "
          f"{sum(r['status'] == 'failed' for r in results)}, rows written "
          f"{sum(r['rows'] for r in results)}, mean legs per run "
          f"{np.mean([r.get('legs', 0) for r in results]) if results else 0:.1f}, "
          f"elapsed {time.time() - wall0:.1f} s")
    return 0 if n_done == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
