"""gen_training.py - Step 4a: generate the training dataset for the slip estimator.

Settings: configs/training.yaml. Every run is logged with RunLogger (split
"training" -> data/training_runs/) and gets the extra column label_valid.

Excitation policy (NOT the experiment controller)
-------------------------------------------------
Piecewise-constant wheel commands. Each segment lasts 2-4 s with a random
speed and a random turn radius from {0.8, 1, 1.5, 2, 3, 5 m, straight} in a
random direction, all drawn from the run's own seeded RNG. Wheel commands
follow the no-slip skid-steer kinematics.

Boundary rule: if the TRUE position is within boundary_margin of the terrain
edge, the current segment ends and the next one turns toward the centre with
a tight radius (or drives straight once the heading points at the centre).
Using the TRUE pose here is acceptable because this policy only generates
data: it is not the robot's estimator, EKF or planner, and it is never used
in an experiment run.

Parallel (multiprocessing, one core per run) and resumable: a run_id that
already exists and finished normally is skipped.

Usage:  python src/gen_training.py            (needs a clean git tree)
        python src/gen_training.py --split diag --only 4    (smoke test)
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"     # before numpy / pychrono are imported

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import traceback

import numpy as np
import yaml

from sim_core import CONFIG_DIR, SkidSteerSim, load_field_config

POLICY_STREAM = 1000     # SeedSequence spawn_key of the policy RNG (sensors use 0, 1, 2)


def load_training_config():
    with open(CONFIG_DIR / "training.yaml") as f:
        return yaml.safe_load(f)


def build_run_list(cfg):
    """All runs of the dataset: list of dicts (index, run_id, group, soil, field, seed)."""
    runs, idx = [], 0
    for g in cfg["groups"]:
        for j in range(int(g["runs"])):
            runs.append({"index": idx, "run_id": f"train_{g['name']}_{idx:03d}",
                         "group": g["name"], "soil": g.get("soil"), "field": g.get("field"),
                         "group_index": j, "seed": int(cfg["seed_base"]) + idx})
            idx += 1
    return runs


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class ExcitationPolicy:
    """Piecewise-constant random commands with the boundary rule (see module doc)."""

    def __init__(self, pcfg, rng, half_x, half_y, wheel_radius, track):
        self.p, self.rng = pcfg, rng
        self.half_x, self.half_y = half_x, half_y
        self.r, self.track = wheel_radius, track
        self.options = [float(x) for x in pcfg["radii_m"]] + [None]     # None = straight
        self.seg_end = -1.0
        self.boundary_turn = False      # current segment is a boundary turn
        self.w_left = self.w_right = 0.0
        self.n_segments = 0

    def _edge_distance(self, x, y):
        return min(self.half_x - abs(x), self.half_y - abs(y))

    def _new_segment(self, t, x, y, yaw):
        p, rng = self.p, self.rng
        # Always the same five draws per segment.
        dur = rng.uniform(*p["segment_s"])
        speed = rng.uniform(*p["speed_range"])
        radius = self.options[rng.integers(len(self.options))]
        direction = 1.0 if rng.random() < 0.5 else -1.0          # +1 = left turn
        tight = float(p["boundary_radii_m"][rng.integers(len(p["boundary_radii_m"]))])

        self.boundary_turn = False
        if self._edge_distance(x, y) < float(p["boundary_margin_m"]):
            bearing = wrap(math.atan2(-y, -x) - yaw)             # centre relative to heading
            if abs(bearing) < float(p["boundary_heading_tol_rad"]):
                radius = None                                    # already heading to the centre
            else:
                radius, direction = tight, (1.0 if bearing > 0 else -1.0)
                self.boundary_turn = True
        yaw_cmd = 0.0 if radius is None else direction * speed / radius
        self.w_left = (speed - yaw_cmd * self.track / 2.0) / self.r
        self.w_right = (speed + yaw_cmd * self.track / 2.0) / self.r
        self.seg_end = t + dur
        self.in_zone_at_start = self._edge_distance(x, y) < float(p["boundary_margin_m"])
        self.n_segments += 1

    def command(self, t, x, y, yaw):
        """Wheel commands (w_left, w_right) at time t for TRUE pose (x, y, yaw)."""
        new = t >= self.seg_end
        if not new:
            in_zone = self._edge_distance(x, y) < float(self.p["boundary_margin_m"])
            if in_zone and not self.in_zone_at_start:
                new = True                                       # just entered the boundary zone
            elif self.boundary_turn and abs(wrap(math.atan2(-y, -x) - yaw)) \
                    < float(self.p["boundary_heading_tol_rad"]):
                new = True                                       # boundary turn completed
        if new:
            self._new_segment(t, x, y, yaw)
        return self.w_left, self.w_right


def run_one(args):
    """Worker: simulate and log one run. Returns a small status dict."""
    run, cfg, split = args
    wall0 = time.time()
    try:
        from sensors import Sensors, load_sensor_config
        from logger import RunLogger

        pcfg = cfg["policy"]
        rng = np.random.default_rng(np.random.SeedSequence(run["seed"], spawn_key=(POLICY_STREAM,)))
        drawbar = float(rng.uniform(*cfg["drawbar_range_N"]))
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        if run["field"] is not None:
            field = load_field_config(run["field"])
            size = field["size"]
            x0, x1, y0, y1, _ = field["patches"][run["group_index"] % len(field["patches"])]
            m = float(cfg["start"]["field_patch_margin_m"])
            start = (float(rng.uniform(x0 - m, x1 + m)), float(rng.uniform(y0 - m, y1 + m)))
            sim = SkidSteerSim(None, field=run["field"], start_xy=start, start_yaw=yaw0)
        else:
            size = [float(v) for v in cfg["terrain_size"]]
            b = float(cfg["start"]["uniform_box_half_m"])
            start = (float(rng.uniform(-b, b)), float(rng.uniform(-b, b)))
            sim = SkidSteerSim(run["soil"], terrain_size=tuple(size), start_xy=start,
                               start_yaw=yaw0)
        half_x, half_y = size[0] / 2.0, size[1] / 2.0

        sensors = Sensors(sim, load_sensor_config(), run["seed"])
        policy = ExcitationPolicy(pcfg, rng, half_x, half_y, sim.wheel_radius, sim.track)
        log = RunLogger(run["run_id"], split, {
            "seed": run["seed"], "soil": run["soil"], "field": run["field"],
            "speed": [float(v) for v in pcfg["speed_range"]], "drawbar_N": drawbar,
            "group": run["group"], "run_index": run["index"], "duration": float(cfg["duration_s"]),
            "terrain_size": [float(v) for v in size], "start_pose": [start[0], start[1], yaw0],
            "policy": "excitation (gen_training.py)", "sensor_rate_hz": sensors.rate_hz,
            "purpose": run.get("purpose", "slip_training")})

        settle = float(pcfg["settle_s"])
        n_steps = int(round(float(cfg["duration_s"]) / sim.step))
        tick = sensors.steps_per_tick
        r = sim.wheel_radius
        w_l = w_r = 0.0
        finished = True
        for k in range(n_steps):
            if k % tick == 0:                       # commands change at the sensor rate
                if sim.time < settle - 1e-9:
                    w_l = w_r = 0.0
                else:
                    if sim.drawbar_N != drawbar:
                        sim.set_drawbar(drawbar)
                    # TRUE pose: allowed here, data-generation policy only.
                    w_l, w_r = policy.command(sim.time, *sim.pose())
                sim.set_wheel_speeds(w_l, w_r)
            sim.advance()
            if (k + 1) % tick == 0:
                meas = sensors.read(sim.time)
                w = sim.motor_speeds()
                valid = (abs(0.5 * (w[0] + w[1]) * r) > 0.05
                         and abs(0.5 * (w[2] + w[3]) * r) > 0.05)
                log.log(sim, meas, {"label_valid": bool(valid)})
                x, y, _ = sim.pose()
                if abs(x) > half_x - 0.3 or abs(y) > half_y - 0.3:
                    finished = False                # about to leave the terrain: stop
                    break
        log.close(finished=finished)
        return {"run_id": run["run_id"], "status": "done" if finished else "left_terrain",
                "wall": time.time() - wall0, "rows": log.meta["n_rows"],
                "segments": policy.n_segments}
    except Exception:
        return {"run_id": run["run_id"], "status": "failed", "wall": time.time() - wall0,
                "rows": 0, "error": traceback.format_exc()}


def main():
    from logger import SPLIT_DIRS

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default=None, help="override the split (use 'diag' for tests)")
    ap.add_argument("--only", type=int, default=None,
                    help="smoke test: only the first N runs of every group")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--group", default=None, help="only this group (firm/sand/wet/field)")
    args = ap.parse_args()

    cfg = load_training_config()
    split = args.split or cfg["split"]
    workers = args.workers or int(cfg["workers"])
    runs = build_run_list(cfg)
    if args.group is not None:
        runs = [r for r in runs if r["group"] == args.group]
    if args.only is not None:
        runs = [r for r in runs if r["group_index"] < args.only]

    out_dir = SPLIT_DIRS[split]
    todo, skipped = [], 0
    for run in runs:
        pq, js = out_dir / f"{run['run_id']}.parquet", out_dir / f"{run['run_id']}.json"
        if pq.exists() and js.exists() and json.load(open(js)).get("finished_normally"):
            skipped += 1
            continue
        for p in (pq, js):          # leftovers of an unfinished run: remove, then redo
            if p.exists():
                p.unlink()
        todo.append(run)

    print(f"gen_training: split '{split}', {len(runs)} runs requested, {skipped} already "
          f"finished (skipped), {len(todo)} to run, {workers} workers", flush=True)
    wall0 = time.time()
    results = []
    if todo:
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, res in enumerate(pool.imap_unordered(run_one, [(r, cfg, split) for r in todo]), 1):
                results.append(res)
                if res["status"] != "done":
                    print(f"  {res['run_id']}: {res['status']}\n{res.get('error', '')}", flush=True)
                if i % 10 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)} runs done, elapsed {time.time() - wall0:.0f} s",
                          flush=True)
    n_done = sum(r["status"] == "done" for r in results)
    n_left = sum(r["status"] == "left_terrain" for r in results)
    n_fail = sum(r["status"] == "failed" for r in results)
    print(f"SUMMARY: requested {len(runs)}, skipped {skipped}, done {n_done}, "
          f"left_terrain {n_left}, failed {n_fail}, rows written {sum(r['rows'] for r in results)}, "
          f"elapsed {time.time() - wall0:.1f} s, "
          f"sum of run wall times {sum(r['wall'] for r in results):.0f} s")
    return 0 if (n_left == 0 and n_fail == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
