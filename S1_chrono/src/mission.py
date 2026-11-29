"""mission.py - closed-loop mission: sim + sensors + slip estimator + EKF +
planner + controller, at 100 Hz.

    run_mission(field, mission, L, P, seed, drawbar, split, run_id)

field / mission: names from configs/field.yaml and configs/mission.yaml, or a
generated field dict from field_gen.make_field() with mission = None (the
field then carries its own start and goal).

Conditions: L in {"L0", "L1"} (EKF mode), P in {"P0", "P1"} (planner; the
reference variant "P1static" = P1 without online updates is not part of the
2 x 2 design). P0 and P1 use the same A*, replan period, smoothing and
margin; P1 plans on the cost map of cost_map.py. Everything else is identical: robot, soil, sensors (same seed -> same
noise), frozen slip estimator (runs in ALL conditions), controller, settings.

Information flow (PROJECT_CONTEXT rule 2)
-----------------------------------------
    sim --Sensors--> meas (meas_* / cmd_* only)
    meas -> slip estimator -> (lambda_hat, sigma2)
    meas, (lambda_hat, sigma2) -> EKF -> estimated pose
    P1 only: meas, lambda_hat, estimated position -> cost map
    estimated pose, goal (P1: + cost map) -> planner -> path
    estimated pose, path -> controller -> wheel commands -> sim
The four components never receive the simulator object or a true_* value;
`guard()` asserts this on every tick and the keys each component received are
written to the run json ("component_inputs"). The TRUE state is used only by
the logger, by the outcome evaluation at the end, and by one simulator-level
safety stop (robot about to leave the SIMULATED terrain = field + headland
of a generated field, D22 -> run aborted with status left_field, a failure).

Outcome definitions (written to the run json, "outcome")
--------------------------------------------------------
success                 estimated position within goal_tolerance of the goal
                        before the timeout
true_goal_error_m       TRUE distance to the goal when the run ends
true_path_length_m      TRUE path length of the mission phase
energy_J                TRUE E_motor + E_static over the mission phase
energy_per_true_metre   energy_J / true_path_length_m
mission_time_s          duration of the mission phase
success_true            true_goal_error_m < true_success_radius (configs/mission.yaml)
E_progress              energy_J / (D0 - true_goal_error_m), D0 = TRUE distance
                        to the goal at the start of the mission phase
along_track_error_m     part of the TRUE final goal error along the unit vector
                        start -> goal (mission definition); positive = short
cross_track_error_m     part perpendicular to it; positive = left of the line
true_path_in_patches_m  TRUE metres driven on each soft soil (sand, wet)
true_slip_mean_in_patches  mean TRUE slip (both sides) of the mission rows on
                        soft soil (None if the robot never entered a patch)
The mission phase starts when the standstill ends; the standstill is the same
in all conditions and its energy is reported separately.
"""

from __future__ import annotations

import math
import time

import numpy as np
import yaml

from sim_core import CONFIG_DIR, SkidSteerSim, load_field_config, load_run_config
from sensors import Sensors, load_sensor_config
from logger import RunLogger
from slip_estimator import SlipEstimator, load_estimator_config
from ekf import EKF, load_ekf_params
from planner import GridPlanner
from cost_map import CostMap, PriorMap, load_cost_map_config
from controller import PurePursuit

CONDITIONS = {("L0", "P0"): "A", ("L1", "P0"): "B", ("L0", "P1"): "C", ("L1", "P1"): "D"}
PLANNERS = ("P0", "P1", "P1static")      # P1static: reference only, not part of the 2 x 2
ALLOWED_PREFIXES = ("meas_", "cmd_", "est_", "plan_")


def load_mission_config():
    with open(CONFIG_DIR / "mission.yaml") as f:
        return yaml.safe_load(f)


def guard(component: str, inputs: dict, seen: dict):
    """Assert that a component receives only sensor values (meas_*, cmd_*),
    estimates (est_*) or plan data (plan_*) - never true_* - and record the keys."""
    bad = [k for k in inputs if not k.startswith(ALLOWED_PREFIXES) or k.startswith("true_")]
    assert not bad, f"{component} would receive forbidden inputs: {bad}"
    seen.setdefault(component, set()).update(inputs)


def run_mission(field: str, mission: str, L: str, P: str, seed: int, drawbar: float,
                split: str, run_id: str) -> dict:
    """Run one closed-loop mission and log it. Returns the outcome dict."""
    if P not in PLANNERS:
        raise ValueError(f"P must be one of {PLANNERS}")
    wall0 = time.time()
    import torch
    torch.set_num_threads(1)

    mcfg = load_mission_config()
    if isinstance(field, dict):              # generated field (field_gen.py) with its mission
        assert mission is None, "a generated field carries its own start and goal"
        field_cfg, field_name = field, str(field["name"])
        ms = {"start": field["start"], "goal": field["goal"]}
        assert float(field["drawbar"]) == float(drawbar), "drawbar differs from the field definition"
    else:
        ms = mcfg["missions"][mission]
        assert ms["field"] == field, f"mission '{mission}' is defined on field '{ms['field']}'"
        field_cfg, field_name = load_field_config(field), field
    standstill = float(load_run_config()["standstill_s"])
    start = tuple(float(v) for v in ms["start"])
    goal = (float(ms["goal"][0]), float(ms["goal"][1]))
    cruise = float(mcfg["controller"]["cruise_speed"])
    tol = float(mcfg["goal_tolerance"])
    nominal_time = math.hypot(goal[0] - start[0], goal[1] - start[1]) / cruise
    timeout = float(mcfg["timeout_factor"]) * nominal_time
    replan_period = float(mcfg["planner"]["replan_period"])

    # ---- simulator and sensors
    sim = SkidSteerSim(None, field=field, start_xy=start[:2], start_yaw=start[2])
    sensors = Sensors(sim, load_sensor_config(), seed)
    dt = sensors.dt
    tick = sensors.steps_per_tick
    half_x, half_y = sim.terrain_size[0] / 2.0, sim.terrain_size[1] / 2.0

    # ---- robot software: estimator, EKF, planner, controller (no access to sim)
    est = SlipEstimator(load_estimator_config()["version"])
    ekf = EKF(L, load_ekf_params(L), sim.track, sim.wheel_radius)
    ekf.reset(*start)                       # known start pose from the mission definition
    planner = GridPlanner(field_cfg["size"], mcfg["planner"])
    ctrl = PurePursuit(mcfg["controller"], sim.track, sim.wheel_radius, dt)
    cmap = None
    if P != "P0":
        from energy_model import EnergyModel, load_energy_config
        ccfg = load_cost_map_config()
        assert float(ccfg["grid"]) == float(mcfg["planner"]["grid"]), "cost-map grid != planner grid"
        emodel = EnergyModel.load(load_energy_config()["version"], ccfg["energy_variant"])
        cmap = CostMap(PriorMap.from_field(field_cfg), emodel, drawbar, cruise,
                       planner.cell_centres(), sim.wheel_radius, ccfg)

    log = RunLogger(run_id, split, {
        "seed": int(seed), "field": field_name, "soil": None, "speed": cruise,
        "drawbar_N": float(drawbar), "mission": mission, "L": L, "P": P,
        "condition": CONDITIONS.get((L, P), f"{L}_{P}"), "start_pose": list(start), "goal": list(goal),
        "standstill_s": standstill, "timeout_s": timeout, "nominal_time_s": nominal_time,
        "terrain_size": list(sim.terrain_size), "purpose": "mission",
        "slip_estimator_version": est.info["version"],
        "field_def": {"background": field_cfg["background"], "size": list(field_cfg["size"]),
                      "headland": list(field_cfg.get("headland", (0.0, 0.0))),
                      "patches": [list(p) for p in field_cfg["patches"]],
                      "prior_patches": [list(p) for p in field_cfg["prior_patches"]],
                      "unmapped": list(field_cfg.get("unmapped", [])),
                      "patch_soil_mode": field_cfg.get("patch_soil_mode"),
                      "field_seed": field_cfg.get("seed")}})

    seen = {}
    plan_events = []
    r = sim.wheel_radius
    w_l = w_r = 0.0
    next_plan_t = standstill
    plan_id = 0
    status = "timeout"
    t_end_mission = None
    start_row = None                         # truth at the end of the standstill
    d0 = None                                # TRUE distance to the goal at the mission start
    n_ticks = int(round((standstill + timeout) / dt))
    for k in range(n_ticks):
        sim.set_wheel_speeds(w_l, w_r)
        for _ in range(tick):
            sim.advance()
        t = sim.time
        if start_row is None and t >= standstill - 1e-9:
            sim.set_drawbar(drawbar)         # implement load from the end of the standstill
            start_row = (sim.energy_motor, sim.energy_static, t)
            tx0, ty0, _ = sim.pose()         # evaluation only
            d0 = math.hypot(goal[0] - tx0, goal[1] - ty0)

        # ---- robot software, sensors only
        meas = sensors.read(t)
        guard("estimator", meas, seen)
        slip = est.update(meas)
        lam, var = (slip[:2], slip[2:]) if slip is not None else (None, None)
        guard("ekf", {**meas, "est_lambda_hat": lam, "est_sigma2": var}, seen)
        state = ekf.step(meas, lam, var)
        ex, ey, eth = float(state[0]), float(state[1]), float(state[2])

        driving = t >= standstill - 1e-9
        reached = driving and math.hypot(goal[0] - ex, goal[1] - ey) <= tol
        if driving and not reached:
            if P == "P1":                    # online learning (P1static: prior only)
                cm_in = {**meas, "est_x": ex, "est_y": ey,
                         "est_lambda_L": lam[0] if lam is not None else float("nan"),
                         "est_lambda_R": lam[1] if lam is not None else float("nan")}
                guard("cost_map", cm_in, seen)
                cmap.add_sample(cm_in)
            if t >= next_plan_t - 1e-9:
                tp0 = time.perf_counter()
                if cmap is None:
                    guard("planner", {"est_pose": (ex, ey, eth), "plan_goal": goal}, seen)
                    path = planner.plan((ex, ey, eth), goal, cost_map=None)
                else:
                    cost = cmap.planning_cost()          # learned map + footprint (D20)
                    guard("planner", {"est_pose": (ex, ey, eth), "plan_goal": goal,
                                      "est_cost_map": cost}, seen)
                    path = planner.plan((ex, ey, eth), goal, cost_map=cost)
                plan_ms = 1e3 * (time.perf_counter() - tp0)
                ctrl.set_path(path)
                plan_id += 1
                next_plan_t += replan_period
                seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
                plan_events.append({"t": round(t, 2), "plan_id": plan_id, "n_points": len(path),
                                    "length_m": float(seg.sum()),
                                    "plan_cost": float(planner.last_cost),
                                    "plan_ms": plan_ms,       # wall time, not an outcome
                                    "from_est": [ex, ey], "to": list(goal)})
            guard("controller", {"est_pose": (ex, ey, eth), "plan_path": None}, seen)
            w_l, w_r = ctrl.command(ex, ey, eth)
        else:
            w_l, w_r = 0.0, 0.0

        # ---- logging (truth is read here only, for evaluation)
        w = sim.motor_speeds()
        valid = abs(0.5 * (w[0] + w[1]) * r) > 0.05 and abs(0.5 * (w[2] + w[3]) * r) > 0.05
        P_ = ekf.P
        log.log(sim, meas, {
            "label_valid": bool(valid),
            "est_x": ex, "est_y": ey, "est_theta": eth, "est_v": float(state[3]),
            "est_omega": float(state[4]), "est_bg": float(state[5]),
            "est_Pxx": float(P_[0, 0]), "est_Pxy": float(P_[0, 1]), "est_Pyy": float(P_[1, 1]),
            "est_Pthth": float(P_[2, 2]),
            "est_lambda_L": lam[0] if lam is not None else float("nan"),
            "est_lambda_R": lam[1] if lam is not None else float("nan"),
            "est_sigma2_L": var[0] if var is not None else float("nan"),
            "est_sigma2_R": var[1] if var is not None else float("nan"),
            "plan_id": plan_id,
            "plan_path_dist": ctrl.path_dist if (driving and plan_id > 0) else float("nan"),
            "phase": "standstill" if not driving else "mission"})

        if reached:
            status, t_end_mission = "success", t
            break
        # simulator-level safety stop (TRUE position): robot about to leave the terrain
        tx, ty, _ = sim.pose()
        if abs(tx) > half_x - 0.4 or abs(ty) > half_y - 0.4:
            status, t_end_mission = "left_field", t
            break
    if t_end_mission is None:
        t_end_mission = sim.time

    # ---- outcome (TRUE values, evaluation only)
    rows = log._rows
    i0 = next(i for i, row in enumerate(rows) if row["phase"] == "mission") - 1
    xs = np.array([row["true_x"] for row in rows[max(i0, 0):]])
    ys = np.array([row["true_y"] for row in rows[max(i0, 0):]])
    path_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    e0_motor, e0_static, t0 = start_row
    energy = (sim.energy_motor - e0_motor) + (sim.energy_static - e0_static)
    tx, ty, _ = sim.pose()
    goal_err = math.hypot(goal[0] - tx, goal[1] - ty)
    line = math.hypot(goal[0] - start[0], goal[1] - start[1])
    ux, uy = (goal[0] - start[0]) / line, (goal[1] - start[1]) / line
    along = (goal[0] - tx) * ux + (goal[1] - ty) * uy          # positive = short of the goal
    cross = -(tx - goal[0]) * uy + (ty - goal[1]) * ux         # positive = left of the line
    mrows = rows[max(i0, 0):]
    seg = np.hypot(np.diff(xs), np.diff(ys))
    soil_end = np.array([row["true_soil"] for row in mrows[1:]])
    in_patch = {s: float(seg[soil_end == s].sum()) for s in ("sand", "wet")}
    slips = [v for row in mrows if row["true_soil"] != field_cfg["background"]
             for v in (row["true_slip_left"], row["true_slip_right"]) if v == v]
    outcome = {
        "status": status,
        "success": status == "success",
        "success_true": goal_err < float(mcfg["true_success_radius"]),
        "true_start_goal_distance_m": d0,
        "E_progress": energy / (d0 - goal_err) if d0 - goal_err > 1e-6 else float("nan"),
        "true_goal_error_m": goal_err,
        "along_track_error_m": along,
        "cross_track_error_m": cross,
        "true_path_in_patches_m": in_patch,
        "true_slip_mean_in_patches": float(np.mean(slips)) if slips else None,
        "est_goal_error_m": math.hypot(goal[0] - ex, goal[1] - ey),
        "true_path_length_m": path_len,
        "energy_J": energy,
        "energy_motor_J": sim.energy_motor - e0_motor,
        "energy_static_J": sim.energy_static - e0_static,
        "energy_per_true_metre": energy / path_len if path_len > 1e-6 else float("nan"),
        "mission_time_s": t_end_mission - t0,
        "standstill_energy_J": e0_motor + e0_static,
        "n_plans": plan_id,
    }
    log.meta["outcome"] = outcome
    log.meta["wall_time_s"] = time.time() - wall0      # not part of the outcome
    log.meta["plan_events"] = plan_events
    log.meta["component_inputs"] = {c: sorted(keys) for c, keys in seen.items()}
    if cmap is not None:                     # P1's map at the end of the run (figure, checks)
        obs = np.array(cmap.observations).reshape(-1, 3)
        np.savez(log.dir / f"{run_id}_costmap.npz", X=cmap.X, Y=cmap.Y, prior=cmap.prior,
                 cost=cmap.cost(), planning_cost=cmap.planning_cost(), sum_w=cmap.sum_w,
                 observations=obs)
        log.meta["cost_map"] = {"prior_cost_by_soil": cmap.prior_cost_by_soil,
                                "lambda_prior": cmap.lambda_prior,
                                "n_observations": len(cmap.observations),
                                "n_windows_skipped": cmap.n_skipped}
    log.close(finished=status != "left_field")
    return outcome
