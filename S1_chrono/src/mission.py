"""mission.py - closed-loop mission: sim + sensors + slip estimator + EKF +
planner + controller, at 100 Hz.

    run_mission(field, mission, L, P, seed, drawbar, split, run_id)

Conditions: L in {"L0", "L1"} (EKF mode), P in {"P0"} (P1 is added in a later
step). Everything else is identical: robot, soil, sensors (same seed -> same
noise), frozen slip estimator (runs in ALL conditions), controller, settings.

Information flow (PROJECT_CONTEXT rule 2)
-----------------------------------------
    sim --Sensors--> meas (meas_* / cmd_* only)
    meas -> slip estimator -> (lambda_hat, sigma2)
    meas, (lambda_hat, sigma2) -> EKF -> estimated pose
    estimated pose, goal -> planner -> path
    estimated pose, path -> controller -> wheel commands -> sim
The four components never receive the simulator object or a true_* value;
`guard()` asserts this on every tick and the keys each component received are
written to the run json ("component_inputs"). The TRUE state is used only by
the logger, by the outcome evaluation at the end, and by one simulator-level
safety stop (robot about to leave the terrain -> run aborted, not a success).

Outcome definitions (written to the run json, "outcome")
--------------------------------------------------------
success                 estimated position within goal_tolerance of the goal
                        before the timeout
true_goal_error_m       TRUE distance to the goal when the run ends
true_path_length_m      TRUE path length of the mission phase
energy_J                TRUE E_motor + E_static over the mission phase
energy_per_true_metre   energy_J / true_path_length_m
mission_time_s          duration of the mission phase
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
from controller import PurePursuit

CONDITIONS = {("L0", "P0"): "A", ("L1", "P0"): "B", ("L0", "P1"): "C", ("L1", "P1"): "D"}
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
    if P != "P0":
        raise NotImplementedError("only planner P0 exists so far (P1 comes in a later step)")
    wall0 = time.time()
    import torch
    torch.set_num_threads(1)

    mcfg = load_mission_config()
    ms = mcfg["missions"][mission]
    assert ms["field"] == field, f"mission '{mission}' is defined on field '{ms['field']}'"
    standstill = float(load_run_config()["standstill_s"])
    start = tuple(float(v) for v in ms["start"])
    goal = (float(ms["goal"][0]), float(ms["goal"][1]))
    cruise = float(mcfg["controller"]["cruise_speed"])
    tol = float(mcfg["goal_tolerance"])
    nominal_time = math.hypot(goal[0] - start[0], goal[1] - start[1]) / cruise
    timeout = float(mcfg["timeout_factor"]) * nominal_time
    replan_period = float(mcfg["planner"]["replan_period"])
    field_cfg = load_field_config(field)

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

    log = RunLogger(run_id, split, {
        "seed": int(seed), "field": field, "soil": None, "speed": cruise,
        "drawbar_N": float(drawbar), "mission": mission, "L": L, "P": P,
        "condition": CONDITIONS[(L, P)], "start_pose": list(start), "goal": list(goal),
        "standstill_s": standstill, "timeout_s": timeout, "nominal_time_s": nominal_time,
        "terrain_size": list(sim.terrain_size), "purpose": "mission",
        "slip_estimator_version": est.info["version"]})

    seen = {}
    plan_events = []
    r = sim.wheel_radius
    w_l = w_r = 0.0
    next_plan_t = standstill
    plan_id = 0
    status = "timeout"
    t_end_mission = None
    start_row = None                         # truth at the end of the standstill
    n_ticks = int(round((standstill + timeout) / dt))
    for k in range(n_ticks):
        sim.set_wheel_speeds(w_l, w_r)
        for _ in range(tick):
            sim.advance()
        t = sim.time
        if start_row is None and t >= standstill - 1e-9:
            sim.set_drawbar(drawbar)         # implement load from the end of the standstill
            start_row = (sim.energy_motor, sim.energy_static, t)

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
            if t >= next_plan_t - 1e-9:
                guard("planner", {"est_pose": (ex, ey, eth), "plan_goal": goal}, seen)
                path = planner.plan((ex, ey, eth), goal, cost_map=None)
                ctrl.set_path(path)
                plan_id += 1
                next_plan_t += replan_period
                seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
                plan_events.append({"t": round(t, 2), "plan_id": plan_id, "n_points": len(path),
                                    "length_m": float(seg.sum()),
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
    outcome = {
        "status": status,
        "success": status == "success",
        "true_goal_error_m": math.hypot(goal[0] - tx, goal[1] - ty),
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
    log.close(finished=status != "left_field")
    return outcome
