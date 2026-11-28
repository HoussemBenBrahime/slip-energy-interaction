"""sensors.py - noisy sensors: everything the real robot measures.

    sensors = Sensors(sim, load_sensor_config(), seed)
    ...
    meas = sensors.read(sim.time)      # once per sensor tick (rate_hz)

read() returns a dict with ONLY meas_* and cmd_* keys. This dict is the only
thing the estimator, EKF and planner may use (PROJECT_CONTEXT rule 2); it
never contains a true_* value.

Paired seeds
------------
Each sensor has its own random stream (numpy SeedSequence(seed).spawn) and
draws a fixed number of random values on EVERY tick, whatever the robot does.
Two runs with the same seed therefore get the same noise sample at the same
tick even if their controllers differ (paired seeds for the 2x2 design).
Constant biases are drawn once, in the constructor.

Sensor models (parameters in configs/sensors.yaml)
--------------------------------------------------
* Encoders: wheel shaft angle quantised to 2*pi/counts_per_rev; measured wheel
  speed = (quantised angle now - quantised angle at previous tick) / dt.
* Gyro z: true body yaw rate + constant bias + bias random walk + white noise.
* Accelerometer (3 axes): specific force in the body frame,
  a_body = R^T (a_world - g_vec), + constant bias + white noise. a_world is
  the mean chassis acceleration over the last sensor interval (velocity
  difference / dt), i.e. the sensor averages over its sampling interval.
* Motor torque (current based): true torque + white noise, then quantised.
* Commands cmd_w_left / cmd_w_right: known exactly.
White noise given as a density: per-sample std = density * sqrt(rate_hz).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml
import pychrono as chrono

from sim_core import CONFIG_DIR, WHEEL_NAMES

G = 9.81            # m/s^2, same value as the simulation gravity
G_STD = 9.80665     # m/s^2 per g, to convert the micro-g noise density


def load_sensor_config(path: Path | None = None) -> dict:
    """Read configs/sensors.yaml."""
    with open(path or CONFIG_DIR / "sensors.yaml") as f:
        return yaml.safe_load(f)


class Sensors:
    """Noisy sensor suite attached to a SkidSteerSim.

    sim  : SkidSteerSim (the sensors read its true state internally)
    cfg  : dict from load_sensor_config()
    seed : integer; fixes every bias and noise sample of the run
    """

    def __init__(self, sim, cfg: dict, seed: int):
        self.sim = sim
        self.seed = int(seed)
        self.rate_hz = float(cfg["rate_hz"])
        self.dt = 1.0 / self.rate_hz
        # physics steps per sensor tick (the run loop calls read() this often)
        self.steps_per_tick = int(round(self.dt / sim.step))
        if abs(self.steps_per_tick * sim.step - self.dt) > 1e-12:
            raise ValueError("sensor period must be a multiple of the physics step")

        # One independent random stream per sensor (fixed order - do not change).
        ss_gyro, ss_accel, ss_torque = np.random.SeedSequence(self.seed).spawn(3)
        self._rng_gyro = np.random.default_rng(ss_gyro)
        self._rng_accel = np.random.default_rng(ss_accel)
        self._rng_torque = np.random.default_rng(ss_torque)

        # Encoders (deterministic: quantisation only)
        self.enc_res = 2.0 * math.pi / float(cfg["encoders"]["counts_per_rev"])
        self._enc_prev = [math.floor(a / self.enc_res) for a in sim.motor_angles()]

        # Gyro z
        g = cfg["gyro_z"]
        self.gyro_sigma = math.radians(float(g["noise_density_dps_sqrtHz"])) * math.sqrt(self.rate_hz)
        self.gyro_walk = float(g["bias_walk_rads_sqrts"]) * math.sqrt(self.dt)
        self._gyro_bias = self._rng_gyro.normal(0.0, math.radians(float(g["bias_std_dps"])))

        # Accelerometer
        a = cfg["accel"]
        self.accel_sigma = (float(a["noise_density_ug_sqrtHz"]) * 1e-6 * G_STD
                            * math.sqrt(self.rate_hz))
        self._accel_bias = self._rng_accel.normal(0.0, float(a["bias_std_ms2"]), size=3)
        v = sim.chassis.GetPosDt()
        self._v_prev = (v.x, v.y, v.z)

        # Motor torque
        m = cfg["motor_torque"]
        self.torque_sigma = float(m["noise_std_Nm"])
        self.torque_quant = float(m["quantisation_Nm"])

    def read(self, t: float) -> dict:
        """One sensor tick at simulation time t [s]. Must be called exactly
        once every 1/rate_hz seconds. Returns only meas_* and cmd_* keys."""
        sim = self.sim
        out = {}

        # ---- encoders -> wheel speeds
        counts = [math.floor(a / self.enc_res) for a in sim.motor_angles()]
        for name, c, c_prev in zip(WHEEL_NAMES, counts, self._enc_prev):
            out[f"meas_w_{name}"] = (c - c_prev) * self.enc_res / self.dt
        self._enc_prev = counts

        # ---- gyro z  (2 draws per tick: white noise, bias walk)
        n_gyro, n_walk = self._rng_gyro.standard_normal(2)
        self._gyro_bias += self.gyro_walk * n_walk
        out["meas_gyro_z"] = (sim.chassis.GetAngVelLocal().z + self._gyro_bias
                              + self.gyro_sigma * n_gyro)

        # ---- accelerometer  (3 draws per tick)
        v = sim.chassis.GetPosDt()
        a_world = chrono.ChVector3d((v.x - self._v_prev[0]) / self.dt,
                                    (v.y - self._v_prev[1]) / self.dt,
                                    (v.z - self._v_prev[2]) / self.dt + G)   # a - g_vec
        self._v_prev = (v.x, v.y, v.z)
        f_body = sim.chassis.TransformDirectionParentToLocal(a_world)
        n_acc = self._rng_accel.standard_normal(3)
        for i, (axis, val) in enumerate(zip("xyz", (f_body.x, f_body.y, f_body.z))):
            out[f"meas_a{axis}"] = val + self._accel_bias[i] + self.accel_sigma * n_acc[i]

        # ---- motor torques  (4 draws per tick)
        n_tau = self._rng_torque.standard_normal(4)
        for name, tau, n in zip(WHEEL_NAMES, sim.motor_torques(), n_tau):
            noisy = tau + self.torque_sigma * n
            out[f"meas_tau_{name}"] = round(noisy / self.torque_quant) * self.torque_quant

        # ---- commands (known exactly)
        out["cmd_w_left"] = sim.cmd_w_left
        out["cmd_w_right"] = sim.cmd_w_right
        return out
