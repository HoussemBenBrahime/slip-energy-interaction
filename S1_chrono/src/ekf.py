"""ekf.py - EKF localisation, modes L0 and L1 (no GPS).

ONE class for both modes; they differ only in how the wheel odometry is formed:

    L0  v_side = s_cal * w_side * r            (assumes no slip; s_cal = ONE
                                                calibrated effective wheel-radius
                                                scale, pooled soils, D18)
        omega_odo = r * (wR - wL) / (chi_cal * track)   (one calibrated constant;
                                                = (vR - vL) / (s_cal * chi_cal * track),
                                                so s_cal does not change the
                                                chi-calibrated yaw rate)
        odometry noise R = diag(sigma_odo_v^2, sigma_odo_w^2)
    L1  v_side = (1 - lambda_hat_side) * w_side * r
        omega_odo = (vR - vL) / track           (nominal track: the slip labels
                                                 are defined with it)
        odometry noise R = J diag((w_side * r)^2 * sigma2_side) J^T
                           + diag(sigma_odo_v^2, sigma_odo_w^2),
        J = [[1/2, 1/2], [-1/T, 1/T]] (slip variance of each side propagated
        to (v, omega_odo))

In both modes v = (vL + vR) / 2. The base odometry noise has two parameters
(D19, both modes): sigma_odo_v [m/s] on the forward speed and sigma_odo_w
[rad/s] on the encoder yaw rate.

State  [x, y, theta, v, omega, b_g]   (b_g = gyro bias), 100 Hz.
predict      unicycle model; v, omega, b_g are random walks; x, y get a small
             process noise q_pos (un-modelled lateral sliding of a skid-steer).
update_gyro  z = omega + b_g
update_odom  z = [v, omega_odo]
Standstill   (both modes, identical): when both wheel commands are zero and
             the encoders read zero, the odometry update is z = [0, 0] with a
             tight noise. This makes the gyro bias observable while standing.

The EKF may read only meas_* and cmd_* values (asserted); the initial pose is
given (known start), there is no position measurement afterwards.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from sim_core import CONFIG_DIR

# Sensor keys the EKF reads.
SENSOR_KEYS = ("meas_w_FL", "meas_w_RL", "meas_w_FR", "meas_w_RR", "meas_gyro_z",
               "cmd_w_left", "cmd_w_right")
assert all(k.startswith(("meas_", "cmd_")) and not k.startswith("true_") for k in SENSOR_KEYS)

MODES = ("L0", "L1")
TUNED_KEYS = ("sigma_odo_v", "sigma_odo_w", "q_v", "q_w", "q_pos")
# sigma_gyro (noise density * sqrt(rate)) and q_bg (bias random walk) are FIXED
# to the sensor values of configs/sensors.yaml in both modes - design decisions
# after the step 5 diagnosis; they are not tuned.
FIXED_KEYS = ("sigma_gyro", "q_bg", "p0_bg", "sigma_zupt", "sigma_lambda_default", "dt")
CHI2_95_2DOF = 5.991464547107979      # 95 % quantile of chi-square, 2 degrees of freedom


def load_ekf_params(mode: str, path: Path | None = None) -> dict:
    """Parameters of one mode from configs/ekf.yaml (written by tune_ekf.py):
    the mode's tuned noise parameters + the fixed parameters + chi_cal."""
    with open(path or CONFIG_DIR / "ekf.yaml") as f:
        cfg = yaml.safe_load(f)
    params = {k: float(v) for k, v in cfg[mode].items()}
    params.update({k: float(v) for k, v in cfg["fixed"].items()})
    params["chi_cal"] = float(cfg["chi_cal"])
    params["s_cal"] = float(cfg["s_cal"])
    return params


class EKF:
    """EKF(mode, params, track, r), mode in {"L0", "L1"}.

    params: sigma_odo_v [m/s], sigma_odo_w [rad/s], sigma_gyro [rad/s], q_v [m/s/sqrt(s)],
            q_w [rad/s/sqrt(s)], q_bg [rad/s/sqrt(s)], q_pos [m/sqrt(s)],
            p0_bg [rad/s], sigma_zupt, sigma_lambda_default, dt [s], chi_cal,
            s_cal (L0 only).
    """

    def __init__(self, mode: str, params: dict, track: float, r: float):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.p = {k: float(params[k]) for k in TUNED_KEYS + FIXED_KEYS}
        self.chi_cal = float(params["chi_cal"])
        self.track = float(track)
        self.r = float(r)
        self.dt = self.p["dt"]
        # effective track of the odometry yaw rate
        # L0 only (D18): effective wheel-radius scale of the side speeds
        self.s_cal = float(params["s_cal"]) if mode == "L0" else 1.0
        self.track_odo = self.s_cal * self.chi_cal * self.track if mode == "L0" else self.track
        self._J = np.array([[0.5, 0.5], [-1.0 / self.track_odo, 1.0 / self.track_odo]])
        self._R_odo = np.diag([self.p["sigma_odo_v"] ** 2, self.p["sigma_odo_w"] ** 2])
        self._var_gyro = self.p["sigma_gyro"] ** 2
        self._R_zupt = np.eye(2) * self.p["sigma_zupt"] ** 2
        self._var_lam_default = self.p["sigma_lambda_default"] ** 2
        dt = self.dt
        self._q = np.array([self.p["q_pos"] ** 2 * dt, self.p["q_pos"] ** 2 * dt, 0.0,
                            self.p["q_v"] ** 2 * dt, self.p["q_w"] ** 2 * dt,
                            self.p["q_bg"] ** 2 * dt])
        self._diag = np.arange(6)
        self.reset()

    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0):
        """Start from a known pose, at rest."""
        self.x = np.array([x, y, theta, 0.0, 0.0, 0.0])
        self.P = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, self.p["p0_bg"] ** 2])

    # ------------------------------------------------------------ predict
    def predict(self, dt: float | None = None):
        dt = self.dt if dt is None else dt
        x, P = self.x, self.P
        th, v = x[2], x[3]
        c, s = math.cos(th), math.sin(th)
        x[0] += v * c * dt
        x[1] += v * s * dt
        x[2] += x[4] * dt
        a0, b0 = -v * s * dt, c * dt        # d x / d theta, d x / d v
        a1, b1 = v * c * dt, s * dt         # d y / d theta, d y / d v
        # P <- F P F^T + Q, with F = I + sparse terms
        P[0] += a0 * P[2] + b0 * P[3]
        P[1] += a1 * P[2] + b1 * P[3]
        P[2] += dt * P[4]
        P[:, 0] += a0 * P[:, 2] + b0 * P[:, 3]
        P[:, 1] += a1 * P[:, 2] + b1 * P[:, 3]
        P[:, 2] += dt * P[:, 4]
        P[self._diag, self._diag] += self._q if dt == self.dt else self._q * (dt / self.dt)

    # ------------------------------------------------------------ updates
    def update_gyro(self, meas_gyro_z: float):
        """z = omega + b_g."""
        x, P = self.x, self.P
        h = P[4] + P[5]                       # H P, with H = [0 0 0 0 1 1]
        S = h[4] + h[5] + self._var_gyro
        K = (P[:, 4] + P[:, 5]) / S
        x += K * (meas_gyro_z - x[4] - x[5])
        P -= np.outer(K, h)

    def _update_v_omega(self, z_v: float, z_w: float, R: np.ndarray):
        """z = [v, omega] with 2x2 noise covariance R."""
        x, P = self.x, self.P
        s00, s01, s11 = P[3, 3] + R[0, 0], P[3, 4] + R[0, 1], P[4, 4] + R[1, 1]
        det = s00 * s11 - s01 * s01
        Sinv = np.array([[s11, -s01], [-s01, s00]]) / det
        K = P[:, 3:5] @ Sinv
        x += K @ np.array([z_v - x[3], z_w - x[4]])
        P -= K @ P[3:5]

    def update_odom(self, w_left: float, w_right: float, cmd_left: float, cmd_right: float,
                    lambda_hat=None, sigma2=None):
        """Wheel-odometry update from the side-mean measured wheel speeds
        [rad/s]. lambda_hat = (lambda_L, lambda_R) and sigma2 = (var_L, var_R)
        come from the slip estimator; only mode L1 uses them."""
        if cmd_left == 0.0 and cmd_right == 0.0 and w_left == 0.0 and w_right == 0.0:
            self._update_v_omega(0.0, 0.0, self._R_zupt)          # standstill, both modes
            return
        r = self.r
        if self.mode == "L0":
            v_l, v_r = self.s_cal * w_left * r, self.s_cal * w_right * r
            R = self._R_odo
        else:
            if lambda_hat is None or lambda_hat[0] != lambda_hat[0]:     # no estimate yet (NaN)
                lam_l = lam_r = 0.0
                s2_l = s2_r = self._var_lam_default
            else:
                lam_l, lam_r = lambda_hat
                s2_l, s2_r = sigma2
            v_l, v_r = (1.0 - lam_l) * w_left * r, (1.0 - lam_r) * w_right * r
            J = self._J
            R = (J * np.array([(w_left * r) ** 2 * s2_l, (w_right * r) ** 2 * s2_r])) @ J.T \
                + self._R_odo                                     # J diag(var) J^T + base
        self._update_v_omega(0.5 * (v_l + v_r), (v_r - v_l) / self.track_odo, R)

    # ------------------------------------------------------------ one tick
    def step(self, sensor: dict, lambda_hat=None, sigma2=None):
        """One 100 Hz tick: predict, odometry update, gyro update.
        sensor: dict from Sensors.read() (only SENSOR_KEYS are read).
        Returns the state [x, y, theta, v, omega, b_g] (a view; copy to keep)."""
        self.predict()
        self.update_odom(0.5 * (sensor["meas_w_FL"] + sensor["meas_w_RL"]),
                         0.5 * (sensor["meas_w_FR"] + sensor["meas_w_RR"]),
                         sensor["cmd_w_left"], sensor["cmd_w_right"], lambda_hat, sigma2)
        self.update_gyro(sensor["meas_gyro_z"])
        P = self.P
        P += P.T
        P *= 0.5                                                   # keep P symmetric
        return self.x

    def run_offline(self, df, start_pose, lam=None, var=None):
        """Replay a logged run (same code path as online: step() per row).
        df: DataFrame with SENSOR_KEYS columns; start_pose (x, y, yaw);
        lam, var: (N, 2) slip estimates and variances (NaN = no estimate).
        Returns states (N, 6) and position covariances (N, 2, 2)."""
        self.reset(*start_pose)
        cols = [df[k].to_numpy(dtype=float).tolist() for k in SENSOR_KEYS]
        n = len(cols[0])
        lam_l = lam.tolist() if lam is not None else None
        var_l = var.tolist() if var is not None else None
        states, Pxy = np.empty((n, 6)), np.empty((n, 2, 2))
        for i in range(n):
            sensor = {k: c[i] for k, c in zip(SENSOR_KEYS, cols)}
            if lam_l is None:
                states[i] = self.step(sensor)
            else:
                states[i] = self.step(sensor, lam_l[i], var_l[i])
            Pxy[i] = self.P[:2, :2]
        return states, Pxy


def containment_95(states, Pxy, true_x, true_y):
    """Share of samples whose TRUE position lies inside the 95 % covariance
    ellipse of the estimate (evaluation only)."""
    ex, ey = true_x - states[:, 0], true_y - states[:, 1]
    a, b, d = Pxy[:, 0, 0], Pxy[:, 0, 1], Pxy[:, 1, 1]
    det = a * d - b * b
    m2 = (d * ex * ex - 2.0 * b * ex * ey + a * ey * ey) / det
    return float(np.mean(m2 <= CHI2_95_2DOF))
