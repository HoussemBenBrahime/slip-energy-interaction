"""controller.py - pure-pursuit path follower (identical for all conditions).

Works on the ESTIMATED pose only:
    (estimated pose, planned path) -> (v, kappa) -> wheel speed commands
through the no-slip skid-steer kinematic model with the NOMINAL track, with a
curvature limit and a wheel acceleration limit. It never sees the simulator
or any ground-truth value: its only inputs are the EKF pose estimate, the
planner's path and its own previous commands.
"""

from __future__ import annotations

import math

import numpy as np


class PurePursuit:
    """PurePursuit(cfg, track, r, dt).

    cfg: cruise_speed [m/s], lookahead [m], min_turn_radius [m],
         wheel_accel_limit [rad/s^2].  track, r: nominal track and wheel radius.
    """

    def __init__(self, cfg: dict, track: float, r: float, dt: float):
        self.v = float(cfg["cruise_speed"])
        self.lookahead = float(cfg["lookahead"])
        self.kappa_max = 1.0 / float(cfg["min_turn_radius"])
        self.dw_max = float(cfg["wheel_accel_limit"]) * dt     # max change per tick [rad/s]
        self.track, self.r = float(track), float(r)
        self.w_left = self.w_right = 0.0                       # last commands (own outputs)
        self.path = None
        self._seg = None
        self._i = 0
        self.path_dist = float("nan")                          # distance estimated pose -> path

    def set_path(self, path: np.ndarray):
        """New planned path: (N, 2) points, N >= 2, from the planner."""
        self.path = np.asarray(path, dtype=float)
        d = np.hypot(np.diff(self.path[:, 0]), np.diff(self.path[:, 1]))
        self._s = np.concatenate(([0.0], np.cumsum(d)))        # arc length of each point
        self._i = 0

    def _rate_limit(self, target, last):
        return last + max(-self.dw_max, min(self.dw_max, target - last))

    def stop(self):
        """Ramp the commands to zero (acceleration limit applies)."""
        self.w_left = self._rate_limit(0.0, self.w_left)
        self.w_right = self._rate_limit(0.0, self.w_right)
        return self.w_left, self.w_right

    def command(self, est_x: float, est_y: float, est_theta: float):
        """Wheel speed commands (w_left, w_right) [rad/s] for the ESTIMATED pose."""
        p = self.path
        # closest path point, searched forward from the previous one
        j1 = min(len(p), self._i + 200)
        d2 = (p[self._i:j1, 0] - est_x) ** 2 + (p[self._i:j1, 1] - est_y) ** 2
        k = int(np.argmin(d2))
        self._i += k
        self.path_dist = math.sqrt(float(d2[k]))
        # lookahead point: first point at least `lookahead` further along the path
        j = int(np.searchsorted(self._s, self._s[self._i] + self.lookahead))
        j = min(j, len(p) - 1)
        dx, dy = p[j, 0] - est_x, p[j, 1] - est_y
        c, s = math.cos(est_theta), math.sin(est_theta)
        lx, ly = c * dx + s * dy, -s * dx + c * dy             # target in the robot frame
        dist2 = lx * lx + ly * ly
        kappa = 2.0 * ly / dist2 if dist2 > 1e-9 else 0.0      # pure pursuit curvature
        if lx < 0.0:                                           # target behind: turn hard towards it
            kappa = math.copysign(self.kappa_max, ly if ly != 0.0 else 1.0)
        kappa = max(-self.kappa_max, min(self.kappa_max, kappa))
        yaw_rate = self.v * kappa
        # no-slip kinematic model, nominal track
        w_l = (self.v - yaw_rate * self.track / 2.0) / self.r
        w_r = (self.v + yaw_rate * self.track / 2.0) / self.r
        self.w_left = self._rate_limit(w_l, self.w_left)
        self.w_right = self._rate_limit(w_r, self.w_right)
        return self.w_left, self.w_right
