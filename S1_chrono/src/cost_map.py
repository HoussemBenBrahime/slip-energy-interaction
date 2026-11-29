"""cost_map.py - P1's energy cost map: prior soil map + online learning.

    cm = CostMap(prior_map, energy_model, drawbar_F, v_cruise, cells, wheel_radius)
    cm.add_sample(inputs)        every 100 Hz tick while driving
    cost = cm.cost()             (nx, ny) learned cost per metre [J/m]
    cost = cm.planning_cost()    the same after the footprint dilation (D20):
                                 this is what the planner gets

Grid: the planner grid (0.25 m, configs/cost_map.yaml; cells = arrays of the
cell-centre coordinates from GridPlanner.cell_centres()).

Prior cost of a cell
    energy_model.energy_per_metre(prior_soil(cell), lambda_prior[soil],
                                  kappa = 0, F = drawbar_F, v = v_cruise)
prior_soil comes from the PRIOR soil map (background + MAPPED patches of the
field; a real farm map is imperfect, so a field may contain patches that the
prior map does not know). lambda_prior[soil] = median slip estimate of the
soil on the fit windows of the energy model (models/energy_<version>.json,
key "median_lambda_hat").

Online update, every `window_s` (1 s) of driving, never during the standstill:
    o = mean(P_meas) / (mean(v_wheel) * (1 - mean(lambda_hat)))      [J/m]
        P_meas  = sum over wheels max(0, meas_tau * meas_w) + P_static
        v_wheel = wheel_radius * mean measured wheel speed
    placed at the ESTIMATED position at the window midpoint; every cell within
    `radius` (1.0 m) gets the weight w = exp(-d^2 / (2 * sigma^2)), sigma = 0.5 m;
    cell cost = (n0 * prior + sum(w * o)) / (n0 + sum(w)),  n0 = 3.
These parameters are FIXED (decided in step 7b) and must not be tuned later.

Robot footprint (D20): the planner plans the robot CENTRE, but the wheels are
up to half a robot width away. planning_cost() therefore gives every cell the
MAXIMUM cost of the cells whose centres lie within `footprint_half_width`
(0.30 m) of it. The learned map itself is not changed by this.

Inputs: only measured values (meas_*), commands (cmd_*) and estimates (est_*:
estimated pose, lambda_hat) - asserted on every sample. The cost map never
receives the simulator object or any ground-truth value. The measured outcome
energy of a run is never used here.
"""

from __future__ import annotations

import math

import numpy as np
import yaml

from sim_core import CONFIG_DIR

ALLOWED_PREFIXES = ("meas_", "cmd_", "est_")
_WHEELS = ("FL", "RL", "FR", "RR")


def load_cost_map_config():
    with open(CONFIG_DIR / "cost_map.yaml") as f:
        return yaml.safe_load(f)


class PriorMap:
    """Prior soil map: background soil + the MAPPED rectangular patches
    (x_min, x_max, y_min, y_max, soil). If patches overlap, the first wins."""

    def __init__(self, background: str, patches):
        self.background = str(background)
        self.patches = [tuple(p) for p in patches]

    @classmethod
    def from_field(cls, field_cfg: dict):
        """From load_field_config(): uses 'prior_patches' (patches with
        mapped: false in configs/field.yaml are not in the prior map)."""
        return cls(field_cfg["background"], field_cfg["prior_patches"])

    def soil_grid(self, X, Y):
        """Array of soil names, one per cell centre."""
        soil = np.full(X.shape, self.background, dtype=object)
        for x0, x1, y0, y1, name in reversed(self.patches):
            soil[(X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)] = name
        return soil


class CostMap:
    def __init__(self, prior_map: PriorMap, energy_model, drawbar_F: float, v_cruise: float,
                 cells, wheel_radius: float, cfg: dict | None = None):
        cfg = cfg or load_cost_map_config()
        self.X, self.Y = cells
        self.res = float(cfg["grid"])
        assert abs(float(self.X[1, 0] - self.X[0, 0]) - self.res) < 1e-9, "planner grid != cost-map grid"
        self.window_n = int(round(float(cfg["window_s"]) * float(cfg["rate_hz"])))
        self.radius, self.sigma, self.n0 = float(cfg["radius"]), float(cfg["sigma"]), float(cfg["n0"])
        self.v_min, self.one_minus_lambda_min = float(cfg["v_min"]), float(cfg["one_minus_lambda_min"])
        self.r, self.p_static = float(wheel_radius), float(energy_model.p_static)
        self.drawbar_F, self.v_cruise = float(drawbar_F), float(v_cruise)
        self.lambda_prior = dict(energy_model.lambda_prior)
        # prior cost per cell
        self.prior_soil = prior_map.soil_grid(self.X, self.Y)
        self.prior_cost_by_soil = {
            s: float(energy_model.energy_per_metre(s, self.lambda_prior[s], 0.0, self.drawbar_F,
                                                   self.v_cruise))
            for s in sorted(set(self.prior_soil.ravel().tolist()))}
        self.prior = np.empty(self.X.shape)
        for s, c in self.prior_cost_by_soil.items():
            self.prior[self.prior_soil == s] = c
        self.sum_w = np.zeros(self.X.shape)
        self.sum_wo = np.zeros(self.X.shape)
        self.observations = []            # (est_x, est_y, o) of every update
        # D20: cell offsets inside the footprint disc
        hw = float(cfg["footprint_half_width"])
        k = int(math.floor(hw / self.res + 1e-9))
        self._offsets = [(di, dj) for di in range(-k, k + 1) for dj in range(-k, k + 1)
                         if math.hypot(di, dj) * self.res <= hw + 1e-9]
        self.n_skipped = 0
        self._buf = []

    def cost(self):
        """Current cost per metre of every cell [J/m]."""
        return (self.n0 * self.prior + self.sum_wo) / (self.n0 + self.sum_w)

    def planning_cost(self):
        """cost() with the footprint dilation (D20): maximum over the cells
        within footprint_half_width. This is the planner's cost map."""
        c = self.cost()
        nx, ny = c.shape
        out = c.copy()
        for di, dj in self._offsets:
            i0, i1 = max(0, di), min(nx, nx + di)
            j0, j1 = max(0, dj), min(ny, ny + dj)
            np.maximum(out[i0 - di:i1 - di, j0 - dj:j1 - dj], c[i0:i1, j0:j1],
                       out=out[i0 - di:i1 - di, j0 - dj:j1 - dj])
        return out

    def add_sample(self, inputs: dict):
        """One 100 Hz tick of driving. inputs: the sensor dict (meas_*, cmd_*)
        plus est_x, est_y, est_lambda_L, est_lambda_R. Returns the observation
        o [J/m] when a window was completed and used, else None."""
        bad = [k for k in inputs if not k.startswith(ALLOWED_PREFIXES)]
        assert not bad, f"cost map would receive forbidden inputs: {bad}"
        p = self.p_static
        w_sum = 0.0
        for n in _WHEELS:
            w = inputs[f"meas_w_{n}"]
            p += max(0.0, inputs[f"meas_tau_{n}"] * w)
            w_sum += w
        self._buf.append((p, self.r * 0.25 * w_sum,
                          0.5 * (inputs["est_lambda_L"] + inputs["est_lambda_R"]),
                          inputs["est_x"], inputs["est_y"]))
        if len(self._buf) < self.window_n:
            return None
        b = np.array(self._buf)
        self._buf = []
        p_mean, v_mean, lam = float(b[:, 0].mean()), float(b[:, 1].mean()), float(b[:, 2].mean())
        if not (lam == lam) or v_mean < self.v_min or (1.0 - lam) < self.one_minus_lambda_min:
            self.n_skipped += 1
            return None
        o = p_mean / (v_mean * (1.0 - lam))
        x, y = float(b[self.window_n // 2, 3]), float(b[self.window_n // 2, 4])   # window midpoint
        self._update(x, y, o)
        return o

    def _update(self, x: float, y: float, o: float):
        d2 = (self.X - x) ** 2 + (self.Y - y) ** 2
        w = np.where(d2 <= self.radius ** 2, np.exp(-d2 / (2.0 * self.sigma ** 2)), 0.0)
        self.sum_w += w
        self.sum_wo += w * o
        self.observations.append((x, y, o))
