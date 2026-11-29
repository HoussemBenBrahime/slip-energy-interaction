"""slip_estimator.py - slip estimator: features, model, frozen-model loader.

The estimator maps a short causal window of SENSOR data to the slip of the
left and right side and its uncertainty:

    (lambda_L, lambda_R, var_L, var_R) = f(window of meas_* and cmd_* samples)

It may use ONLY meas_* and cmd_* columns (PROJECT_CONTEXT rule 2); this is
asserted in base_features(). true_* columns appear only as training labels
(slip_labels) and in evaluation code.

Used by train_slip.py (training), verify_step4b.py (evaluation) and by later
steps through SlipEstimator (frozen model: batch `predict` or online `update`).
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from sim_core import ROOT, CONFIG_DIR

MODELS_DIR = ROOT / "models"
RATE_HZ = 100.0     # sensor rate of the logged data

# Raw sensor columns the estimator reads, and the 9 per-sample inputs built from them.
RAW_COLUMNS = ["meas_w_FL", "meas_w_RL", "meas_w_FR", "meas_w_RR",
               "meas_tau_FL", "meas_tau_RL", "meas_tau_FR", "meas_tau_RR",
               "meas_gyro_z", "meas_ax", "meas_ay", "cmd_w_left", "cmd_w_right"]
INPUT_NAMES = ["w_L", "w_R", "tau_L", "tau_R", "meas_gyro_z", "meas_ax", "meas_ay",
               "cmd_w_left", "cmd_w_right"]
N_BASE = len(INPUT_NAMES)


def load_estimator_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "estimator.yaml") as f:
        return yaml.safe_load(f)


def _assert_sensor_only(columns):
    bad = [c for c in columns if not (c.startswith("meas_") or c.startswith("cmd_"))]
    assert not bad, f"slip estimator may only use meas_* / cmd_* columns, got {bad}"
    assert not any(c.startswith("true_") for c in columns)


def base_features(data) -> np.ndarray:
    """Per-sample inputs (N, 9) from a DataFrame or dict holding RAW_COLUMNS.
    Only meas_* / cmd_* columns are read (asserted)."""
    _assert_sensor_only(RAW_COLUMNS)
    g = lambda c: np.asarray(data[c], dtype=np.float64)
    feats = np.stack([
        0.5 * (g("meas_w_FL") + g("meas_w_RL")),
        0.5 * (g("meas_w_FR") + g("meas_w_RR")),
        0.5 * (g("meas_tau_FL") + g("meas_tau_RL")),
        0.5 * (g("meas_tau_FR") + g("meas_tau_RR")),
        g("meas_gyro_z"), g("meas_ax"), g("meas_ay"),
        g("cmd_w_left"), g("cmd_w_right")], axis=-1)
    return feats.astype(np.float32)


def window_len(window_s: float) -> int:
    return int(round(window_s * RATE_HZ))


def make_windows(base: np.ndarray, n: int) -> np.ndarray:
    """Causal windows of one run. base (N, 9) -> (N - n + 1, n * 9); row i is
    the window ending at sample i + n - 1, flattened oldest -> newest."""
    v = np.lib.stride_tricks.sliding_window_view(base, n, axis=0)     # (M, 9, n)
    return np.ascontiguousarray(v.transpose(0, 2, 1)).reshape(len(v), n * base.shape[1])


def slip_labels(df, lcfg) -> np.ndarray:
    """TRAINING LABELS (N, 2): true_slip_left/right smoothed with a centred
    moving average and clipped. NaN where the label is not usable (label_valid
    False, or the smoothing window touches an undefined slip)."""
    k = int(round(float(lcfg["smooth_s"]) * RATE_HZ))
    k += (k + 1) % 2                                  # odd length -> centred (0.1 s -> 11)
    out = []
    for col in ("true_slip_left", "true_slip_right"):
        s = df[col].rolling(k, center=True, min_periods=k).mean()
        out.append(s.clip(*[float(v) for v in lcfg["clip"]]).to_numpy())
    y = np.stack(out, axis=1)
    y[~df["label_valid"].to_numpy(dtype=bool)] = np.nan
    return y.astype(np.float32)


class SlipMLP(torch.nn.Module):
    """MLP: n_in -> hidden (GELU) -> 4 outputs [mu_L, mu_R, logvar_L, logvar_R]."""

    def __init__(self, n_in, hidden=(64, 64), logvar_clamp=(-12.0, 4.0)):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.GELU()]
            prev = h
        layers.append(torch.nn.Linear(prev, 4))
        self.net = torch.nn.Sequential(*layers)
        self.logvar_clamp = tuple(float(v) for v in logvar_clamp)

    def forward(self, x):
        out = self.net(x)
        return out[:, :2], out[:, 2:].clamp(*self.logvar_clamp)


def gaussian_nll(mu, logvar, y):
    """Per-element Gaussian negative log-likelihood (including 0.5 log 2 pi)."""
    return 0.5 * (logvar + (y - mu) ** 2 / torch.exp(logvar) + float(np.log(2.0 * np.pi)))


def sha256_of_list(items) -> str:
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


class SlipEstimator:
    """Frozen slip estimator loaded from models/slip_mlp_<version>.pt / .json.

    predict(X)   : batch of flattened RAW windows (B, n*9) -> (mu (B,2), var (B,2))
    update(meas) : online use, one Sensors.read() dict per tick; returns
                   (lambda_L, lambda_R, var_L, var_R), or None until the window
                   is full. Only meas_* / cmd_* entries of the dict are read.
    """

    def __init__(self, version: str = "v1", models_dir: Path | None = None):
        d = models_dir or MODELS_DIR
        self.info = json.load(open(d / f"slip_mlp_{version}.json"))
        _assert_sensor_only(self.info["raw_columns"])
        assert self.info["raw_columns"] == RAW_COLUMNS and self.info["input_names"] == INPUT_NAMES
        self.window_s = float(self.info["window_s"])
        self.n = int(self.info["window_samples"])
        self.mean = np.asarray(self.info["norm_mean"], dtype=np.float32)
        self.std = np.asarray(self.info["norm_std"], dtype=np.float32)
        self.model = SlipMLP(self.n * N_BASE, self.info["hidden"], self.info["logvar_clamp"])
        self.model.load_state_dict(torch.load(d / f"slip_mlp_{version}.pt", weights_only=True))
        self.model.eval()
        self._mean_t = torch.from_numpy(self.mean)
        self._std_t = torch.from_numpy(self.std)
        self._buf = deque(maxlen=self.n)

    @torch.no_grad()
    def predict(self, X: np.ndarray):
        x = (torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)) - self._mean_t) / self._std_t
        mu, logvar = self.model(x)
        return mu.numpy(), torch.exp(logvar).numpy()

    def reset(self):
        self._buf.clear()

    @torch.no_grad()
    def update(self, meas: dict):
        self._buf.append((
            0.5 * (meas["meas_w_FL"] + meas["meas_w_RL"]),
            0.5 * (meas["meas_w_FR"] + meas["meas_w_RR"]),
            0.5 * (meas["meas_tau_FL"] + meas["meas_tau_RL"]),
            0.5 * (meas["meas_tau_FR"] + meas["meas_tau_RR"]),
            meas["meas_gyro_z"], meas["meas_ax"], meas["meas_ay"],
            meas["cmd_w_left"], meas["cmd_w_right"]))
        if len(self._buf) < self.n:
            return None
        x = torch.tensor(self._buf, dtype=torch.float32).reshape(1, -1)
        mu, logvar = self.model((x - self._mean_t) / self._std_t)
        var = torch.exp(logvar)
        return float(mu[0, 0]), float(mu[0, 1]), float(var[0, 0]), float(var[0, 1])


def slip_series(df, est: "SlipEstimator"):
    """Slip estimates for every row of a logged run, computed exactly as
    online: one est.update() per row. Returns lam (N, 2) and var (N, 2);
    rows before the window is full are NaN."""
    cols = [df[c].to_numpy(dtype=float).tolist() for c in RAW_COLUMNS]
    n = len(cols[0])
    lam, var = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    est.reset()
    for i in range(n):
        out = est.update({c: v[i] for c, v in zip(RAW_COLUMNS, cols)})
        if out is not None:
            lam[i], var[i] = out[:2], out[2:]
    est.reset()
    return lam, var
