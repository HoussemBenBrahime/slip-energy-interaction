"""diag_step1_steady.py - Step 1b diagnostic: does the forward speed settle?

Runs step1_straight.py for sand and wet at pull 40 N, speed 0.5 m/s, 12 s
(default step / grid), then from the logged CSVs:
  * true forward speed averaged in 0.5 s windows over the driving phase,
  * mean and std of the instantaneous slip (100 Hz samples) over the last 6 s,
  * linear drift of the speed over the last 6 s,
  * dominant oscillation period of the speed (FFT, constant-speed phase),
  * figure results/figures/step1_speed_vs_time.png.

Usage:  python src/diag_step1_steady.py
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sim_core import ROOT, load_robot_config
from step1_straight import SETTLE_T, RAMP_T

SRC = Path(__file__).resolve().parent
SOILS = ["sand", "wet"]
PULL, SPEED, DURATION, TAG = 40, 0.5, 12, "steady"
WIN = 0.5      # s, averaging window
LAST = 6.0     # s, slip statistics window


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1")
    procs = {s: subprocess.Popen(
        [sys.executable, str(SRC / "step1_straight.py"), "--soil", s,
         "--pull", str(PULL), "--speed", str(SPEED), "--duration", str(DURATION),
         "--tag", TAG], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True) for s in SOILS}
    for s, p in procs.items():
        out, _ = p.communicate()
        if p.returncode != 0:
            print(f"RUN FAILED: {s}\n{out}")
            return 1

    r = float(load_robot_config()["wheel"]["radius"])
    data = {s: pd.read_csv(ROOT / "data" / "step1" / f"straight_{s}_pull{PULL}_{TAG}.csv")
            for s in SOILS}

    print(f"Steadiness check: pull {PULL} N, speed command {SPEED} m/s, duration {DURATION} s")
    print(f"\nTrue forward speed vx [m/s], mean over {WIN} s windows (driving phase)")
    print(f"{'window_s':<14}" + "".join(f"{s:>10}" for s in SOILS))
    edges = np.arange(SETTLE_T, DURATION - 1e-9, WIN)
    for a in edges:
        cells = ""
        for s in SOILS:
            d = data[s]
            cells += f"{d.vx[(d.t > a + 1e-9) & (d.t <= a + WIN + 1e-9)].mean():>10.4f}"
        print(f"{a:5.1f} -{a + WIN:5.1f}  " + cells)

    print(f"\nStatistics over the last {LAST:g} s (100 Hz samples)")
    print(f"{'soil':<6}{'slip_mean':>10}{'slip_std':>10}{'vx_mean':>9}{'vx_std':>8}"
          f"{'vx_min':>8}{'vx_max':>8}{'drift_m/s2':>12}{'std_of_0.5s_means':>19}")
    for s in SOILS:
        d = data[s]
        e = d[d.t > DURATION - LAST + 1e-9]
        w = e[["w_FL", "w_RL", "w_FR", "w_RR"]].mean(axis=1)
        slip = 1.0 - e.vx / (w * r)
        drift = np.polyfit(e.t, e.vx, 1)[0]
        wm = [e.vx[(e.t > a + 1e-9) & (e.t <= a + WIN + 1e-9)].mean()
              for a in np.arange(DURATION - LAST, DURATION - 1e-9, WIN)]
        print(f"{s:<6}{slip.mean():>10.4f}{slip.std():>10.4f}{e.vx.mean():>9.4f}"
              f"{e.vx.std():>8.4f}{e.vx.min():>8.4f}{e.vx.max():>8.4f}{drift:>12.5f}"
              f"{np.std(wm):>19.4f}")

    t0 = SETTLE_T + RAMP_T + 1.0   # skip the start-up transient
    print(f"\nOscillation of vx (FFT of linearly detrended vx, t > {t0:g} s): 3 strongest periods")
    print(f"{'soil':<6}{'period_s':>10}{'freq_Hz':>9}{'amplitude_m/s':>15}{'distance_per_period_m':>23}")
    for s in SOILS:
        d = data[s]
        e = d[d.t > t0 + 1e-9]
        t, v = e.t.to_numpy(), e.vx.to_numpy()
        v = v - np.polyval(np.polyfit(t, v, 1), t)
        amp = 2.0 * np.abs(np.fft.rfft(v)) / len(v)
        freq = np.fft.rfftfreq(len(v), d=t[1] - t[0])
        for i in np.argsort(amp[1:])[::-1][:3] + 1:
            print(f"{s:<6}{1 / freq[i]:>10.3f}{freq[i]:>9.3f}{amp[i]:>15.4f}"
                  f"{e.vx.mean() / freq[i]:>23.3f}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for s in SOILS:
        ax.plot(data[s].t, data[s].vx, lw=1.0, label=f"{s} (true vx)")
    ax.axhline(SPEED, color="k", ls="--", lw=1.0, label=f"command {SPEED} m/s (omega*r)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("forward speed [m/s]")
    ax.set_title(f"Step 1: true forward speed, drawbar pull {PULL} N")
    ax.grid(alpha=0.3)
    ax.legend()
    out = ROOT / "results" / "figures" / "step1_speed_vs_time.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"\nfigure: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
