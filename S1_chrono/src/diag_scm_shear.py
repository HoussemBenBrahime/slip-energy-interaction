"""diag_scm_shear.py - diagnostic of the SCM shear-displacement (kshear) flaw.

Straight drive on sand, 0.4 m/s, drawbar 60 N, 14 s; statistics after 4 s:
 (1) wheelbase 0.25 / 0.36 / 0.50 m  -> std of the true forward speed and the
     distance travelled per oscillation (dominant frequency of vx from an FFT
     zero-padded to 0.01 Hz resolution);
 (2) rear wheels offset 0 / 0.12 m outward (out of the front wheels' ruts)
     -> std of vx and slip.
Uses the diagnostics-only options `wheelbase` and `rear_offset` of sim_core.

Usage:  python src/diag_scm_shear.py [--json results/tables/<name>.json]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np

SOIL, SPEED, PULL, DURATION, T_STATS = "sand", 0.4, 60.0, 14.0, 4.0
SETTLE_T, RAMP_T = 0.5, 0.5
CASES = [("wheelbase_0.25", 0.25, 0.0), ("wheelbase_0.36", 0.36, 0.0),
         ("wheelbase_0.50", 0.50, 0.0), ("rear_offset_0.12", 0.36, 0.12)]
FFT_RES_HZ = 0.01


def oscillation(t, vx):
    """Dominant frequency [Hz] of vx (linear trend removed, zero-padded FFT)."""
    dt = float(t[1] - t[0])
    v = vx - np.polyval(np.polyfit(t, vx, 1), t)
    n = int(round(1.0 / (FFT_RES_HZ * dt)))
    amp = np.abs(np.fft.rfft(v, n=n)) * 2.0 / len(v)
    freq = np.fft.rfftfreq(n, d=dt)
    lo = int(np.searchsorted(freq, 0.15))            # ignore the residual trend below 0.15 Hz
    k = lo + int(np.argmax(amp[lo:]))
    return float(freq[k]), float(amp[k])


def run_case(case):
    """One straight run; returns the statistics after T_STATS."""
    from sim_core import SkidSteerSim
    name, wheelbase, rear_offset = case
    wall0 = time.time()
    sim = SkidSteerSim(SOIL, terrain_size=(10, 3), start_xy=(-4, 0),
                       wheelbase=wheelbase, rear_offset=rear_offset)
    r = sim.wheel_radius
    w_target = SPEED / r
    t, vx, om, sink = [], [], [], []
    pull_on = False
    for k in range(int(round(DURATION / sim.step))):
        ts = sim.time
        if ts < SETTLE_T:
            w = 0.0
        else:
            if not pull_on:
                sim.set_drawbar(PULL)
                pull_on = True
            w = w_target * min(1.0, (ts - SETTLE_T) / RAMP_T)
        sim.set_wheel_speeds(w, w)
        sim.advance()
        if (k + 1) % 10 == 0:
            t.append(sim.time)
            vx.append(sim.body_velocity()[0])
            om.append(float(np.mean(sim.motor_speeds())))
            sink.append(sim.wheel_sinkages())        # TRUE sinkage, order FL, RL, FR, RR
    t, vx, om, sink = np.array(t), np.array(vx), np.array(om), np.array(sink)
    sel = t > T_STATS + 1e-9
    f, amp = oscillation(t[sel], vx[sel])
    vmean = float(vx[sel].mean())
    return {"case": name, "wheelbase": wheelbase, "rear_offset": rear_offset,
            "vx_mean": vmean, "vx_std": float(vx[sel].std()),
            "slip": float(1.0 - vmean / (om[sel].mean() * r)),
            "osc_freq_hz": f, "osc_amp_ms": amp, "dist_per_osc_m": vmean / f,
            "sinkage_front_m": float(sink[sel][:, [0, 2]].mean()),
            "sinkage_rear_m": float(sink[sel][:, [1, 3]].mean()),
            "wall_s": time.time() - wall0}


def run_all():
    with mp.get_context("spawn").Pool(len(CASES)) as pool:
        return {r["case"]: r for r in pool.map(run_case, CASES)}


def print_tables(res):
    print(f"SCM shear diagnostic: {SOIL}, {SPEED} m/s, drawbar {PULL:g} N, {DURATION:g} s, "
          f"statistics for t > {T_STATS:g} s")
    print("\n(1) wheelbase (rear wheels in the front wheels' ruts)")
    print(f"{'wheelbase_m':>12}{'vx_mean':>9}{'vx_std':>9}{'slip':>8}{'osc_freq_Hz':>13}"
          f"{'osc_amp_m/s':>13}{'dist_per_osc_m':>16}{'dist/wheelbase':>16}")
    for name in ("wheelbase_0.25", "wheelbase_0.36", "wheelbase_0.50"):
        r = res[name]
        print(f"{r['wheelbase']:>12.2f}{r['vx_mean']:>9.4f}{r['vx_std']:>9.4f}{r['slip']:>8.4f}"
              f"{r['osc_freq_hz']:>13.2f}{r['osc_amp_ms']:>13.4f}{r['dist_per_osc_m']:>16.3f}"
              f"{r['dist_per_osc_m'] / r['wheelbase']:>16.2f}")
    print("\n(2) rear wheels moved outward, out of the ruts (wheelbase 0.36 m)")
    print(f"{'rear_offset_m':>14}{'vx_mean':>9}{'vx_std':>9}{'slip':>8}{'sink_front_m':>14}{'sink_rear_m':>13}")
    for name in ("wheelbase_0.36", "rear_offset_0.12"):
        r = res[name]
        print(f"{r['rear_offset']:>14.2f}{r['vx_mean']:>9.4f}{r['vx_std']:>9.4f}{r['slip']:>8.4f}"
              f"{r['sinkage_front_m']:>14.4f}{r['sinkage_rear_m']:>13.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", default=None, help="also write the results to this file")
    args = ap.parse_args()
    import pychrono
    res = run_all()
    print(f"pychrono loaded from: {os.path.dirname(pychrono.__file__)}")
    print_tables(res)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        json.dump(res, open(args.json, "w"), indent=1)
        print(f"\nresults written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
