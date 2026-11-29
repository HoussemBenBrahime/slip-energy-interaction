"""diag_scm_builds.py - build effect vs patch effect (step A of the patch-v2 work).

Runs the single-wheel test (0, 10, 15, 20 N) and the four-wheel cases of
verify_scm_patch.py with several PyChrono builds, each in its own conda env:
  chrono          conda package 10.0.0
  chrono_src      tag 10.0.0 built from source, unmodified, same compiler/flags
                  as the patched builds
  chrono_patched  chrono_src + patches/scm_kshear_reset.patch (v1)
The difference chrono_src - chrono is the BUILD effect; the difference
chrono_patched - chrono_src is the PATCH (v1) effect.
Writes results/tables/scm_build_comparison.json and, for chrono_src, the
stage-1 reference results/tables/scm_shear_chrono_src.json used by
verify_scm_patch.py check (a).

Usage:  python src/diag_scm_builds.py [env ...]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from verify_scm_patch import ROOT, SW, run_env

ENVS = ["chrono", "chrono_src", "chrono_patched"]
CASES = ("wheelbase_0.25", "wheelbase_0.36", "wheelbase_0.50", "rear_offset_0.12")


def main():
    envs = sys.argv[1:] or ENVS
    with ThreadPoolExecutor(len(envs)) as ex:
        res = dict(zip(envs, ex.map(run_env, envs)))
    for e in envs:
        b = res[e]["build"]
        print(f"env {e:<16} chrono_build = {b['chrono_build']}, patch compiled in = "
              f"{b['chrono_patch_sha256']}")

    print(f"\nSINGLE WHEEL, {SW['soil']}, load {SW['load_kg']} kg, omega {SW['omega']} rad/s, "
          f"statistics for t > {SW['t_stats']:g} s: slip")
    print(f"{'drawbar_N':>10}" + "".join(f"{e:>16}" for e in envs))
    for k in res[envs[0]]["single"]:
        print(f"{k:>10}" + "".join(f"{res[e]['single'][k]['slip']:>16.5f}" for e in envs))
    if all(e in res for e in ENVS):
        print("\nsingle wheel, slip differences:")
        print(f"{'drawbar_N':>10}{'BUILD effect':>16}{'PATCH v1 effect':>18}{'total':>12}")
        print(f"{'':>10}{'src - conda':>16}{'patched - src':>18}{'patched - conda':>17}")
        for k in res["chrono"]["single"]:
            c, s, p = (res[e]["single"][k]["slip"] for e in ENVS)
            print(f"{k:>10}{s - c:>+16.5f}{p - s:>+18.5f}{p - c:>+17.5f}")

    print("\nFOUR WHEELS, straight drive, sand, 0.4 m/s, drawbar 60 N, statistics for t > 4 s")
    print(f"{'case':<18}{'env':<16}{'vx_mean':>9}{'vx_std':>9}{'slip':>8}{'osc_freq_Hz':>13}"
          f"{'dist_per_osc_m':>16}{'sink_front_m':>14}{'sink_rear_m':>13}")
    for case in CASES:
        for e in envs:
            r = res[e]["shear"][case]
            print(f"{case:<18}{e:<16}{r['vx_mean']:>9.4f}{r['vx_std']:>9.4f}{r['slip']:>8.4f}"
                  f"{r['osc_freq_hz']:>13.2f}{r['dist_per_osc_m']:>16.3f}"
                  f"{r['sinkage_front_m']:>14.4f}{r['sinkage_rear_m']:>13.4f}")
    if all(e in res for e in ENVS):
        print("\nfour wheels, slip differences:")
        print(f"{'case':<18}{'BUILD (src - conda)':>21}{'PATCH v1 (patched - src)':>26}")
        for case in CASES:
            c, s, p = (res[e]["shear"][case]["slip"] for e in ENVS)
            print(f"{case:<18}{s - c:>+21.5f}{p - s:>+26.5f}")

    tables = ROOT / "results" / "tables"
    json.dump({e: {k: res[e][k] for k in ("shear", "single", "build")} for e in envs},
              open(tables / "scm_build_comparison.json", "w"), indent=1)
    print("\nresults written to results/tables/scm_build_comparison.json")
    if "chrono_src" in res:
        json.dump(res["chrono_src"]["shear"], open(tables / "scm_shear_chrono_src.json", "w"), indent=1)
        print("stage-1 reference of the baseline build written to "
              "results/tables/scm_shear_chrono_src.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
