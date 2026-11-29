"""diag_scm_flicker.py - ray-hit flicker diagnostic of SCM (step B of the patch-v2 work).

Needs the INSTRUMENTED, otherwise unmodified Chrono build
(patches/scm_flicker_diag_instrumentation.patch on tag 10.0.0; it only counts,
it does not change the simulation) given by --pychrono-path. The instrumented
SCM writes one line per simulated second to the file named by S1_SCM_DIAG_FILE.

Flicker event: a soil node is ray-hit by a body, then not hit for >= 1 step,
then hit again by the SAME body within 50 ms (this is what made patch v1 reset
kshear in the middle of a wheel pass).

Cases: single wheel at 15 N (rig of verify_scm_patch.py) and the four-wheel
in-rut case (wheelbase 0.36 m, rear offset 0, of diag_scm_shear.py).
Both runs are 0.01 s longer than in the other diagnostics so that the last full
second is written.

The Python modules of a Chrono install carry an RPATH to the conda env they
were built with, so the instrumented libraries of <prefix>/lib are preloaded
(LD_PRELOAD); the child prints which Chrono libraries are actually mapped.

Usage:  <env python> src/diag_scm_flicker.py --prefix <install prefix of the instrumented build>
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
T_STATS = 4.0
COLS = ["sec", "steps", "hit_node_steps", "contact_node_steps", "flicker_events",
        "flicker_contact_both_sides", "flicker_with_kshear", "contact_nodes_sec",
        "flickered_contact_nodes_sec", "contact_nodes_cum", "flickered_contact_nodes_cum"]


def child(case):
    """Runs one case in this process (S1_SCM_DIAG_FILE already set)."""
    import pychrono
    import pychrono.vehicle
    print("pychrono loaded from:", os.path.dirname(pychrono.__file__))
    libs = sorted({line.split()[-1] for line in open("/proc/self/maps") if "libChrono" in line})
    print("Chrono libraries mapped:", libs)
    if not os.environ["S1_SCM_DIAG_FILE"] or any(not l.startswith(os.environ["S1_PREFIX"]) for l in libs):
        raise RuntimeError("not running the instrumented libraries")
    if case == "single_wheel_15N":
        import verify_scm_patch as v
        r = v.single_wheel(pulls=[15.0], duration=v.SW["duration"] + 0.01)["15"]
    else:
        import diag_scm_shear as d
        d.DURATION += 0.01
        r = d.run_case(("wheelbase_0.36", 0.36, 0.0))
    print("RESULT " + json.dumps({"slip": r["slip"], "vx_std": r["vx_std"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--child", default=None)
    args = ap.parse_args()
    if args.child:
        child(args.child)
        return 0
    cases = ["single_wheel_15N", "four_wheel_in_rut"]
    out = {}
    prefix = str(Path(args.prefix).resolve())
    libs = sorted(str(p) for p in Path(prefix, "lib").glob("libChrono*.so"))
    with tempfile.TemporaryDirectory() as tmp:
        procs = {}
        for c in cases:
            env = dict(os.environ, OMP_NUM_THREADS="1", S1_PREFIX=prefix,
                       PYTHONPATH=os.path.join(prefix, "share", "chrono", "python"),
                       LD_PRELOAD=":".join(libs), S1_SCM_DIAG_FILE=os.path.join(tmp, c + ".txt"))
            procs[c] = subprocess.Popen([sys.executable, __file__, "--prefix", prefix,
                                         "--child", c], env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for c in cases:
            o = procs[c].communicate()[0]
            if procs[c].returncode != 0:
                raise RuntimeError(o)
            rows = [dict(zip(COLS, map(int, line.split())))
                    for line in open(os.path.join(tmp, c + ".txt"))]
            out[c] = {"stdout": o.strip().splitlines(), "rows": rows}

    for c in cases:
        rows = out[c]["rows"]
        print(f"\n{c}")
        for line in out[c]["stdout"]:
            print("  " + line)
        print(f"{'second':>7}{'steps':>7}{'hit_nodes':>11}{'contact':>9}{'flicker':>9}{'flicker':>10}"
              f"{'flicker':>10}{'contact':>10}{'of which':>10}{'share':>8}")
        print(f"{'':>7}{'':>7}{'per_step':>11}{'nodes':>9}{'events':>9}{'in contact':>10}"
              f"{'kshear!=0':>10}{'nodes':>10}{'flickered':>10}{'%':>8}")
        print(f"{'':>7}{'':>7}{'':>11}{'per_step':>9}{'per_s':>9}{'per_s':>10}{'per_s':>10}"
              f"{'in second':>10}{'':>10}{'':>8}")
        for r in rows:
            share = 100.0 * r["flickered_contact_nodes_sec"] / max(1, r["contact_nodes_sec"])
            print(f"{r['sec']:>7}{r['steps']:>7}{r['hit_node_steps'] / r['steps']:>11.1f}"
                  f"{r['contact_node_steps'] / r['steps']:>9.1f}{r['flicker_events']:>9}"
                  f"{r['flicker_contact_both_sides']:>10}{r['flicker_with_kshear']:>10}"
                  f"{r['contact_nodes_sec']:>10}{r['flickered_contact_nodes_sec']:>10}{share:>8.2f}")
        st = [r for r in rows if r["sec"] >= T_STATS]
        n_s = len(st)
        ev = sum(r["flicker_events"] for r in st)
        evc = sum(r["flicker_contact_both_sides"] for r in st)
        evk = sum(r["flicker_with_kshear"] for r in st)
        cn = sum(r["contact_nodes_sec"] for r in st)
        fn = sum(r["flickered_contact_nodes_sec"] for r in st)
        last = rows[-1]
        summ = {"seconds": n_s, "flicker_events_per_s": ev / n_s,
                "flicker_in_contact_per_s": evc / n_s, "flicker_with_kshear_per_s": evk / n_s,
                "share_contact_nodes_flickered_pct": 100.0 * fn / max(1, cn),
                "whole_run_contact_nodes": last["contact_nodes_cum"],
                "whole_run_flickered_contact_nodes": last["flickered_contact_nodes_cum"],
                "whole_run_share_pct": 100.0 * last["flickered_contact_nodes_cum"]
                / max(1, last["contact_nodes_cum"])}
        out[c]["summary"] = summ
        print(f"t >= {T_STATS:g} s ({n_s} s): flicker events {ev / n_s:.1f} /s, of which in contact "
              f"before and after the gap {evc / n_s:.1f} /s, with kshear != 0 at the re-hit "
              f"{evk / n_s:.1f} /s; share of contact nodes with a flicker (per-second sets) "
              f"{summ['share_contact_nodes_flickered_pct']:.2f} %")
        print(f"whole run: {last['flickered_contact_nodes_cum']} of {last['contact_nodes_cum']} "
              f"distinct contact nodes had at least one flicker ({summ['whole_run_share_pct']:.2f} %)")
    json.dump(out, open(ROOT / "results" / "tables" / "scm_flicker.json", "w"), indent=1)
    print("\nresults written to results/tables/scm_flicker.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
