"""verify_scm_patch.py - verification of an SCM shear-reset patch.

Runs the same diagnostics with an UNPATCHED PyChrono (baseline) and a PATCHED
one, each in its own interpreter (conda env), and checks:
 (a) the unpatched build reproduces its stage-1 numbers (reference json of the
     baseline build, written before the patched build was run);
 (b) patched, rear wheels offset 0.12 m: slip within 0.01 of the unpatched
     offset-0.12 value (no rut contact -> the patch must change nothing);
 (c) patched, rear offset 0: std of vx < 0.005 m/s after 4 s (oscillation gone);
 (d) patched, rear offset 0: slip between the unpatched offset-0 value and the
     unpatched offset-0.12 value;
 (e) a single-wheel test (one wheel, no second wheel in its rut) gives the same
     slip patched vs unpatched (max |difference| < 0.002).

Defaults (decision of Houssem after the v1 failure, see docs/deviations.md):
baseline = env "chrono_src" (tag 10.0.0 built from source, same compiler and
flags as the patched build), patched = env "chrono_patched2" (patch v2).
The first verification (v1) used --unpatched-env chrono --patched-env
chrono_patched --stage1-json results/tables/scm_shear_unpatched.json.

Usage:  python src/verify_scm_patch.py [--unpatched-env E] [--patched-env E]
                                       [--stage1-json F] [--out F]
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DEFAULTS = {"unpatched": "chrono_src", "patched": "chrono_patched2",
            "stage1": "results/tables/scm_shear_chrono_src.json",
            "out": "results/tables/scm_patch_v2_verification.json"}
# single-wheel rig: quarter of the robot (31 kg / 4), quarter of the drawbar loads
SW = dict(soil="sand", omega=4.0, load_kg=7.75, pulls=[0.0, 10.0, 15.0, 20.0],
          duration=10.0, t_stats=4.0)


def env_python(env):
    """Interpreter of a conda environment (sibling of the running one)."""
    prefix = Path(sys.prefix)
    envs_dir = prefix.parent if prefix.parent.name == "envs" else prefix / "envs"
    return str(envs_dir / env / "bin" / "python")


def single_wheel(pulls=None, duration=None):
    """One driven wheel on SCM soil carrying a vertical load, with a rearward
    drawbar force. The carrier can only translate along x and z. Returns the
    slip for each drawbar force (statistics after t_stats)."""
    import numpy as np
    import pychrono as chrono
    import pychrono.vehicle as veh
    from sim_core import load_robot_config, load_soil_config
    wc = load_robot_config()["wheel"]
    r, width, m_wheel = float(wc["radius"]), float(wc["width"]), float(wc["mass"])
    soil = load_soil_config(SW["soil"])
    out = {}
    duration = SW["duration"] if duration is None else duration
    for pull in (SW["pulls"] if pulls is None else pulls):
        sysm = chrono.ChSystemSMC()
        sysm.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
        sysm.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
        x0 = -2.0
        pos = chrono.ChVector3d(x0, 0, r)
        ground = chrono.ChBody()
        ground.SetFixed(True)
        sysm.Add(ground)
        slider = chrono.ChBody()                       # moves along x only
        slider.SetMass(0.1)
        slider.SetInertiaXX(chrono.ChVector3d(1e-3, 1e-3, 1e-3))
        slider.SetPos(pos)
        sysm.Add(slider)
        carrier = chrono.ChBody()                      # moves along x and z, no rotation
        carrier.SetMass(SW["load_kg"] - m_wheel - 0.1)
        carrier.SetInertiaXX(chrono.ChVector3d(0.05, 0.05, 0.05))
        carrier.SetPos(pos)
        sysm.Add(carrier)
        wheel = chrono.ChBodyEasyCylinder(chrono.ChAxis_Y, r, width,
                                          m_wheel / (math.pi * r * r * width), True, True,
                                          chrono.ChContactMaterialSMC())
        wheel.SetPos(pos)
        sysm.Add(wheel)
        px = chrono.ChLinkLockPrismatic()              # translation along the frame's Z axis
        px.Initialize(slider, ground, chrono.ChFramed(pos, chrono.QuatFromAngleY(math.pi / 2)))
        sysm.Add(px)
        pz = chrono.ChLinkLockPrismatic()
        pz.Initialize(carrier, slider, chrono.ChFramed(pos, chrono.QUNIT))
        sysm.Add(pz)
        motor = chrono.ChLinkMotorRotationSpeed()
        motor.Initialize(wheel, carrier, chrono.ChFramed(pos, chrono.QuatFromAngleX(-math.pi / 2)))
        fun = chrono.ChFunctionConst(0.0)
        motor.SetSpeedFunction(fun)
        sysm.Add(motor)
        terrain = veh.SCMTerrain(sysm, False)
        terrain.SetSoilParameters(*[soil[k] for k in ("Kphi", "Kc", "n", "cohesion", "friction",
                                                      "janosi", "elastic_K", "damping_R")])
        terrain.Initialize(8.0, 1.0, 0.02)
        terrain.AddActiveDomain(carrier, chrono.ChVector3d(0, 0, 0), chrono.ChVector3d(0.5, 0.4, 0.5))
        acc = carrier.AddAccumulator()
        dt, t = 1e-3, 0.0
        vs, ws = [], []
        for k in range(int(round(duration / dt))):
            ramp = min(1.0, max(0.0, (t - 0.5) / 0.5))
            fun.SetConstant(SW["omega"] * ramp)
            carrier.EmptyAccumulator(acc)
            carrier.AccumulateForce(acc, chrono.ChVector3d(-pull if t >= 0.5 else 0.0, 0, 0),
                                    chrono.ChVector3d(0, 0, 0), True)
            terrain.Synchronize(t)
            terrain.Advance(dt)
            sysm.DoStepDynamics(dt)
            t += dt
            if t > SW["t_stats"] and (k + 1) % 10 == 0:
                vs.append(carrier.GetPosDt().x)
                ws.append(motor.GetMotorAngleDt())
        out[f"{pull:g}"] = {"slip": float(1.0 - np.mean(vs) / (np.mean(ws) * r)),
                            "vx_mean": float(np.mean(vs)), "vx_std": float(np.std(vs)),
                            "x_end": float(carrier.GetPos().x)}
    return out


def run_env(env_name):
    """Run both diagnostics with the interpreter of one conda environment."""
    py = env_python(env_name)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as tmp:
        f1, f2 = os.path.join(tmp, "shear.json"), os.path.join(tmp, "single.json")
        p1 = subprocess.Popen([py, str(SRC / "diag_scm_shear.py"), "--json", f1], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        p2 = subprocess.Popen([py, str(SRC / "verify_scm_patch.py"), "--single-wheel", f2], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        o1, o2 = p1.communicate()[0], p2.communicate()[0]
        if p1.returncode != 0 or p2.returncode != 0:
            raise RuntimeError(f"diagnostics failed in env '{env_name}':\n{o1}\n{o2}")
        build = subprocess.run([py, "-c", "import sys; sys.path.insert(0, r'%s'); "
                                "from logger import chrono_build_info; import json; "
                                "print(json.dumps(chrono_build_info()))" % SRC],
                               env=env, capture_output=True, text=True, check=True).stdout
        return {"shear": json.load(open(f1)), "single": json.load(open(f2)),
                "build": json.loads(build.strip().splitlines()[-1]), "stdout": o1}


def main():
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unpatched-env", default=DEFAULTS["unpatched"])
    ap.add_argument("--patched-env", default=DEFAULTS["patched"])
    ap.add_argument("--stage1-json", default=DEFAULTS["stage1"],
                    help="stage-1 numbers of the unpatched (baseline) build")
    ap.add_argument("--out", default=DEFAULTS["out"])
    args = ap.parse_args()
    ENVS = {"unpatched": args.unpatched_env, "patched": args.patched_env}
    STAGE1_JSON = (ROOT / args.stage1_json).resolve()
    stage1 = json.load(open(STAGE1_JSON))
    with ThreadPoolExecutor(2) as ex:
        res = dict(zip(ENVS, ex.map(run_env, ENVS.values())))
    U, P = res["unpatched"], res["patched"]

    for tag in ENVS:
        b = res[tag]["build"]
        print(f"{tag:<10} env '{ENVS[tag]}': chrono_build = {b['chrono_build']}, patch compiled in "
              f"= {b['chrono_patch_sha256']}, patch file of the repository = {b['patch_file_sha256']}")
    print("\nSTRAIGHT DRIVE, sand, 0.4 m/s, drawbar 60 N, statistics for t > 4 s")
    print(f"{'case':<18}{'build':<11}{'vx_mean':>9}{'vx_std':>9}{'slip':>8}{'osc_freq_Hz':>13}"
          f"{'osc_amp_m/s':>13}{'dist_per_osc_m':>16}")
    for case in ("wheelbase_0.25", "wheelbase_0.36", "wheelbase_0.50", "rear_offset_0.12"):
        for tag in ENVS:
            r = res[tag]["shear"][case]
            print(f"{case:<18}{tag:<11}{r['vx_mean']:>9.4f}{r['vx_std']:>9.4f}{r['slip']:>8.4f}"
                  f"{r['osc_freq_hz']:>13.2f}{r['osc_amp_ms']:>13.4f}{r['dist_per_osc_m']:>16.3f}")
    print(f"\nSINGLE WHEEL, {SW['soil']}, load {SW['load_kg']} kg, omega {SW['omega']} rad/s, "
          f"statistics for t > {SW['t_stats']:g} s")
    print(f"{'drawbar_N':>10}{'slip_unpatched':>16}{'slip_patched':>14}{'difference':>12}"
          f"{'vx_std_unp':>12}{'vx_std_pat':>12}")
    sw_diff = []
    for k in U["single"]:
        d = P["single"][k]["slip"] - U["single"][k]["slip"]
        sw_diff.append(abs(d))
        print(f"{k:>10}{U['single'][k]['slip']:>16.5f}{P['single'][k]['slip']:>14.5f}{d:>+12.5f}"
              f"{U['single'][k]['vx_std']:>12.5f}{P['single'][k]['vx_std']:>12.5f}")

    checks = []
    keys = ("vx_mean", "vx_std", "slip", "dist_per_osc_m")
    dmax = max(abs(U["shear"][c][k] - stage1[c][k]) for c in stage1 for k in keys)
    print(f"\n(a) unpatched build now vs stage-1 numbers ({STAGE1_JSON.relative_to(ROOT)}): "
          f"max |difference| over vx_mean, vx_std, slip, dist_per_osc = {dmax:.2e}")
    checks.append(("(a) unpatched build reproduces the stage-1 numbers",
                   dmax < 1e-9 and U["build"]["chrono_patch_sha256"] is None
                   and P["build"]["chrono_patch_sha256"] is not None
                   and P["build"]["chrono_patch_sha256"] == P["build"]["patch_file_sha256"]))
    s_u0, s_u12 = U["shear"]["wheelbase_0.36"]["slip"], U["shear"]["rear_offset_0.12"]["slip"]
    s_p0, s_p12 = P["shear"]["wheelbase_0.36"]["slip"], P["shear"]["rear_offset_0.12"]["slip"]
    print(f"(b) rear offset 0.12 m: slip unpatched {s_u12:.4f}, patched {s_p12:.4f}, "
          f"difference {s_p12 - s_u12:+.4f}")
    checks.append(("(b) patched, rear offset 0.12: slip within 0.01 of unpatched offset 0.12",
                   abs(s_p12 - s_u12) < 0.01))
    std_p0 = P["shear"]["wheelbase_0.36"]["vx_std"]
    print(f"(c) rear offset 0: vx std unpatched {U['shear']['wheelbase_0.36']['vx_std']:.4f} m/s, "
          f"patched {std_p0:.4f} m/s")
    checks.append(("(c) patched, rear offset 0: vx std < 0.005 m/s after 4 s", std_p0 < 0.005))
    print(f"(d) slip, rear offset 0: unpatched {s_u0:.4f} | patched {s_p0:.4f} | "
          f"unpatched offset 0.12: {s_u12:.4f} (patched offset 0.12: {s_p12:.4f})")
    print("    TRUE sinkage under the wheel centres [m], mean for t > 4 s (report only):")
    print(f"    {'case':<18}{'build':<11}{'slip':>8}{'sink_front':>12}{'sink_rear':>11}")
    for case in ("wheelbase_0.36", "rear_offset_0.12"):
        for tag in ENVS:
            r = res[tag]["shear"][case]
            print(f"    {case:<18}{tag:<11}{r['slip']:>8.4f}{r['sinkage_front_m']:>12.4f}"
                  f"{r['sinkage_rear_m']:>11.4f}")
    checks.append(("(d) patched, rear offset 0: slip between the unpatched offset-0 and "
                   "offset-0.12 values", min(s_u0, s_u12) < s_p0 < max(s_u0, s_u12)))
    print(f"(e) single wheel: max |slip difference| patched vs unpatched = {max(sw_diff):.5f}")
    checks.append(("(e) single-wheel test identical patched vs unpatched (max |diff| in slip < 0.002)",
                   max(sw_diff) < 0.002))

    out = (ROOT / args.out).resolve()
    json.dump({k: {kk: v[kk] for kk in ("shear", "single", "build")} for k, v in res.items()},
              open(out, "w"), indent=1)
    print(f"\nresults written to {out.relative_to(ROOT)}")
    print()
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(ok for _, ok in checks)
    print(f"\nALL CHECKS: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--single-wheel":
        json.dump(single_wheel(), open(sys.argv[2], "w"))
        sys.exit(0)
    sys.exit(main())
