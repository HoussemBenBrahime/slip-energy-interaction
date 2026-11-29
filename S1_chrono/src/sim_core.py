"""sim_core.py - shared simulation core for paper S1 (reused by every step).

Builds a small 4-wheel skid-steer robot on Project Chrono SCM deformable soil.

Conventions
-----------
* World frame: Z up, robot drives along +X at yaw = 0, +Y is the robot's left.
* Wheel order everywhere: FL, RL, FR, RR  (indices 0,1 = left; 2,3 = right).
* Positive wheel speed (rad/s) drives the robot forward.
* All robot / soil parameters come from configs/robot.yaml and configs/soils.yaml.
* Optional position-dependent soil (background + rectangular patches) comes
  from configs/field.yaml (argument field=...).

Ground truth vs. sensors (PROJECT_CONTEXT rule 2)
-------------------------------------------------
pose(), body_velocity() and sinkage() return TRUE simulator values. They are
for logging and evaluation only and must never be fed to the estimator, EKF or
planner. motor_speeds() and motor_torques() are the noise-free quantities a
real robot can measure (encoders, motor currents); sensor noise is added in a
later step, outside this file.

Measured energy
---------------
energy_motor  = sum over 4 motors of  integral max(0, tau * omega) dt   [J]
energy_static = static_power * time                                      [J]
Both are integrated inside advance().
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import yaml
import pychrono as chrono
import pychrono.vehicle as veh

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"

WHEEL_NAMES = ("FL", "RL", "FR", "RR")

SOIL_KEYS = ("Kphi", "Kc", "n", "cohesion", "friction", "janosi",
             "elastic_K", "damping_R")


def load_robot_config(path: Path | None = None) -> dict:
    """Read configs/robot.yaml."""
    with open(path or CONFIG_DIR / "robot.yaml") as f:
        return yaml.safe_load(f)


def load_run_config(path: Path | None = None) -> dict:
    """Read configs/run.yaml (run settings shared by all run scripts,
    e.g. standstill_s)."""
    with open(path or CONFIG_DIR / "run.yaml") as f:
        return yaml.safe_load(f)


def load_soil_config(soil_name: str, path: Path | None = None) -> dict:
    """Read one soil from configs/soils.yaml; numeric values converted with
    float() (PyYAML reads e.g. 1515.04e3 as a string)."""
    with open(path or CONFIG_DIR / "soils.yaml") as f:
        soils = yaml.safe_load(f)
    if soil_name not in soils:
        raise KeyError(f"Unknown soil '{soil_name}'. Available: {sorted(soils)}")
    raw = soils[soil_name]
    soil = {k: float(raw[k]) for k in SOIL_KEYS}
    soil["source"] = str(raw.get("source", ""))
    return soil


def load_field_config(field_name: str, path: Path | None = None) -> dict:
    """Read one field from configs/field.yaml. Returns a dict with keys
    'background' (soil name), 'size' (size_x, size_y), 'patches' (list of
    (x_min, x_max, y_min, y_max, soil_name): the TRUE soil of the simulation)
    and 'prior_patches' (the patches that are in the PRIOR soil map given to
    planner P1: all patches except those marked `mapped: false`). Fields are
    centred at (0, 0)."""
    with open(path or CONFIG_DIR / "field.yaml") as f:
        fields = yaml.safe_load(f)
    if field_name not in fields:
        raise KeyError(f"Unknown field '{field_name}'. Available: {sorted(fields)}")
    raw = fields[field_name]
    patches = [(float(p["x_min"]), float(p["x_max"]), float(p["y_min"]),
                float(p["y_max"]), str(p["soil"])) for p in raw.get("patches") or []]
    return {"background": str(raw["background"]),
            "size": (float(raw["size"][0]), float(raw["size"][1])),
            "patches": patches,
            "prior_patches": [q for q, p in zip(patches, raw.get("patches") or [])
                              if p.get("mapped", True)]}


class FieldSoil(veh.SoilParametersCallback):
    """SCM callback for position-dependent soil (PyChrono 10 pattern).

    lookup(x, y) -> list of 8 floats in the order of SOIL_KEYS. SCM calls
    Set() with the node location (terrain frame = world x, y here) and eight
    raw 'double *' pointers that are written through ctypes."""

    def __init__(self, lookup):
        super().__init__()
        self.lookup = lookup

    def Set(self, loc, *ptrs):
        for p, v in zip(ptrs, self.lookup(loc.x, loc.y)):
            ctypes.c_double.from_address(int(p)).value = v


class SkidSteerSim:
    """4-wheel skid-steer robot on SCM soil.

    Parameters
    ----------
    soil_name    : key in configs/soils.yaml ("firm", "sand", "wet"). Uniform
                   soil when field is None. With a field it may be None; if
                   given it must equal the field's background soil.
    step         : integration time step [s].
    grid         : SCM grid spacing [m].
    terrain_size : (size_x, size_y) of the soil patch [m], centred on the origin.
    start_xy     : initial (x, y) of the chassis centre [m].
    start_yaw    : initial heading [rad].
    field        : optional key in configs/field.yaml, or a field dict with the
                   keys of load_field_config() plus 'name' (generated fields,
                   src/field_gen.py). The soil then depends on
                   position (background + rectangular patches) and the
                   terrain size is taken from the field, not from terrain_size.
    """

    def __init__(self, soil_name: str, step: float = 1e-3, grid: float = 0.02,
                 terrain_size=(8, 3), start_xy=(-3, 0), start_yaw: float = 0.0,
                 field: str | None = None,
                 wheelbase: float | None = None, rear_offset: float = 0.0,
                 rigid_ground: bool = False):
        # rigid_ground: DIAGNOSTICS ONLY (src/diag_drift.py, D21a): no SCM soil;
        # the wheels roll on a fixed flat rigid box (SMC contact, default material).
        # wheelbase / rear_offset: DIAGNOSTICS ONLY (src/diag_scm_shear.py,
        # src/verify_scm_patch.py). wheelbase overrides configs/robot.yaml;
        # rear_offset [m] moves both rear wheels outward (away from the centre
        # line) so that they do not roll in the ruts of the front wheels.
        # Every other script leaves the defaults (None, 0.0).
        if isinstance(field, dict):
            self.field_name, self.field = str(field["name"]), field
        else:
            self.field_name = field
            self.field = load_field_config(field) if field is not None else None
        if self.field is not None:
            if soil_name is not None and soil_name != self.field["background"]:
                raise ValueError(
                    f"soil_name '{soil_name}' differs from the background soil "
                    f"'{self.field['background']}' of field '{self.field_name}'")
            soil_name = self.field["background"]
            terrain_size = self.field["size"]
            # headland (generated fields, D22): background soil simulated beyond the
            # field, hx beyond each end in x and hy on each side in y. The field
            # itself (patches, planner area) keeps its size.
            hx, hy = self.field.get("headland", (0.0, 0.0))
            terrain_size = (float(terrain_size[0]) + 2.0 * float(hx), float(terrain_size[1]) + 2.0 * float(hy))
        self.terrain_size = (float(terrain_size[0]), float(terrain_size[1]))
        self.soil_name = soil_name
        self.step = float(step)
        self.grid = float(grid)
        self.robot = load_robot_config()
        self.soil = load_soil_config(soil_name)

        rc, wc = self.robot["chassis"], self.robot["wheel"]
        self.wheel_radius = float(wc["radius"])
        self.wheel_width = float(wc["width"])
        self.wheelbase = float(self.robot["wheelbase"]) if wheelbase is None else float(wheelbase)
        self.rear_offset = float(rear_offset)
        self.track = float(self.robot["track"])
        self.max_wheel_speed = float(self.robot["max_wheel_speed"])
        self.static_power = float(self.robot["static_power"])
        # Default drawbar load of the towed implement [N] (configs/robot.yaml).
        self.default_drawbar_N = float(self.robot["implement"]["drawbar_N"])
        self.drawbar_N = 0.0       # drawbar load currently applied [N]
        self.cmd_w_left = 0.0      # last commanded (clipped) wheel speeds [rad/s]
        self.cmd_w_right = 0.0

        self.time = 0.0
        self.energy_motor = 0.0    # J, sum of positive mechanical motor work
        self.energy_static = 0.0   # J, static (electronics) power * time

        # ---------------------------------------------------------- system
        self.sys = chrono.ChSystemSMC()
        self.sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
        self.sys.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))

        # ---------------------------------------------------------- chassis
        # Rigid box inertia, no collision shape (SCM only sees the wheels).
        r = self.wheel_radius
        com_dz = float(rc["com_above_axle"])
        lx, ly, lz, m = (float(rc[k]) for k in ("length", "width", "height", "mass"))
        rot = chrono.QuatFromAngleZ(start_yaw)
        # Wheels start just touching the undeformed soil surface (z = 0).
        origin = chrono.ChVector3d(start_xy[0], start_xy[1], r + com_dz)
        frame0 = chrono.ChFramed(origin, rot)

        self.chassis = chrono.ChBody()
        self.chassis.SetMass(m)
        self.chassis.SetInertiaXX(chrono.ChVector3d(
            m / 12.0 * (ly**2 + lz**2),
            m / 12.0 * (lx**2 + lz**2),
            m / 12.0 * (lx**2 + ly**2)))
        self.chassis.SetPos(origin)
        self.chassis.SetRot(rot)
        self.sys.Add(self.chassis)

        # ---------------------------------------------------------- wheels + motors
        density = float(wc["mass"]) / (math.pi * r**2 * self.wheel_width)
        hx, hy = self.wheelbase / 2.0, self.track / 2.0
        ro = self.rear_offset
        local_pos = {"FL": (+hx, +hy), "RL": (-hx, +hy + ro),
                     "FR": (+hx, -hy), "RR": (-hx, -hy - ro)}
        # Motor rotates about its frame Z axis; put Z along the axle (+Y) so a
        # positive speed drives the robot towards +X.
        motor_rot = rot * chrono.QuatFromAngleX(-math.pi / 2.0)

        self.wheels, self.motors, self._speed_funs = [], [], []
        for name in WHEEL_NAMES:
            px, py = local_pos[name]
            pos = frame0.TransformPointLocalToParent(chrono.ChVector3d(px, py, -com_dz))
            wheel = chrono.ChBodyEasyCylinder(
                chrono.ChAxis_Y, r, self.wheel_width, density, True, True,
                chrono.ChContactMaterialSMC())
            wheel.SetPos(pos)
            wheel.SetRot(rot)
            self.sys.Add(wheel)

            motor = chrono.ChLinkMotorRotationSpeed()
            motor.Initialize(wheel, self.chassis, chrono.ChFramed(pos, motor_rot))
            fun = chrono.ChFunctionConst(0.0)
            motor.SetSpeedFunction(fun)
            self.sys.Add(motor)

            self.wheels.append(wheel)
            self.motors.append(motor)
            self._speed_funs.append(fun)

        # ---------------------------------------------------------- SCM soil
        s = self.soil
        self.rigid_ground = bool(rigid_ground)
        if self.rigid_ground:
            self.terrain = None
            ground = chrono.ChBodyEasyBox(float(terrain_size[0]), float(terrain_size[1]), 0.2,
                                          1000.0, False, True, chrono.ChContactMaterialSMC())
            ground.SetPos(chrono.ChVector3d(0, 0, -0.1))        # top face at z = 0
            ground.SetFixed(True)
            self.sys.Add(ground)
            self._ground = ground
            self._acc = self.chassis.AddAccumulator()
            self._ext_force = chrono.ChVector3d(0, 0, 0)
            self._ext_point = chrono.ChVector3d(0, 0, 0)
            return
        self.terrain = veh.SCMTerrain(self.sys, False)
        self.terrain.SetSoilParameters(
            s["Kphi"], s["Kc"], s["n"], s["cohesion"], s["friction"],
            s["janosi"], s["elastic_K"], s["damping_R"])
        if self.field is not None:
            # Position-dependent soil. Parameter lists are prepared once; the
            # callback only does the rectangle test.
            names = {self.soil_name} | {p[4] for p in self.field["patches"]}
            self._soil_values = {
                nm: [load_soil_config(nm)[k] for k in SOIL_KEYS] for nm in names}
            self._soil_cb = FieldSoil(
                lambda x, y: self._soil_values[self.soil_at(x, y)])
            self.terrain.RegisterSoilParametersCallback(self._soil_cb)
        self.terrain.Initialize(float(terrain_size[0]), float(terrain_size[1]), self.grid)
        # Active domain following the chassis: only soil near the robot is
        # ray-cast. Box covers all four wheels with a margin.
        margin = 0.15
        self.terrain.AddActiveDomain(
            self.chassis,
            chrono.ChVector3d(0, 0, -com_dz),
            chrono.ChVector3d(self.wheelbase + 2 * r + 2 * margin,
                              self.track + 2 * self.rear_offset + self.wheel_width + 2 * margin,
                              2 * r + 2 * margin))

        # ---------------------------------------------------------- external load
        self._acc = self.chassis.AddAccumulator()
        self._ext_force = chrono.ChVector3d(0, 0, 0)   # chassis local frame
        self._ext_point = chrono.ChVector3d(0, 0, 0)   # chassis local frame

    # ================================================================ soil map
    def soil_at(self, x: float, y: float) -> str:
        """Name of the soil at world position (x, y): the first patch of the
        field that contains the point, otherwise the background soil (or the
        uniform soil when no field is used). This is the TRUE soil of the
        simulation (logging / evaluation); the planner gets the PRIOR map
        ('prior_patches' of load_field_config), not this."""
        if self.field is not None:
            for x0, x1, y0, y1, name in self.field["patches"]:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return name
        return self.soil_name

    # ================================================================ commands
    def set_wheel_speeds(self, w_left: float, w_right: float):
        """Command left / right wheel angular speeds [rad/s], clipped to
        +/- max_wheel_speed. Returns the clipped (w_left, w_right)."""
        wmax = self.max_wheel_speed
        w_left = max(-wmax, min(wmax, float(w_left)))
        w_right = max(-wmax, min(wmax, float(w_right)))
        for i, fun in enumerate(self._speed_funs):
            fun.SetConstant(w_left if i < 2 else w_right)
        self.cmd_w_left, self.cmd_w_right = w_left, w_right
        return w_left, w_right

    def set_drawbar(self, force_N: float | None = None):
        """Drawbar load of the towed implement: a constant force of force_N
        newtons pulling rearward along the heading (chassis -x) at the chassis
        centre. None -> default from configs/robot.yaml (implement.drawbar_N);
        0 switches it off. Starts acting at the next advance(). Returns the
        applied value, also available as self.drawbar_N."""
        if force_N is None:
            force_N = self.default_drawbar_N
        self.drawbar_N = float(force_N)
        self.set_external_force(-self.drawbar_N, 0.0, 0.0)
        return self.drawbar_N

    def set_external_force(self, fx: float, fy: float = 0.0, fz: float = 0.0,
                           point=(0.0, 0.0, 0.0)):
        """Constant external force on the chassis, expressed in the chassis
        LOCAL frame and applied at a chassis-local point (default: chassis
        centre). Stays active until changed. For the towed implement use
        set_drawbar(), which calls this."""
        self._ext_force = chrono.ChVector3d(fx, fy, fz)
        self._ext_point = chrono.ChVector3d(*point)

    # ================================================================ stepping
    def advance(self):
        """Advance the simulation by one time step and integrate the energies."""
        dt = self.step
        self.chassis.EmptyAccumulator(self._acc)
        self.chassis.AccumulateForce(self._acc, self._ext_force, self._ext_point, True)

        if self.terrain is not None:
            self.terrain.Synchronize(self.time)
            self.terrain.Advance(dt)
        self.sys.DoStepDynamics(dt)
        self.time += dt

        power = 0.0
        for mot in self.motors:
            power += max(0.0, mot.GetMotorTorque() * mot.GetMotorAngleDt())
        self.energy_motor += power * dt
        self.energy_static += self.static_power * dt

    # ================================================================ TRUE state
    def pose(self):
        """TRUE chassis pose (x, y, yaw) in the world frame. Evaluation only."""
        p = self.chassis.GetPos()
        xa = self.chassis.GetRotMat().GetAxisX()
        return p.x, p.y, math.atan2(xa.y, xa.x)

    def body_velocity(self):
        """TRUE chassis velocity (vx, vy, wz) in the chassis frame.
        Evaluation only."""
        v = self.chassis.TransformDirectionParentToLocal(self.chassis.GetPosDt())
        return v.x, v.y, self.chassis.GetAngVelLocal().z

    def wheel_sinkages(self):
        """TRUE soil sinkage [m] under each wheel centre (FL, RL, FR, RR),
        read from the SCM grid node below the wheel axle."""
        return [self.terrain.GetNodeInfo(w.GetPos()).sinkage for w in self.wheels]

    def sinkage(self):
        """TRUE mean soil sinkage [m] under the four wheel centres."""
        s = self.wheel_sinkages()
        return sum(s) / len(s)

    # ================================================================ measurable
    def motor_angles(self):
        """Wheel shaft angles [rad] since the start, order FL, RL, FR, RR
        (what an encoder counts, before quantisation)."""
        return [m.GetMotorAngle() for m in self.motors]

    def motor_speeds(self):
        """Wheel angular speeds [rad/s], order FL, RL, FR, RR (encoder truth)."""
        return [m.GetMotorAngleDt() for m in self.motors]

    def motor_torques(self):
        """Motor torques [N.m], order FL, RL, FR, RR. Sign chosen so that
        torque * speed > 0 when the motor delivers power to the wheel."""
        return [m.GetMotorTorque() for m in self.motors]
