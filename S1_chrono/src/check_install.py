import pychrono as chrono
import pychrono.vehicle as veh
import numpy, scipy, pandas, torch, statsmodels

print("PyChrono version:", chrono.GetChronoVersion() if hasattr(chrono, "GetChronoVersion") else "imported OK")
print("SCM terrain available:", hasattr(veh, "SCMTerrain"))
print("Torch:", torch.__version__, "| threads:", torch.get_num_threads())

# Tiny physics test: a box falling for 1 s
sys = chrono.ChSystemNSC()
sys.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
box = chrono.ChBodyEasyBox(0.5, 0.5, 0.5, 1000, True, False)
box.SetPos(chrono.ChVector3d(0, 0, 1))
sys.Add(box)
for _ in range(1000):
    sys.DoStepDynamics(1e-3)
print("Box z after 1 s (expected about -3.9):", round(box.GetPos().z, 2))
