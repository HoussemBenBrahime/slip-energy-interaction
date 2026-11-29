"""field_gen.py - random fields for the experiments (step 7c).

    field = make_field(seed, patch_soil_mode, drawbar)

Settings: configs/fieldgen.yaml. A field is 40 x 20 m of firm soil with 3
rectangular soft patches, a start (-17, y0) and a goal (17, y1):
    y0, y1 ~ U[-4, 4]
    patch: length along x ~ U[4, 12] m, width along y ~ U[2, 6] m,
           centre x ~ U[-10, 10], centre y ~ U[-5, 5]
    a patch is rejected and drawn again if it overlaps an earlier patch or is
    closer than 3 m to the start or the goal
    patch_soil_mode: "mixed" (each patch sand or wet, p = 0.5), "sand", "wet"
    exactly one patch (random) is UNMAPPED: it is not in the prior soil map
    prior map of the mapped patches: every edge shifted by U[-0.75, 0.75] m
Same seed -> identical field. The geometry (start, goal, rectangles, which
patch is unmapped, the edge shifts) depends on the seed only; the soils come
from a separate random stream, so "sand", "wet" and "mixed" fields of one
seed have the same geometry.

Returned dict (same keys as sim_core.load_field_config, plus the mission):
    name, seed, patch_soil_mode, drawbar, background, size,
    patches        TRUE soil: list of (x_min, x_max, y_min, y_max, soil)
    prior_patches  PRIOR soil map: the mapped patches with shifted edges
    unmapped       index of the unmapped patch
    start (x, y, heading towards the goal), goal (x, y), n_draws

    python src/field_gen.py     test: 1000 seeds, summary, figure of 9 fields
"""

from __future__ import annotations

import math
import sys

import numpy as np
import yaml

from sim_core import CONFIG_DIR, ROOT

MODES = ("mixed", "sand", "wet")


def load_fieldgen_config():
    with open(CONFIG_DIR / "fieldgen.yaml") as f:
        return yaml.safe_load(f)


def _dist_point_rect(px, py, rect):
    x0, x1, y0, y1 = rect
    return math.hypot(max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1))


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def make_field(seed: int, patch_soil_mode: str, drawbar: float, cfg: dict | None = None) -> dict:
    if patch_soil_mode not in MODES:
        raise ValueError(f"patch_soil_mode must be one of {MODES}")
    cfg = cfg or load_fieldgen_config()
    ss_geo, ss_soil = np.random.SeedSequence(int(seed)).spawn(2)
    rng, rng_soil = np.random.default_rng(ss_geo), np.random.default_rng(ss_soil)
    u = lambda key: float(rng.uniform(*cfg[key]))
    start_xy = (float(cfg["start_x"]), u("start_goal_y"))
    goal = (float(cfg["goal_x"]), u("start_goal_y"))
    rects, n_draws = [], 0
    for _ in range(int(cfg["n_patches"])):
        for _try in range(int(cfg["max_tries"])):
            n_draws += 1
            lx, wy, cx, cy = u("patch_length_x"), u("patch_width_y"), u("patch_centre_x"), u("patch_centre_y")
            r = (cx - lx / 2, cx + lx / 2, cy - wy / 2, cy + wy / 2)
            if any(_overlap(r, q) for q in rects):
                continue
            if min(_dist_point_rect(*start_xy, r), _dist_point_rect(*goal, r)) < float(cfg["min_dist_start_goal"]):
                continue
            rects.append(r)
            break
        else:
            raise RuntimeError(f"field seed {seed}: no valid patch after {cfg['max_tries']} draws")
    n = len(rects)
    unmapped = sorted(int(i) for i in rng.choice(n, size=int(cfg["n_unmapped"]), replace=False))
    shifts = rng.uniform(*cfg["prior_edge_shift"], size=(n, 4))        # drawn for every patch
    soil_draw = rng_soil.random(n)                                      # always drawn
    soils = [str(s) for s in cfg["soils"]]
    if patch_soil_mode == "mixed":
        names = [soils[0] if q < 0.5 else soils[1] for q in soil_draw]
    else:
        names = [patch_soil_mode] * n
    patches = [(*map(float, r), nm) for r, nm in zip(rects, names)]
    prior = []
    for i, (r, nm) in enumerate(zip(rects, names)):
        if i in unmapped:
            continue
        x0, x1, y0, y1 = (float(v + s) for v, s in zip(r, shifts[i]))
        prior.append((x0, x1, y0, y1, nm))
    heading = math.atan2(goal[1] - start_xy[1], goal[0] - start_xy[0])
    return {"name": f"gen_{patch_soil_mode}_{int(seed)}", "seed": int(seed),
            "patch_soil_mode": patch_soil_mode, "drawbar": float(drawbar),
            "background": str(cfg["background"]),
            "size": (float(cfg["size"][0]), float(cfg["size"][1])),
            "headland": (float(cfg["headland"][0]), float(cfg["headland"][1])),
            "patches": patches, "prior_patches": prior, "unmapped": unmapped,
            "start": (start_xy[0], start_xy[1], heading), "goal": goal, "n_draws": n_draws}


def _line_in_rects(p, q, rects, n=2000):
    """Length of the straight segment p -> q inside any rectangle (sampling)."""
    f = (np.arange(n) + 0.5) / n
    x, y = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
    inside = np.zeros(n, dtype=bool)
    for x0, x1, y0, y1, *_ in rects:
        inside |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    return float(inside.mean() * math.hypot(q[0] - p[0], q[1] - p[1]))


def main():
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = list(range(900000, 901000))          # test seeds only (not experiment seeds)
    fields, failures = [], []
    for s in seeds:
        try:
            fields.append(make_field(s, "mixed", 60.0))
        except Exception as e:                   # noqa: BLE001
            failures.append((s, repr(e)))
    print(f"FIELD GENERATOR TEST: {len(seeds)} seeds ({seeds[0]}-{seeds[-1]}), mode mixed: "
          f"{len(fields)} generated, {len(failures)} failures {failures[:5]}")
    same = all(json.dumps(make_field(s, m, 60.0), sort_keys=True) == json.dumps(make_field(s, m, 60.0), sort_keys=True)
               for s in seeds[:100] for m in MODES)
    geo = all(
        [p[:4] for p in make_field(s, "sand", 60.0)["patches"]] == [p[:4] for p in make_field(s, "mixed", 60.0)["patches"]]
        and make_field(s, "wet", 40.0)["start"] == make_field(s, "mixed", 60.0)["start"] for s in seeds[:100])
    print(f"same seed -> identical field (100 seeds x 3 modes, generated twice): {same}; "
          f"same geometry in modes sand / wet / mixed: {geo}")
    ok = True
    for f in fields:
        rs = [p[:4] for p in f["patches"]]
        ok &= len(rs) == 3 and len(f["prior_patches"]) == 2 and len(f["unmapped"]) == 1
        ok &= not any(_overlap(rs[i], rs[j]) for i in range(3) for j in range(i))
        ok &= all(min(_dist_point_rect(*f["start"][:2], r), _dist_point_rect(*f["goal"], r)) >= 3.0 for r in rs)
        ok &= all(abs(r[0]) <= 20 and abs(r[1]) <= 20 and abs(r[2]) <= 10 and abs(r[3]) <= 10 for r in rs)
    print(f"all fields: 3 patches, 2 in the prior map, 1 unmapped, no overlap, >= 3 m from start and "
          f"goal, inside the field: {ok}")
    arr = lambda fn: np.array([fn(f) for f in fields])
    q = lambda a: f"mean {a.mean():.2f}, min {a.min():.2f}, median {np.median(a):.2f}, max {a.max():.2f}"
    area = arr(lambda f: sum((p[1] - p[0]) * (p[3] - p[2]) for p in f["patches"]))
    print("SUMMARY over the generated fields")
    print(f"  draws per field (3 needed): {q(arr(lambda f: f['n_draws']))}")
    print(f"  patch length x [m]: {q(np.array([p[1] - p[0] for f in fields for p in f['patches']]))}")
    print(f"  patch width y [m]:  {q(np.array([p[3] - p[2] for f in fields for p in f['patches']]))}")
    print(f"  total patch area [m2]: {q(area)}  ({100 * area.mean() / 800:.1f} % of the field)")
    soil = [p[4] for f in fields for p in f["patches"]]
    print(f"  patch soils (mixed): sand {soil.count('sand')}, wet {soil.count('wet')}; unmapped patch: "
          f"sand {sum(f['patches'][f['unmapped'][0]][4] == 'sand' for f in fields)}, "
          f"wet {sum(f['patches'][f['unmapped'][0]][4] == 'wet' for f in fields)}; "
          f"sand patches per field 0/1/2/3: {[sum(sum(p[4] == 'sand' for p in f['patches']) == k for f in fields) for k in range(4)]}")
    print(f"  start-goal distance [m]: {q(arr(lambda f: math.hypot(f['goal'][0] - f['start'][0], f['goal'][1] - f['start'][1])))}")
    lt = arr(lambda f: _line_in_rects(f["start"], f["goal"], f["patches"]))
    lu = arr(lambda f: _line_in_rects(f["start"], f["goal"], [f["patches"][f["unmapped"][0]]]))
    lp = arr(lambda f: _line_in_rects(f["start"], f["goal"], f["prior_patches"]))
    print(f"  straight start-goal line inside TRUE patches [m]: {q(lt)}; fields with 0 m: {int((lt == 0).sum())}")
    print(f"  ... inside the UNMAPPED patch [m]: {q(lu)}; fields with 0 m: {int((lu == 0).sum())}")
    print(f"  ... inside the PRIOR-map patches [m]: {q(lp)}; fields with 0 m: {int((lp == 0).sum())}")
    fig, axes = plt.subplots(3, 3, figsize=(17, 9.5))
    col = {"sand": "goldenrod", "wet": "steelblue"}
    for ax, f in zip(axes.ravel(), fields[:9]):
        for i, (x0, x1, y0, y1, nm) in enumerate(f["patches"]):
            ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color=col[nm], alpha=0.45,
                    hatch="//" if i in f["unmapped"] else None)
        for x0, x1, y0, y1, nm in f["prior_patches"]:
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k--", lw=1.2)
        ax.plot(*f["start"][:2], "ks")
        ax.plot(*f["goal"], "g*", ms=13)
        ax.plot([f["start"][0], f["goal"][0]], [f["start"][1], f["goal"][1]], ":", color="grey", lw=0.8)
        ax.set_xlim(-20, 20)
        ax.set_ylim(-10, 10)
        ax.set_aspect("equal")
        ax.set_title(f"seed {f['seed']} (mixed): " + ", ".join(
            p[4] + (" UNMAPPED" if i in f["unmapped"] else "") for i, p in enumerate(f["patches"])), fontsize=9)
    fig.suptitle("field_gen.py: 9 example fields. Filled = TRUE patches (yellow sand, blue wet; hatched = "
                 "unmapped), dashed = prior soil map, square = start, star = goal", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fieldgen_examples.png", dpi=110)
    print("figure: results/figures/fieldgen_examples.png")
    good = not failures and same and geo and ok
    print(f"\n{'PASS' if good else 'FAIL'}  1000 seeds generate without failure, deterministic, constraints hold")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
