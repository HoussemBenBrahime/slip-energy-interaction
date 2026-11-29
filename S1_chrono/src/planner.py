"""planner.py - grid path planner. P0 = shortest path.

A* on a regular grid (8-connected), cells closer than `edge_margin` to the
field edge excluded, followed by smoothing (shortcuts that do not increase the
path cost) and resampling. It plans from the ESTIMATED pose and is called
again every replan period.

    planner = GridPlanner(field_size, cfg)
    path = planner.plan(est_pose, goal, cost_map=None)      # (N, 2) points

cost_map = None -> uniform cost, i.e. the shortest path (P0).
cost_map = array (nx, ny) of cost per metre for every cell -> minimum-cost
path (how P1 plugs in later; the cost map is P1's own business).

The planner never sees the simulator or ground truth: its inputs are the
estimated pose, the goal and (for P1) a cost map.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

_NEIGH = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


class GridPlanner:
    """Field centred at (0, 0), size (size_x, size_y). cfg: grid, edge_margin, path_spacing."""

    def __init__(self, field_size, cfg: dict):
        self.res = float(cfg["grid"])
        self.spacing = float(cfg["path_spacing"])
        m = float(cfg["edge_margin"])
        self.x_lim = float(field_size[0]) / 2.0 - m          # usable area: |x| <= x_lim
        self.y_lim = float(field_size[1]) / 2.0 - m
        self.nx = int(math.floor(2 * self.x_lim / self.res + 1e-9)) + 1
        self.ny = int(math.floor(2 * self.y_lim / self.res + 1e-9)) + 1
        self.n_plans = 0

    # ---- grid helpers
    def cell(self, x, y):
        i = int(round((min(max(x, -self.x_lim), self.x_lim) + self.x_lim) / self.res))
        j = int(round((min(max(y, -self.y_lim), self.y_lim) + self.y_lim) / self.res))
        return min(i, self.nx - 1), min(j, self.ny - 1)

    def centre(self, i, j):
        return -self.x_lim + i * self.res, -self.y_lim + j * self.res

    def cell_centres(self):
        """Arrays (nx, ny) of the cell-centre coordinates (for building cost maps)."""
        xs = -self.x_lim + self.res * np.arange(self.nx)
        ys = -self.y_lim + self.res * np.arange(self.ny)
        return np.meshgrid(xs, ys, indexing="ij")

    def _line_cost(self, a, b, cost_map):
        """Cost of the straight segment a -> b (length x mean cost per metre);
        inf if it leaves the usable area."""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if cost_map is None:
            inside = all(abs(p[0]) <= self.x_lim + 1e-9 and abs(p[1]) <= self.y_lim + 1e-9
                         for p in (a, b))
            return length if inside else math.inf
        n = max(2, int(math.ceil(length / (0.5 * self.res))) + 1)
        total = 0.0
        for k in range(n):
            f = k / (n - 1)
            x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            if abs(x) > self.x_lim + 1e-9 or abs(y) > self.y_lim + 1e-9:
                return math.inf
            i, j = self.cell(x, y)
            total += cost_map[i, j]
        return length * total / n

    # ---- planning
    def plan(self, est_pose, goal, cost_map=None):
        """Path from the ESTIMATED pose (x, y, theta) to goal (x, y):
        (N, 2) array of points spaced ~path_spacing, first point = estimated
        position, last point = goal."""
        self.n_plans += 1
        start_xy = (float(est_pose[0]), float(est_pose[1]))
        goal_xy = (float(goal[0]), float(goal[1]))
        s, g = self.cell(*start_xy), self.cell(*goal_xy)
        cmin = 1.0 if cost_map is None else float(np.min(cost_map))

        def h(c):                                           # admissible heuristic
            return cmin * self.res * math.hypot(c[0] - g[0], c[1] - g[1])

        best = {s: 0.0}
        parent = {}
        heap = [(h(s), 0.0, s)]
        while heap:
            _, gc, c = heapq.heappop(heap)
            if c == g:
                break
            if gc > best.get(c, math.inf):
                continue
            ci = 1.0 if cost_map is None else cost_map[c[0], c[1]]
            for di, dj, w in _NEIGH:
                n = (c[0] + di, c[1] + dj)
                if not (0 <= n[0] < self.nx and 0 <= n[1] < self.ny):
                    continue
                cn = 1.0 if cost_map is None else cost_map[n[0], n[1]]
                ng = gc + w * self.res * 0.5 * (ci + cn)
                if ng < best.get(n, math.inf):
                    best[n] = ng
                    parent[n] = c
                    heapq.heappush(heap, (ng + h(n), ng, n))
        cells = [g]
        while cells[-1] != s:
            cells.append(parent[cells[-1]])
        pts = [start_xy] + [self.centre(*c) for c in cells[::-1][1:-1]] + [goal_xy]

        # smoothing: greedy shortcuts that do not increase the cost
        seg = [self._line_cost(pts[k], pts[k + 1], cost_map) for k in range(len(pts) - 1)]
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        out, k = [pts[0]], 0
        while k < len(pts) - 1:
            nxt = k + 1
            for m in range(len(pts) - 1, k + 1, -1):
                if self._line_cost(pts[k], pts[m], cost_map) <= (cum[m] - cum[k]) * (1 + 1e-9) + 1e-12:
                    nxt = m
                    break
            out.append(pts[nxt])
            k = nxt

        # resample
        path = [np.array(out[0])]
        for a, b in zip(out[:-1], out[1:]):
            a, b = np.array(a), np.array(b)
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / self.spacing)))
            path += [a + (b - a) * (q / n) for q in range(1, n + 1)]
        path = np.array(path)
        if len(path) < 2:
            path = np.array([start_xy, goal_xy])
        return path
