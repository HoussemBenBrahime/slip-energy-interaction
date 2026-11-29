"""planner.py - grid path planner: ONE A* for both planners.

    planner = GridPlanner(field_size, cfg)
    path = planner.plan(est_pose, goal, cost_map=None)      # (N, 2) points

P0  cost_map = None: uniform cost, i.e. the shortest path (distance).
P1  cost_map = array (nx, ny) of cost per metre of every cell (from
    cost_map.py): minimum-cost path.

A* on a regular grid (8-connected); cells closer than `edge_margin` to the
field edge are excluded. Edge cost = edge length x mean cost of the two cells.
Heuristic = Euclidean distance x minimum cell cost (admissible). Internally
the cost map is divided by its minimum, so a uniform cost map is exactly the
P0 problem (all cells 1.0) and gives exactly P0's path. A* is followed by the
same smoothing (shortcuts that do not increase the path cost) and resampling
for both planners. It plans from the ESTIMATED pose and is called again every
replan period.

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
        self.last_cost = float("nan")        # cost of the last A* cell path (cost-map units)
        self._ones = np.ones((self.nx, self.ny))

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

    def _line_cost(self, a, b, cost):
        """Cost of the straight segment a -> b (length x mean cost per metre
        of points sampled every half cell); inf if it leaves the usable area."""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(2, int(math.ceil(length / (0.5 * self.res))) + 1)
        f = np.arange(n) / (n - 1)
        x = a[0] + f * (b[0] - a[0])
        y = a[1] + f * (b[1] - a[1])
        if np.any(np.abs(x) > self.x_lim + 1e-9) or np.any(np.abs(y) > self.y_lim + 1e-9):
            return math.inf
        i = np.minimum(np.rint((x + self.x_lim) / self.res).astype(int), self.nx - 1)
        j = np.minimum(np.rint((y + self.y_lim) / self.res).astype(int), self.ny - 1)
        return length * (float(cost[i, j].sum()) / n)

    def astar(self, s, g, cost):
        """A* from cell s to cell g on `cost` (array (nx, ny), minimum 1.0).
        Returns (list of cells from s to g, path cost)."""
        nx, ny, res = self.nx, self.ny, self.res
        c = cost.ravel().tolist()
        gi, gj = g
        s_idx, g_idx = s[0] * ny + s[1], gi * ny + gj
        best = [math.inf] * (nx * ny)
        parent = [-1] * (nx * ny)
        best[s_idx] = 0.0
        hypot, push, pop = math.hypot, heapq.heappush, heapq.heappop
        heap = [(res * hypot(s[0] - gi, s[1] - gj), 0.0, s_idx)]
        while heap:
            _, gc, cur = pop(heap)
            if cur == g_idx:
                break
            if gc > best[cur]:
                continue
            i, j = divmod(cur, ny)
            ci = c[cur]
            for di, dj, w in _NEIGH:
                ni, nj = i + di, j + dj
                if not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                n = ni * ny + nj
                ng = gc + w * res * 0.5 * (ci + c[n])
                if ng < best[n]:
                    best[n] = ng
                    parent[n] = cur
                    push(heap, (ng + res * hypot(ni - gi, nj - gj), ng, n))
        cells = [g_idx]
        while cells[-1] != s_idx:
            cells.append(parent[cells[-1]])
        return [divmod(k, ny) for k in cells[::-1]], best[g_idx]

    # ---- planning
    def plan(self, est_pose, goal, cost_map=None):
        """Path from the ESTIMATED pose (x, y, theta) to goal (x, y):
        (N, 2) array of points spaced ~path_spacing, first point = estimated
        position, last point = goal."""
        self.n_plans += 1
        start_xy = (float(est_pose[0]), float(est_pose[1]))
        goal_xy = (float(goal[0]), float(goal[1]))
        s, g = self.cell(*start_xy), self.cell(*goal_xy)
        if cost_map is None:
            cmin, cost = 1.0, self._ones
        else:
            cmin = float(np.min(cost_map))
            assert cost_map.shape == (self.nx, self.ny) and cmin > 0.0
            cost = cost_map / cmin                          # minimum cell cost = 1.0
        cells, total = self.astar(s, g, cost)
        self.last_cost = total * cmin
        pts = [start_xy] + [self.centre(*c) for c in cells[1:-1]] + [goal_xy]

        # smoothing: greedy shortcuts that do not increase the cost
        seg = [self._line_cost(pts[k], pts[k + 1], cost) for k in range(len(pts) - 1)]
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        out, k = [pts[0]], 0
        while k < len(pts) - 1:
            nxt = k + 1
            for m in range(len(pts) - 1, k + 1, -1):
                if self._line_cost(pts[k], pts[m], cost) <= (cum[m] - cum[k]) * (1 + 1e-9) + 1e-12:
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
