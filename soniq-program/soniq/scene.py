"""The floor plan: where Soniq may drive. Used only to avoid bumping into things, never to find the sound."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]  # x_min, y_min, x_max, y_max


@dataclass
class FloorPlan:
    bounds: Box
    obstacles: dict[str, Box]
    walls: dict[str, Box]
    radius: float = 0.2
    start: tuple[float, float] = (0.0, 0.0)
    z: float = 0.06

    @classmethod
    def load(cls, path: str) -> "FloorPlan":
        with open(path) as f:
            d = json.load(f)
        r = d.get("robot", {})
        return cls(
            bounds=tuple(d["bounds"]),
            obstacles={k: tuple(v) for k, v in d.get("obstacles", {}).items()},
            walls={k: tuple(v) for k, v in d.get("walls", {}).items()},
            radius=r.get("radius", 0.2),
            start=tuple(r.get("start", (0.0, 0.0))),
            z=r.get("z", 0.06),
        )

    def clearance(self, p) -> float:
        """Distance from point p to the nearest obstacle or outer wall, minus nothing (raw metres)."""
        x, y = p
        bx0, by0, bx1, by1 = self.bounds
        d = min(x - bx0, bx1 - x, y - by0, by1 - y)
        for (x0, y0, x1, y1) in self.obstacles.values():
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            d = min(d, float(np.hypot(dx, dy)) if (dx or dy) else -min(x - x0, x1 - x, y - y0, y1 - y))
        return d

    def free(self, p, margin: float = 0.0) -> bool:
        return self.clearance(p) >= self.radius + margin

    def segment_free(self, a, b, step: float = 0.03, margin: float = 0.0) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        return all(self.free(a + (b - a) * t, margin) for t in np.linspace(0.0, 1.0, n))

    def walls_crossed(self, a, b) -> int:
        """How many interior walls the straight line a->b passes through (for the offline sound model)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        hits = 0
        for (x0, y0, x1, y1) in self.walls.values():
            ts = np.linspace(0.0, 1.0, 200)
            pts = a + (b - a) * ts[:, None]
            inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
            hits += int(inside.any())
        return hits

    # -- path planning (A* on a 10 cm grid), used to get around furniture toward a direction --------------------
    def _grid(self, res: float = 0.1, margin: float = 0.03):
        key = (res, margin)
        if getattr(self, "_grid_cache", None) and self._grid_cache[0] == key:
            return self._grid_cache[1]
        bx0, by0, bx1, by1 = self.bounds
        xs = np.arange(bx0 + res / 2, bx1, res)
        ys = np.arange(by0 + res / 2, by1, res)
        free = np.array([[self.free((x, y), margin) for y in ys] for x in xs])
        self._grid_cache = (key, (xs, ys, free))
        return xs, ys, free

    def nearest_free(self, p, res: float = 0.1):
        xs, ys, free = self._grid(res)
        idx = np.argwhere(free)
        pts = np.c_[xs[idx[:, 0]], ys[idx[:, 1]]]
        return tuple(pts[np.argmin(np.linalg.norm(pts - np.asarray(p, float), axis=1))])

    def plan(self, a, b, res: float = 0.1):
        """Shortest free path a -> b as a list of points (a excluded), or [] if none."""
        import heapq

        xs, ys, free = self._grid(res)
        def cell(p):
            return (int(np.clip(round((p[0] - xs[0]) / res), 0, len(xs) - 1)),
                    int(np.clip(round((p[1] - ys[0]) / res), 0, len(ys) - 1)))
        s, g = cell(a), cell(b)
        if not free[g]:
            g = cell(self.nearest_free(b, res))
        if not free[s]:
            s = cell(self.nearest_free(a, res))
        openq = [(0.0, s)]
        came, cost = {s: None}, {s: 0.0}
        nbrs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            for dx, dy in nbrs:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < len(xs) and 0 <= n[1] < len(ys)) or not free[n]:
                    continue
                if dx and dy and not (free[c[0] + dx, c[1]] and free[c[0], c[1] + dy]):
                    continue
                nc = cost[c] + (1.414 if dx and dy else 1.0)
                if nc < cost.get(n, 1e9):
                    cost[n], came[n] = nc, c
                    heapq.heappush(openq, (nc + np.hypot(g[0] - n[0], g[1] - n[1]), n))
        if g not in came:
            return []
        cells, c = [], g
        while c is not None:
            cells.append(c); c = came[c]
        cells.reverse()
        pts = [(float(xs[i]), float(ys[j])) for i, j in cells[1:]]
        # drop points the robot can skip in a straight line
        out, anchor = [], tuple(a)
        for k, p in enumerate(pts):
            nxt = pts[k + 1] if k + 1 < len(pts) else None
            if nxt is None or not self.segment_free(anchor, nxt):
                out.append(p); anchor = p
        return out
