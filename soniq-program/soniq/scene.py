"""The floor plan: where Soniq may drive. Used to avoid bumping into things, to keep off water and to pick a clear spot for the picture, never to find the sound."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]  # x_min, y_min, x_max, y_max
Pool = tuple[float, float, float]  # x, y, radius: water on the floor

NEVER_WET = 0.05  # metres: no drive may bring the rover's edge closer to water than this, whatever the plan says
UNSEEN_WATER = 0.9  # metres around a water sound that could be wet when the floor plan shows no water there


@dataclass
class FloorPlan:
    bounds: Box
    obstacles: dict[str, Box]
    walls: dict[str, Box]
    radius: float = 0.2  # how far the middle of the rover stays from everything
    body: float = 0.15  # how far the rover itself reaches from its middle
    start: tuple[float, float] = (0.0, 0.0)
    z: float = 0.06
    doorways: dict[str, tuple[float, float]] = field(default_factory=dict)  # middle of each open doorway
    water: dict[str, Pool] = field(default_factory=dict)  # puddles the floor plan shows
    rooms: dict[str, list[Box]] = field(default_factory=dict)  # what the alert calls each part of the home
    maybe_wet: list = field(default_factory=list)  # where water could be this run, going by the sound
    look_aside: bool = False  # it sounds like water and nothing says how far off it is: listen from the side first
    refused: list = field(default_factory=list)  # spots the sim wouldn't drive to this run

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
            body=r.get("body", 0.15),
            start=tuple(r.get("start", (0.0, 0.0))),
            z=r.get("z", 0.06),
            doorways={k: tuple(v) for k, v in d.get("doorways", {}).items()},
            water={k: tuple(v) for k, v in d.get("water", {}).items()},
            rooms={k: [tuple(b) for b in v] for k, v in d.get("rooms", {}).items()},
        )

    def room_at(self, p) -> str:
        """The name of the part of the home p is in, or "" when it's in none."""
        for name, boxes in self.rooms.items():
            if any(x0 <= p[0] <= x1 and y0 <= p[1] <= y1 for x0, y0, x1, y1 in boxes):
                return name
        return ""

    # -- water: the rover would drive right over it, and that would ruin it ----------------------------------------
    def water_gap(self, p) -> float:
        """Distance from point p to the nearest edge of any water, on the floor plan or guessed from the sound
        (raw metres, negative inside)."""
        pools = [*self.water.values()] + self.maybe_wet
        return min((float(np.hypot(p[0] - x, p[1] - y)) - r for x, y, r in pools), default=99.0)

    def stays_dry(self, a, b, step: float = 0.02) -> bool:
        """Does the whole rover stay off the water on the straight line a to b? If it's already too close, it may
        still drive away."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        need = min(self.body + NEVER_WET, self.water_gap(a) - 1e-3)
        n = max(2, int(np.linalg.norm(b - a) / step) + 2)
        return all(self.water_gap(a + (b - a) * t) >= need for t in np.linspace(0.0, 1.0, n))

    def water_stops(self, here, toward, within: float = 0.3) -> bool:
        """Is water the reason it can't go `within` metres further that way?"""
        here, to = np.asarray(here, float), np.asarray(toward, float) - np.asarray(here, float)
        u = to / max(1e-6, float(np.linalg.norm(to)))
        return any(self.water_gap(here + u * d) < self.radius for d in np.arange(0.0, within + 1e-6, 0.05))

    def hear_water(self, heard, here) -> None:
        """It sounds like water. `heard` holds (x, y, degrees, dB) for each stop that gave a direction. Work out where the
        sound could be from those directions and from how fast it got louder. If the floor plan shows water there, that
        is what to keep off. If not, the floor there could be wet, so keep off the likeliest spot and the nearest one
        that still fits."""
        self.forget_heard_water()
        if not heard:
            return
        x0, y0, x1, y1 = self.bounds
        gx, gy = (v.ravel() for v in np.meshgrid(np.arange(x0, x1, 0.1), np.arange(y0, y1, 0.1)))
        hx, hy, deg, db = np.asarray(heard[-8:], float).T[:, :, None]
        turn = (np.degrees(np.arctan2(gy - hy, gx - hx)) - deg + 180) % 360 - 180
        soft = db + 20 * np.log10(np.maximum(0.25, np.hypot(gx - hx, gy - hy)))  # the same everywhere if it's there
        cost = (np.minimum(np.abs(turn), 40) ** 2).sum(0) / 5**2 + ((soft - soft.mean(0)) ** 2).sum(0) / 2.5**2
        fits = np.flatnonzero(cost <= cost.min() + 4)
        gap = np.hypot(gx - here[0], gy - here[1])
        best, nearest = int(np.argmin(cost)), int(fits[np.argmin(gap[fits])])
        if len(heard) == 1:  # one direction alone fits everything along it, so go by the first puddle on that line
            on_line = [t for t in (abs((np.degrees(np.arctan2(y - hy[0, 0], x - hx[0, 0])) - deg[0, 0] + 180) % 360 - 180) for x, y, _ in self.water.values())]
            self.look_aside = min(on_line, default=99) > 10
            return
        if any((np.hypot(gx[fits] - x, gy[fits] - y) < r + 0.35).any() for x, y, r in self.water.values()):
            return
        room = gap - self.radius - 0.02  # never box in the rover
        self.maybe_wet = [(float(gx[k]), float(gy[k]), float(min(UNSEEN_WATER, room[k])))
                          for k in {best, nearest} if room[k] > 0 and not self.at_doorway((gx[k], gy[k]))]

    def forget_heard_water(self) -> None:
        self.maybe_wet, self._grid_cache = [], None
        self.look_aside = False

    def door_between(self, a, b) -> bool:
        """Does the way from a to b lead through an open doorway (a itself more than 25 cm outside it)?"""
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = (b - a) / max(1e-6, float(np.linalg.norm(b - a)))
        for d in self.doorways.values():
            r = np.asarray(d, float) - a
            along = float(np.dot(r, u))
            if 0.25 < along < np.linalg.norm(b - a) and np.linalg.norm(r - along * u) < 0.45:
                return True
        return False

    def broad_side(self, view, src) -> float | None:
        """If the sound comes from a piece of furniture (within 20 cm of it), how many degrees of the camera view its
        long side fills. End-on, a crib is only a blank panel. None when the sound isn't at any furniture."""
        for name, (x0, y0, x1, y1) in self.obstacles.items():
            if name in self.walls or np.hypot(max(x0 - src[0], 0, src[0] - x1), max(y0 - src[1], 0, src[1] - y1)) > 0.2:
                continue
            if x1 - x0 >= y1 - y0:
                side = y0 if view[1] < y0 else y1 if view[1] > y1 else None
                ends = [(x0, side), (x1, side)]
            else:
                side = x0 if view[0] < x0 else x1 if view[0] > x1 else None
                ends = [(side, y0), (side, y1)]
            if side is None:
                return 0.0
            a, c = (np.arctan2(q[1] - view[1], q[0] - view[0]) for q in ends)
            return float(abs(np.degrees((a - c + np.pi) % (2 * np.pi) - np.pi)))
        return None

    def span(self, view, src):
        """Which part of the view the furniture the sound comes from takes up, as (from, to) in radians left of the
        direction to `src`. None when the sound isn't at any furniture, or the view is over it."""
        view, src = np.asarray(view, float), np.asarray(src, float)
        for name, (x0, y0, x1, y1) in self.obstacles.items():
            if name in self.walls or np.hypot(max(x0 - src[0], 0, src[0] - x1), max(y0 - src[1], 0, src[1] - y1)) > 0.2:
                continue
            if x0 < view[0] < x1 and y0 < view[1] < y1:
                return None
            to = src - view
            mid = np.arctan2(to[1], to[0])
            off = [(np.arctan2(y - view[1], x - view[0]) - mid + np.pi) % (2 * np.pi) - np.pi for x in (x0, x1) for y in (y0, y1)]
            return float(min(off)), float(max(off))
        return None

    def at_doorway(self, p, within: float = 0.4) -> bool:
        return any(np.hypot(p[0] - x, p[1] - y) < within for x, y in self.doorways.values())

    def clearance(self, p) -> float:
        """Distance from point p to the nearest obstacle, outer wall or water (raw metres). Corners count like
        Cyberwave's planner counts them: a box grown by the margin on every side."""
        x, y = p
        bx0, by0, bx1, by1 = self.bounds
        d = min(x - bx0, bx1 - x, y - by0, by1 - y, self.water_gap(p))
        for (x0, y0, x1, y1) in self.obstacles.values():
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            d = min(d, float(max(dx, dy)) if (dx or dy) else -min(x - x0, x1 - x, y - y0, y1 - y))
        return d

    def free(self, p, margin: float = 0.0) -> bool:
        if any(np.hypot(p[0] - x, p[1] - y) < r for x, y, r in self.refused):
            return False
        return self.clearance(p) >= self.radius + margin

    def avoid(self, p, here) -> None:
        """The sim refused to drive to p: plan around that spot for the rest of the run. Whatever is in the way
        is likely bigger than a point, so keep up to 40 cm off it, but never box in the rover at `here`."""
        gap = float(np.hypot(p[0] - here[0], p[1] - here[1]))
        self.refused.append((float(p[0]), float(p[1]), min(0.4, 0.7 * gap)))
        self._grid_cache = None

    def forget_refused(self) -> None:
        self.refused.clear()
        self._grid_cache = None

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
