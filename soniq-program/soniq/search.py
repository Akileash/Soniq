"""Following a sound by loudness alone.

Soniq does not know where the sound is. It measures loudness at a few nearby spots, works out which way it
gets louder (a local gradient), steps that way, and repeats. It stops when stepping no longer makes it louder,
and ends at the loudest spot it measured. The floor plan is only used to avoid driving into things.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .scene import FloorPlan

WATERSIDE_M = 1.6  # metres to the sound that still count as there, when only water keeps it from going closer


@dataclass
class Step:
    position: tuple[float, float]
    level_db: float
    kind: str  # "start", "probe", "step", "via" or "return"
    bearing: float | None = None      # where the mic array heard it from (deg, world), bearing search only
    confidence: float | None = None


@dataclass
class SearchResult:
    track: list[Step] = field(default_factory=list)
    stopped_because: str = ""

    @property
    def best(self) -> Step:
        return max((s for s in self.track if s.kind != "via"), key=lambda s: s.level_db)

    @property
    def end(self) -> Step:
        return [s for s in self.track if s.kind != "via"][-1]


class LoudnessSearch:
    def __init__(
        self,
        plan: FloorPlan,
        go: Callable[[tuple[float, float]], tuple[float, float]],
        listen: Callable[[], float],
        probe_m: float = 0.4,
        step_m: float = 0.5,
        min_gain_db: float = 0.4,
        patience: int = 3,
        max_moves: int = 90,
        window: int = 6,
    ):
        self.plan, self.go, self.listen = plan, go, listen
        self.probe_m, self.step_m = probe_m, step_m
        self.min_gain_db, self.patience, self.max_moves, self.window = min_gain_db, patience, max_moves, window

    # -- helpers ---------------------------------------------------------------------------------------------
    def _reachable(self, here, heading, dist):
        """Point up to `dist` along `heading` that is free; turns up to +-90 deg to slide around obstacles."""
        here = np.asarray(here, float)
        for turn in (0, 25, -25, 50, -50, 75, -75, 90, -90):
            th = heading + np.radians(turn)
            d = np.array([np.cos(th), np.sin(th)])
            for frac in (1.0, 0.6, 0.35):
                target = here + d * dist * frac
                if self.plan.segment_free(here, target):
                    return tuple(target), turn
        return None, None

    def _move_and_listen(self, target, kind, res):
        pos = self.go(target)
        lv = self.listen()
        res.track.append(Step((float(pos[0]), float(pos[1])), float(lv), kind))
        return np.asarray(pos, float), lv

    @staticmethod
    def _gradient(points, levels):
        """Least-squares plane fit level = c + g.x over the recent measurements."""
        P = np.asarray(points, float)
        A = np.c_[np.ones(len(P)), P - P.mean(axis=0)]
        coef, *_ = np.linalg.lstsq(A, np.asarray(levels, float), rcond=None)
        return coef[1:]

    def _route(self, here, heading, dist):
        goal = np.asarray(here) + np.array([np.cos(heading), np.sin(heading)]) * max(dist * 2.5, 1.0)
        goal = np.clip(goal, np.asarray(self.plan.bounds[:2]) + 0.25, np.asarray(self.plan.bounds[2:]) - 0.25)
        return self.plan.plan(tuple(here), tuple(goal))

    def _advance(self, here, heading, dist, res, kind):
        """Head `dist` metres toward `heading`, going around furniture on a planned path."""
        path = self._route(here, heading, dist)
        if not path:
            return None, None
        left, cur, legs = dist, np.asarray(here, float), []
        for p in path:
            p = np.asarray(p, float)
            seg = float(np.linalg.norm(p - cur))
            if seg >= left:
                legs.append(cur + (p - cur) * (left / seg))
                break
            left -= seg; cur = p; legs.append(p)
        if not legs or np.linalg.norm(legs[-1] - np.asarray(here)) < 0.05:
            return None, None
        # every leg must stay clear; if the last partial leg would graze something, stop at the last safe point
        safe, cur = [], np.asarray(here, float)
        for p in legs:
            # the rover stops a few cm off its mark, so allow for that
            if not self.plan.segment_free(cur, p, margin=-0.05):
                break
            safe.append(p); cur = p
        if not safe or np.linalg.norm(safe[-1] - np.asarray(here)) < 0.05:
            return None, None
        for p in safe[:-1]:
            pos = self.go(tuple(p))
            res.track.append(Step((float(pos[0]), float(pos[1])), float("nan"), "via"))
        last = safe[-1]
        return self._move_and_listen(tuple(last), kind, res)

    # -- main loop -------------------------------------------------------------------------------------------
    def run(self, start) -> SearchResult:
        res = SearchResult()
        here = np.asarray(start, float)
        level = self.listen()
        res.track.append(Step(tuple(here), float(level), "start"))
        heading, best_level, stall, moves = 0.0, level, 0, 0
        while moves < self.max_moves:
            # two short probe moves at right angles; with the recent spots they give the louder direction
            for ang in (heading, heading + np.pi / 2):
                tgt, _ = self._reachable(here, ang, self.probe_m)
                if tgt is not None:
                    here, level = self._move_and_listen(tgt, "probe", res)
                    moves += 1
            recent = [s for s in res.track if s.kind != "via"][-self.window:]
            if len(recent) < 3:
                res.stopped_because = "boxed in: no room to probe"
                break
            g = self._gradient([s.position for s in recent], [s.level_db for s in recent])
            if np.linalg.norm(g) < 1e-6:
                res.stopped_because = "no direction is louder"
                break
            heading = float(np.arctan2(g[1], g[0]))
            here2, level2 = self._advance(here, heading, self.step_m, res, "step")
            if here2 is None:
                res.stopped_because = "the louder way was blocked"
                break
            here, level = here2, level2
            moves += 1
            if level > best_level + self.min_gain_db:
                best_level, stall = level, 0
            else:
                stall += 1
                if stall >= self.patience:
                    if self.step_m > 0.3:  # close in with smaller moves before giving up
                        self.step_m, self.probe_m, stall = self.step_m / 2, max(0.12, self.probe_m / 2), 0
                        continue
                    res.stopped_because = "no longer getting louder"
                    break
        else:
            res.stopped_because = "move limit reached"
        # finish at the loudest place measured, retracing its own track so it never cuts through furniture
        heard = [i for i, s in enumerate(res.track) if s.kind != "via"]
        best_i = max(heard, key=lambda i: res.track[i].level_db)
        if best_i != len(res.track) - 1:
            target = res.track[best_i].position
            route = self.plan.plan(tuple(here), target) if not self.plan.segment_free(here, target) else []
            for p in route:
                here = np.asarray(self.go(p), float)
                res.track.append(Step((float(here[0]), float(here[1])), float("nan"), "via"))
            if self.plan.segment_free(here, target):
                here = np.asarray(self.go(target), float)
            lv = self.listen()
            res.track.append(Step((float(here[0]), float(here[1])), float(lv), "return"))
        return res


class BearingSearch(LoudnessSearch):
    """Follows the sound by its direction as well as its loudness.

    At each stop the 16-mic array says which way the sound comes from (SRP-PHAT). Soniq heads that way, going
    around furniture, with big steps while it is far and quiet and smaller ones as it gets loud. If the
    direction can't be trusted (weak or muddled), it falls back to probing for the louder side. It stops when
    the direction swings round (it has passed the sound) and it is no longer getting louder.
    """

    def __init__(self, plan, go, listen, hear, step_m: float = 0.9, min_step_m: float = 0.25,
                 trust: float = 0.35, max_moves: int = 40, where=None, near_m: float = 0.8, **kw):
        super().__init__(plan, go, listen, step_m=step_m, max_moves=max_moves, **kw)
        self.hear, self.min_step_m, self.trust = hear, min_step_m, trust
        self.where = where or (lambda: None)  # where the heard directions cross so far, if they do
        self.near_m = near_m
        self.refusals, self.max_refusals = 0, 12
        self._last_b = None

    def _route(self, here, heading, dist):
        """Like the loudness search, but never takes a long detour that would lead away from the sound
        (e.g. back out of a bedroom when the crib blocks the last half metre)."""
        here = np.asarray(here, float)
        lo, hi = np.asarray(self.plan.bounds[:2]) + 0.25, np.asarray(self.plan.bounds[2:]) - 0.25
        for reach in (max(dist * 2.5, 1.0), dist * 1.5, dist):
            goal = np.clip(here + np.array([np.cos(heading), np.sin(heading)]) * reach, lo, hi)
            near = np.asarray(self.plan.nearest_free(tuple(goal)), float)
            if np.linalg.norm(near - goal) > 0.35:
                continue
            path = self.plan.plan(tuple(here), tuple(near))
            if not path:
                continue
            pts = np.vstack([here, np.asarray(path, float)])
            length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            if length <= 2.0 * float(np.linalg.norm(near - here)) + 0.4:
                return path
        return []

    @staticmethod
    def _step(pos, lv, kind, b):
        return Step((float(pos[0]), float(pos[1])), float(lv), kind,
                    None if b is None else round(b.deg, 1), None if b is None else round(b.confidence, 3))

    def _move_and_listen(self, target, kind, res):  # used by _advance: hear direction as well as loudness
        before = np.asarray([s for s in res.track][-1].position, float)
        pos = self.go(target)
        if np.linalg.norm(np.asarray(target, float) - before) > 0.15 and np.linalg.norm(np.asarray(pos, float) - before) < 0.04:
            self.plan.avoid(target, before)  # the rover didn't move: not a measurement, try another way
            self.refusals += 1
            return None, None
        lv, b = self.hear()
        res.track.append(self._step(pos, lv, kind, b))
        self._last_b = b
        return np.asarray(pos, float), lv

    def _left(self, here):
        """Metres to where the directions cross, once they agree well enough to say."""
        e = self.where()
        if not e or e["spread_m"] > 0.5 or e["used"] < 3:
            return None
        return float(np.hypot(e["x"] - here[0], e["y"] - here[1]))

    def _arrived(self, here, res) -> bool:
        """Close enough to look: the directions cross within NEAR_M, they agree, and it really got louder the way
        it does near a source. Sound coming through a doorway also seems to start at the doorway, so directions
        that cross there don't count: Soniq goes on into the doorway."""
        e = self.where()
        if not e or e["used"] < 3 or e["spread_m"] > 0.3:
            return False
        src = np.array([e["x"], e["y"]])
        # water keeps it further away: at the water's edge is as close as it may get
        near = self.near_m if not self.plan.water_stops(here, src) else WATERSIDE_M
        if np.linalg.norm(src - here) > near or self.plan.walls_crossed(here, src) or self.plan.at_doorway(src):
            return False
        pts = [t for t in res.track if t.kind != "via"][-6:]
        far = np.log10([max(0.25, float(np.linalg.norm(src - np.asarray(t.position)))) for t in pts])
        if np.ptp(far) < 0.2:
            return False
        rise = -float(np.polyfit(far, [t.level_db for t in pts], 1)[0])  # dB per tenfold; 20 in the open
        return rise >= 13.0

    def _blocked(self, here, heading) -> str:
        ahead = np.asarray(here, float) + np.array([np.cos(heading), np.sin(heading)])
        if self.plan.water_stops(here, ahead):
            return "the sound is just past water it won't drive through"
        return "the sound is just past furniture or a wall it can't drive through"

    def _stop(self, target, kind, res):
        here, lv = self._move_and_listen(target, kind, res)
        return here, lv, self._last_b

    def _advance_b(self, here, heading, dist, res, kind):
        here2, lv = self._advance(here, heading, dist, res, kind)
        if here2 is None:
            return None, None, None
        return here2, lv, self._last_b

    def _aside(self, here, b):
        """A way to a spot about a metre to the side of the direction it hears, or [] if there is none."""
        best = None
        for ang in (b.deg + 90, b.deg - 90, b.deg + 120, b.deg - 120):
            for far in (1.2, 0.9):
                spot = here + far * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
                if not self.plan.free(spot) or (best is not None and far <= best[0]):
                    continue
                way = [tuple(spot)] if self.plan.segment_free(here, spot, margin=-0.05) else self.plan.plan(tuple(here), tuple(spot))
                legs = np.vstack([here, np.asarray(way, float)]) if way else np.empty((0, 2))
                if len(legs) and np.linalg.norm(np.diff(legs, axis=0), axis=1).sum() < 1.6 * far:
                    best = (far, way)
        return best[1] if best else []

    def _listen_aside(self, here, lv, b, res):
        """It sounds like water, somewhere along this direction. Before driving that way, listen from the side to hear
        how far off it is."""
        if not self.plan.look_aside or b is None or b.confidence < self.trust:
            return here, lv, b
        way = self._aside(here, b)
        for p in way[:-1]:
            pos = self.go(tuple(p))
            res.track.append(Step((float(pos[0]), float(pos[1])), float("nan"), "via"))
        got = self._stop(tuple(way[-1]), "probe", res) if way else (None, None, None)
        return (here, lv, b) if got[0] is None else got

    def _far_side(self, here, b, res):
        """The way is blocked. Is the sound at that furniture, or beyond it? Along one line of approach the directions
        barely cross, so step to the side, listen again and cross the two. Returns (here, level, bearing, route round
        to it); an empty route means stop."""
        heard = [t for t in res.track if t.kind != "via" and t.bearing is not None]
        lv = heard[-1].level_db
        if b is None or b.confidence < self.trust:
            return here, lv, b, []
        wide = max(abs((s.bearing - t.bearing + 180) % 360 - 180) for s in heard for t in heard)
        left = self._left(here)
        if wide >= 40 and left is not None and left < 1.2:
            return here, lv, b, []  # heard from clearly different sides, and it's right here
        way = self._aside(here, b)
        if not way:
            return here, lv, b, []
        was, first = here, b
        for p in way[:-1]:
            pos = self.go(tuple(p))
            res.track.append(Step((float(pos[0]), float(pos[1])), float("nan"), "via"))
        got = self._stop(tuple(way[-1]), "probe", res)
        if got[0] is None:
            return here, lv, b, []
        here, lv, b = got
        if b is None or b.confidence < self.trust:
            return here, lv, b, []
        u, v = (np.array([np.cos(np.radians(d)), np.sin(np.radians(d))]) for d in (first.deg, b.deg))
        cross = u[0] * v[1] - u[1] * v[0]
        gap = here - was
        r = (gap[0] * v[1] - gap[1] * v[0]) / cross if abs(cross) > 0.15 else -1.0  # metres from the first spot
        if r < 0:
            return here, lv, b, []  # still nearly parallel: no telling how far it is
        lo, hi = np.asarray(self.plan.bounds[:2]), np.asarray(self.plan.bounds[2:])
        src = np.clip(was + r * u, lo, hi)
        spot = np.asarray(self.plan.nearest_free(tuple(src)), float)
        if r < 1.2 or self.plan.walls_crossed(was, src) or np.linalg.norm(spot - src) > np.linalg.norm(was - src) - 0.6:
            return here, lv, b, []  # it's at the furniture, or there is no spot clearly closer than before
        return here, lv, b, self.plan.plan(tuple(here), tuple(spot))

    def run(self, start) -> SearchResult:
        res = SearchResult()
        here = np.asarray(start, float)
        lv, b = self.hear()
        res.track.append(self._step(here, lv, "start", b))
        here, lv, b = self._listen_aside(here, lv, b, res)
        best, stall, moves, step, last_dir, swung, excused, swings, stuck = lv, 0, 0, self.step_m, None, False, 0, 0, 0
        went_round = False
        while moves < self.max_moves:
            swung = False
            if b is not None and b.confidence >= self.trust:
                heading = np.radians(b.deg)
                if last_dir is not None and abs((b.deg - last_dir + 180) % 360 - 180) > 90:
                    step = max(self.min_step_m, step / 2)  # it swung round: the sound is close, slow down
                    swung, swings = True, swings + 1
                    if swings >= 3:
                        res.stopped_because = "it is circling the sound: the direction keeps swinging round"
                        break
                last_dir = b.deg
                kind = "step"
            else:  # direction unclear: probe for the louder side like the loudness search
                recent = [s for s in res.track if s.kind != "via"][-self.window:]
                for ang in (0.0, np.pi / 2) if len(recent) < 3 else ():
                    tgt, _ = self._reachable(here, ang, self.probe_m)
                    if tgt is not None:
                        got = self._stop(tgt, "probe", res)
                        if got[0] is not None:
                            here, lv, b = got
                            moves += 1
                recent = [s for s in res.track if s.kind != "via"][-self.window:]
                if len(recent) < 3:
                    res.stopped_because = "boxed in: no room to probe"
                    break
                g = self._gradient([s.position for s in recent], [s.level_db for s in recent])
                heading = float(np.arctan2(g[1], g[0]))
                kind = "probe"
            tried = self.refusals
            left = self._left(here)
            nxt = self._advance_b(here, heading, step if left is None else min(step, max(self.min_step_m, left)), res, kind)
            if nxt[0] is None:
                if self.refusals >= self.max_refusals:
                    res.stopped_because = "the rover couldn't drive any closer"
                    break
                if self.refusals > tried:
                    last_dir = None  # still in the same place: don't read the next direction as a swing
                    continue
                if step > self.min_step_m:
                    step = max(self.min_step_m, step / 2)
                    continue
                way = []
                if not went_round:  # once per run: drive round the furniture and carry on from its far side
                    went_round = True
                    here, lv, b, way = self._far_side(here, b, res)
                if way:
                    for p in way[:-1]:
                        pos = self.go(tuple(p))
                        res.track.append(Step((float(pos[0]), float(pos[1])), float("nan"), "via"))
                    got = self._stop(tuple(way[-1]), "step", res)
                    if got[0] is not None:
                        here, lv, b = got
                        moves, step, last_dir, stall = moves + 1, self.min_step_m * 2, None, 0
                        best = max(best, lv)
                        if self._arrived(here, res):
                            res.stopped_because = "it's right by the sound"
                            return res
                        continue
                res.stopped_because = self._blocked(here, heading)
                break
            prev_dir = last_dir
            stuck = stuck + 1 if np.linalg.norm(nxt[0] - here) < 0.12 else 0
            here, lv, b = nxt
            moves += 1
            if self._arrived(here, res):
                res.stopped_because = "it's right by the sound"
                return res
            if stuck >= 2:
                res.stopped_because = self._blocked(here, heading)
                break
            steady = (b is not None and b.confidence >= self.trust and prev_dir is not None
                      and abs((b.deg - prev_dir + 180) % 360 - 180) <= 90 and not swung)
            if lv > best + self.min_gain_db:
                best, stall, excused = lv, 0, 0
                if steady and swings == 0 and (self._left(here) or 9.0) > 1.0:
                    step = min(self.step_m, step * 1.6)  # on its way again after a few quiet clips: speed up
            elif steady and step > self.min_step_m and excused < 2:
                excused += 1  # a clear, steady direction outranks a quieter clip or two (beeps and cries come and go)
            else:
                stall += 1
                step = max(self.min_step_m, step * 0.6)
                left = self._left(here)
                if stall >= (self.patience if left is None or left > 0.6 else min(2, self.patience)):
                    res.stopped_because = "it came round to the sound and stopped getting louder"
                    break
        else:
            res.stopped_because = "move limit reached"
        heard = [i for i, s in enumerate(res.track) if s.kind != "via"]
        best_i = max(heard, key=lambda i: res.track[i].level_db)
        # go back only for a clearly louder spot; within 1.5 dB it's already there
        if best_i != len(res.track) - 1 and res.track[best_i].level_db > res.track[-1].level_db + 1.5:
            target = res.track[best_i].position
            route = self.plan.plan(tuple(here), target) if not self.plan.segment_free(here, target) else []
            for p in route:
                here = np.asarray(self.go(p), float)
                res.track.append(Step((float(here[0]), float(here[1])), float("nan"), "via"))
            if self.plan.segment_free(here, target, margin=-0.05):
                here = np.asarray(self.go(target), float)
            lv, b = self.hear()
            res.track.append(self._step(here, lv, "return", b))
        return res
