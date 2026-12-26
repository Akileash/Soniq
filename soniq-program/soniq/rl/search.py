"""Choosing the next stop with the learned planner (reinforcement learning), with the rules as the safety net.

The policy only picks WHERE to go next out of spots the floor plan says are free. Driving there, furniture checks,
hearing, naming, the picture and the report are the same code as before. If the policy gets stuck (too many stops,
the same spot again and again, drives refused, or an error), the rules take over from where the rover stands.
"""
from __future__ import annotations

import numpy as np

from ..search import BearingSearch, SearchResult, Step
from .policy import LISTEN, STOP, Policy


class LearnedSearch(BearingSearch):
    def __init__(self, *a, floor_db: float = -62.0, policy: Policy | None = None, max_stops: int = 14, share=None, **kw):
        super().__init__(*a, **kw)
        self.floor_db, self.policy, self.max_stops = floor_db, policy or Policy(), max_stops
        self.share = share or (lambda: 1.0)  # how much of the last clip was the new sound
        self.note = "learned planner all the way"

    def _rules(self, why: str, res: SearchResult, here) -> SearchResult:
        self.note = f"rules took over: {why}"
        rest = super().run(tuple(here))
        res.track += rest.track
        res.stopped_because = rest.stopped_because
        return res

    def _drive(self, here, spot, res):
        """Drive to the spot on a checked path. Returns the new position, or None if it couldn't."""
        way, cur = self.plan.plan(tuple(here), tuple(spot)), np.asarray(here, float)
        if way and self.plan.look_aside:  # it sounds like water and could be close: no long drives until it knows
            first = np.asarray(way[0], float) - cur
            way = [tuple(cur + first * min(1.0, self.step_m / max(1e-6, float(np.linalg.norm(first)))))]
        for p in way:
            if not self.plan.segment_free(cur, p, margin=-0.05):
                return None
            cur = np.asarray(p, float)
        if not way:
            return None
        for k, p in enumerate(way):
            before = here
            here = np.asarray(self.go(tuple(p)), float)
            if np.linalg.norm(np.asarray(p, float) - before) > 0.15 and np.linalg.norm(here - before) < 0.04:
                self.plan.avoid(p, before)  # the sim refused: keep off that spot for the rest of the run
                self.refusals += 1
                return None
            if k < len(way) - 1:
                res.track.append(Step((float(here[0]), float(here[1])), float("nan"), "via"))
        return here

    def run(self, start) -> SearchResult:
        res, heard, visits = SearchResult(), [], {}
        here = np.asarray(start, float)
        lv, b = self.hear()
        res.track.append(self._step(here, lv, "start", b))
        heard.append((here[0], here[1], lv, b, self.share()))
        here, lv, b = self._listen_aside(here, lv, b, res)
        if len(res.track) > 1:
            heard.append((here[0], here[1], lv, b, self.share()))
        while len(heard) <= self.max_stops:
            try:
                spots, score = self.policy.rank(self.plan, heard, self.floor_db)
            except Exception as e:
                return self._rules(f"the policy failed ({e.__class__.__name__})", res, here)
            c = int(np.argmax(score))
            if c == STOP:
                res.stopped_because = "the learned planner says it's right by the sound"
                return res
            if c != LISTEN:
                key = tuple(np.round(spots[c], 2))
                visits[key] = visits.get(key, 0) + 1
                if visits[key] > 2:
                    return self._rules("it kept going back to the same spot", res, here)
                new = self._drive(here, spots[c], res)
                if new is None:
                    if self.refusals >= 4 or visits[key] > 1:
                        return self._rules("the rover couldn't drive where it wanted", res, here)
                    here = np.asarray(res.track[-1].position, float)
                    continue
                here = new
            lv, b = self.hear()
            res.track.append(self._step(here, lv, "probe" if c == LISTEN else "step", b))
            heard.append((here[0], here[1], lv, b, self.share()))
            e = self.where()  # it learned in dry homes, where it could always get closer: at the water's edge it's there
            if e and self.plan.water_stops(here, (e["x"], e["y"])) and self._arrived(here, res):
                res.stopped_because = "it's right by the sound"
                return res
        return self._rules("too many stops", res, here)
