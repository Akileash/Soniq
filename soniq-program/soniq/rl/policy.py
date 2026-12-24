"""The learned planner's network in plain numpy, so running it needs no training libraries."""
from __future__ import annotations

import os

import numpy as np

from .core import F_CAND, F_GLOB, F_PAIR, NB, NC, NH, observe

WEIGHTS = os.path.join(os.path.dirname(__file__), "policy.npz")
STOP, LISTEN = 0, 1


class Policy:
    def __init__(self, path: str = WEIGHTS):
        d = np.load(path)
        self.w = {k: d[k].astype(np.float32) for k in d.files}

    def _lin(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def scores(self, pair, cand, glob, mask):
        relu = lambda v: np.maximum(v, 0)
        z = relu(self._lin("p2", relu(self._lin("p1", pair)))) * pair[..., 7:8]
        z = np.concatenate([z.sum(1) / 4, z.max(1), cand, np.repeat(glob[None], len(cand), 0)], -1)
        s = self._lin("c3", relu(self._lin("c2", relu(self._lin("c1", z)))))[:, 0]
        s[~mask] = -np.inf
        return s

    def rank(self, plan, heard, floor_db: float):
        """heard: [(x, y, level_db, Bearing, share of the new sound)]. Returns (spots, scores): spot 0 = stop here, 1 = listen again."""
        n = len(heard)
        hx, hy, hdb, hdeg, hconf, hnew = (np.array(v, float) for v in zip(*[(x, y, lv, b.deg, b.confidence, w) for x, y, lv, b, w in heard]))
        hpow = np.stack([np.asarray(b.power, float)[:: 360 // NB] for _, _, _, b, _ in heard])
        pair, cand = np.zeros((NC, NH, F_PAIR), np.float32), np.zeros((NC, F_CAND), np.float32)
        glob, spots, mask = np.zeros(F_GLOB, np.float32), np.zeros((NC, 2)), np.zeros(NC, bool)
        walls = np.array(list(plan.walls.values()), float).reshape(-1, 4)
        doors = np.array(list(plan.doorways.values()), float).reshape(-1, 2)
        observe(np.array(plan.bounds, float), plan._grid()[2], walls, doors, hx, hy, hdb, hdeg, hconf, hpow, hnew, n, float(floor_db), n - 1,
                pair, cand, glob, spots, mask)
        return spots, self.scores(pair, cand, glob, mask)
