"""The offline home: a stand-in for the simulator so Soniq can run and be tested without a Cyberwave account.

SYNTHETIC. Loudness falls off with distance (1/r, about 6 dB per doubling) and each interior wall between the
sound and the robot costs 10 dB, on top of a quiet room hiss. The sounds themselves are the real files from
the scene. This is a model of a room, not a recording of one, and every report from it says so.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from ..audio import SAMPLE_RATE, load_wav
from ..scene import FloorPlan

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


class OfflineHome:
    def __init__(self, scene_path: str, sound: str, quiet_clips: int = 3, seed: int = 0,
                 background_dbfs: float = -62.0, wall_loss_db: float = 10.0, out_dir: Optional[str] = None):
        with open(scene_path) as f:
            d = json.load(f)
        self.plan = FloorPlan.load(scene_path)
        if sound not in d["test_sounds"]:
            raise ValueError(f"unknown test sound {sound!r}; choose from {', '.join(d['test_sounds'])}")
        src = d["test_sounds"][sound]
        self.sound, self.kind = sound, src["kind"]
        self.source = np.asarray(src["position"], float)
        self.wav = load_wav(os.path.join(os.path.dirname(scene_path), "..", src["file"]))
        self.wav /= max(1e-9, float(np.max(np.abs(self.wav))))
        self.gain_db = float(src.get("level_db", 0.0))
        self.pos = np.asarray(self.plan.start, float)
        self.rng = np.random.default_rng(seed)
        self.bg = 10 ** (background_dbfs / 20.0)
        self.wall_loss_db = wall_loss_db
        self.doorways = [np.asarray(v, float) for v in d.get("doorways", {}).values()]
        self.quiet_left = quiet_clips  # the sound starts after this many clips, so the room can be learned
        self.t = 0
        self.heading = 0.0
        self.reflections = 8
        self.travelled = 0.0
        self.out_dir = out_dir
        self.reports: list = []

    # Robot interface ------------------------------------------------------------------------------------------
    def describe_source(self) -> str:
        return (f"offline home model (synthetic room acoustics: 1/r falloff, {self.wall_loss_db:.0f} dB per wall, sound also bends through open doorways; "
                f"16-mic array signals simulated from those paths plus 8 wall reflections); "
                f"test sound '{self.sound}' is {self.kind}")

    def position(self):
        return tuple(self.pos)

    def turn_to(self, point) -> float:
        d = np.asarray(point, float) - self.pos
        self.heading = float(np.arctan2(d[1], d[0]))
        return 0.0

    def go(self, target):
        target = np.asarray(target, float)
        if not self.plan.segment_free(self.pos, target, margin=-0.06):
            raise RuntimeError(f"offline home: move {self.pos} -> {target} hits something")
        step = target - self.pos
        if np.linalg.norm(step) > 1e-3:
            self.heading = float(np.arctan2(step[1], step[0]))  # the rover faces the way it drove
        self.travelled += float(np.linalg.norm(step))
        self.pos = target
        return tuple(self.pos)

    def _path_db(self, a, b) -> float:
        r = max(0.25, float(np.linalg.norm(a - b)))
        return -20 * np.log10(r) - self.plan.walls_crossed(a, b) * self.wall_loss_db

    def _gain(self) -> float:
        # straight through (losing 10 dB per wall), or around through an open doorway (3 dB bend loss),
        # whichever is louder; sound in a real home does both
        paths = [self._path_db(self.pos, self.source)]
        for door in self.doorways:
            r = max(0.25, float(np.linalg.norm(self.pos - door) + np.linalg.norm(door - self.source)))
            if self.plan.walls_crossed(self.pos, door) == 0 and self.plan.walls_crossed(door, self.source) == 0:
                paths.append(-20 * np.log10(r) - 3.0)
        best = max(paths)
        return 10 ** ((self.gain_db + best - 20.0) / 20.0)

    def listen(self, seconds: float) -> np.ndarray:
        n = int(seconds * SAMPLE_RATE)
        hiss = self.rng.standard_normal(n).astype(np.float32) * self.bg
        if self.quiet_left > 0:
            self.quiet_left -= 1
            return hiss
        start = self.t % len(self.wav)
        idx = (np.arange(n) + start) % len(self.wav)
        self.t += n
        return (self.wav[idx] * self._gain() + hiss).astype(np.float32)

    def _paths(self):
        """Every way the sound reaches the rover: (arrival direction in degrees, amplitude). Straight through
        (10 dB per wall) and around through each open doorway (3 dB bend loss)."""
        out = []
        r = max(0.25, float(np.linalg.norm(self.pos - self.source)))
        d = self.source - self.pos
        out.append((float(np.degrees(np.arctan2(d[1], d[0]))),
                    10 ** ((self.gain_db - 20 * np.log10(r) - self.plan.walls_crossed(self.pos, self.source) * self.wall_loss_db - 20) / 20)))
        for door in self.doorways:
            if self.plan.walls_crossed(self.pos, door) == 0 and self.plan.walls_crossed(door, self.source) == 0:
                rr = max(0.25, float(np.linalg.norm(self.pos - door) + np.linalg.norm(door - self.source)))
                dd = door - self.pos
                out.append((float(np.degrees(np.arctan2(dd[1], dd[0]))), 10 ** ((self.gain_db - 20 * np.log10(rr) - 3 - 20) / 20)))
        return out

    def listen_array(self, seconds: float) -> np.ndarray:
        """What the 16 mics hear (SYNTHETIC): each sound path as a plane wave from its direction, plus a few
        weaker wall reflections (8, 6-14 dB down) from random directions and independent hiss on every mic."""
        from ..array import plane_wave

        n = int(seconds * SAMPLE_RATE)
        hiss = self.rng.standard_normal((16, n)).astype(np.float32) * self.bg
        if self.quiet_left > 0:
            self.quiet_left -= 1
            return hiss
        start = self.t % len(self.wav)
        sig = self.wav[(np.arange(n) + start) % len(self.wav)]
        self.t += n
        paths = self._paths()
        out = sum(plane_wave(sig, deg, self.heading) * a for deg, a in paths)
        loudest = max(a for _, a in paths)
        for _ in range(self.reflections):  # wall reflections: 6-14 dB down, 2-20 ms late, from anywhere
            lag = int(self.rng.uniform(0.002, 0.020) * SAMPLE_RATE)
            echo = np.r_[np.zeros(lag), sig[:-lag]]
            out = out + plane_wave(echo, float(self.rng.uniform(0, 360)), self.heading) * loudest * 10 ** (-self.rng.uniform(6, 14) / 20)
        return (out + hiss).astype(np.float32)

    def look(self, prompt: str, toward=None, height: float = 0.0):
        return None, None  # no camera offline

    def report(self, report, picture) -> None:
        self.reports.append(report)
