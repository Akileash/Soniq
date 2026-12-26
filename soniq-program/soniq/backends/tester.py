"""The tester homes: random offline homes that are harder than the Soniq home (SYNTHETIC, like offline.py).

Each home has 2 to 5 rooms, open doorways, sometimes a shut door that leaks sound but can't be driven through,
random furniture, a random start and a random sound spot. Two more things can be switched on:
  second sound   a steady hum somewhere else, already on while Soniq learns the room
  stop and go    the sound pauses for a few seconds now and then
Same rules of sound as offline.py: 1/r falloff, 10 dB per wall, 3 dB to bend through an open doorway. New here:
sound passes a shut door with a 5 dB loss, and can go through several doorways in a row.
"""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np

from ..audio import SAMPLE_RATE, load_wav
from ..rl.core import crosses, drive_distance, free_grid, nearest_free_cell, cell_of, RES
from ..scene import FloorPlan
from .offline import ROOT, OfflineHome

RADIUS = 0.32
DOOR = 0.9
WALL_DB, SHUT_DB, BEND_DB = 10.0, 5.0, 3.0
SOUNDS = {"slow_leak": 0.0, "burst_pipe": 6.0, "fire_alarm": 10.0, "crying_baby": 4.0}
PEAK_DB = {"slow_leak": -14.0, "burst_pipe": -16.5, "fire_alarm": -3.0, "crying_baby": -11.0}  # loudness of each file as Soniq measures it


def _split(rng, room):
    """Cut a room in two with a wall that has one open doorway and sometimes a shut door as well."""
    x0, y0, x1, y1 = room
    vert = (x1 - x0) >= (y1 - y0)
    lo, hi, a, b = (x0, x1, y0, y1) if vert else (y0, y1, x0, x1)
    if hi - lo < 4.6:
        return None
    cut = rng.uniform(lo + 2.2, hi - 2.2)
    span = b - a
    doors = [rng.uniform(a + 0.25 + DOOR / 2, b - 0.25 - DOOR / 2)]
    shut = []
    if span > 3.2 and rng.random() < 0.6:
        for _ in range(20):
            d = rng.uniform(a + 0.25 + DOOR / 2, b - 0.25 - DOOR / 2)
            if abs(d - doors[0]) > DOOR + 0.4:
                shut.append(d)
                break
    box = lambda p, q: (cut - 0.05, p, cut + 0.05, q) if vert else (p, cut - 0.05, q, cut + 0.05)
    at = lambda p: (cut, p) if vert else (p, cut)
    gaps = sorted([(d - DOOR / 2, d + DOOR / 2) for d in doors + shut])
    walls, p = [], a
    for g0, g1 in gaps:
        walls.append(box(p, g0)); p = g1
    walls.append(box(p, b))
    left = (x0, y0, cut - 0.05, y1) if vert else (x0, y0, x1, cut - 0.05)
    right = (cut + 0.05, y0, x1, y1) if vert else (x0, cut + 0.05, x1, y1)
    return left, right, walls, [at(d) for d in doors], [(at(d), box(d - DOOR / 2, d + DOOR / 2)) for d in shut]


def _connected(bounds, boxes, doors):
    free = free_grid(np.array(bounds), np.array(boxes).reshape(-1, 4), RADIUS)
    i, j = cell_of(doors[0][0], doors[0][1], np.array(bounds), *free.shape)
    if not free[i, j]:
        i, j = nearest_free_cell(free, i, j)
    d = drive_distance(free, i, j, 1e9)
    return np.isfinite(d).sum() / max(1, free.sum()), free, np.isfinite(d)


def make_layout(seed: int) -> dict:
    """Walls, doors and furniture of one home, in the same shape as scenes/soniq_home.json."""
    rng = np.random.default_rng(seed)
    while True:
        w, h = rng.uniform(7.0, 11.0), rng.uniform(5.0, 7.5)
        bounds = (-w / 2, -h / 2, w / 2, h / 2)
        rooms, walls, doors, shut = [bounds], [], [], []
        want = int(rng.choice([2, 3, 4, 5], p=[0.25, 0.35, 0.25, 0.15]))
        for _ in range(30):
            if len(rooms) >= want:
                break
            k = int(np.argmax([(r[2] - r[0]) * (r[3] - r[1]) * rng.uniform(0.6, 1) for r in rooms]))
            cut = _split(rng, rooms[k])
            if cut is None:
                continue
            left, right, ws, ds, sh = cut
            # a new wall may not end in an older doorway
            if any(min(abs(x - b[0]), abs(x - b[2])) < 0.75 and b[1] - 0.6 < y < b[3] + 0.6 for x, y in doors + [s[0] for s in shut] for b in ws if b[2] - b[0] > 0.2) \
               or any(min(abs(y - b[1]), abs(y - b[3])) < 0.75 and b[0] - 0.6 < x < b[2] + 0.6 for x, y in doors + [s[0] for s in shut] for b in ws if b[3] - b[1] > 0.2):
                continue
            rooms[k:k + 1] = [left, right]
            walls += ws; doors += ds; shut += sh
        if len(rooms) < 2:
            continue
        boxes = list(walls) + [s[1] for s in shut]
        part, _, _ = _connected(bounds, boxes, doors)
        if part < 0.999:
            continue
        furniture = []
        for room in rooms:
            for _ in range(int(rng.integers(1, 5))):
                a, b = rng.uniform(0.4, 1.6), rng.uniform(0.35, 0.8)
                if rng.random() < 0.5:
                    a, b = b, a
                if a > room[2] - room[0] - 0.2 or b > room[3] - room[1] - 0.2:
                    continue
                x, y = rng.uniform(room[0], room[2] - a), rng.uniform(room[1], room[3] - b)
                side = rng.integers(0, 5)  # mostly against a wall
                x = room[0] if side == 0 else room[2] - a if side == 1 else x
                y = room[1] if side == 2 else room[3] - b if side == 3 else y
                new = (x, y, x + a, y + b)
                if any(np.hypot(max(x - d[0], 0, d[0] - x - a), max(y - d[1], 0, d[1] - y - b)) < 0.85 for d in doors):
                    continue
                part, _, _ = _connected(bounds, boxes + furniture + [new], doors)
                if part > 0.97:
                    furniture.append(new)
        return {
            "name": f"Soniq tester home {seed} (random, offline)", "bounds": [round(v, 3) for v in bounds],
            "robot": {"start": [0, 0], "radius": RADIUS, "z": 0.06},
            "obstacles": {**{f"furniture_{i}": [round(v, 3) for v in f] for i, f in enumerate(furniture)},
                          **{f"wall_{i}": [round(v, 3) for v in f] for i, f in enumerate(walls)},
                          **{f"shut_door_{i}": [round(v, 3) for v in s[1]] for i, s in enumerate(shut)}},
            "walls": {**{f"wall_{i}": [round(v, 3) for v in f] for i, f in enumerate(walls)},
                      **{f"shut_door_{i}": [round(v, 3) for v in s[1]] for i, s in enumerate(shut)}},
            "doorways": {f"door_{i}": [round(v, 3) for v in d] for i, d in enumerate(doors)},
            "shut_doors": {f"shut_door_{i}": [round(v, 3) for v in s[0]] for i, s in enumerate(shut)},
        }


class Sound2D:
    """Every way sound gets from a source to a spot: straight (minus walls), or round through doorways."""

    def __init__(self, walls, loss, doors, door_loss, own, source):
        self.walls, self.loss, self.doors, self.door_loss, self.own = walls, loss, doors, door_loss, own
        self.source = np.asarray(source, float)
        n = len(doors)
        self.via = [(np.inf, np.inf)] * n  # (metres, dB lost) from each doorway on to the source
        score = lambda v: 20 * np.log10(max(0.25, v[0])) + v[1] if np.isfinite(v[0]) else np.inf
        for k in range(n):
            if self._clear(doors[k], self.source, k):
                self.via[k] = (float(np.linalg.norm(doors[k] - self.source)), door_loss[k])
        for _ in range(3):
            for k in range(n):
                for m in range(n):
                    if m != k and np.isfinite(self.via[m][0]) and self._clear(doors[k], doors[m], k, m):
                        v = (self.via[m][0] + float(np.linalg.norm(doors[k] - doors[m])), self.via[m][1] + door_loss[k])
                        if score(v) < score(self.via[k]) - 1e-9:
                            self.via[k] = v

    def _clear(self, a, b, *skip):
        own = {self.own[k] for k in skip}
        return not any(i not in own and crosses(a[0], a[1], b[0], b[1], w) for i, w in enumerate(self.walls))

    def paths(self, p):
        """[(direction in degrees, level in dB re 1 m, metres)]"""
        p = np.asarray(p, float)
        d = self.source - p
        r = float(np.linalg.norm(d))
        lost = sum(l for w, l in zip(self.walls, self.loss) if crosses(p[0], p[1], self.source[0], self.source[1], w))
        out = [(float(np.degrees(np.arctan2(d[1], d[0]))), -20 * np.log10(max(0.25, r)) - lost, r)]
        for k, door in enumerate(self.doors):
            m, db = self.via[k]
            if np.isfinite(m) and self._clear(p, door, k):
                e = door - p
                r = float(np.linalg.norm(e)) + m
                out.append((float(np.degrees(np.arctan2(e[1], e[0]))), -20 * np.log10(max(0.25, r)) - db, r))
        return out


def acoustics(scene, source):
    walls = np.array(list(scene["walls"].values()), float).reshape(-1, 4)
    names = list(scene["walls"])
    loss = [SHUT_DB if n.startswith("shut_door") else WALL_DB for n in names]
    doors = [np.array(v, float) for v in scene["doorways"].values()] + [np.array(v, float) for v in scene["shut_doors"].values()]
    dl = [BEND_DB] * len(scene["doorways"]) + [BEND_DB + SHUT_DB] * len(scene["shut_doors"])
    own = [-1] * len(scene["doorways"]) + [names.index(k) for k in scene["shut_doors"]]
    return Sound2D(walls, loss, doors, dl, own, source)


def make_case(seed: int, sound: str, second: bool | None = None, stop_go: bool | None = None, scene: dict | None = None) -> dict:
    """One test: a home (random unless given), a start, a sound spot and the extras. Only spots a rover could stop
    within 0.7 m of in clear view, and that Soniq can hear from the start, count."""
    rng = np.random.default_rng([seed, 77])
    given = scene is not None
    scene = json.loads(json.dumps(scene)) if given else make_layout(seed)
    scene.setdefault("shut_doors", {})
    second = bool(rng.random() < 0.5) if second is None else second
    stop_go = bool(rng.random() < 0.4) if stop_go is None else stop_go
    b = np.array(scene["bounds"], float)
    free = free_grid(b, np.array(list(scene["obstacles"].values()), float).reshape(-1, 4), RADIUS)
    cells = np.argwhere(free)
    xy = np.c_[b[0] + RES / 2 + cells[:, 0] * RES, b[1] + RES / 2 + cells[:, 1] * RES]
    solid = np.array(list(scene["walls"].values()), float).reshape(-1, 4)
    for _ in range(5000):
        k = int(rng.integers(len(xy)))
        start = np.array(scene["robot"]["start"], float) if given else xy[k]
        src = rng.uniform(b[:2] + 0.05, b[2:] - 0.05)
        if np.linalg.norm(src - start) < 2.5 or any(w[0] - .03 < src[0] < w[2] + .03 and w[1] - .03 < src[1] < w[3] + .03 for w in solid):
            continue
        close = xy[np.linalg.norm(xy - src, axis=1) < 0.7]
        close = [c for c in close if not any(crosses(c[0], c[1], src[0], src[1], w) for w in solid)]
        if not close:
            continue
        i, j = cell_of(start[0], start[1], b, *free.shape)
        i, j = nearest_free_cell(free, i, j)
        d = drive_distance(free, i, j, 1e9)
        ci, cj = cell_of(close[0][0], close[0][1], b, *free.shape)
        if not np.isfinite(d[ci, cj]):
            continue
        gain = SOUNDS[sound]
        one_m = gain - 20 + PEAK_DB[sound]
        here = max(p[1] for p in acoustics(scene, src).paths(start)) + one_m
        hum = None
        if second:
            for _ in range(50):
                q = rng.uniform(b[:2] + 0.1, b[2:] - 0.1)
                if np.linalg.norm(q - src) < 1.8 or np.linalg.norm(q - start) < 1.0:
                    continue
                level = one_m + 20 - rng.uniform(4, 14)
                if max(p[1] for p in acoustics(scene, q).paths(start)) + level - 20 < here - 12:  # Soniq reacts to +10 dB over the room
                    hum = {"position": [round(float(v), 3) for v in q], "level_db": round(float(level), 1)}
                    break
            if hum is None:
                continue
        if here < -62 + 12:
            continue
        break
    else:
        raise RuntimeError(f"no fair spot in home {seed}")
    if not given:
        scene["robot"]["start"] = [round(float(v), 3) for v in start]
    scene["test_sounds"] = {sound: {"position": [round(float(v), 3) for v in src], "file": os.path.abspath(os.path.join(ROOT, "sounds", f"{sound}.wav")),
                                    "level_db": gain, "kind": "synthetic" if sound == "fire_alarm" else "recorded (CC0)"}}
    scene["second_sound"] = hum
    scene["stop_go"] = [[round(float(rng.uniform(5, 12)), 1), round(float(rng.uniform(4, 12)), 1)] for _ in range(12)] if stop_go else None
    scene["case"] = {"seed": seed, "sound": sound, "rooms": len(scene["doorways"]) + 1, "shut_doors": len(scene["shut_doors"]),
                     "second_sound": hum is not None, "stop_go": bool(stop_go)}
    return scene


class TesterHome(OfflineHome):
    """Same robot interface as OfflineHome, in a tester home."""

    DRIVE_MPS = 0.3  # the pauses run on while it drives

    def __init__(self, scene: dict, seed: int = 0, quiet_clips: int = 3):
        self.scene = scene
        sound = next(iter(scene["test_sounds"]))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(scene, f)
        super().__init__(f.name, sound, quiet_clips=quiet_clips, seed=seed)
        os.unlink(f.name)
        self.sound_paths = acoustics(scene, self.source)
        hum = scene.get("second_sound")
        self.hum_paths = acoustics(scene, hum["position"]) if hum else None
        if hum:  # a fan-like hum: low, steady noise
            n = SAMPLE_RATE * 12
            S = np.fft.rfft(np.random.default_rng(seed + 1).standard_normal(n))
            f = np.maximum(np.fft.rfftfreq(n, 1 / SAMPLE_RATE), 1.0)
            x = np.fft.irfft(S * (f / 300) ** -1.0 * (f < 3500) / (1 + (150 / f) ** 6), n)  # small mics hear little below 150 Hz
            self.hum = (x / np.sqrt(np.mean(x ** 2))).astype(np.float32) * 10 ** ((hum["level_db"] - 20) / 20)
        self.hum_t = 0
        self.gate = None
        if scene.get("stop_go"):
            g = np.concatenate([np.r_[np.ones(int(a * SAMPLE_RATE)), np.zeros(int(b * SAMPLE_RATE))] for a, b in scene["stop_go"]])
            self.gate = g.astype(np.float32)

    def describe_source(self) -> str:
        extra = (" plus a second, steady sound" if self.hum_paths else "") + (", stops and starts" if self.gate is not None else "")
        return f"tester home (synthetic room acoustics, random layout); test sound '{self.sound}' is {self.kind}{extra}"

    def go(self, target):
        before = self.pos.copy()
        out = super().go(target)
        self.t += int(np.linalg.norm(self.pos - before) / self.DRIVE_MPS * SAMPLE_RATE)
        return out

    def _render(self, sig, paths, amp=1.0):
        """The 16 mics' signals: plane waves from every path plus 8 echoes, added up per frequency."""
        from ..array import SPEED_OF_SOUND, mic_positions

        n = len(sig)
        nfft = 1 << int(np.ceil(np.log2(n + 512)))
        f = np.fft.rfftfreq(nfft, 1 / SAMPLE_RATE)
        near, top = min(r for _, _, r in paths), max(db for _, db, _ in paths)
        waves = [(deg, 10 ** (db / 20), (r - near) / 343.0) for deg, db, r in paths]
        waves += [(float(self.rng.uniform(0, 360)), 10 ** ((top - self.rng.uniform(6, 14)) / 20), self.rng.uniform(0.002, 0.020))
                  for _ in range(self.reflections)]
        mics = mic_positions(self.heading)
        H = np.zeros((16, len(f)), complex)
        for deg, a, lag in waves:
            lead = mics @ np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]) / SPEED_OF_SOUND - lag
            step = np.exp(2j * np.pi * f[1] * lead)  # e^(j2 pi f t) by repeated multiplication is exact enough here
            H += a * np.exp(np.outer(np.log(step), np.arange(len(f))))
        return np.fft.irfft(np.fft.rfft(sig, nfft) * H, nfft)[:, :n] * amp

    def listen_array(self, seconds: float) -> np.ndarray:
        n = int(seconds * SAMPLE_RATE)
        out = (self.rng.standard_normal((16, n)) * self.bg)
        if self.hum_paths:
            sig = self.hum[(np.arange(n) + self.hum_t) % len(self.hum)]
            self.hum_t += n
            out += self._render(sig, self.hum_paths.paths(self.pos))
        if self.quiet_left > 0:
            self.quiet_left -= 1
            return out.astype(np.float32)
        k = np.arange(n) + self.t
        sig = self.wav[k % len(self.wav)]
        if self.gate is not None:
            sig = sig * self.gate[k % len(self.gate)]
        self.t += n
        out += self._render(sig, self.sound_paths.paths(self.pos), 10 ** ((self.gain_db - 20) / 20))
        return out.astype(np.float32)

    def listen(self, seconds: float) -> np.ndarray:
        n = int(seconds * SAMPLE_RATE)
        out = self.rng.standard_normal(n) * self.bg
        if self.hum_paths:
            out = out + self.hum[(np.arange(n) + self.hum_t) % len(self.hum)] * 10 ** (max(p[1] for p in self.hum_paths.paths(self.pos)) / 20)
            self.hum_t += n
        if self.quiet_left > 0:
            self.quiet_left -= 1
            return out.astype(np.float32)
        k = np.arange(n) + self.t
        sig = self.wav[k % len(self.wav)]
        if self.gate is not None:
            sig = sig * self.gate[k % len(self.gate)]
        self.t += n
        return (out + sig * 10 ** ((max(p[1] for p in self.sound_paths.paths(self.pos)) + self.gain_db - 20) / 20)).astype(np.float32)
