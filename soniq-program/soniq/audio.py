"""Hearing: loudness of a short clip, the room's background level, and when a sound counts as "something happened".

Nothing here knows which sounds exist. A sound is anything clearly louder than the room.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
import wave

import numpy as np

SAMPLE_RATE = 16_000  # everything inside Soniq runs at 16 kHz mono (YAMNet's rate)


def load_wav(path: str, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a PCM WAV as mono float32 in [-1, 1] at `rate`."""
    from scipy.signal import resample_poly

    with wave.open(path) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    a = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if sw == 1:
        a = (a - 128.0) / 128.0
    else:
        a /= float(2 ** (8 * sw - 1))
    a = a.reshape(-1, ch).mean(axis=1)
    if sr != rate:
        g = gcd(sr, rate)
        a = resample_poly(a, rate // g, sr // g).astype(np.float32)
    return a


def level_db(clip: np.ndarray, frame: int = 800, percentile: float = 98.0) -> float:
    """Loudness of a clip in dBFS.

    Uses the 98th percentile of 50 ms frame energies rather than the mean, so a sound
    that comes and goes (a drip, a cry, a beeping alarm) is measured by its loud parts.
    A (mics, samples) array gives the power averaged over the mics. With a pure tone like a smoke alarm,
    echoes can cancel at one mic, so a single mic jumps by 10 dB or more without the rover moving.
    """
    clip = np.asarray(clip, dtype=np.float32)
    if clip.ndim == 2:
        clip = np.sqrt((clip ** 2).mean(axis=0))
    if clip.size < frame:
        frame = max(1, clip.size)
    n = clip.size // frame
    if n == 0:
        return -120.0
    e = (clip[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
    p = float(np.percentile(e, percentile))
    return 10.0 * np.log10(max(p, 1e-12))


@dataclass
class Detector:
    """Learns the room's background level, then flags anything `margin_db` louder."""

    margin_db: float = 10.0
    learn_clips: int = 3
    _floor: list[float] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return len(self._floor) >= self.learn_clips

    @property
    def floor_db(self) -> float:
        return float(np.median(self._floor)) if self._floor else -120.0

    def learn(self, clip: np.ndarray) -> None:
        self._floor.append(level_db(clip))

    def heard(self, clip: np.ndarray) -> tuple[bool, float]:
        """(something louder than the room?, clip level in dBFS)."""
        lv = level_db(clip)
        return (self.ready and lv >= self.floor_db + self.margin_db), lv
