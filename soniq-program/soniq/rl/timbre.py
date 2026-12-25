"""Is this still the sound Soniq set off for, or just the room?

While it learns the room, Soniq also keeps the room's spectrum (a fan, a TV). When something new sounds, it keeps
that spectrum too. At every stop it works out how much of what it hears is the new sound (0 = only the room,
1 = only the new sound), so a hum or a pause doesn't pass for the thing it's looking for.
"""
from __future__ import annotations

import numpy as np

from .core import njit

BANDS = 24
LOW, HIGH = 250.0, 4000.0


def bands(x, fs: int = 16_000, frame: int = 2048) -> np.ndarray:
    """Mean power in 24 bands from 250 to 4000 Hz. x: (n,) or (mics, n)."""
    x = np.atleast_2d(np.asarray(x, float))
    k = x.shape[1] // frame
    F = np.abs(np.fft.rfft(x[:, : k * frame].reshape(len(x), k, frame) * np.hanning(frame), axis=2)) ** 2
    f = np.fft.rfftfreq(frame, 1 / fs)
    P = F.mean(axis=(0, 1))
    edge = np.linspace(LOW, HIGH, BANDS + 1)
    return np.array([P[(f >= a) & (f < b)].mean() for a, b in zip(edge[:-1], edge[1:])]) + 1e-12


MIX = np.array([0.0, 0.03, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97, 0.99])


@njit(cache=True)
def share(spec, room, new, weight):
    """Which mix of the two spectra has the same shape as what it hears now? Compared in dB, the bands that carry
    most of either sound count most, and loudness is left out (it changes as the rover drives).
    Also fills weight: per band, how much of the power is the new sound, so direction finding can listen there."""
    n = spec.shape[0]
    sn, sr = new.sum(), room.sum()
    q = np.empty(n)
    for k in range(n):
        q[k] = max(new[k] / sn, room[k] / sr)
    q /= q.sum()
    best, out = 1e18, 0.0
    d = np.empty(n)
    for m in MIX:
        mean = 0.0
        for k in range(n):
            d[k] = 10 * np.log10(spec[k] / (m * new[k] / sn + (1 - m) * room[k] / sr + 1e-30))
            mean += q[k] * d[k]
        err = 0.0
        for k in range(n):
            err += q[k] * min(abs(d[k] - mean), 12.0)
        if err < best:
            best, out = err, m
    for k in range(n):
        a, b = out * new[k] / sn, (1 - out) * room[k] / sr
        weight[k] = max(a / (a + b + 1e-30), 0.01) if out > 0 else 1.0
    return out


def focus(clip, room, new):
    """(share of the new sound, weight per band) for what the mics just heard."""
    w = np.ones(BANDS)
    return float(share(bands(clip), room, new, w)), w
