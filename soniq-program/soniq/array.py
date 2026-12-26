"""Which way is the sound? SRP-PHAT on the rover's 16-mic array.

The mic positions are the real channel layout of the Cyberwave mic-array twin (4 x 4, 42 mm pitch, snake
channel order), read from the twin on Dec 7 2026. SRP-PHAT adds up the phase-only cross-correlation of every
mic pair (120 pairs) for each direction it could come from and picks the strongest.

Bearings are in the world frame, degrees, 0 = +x, counter-clockwise. The array is assumed level and turned
with the rover's heading, which the caller passes in.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import SAMPLE_RATE

SPEED_OF_SOUND = 343.0
TWIN_XY = np.array([
    (-0.021, -0.0412), (-0.063, -0.0412), (-0.021, 0.0008), (-0.063, 0.0008),
    (-0.021, 0.0428), (-0.063, 0.0428), (-0.021, 0.0848), (-0.063, 0.0848),
    (0.063, 0.0848), (0.021, 0.0848), (0.063, 0.0428), (0.021, 0.0428),
    (0.063, 0.0008), (0.021, 0.0008), (0.063, -0.0412), (0.021, -0.0412),
])
MICS = TWIN_XY - TWIN_XY.mean(axis=0)  # centred, metres, array frame
PAIRS = [(i, j) for i in range(len(MICS)) for j in range(i + 1, len(MICS))]
BAND_HZ = (250.0, 4000.0)  # 42 mm pitch aliases above ~4 kHz


@dataclass
class Bearing:
    deg: float          # world frame
    confidence: float   # 0..1, how much the best direction stands out
    power: np.ndarray   # power per degree (360), for the phone's compass


def mic_positions(heading_rad: float = 0.0) -> np.ndarray:
    c, s = np.cos(heading_rad), np.sin(heading_rad)
    return MICS @ np.array([[c, s], [-s, c]])


def srp_phat(x: np.ndarray, heading_rad: float = 0.0, fs: int = SAMPLE_RATE, frame: int = 2048,
             up: int = 8, weight=None) -> Bearing:
    """x: (16, n) samples. Averages cross-spectra over frames, then looks up each pair's correlation at the
    delay every direction would give. weight: optional, how much to trust each of equal slices of BAND_HZ
    (listening for one sound among others); None treats them all the same."""
    x = np.asarray(x, float)
    m, n = x.shape
    hop = frame // 2
    win = np.hanning(frame)
    starts = range(0, max(1, n - frame + 1), hop)
    F = np.fft.rfftfreq(frame, 1 / fs)
    band = (F >= BAND_HZ[0]) & (F <= BAND_HZ[1])
    trust = band.astype(float)
    if weight is not None:
        k = np.clip(((F - BAND_HZ[0]) / (BAND_HZ[1] - BAND_HZ[0]) * len(weight)).astype(int), 0, len(weight) - 1)
        trust = trust * np.asarray(weight, float)[k]
    X = np.stack([np.fft.rfft(x[:, s:s + frame] * win, axis=1) for s in starts])  # (frames, 16, bins)
    nfft = frame * up
    pos = mic_positions(heading_rad)
    az = np.radians(np.arange(360))
    u = np.stack([np.cos(az), np.sin(az)], axis=1)
    delay = (pos @ u.T) / SPEED_OF_SOUND  # (16, 360): how much earlier each mic hears a sound from az
    P = np.zeros(360)
    for i, j in PAIRS:
        G = (X[:, i] * np.conj(X[:, j])).mean(axis=0)
        G = trust * (G / (np.abs(G) + 1e-12))
        cc = np.fft.irfft(G, nfft)  # correlation at lag k/(fs*up)
        lag = (delay[i] - delay[j]) * fs * up  # mic i leads by this many (upsampled) samples
        k = np.round(-lag).astype(int) % nfft
        P += cc[k]
    P -= P.min()
    best = int(np.argmax(P))
    conf = float((P[best] - np.median(P)) / (P[best] + 1e-12))
    return Bearing(float(best), max(0.0, min(1.0, conf)), P / (P.max() + 1e-12))


def plane_wave(sig: np.ndarray, from_deg: float, heading_rad: float = 0.0, fs: int = SAMPLE_RATE) -> np.ndarray:
    """What the 16 mics hear from a far-away source in direction `from_deg` (for the offline home, SYNTHETIC)."""
    u = np.array([np.cos(np.radians(from_deg)), np.sin(np.radians(from_deg))])
    lead = (mic_positions(heading_rad) @ u) / SPEED_OF_SOUND  # seconds each mic hears it early
    n = len(sig)
    nfft = 1 << int(np.ceil(np.log2(n + 64)))
    S = np.fft.rfft(sig, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return np.stack([np.fft.irfft(S * np.exp(2j * np.pi * f * t), nfft)[:n] for t in lead])


def triangulate(stops: list[dict], trust: float = 0.35) -> dict | None:
    """Where do the directions heard at each stop cross? A weighted least-squares point closest to every
    bearing line (louder, surer stops count more). Built only from Soniq's own measurements.

    stops: dicts with x, y, db, bearing (deg) and confidence. Returns {"x", "y", "spread_m", "used"} or None
    when the lines don't cross well enough to say (fewer than two usable, or nearly parallel)."""
    rows = [s for s in stops if s.get("bearing") is not None and (s.get("confidence") or 0) >= trust
            and s.get("db") is not None]
    if len(rows) < 2:
        return None
    top = max(s["db"] for s in rows)
    use = list(rows)
    for _ in range(3):  # drop lines the answer lies behind, then solve again
        if len(use) < 2:
            return None
        A, b = np.zeros((2, 2)), np.zeros(2)
        for s in use:
            u = np.array([np.cos(np.radians(s["bearing"])), np.sin(np.radians(s["bearing"]))])
            Pm = np.eye(2) - np.outer(u, u)
            w = s["confidence"] * 10 ** ((s["db"] - top) / 20)
            A += w * Pm
            b += w * Pm @ np.array([s["x"], s["y"]])
        degs = [s["bearing"] for s in use]
        widest = max(abs((a - b + 180) % 360 - 180) for a in degs for b in degs)
        if widest < 20 or np.linalg.eigvalsh(A)[0] < 1e-3 * np.trace(A):
            return None  # the lines are nearly parallel: they don't cross clearly yet
        x = np.linalg.solve(A, b)
        ahead = [s for s in use if np.dot(x - np.array([s["x"], s["y"]]),
                                          [np.cos(np.radians(s["bearing"])), np.sin(np.radians(s["bearing"]))]) > -0.1]
        if len(ahead) == len(use):
            break
        use = ahead
    d = []
    for s in use:
        u = np.array([np.cos(np.radians(s["bearing"])), np.sin(np.radians(s["bearing"]))])
        r = x - np.array([s["x"], s["y"]])
        d.append(float(np.linalg.norm(r - np.dot(r, u) * u)))
    return {"x": round(float(x[0]), 2), "y": round(float(x[1]), 2),
            "spread_m": round(float(np.sqrt(np.mean(np.square(d)))), 2), "used": len(use)}
