"""Point the camera at what is making the sound.

The microphones give a direction along the floor, never a height. So the height comes from the picture itself:
Soniq looks once with the wide lens, checks the strip of the picture in the sound's direction for something that
stands out from what is around it (a red box on a white wall, a puddle on a wooden floor), and aims there. When
nothing stands out it shows a wider view straight at the sound. It is never told the height or what to look for.

Angles are in degrees: pan and azimuth to the left, tilt and elevation up, both from the way the rover faces.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional

import numpy as np

STANDS_OUT = 30.0  # colour difference (CIE Lab, lightness counted 35%) between a spot and the ring around it
CLOSE_UP = 45.0    # how wide the close-up is when something stands out
ON_FLOOR = 95.0    # and when it's on the floor: a spill spreads out, and where it comes from is next to it
WIDE = 90.0        # and when nothing does
_AZ = np.arange(-45, 46)
_EL = np.arange(46, -41, -1)


@dataclass
class Spot:
    azimuth: float
    elevation: float
    view: float  # how wide a view to show, in degrees
    contrast: float = 0.0

    @property
    def stands_out(self) -> bool:
        return self.contrast >= STANDS_OUT


def decode(picture: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(picture)).convert("RGB"), dtype=float)


def _axes(pan: float, tilt: float) -> np.ndarray:
    """Forward, left and up of a camera turned by pan and tilt."""
    p, t = np.radians(pan), np.radians(tilt)
    forward = np.array([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), np.sin(t)])
    left = np.array([-np.sin(p), np.cos(p), 0.0])
    return np.stack([forward, left, np.cross(forward, left)])


def _look_up(img: np.ndarray, rays: np.ndarray, pan: float, tilt: float, fov: float):
    """The picture's colour along each ray, and whether the ray is inside the picture."""
    h, w = img.shape[:2]
    k = h / 2 / np.tan(np.radians(fov / 2))
    c = rays @ _axes(pan, tilt).T
    ahead = c[..., 0] > 0.05
    z = np.where(ahead, c[..., 0], 1.0)
    x, y = w / 2 - k * c[..., 1] / z - 0.5, h / 2 - k * c[..., 2] / z - 0.5
    ok = ahead & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    x0, y0 = np.minimum(x.astype(int), w - 2), np.minimum(y.astype(int), h - 2)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    v = (img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy
    return v, ok


def turned(before: np.ndarray, after: np.ndarray, was: tuple[float, float], now: tuple[float, float], fov: float) -> bool:
    """Did the camera really turn from `was` to `now` (pan, tilt)? The two pictures say so themselves: what they
    share has to line up better if it did than if it stayed where it was."""
    az, el = np.radians(np.arange(-50, 51, 2))[None, :], np.radians(np.arange(-40, 45, 2))[:, None]
    f, left, up = _axes((was[0] + now[0]) / 2, (was[1] + now[1]) / 2)
    rays = (np.cos(el) * np.cos(az))[..., None] * f + (np.cos(el) * np.sin(az))[..., None] * left + (np.sin(el) * np.ones_like(az))[..., None] * up
    a, ok_a = _look_up(before, rays, *was, fov)
    b, ok_b = _look_up(after, rays, *now, fov)
    c, ok_c = _look_up(after, rays, *was, fov)
    ok = ok_a & ok_b & ok_c
    if ok.sum() < 100:
        return False
    return float(np.abs(a - b)[ok].mean()) < 0.8 * float(np.abs(a - c)[ok].mean())


def _lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x = c @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([0.35 * (116 * f[..., 1] - 16), 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def find(img: np.ndarray, *, pan: float, tilt: float, fov: float, azimuth: float, height: float = 0.0,
         spread: float = 18.0, side: float = 12.0) -> Spot:
    """What stands out in the sound's direction. `height` and `spread` say roughly how high to expect it (degrees)."""
    az, el = np.radians(azimuth + _AZ)[None, :], np.radians(_EL)[:, None]
    rays = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) * np.ones_like(az)], -1)
    colour, ok = _look_up(img, rays, pan, tilt, fov)
    colour = _lab(colour) * ok[..., None]
    total = np.pad(colour.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    count = np.pad(ok.astype(float).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def box(s, cy, cx, r):
        return s[cy + r][:, cx + r] - s[cy - r][:, cx + r] - s[cy + r][:, cx - r] + s[cy - r][:, cx - r]

    best, best_score = None, 0.0
    for size in (4, 6, 8, 12):
        r, ring = size // 2, max(size, size // 2 + 3)
        cy, cx = np.arange(ring, len(_EL) - ring), np.arange(ring, len(_AZ) - ring)
        inner, n = box(total, cy, cx, r), box(count, cy, cx, r)
        outer, m = box(total, cy, cx, ring), box(count, cy, cx, ring)
        diff = np.linalg.norm(inner / np.maximum(n, 1)[..., None] - (outer - inner) / np.maximum(m - n, 1)[..., None], axis=-1)
        diff = diff * (m > 0.98 * (2 * ring) ** 2) * (diff >= STANDS_OUT)
        score = (diff * size ** 0.25 * np.exp(-0.5 * (_AZ[cx] / side) ** 2)[None, :]
                 * np.exp(-0.5 * ((_EL[cy] - height) / spread) ** 2)[:, None])
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] > best_score:
            best_score = float(score[i, j])
            best = Spot(float(azimuth + _AZ[cx[j]]), float(_EL[cy[i]]), max(CLOSE_UP, 4.0 * size), float(diff[i, j]))
    return best or Spot(float(azimuth), 0.5 * height + 8.0, WIDE)


def framed(spot: Spot) -> Spot:
    """What to show around `spot`: something on the floor gets a wider view that reaches a little higher."""
    if spot.stands_out and spot.elevation < -5:
        return Spot(spot.azimuth, spot.elevation + 7.0, max(spot.view, ON_FLOOR), spot.contrast)
    return spot


def close_up(img: np.ndarray, spot: Spot, *, pan: float, tilt: float, fov: float, size=(640, 480)) -> bytes:
    """The part of the picture around `spot`, straightened out as if a narrower lens had pointed right at it.
    Only the camera's own pixels: nothing is added or sharpened."""
    from PIL import Image

    w, h = size
    k = w / 2 / np.tan(np.radians(spot.view / 2))
    x, y = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    f, left, up = _axes(spot.azimuth, spot.elevation)
    v, ok = _look_up(img, f - x[..., None] / k * left - y[..., None] / k * up, pan, tilt, fov)
    v[~ok] = 0
    out = io.BytesIO()
    Image.fromarray(v.clip(0, 255).astype("uint8")).save(out, "JPEG", quality=92)
    return out.getvalue()
