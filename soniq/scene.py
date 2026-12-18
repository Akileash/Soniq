"""Scene keep-outs for the box-side planner (footprints from the Cyberwave scene layout, not sensed).

Each obstacle is an oriented box or a circle on the floor plane. Distances are from the rover
centre to the obstacle's footprint edge (0 inside). 'solid' obstacles need rover_radius_m clear;
'floor_marker' obstacles (the puddle) need floor_marker_clearance_m clear.
"""
import numpy as np
from soniq.config import load_config

_CFG = load_config()
_SC = _CFG["scene"]
ROVER_R = float(_SC["rover_radius_m"])
MARKER_CLEAR = float(_SC.get("floor_marker_clearance_m", ROVER_R))
ROOM = np.array(_SC.get("room_xy", [[-1e9, -1e9], [1e9, 1e9]]), dtype=float)
OBSTACLES = _SC.get("obstacles", [])


def required_clearance(ob):
    return MARKER_CLEAR if ob.get("kind") == "floor_marker" else ROVER_R


def distance(p, ob):
    """Distance from point p (x, y) to the obstacle footprint, 0 if inside."""
    p = np.asarray(p, dtype=float)
    c = np.asarray(ob["center_xy"], dtype=float)
    if ob["shape"] == "circle":
        return max(0.0, float(np.linalg.norm(p - c)) - float(ob["radius_m"]))
    yaw = np.radians(float(ob.get("yaw_deg", 0.0)))
    ca, sa = np.cos(yaw), np.sin(yaw)
    d = p - c
    local = np.array([ca * d[0] + sa * d[1], -sa * d[0] + ca * d[1]])  # into the box frame
    half = np.asarray(ob["size_xy"], dtype=float) / 2
    q = np.abs(local) - half
    return float(np.linalg.norm(np.maximum(q, 0.0)))


def clearance_report(points, n_per_seg=200, obstacles=None):
    """Smallest distance to each obstacle over a polyline (points and the segments between them).
    Returns {name: (min_distance, required, worst_point)}."""
    obstacles = OBSTACLES if obstacles is None else obstacles
    pts = [np.asarray(p, dtype=float) for p in points]
    samples = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, n_per_seg)[1:]:
            samples.append(a + t * (b - a))
    out = {}
    for ob in obstacles:
        best = (np.inf, None)
        for s in samples:
            dd = distance(s, ob)
            if dd < best[0]:
                best = (dd, s)
        out[ob["name"]] = (best[0], required_clearance(ob), best[1])
    return out


def segment_clear(a, b, obstacles=None, n=200):
    """True if every point on segment a-b keeps each obstacle's required clearance."""
    obstacles = OBSTACLES if obstacles is None else obstacles
    a = np.asarray(a, float); b = np.asarray(b, float)
    for t in np.linspace(0, 1, n):
        s = a + t * (b - a)
        for ob in obstacles:
            if distance(s, ob) < required_clearance(ob):
                return False
    return True


def sink_zone():
    return [ob for ob in OBSTACLES if ob.get("sink_zone")]


def in_room(p, margin=ROVER_R):
    p = np.asarray(p, float)
    return bool(np.all(p >= ROOM[0] + margin) and np.all(p <= ROOM[1] - margin))
