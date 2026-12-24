"""What the learned planner looks at, shared by training and the real run so the two can't drift apart.

Everything here is built from what Soniq heard at its own stops (loudness, the 16-mic direction picture) and the
floor plan it already uses to avoid furniture. The true position of the sound is never an input.
numba only makes training fast; without it the same code runs as plain Python.
"""
from __future__ import annotations

import heapq

import numpy as np

try:
    from numba import njit
except ImportError:  # the container doesn't need numba
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

RES = 0.1          # planning grid, same as FloorPlan
MARGIN = 0.03
LATTICE = 4        # a candidate spot every 4 cells (0.4 m)
REACH = 3.2        # metres of driving, at most, to the next stop
NC = 72            # candidates per decision, incl. "stop" (0) and "listen again here" (1)
NH = 12            # hearings it remembers
NB = 72            # direction picture: one value per 5 degrees
F_PAIR, F_CAND, F_GLOB = 10, 12, 17


@njit(cache=True)
def clearance(x, y, bounds, boxes):
    d = min(x - bounds[0], bounds[2] - x, y - bounds[1], bounds[3] - y)
    for k in range(boxes.shape[0]):
        x0, y0, x1, y1 = boxes[k, 0], boxes[k, 1], boxes[k, 2], boxes[k, 3]
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        if dx > 0 or dy > 0:
            d = min(d, max(dx, dy))
        else:
            d = min(d, -min(x - x0, x1 - x, y - y0, y1 - y))
    return d


@njit(cache=True)
def grid_shape(bounds):
    nx = int(np.ceil((bounds[2] - bounds[0] - RES / 2) / RES - 1e-9))
    ny = int(np.ceil((bounds[3] - bounds[1] - RES / 2) / RES - 1e-9))
    return nx, ny


@njit(cache=True)
def free_grid(bounds, boxes, radius):
    nx, ny = grid_shape(bounds)
    out = np.zeros((nx, ny), np.bool_)
    for i in range(nx):
        for j in range(ny):
            out[i, j] = clearance(bounds[0] + RES / 2 + i * RES, bounds[1] + RES / 2 + j * RES, bounds, boxes) >= radius + MARGIN
    return out


@njit(cache=True)
def crosses(ax, ay, bx, by, box):
    """Does the segment a-b pass through the box?"""
    t0, t1 = 0.0, 1.0
    for a, d, lo, hi in ((ax, bx - ax, box[0], box[2]), (ay, by - ay, box[1], box[3])):
        if abs(d) < 1e-12:
            if a < lo or a > hi:
                return False
        else:
            u, v = (lo - a) / d, (hi - a) / d
            if u > v:
                u, v = v, u
            t0, t1 = max(t0, u), min(t1, v)
            if t0 > t1:
                return False
    return True


@njit(cache=True)
def n_walls(ax, ay, bx, by, walls):
    n = 0
    for k in range(walls.shape[0]):
        if crosses(ax, ay, bx, by, walls[k]):
            n += 1
    return n


@njit(cache=True)
def cell_of(x, y, bounds, nx, ny):
    i = int(round((x - bounds[0] - RES / 2) / RES))
    j = int(round((y - bounds[1] - RES / 2) / RES))
    return min(max(i, 0), nx - 1), min(max(j, 0), ny - 1)


@njit(cache=True)
def nearest_free_cell(free, i, j):
    if free[i, j]:
        return i, j
    best, bi, bj = 1e9, -1, -1
    nx, ny = free.shape
    for a in range(nx):
        for b in range(ny):
            if free[a, b]:
                d = float((a - i) ** 2 + (b - j) ** 2)
                if d < best:
                    best, bi, bj = d, a, b
    return bi, bj


@njit(cache=True)
def drive_distance(free, i, j, limit):
    """Metres of driving from cell (i, j) to every free cell within `limit` (inf beyond)."""
    nx, ny = free.shape
    dist = np.full((nx, ny), np.inf)
    dist[i, j] = 0.0
    heap = [(0.0, i, j)]
    while len(heap) > 0:
        d, a, b = heapq.heappop(heap)
        if d > dist[a, b] or d > limit:
            continue
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                if da == 0 and db == 0:
                    continue
                p, q = a + da, b + db
                if p < 0 or q < 0 or p >= nx or q >= ny or not free[p, q]:
                    continue
                if da != 0 and db != 0 and not (free[a + da, b] and free[a, b + db]):
                    continue
                nd = d + (RES * 1.41421356 if da != 0 and db != 0 else RES)
                if nd < dist[p, q] - 1e-9 and nd <= limit:
                    dist[p, q] = nd
                    heapq.heappush(heap, (nd, p, q))
    return dist


@njit(cache=True)
def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


@njit(cache=True)
def power_at(power, deg):
    f = (deg % 360.0) / (360.0 / NB)
    k = int(f)
    w = f - k
    return power[k % NB] * (1 - w) + power[(k + 1) % NB] * w


@njit(cache=True)
def through_door(x, y, deg, doors):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    for k in range(doors.shape[0]):
        rx, ry = doors[k, 0] - x, doors[k, 1] - y
        al = rx * c + ry * s
        if al > 0.1 and np.hypot(rx - al * c, ry - al * s) < 0.4:
            return True
    return False


@njit(cache=True)
def at_door(x, y, doors, within=0.4):
    for k in range(doors.shape[0]):
        if np.hypot(doors[k, 0] - x, doors[k, 1] - y) < within:
            return True
    return False


@njit(cache=True)
def crossing(hx, hy, hdb, hdeg, hconf, n, doors, trust=0.35):
    """Where the heard directions cross: same method as Soniq's sound map (Brain._where + triangulate).
    Returns (ok, x, y, spread, used)."""
    use = np.zeros(n, np.bool_)
    for k in range(n):
        use[k] = True
    door = False
    for k in range(n):
        door = door or at_door(hx[k], hy[k], doors)
    if door and not through_door(hx[n - 1], hy[n - 1], hdeg[n - 1], doors):
        for k in range(n):
            use[k] = not through_door(hx[k], hy[k], hdeg[k], doors)
    top = -1e9
    for k in range(n):
        use[k] = use[k] and hconf[k] >= trust
        if use[k]:
            top = max(top, hdb[k])
    if use.sum() < 2:
        return False, 0.0, 0.0, 9.0, 0
    x = y = 0.0
    for _ in range(3):
        if use.sum() < 2:
            return False, 0.0, 0.0, 9.0, 0
        a11 = a12 = a22 = b1 = b2 = 0.0
        for k in range(n):
            if use[k]:
                c, s = np.cos(np.radians(hdeg[k])), np.sin(np.radians(hdeg[k]))
                w = hconf[k] * 10 ** ((hdb[k] - top) / 20)
                p11, p12, p22 = w * (1 - c * c), -w * c * s, w * (1 - s * s)
                a11 += p11; a12 += p12; a22 += p22
                b1 += p11 * hx[k] + p12 * hy[k]
                b2 += p12 * hx[k] + p22 * hy[k]
        wide = 0.0
        for k in range(n):
            for m in range(k):
                if use[k] and use[m]:
                    wide = max(wide, abs(angdiff(hdeg[k], hdeg[m])))
        tr, det = a11 + a22, a11 * a22 - a12 * a12
        low = tr / 2 - np.sqrt(max(0.0, tr * tr / 4 - det))
        if wide < 20 or low < 1e-3 * tr:
            return False, 0.0, 0.0, 9.0, 0
        x, y = (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
        same = True
        for k in range(n):
            if use[k]:
                c, s = np.cos(np.radians(hdeg[k])), np.sin(np.radians(hdeg[k]))
                if (x - hx[k]) * c + (y - hy[k]) * s <= -0.1:
                    use[k] = False
                    same = False
        if same:
            break
    n_used, off = 0, 0.0
    for k in range(n):
        if use[k]:
            c, s = np.cos(np.radians(hdeg[k])), np.sin(np.radians(hdeg[k]))
            off += (-(x - hx[k]) * s + (y - hy[k]) * c) ** 2
            n_used += 1
    return True, x, y, np.sqrt(off / max(1, n_used)), n_used


@njit(cache=True)
def observe(bounds, free, walls, doors, hx, hy, hdb, hdeg, hconf, hpow, hnew, n, floor_db, moves, pair, cand, glob, spots, mask):
    """Fill the network inputs for the current stop (the last of n hearings). Arrays are written in place.
    hnew = how much of each hearing was the new sound (timbre.py). spots[c] = candidate position; mask[c] = usable."""
    nx, ny = free.shape
    px, py = hx[n - 1], hy[n - 1]
    pair[:] = 0; cand[:] = 0; glob[:] = 0; mask[:] = False; spots[:] = 0
    ci, cj = cell_of(px, py, bounds, nx, ny)
    ci, cj = nearest_free_cell(free, ci, cj)
    dist = drive_distance(free, ci, cj, REACH)
    ok, ex, ey, spread, used = crossing(hx, hy, hdb, hdeg, hconf, n, doors)
    best = hdb[0]
    for k in range(n):
        best = max(best, hdb[k])
    now = n - 1
    best_new = -1e9  # loudest it heard the new sound itself (room sound taken out)
    for k in range(n):
        best_new = max(best_new, hdb[k] + 10 * np.log10(max(hnew[k], 1e-3)))
    e_here = np.hypot(ex - px, ey - py) if ok else 9.0
    # how loudness rose while closing in on the crossing (the rules use the same cue to stop)
    rise = 0.0
    if ok:
        m0 = max(0, n - 6); sx = sy = sxx = sxy = 0.0; m = 0; lo, hi = 1e9, -1e9
        for k in range(m0, n):
            u = np.log10(max(0.25, np.hypot(ex - hx[k], ey - hy[k])))
            lo, hi = min(lo, u), max(hi, u)
            sx += u; sy += hdb[k]; sxx += u * u; sxy += u * hdb[k]; m += 1
        den = m * sxx - sx * sx
        if hi - lo > 0.1 and den > 1e-9:
            rise = -(m * sxy - sx * sy) / den
    glob[0] = (hdb[now] - floor_db) / 30
    glob[1] = (hdb[now] - best) / 10
    glob[2] = (hdb[now] - hdb[0]) / 20
    glob[3] = hconf[now]
    glob[4] = moves / 20
    glob[5] = 1.0 if ok else 0.0
    glob[6] = min(spread, 2.0) if ok else 2.0
    glob[7] = min(e_here, 4.0) / 2
    glob[8] = 1.0 if ok and n_walls(px, py, ex, ey, walls) == 0 else 0.0
    glob[9] = 1.0 if at_door(px, py, doors) else 0.0
    glob[10] = 1.0 if ok and at_door(ex, ey, doors) else 0.0
    glob[11] = min(max(rise, -20.0), 40.0) / 20
    glob[12] = min(used, 6) / 6
    glob[13] = min(max(hdb[now] - hdb[max(0, n - 2)], -20.0), 20.0) / 10
    lv_new = hdb[now] + 10 * np.log10(max(hnew[now], 1e-3))
    glob[14] = hnew[now]
    glob[15] = max(lv_new - floor_db, -30.0) / 30
    glob[16] = max(lv_new - best_new, -30.0) / 10
    # candidates: stop, listen again, then a lattice of spots it can drive to
    spots[0, 0] = px; spots[0, 1] = py; spots[1, 0] = px; spots[1, 1] = py
    mask[1] = True
    for k in range(n):  # it may only stop where it really heard the new sound, not the room or a pause
        if hnew[k] >= 0.35 and np.hypot(hx[k] - px, hy[k] - py) < 0.6:
            mask[0] = True
    total = 0
    for i in range(LATTICE // 2, nx, LATTICE):
        for j in range(LATTICE // 2, ny, LATTICE):
            if dist[i, j] <= REACH and dist[i, j] >= 0.25:
                total += 1
    keep, seen, c = NC - 2, 0, 2
    for i in range(LATTICE // 2, nx, LATTICE):
        for j in range(LATTICE // 2, ny, LATTICE):
            if dist[i, j] <= REACH and dist[i, j] >= 0.25:
                # too many: thin them out evenly
                if total <= keep or (seen * keep) // total != ((seen + 1) * keep) // total:
                    if c < NC:
                        spots[c, 0] = bounds[0] + RES / 2 + i * RES
                        spots[c, 1] = bounds[1] + RES / 2 + j * RES
                        cand[c, 0] = dist[i, j] / 3
                        mask[c] = True
                        c += 1
                seen += 1
    first = max(0, n - NH)
    for c in range(NC):
        if not mask[c]:
            continue
        x, y = spots[c, 0], spots[c, 1]
        near, crowd = 9.0, 0
        for k in range(n):
            d = np.hypot(x - hx[k], y - hy[k])
            if k != now:
                near = min(near, d)
                crowd += d < 0.6
        cand[c, 1] = np.hypot(x - px, y - py) / 3
        cand[c, 2] = min(near, 3.0) / 3
        cand[c, 3] = min(crowd, 5) / 5
        cand[c, 4] = 1.0 if at_door(x, y, doors) else 0.0
        cand[c, 5] = 1.0 if n_walls(px, py, x, y, walls) == 0 else 0.0
        cand[c, 6] = min(np.hypot(x - ex, y - ey), 4.0) / 2 if ok else 2.0
        cand[c, 7] = 1.0 if ok and n_walls(x, y, ex, ey, walls) == 0 else 0.0
        cand[c, 8] = power_at(hpow[now], np.degrees(np.arctan2(y - py, x - px))) if c > 1 else 0.0
        cand[c, 9] = 1.0 if c == 0 else 0.0
        cand[c, 10] = 1.0 if c == 1 else 0.0
        cand[c, 11] = 1.0 if ok else 0.0
        for k in range(first, n):
            h = k - first
            dx, dy = x - hx[k], y - hy[k]
            d = np.hypot(dx, dy)
            deg = np.degrees(np.arctan2(dy, dx))
            pair[c, h, 0] = power_at(hpow[k], deg) if d > 0.05 else 0.5
            pair[c, h, 1] = min(d, 6.0) / 3
            pair[c, h, 2] = 1.0 if n_walls(hx[k], hy[k], x, y, walls) == 0 else 0.0
            pair[c, h, 3] = max(hdb[k] - best, -30.0) / 15
            pair[c, h, 4] = hconf[k]
            pair[c, h, 5] = min(now - k, 12) / 12
            pair[c, h, 6] = np.cos(np.radians(angdiff(deg, hdeg[k]))) if d > 0.05 else 0.0
            pair[c, h, 7] = 1.0
            pair[c, h, 8] = hnew[k]
            pair[c, h, 9] = max(hdb[k] + 10 * np.log10(max(hnew[k], 1e-3)) - best_new, -30.0) / 15
    return ok, ex, ey
