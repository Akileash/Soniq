"""Fast model of a Soniq run for training: thousands of tester homes at once.

Same homes, same ways for sound to travel and the same SRP-PHAT maths as the full pipeline, but worked out per
frequency instead of rendering 16 channels of audio. The full pipeline (soniq/backends/tester.py + array.py) is
what results are measured on. The four demo sounds are never used here: every episode draws a random spectrum.
"""
import os, sys
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from soniq.array import MICS, PAIRS, SPEED_OF_SOUND
from soniq.rl.core import *
from soniq.rl.core import F_PAIR, F_CAND, F_GLOB, NC, NH, NB, RES
from soniq.rl.timbre import share, BANDS
from soniq.backends.tester import make_layout, RADIUS, WALL_DB, SHUT_DB, BEND_DB

NF = 48
FREQ = np.linspace(260.0, 3980.0, NF)
PA = np.array(PAIRS)
_u = np.stack([np.cos(np.radians(np.arange(360))), np.sin(np.radians(np.arange(360)))], 1)
_tau = (_u @ MICS.T) / SPEED_OF_SOUND  # (360, 16) lead
STEER = np.exp(2j * np.pi * FREQ[:, None, None] * _tau[None]).astype(np.complex64)  # f, deg, mic
_d = _tau[::5][:, PA[:, 0]] - _tau[::5][:, PA[:, 1]]  # (72, 120)
_ph = np.exp(-2j * np.pi * FREQ[None, :, None] * _d[:, None, :])  # G_ij * conj(steer_i conj steer_j)
T_RE = np.ascontiguousarray(_ph.real.reshape(NB, -1)).astype(np.float32)
T_IM = np.ascontiguousarray(_ph.imag.reshape(NB, -1)).astype(np.float32)
MAXB, MAXW, MAXD, GX, GY, MAXT, NG = 48, 28, 9, 112, 76, 26, 12
BG = -62.0


def pack(scene):
    b = np.array(scene["bounds"], float)
    boxes = np.array(list(scene["obstacles"].values()), float).reshape(-1, 4)
    names = list(scene["walls"]); walls = np.array(list(scene["walls"].values()), float).reshape(-1, 4)
    shut = scene.get("shut_doors", {})
    doors = np.array(list(scene["doorways"].values()) + list(shut.values()), float).reshape(-1, 2)
    free = free_grid(b, boxes, RADIUS)
    L = dict(bounds=b, walls=np.full((MAXW, 4), 1e6), loss=np.zeros(MAXW), nw=len(walls), doors=np.full((MAXD, 2), 1e6),
             dloss=np.zeros(MAXD), down=np.full(MAXD, -1), nopen=len(scene["doorways"]), nd=len(doors), free=np.zeros((GX, GY), bool), nx=free.shape[0], ny=free.shape[1])
    L["walls"][:len(walls)] = walls
    L["loss"][:len(walls)] = [SHUT_DB if n.startswith("shut_door") else WALL_DB for n in names]
    L["doors"][:len(doors)] = doors
    L["dloss"][:len(doors)] = [BEND_DB] * L["nopen"] + [BEND_DB + SHUT_DB] * len(shut)
    L["down"][L["nopen"]:len(doors)] = [names.index(k) for k in shut]
    L["free"][:free.shape[0], :free.shape[1]] = free
    return L


def build_pool(seeds, path, workers=4):
    if os.path.exists(path):
        return dict(np.load(path))
    from multiprocessing import Pool
    with Pool(workers) as p:
        rows = p.map(_one, seeds, chunksize=16)
    rows = [r for r in rows if r is not None]
    pool = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(path, **pool)
    return pool


def _one(s):
    sc = make_layout(int(s))
    if len(sc["walls"]) > MAXW or len(sc["doorways"]) + len(sc["shut_doors"]) > MAXD:
        return None
    return pack(sc)


@njit(cache=True)
def clear(ax, ay, bx, by, walls, nw, s1, s2):
    for k in range(nw):
        if k != s1 and k != s2 and crosses(ax, ay, bx, by, walls[k]):
            return False
    return True


@njit(cache=True)
def score(m, db):
    return 20 * np.log10(max(0.25, m)) + db


@njit(cache=True)
def door_paths(sx, sy, walls, nw, doors, dloss, down, nd, vm, vdb):
    vm[:] = np.inf; vdb[:] = 0
    for k in range(nd):
        if clear(doors[k, 0], doors[k, 1], sx, sy, walls, nw, down[k], -1):
            vm[k] = np.hypot(doors[k, 0] - sx, doors[k, 1] - sy); vdb[k] = dloss[k]
    for _ in range(3):
        for k in range(nd):
            for m in range(nd):
                if m != k and np.isfinite(vm[m]) and clear(doors[k, 0], doors[k, 1], doors[m, 0], doors[m, 1], walls, nw, down[k], down[m]):
                    a, b = vm[m] + np.hypot(doors[k, 0] - doors[m, 0], doors[k, 1] - doors[m, 1]), vdb[m] + dloss[k]
                    if not np.isfinite(vm[k]) or score(a, b) < score(vm[k], vdb[k]) - 1e-9:
                        vm[k], vdb[k] = a, b


@njit(cache=True)
def paths(px, py, sx, sy, walls, loss, nw, doors, down, nd, vm, vdb, deg, db, ln):
    lost = 0.0
    for k in range(nw):
        if crosses(px, py, sx, sy, walls[k]):
            lost += loss[k]
    r = np.hypot(sx - px, sy - py)
    deg[0] = np.degrees(np.arctan2(sy - py, sx - px)); db[0] = -20 * np.log10(max(0.25, r)) - lost; ln[0] = r
    n = 1
    for k in range(nd):
        if np.isfinite(vm[k]) and clear(px, py, doors[k, 0], doors[k, 1], walls, nw, down[k], -1):
            ex, ey = doors[k, 0] - px, doors[k, 1] - py
            r = np.hypot(ex, ey) + vm[k]
            deg[n] = np.degrees(np.arctan2(ey, ex)); db[n] = -20 * np.log10(max(0.25, r)) - vdb[k]; ln[n] = r
            n += 1
    return n


@njit(cache=True, fastmath=True)
def add_paths(h, deg, db, ln, n, head, STEER, FREQ):
    """Mic responses for one source (unit power): direct and doorway paths plus 8 echoes. Returns total power."""
    h[:] = 0
    near, top = 1e9, -1e9
    for k in range(n):
        near = min(near, ln[k]); top = max(top, db[k])
    tot = 0.0
    for k in range(n + 8):
        if k < n:
            a, d, lag = 10 ** (db[k] / 20), deg[k], (ln[k] - near) / 343.0
        else:
            a, d, lag = 10 ** ((top - np.random.uniform(6, 14)) / 20), np.random.uniform(0, 360), np.random.uniform(0.002, 0.020)
        i = int(np.round(d - head)) % 360
        tot += a * a
        for f in range(FREQ.shape[0]):
            ph = np.exp(-2j * np.pi * FREQ[f] * lag) * a
            for m in range(16):
                h[f, m] += ph * STEER[f, i, m]
    return tot


@njit(cache=True, fastmath=True)
def srp(h, ps, g, pd, bg, wt, nfr, head, PA, T_RE, T_IM, out):
    """SRP-PHAT power per 5 degrees (world frame) from the cross-spectra both sources give."""
    F = h.shape[0]
    re, im = np.empty(F * 120, np.float32), np.empty(F * 120, np.float32)
    q = 1 / np.sqrt(2.0 * nfr)
    for f in range(F):
        P = np.empty(16)
        for m in range(16):
            P[m] = ps[f] * (h[f, m].real ** 2 + h[f, m].imag ** 2) + pd[f] * (g[f, m].real ** 2 + g[f, m].imag ** 2) + bg
        for k in range(120):
            i, j = PA[k, 0], PA[k, 1]
            v = ps[f] * h[f, i] * np.conj(h[f, j]) + pd[f] * g[f, i] * np.conj(g[f, j])
            s = np.sqrt(P[i] * P[j]) * q
            a, b = v.real + s * np.random.normal(), v.imag + s * np.random.normal()
            w = wt[f // 2] / (np.sqrt(a * a + b * b) + 1e-20)
            re[f * 120 + k] = a * w; im[f * 120 + k] = b * w
    p = np.empty(72)
    for t in range(72):
        acc = np.float32(0)
        for k in range(F * 120):
            acc += re[k] * T_RE[t, k] - im[k] * T_IM[t, k]
        p[t] = acc
    p -= p.min()
    top = p.max()
    conf = (top - np.median(p)) / (top + 1e-12)
    # array frame -> world frame
    for t in range(72):
        out[t] = power_at(p, t * 5.0 - head) / (top + 1e-12)
    return conf


@njit(cache=True)
def spectrum(FREQ, out):
    F = FREQ.shape[0]
    if np.random.random() < 0.6:
        slope = np.random.uniform(-1.5, 0.5)
        for f in range(F):
            out[f] = (FREQ[f] / 1000) ** slope
        for _ in range(np.random.randint(0, 4)):
            c, w, a = np.random.uniform(250, 4000), np.random.uniform(80, 700), 10 ** np.random.uniform(0, 1.8)
            for f in range(F):
                out[f] += a * np.exp(-((FREQ[f] - c) / w) ** 2)
    else:
        f0, floor = np.exp(np.random.uniform(np.log(300), np.log(3300))), 10 ** np.random.uniform(-4.5, -2)
        w = np.random.uniform(40, 150)
        if np.random.random() < 0.4:  # a beeper: one pure tone, maybe with a weak overtone
            f0, w, floor = FREQ[np.random.randint(8, F)], 12.0, 10 ** np.random.uniform(-6, -3)
        for f in range(F):
            out[f] = floor
            for k in range(1, 9):
                out[f] += np.exp(-((FREQ[f] - k * f0) / w) ** 2) * k ** -1.0
    out /= out.mean()


@njit(cache=True)
def mic_power(h, ps):
    """Power over the mics and frequencies for a source of unit power with spectrum ps (mean 1)."""
    e = 0.0
    for f in range(h.shape[0]):
        for m in range(16):
            e += ps[f] * (h[f, m].real ** 2 + h[f, m].imag ** 2)
    return e / (16 * h.shape[0])


@njit(cache=True)
def band_power(h, ps, g, pd, m0, m1, out):
    for b in range(out.shape[0]):
        e = 0.0
        for f in (2 * b, 2 * b + 1):
            for m in range(m0, m1):
                e += ps[f] * (h[f, m].real ** 2 + h[f, m].imag ** 2) + pd[f] * (g[f, m].real ** 2 + g[f, m].imag ** 2)
        out[b] = (e / (2 * (m1 - m0)) + 10 ** (BG / 10) * 0.47) * np.exp(np.random.normal(0, 0.1))


@njit(cache=True)
def on_share(t0, t1, gate):
    """Share of [t0, t1] during which a stop-and-go sound is on. gate = on, off, on, off ... seconds."""
    if gate[0] <= 0:
        return 1.0
    total = gate.sum()
    t0m = t0 % total
    left, on, t, k = t1 - t0, 0.0, 0.0, 0
    while left > 1e-9:
        seg = gate[k % gate.shape[0]]
        if t0m < t + seg:
            use = min(t + seg - t0m, left)
            if k % 2 == 0:
                on += use
            t0m += use; left -= use
        t += seg; k += 1
    return on / (t1 - t0)


spec = None


def make_state(N, pool):
    s = dict(lay=np.zeros(N, np.int64), x=np.zeros(N), y=np.zeros(N), head=np.zeros(N), sx=np.zeros(N), sy=np.zeros(N), l1=np.zeros(N), crest=np.zeros(N),
             sig=np.zeros(N), clip=np.zeros(N), t=np.zeros(N), has2=np.zeros(N, bool), qx=np.zeros(N), qy=np.zeros(N), l2=np.zeros(N),
             ps=np.zeros((N, NF)), pd=np.zeros((N, NF)), gate=np.zeros((N, NG)), vm=np.zeros((N, MAXD)), vdb=np.zeros((N, MAXD)),
             wm=np.zeros((N, MAXD)), wdb=np.zeros((N, MAXD)), dsrc=np.zeros((N, GX, GY), np.float32), floor=np.zeros(N), n=np.zeros(N, np.int64),
             hx=np.zeros((N, MAXT)), hy=np.zeros((N, MAXT)), hdb=np.zeros((N, MAXT)), hdeg=np.zeros((N, MAXT)), hconf=np.zeros((N, MAXT)),
             hpow=np.zeros((N, MAXT, NB)), hnew=np.zeros((N, MAXT)), room=np.zeros((N, NF // 2)), new=np.zeros((N, NF // 2)), ex=np.zeros((N, 3)), metres=np.zeros(N), secs=np.zeros(N), out2=np.zeros(N))
    o = dict(pair=np.zeros((N, NC, NH, F_PAIR), np.float32), cand=np.zeros((N, NC, F_CAND), np.float32), glob=np.zeros((N, F_GLOB), np.float32),
             spots=np.zeros((N, NC, 2)), mask=np.zeros((N, NC), bool), priv=np.zeros((N, 6), np.float32), teach=np.zeros(N, np.int64))
    return s, o


from collections import namedtuple
Pool_ = namedtuple("Pool_", "bounds walls loss nw doors dloss down nopen nd free nx ny")
Obs = namedtuple("Obs", "pair cand glob spots mask priv teach")
State = namedtuple("State", "lay x y head sx sy l1 crest sig clip t has2 qx qy l2 ps pd gate vm vdb wm wdb dsrc floor n hx hy hdb hdeg hconf hpow hnew room new ex metres secs out2")


@njit(cache=True)
def hear(i, S, P, PA, T_RE, T_IM, STEER, FREQ):
    L = S.lay[i]; nw, nd = P.nw[L], P.nd[L]
    deg, db, ln = np.empty(MAXD + 1), np.empty(MAXD + 1), np.empty(MAXD + 1)
    F = FREQ.shape[0]
    h, g = np.zeros((F, 16), np.complex64), np.zeros((F, 16), np.complex64)
    head = np.degrees(S.head[i])
    k = paths(S.x[i], S.y[i], S.sx[i], S.sy[i], P.walls[L], P.loss[L], nw, P.doors[L], P.down[L], nd, S.vm[i], S.vdb[i], deg, db, ln)
    tot = add_paths(h, deg, db, ln, k, head, STEER, FREQ)
    on = on_share(S.t[i], S.t[i] + S.clip[i], S.gate[i])
    S.t[i] += S.clip[i]; S.secs[i] += S.clip[i]
    swell = np.random.normal(0, S.sig[i])
    lv = S.l1[i] + 10 * np.log10(mic_power(h, S.ps[i]) + 1e-9) + swell
    p1 = 10 ** ((S.l1[i] - S.crest[i] + swell) / 10) * on  # h already holds the distance and the walls
    e = 10 ** (BG / 10) + (10 ** (lv / 10) if on > 0.03 else 0.0)
    p2 = 0.0
    if S.has2[i]:
        k = paths(S.x[i], S.y[i], S.qx[i], S.qy[i], P.walls[L], P.loss[L], nw, P.doors[L], P.down[L], nd, S.wm[i], S.wdb[i], deg, db, ln)
        t2 = add_paths(g, deg, db, ln, k, head, STEER, FREQ)
        p2 = 10 ** (S.l2[i] / 10)
        e += p2 * mic_power(g, S.pd[i]) * S.out2[i]
    n = S.n[i]
    sp = np.empty(F // 2)
    band_power(h, S.ps[i] * p1, g, S.pd[i] * p2, 0, 16, sp)
    if n == 0 and S.new[i, 0] < 0:  # what it kept of the room and of the new sound when it first heard them (one mic)
        band_power(h, S.ps[i] * 0, g, S.pd[i] * p2, 0, 1, S.room[i])
        band_power(h, S.ps[i] * 10 ** ((S.l1[i] - S.crest[i]) / 10), g, S.pd[i] * 0, 0, 1, S.new[i])
        for k in range(F // 2):
            S.new[i, k] = max(S.new[i, k] * np.exp(np.random.normal(0, 0.15)), 1e-3 * S.room[i, k])
            S.room[i, k] *= np.exp(np.random.normal(0, 0.1))
    wt = np.ones(F // 2)
    S.hnew[i, n] = share(sp, S.room[i], S.new[i], wt)
    # hiss is spread over 0-8 kHz, the sounds over the 250-4000 Hz band
    conf = srp(h, S.ps[i] * p1, g, S.pd[i] * p2, 10 ** (BG / 10) * 0.47, wt, 0.6 * S.clip[i] * 15.6, head, PA, T_RE, T_IM, S.hpow[i, n])
    S.hx[i, n], S.hy[i, n], S.hdb[i, n], S.hconf[i, n] = S.x[i], S.y[i], 10 * np.log10(e), conf
    S.hdeg[i, n] = np.argmax(S.hpow[i, n]) * 5.0
    S.hconf[i, n] *= min(1.0, 2 * S.hnew[i, n])
    S.n[i] = n + 1


@njit(cache=True)
def look(i, S, P, O):
    L = S.lay[i]; nw, nd = P.nw[L], P.nopen[L]; nx, ny = P.nx[L], P.ny[L]
    free = P.free[L][:nx, :ny]
    n = S.n[i]
    ok, ex, ey = observe(P.bounds[L], free, P.walls[L][:nw], P.doors[L][:nd], S.hx[i], S.hy[i], S.hdb[i], S.hdeg[i], S.hconf[i], S.hpow[i], S.hnew[i], n,
                         S.floor[i], n - 1, O.pair[i], O.cand[i], O.glob[i], O.spots[i], O.mask[i])
    S.ex[i, 0] = 1.0 if ok else 0.0; S.ex[i, 1] = ex; S.ex[i, 2] = ey
    # what only training may know: used for the value estimate and the warm-up teacher, never for the policy
    r = np.hypot(S.sx[i] - S.x[i], S.sy[i] - S.y[i])
    los = n_walls(S.x[i], S.y[i], S.sx[i], S.sy[i], P.walls[L][:nw]) == 0
    a, b = cell_of(S.x[i], S.y[i], P.bounds[L], nx, ny); a, b = nearest_free_cell(free, a, b)
    O.priv[i, 0] = r / 5; O.priv[i, 1] = los; O.priv[i, 2] = min(S.dsrc[i, a, b], 20.0) / 5; O.priv[i, 3] = 1.0 if (r <= 0.7 and los) else 0.0
    O.priv[i, 4] = S.has2[i]; O.priv[i, 5] = 1.0 if S.gate[i, 0] > 0 else 0.0
    if r <= 0.75 and los:
        O.teach[i] = 0
    else:
        best, bc = 1e9, 1
        for c in range(2, NC):
            if O.mask[i, c]:
                p, q = cell_of(O.spots[i, c, 0], O.spots[i, c, 1], P.bounds[L], nx, ny)
                d = S.dsrc[i, p, q] + 0.15 * O.cand[i, c, 0]
                if d < best:
                    best, bc = d, c
        O.teach[i] = bc


@njit(cache=True)
def reset_one(i, S, P, PA, T_RE, T_IM, STEER, FREQ):
    deg, db, ln = np.empty(MAXD + 1), np.empty(MAXD + 1), np.empty(MAXD + 1)
    while True:
        L = np.random.randint(0, P.nw.shape[0])
        nx, ny, nw, nd = P.nx[L], P.ny[L], P.nw[L], P.nd[L]
        b = P.bounds[L]; free = P.free[L][:nx, :ny]; walls = P.walls[L]
        ok = False
        for _ in range(200):
            a, c = np.random.randint(0, nx), np.random.randint(0, ny)
            if free[a, c]:
                ok = True; break
        if not ok:
            continue
        x, y = b[0] + RES / 2 + a * RES, b[1] + RES / 2 + c * RES
        ok = False
        for _ in range(60):
            sx, sy = np.random.uniform(b[0] + .05, b[2] - .05), np.random.uniform(b[1] + .05, b[3] - .05)
            if np.hypot(sx - x, sy - y) < 2.5:
                continue
            inw = False
            for k in range(nw):
                w = walls[k]
                inw = inw or (w[0] - .03 < sx < w[2] + .03 and w[1] - .03 < sy < w[3] + .03)
            if inw:
                continue
            p, q = cell_of(sx, sy, b, nx, ny)
            bi, bj, bd = -1, -1, 0.7
            for u in range(max(0, p - 8), min(nx, p + 9)):
                for v in range(max(0, q - 8), min(ny, q + 9)):
                    if free[u, v]:
                        X, Y = b[0] + RES / 2 + u * RES, b[1] + RES / 2 + v * RES
                        d = np.hypot(X - sx, Y - sy)
                        if d < bd and clear(X, Y, sx, sy, walls, nw, -1, -1):
                            bi, bj, bd = u, v, d
            if bi >= 0:
                ok = True; break
        if not ok:
            continue
        dist = drive_distance(free, bi, bj, 1e9)
        if not np.isfinite(dist[a, c]):
            continue
        S.dsrc[i][:] = 99.0
        for u in range(nx):
            for v in range(ny):
                if np.isfinite(dist[u, v]):
                    S.dsrc[i, u, v] = dist[u, v]
        S.lay[i] = L; S.x[i] = x; S.y[i] = y; S.sx[i] = sx; S.sy[i] = sy; S.head[i] = np.random.uniform(-np.pi, np.pi)
        door_paths(sx, sy, walls, nw, P.doors[L], P.dloss[L], P.down[L], nd, S.vm[i], S.vdb[i])
        k = paths(x, y, sx, sy, walls, P.loss[L], nw, P.doors[L], P.down[L], nd, S.vm[i], S.vdb[i], deg, db, ln)
        top = db[:k].max()
        S.l1[i] = np.random.uniform(-36, -12)
        here = S.l1[i] + top
        if here < BG + 12:
            continue
        S.has2[i] = np.random.random() < 0.5; fl = 10 ** (BG / 10)
        if S.has2[i]:
            ok = False
            for _ in range(30):
                qx, qy = np.random.uniform(b[0] + .1, b[2] - .1), np.random.uniform(b[1] + .1, b[3] - .1)
                if np.hypot(qx - sx, qy - sy) < 1.8 or np.hypot(qx - x, qy - y) < 1.0:
                    continue
                door_paths(qx, qy, walls, nw, P.doors[L], P.dloss[L], P.down[L], nd, S.wm[i], S.wdb[i])
                k = paths(x, y, qx, qy, walls, P.loss[L], nw, P.doors[L], P.down[L], nd, S.wm[i], S.wdb[i], deg, db, ln)
                l2 = S.l1[i] - np.random.uniform(4, 14)
                if db[:k].max() + l2 < here - 12:
                    ok = True; break
            if not ok:
                continue
            S.qx[i], S.qy[i], S.l2[i] = qx, qy, l2
            S.out2[i] = 10 ** (np.random.uniform(0, 7) / 10)
            fl += 10 ** ((l2 + db[:k].max()) / 10) * S.out2[i]
        S.floor[i] = 10 * np.log10(fl)
        S.crest[i] = np.random.uniform(2, 12); S.sig[i] = np.random.uniform(0.1, 2.0)
        S.gate[i, 0] = -1.0
        if np.random.random() < 0.4:
            for g in range(S.gate.shape[1]):
                S.gate[i, g] = np.random.uniform(5, 12) if g % 2 == 0 else np.random.uniform(4, 12)
        S.clip[i] = 8.0 if (S.gate[i, 0] > 0 or S.sig[i] > 1.2 and np.random.random() < 0.6) else 4.0
        S.t[i] = np.random.uniform(0, 100) if S.gate[i, 0] > 0 else 0.0
        spectrum(FREQ, S.ps[i]); spectrum(FREQ, S.pd[i])
        S.n[i] = 0; S.metres[i] = 0; S.secs[i] = 0; S.new[i, 0] = -1.0
        hear(i, S, P, PA, T_RE, T_IM, STEER, FREQ)
        return


@njit(cache=True, parallel=True)
def reset_all(S, P, O, PA, T_RE, T_IM, STEER, FREQ):
    for i in prange(S.x.shape[0]):
        reset_one(i, S, P, PA, T_RE, T_IM, STEER, FREQ)
        look(i, S, P, O)


@njit(cache=True)
def step_one(i, act, S, P, O, rew, done, info, sec_cost, PA, T_RE, T_IM, STEER, FREQ):
    """info columns: found, aimed, stops, metres, seconds, gave up"""
    a = act[i]; L = S.lay[i]; nx, ny = P.nx[L], P.ny[L]
    rew[i] = 0; done[i] = False
    if a == 0:
        r = np.hypot(S.sx[i] - S.x[i], S.sy[i] - S.y[i])
        ok = r <= 0.7 and n_walls(S.x[i], S.y[i], S.sx[i], S.sy[i], P.walls[L][:P.nw[L]]) == 0
        if S.ex[i, 0] > 0:
            e = np.degrees(np.arctan2(S.ex[i, 2] - S.y[i], S.ex[i, 1] - S.x[i]))
        else:
            e = S.hdeg[i, S.n[i] - 1]
        aim = ok and np.hypot(S.ex[i, 1] - S.sx[i], S.ex[i, 2] - S.sy[i]) < 0.5 and S.ex[i, 0] > 0
        rew[i] = (1.0 if ok else -0.5) + (0.25 if aim else 0.0)
        done[i] = True
        info[i, 0] = ok; info[i, 1] = aim; info[i, 5] = 0
    else:
        u, v = cell_of(S.x[i], S.y[i], P.bounds[L], nx, ny); u, v = nearest_free_cell(P.free[L][:nx, :ny], u, v)
        before = min(S.dsrc[i, u, v], 20.0)
        if a > 1:
            x, y = O.spots[i, a, 0], O.spots[i, a, 1]
            m = O.cand[i, a, 0] * 3
            if np.hypot(x - S.x[i], y - S.y[i]) > 0.01:
                S.head[i] = np.arctan2(y - S.y[i], x - S.x[i])
            S.x[i] = x; S.y[i] = y; S.metres[i] += m; S.t[i] += m / 0.3; S.secs[i] += m / 0.3
            rew[i] -= sec_cost * m / 0.3
        rew[i] -= sec_cost * S.clip[i]
        hear(i, S, P, PA, T_RE, T_IM, STEER, FREQ)
        u, v = cell_of(S.x[i], S.y[i], P.bounds[L], nx, ny); u, v = nearest_free_cell(P.free[L][:nx, :ny], u, v)
        rew[i] += 0.05 * (before - min(S.dsrc[i, u, v], 20.0))
        if S.n[i] >= S.hx.shape[1] - 1:
            rew[i] -= 0.5; done[i] = True
            info[i, 0] = 0; info[i, 1] = 0; info[i, 5] = 1
    if done[i]:
        info[i, 2] = S.n[i] - 1; info[i, 3] = S.metres[i]; info[i, 4] = S.secs[i]
        reset_one(i, S, P, PA, T_RE, T_IM, STEER, FREQ)
    look(i, S, P, O)


@njit(cache=True, parallel=True)
def step_all(act, S, P, O, rew, done, info, sec_cost, PA, T_RE, T_IM, STEER, FREQ):
    for i in prange(act.shape[0]):
        step_one(i, act, S, P, O, rew, done, info, sec_cost, PA, T_RE, T_IM, STEER, FREQ)


class FastEnv:
    def __init__(self, N, pool, sec_cost=0.004):
        self.P = Pool_(**{k: pool[k] for k in Pool_._fields})
        s, o = make_state(N, pool)
        self.S, self.O = State(**{k: s[k] for k in State._fields}), Obs(**{k: o[k] for k in Obs._fields})
        self.N, self.sec_cost = N, sec_cost
        self.K = (PA, T_RE, T_IM, STEER, FREQ)
        self.rew, self.done, self.info = np.zeros(N), np.zeros(N, bool), np.zeros((N, 6))

    def reset(self):
        reset_all(self.S, self.P, self.O, *self.K)
        return self.O

    def step(self, act):
        step_all(np.asarray(act, np.int64), self.S, self.P, self.O, self.rew, self.done, self.info, self.sec_cost, *self.K)
        return self.O, self.rew, self.done, self.info
