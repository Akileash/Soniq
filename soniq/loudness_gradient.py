"""Soniq (formerly EarBot) loudness-gradient fallback search. ALL AUDIO HERE IS SYNTHETIC.

Why synthetic: the Cyberwave cloud sim only gives one mono mic stream and the connector cannot
download recordings (see session-queue.md, session 3). Here we generate 16-channel audio from the
real scene geometry instead and run the search on it on the box.

Model (labelled assumptions, not Cyberwave behaviour):
- speaker at (2, 0), rover start (-2, 0), Ottoman (obstacle, called the Floor Crate before Dec 16)
  centred (0.3, 0.4), 0.57 x 0.49 m bounding box
- kitchen island, sink cabinet doors, drain pipe and puddle near the speaker: footprints in
  config/soniq.json (scene.obstacles), checked by soniq/scene.py
- sound level at each mic falls as 1/r with distance (free-field spreading), plus sensor noise
- delay = r / 343 m/s
Rover = point with radius 0.25 m for clearance.

Usage: python loudness_gradient.py
"""
import sys, os
import numpy as np
from soniq.config import load_config
from soniq.srp_phat import grid_positions, srp_phat
from soniq import scene

_CFG = load_config()
FS = _CFG["audio"]["sample_rate_hz"]
C = _CFG["audio"]["speed_of_sound_m_s"]
SPEAKER = np.array(_CFG["scene"]["speaker_xy"], dtype=float)
START = np.array(_CFG["scene"]["rover_start_xy"], dtype=float)
OTTOMAN_C = np.array(_CFG["scene"]["ottoman_center_xy"], dtype=float)
OTTOMAN_HALF = np.array(_CFG["scene"]["ottoman_half_size_xy"], dtype=float)
CRATE_C, CRATE_HALF = OTTOMAN_C, OTTOMAN_HALF  # old names, kept for older scripts
ROVER_R = _CFG["scene"]["rover_radius_m"]
SEARCH = _CFG["search"]

def chirp():
    t = np.arange(int(0.5 * FS)) / FS
    return np.sin(2 * np.pi * (1000 * t + 1000 * t**2))  # 1-2 kHz sweep, like the test chirp

def rot(h):
    return np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])

def synth_at(rover_xy, heading, snr_db=20, seed=0):
    """SYNTHETIC 16-channel audio heard by the array on the rover at rover_xy facing heading."""
    pos = grid_positions()
    mics = rover_xy + pos @ rot(heading).T
    sig = chirp(); nfft = 1 << int(np.ceil(np.log2(2 * len(sig))))
    S = np.fft.rfft(sig, nfft); f = np.fft.rfftfreq(nfft, 1 / FS)
    rng = np.random.default_rng(seed)
    out = []
    for m in mics:
        r = max(np.linalg.norm(SPEAKER - m), 0.05)
        y = np.fft.irfft(S * np.exp(-2j * np.pi * f * r / C) / r, nfft)[:len(sig)]
        out.append(y)
    x = np.stack(out)
    # noise floor fixed relative to the level at 4 m, so closer = higher SNR
    noise = 10 ** (-snr_db / 20) * (np.std(sig) / 4.0)
    x += rng.normal(0, noise, x.shape)
    return x, FS

def loudness_db(x):
    """Overall array loudness: RMS over all 16 mics, in dB (arbitrary reference)."""
    return 20 * np.log10(np.sqrt((x**2).mean()) + 1e-12)

def per_mic_bearing(x):
    """Bearing from the per-mic loudness gradient (fit a plane to per-mic dB over mic xy)."""
    pos = grid_positions()
    L = 20 * np.log10(np.sqrt((x**2).mean(1)) + 1e-12)
    A = np.c_[np.ones(len(pos)), pos]
    coef, *_ = np.linalg.lstsq(A, L, rcond=None)
    g = coef[1:]
    return np.degrees(np.arctan2(g[1], g[0])), np.linalg.norm(g)

def true_bearing(rover_xy, heading):
    d = SPEAKER - rover_xy
    return (np.degrees(np.arctan2(d[1], d[0]) - heading) + 180) % 360 - 180

def in_ottoman(p, margin=ROVER_R):
    return np.all(np.abs(p - OTTOMAN_C) < OTTOMAN_HALF + margin)

in_crate = in_ottoman  # old name

def sample_gradient(p, probe=0.3, snr_db=20, seed=0):
    """Loudness-gradient estimate without heading changes: sample loudness at p and at
    4 probe offsets (+x, -x, +y, -y in world frame), fit a plane, return gradient direction (deg, world)."""
    offs = [np.zeros(2), [probe, 0], [-probe, 0], [0, probe], [0, -probe]]
    pts, L = [], []
    for k, o in enumerate(offs):
        q = p + np.array(o, float)
        x, _ = synth_at(q, 0.0, snr_db, seed + k)
        pts.append(q); L.append(loudness_db(x))
    pts, L = np.array(pts), np.array(L)
    A = np.c_[np.ones(len(pts)), pts - p]
    coef, *_ = np.linalg.lstsq(A, L, rcond=None)
    g = coef[1:]
    return np.degrees(np.arctan2(g[1], g[0])), g, L

def wrap(a):
    return (a + 180) % 360 - 180

if __name__ == "__main__":
    print("ALL AUDIO SYNTHETIC (1/r spreading, 20 dB SNR at 4 m)\n")
    print("A) Per-mic loudness gradient at one position (rover at start, facing +x)")
    for seed in range(3):
        x, fs = synth_at(START, 0.0, 20, seed)
        b, mag = per_mic_bearing(x)
        srp, _ = srp_phat(x, fs, grid_positions())
        L = 20 * np.log10(np.sqrt((x**2).mean(1)));
        print(f"  seed {seed}: per-mic gradient bearing {b:+7.1f} deg (|grad| {mag:.2f} dB/m), "
              f"SRP-PHAT {srp:5.1f} deg, per-mic spread {L.max()-L.min():.3f} dB")
    print(f"  true bearing {true_bearing(START, 0.0):+.1f} deg")

    print("\nB) Positional loudness gradient (probe 0.3 m, 4 offsets)")
    for p in [START, np.array([-1.0, -1.0]), np.array([0.5, -1.5])]:
        b, g, L = sample_gradient(p)
        tb = true_bearing(p, 0.0)
        print(f"  rover ({p[0]:+.1f},{p[1]:+.1f}): est {b:+6.1f} deg, true {tb:+6.1f} deg, err {wrap(b-tb):+5.1f} deg, "
              f"loudness samples {np.round(L - L[0], 2)} dB re centre")

# ---------------- navigation (item 4) ----------------
def seg_hits_box(a, b, c=OTTOMAN_C, half=OTTOMAN_HALF + ROVER_R + 0.05, n=60):
    for t in np.linspace(0, 1, n):
        if np.all(np.abs(a + t * (b - a) - c) < half):
            return True
    return False

def navigate(step=0.5, stop_dist=0.4, snr_db=20, max_iter=30, seed=0, use="srp",
             standoff=SEARCH.get("arrival_standoff_m", 0.3)):
    """Box-side 2D loop on SYNTHETIC audio:
    measure (bearing + overall loudness) -> turn toward bearing -> drive a step
    -> re-measure -> stop at the loudness peak (or within stop_dist of the speaker).
    use='srp': bearing from SRP-PHAT (needs timing differences between mics).
    use='loudness': bearing from the positional loudness gradient (4 probe offsets of 0.3 m,
      sampled without moving, i.e. assumes the probes can be reached or are virtual).
    Ottoman: known from the scene map. If the next step would clip it (+rover radius),
    go to a via point south of it, then resume listening.
    Sink keep-out (island, cabinet doors, drain pipe, puddle; footprints from the scene map):
    if the next step would come too close, the last step heads straight at the sound and
    stops `standoff` m short of it, so the rover parks in front of the open cabinet."""
    p = START.copy(); h = 0.0; path = [p.copy()]; log = []
    prev_L = None
    via = np.array([OTTOMAN_C[0] + 0.2, OTTOMAN_C[1] - (OTTOMAN_HALF[1] + ROVER_R + 0.35)])
    on_detour = False
    for it in range(max_iter):
        x, fs = synth_at(p, h, snr_db, seed + it)
        L = loudness_db(x)
        if use == "srp":
            b, _ = srp_phat(x, fs, grid_positions()); b = wrap(b)
        else:
            bw, _, _ = sample_gradient(p, snr_db=snr_db, seed=seed + 10 * it)
            b = wrap(bw - np.degrees(h))
        d = np.linalg.norm(SPEAKER - p)
        log.append((it, p.copy(), np.degrees(h), b, L, d))
        if prev_L is not None and L < prev_L - 0.05 and not on_detour:
            log.append(("stop: loudness dropped after last step (peak passed)",)); break
        if d < stop_dist:
            log.append(("stop: within %.1f m of speaker" % stop_dist,)); break
        prev_L = L
        if on_detour:
            if np.linalg.norm(via - p) < 0.05:
                on_detour = False   # past the ottoman, listen again
            else:
                b = wrap(np.degrees(np.arctan2(*(via - p)[::-1])) - np.degrees(h))
        h = h + np.radians(b)
        dist_step = step if not on_detour else min(step, np.linalg.norm(via - p))
        nxt = p + dist_step * np.array([np.cos(h), np.sin(h)])
        if not on_detour and seg_hits_box(p, nxt):
            on_detour = True
            h = np.radians(np.degrees(np.arctan2(*(via - p)[::-1])))
            nxt = p + min(step, np.linalg.norm(via - p)) * np.array([np.cos(h), np.sin(h)])
            log.append(("ottoman in the way: detour via (%.2f, %.2f) south of the ottoman" % tuple(via),))
        if not on_detour and not scene.segment_clear(p, nxt, scene.sink_zone()):
            here = np.round(p, 3)  # the exported (mm) point the rover actually drives to
            to_src = SPEAKER - here
            final = SPEAKER - standoff * to_src / np.linalg.norm(to_src)
            log.append(("sink keep-out ahead: last step heads at the sound, stops %.2f m short at (%.3f, %.3f)"
                        % (standoff, final[0], final[1]),))
            path.append(final)
            break
        p = nxt; path.append(p.copy())
    return path, log

if __name__ == "__main__":
    print("\nC) Noise check for per-mic loudness gradient (rover at start)")
    for snr in [20, 10, 0]:
        errs = []
        for seed in range(5):
            x, fs = synth_at(START + [0, -1.0], np.radians(30), snr, seed)
            b, _ = per_mic_bearing(x)
            errs.append(wrap(b - true_bearing(START + [0, -1.0], np.radians(30))))
        print(f"  SNR {snr:3d} dB: per-mic gradient errors {np.round(errs,1)} deg")

    print("\nD) Navigation loop on SYNTHETIC audio (box-side 2D model, not the Cyberwave sim)")
    for use in ["srp", "loudness"]:
        path, log = navigate(snr_db=20, use=use)
        print(f"  bearing source: {use}")
        for row in log:
            if len(row) == 1:
                print("   ", row[0]); continue
            it, p, hd, b, L, d = row
            print(f"    it {it:2d}  pos ({p[0]:+.2f},{p[1]:+.2f})  heading {hd:+6.1f}  bearing {b:+6.1f}  loudness {L:6.2f} dB  dist {d:.2f} m")
        end = path[-1]
        print(f"  {use}: {len(path)-1} moves, ended ({end[0]:+.2f},{end[1]:+.2f}), {np.linalg.norm(SPEAKER-end):.2f} m from speaker\n")
