"""Soniq (formerly EarBot) direction finding: SRP-PHAT (sum of pairwise GCC-PHAT) for a 16-mic planar array.

Usage:
  python srp_phat.py rec.wav            # one 16-channel WAV
  python srp_phat.py ch01.wav ... ch16.wav
  python srp_phat.py --selftest         # synthetic check, no recordings needed

Mic geometry is the real channel-to-position table from the Cyberwave mic-array twin
(4x4, 42 mm pitch, but a snake channel order, not row-major).
Also prints per-channel RMS so we can tell whether the sim gives level differences
(fallback: loudness-gradient search) even if it gives no timing differences.
"""
import sys, wave
import numpy as np

from soniq.config import load_config

_CFG = load_config()
C = _CFG["audio"]["speed_of_sound_m_s"]
FS_DEFAULT = _CFG["audio"]["sample_rate_hz"]
PITCH = 0.042  # confirmed against the twin (kept only for reference)

# Real mic positions (metres, x/y in the array link frame) read from the Cyberwave
# "mic array" twin on 2026-12-07. NOT row-major: channels 1-8 sit on the x<0 side and 9-16 on
# the x>0 side, snaking up and down. Pitch is 42 mm, but the link origin is not the array
# centre (y is shifted by +0.0218), so we recentre before use.
TWIN_XY = [
    (-0.021, -0.0412), (-0.063, -0.0412), (-0.021, 0.0008), (-0.063, 0.0008),
    (-0.021, 0.0428), (-0.063, 0.0428), (-0.021, 0.0848), (-0.063, 0.0848),
    (0.063, 0.0848), (0.021, 0.0848), (0.063, 0.0428), (0.021, 0.0428),
    (0.063, 0.0008), (0.021, 0.0008), (0.063, -0.0412), (0.021, -0.0412),
]

def grid_positions(pitch=PITCH):
    """Mic positions in channel order (ch01..ch16), centred on the array middle."""
    p = np.array(TWIN_XY, dtype=float)
    return p - p.mean(0)

def read_wavs(paths):
    chans, fs = [], None
    for p in paths:
        with wave.open(p) as w:
            fs = w.getframerate(); n = w.getnchannels(); sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        dt = {2: np.int16, 4: np.int32}[sw]
        a = np.frombuffer(raw, dt).astype(np.float64).reshape(-1, n)
        chans.extend(a.T)
    L = min(len(c) for c in chans)
    return np.stack([c[:L] for c in chans]), fs

def srp_phat(x, fs, pos, n_az=360):
    M, N = x.shape
    nfft = 1 << int(np.ceil(np.log2(2 * N)))
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    az = np.radians(np.arange(n_az) * 360 / n_az)
    u = np.stack([np.cos(az), np.sin(az)], 1)          # far-field look directions
    tau = -(pos @ u.T) / C                               # (M, n_az) arrival delay per mic
    band = (f > 300) & (f < 6000)                        # chirp band only, keeps it fast
    X, f = X[:, band], f[band]
    P = np.zeros(n_az)
    for i in range(M):
        for j in range(i + 1, M):
            G = X[i] * np.conj(X[j]); G /= np.abs(G) + 1e-12
            dtau = tau[i] - tau[j]
            P += np.real(np.exp(2j * np.pi * np.outer(dtau, f)) @ G)
    k = int(np.argmax(P))
    return np.degrees(az[k]), P

def synth(bearing_deg, fs=FS_DEFAULT, snr_db=20, pos=None):
    pos = grid_positions() if pos is None else pos
    t = np.arange(int(0.5 * fs)) / fs
    sig = np.sin(2 * np.pi * (1000 * t + 1000 * t**2))  # 1-2 kHz sweep, like the test chirp
    u = np.array([np.cos(np.radians(bearing_deg)), np.sin(np.radians(bearing_deg))])
    nfft = 1 << int(np.ceil(np.log2(2 * len(sig))))
    S = np.fft.rfft(sig, nfft); f = np.fft.rfftfreq(nfft, 1 / fs)
    out = []
    rng = np.random.default_rng(0)
    for p in pos:
        d = -(p @ u) / C
        y = np.fft.irfft(S * np.exp(-2j * np.pi * f * d), nfft)[:len(sig)]
        y += rng.normal(0, 10 ** (-snr_db / 20) * np.std(sig), len(y))
        out.append(y)
    return np.stack(out), fs

def main(a):
    pos = grid_positions()
    if a and a[0] == "--selftest":
        errs = []
        for b in [0, 37, 90, 145, 200, 290]:
            x, fs = synth(b)
            est, _ = srp_phat(x, fs, pos)
            e = (est - b + 180) % 360 - 180; errs.append(abs(e))
            print(f"true {b:5.1f}  est {est:5.1f}  err {e:+.1f} deg")
        print(f"max abs error {max(errs):.1f} deg")
        return
    x, fs = read_wavs(a)
    print(f"{x.shape[0]} channels, {fs} Hz, {x.shape[1]/fs:.2f} s")
    rms = np.sqrt((x**2).mean(1)); print("RMS dB re max:", np.round(20*np.log10(rms/rms.max()+1e-12), 2))
    if x.shape[0] != len(pos): print("channel count != 16, check geometry"); return
    est, P = srp_phat(x, fs, pos)
    flat = (P.max() - P.min()) / (abs(P).max() + 1e-12)
    print(f"bearing {est:.1f} deg (0 = +x of array), peak contrast {flat:.3f} (near 0 means no timing info)")

if __name__ == "__main__":
    main(sys.argv[1:])
