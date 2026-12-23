import numpy as np
from soniq.audio import Detector, level_db


def test_level_tracks_amplitude():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(16000).astype(np.float32) * 0.01
    assert abs((level_db(x * 10) - level_db(x)) - 20.0) < 0.5


def test_intermittent_sound_measured_by_loud_parts():
    quiet = np.zeros(32000, np.float32)
    drip = quiet.copy(); drip[1000:1600] = 0.5  # one short burst in 2 s
    assert level_db(drip) > level_db(quiet + 1e-4) + 40


def test_detector_needs_margin_over_room():
    rng = np.random.default_rng(1)
    d = Detector(margin_db=10)
    for _ in range(3):
        d.learn(rng.standard_normal(16000).astype(np.float32) * 1e-3)
    assert not d.heard(rng.standard_normal(16000).astype(np.float32) * 2e-3)[0]  # +6 dB: not enough
    assert d.heard(rng.standard_normal(16000).astype(np.float32) * 1e-2)[0]      # +20 dB: heard
