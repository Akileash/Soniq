"""Offline tests for Soniq. All audio in these tests is SYNTHETIC.

Run from the repo root:  python -m unittest discover -s tests -v"""
import json, os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from soniq.config import load_config
from soniq.srp_phat import grid_positions, srp_phat, synth
from soniq import loudness_gradient as lg


class SoniqTests(unittest.TestCase):
    def test_config_loads(self):
        cfg = load_config()
        assert cfg["search"]["bearing_source"] in ("srp", "loudness")
        assert len(cfg["scene"]["speaker_xy"]) == 2


    def test_mic_geometry_has_16_channels_and_is_centred(self):
        pos = grid_positions()
        assert pos.shape == (16, 2)
        assert np.allclose(pos.mean(0), 0, atol=1e-9)


    def test_srp_phat_recovers_synthetic_bearings(self):
        pos = grid_positions()
        for b in [0, 37, 90, 145, 200, 290]:
            x, fs = synth(b)
            est, _ = srp_phat(x, fs, pos)
            err = (est - b + 180) % 360 - 180
            assert abs(err) <= 2.0, (b, est)


    def test_search_reaches_speaker_with_both_bearing_sources(self):
        for use in ("srp", "loudness"):
            path, _ = lg.navigate(use=use)
            end = path[-1]
            assert np.linalg.norm(lg.SPEAKER - end) < 0.4, (use, end)
            for p in path:
                assert not lg.in_crate(p, margin=0.0), (use, p)


    def test_exported_paths_are_valid_world_points(self):
        for use in ("srp", "loudness"):
            with open(os.path.join(ROOT, "paths", f"soniq_path_{use}.json")) as f:
                pts = json.load(f)["path"]
            assert 1 <= len(pts) <= 30
            for p in pts:
                assert set(p) == {"x", "y", "z"}


if __name__ == "__main__":
    unittest.main()
