"""Offline tests for Soniq. All audio in these tests is SYNTHETIC.

Run from the repo root:  python -m unittest discover -s tests -v"""
import json, os, sys, subprocess, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from soniq.config import load_config
from soniq.srp_phat import grid_positions, srp_phat, synth
from soniq import loudness_gradient as lg
from soniq import scene

SINK_NAMES = {"Kitchen Island (countertop footprint)", "Sink Cabinet Door (closed)",
              "Sink Cabinet Door (open)", "Leaking Drain Pipe", "Water Puddle (leak)"}


def load_path(name):
    with open(os.path.join(ROOT, "paths", name)) as f:
        return json.load(f)["path"]


class SoniqTests(unittest.TestCase):
    def test_config_loads(self):
        cfg = load_config()
        assert cfg["search"]["bearing_source"] in ("srp", "loudness")
        assert len(cfg["scene"]["speaker_xy"]) == 2
        assert cfg["scene"]["path_z_m"] == 0.06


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


    def test_search_parks_in_front_of_the_sink_with_both_bearing_sources(self):
        for use in ("srp", "loudness"):
            path, _ = lg.navigate(use=use)
            end = path[-1]
            assert np.linalg.norm(lg.SPEAKER - end) < 0.4, (use, end)
            for p in path:
                assert not lg.in_ottoman(p, margin=0.0), (use, p)


    def test_scene_lists_the_sink_obstacles(self):
        names = {ob["name"] for ob in scene.OBSTACLES}
        assert SINK_NAMES <= names, SINK_NAMES - names
        assert "Ottoman" in names


    def test_distance_helper(self):
        box = {"shape": "box", "center_xy": [0, 0], "size_xy": [2, 2], "yaw_deg": 0}
        assert scene.distance([0, 0], box) == 0.0
        assert abs(scene.distance([2, 0], box) - 1.0) < 1e-9
        rot = dict(box, yaw_deg=45)
        assert abs(scene.distance([2, 0], rot) - (2 - np.sqrt(2))) < 1e-9
        circ = {"shape": "circle", "center_xy": [1, 1], "radius_m": 0.5}
        assert abs(scene.distance([1, 2], circ) - 0.5) < 1e-9


    def test_paths_keep_clear_of_every_obstacle(self):
        """No path point or segment (start included) comes within the required clearance:
        rover radius 0.25 m for solid obstacles, floor_marker_clearance_m for the puddle."""
        for name in ("soniq_path_srp.json", "soniq_path_loudness.json", "soniq_path_verified_dec15.json"):
            pts = [lg.START] + [np.array([p["x"], p["y"]]) for p in load_path(name)]
            for ob_name, (d, req, worst) in scene.clearance_report(pts).items():
                assert d >= req - 1e-9, (name, ob_name, round(d, 3), req, worst)
            for p in pts:
                assert scene.in_room(p), (name, p)


    def test_srp_export_matches_the_verified_drive(self):
        """export_path.py srp writes z 0.06 and the Dec 15 verified points, end (1.713, -0.087)."""
        out = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "scripts", "export_path.py"), "srp"],
                             capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, out.stdout + out.stderr
        got, ref = load_path("soniq_path_srp.json"), load_path("soniq_path_verified_dec15.json")
        assert got == ref, (got, ref)
        assert all(p["z"] == 0.06 for p in got)
        assert (got[-1]["x"], got[-1]["y"]) == (1.713, -0.087)


    def test_exported_paths_are_valid_world_points(self):
        for use in ("srp", "loudness"):
            pts = load_path(f"soniq_path_{use}.json")
            assert 1 <= len(pts) <= 30
            for p in pts:
                assert set(p) == {"x", "y", "z"}


if __name__ == "__main__":
    unittest.main()
