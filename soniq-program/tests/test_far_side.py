"""A sound on the far side of the kitchen island: Soniq has to drive round to it, not stop on the near side."""
import json
import os

import numpy as np
import pytest

from soniq.backends.offline import OfflineHome
from soniq.brain import Brain

ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.mark.parametrize("spot", [(4.3, 1.4), (4.25, 0.4)])
def test_goes_round_the_island(tmp_path, spot):
    with open(os.path.join(ROOT, "scenes", "soniq_home.json")) as f:
        scene = json.load(f)
    wav = os.path.abspath(os.path.join(ROOT, "sounds", "crying_baby.wav"))
    scene["test_sounds"] = {"moved": {"position": list(spot), "file": wav, "level_db": 4, "kind": "recorded (CC0)"}}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(scene))
    home = OfflineHome(str(path), "moved", seed=1)
    rep = Brain(home, home.plan, log=lambda m: None).run()
    assert np.linalg.norm(np.asarray(rep.end) - home.source) < 0.8
