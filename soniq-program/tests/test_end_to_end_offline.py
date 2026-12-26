"""Whole loop in the offline home (synthetic hearing). Needs the YAMNet model file in models/."""
import os
import numpy as np
import pytest

from soniq.backends.offline import OfflineHome
from soniq.brain import Brain

ROOT = os.path.dirname(os.path.dirname(__file__))
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
MODEL = os.path.join(ROOT, "models", "yamnet.tflite")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="YAMNet model not downloaded")


@pytest.fixture(scope="module")
def namer():
    from soniq.classify import SoundNamer
    return SoundNamer(MODEL)


@pytest.mark.parametrize("sound,within_m,label", [
    ("fire_alarm", 0.8, "Smoke detector, smoke alarm"),
    # water: it stops at the edge of the puddle, so not as close as before (0.8 m and 0.4 m, which were in it)
    ("burst_pipe", 1.4, None),
    ("slow_leak", 1.0, "Drip"),
])
def test_finds_and_names(namer, sound, within_m, label):
    home = OfflineHome(SCENE, sound, seed=1)
    rep = Brain(home, home.plan, namer=namer, log=lambda m: None).run()
    assert np.linalg.norm(np.asarray(rep.end) - home.source) < within_m
    assert rep.level_end_db > rep.level_start_db + 10
    view = home.source - np.asarray(rep.looked_from)  # the picture is taken facing the sound, with a clear view
    off = np.degrees(np.arctan2(view[1], view[0]) - home.heading)
    assert abs((off + 180) % 360 - 180) < 25 and np.linalg.norm(view) < 1.8
    if label:
        assert label in [h["name"] for h in rep.heard]


def test_quiet_room_reports_nothing(namer):
    home = OfflineHome(SCENE, "fire_alarm", quiet_clips=10_000)
    rep = Brain(home, home.plan, namer=namer, log=lambda m: None, max_wait_clips=3).run()
    assert rep.heard == [] and "nothing" in rep.stopped_because


def test_names_baby_recording(namer):
    from soniq.audio import load_wav
    names = [l.name for l in namer.name(load_wav(os.path.join(ROOT, "sounds", "crying_baby.wav")))]
    assert "Baby cry, infant cry" in names


def test_direction_finding_goes_through_the_doorway(namer):
    """The baby is behind the bedroom wall: the array should hear it from the doorway, and Soniq should get
    beside the crib in far fewer stops than loudness alone."""
    home = OfflineHome(SCENE, "crying_baby", seed=0)
    rep = Brain(home, home.plan, namer=namer, log=lambda m: None).run()
    assert rep.method.startswith("direction")
    reach = np.linalg.norm(np.asarray(home.plan.nearest_free(tuple(home.source))) - home.source)
    assert np.linalg.norm(np.asarray(rep.end) - home.source) < reach + 0.35
    assert not home.plan.walls_crossed(rep.end, home.source)
    stops = [t for t in rep.track if t["kind"] != "via"]
    assert len(stops) < 25
    assert all(t["bearing"] is not None for t in stops)
