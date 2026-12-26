"""Soniq must never drive over water: it would ruin the rover. These check every centimetre of the way, not only where it stops."""
import os

import numpy as np
import pytest

from soniq.backends.offline import OfflineHome
from soniq.brain import Brain
from soniq.scene import NEVER_WET, FloorPlan

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
PUDDLES = FloorPlan.load(SCENE).water  # the real ones in the Cyberwave scene, also when a test hides them from Soniq
BODY = 0.15  # the rover's farthest corner from its middle, measured on the model in the sim


def dry_gap(track) -> float:
    """The smallest distance between the rover's edge and any puddle along a whole track."""
    gap = 9.0
    for a, b in zip(track, track[1:]):
        for t in np.linspace(0, 1, 2 + int(np.linalg.norm(b - a) / 0.01)):
            x, y = a + (b - a) * t
            gap = min(gap, min(np.hypot(x - px, y - py) - r for px, py, r in PUDDLES.values()) - BODY)
    return gap


def drive(sound, planner, seed=1, hide=False):
    home = OfflineHome(SCENE, sound, seed=seed)
    if hide:
        home.plan.water = {}
    track, go = [np.array(home.pos)], home.go

    def logged(target):
        there = go(target)
        track.append(np.array(there))
        return there

    home.go = logged
    return home, Brain(home, home.plan, log=lambda m: None, planner=planner).run(), track


@pytest.mark.parametrize("planner", ["rules", "rl"])
@pytest.mark.parametrize("sound", ["slow_leak", "burst_pipe", "fire_alarm", "crying_baby"])
def test_never_drives_over_a_puddle_on_the_floor_plan(sound, planner):
    home, rep, track = drive(sound, planner)
    assert len(track) > 2 and dry_gap(track) > 0.12
    wet = sound in ("slow_leak", "burst_pipe")
    assert rep.kept_off_water == wet and ("water" in rep.stopped_because) == wet
    if wet:  # still close, and facing it, for the picture
        view = home.source - np.asarray(rep.looked_from)
        off = np.degrees(np.arctan2(view[1], view[0]) - home.heading)
        assert np.linalg.norm(view) < 1.4 and abs((off + 180) % 360 - 180) < 10


@pytest.mark.parametrize("planner", ["rules", "rl"])
@pytest.mark.parametrize("sound", ["slow_leak", "burst_pipe"])
def test_stays_dry_in_the_sim_that_stops_short(monkeypatch, sound, planner):
    """The sim stops 12 cm short of every goal, so the way it really drives isn't quite the way that was planned."""
    import test_cyberwave_backend as sdk

    monkeypatch.setenv("SONIQ_PLANNER", planner)
    sim, robot, rep = sdk.run_once(monkeypatch, sound=sound)
    assert len(sim.track) > 2 and dry_gap(sim.track) > 0.12


@pytest.mark.parametrize("planner", ["rules", "rl"])
def test_keeps_off_the_floor_by_a_water_sound_when_no_puddle_is_on_the_floor_plan(planner):
    home, rep, track = drive("burst_pipe", planner, hide=True)
    assert dry_gap(track) > 0.12 and rep.kept_off_water
    assert np.linalg.norm(home.source - track[-1]) < 3.0  # not as close, but it does go and look


def test_the_robot_itself_refuses_a_drive_through_water(monkeypatch):
    """The last word, whoever asks for the drive."""
    import sys

    import test_cyberwave_backend as sdk
    from soniq.backends.cyberwave import CyberwaveRobot

    plan = FloorPlan.load(SCENE)
    sim = sdk.FakeSim((1.2, -2.3))
    monkeypatch.setitem(sys.modules, "cyberwave", sdk.fake_sdk(sim))
    robot = CyberwaveRobot(plan, rover="r", mic="m", environment="e", ears="scene", scene_path=SCENE, sound="burst_pipe",
                           settle_s=0, ready_wait_s=0.5, log=lambda m: None)
    before = tuple(sim.pos)
    robot.go((3.0, -2.3))  # into the burst pipe's puddle
    robot.go((3.9, -2.2))  # across it, to a dry spot
    assert sim.drives == 0 and tuple(sim.pos) == before
    robot.go((1.2, -1.6))
    assert sim.drives == 1


def test_may_drive_away_from_water_it_already_stands_by():
    plan = FloorPlan.load(SCENE)
    x, y, r = plan.water["leak_puddle"]
    here = (x - r - BODY - NEVER_WET + 0.03, y)  # 3 cm closer than it would ever go
    assert plan.stays_dry(here, (here[0] - 0.5, y)) and not plan.stays_dry(here, (here[0] + 0.1, y))
