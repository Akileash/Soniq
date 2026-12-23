"""The Cyberwave robot against a stand-in SDK (no account, no network): it drives, reads the live pose,
hears with scene hearing (synthetic), grabs the camera, asks the look workflow and posts the alert.
Also checks it keeps going when a drive gets no acknowledgment and when the alert can't be posted."""
import os
import sys
import types

import numpy as np
import pytest

from soniq.scene import FloorPlan

ROOT = os.path.dirname(os.path.dirname(__file__))
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
MODEL = os.path.join(ROOT, "models", "yamnet.tflite")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="YAMNet model not downloaded")


class FakeSim:
    """Behaves like the real sim did on Dec 23 2026: it stops 12 cm short of every goal, and it refuses a goal
    within 30 cm of anything (footprint only, whatever the height) with an answer that has no action id."""

    def __init__(self, start, drop_ack_every=0, alert_fails=False, hidden=(), empty_poses=0):
        self.plan, self.hidden, self.refusals = FloorPlan.load(SCENE), list(hidden), 0
        self.pos = np.asarray(start, float)
        self.drives, self.alerts, self.runs = 0, [], []
        self.empty_poses = empty_poses
        self.drop_ack_every, self.alert_fails = drop_ack_every, alert_fails


def fake_sdk(sim: FakeSim):
    class Pose:
        def get(self, timeout=3.0):
            if sim.mode != "simulation":  # like the real SDK: no sim data in live mode
                return types.SimpleNamespace(translation_dict=lambda: None)
            if sim.empty_poses > 0:  # seen Dec 23 2026: a sim that just came up first says (0, 0)
                sim.empty_poses -= 1
                return types.SimpleNamespace(translation_dict=lambda: {"x": 0.0, "y": 0.0, "z": 0.0}, orientation_dict=lambda: None)
            return types.SimpleNamespace(translation_dict=lambda: {"x": float(sim.pos[0]), "y": float(sim.pos[1]), "z": 0.06},
                                         orientation_dict=lambda: None)

    class Nav:
        def goto(self, position=None, **kw):
            assert sim.mode == "simulation", "drive sent to the real robot, not the sim"
            target = np.asarray(position[:2], float)
            for x0, y0, x1, y1 in list(sim.plan.obstacles.values()) + sim.hidden:
                if x0 - 0.3 < target[0] < x1 + 0.3 and y0 - 0.3 < target[1] < y1 + 0.3:
                    sim.refusals += 1
                    return {"detail": "The target is within the safety margin of a known obstacle"}
            sim.drives += 1
            gap = target - sim.pos
            dist = float(np.linalg.norm(gap))
            if dist > 0.12:
                sim.pos = sim.pos + gap * (dist - 0.12) / dist
            return {"action_id": f"a{sim.drives}"}

        def wait_for_completion(self, action_id, timeout=120.0, raise_on_failure=True):
            if sim.drop_ack_every and sim.drives % sim.drop_ack_every == 0:
                raise TimeoutError("no ack")
            return {"status": "completed", "action_id": action_id}

    class Alerts:
        def create(self, name, **kw):
            if sim.alert_fails:
                raise RuntimeError("alerts down")
            sim.alerts.append((name, kw))

    class Twin:
        uuid = "rover-uuid"
        pose, navigation, alerts = Pose(), Nav(), Alerts()

        def get_frame(self, fmt="bytes", source="cloud"):
            return b"\xff\xd8fakejpeg"

    class Run:
        status, is_terminal, error = "success", True, None
        result = {"result": "A wet floor under an open sink cabinet, about half a metre ahead."}

        def refresh(self):
            return self

    class Workflow:
        def trigger(self, params=None):
            sim.runs.append(params)
            return Run()

    class Cyberwave:
        def __init__(self, mode="live"):
            sim.mode = mode
            self.workflows = types.SimpleNamespace(get=lambda slug: Workflow())

        def twin(self, twin_id=None, environment_id=None):
            return Twin()

    return types.SimpleNamespace(Cyberwave=Cyberwave)


def run_once(monkeypatch, sound="slow_leak", **simkw):
    from soniq.backends.cyberwave import CyberwaveRobot
    from soniq.brain import Brain
    from soniq.classify import SoundNamer

    plan = FloorPlan.load(SCENE)
    sim = FakeSim(plan.start, **simkw)
    monkeypatch.setitem(sys.modules, "cyberwave", fake_sdk(sim))
    robot = CyberwaveRobot(plan, rover="earbot/twins/rover-grounded", mic="earbot/twins/mic-array",
                           environment="earbot/envs/earbot-lab", ears="scene", scene_path=SCENE,
                           sound=sound, settle_s=0, look_workflow="earbot/workflows/soniq-look", log=lambda m: None)
    rep = Brain(robot, plan, namer=SoundNamer(MODEL), log=lambda m: None).run()
    return sim, robot, rep


def test_full_run_on_stand_in_sdk(monkeypatch):
    sim, robot, rep = run_once(monkeypatch)
    assert rep.method.startswith("direction")
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.6
    assert sim.drives > 3
    assert rep.camera and "sink" in rep.camera
    assert robot.last_picture == b"\xff\xd8fakejpeg"
    assert sim.alerts and sim.alerts[0][1]["alert_type"] == "soniq_report"
    assert sim.runs and "prompt" in sim.runs[0]


def test_keeps_going_without_acks_or_alerts(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, drop_ack_every=3, alert_fails=True)
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.6
    assert not sim.alerts  # alert failed, but the run still finished with a report
    assert rep.heard


# the ceiling lights that stopped the first real run: Cyberwave counts them as in the way at floor level
LIGHTS = [(x - 0.6, y - 0.125, x + 0.6, y + 0.125) for x in (-3, 0, 3) for y in (-1, 1)]


@pytest.mark.parametrize("sound,source", [("fire_alarm", (0.8, -2.88)), ("slow_leak", (2.0, 0.0))])
def test_gets_there_when_the_sim_refuses_some_drives(monkeypatch, sound, source):
    sim, robot, rep = run_once(monkeypatch, sound=sound, hidden=LIGHTS)
    assert np.linalg.norm(np.asarray(rep.end) - np.asarray(source)) < 0.75, (rep.end, rep.stopped_because)
    assert np.linalg.norm(np.asarray(robot.position()) - sim.pos) < 0.02  # it knows where it really is
    assert rep.level_end_db > rep.level_start_db + 8


def test_plan_keeps_the_sims_safety_gap(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, sound="fire_alarm")
    assert sim.refusals == 0  # with the scene file right, no drive is refused
    assert np.linalg.norm(np.asarray(rep.end) - np.array([0.8, -2.88])) < 0.6
    # the picture is taken from further back, facing the alarm
    gap = np.array([0.8, -2.88]) - sim.pos
    assert 0.6 < np.linalg.norm(gap) < 1.4
    off = np.degrees(np.arctan2(gap[1], gap[0]) - robot.heading)
    assert abs((off + 180) % 360 - 180) < 50


def test_waits_for_a_real_position_when_the_sim_just_started(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, empty_poses=3)
    assert np.linalg.norm(np.asarray(rep.start) - np.array([-2.0, 0.0])) < 0.05
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.6
    assert rep.label not in ("Chewing, mastication", "Unclear sound")


def test_says_it_is_not_sure_instead_of_naming_a_guess():
    from soniq.brain import Report

    r = Report(heard=[{"name": "Chewing, mastication", "score": 0.059}, {"name": "Liquid", "score": 0.049}])
    assert r.label == "Unclear sound" and "Chewing" not in r.headline
