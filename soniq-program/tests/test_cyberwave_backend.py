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
    def __init__(self, start, drop_ack_every=0, alert_fails=False):
        self.pos = np.asarray(start, float)
        self.drives, self.alerts, self.runs = 0, [], []
        self.drop_ack_every, self.alert_fails = drop_ack_every, alert_fails


def fake_sdk(sim: FakeSim):
    class Pose:
        def get(self, timeout=3.0):
            if sim.mode != "simulation":  # like the real SDK: no sim data in live mode
                return types.SimpleNamespace(translation_dict=lambda: None)
            return types.SimpleNamespace(translation_dict=lambda: {"x": float(sim.pos[0]), "y": float(sim.pos[1]), "z": 0.06})

    class Nav:
        def goto(self, position=None, **kw):
            sim.drives += 1
            assert sim.mode == "simulation", "drive sent to the real robot, not the sim"
            # the rover stops a little short of the goal, like the sim does
            target = np.asarray(position[:2], float)
            sim.pos = sim.pos + (target - sim.pos) * 0.95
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


def run_once(monkeypatch, **simkw):
    from soniq.backends.cyberwave import CyberwaveRobot
    from soniq.brain import Brain
    from soniq.classify import SoundNamer

    plan = FloorPlan.load(SCENE)
    sim = FakeSim(plan.start, **simkw)
    monkeypatch.setitem(sys.modules, "cyberwave", fake_sdk(sim))
    robot = CyberwaveRobot(plan, rover="earbot/twins/rover-grounded", mic="earbot/twins/mic-array",
                           environment="earbot/envs/earbot-lab", ears="scene", scene_path=SCENE,
                           sound="slow_leak", look_workflow="earbot/workflows/soniq-look", log=lambda m: None)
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
