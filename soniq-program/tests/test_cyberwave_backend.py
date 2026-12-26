"""The Cyberwave robot against a stand-in SDK (no account, no network): it drives, reads the live pose,
hears with scene hearing (synthetic), grabs the camera, asks the camera model and posts the alert.
Also checks it keeps going when a drive gets no acknowledgment and when the alert can't be posted."""
import base64
import os
import sys
import types

import numpy as np
import pytest

from soniq.scene import FloorPlan

ROOT = os.path.dirname(os.path.dirname(__file__))
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
MODEL = os.path.join(ROOT, "models", "yamnet.tflite")
CLOSE_UP_SAYS = "A small red box with a white light is on the wall by the door."
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="YAMNet model not downloaded")


class FakeSim:
    """Behaves like the real sim did on Dec 23 2026: it stops 12 cm short of every goal, and it refuses a goal
    within 30 cm of anything (footprint only, whatever the height) with an answer that has no action id."""

    def __init__(self, start, drop_ack_every=0, alert_fails=False, hidden=(), empty_poses=0,
                 thing=None, mount="works", loading=0, model="works", close_up="works",
                 says="A wet floor under an open sink cabinet, about half a metre ahead."):
        self.plan, self.hidden, self.refusals = FloorPlan.load(SCENE), list(hidden), 0
        self.pos, self.yaw, self.frames = np.asarray(start, float), 0.0, []
        self.drives, self.alerts, self.runs = 0, [], []
        self.track = [np.array(self.pos)]  # everywhere it has been
        self.empty_poses = empty_poses
        self.thing, self.mount, self.aim, self.aims = thing, mount, (0.0, 0.0), []  # (x, y, height, colour) to photograph
        self.loading, self.loading_answers, self.says = loading, 0, says  # drives it turns down while it is still loading
        self.close_up = close_up  # the workflow that gets the same picture
        self.model, self.asked = model, []  # what the camera model was sent: (picture, prompt)
        self.drop_ack_every, self.alert_fails = drop_ack_every, alert_fails


    def camera(self, w=160, h=120) -> bytes:
        """A plain room (light wall, brown floor) with one coloured thing in it, through the rover's wide lens."""
        import io

        from PIL import Image

        from soniq import aim
        k = h / 2 / np.tan(np.radians(124.5 / 2))
        x, y = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        f, left, up = aim._axes(*self.aim)
        ray = f - x[..., None] / k * left - y[..., None] / k * up
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        img = np.where(ray[..., 2:] < -0.15, (150.0, 110.0, 70.0), (225.0, 225.0, 220.0))
        img = img * (1 + 0.08 * np.sin(40 * ray[..., 1:2]) * np.cos(40 * ray[..., 2:]))
        gx, gy = self.thing[0] - self.pos[0], self.thing[1] - self.pos[1]
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        to = np.array([c * gx + s * gy, -s * gx + c * gy, self.thing[2] - 0.25])
        img[ray @ (to / np.linalg.norm(to)) > np.cos(np.radians(5))] = self.thing[3]
        out = io.BytesIO()
        Image.fromarray(img.clip(0, 255).astype("uint8")).save(out, "JPEG", quality=95)
        return out.getvalue()


def fake_sdk(sim: FakeSim):
    class Pose:
        def get(self, timeout=3.0):
            if sim.mode != "simulation":  # like the real SDK: no sim data in live mode
                return types.SimpleNamespace(translation_dict=lambda: None)
            if sim.empty_poses > 0:  # seen Dec 23 2026: a sim that just came up first says (0, 0)
                sim.empty_poses -= 1
                return types.SimpleNamespace(translation_dict=lambda: {"x": 0.0, "y": 0.0, "z": 0.0}, orientation_dict=lambda: None)
            return types.SimpleNamespace(translation_dict=lambda: {"x": float(sim.pos[0]), "y": float(sim.pos[1]), "z": 0.06},
                                         orientation_dict=lambda: {"w": np.cos(sim.yaw / 2), "x": 0.0, "y": 0.0, "z": np.sin(sim.yaw / 2)})

    class Nav:
        def goto(self, position=None, yaw=None, **kw):
            assert sim.mode == "simulation", "drive sent to the real robot, not the sim"
            if sim.loading_answers < sim.loading:  # word for word what Cyberwave said on Dec 24 2026
                sim.loading_answers += 1
                return {"detail": "Simulation is not ready to receive navigation commands. Wait for the simulator to finish loading, then retry."}
            target = np.asarray(position[:2], float)
            for x0, y0, x1, y1 in list(sim.plan.obstacles.values()) + sim.hidden:
                if x0 - 0.3 < target[0] < x1 + 0.3 and y0 - 0.3 < target[1] < y1 + 0.3:
                    sim.refusals += 1
                    return {"detail": "The target is within the safety margin of a known obstacle"}
            sim.drives += 1
            sim.yaw = 0.0 if yaw is None else yaw  # like the real sim: it swings back to 0 when no yaw is given
            gap = target - sim.pos
            dist = float(np.linalg.norm(gap))
            if dist > 0.12:
                sim.pos = sim.pos + gap * (dist - 0.12) / dist
                sim.track.append(np.array(sim.pos))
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
            sim.frames.append((tuple(sim.pos), sim.yaw))
            if sim.thing:
                return sim.camera()
            return b"\xff\xd8fakejpeg"

    class Mqtt:
        connected, topic_prefix = False, ""

        def connect(self):
            self.connected = True

        def publish(self, topic, message, qos=0):
            assert self.connected and topic == "cyberwave/joint/rover-uuid/update" and message["source_type"] == "sim_tele"
            if sim.mount == "error":
                raise RuntimeError("no connection")
            pan, tilt = np.degrees(message["pt_base_link_to_pt_link1"]), -np.degrees(message["pt_link1_to_pt_link2"])
            sim.aims.append((float(pan), float(tilt)))
            if sim.mount == "works":
                sim.aim = sim.aims[-1]
            return True

    class Run:
        status, is_terminal, error = "success", True, None
        result, uuid, workflow_id = None, "run-1", "wf-1"  # the real run has no result of its own

        def refresh(self):
            return self

    class Model:
        def __init__(self, slug):
            assert slug == "openai/models/gpt-54-nano"

        def run(self, *, image, prompt, structured_task):
            sim.asked.append((image, prompt))
            sim.charged = sim.config.workspace_id
            if sim.model == "error":
                raise RuntimeError("model unavailable")
            return types.SimpleNamespace(status="completed", output=sim.says if sim.model == "works" else None)

    class Workflow:
        def __init__(self, slug):
            self.slug = slug

        def trigger(self, params=None):
            sim.runs.append((self.slug, params))
            sim.aim_when_asked = sim.aim
            if self.slug == "earbot/workflows/soniq-close-up":
                if sim.close_up == "inactive":
                    raise RuntimeError("workflow is not active")
                run = Run()
                run.uuid = "close-up"
                run.status = "error" if sim.close_up == "not saved" else "success"
                return run
            return Run()

    class Cyberwave:
        def __init__(self, mode="live"):
            sim.mode, self.mqtt = mode, Mqtt()
            step = lambda at, out, ok="success": types.SimpleNamespace(started_at=at, output_data=out, status=ok)  # noqa: E731
            steps = [step(1, [{"params": {"prompt": "Describe what is directly ahead"}}]),
                     step(2, [{"data": {"metadata": {"analysis": {"result": "Waiting for the camera model."}}}}]),
                     step(3, [{"data": {"metadata": {"analysis": {
                         "prompt": "Describe what is directly ahead",
                         "result": sim.says}}}}])]
            close_up = [step(1, [{"params": {"prompt": "Describe what is directly ahead"}}]),
                        step(2, [{"result": "NO PICTURE. I can't see one here." if sim.close_up == "no picture" else CLOSE_UP_SAYS}]),
                        step(3, [{"result": "The picture could not be saved"}], "error") if sim.close_up == "not saved"
                        else step(3, [{"attachment_uuid": "a-1"}])]
            self.api = types.SimpleNamespace(src_app_api_workflows_get_workflow_execution=lambda wf, run:
                                             types.SimpleNamespace(node_executions=close_up if run == "close-up" else steps))
            self.workflows = types.SimpleNamespace(get=lambda slug: Workflow(slug))
            self.config = types.SimpleNamespace(workspace_id=None)
            self.environments = types.SimpleNamespace(get=lambda slug: types.SimpleNamespace(workspace_uuid="workspace-of-" + slug))
            sim.config = self.config
            self.models = types.SimpleNamespace(playground=lambda slug: Model(slug))

        def twin(self, twin_id=None, environment_id=None):
            return Twin()

    return types.SimpleNamespace(Cyberwave=Cyberwave)


def run_once(monkeypatch, sound="slow_leak", start=None, look_workflow="earbot/workflows/soniq-look", **simkw):
    from soniq.backends.cyberwave import CyberwaveRobot
    from soniq.brain import Brain
    from soniq.classify import SoundNamer

    plan = FloorPlan.load(SCENE)
    sim = FakeSim(start or plan.start, **simkw)
    monkeypatch.setitem(sys.modules, "cyberwave", fake_sdk(sim))
    robot = CyberwaveRobot(plan, rover="earbot/twins/rover-grounded", mic="earbot/twins/mic-array",
                           environment="earbot/envs/earbot-lab", ears="scene", scene_path=SCENE,
                           sound=sound, settle_s=0, camera_wait_s=0.05, ready_wait_s=0.5, look_workflow=look_workflow, log=lambda m: None)
    rep = Brain(robot, plan, namer=SoundNamer(MODEL), log=lambda m: None).run()
    return sim, robot, rep


def test_full_run_on_stand_in_sdk(monkeypatch):
    sim, robot, rep = run_once(monkeypatch)
    assert rep.method.startswith("direction")
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.95
    assert sim.drives > 3
    assert rep.camera and "sink" in rep.camera
    assert robot.last_picture == b"\xff\xd8fakejpeg"
    assert sim.alerts and sim.alerts[0][1]["alert_type"] == "soniq_report"
    assert len(sim.asked) == 1 and not sim.runs  # the backup workflow isn't needed


def test_keeps_going_without_acks_or_alerts(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, drop_ack_every=3, alert_fails=True)
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.95
    assert not sim.alerts  # alert failed, but the run still finished with a report
    assert rep.heard


# the ceiling lights that stopped the first real run: Cyberwave counts them as in the way at floor level
LIGHTS = [(x - 0.6, y - 0.125, x + 0.6, y + 0.125) for x in (-3, 0, 3) for y in (-1, 1)]


@pytest.mark.parametrize("sound,source", [("fire_alarm", (0.8, -2.88)), ("slow_leak", (2.0, 0.0))])
def test_gets_there_when_the_sim_refuses_some_drives(monkeypatch, sound, source):
    sim, robot, rep = run_once(monkeypatch, sound=sound, hidden=LIGHTS)
    assert np.linalg.norm(np.asarray(rep.end) - np.asarray(source)) < 0.95, (rep.end, rep.stopped_because)
    assert np.linalg.norm(np.asarray(robot.position()) - sim.pos) < 0.02  # it knows where it really is
    assert rep.level_end_db > rep.level_start_db + 8


def test_plan_keeps_the_sims_safety_gap(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, sound="fire_alarm")
    assert sim.refusals == 0  # with the scene file right, no drive is refused


@pytest.mark.parametrize("sound", ["fire_alarm", "burst_pipe", "slow_leak", "crying_baby"])
def test_looks_at_the_sound_and_does_not_circle_it(monkeypatch, sound):
    sim, robot, rep = run_once(monkeypatch, sound=sound)
    src = np.asarray(robot._home.source)
    pos, yaw = sim.frames[-1]
    gap = src - np.asarray(pos)
    off = np.degrees(np.arctan2(gap[1], gap[0]) - yaw)
    assert abs((off + 180) % 360 - 180) < 25, (sound, off)  # the camera sees about 62 degrees to each side
    assert 0.6 < np.linalg.norm(gap) < 1.8
    close = [t for t in rep.track if t["kind"] != "via" and np.hypot(t["x"] - src[0], t["y"] - src[1]) < 0.8]
    assert len(close) <= 4, (sound, len(close))


def test_waits_for_a_real_position_when_the_sim_just_started(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, empty_poses=3)
    assert np.linalg.norm(np.asarray(rep.start) - np.array([-2.0, 0.0])) < 0.05
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.95
    assert rep.label not in ("Chewing, mastication", "Unclear sound")


def test_says_it_is_not_sure_instead_of_naming_a_guess():
    from soniq.brain import Report

    r = Report(heard=[{"name": "Chewing, mastication", "score": 0.059}, {"name": "Liquid", "score": 0.049}])
    assert r.label == "Unclear sound" and "Chewing" not in r.headline


@pytest.mark.parametrize("start", [(1.36, 0.81), (0.8, -1.48)])  # where an earlier run ended
def test_shows_the_crib_from_its_long_side(monkeypatch, start):
    """From beside its short end the crib is a blank panel, so the picture is taken from the doorway side."""
    sim, robot, rep = run_once(monkeypatch, sound="crying_baby", start=start)
    at, yaw = sim.frames[-1]
    gap = np.array([0.55, 2.55]) - at
    assert abs((np.degrees(np.arctan2(gap[1], gap[0]) - yaw) + 180) % 360 - 180) < 25
    assert robot.plan.broad_side(at, (0.55, 2.55)) > 25


RED, BLUE = (200.0, 30.0, 30.0), (40.0, 90.0, 210.0)


def middle(picture, down=0):
    from soniq import aim
    img = aim.decode(picture)
    h, w = img.shape[:2]
    return img[h // 2 + down - 20:h // 2 + down + 20, w // 2 - 20:w // 2 + 20].mean((0, 1))


@pytest.mark.parametrize("sound,thing,up", [("fire_alarm", (0.8, -2.88, 1.2, RED), True), ("slow_leak", (2.05, 0.1, 0.02, BLUE), False)])
def test_turns_the_camera_to_what_stands_out(monkeypatch, sound, thing, up):
    """It is only told the sound's direction: the height comes from its own first look."""
    sim, robot, rep = run_once(monkeypatch, sound=sound, thing=thing)
    down = 0 if up else 36  # a spill is shown a little lower, so what it comes from fits in above it
    assert np.abs(middle(robot.last_picture, down) - np.array(thing[3])).max() < 45  # the thing is in the middle of the picture
    assert rep.camera_aim["view"] == (45 if up else 95)
    assert rep.camera_aim["stands_out"] and (rep.camera_aim["tilt"] > 0) == up
    assert sim.aim == (0.0, 0.0)  # and back to straight ahead afterwards


def test_wider_view_when_nothing_stands_out(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, thing=(2.05, 0.1, 0.1, (190.0, 170.0, 145.0)))
    assert rep.camera_aim["stands_out"] is False and rep.camera_aim["view"] > 60
    assert sim.aim == (0.0, 0.0)


@pytest.mark.parametrize("mount", ["stuck", "error"])
def test_picture_straight_ahead_when_the_camera_does_not_turn(monkeypatch, mount):
    sim, robot, rep = run_once(monkeypatch, thing=(2.05, 0.1, 0.02, BLUE), mount=mount)
    assert robot.last_picture == sim.camera()  # the same picture as before this existed
    assert rep.camera and rep.camera_aim is None


def test_the_picture_itself_shows_whether_the_camera_turned():
    from soniq import aim
    sim = FakeSim((0.0, 0.0), thing=(1.0, 0.2, 0.9, RED))
    before = aim.decode(sim.camera())
    sim.aim = (10.0, 50.0)
    after = aim.decode(sim.camera())
    assert aim.turned(before, after, (0.0, 0.0), (10.0, 50.0), 124.5)
    assert not aim.turned(before, before, (0.0, 0.0), (10.0, 50.0), 124.5)


def test_waits_for_a_sim_that_is_still_loading(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, loading=4)
    assert sim.loading_answers == 4
    assert not robot.plan.refused  # it asked again instead of steering around a spot that is fine
    assert np.linalg.norm(np.asarray(rep.end) - np.array([2.0, 0.0])) < 0.95


def test_gives_up_waiting_for_a_sim_that_never_loads(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, loading=10**6)
    assert sim.drives == 0 and rep.stopped_because  # it still ends with a report


@pytest.mark.parametrize("sound,name", [("fire_alarm", "smoke alarm"), ("crying_baby", "Baby cry")])
def test_the_camera_model_is_told_what_soniq_heard(monkeypatch, sound, name):
    says = "A small red box is on the wall. Nothing looks wrong or unsafe\u2014no smoke or fire."
    sim, robot, rep = run_once(monkeypatch, sound=sound, says=says)
    assert name in sim.asked[-1][1]
    assert rep.camera == "A small red box is on the wall."  # no false comfort next to an alarm


def test_the_camera_model_gets_the_picture_that_is_in_the_alert(monkeypatch):
    """Dec 24 2026: it was describing the workflow's own wide picture, so the words didn't fit the close-up."""
    sim, robot, rep = run_once(monkeypatch, sound="fire_alarm", thing=(0.8, -2.88, 1.2, RED))
    assert rep.camera_aim and [p for p, _ in sim.asked] == [robot.last_picture]
    assert "zoomed-in" in sim.asked[0][1]


def test_the_model_call_names_the_workspace_of_the_scene(monkeypatch):
    """Dec 24 2026: with no workspace named, Cyberwave refused it over a balance that wasn't this workspace's."""
    sim, robot, rep = run_once(monkeypatch)
    assert sim.charged == "workspace-of-earbot/envs/earbot-lab"
    assert sim.config.workspace_id is None  # only for that call


@pytest.mark.parametrize("model", ["error", "silent"])
@pytest.mark.parametrize("close_up", ["works", "not saved"])
def test_the_same_close_up_goes_through_the_workflow_when_the_model_fails(monkeypatch, model, close_up):
    sim, robot, rep = run_once(monkeypatch, sound="fire_alarm", thing=(0.8, -2.88, 1.2, RED), model=model, close_up=close_up)
    (slug, sent), = sim.runs  # the wider view isn't asked for
    assert slug == "earbot/workflows/soniq-close-up"
    assert base64.b64decode(sent["frames"][0]["image_base64"]) == robot.last_picture
    assert sent["picture"] == "data:image/jpeg;base64," + sent["frames"][0]["image_base64"]
    assert "zoomed-in" in sent["prompt"] and "smoke alarm" in sent["prompt"]
    assert rep.camera_aim and rep.camera == CLOSE_UP_SAYS


@pytest.mark.parametrize("close_up", ["inactive", "no picture"])
def test_no_words_when_nothing_described_this_picture(monkeypatch, close_up):
    sim, robot, rep = run_once(monkeypatch, sound="fire_alarm", thing=(0.8, -2.88, 1.2, RED), model="error", close_up=close_up,
                               look_workflow=None)
    assert rep.camera is None and robot.last_picture


@pytest.mark.parametrize("model", ["error", "silent"])
@pytest.mark.parametrize("close_up", ["inactive", "no picture"])
def test_backup_words_say_they_are_about_a_wider_view(monkeypatch, model, close_up):
    sim, robot, rep = run_once(monkeypatch, sound="fire_alarm", thing=(0.8, -2.88, 1.2, RED), model=model, close_up=close_up)
    slug, sent = sim.runs[-1]
    assert slug == "earbot/workflows/soniq-look" and "just below the middle" in sent["prompt"]
    assert sim.aim_when_asked == pytest.approx((rep.camera_aim["pan"], rep.camera_aim["tilt"]), abs=1)  # still aimed
    assert rep.camera.startswith("In the wider view, not this close-up: ") and "sink" in rep.camera
    assert sim.aim == (0.0, 0.0)


def test_backup_without_a_close_up_describes_the_same_view(monkeypatch):
    sim, robot, rep = run_once(monkeypatch, model="error", close_up="inactive")
    assert rep.camera_aim is None and rep.camera.startswith("A wet floor")


@pytest.mark.parametrize("planner", ["rules", "rl"])
def test_the_whole_crib_is_in_the_picture(monkeypatch, planner):
    monkeypatch.setenv("SONIQ_PLANNER", planner)
    sim, robot, rep = run_once(monkeypatch, sound="crying_baby", thing=(0.55, 2.55, 0.4, (225.0, 225.0, 220.0)))
    at, half = rep.camera_aim["at"], rep.camera_aim["view"] / 2
    (x, y), yaw = sim.frames[-1]
    x0, y0, x1, y1 = robot.plan.obstacles["crib"]
    for cx, cy, z in [(a, b, h) for a in (x0, x1) for b in (y0, y1) for h in (0.0, 0.85)]:
        ray = np.array([cx - x, cy - y, z - 0.25])
        c, s = np.cos(yaw), np.sin(yaw)
        ahead, left, up = __import__("soniq.aim", fromlist=["aim"])._axes(*at) @ np.array([c * ray[0] + s * ray[1], -s * ray[0] + c * ray[1], ray[2]])
        wide = np.tan(np.radians(half))
        assert ahead > 0 and abs(left / ahead) < wide and abs(up / ahead) < 0.75 * wide, (cx, cy, z)
