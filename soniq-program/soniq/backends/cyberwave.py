"""Soniq on Cyberwave: drives the rover twin, listens, looks through its camera and posts an alert.

Uses the Cyberwave Python SDK with your own API key (CYBERWAVE_API_KEY), so everything runs as you.

Hearing has two modes:
  live   the rover's own mic stream from the simulator (SDK audio hook). NOT yet confirmed to deliver audio
         in the cloud sim; Soniq stops with a clear message if no audio arrives.
  scene  loudness worked out from where the rover really is in the sim and where the sound is in the scene
         (the offline home model, SYNTHETIC). The drive, camera and alert are still real.
"""
from __future__ import annotations

import base64
import collections
import os
import threading
import time
from typing import Optional

import numpy as np

from .. import aim
from ..alert import WIDER, alert_for
from ..audio import SAMPLE_RATE
from ..scene import FloorPlan


# The camera sits on the rover's pan and tilt mount. In the sim the rover's head is part of the body and doesn't turn
# with it, so at some tilts the lens looks into the head. Clear ones, measured on the sim Dec 24 2026:
PAN, TILT = "pt_base_link_to_pt_link1", "pt_link1_to_pt_link2"
LENS_FOV = 124.5  # up and down, in degrees
LOOK_AROUND = -8.0  # sees from the floor in front of the rover to 54 degrees up, with nothing in the way
TILT_LOW = (-25.0, -8.0)
TILT_HIGH = 50.0
HIGH = 25.0  # anything seen higher than this is worth looking up for
PAN_MAX = 20.0

LOOK_MODEL = "openai/models/gpt-54-nano"  # Cyberwave's catalog name for GPT-5.4 Nano
CLOSE_UP_WORKFLOW = "earbot/workflows/soniq-close-up"
NO_PICTURE = " If there is no picture with this message, answer only: NO PICTURE."
ZOOMED = (" The picture is a zoomed-in part of the camera's view, with what Soniq turned to near the middle, "
          "so what is near the middle matters most.")
WIDEST = 115.0  # how wide a picture may get to fit a whole piece of furniture, in degrees

STOPS_SHORT_M = 0.11  # measured on the sim, Dec 23 2026: every drive ended 0.11 to 0.12 m before its goal


class CyberwaveRobot:
    def __init__(self, plan: FloorPlan, *, rover: str, mic: str, environment: str,
                 ears: str = "scene", scene_path: Optional[str] = None, sound: Optional[str] = None,
                 look_workflow: Optional[str] = None, mic_sensor: Optional[str] = None,
                 nav_timeout_s: float = 30.0, settle_s: float = 0.15, camera_wait_s: float = 5.0,
                 ready_wait_s: float = 45.0, look_model: Optional[str] = LOOK_MODEL,
                 close_up_workflow: Optional[str] = CLOSE_UP_WORKFLOW, log=print):
        from cyberwave import Cyberwave  # imported here so offline use needs no SDK

        self.plan, self.log, self.nav_timeout_s, self.settle_s = plan, log, nav_timeout_s, settle_s
        self.cw = Cyberwave(mode="simulation")  # the SDK defaults to the real robot; this doesn't start a sim
        self.environment = environment
        self.rover = self.cw.twin(twin_id=rover, environment_id=environment)
        self.mic_id, self.mic_sensor = mic, mic_sensor
        self.look_workflow = look_workflow
        # who describes the picture, in this order: the model and the close-up workflow get the very picture the person
        # gets, and the look workflow takes its own wider one
        self.look_model, self.close_up_workflow = look_model, close_up_workflow
        self.camera_wait_s = camera_wait_s
        self.ready_wait_s = ready_wait_s  # how long to keep asking while the sim is still loading
        self.camera_aim: Optional[dict] = None  # how the last picture was aimed
        self.ears_mode = ears
        self.array_ok = ears == "scene"  # the cloud sim streams one mono mic, so 16-mic direction needs scene hearing
        self.heading = 0.0
        self._pose_seen = False
        self._pos = tuple(plan.start)
        live = self._first_position()
        if live is None:
            raise RuntimeError("No live position from the rover. Start the simulation in Cyberwave, "
                               "Soniq goes by itself once it's running.")
        self.heading = self._read_heading() or 0.0
        self._pos = live  # start from wherever the rover is now, not where the scene file says
        if ears == "scene":
            from .offline import OfflineHome

            if not (scene_path and sound):
                raise ValueError("scene hearing needs the scene file and which test sound is playing")
            self._home = OfflineHome(scene_path, sound, quiet_clips=3)
        else:
            self._buf: collections.deque = collections.deque(maxlen=SAMPLE_RATE * 30)
            self._start_audio_hook()

    # -- hearing ------------------------------------------------------------------------------------------------
    def describe_source(self) -> str:
        if self.ears_mode == "scene":
            return ("scene hearing: loudness and 16-mic array signals computed from the rover's real sim position and the "
                    "sound's place in the scene (synthetic), test sound '" + self._home.sound + "' is " + self._home.kind)
        return "the rover's simulated mic, streamed live from the Cyberwave sim"

    def _start_audio_hook(self) -> None:
        from cyberwave.workers.runtime import WorkerRuntime

        mic_twin = self.cw.twin(twin_id=self.mic_id, environment_id=self.environment)

        @self.cw.on_audio(mic_twin.uuid, sensor=self.mic_sensor)
        def _audio(sample, ctx):  # noqa: ANN001
            a = np.asarray(sample, dtype=np.float32).reshape(-1)
            if a.size and np.max(np.abs(a)) > 1.5:  # int16 payloads
                a = a / 32768.0
            self._buf.extend(a.tolist())

        self._runtime = WorkerRuntime(self.cw)
        threading.Thread(target=self._runtime.run, daemon=True).start()

    def listen(self, seconds: float) -> np.ndarray:
        if self.ears_mode == "scene":
            self._home.pos = np.asarray(self._pos, float)
            return self._home.listen(seconds)
        need, deadline = int(seconds * SAMPLE_RATE), time.time() + seconds + 10.0
        self._buf.clear()
        while len(self._buf) < need:
            if time.time() > deadline:
                raise RuntimeError(
                    "No mic audio arrived from the sim. Live hearing isn't available in this setup yet; "
                    "run with SONIQ_EARS=scene to use scene hearing (synthetic) instead.")
            time.sleep(0.1)
        return np.array(list(self._buf)[-need:], dtype=np.float32)

    def listen_array(self, seconds: float) -> np.ndarray:
        """16-mic array at the rover's real sim position (scene hearing only, SYNTHETIC signals)."""
        if self.ears_mode != "scene":
            raise RuntimeError("16-mic direction finding needs scene hearing (SONIQ_EARS=scene)")
        self._home.pos = np.asarray(self._pos, float)
        self._home.heading = self.heading
        return self._home.listen_array(seconds)

    # -- moving -------------------------------------------------------------------------------------------------
    def position(self):
        return self._pos

    def go(self, target, face=None):
        """Drive to (x, y) and wait for the sim to say it got there. Never raises for a slow or missing
        acknowledgment: Soniq carries on from wherever the rover really is.

        `face` is a point to look at on arrival. Without a yaw the sim swings the rover back to 0 degrees when
        it stops, so a drive with nothing to face keeps the direction it drove in."""
        x, y = float(target[0]), float(target[1])
        before = np.asarray(self._pos, float)
        gap = np.array([x, y]) - before
        dist = float(np.linalg.norm(gap))
        if dist > 0.02:  # the sim calls it done about 12 cm early, so aim that much further when it's clear
            aim = np.array([x, y]) + gap / dist * STOPS_SHORT_M
            if self.plan.segment_free(before, aim, margin=-0.05) and self.plan.free(aim):
                x, y = float(aim[0]), float(aim[1])
            if not self.plan.stays_dry(before, (x, y)):  # the last word on every drive, whoever planned it
                x, y = float(target[0]), float(target[1])
                if not self.plan.stays_dry(before, (x, y)):
                    self.log(f"not driving to ({x:.2f}, {y:.2f}): water in the way")
                    return self._pos
        if face is not None:
            to = np.asarray(face, float) - np.asarray(target, float)[:2]
        else:
            to = gap
        yaw = float(np.arctan2(to[1], to[0])) if np.linalg.norm(to) > 0.02 else self.heading
        status = None
        try:
            resp = self._goto_when_ready([x, y, self.plan.z], yaw)
            action = resp.get("action_id") if isinstance(resp, dict) else getattr(resp, "action_id", None)
            if action:
                try:
                    done = self.rover.navigation.wait_for_completion(action, timeout=self.nav_timeout_s, raise_on_failure=False)
                    status = (done or {}).get("status") if isinstance(done, dict) else None
                except TimeoutError:
                    status = "no acknowledgment"
            else:  # no action id: Cyberwave refused the drive and says why in the answer
                status = "refused: " + _why(resp)
        except Exception as e:  # keep going from wherever the rover is
            status = f"error: {e}"
        if status not in (None, "completed"):
            self.log(f"drive to ({x:.2f}, {y:.2f}): {status}")
        live = self._read_position()
        if live is not None and status == "completed":
            live = self._settle(live)
        if live is not None:
            self._pos = live
        elif status == "completed":
            self._pos = (x, y)  # the sim confirmed it arrived; use the target
        facing = self._read_heading()
        self.heading = yaw if facing is None else facing
        return self._pos

    def _goto_when_ready(self, position, yaw):
        """Ask for a drive. A sim that has just started turns drives down until it has loaded: ask again for a while."""
        deadline, waiting = time.time() + self.ready_wait_s, False
        while True:
            try:
                resp, error = self.rover.navigation.goto(position=position, yaw=yaw), None
            except Exception as e:
                resp, error = None, e
            sent = (resp or {}).get("action_id") if isinstance(resp, dict) else getattr(resp, "action_id", None)
            if sent or not _still_loading(str(error) if error else _why(resp)) or time.time() >= deadline:
                if error:
                    raise error
                return resp
            if not waiting:
                self.log("the simulation is still loading: waiting to drive")
                waiting = True
            time.sleep(min(2.0, self.ready_wait_s / 10))

    def turn_to(self, point) -> float:
        """Turn on the spot to face `point`. Returns how far off it still is, in degrees."""
        here = np.asarray(self._pos, float)
        to = np.asarray(point, float) - here
        want = float(np.arctan2(to[1], to[0]))

        def off() -> float:
            return abs(float(np.degrees((want - self.heading + np.pi) % (2 * np.pi) - np.pi)))

        for _ in range(2):
            if off() < 10:
                break
            self.go(tuple(here), face=point)
            tries = 0
            while off() >= 10 and tries < 100:  # up to about 15 s: it turns slowly once it has stopped driving
                time.sleep(self.settle_s)
                tries += 1
                now = self._read_heading()
                self.heading = self.heading if now is None else now
        if self.settle_s:
            time.sleep(0.8)  # let the camera stream catch up with where it faces now
        return off()

    def _settle(self, live, tries: int = 10):
        """The sim can say "completed" a moment before the last pose arrives: wait until it stops changing."""
        last = self._read_heading()
        for _ in range(tries):
            time.sleep(self.settle_s)
            now, turned = self._read_position(), self._read_heading()
            still = turned is None or last is None or abs((turned - last + np.pi) % (2 * np.pi) - np.pi) < 0.02
            last = turned
            if not still:
                live = now or live
                continue
            if now is None or np.linalg.norm(np.asarray(now) - np.asarray(live)) < 0.01:
                return now or live
            live = now
        return live

    def _read_heading(self):
        """Which way the rover really faces in the sim (radians), or None before it has said."""
        try:
            q = self.rover.pose.get(timeout=0.5).orientation_dict()
            if q and q.get("w") is not None:
                w, qx, qy, qz = (float(q.get(k) or 0.0) for k in ("w", "x", "y", "z"))
                return float(np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        except Exception:
            pass
        return None

    def _first_position(self, wait_s: float = 25.0):
        """Where the rover is when a run starts. Just after the sim comes up, the pose stream can still hold an
        empty (0, 0) pose, so wait for a real one that two readings in a row agree on."""
        deadline, last = time.time() + wait_s, None
        while time.time() < deadline:
            now = self._read_position(timeout=2.0)
            if now is not None and last is not None and np.linalg.norm(np.asarray(now) - np.asarray(last)) < 0.02:
                return now
            last = now
            time.sleep(self.settle_s)
        return None

    def _read_position(self, timeout: float = 2.0):
        """The rover's live position from the sim (pose stream). The twin's saved pose is the editor's
        start pose, so it is not used here."""
        try:
            t = self.rover.pose.get(timeout=timeout).translation_dict()
            if t and t.get("x") is not None and t.get("y") is not None:
                if abs(float(t["x"])) < 1e-3 and abs(float(t["y"])) < 1e-3:
                    return None  # an empty pose: the sim hasn't sent the real one yet
                if not self._pose_seen:
                    self.log("reading the rover's live position from the sim")
                    self._pose_seen = True
                return (float(t["x"]), float(t["y"]))
        except Exception:
            pass
        return None

    # -- looking and reporting ------------------------------------------------------------------------------------
    def _grab(self) -> Optional[bytes]:
        try:
            return self.rover.get_frame("bytes", source="cloud")
        except Exception as e:  # camera not streaming
            self.log(f"camera: no frame ({e})")
            return None

    def _turn_camera(self, pan: float, tilt: float) -> None:
        """Ask the camera mount to turn (degrees, left and up). This is what the SDK's joints.set sends."""
        want = {PAN: float(np.radians(pan)), TILT: float(-np.radians(tilt))}  # this joint counts down as positive
        mqtt = self.cw.mqtt
        if not mqtt.connected:
            mqtt.connect()
        topic = f"{getattr(mqtt, 'topic_prefix', '') or ''}cyberwave/joint/{self.rover.uuid}/update"
        mqtt.publish(topic, {"source_type": "sim_tele", **want}, qos=1)

    def _look_that_way(self, before, was, now):
        """Turn the camera and return the new picture, once the picture itself shows that it turned. Else None."""
        deadline = time.time() + self.camera_wait_s
        while True:
            self._turn_camera(*now)
            time.sleep(6 * self.settle_s)
            picture = self._grab()
            if picture is not None:
                after = aim.decode(picture)
                if max(abs(now[0] - was[0]), abs(now[1] - was[1])) < 4 or aim.turned(before, after, was, now, LENS_FOV):
                    return after
            if time.time() > deadline:
                return None

    def _aimed_picture(self, level: bytes, toward, height: float) -> Optional[bytes]:
        """Look around once with the wide lens, find what stands out in the sound's direction, turn the camera to it
        and return a close-up. None if the camera didn't turn."""
        to = np.asarray(toward, float) - np.asarray(self._pos, float)
        side = float(np.degrees((np.arctan2(to[1], to[0]) - self.heading + np.pi) % (2 * np.pi) - np.pi))
        if abs(side) > 45:
            return None  # the rover couldn't turn to it
        around = (0.0, LOOK_AROUND)
        seen = self._look_that_way(aim.decode(level), (0.0, 0.0), around)
        if seen is None:
            return None
        spot = aim.find(seen, pan=around[0], tilt=around[1], fov=LENS_FOV, azimuth=side, height=height)
        if not spot.stands_out:
            self._fit_furniture(spot, toward, side)
        there = (float(np.clip(spot.azimuth, -PAN_MAX, PAN_MAX)),
                 TILT_HIGH if spot.elevation > HIGH else float(np.clip(spot.elevation, *TILT_LOW)))
        close = self._look_that_way(seen, around, there)
        if close is not None and spot.stands_out:  # find it again in the new picture, unless the head is in the way
            again = aim.find(close, pan=there[0], tilt=there[1], fov=LENS_FOV, azimuth=spot.azimuth,
                             height=spot.elevation, spread=5.0, side=5.0)
            close, spot = (close, again) if again.stands_out else (None, spot)
        if close is None:  # that view didn't work out: use the first one
            self._turn_camera(*around)
            close, there = seen, around
        shown = aim.framed(spot)
        self.camera_aim = {"pan": round(there[0]), "tilt": round(there[1]), "stands_out": spot.stands_out,
                           "at": [round(spot.azimuth), round(spot.elevation)], "view": round(shown.view)}
        self.log(f"camera turned to {there[0]:+.0f} left, {there[1]:+.0f} up: "
                 + ("something stands out there" if spot.stands_out else "nothing stands out, showing a wider view"))
        return aim.close_up(close, shown, pan=there[0], tilt=there[1], fov=LENS_FOV)

    def _fit_furniture(self, spot, toward, side: float) -> None:
        """Nothing stands out, but the floor plan says the sound is at a piece of furniture: get all of that in."""
        ends = self.plan.span(self._pos, toward)
        if ends is None:
            return
        right, left = np.degrees(ends)
        if left - right < 100:  # any wider and a flat picture stretches it out of shape
            spot.azimuth = side + float(left + right) / 2
            spot.elevation = 10.0  # from up close, furniture reaches higher than it does deep
            spot.view = float(np.clip(left - right + 25, 106.0, WIDEST))

    def look(self, prompt: str, toward=None, height: float = 0.0):
        """Take the picture and ask what is there. `toward` is the point the sound comes from; `height` is roughly how
        high to expect it, in degrees, from the kind of sound. If the camera can't be turned, the picture is the one
        straight ahead."""
        picture, self.camera_aim = self._grab(), None
        turned = False
        try:
            if toward is not None and picture is not None:
                try:
                    turned = True
                    aimed = self._aimed_picture(picture, toward, height)
                    if aimed is None:
                        self.log("the camera didn't turn: using the picture straight ahead")
                except Exception as e:  # a picture straight ahead beats no picture
                    aimed = None
                    self.log(f"camera aim failed ({e}): using the picture straight ahead")
                if aimed is None:
                    self.camera_aim = None
                    self._camera_forward()
                    turned = False
                else:
                    picture = aimed
            self.last_picture = picture
            return picture, self._describe(prompt, picture)  # the backup takes its own picture, so stay aimed until it's done
        finally:
            if turned:
                self._camera_forward()

    def _where_to_look(self) -> str:
        """The rover's head keeps the camera from pointing straight at everything, so say where the spot ended up."""
        a = self.camera_aim
        if not a or not a["stands_out"]:
            return ""
        side, up = a["at"][0] - a["pan"], a["at"][1] - a["tilt"]
        words = [w for w, yes in (("below", up < -8), ("above", up > 8), ("left of", side > 8), ("right of", side < -8)) if yes]
        return f" Look closest at what is {'just ' + ' and '.join(words) if words else 'in'} the middle of the picture."

    def _camera_forward(self) -> None:
        try:
            self._turn_camera(0.0, 0.0)
        except Exception as e:
            self.log(f"camera: couldn't turn it back ({e})")

    def _describe(self, prompt: str, picture) -> Optional[str]:
        """What the camera model says about `picture`, the one that goes in the alert."""
        if picture is None:
            if self.look_model or self.close_up_workflow or self.look_workflow:
                self.log("camera description skipped: no camera frame (is the sim running?)")
            return None
        ask = prompt + (ZOOMED if self.camera_aim else "")
        said = self._ask_model(ask, picture)
        if said is None and self.close_up_workflow:
            self.log("camera description: sending the picture through the close-up workflow instead")
            b64 = base64.b64encode(picture).decode("ascii")
            said = self._ask_workflow(self.close_up_workflow, {"prompt": ask + NO_PICTURE, "frames": [{"image_base64": b64}],
                                                               "picture": "data:image/jpeg;base64," + b64})
            if said and "NO PICTURE" in said.upper():
                self.log("camera description: the picture didn't reach the model")
                said = None
        if said is None and self.look_workflow:
            self.log("camera description: asking the Soniq look workflow for its own wider view instead")
            said = self._ask_workflow(self.look_workflow, {"prompt": prompt + self._where_to_look()})
            if said and self.camera_aim:  # it saw the whole view, so don't pass that off as the close-up
                said = WIDER + said
        return said

    def _ask_model(self, prompt: str, picture: bytes) -> Optional[str]:
        """Send the model this exact picture."""
        if not self.look_model:
            return None
        config = getattr(self.cw, "config", None)
        workspace = getattr(config, "workspace_id", None)
        try:
            if config is not None and not workspace:
                # A shared model isn't in anyone's workspace, so say whose this is: the one that holds the scene. Without
                # it, Cyberwave refused the call on Dec 24 2026 over a balance that wasn't this workspace's.
                config.workspace_id = getattr(self.cw.environments.get(self.environment), "workspace_uuid", None)
            answer = self.cw.models.playground(self.look_model).run(image=picture, prompt=prompt, structured_task="free")
            out = getattr(answer, "output", None)
            said = out.strip() if isinstance(out, str) else _first_text(out)
            if said:
                return said
            self.log(f"camera description: no text from the model ({getattr(answer, 'status', 'no status')})")
        except Exception as e:
            self.log(f"camera description: couldn't ask the model ({e})")
        finally:
            if config is not None:
                config.workspace_id = workspace
        return None

    def _ask_workflow(self, workflow: str, params: dict) -> Optional[str]:
        """Run a Cyberwave workflow that asks the camera model, and return its words."""
        said = None
        try:
            run = self.cw.workflows.get(workflow).trigger(params=params)
            t0 = time.time()
            while not run.is_terminal and time.time() - t0 < 60:
                time.sleep(2); run = run.refresh()
            # The run's own result stays empty: the text is in the output of the steps. It counts even when a later step,
            # like saving the picture, went wrong.
            said = self._said_in_steps(run)
            if said is None:
                self.log(f"camera description: workflow ended {run.status} {run.error or ''}".strip())
        except Exception as e:
            self.log(f"camera description failed: {e}")
        return said

    def _said_in_steps(self, run) -> Optional[str]:
        """The camera model's answer, from the output of the workflow's steps (last step first)."""
        full = self.cw.api.src_app_api_workflows_get_workflow_execution(run.workflow_id, run.uuid)
        for step in reversed(sorted(full.node_executions or [], key=lambda n: str(n.started_at))):
            text = _find_answer(step.output_data) if step.status in ("success", "completed") else None
            if text:
                return text
        return None

    def report(self, report, picture) -> None:
        try:
            self._post_alert(report)
        except Exception as e:  # the phone and the run file still have the report
            self.log(f"Cyberwave alert not posted: {e}")

    def _post_alert(self, report) -> None:
        todo = alert_for(report.to_dict(), self.plan)["todo"]
        self.rover.alerts.create(
            report.headline,
            description="\n".join(filter(None, [f"What to do: {todo}" if todo else "", report.text()])),
            alert_type="soniq_report",
            severity="warning" if report.heard else "info",
            source_type="simulation",
            metadata={"soniq": report.to_dict()},
            force=True,
        )


def _why(resp) -> str:
    """The reason in Cyberwave's answer to a refused drive, in one line."""
    if isinstance(resp, dict):
        for k in ("reason", "message", "detail", "error", "errors", "missing_requirements"):
            v = resp.get(k)
            if v:
                return _why(v)
        return str(resp)[:300]
    if isinstance(resp, list):
        return _why(resp[0]) if resp else "no reason given"
    return str(resp)[:300]


def _still_loading(why: str) -> bool:
    why = why.lower()
    return "simulat" in why and ("not ready" in why or "loading" in why)


def _find_answer(obj) -> Optional[str]:
    """A "result" text anywhere inside a step's output (never the prompt it was asked with)."""
    if isinstance(obj, dict):
        r = obj.get("result")
        if isinstance(r, str) and len(r.split()) > 3 and not r.startswith("Waiting for"):
            return r.strip()
        obj = list(obj.values())
    if isinstance(obj, list):
        for v in obj:
            t = _find_answer(v)
            if t:
                return t
    return None


def _first_text(obj) -> Optional[str]:
    if isinstance(obj, str) and len(obj.split()) > 3:
        return obj.strip()
    if isinstance(obj, dict):
        for k in ("result", "text", "description", "output"):
            if k in obj:
                t = _first_text(obj[k])
                if t:
                    return t
        for v in obj.values():
            t = _first_text(v)
            if t:
                return t
    if isinstance(obj, list):
        for v in obj:
            t = _first_text(v)
            if t:
                return t
    return None
