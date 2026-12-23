"""Soniq on Cyberwave: drives the rover twin, listens, looks through its camera and posts an alert.

Uses the Cyberwave Python SDK with your own API key (CYBERWAVE_API_KEY), so everything runs as you.

Hearing has two modes:
  live   the rover's own mic stream from the simulator (SDK audio hook). NOT yet confirmed to deliver audio
         in the cloud sim; Soniq stops with a clear message if no audio arrives.
  scene  loudness worked out from where the rover really is in the sim and where the sound is in the scene
         (the offline home model, SYNTHETIC). The drive, camera and alert are still real.
"""
from __future__ import annotations

import collections
import os
import threading
import time
from typing import Optional

import numpy as np

from ..audio import SAMPLE_RATE
from ..scene import FloorPlan


STOPS_SHORT_M = 0.11  # measured on the sim, Dec 23 2026: every drive ended 0.11 to 0.12 m before its goal


class CyberwaveRobot:
    def __init__(self, plan: FloorPlan, *, rover: str, mic: str, environment: str,
                 ears: str = "scene", scene_path: Optional[str] = None, sound: Optional[str] = None,
                 look_workflow: Optional[str] = None, mic_sensor: Optional[str] = None,
                 nav_timeout_s: float = 30.0, settle_s: float = 0.15, log=print):
        from cyberwave import Cyberwave  # imported here so offline use needs no SDK

        self.plan, self.log, self.nav_timeout_s, self.settle_s = plan, log, nav_timeout_s, settle_s
        self.cw = Cyberwave(mode="simulation")  # the SDK defaults to the real robot; this doesn't start a sim
        self.environment = environment
        self.rover = self.cw.twin(twin_id=rover, environment_id=environment)
        self.mic_id, self.mic_sensor = mic, mic_sensor
        self.look_workflow = look_workflow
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
        if face is not None:
            to = np.asarray(face, float) - np.asarray(target, float)[:2]
        else:
            to = gap
        yaw = float(np.arctan2(to[1], to[0])) if np.linalg.norm(to) > 0.02 else self.heading
        status = None
        try:
            resp = self.rover.navigation.goto(position=[x, y, self.plan.z], yaw=yaw)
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
    def look(self, prompt: str):
        picture = None
        try:
            picture = self.rover.get_frame("bytes", source="cloud")
        except Exception as e:  # camera not streaming
            self.log(f"camera: no frame ({e})")
        self.last_picture = picture
        said = None
        if self.look_workflow and picture is None:
            self.log("camera description skipped: no camera frame (is the sim running?)")
        elif self.look_workflow:
            try:
                wf = self.cw.workflows.get(self.look_workflow)
                run = wf.trigger(params={"prompt": prompt})
                t0 = time.time()
                while not run.is_terminal and time.time() - t0 < 60:
                    time.sleep(2); run = run.refresh()
                if run.status in ("success", "completed"):
                    # the run's own result stays empty: the text is in the output of the steps
                    said = _first_text(run.result) or self._said_in_steps(run)
                if said is None:
                    self.log(f"camera description: workflow ended {run.status} {run.error or ''}".strip())
            except Exception as e:
                self.log(f"camera description failed: {e}")
        return picture, said

    def _said_in_steps(self, run) -> Optional[str]:
        """The camera model's answer, from the output of the workflow's steps (last step first)."""
        full = self.cw.api.src_app_api_workflows_get_workflow_execution(run.workflow_id, run.uuid)
        for step in reversed(sorted(full.node_executions or [], key=lambda n: str(n.started_at))):
            text = _find_answer(step.output_data)
            if text:
                return text
        return None

    def report(self, report, picture) -> None:
        try:
            self._post_alert(report)
        except Exception as e:  # the phone and the run file still have the report
            self.log(f"Cyberwave alert not posted: {e}")

    def _post_alert(self, report) -> None:
        self.rover.alerts.create(
            report.headline,
            description=report.text(),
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
