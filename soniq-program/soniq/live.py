"""Live state for the phone app: one Soniq run at a time, watched step by step.

`Hub` holds what the phone shows (phase, loudness, moves, the latest report, the camera picture) and runs
Soniq in a background thread when the phone asks it to listen.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import os
import random
import threading
import time
from collections import deque
from typing import Optional

import numpy as np

from .alert import alert_for, plain_name
from .audio import level_db
from .brain import UNSURE, Report

LABELS = {"slow_leak": "Slow leak", "burst_pipe": "Burst pipe", "fire_alarm": "Fire alarm", "crying_baby": "Crying baby"}


class Stopped(Exception):
    """The phone asked Soniq to stop."""


class Watched:
    """Wraps a robot so every move and every clip it hears shows up on the phone."""

    def __init__(self, robot, hub: "Hub", pace: float = 0.0):
        self.robot, self.hub, self.pace = robot, hub, pace
        self.picture: Optional[bytes] = None

    def _check(self):
        if self.hub.stop_flag.is_set():
            raise Stopped()

    def describe_source(self) -> str:
        return self.robot.describe_source()

    def position(self):
        return self.robot.position()

    def go(self, target):
        self._check()
        before = np.asarray(self.robot.position(), float)
        if self.pace:
            time.sleep(min(0.6, float(np.linalg.norm(np.asarray(target, float) - before)) / 0.8) * self.pace)
        pos = self.robot.go(target)
        self.hub.moved(before, pos)
        return pos

    def listen(self, seconds: float):
        self._check()
        if self.pace:
            time.sleep(0.3 * self.pace)
        clip = self.robot.listen(seconds)
        self.hub.heard_level(level_db(clip))
        return clip

    def __getattr__(self, name):
        # pass the 16-mic array through only when the robot has one (Brain checks with hasattr)
        if name == "listen_array" and hasattr(self.robot, "listen_array") and getattr(self.robot, "array_ok", True):
            def listen_array(seconds: float):
                self._check()
                if self.pace:
                    time.sleep(0.45 * self.pace)
                x = self.robot.listen_array(seconds)
                self.hub.heard_level(level_db(x))
                return x
            return listen_array
        if name == "turn_to" and hasattr(self.robot, "turn_to"):
            def turn_to(point):
                self._check()
                return self.robot.turn_to(point)
            return turn_to
        if name in ("heading", "array_ok", "camera_aim"):
            return getattr(self.robot, name)
        raise AttributeError(name)

    def look(self, prompt: str, toward=None, height: float = 0.0):
        self._check()
        picture, said = self.robot.look(prompt, toward=toward, height=height)
        self.picture = picture
        if picture:
            self.hub.set_frame(picture)
        return picture, said

    def report(self, report, picture) -> None:
        self.robot.report(report, picture)


class Hub:
    def __init__(self, *, mode: str, runs_dir: str, scene_path: str, make_robot, plan, save, sounds: dict,
                 needs_sound: bool, place: str, pace: float = 0.0):
        self.mode, self.runs_dir, self.scene_path = mode, runs_dir, scene_path
        self.make_robot, self.plan, self.save = make_robot, plan, save
        self.sounds, self.needs_sound, self.place, self.pace = sounds, needs_sound, place, pace
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.frame: Optional[bytes] = None
        self.frame_at: Optional[float] = None
        self.last_client = 0.0
        self.seq = 0
        self.s = self._fresh("idle")
        # starting by itself (Cyberwave only): `watch` says if the sim runs and which speaker is on
        self.watch = None
        self.sim, self.playing = "off", None
        self.handled: Optional[tuple] = None  # the (simulation, sound) it already went for
        self.tries = 0
        self.switching = threading.Lock()
        self.on_found = None  # set when phone alerts are on (push.py): called once a run with a sound is saved

    # -- state --------------------------------------------------------------------------------------------------
    def _fresh(self, phase: str) -> dict:
        return {"phase": phase, "sound": None, "started_at": None, "ended_at": None, "message": "",
                "background_db": None, "first_db": None, "level_db": None, "best_db": None,
                "levels": [], "moves": 0, "metres": 0.0, "heard_first": [], "heard": [],
                "report": None, "run_id": None, "error": None, "audio_source": "",
                "bearing": None, "confidence": None, "heading": None, "power": None, "now_heard": [], "steps": [], "estimate": None}

    def _bump(self, **kw):
        with self.lock:
            self.s.update(kw)
            self.seq += 1

    def log(self, msg: str) -> None:
        print(f"  {msg}", flush=True)
        self._bump(message=msg)

    def phase(self, name: str, **info) -> None:
        kw = {"phase": "saving" if name == "found" else name}  # "found" is set once the run is saved
        if "background_db" in info:
            kw["background_db"] = info["background_db"]
        if "heard_first" in info:
            kw["heard_first"] = info["heard_first"]
            kw["first_db"] = info.get("level_db")
        if "heard" in info:
            kw["heard"] = info["heard"]
        if "report" in info:
            kw["report"] = self.with_alert(info["report"])
        if "estimate" in info:
            kw["estimate"] = info["estimate"]
        st = info.get("step")
        if st:
            with self.lock:
                steps = (self.s["steps"] + [{k: st[k] for k in ("n", "x", "y", "db", "bearing", "confidence", "heading", "top")}])[-40:]
            kw.update(bearing=st["bearing"], confidence=st["confidence"], heading=st["heading"], power=st["power"],
                      now_heard=st["top"], steps=steps)
        self._bump(**kw)

    def heard_level(self, db: float) -> None:
        db = round(float(db), 1)
        with self.lock:
            lv = deque(self.s["levels"], maxlen=60)
            lv.append(db)
            self.s["levels"] = list(lv)
            self.s["level_db"] = db
            if self.s["phase"] in ("heard", "following", "naming") and (self.s["best_db"] is None or db > self.s["best_db"]):
                self.s["best_db"] = db
            self.seq += 1

    def moved(self, before, after) -> None:
        d = float(np.linalg.norm(np.asarray(after, float) - np.asarray(before, float)))
        with self.lock:
            if d > 1e-3:
                self.s["moves"] += 1
                self.s["metres"] = round(self.s["metres"] + d, 2)
            self.seq += 1

    def set_frame(self, jpg: bytes) -> None:
        with self.lock:
            self.frame, self.frame_at = jpg, time.time()
            self.seq += 1

    def with_alert(self, rep: dict) -> dict:
        """The report with what the alert says first (alert.py). Worked out here, so older reports get it too."""
        return {**rep, "alert": alert_for(rep, self.plan)}

    @staticmethod
    def sounds_like(s: dict) -> str:
        """What it sounds like so far, in plain words, while Soniq is still on its way. "" while it can't tell."""
        label = Report(heard=s["heard"] or s["now_heard"] or s["heard_first"]).label
        return "" if label in ("", UNSURE) else plain_name(label)

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def snapshot(self) -> dict:
        self.last_client = time.time()
        with self.lock:
            s = dict(self.s)
            s["seq"] = self.seq
            s["frame_at"] = self.frame_at
        s["sounds_like"] = self.sounds_like(s)
        s.update({"mode": self.mode, "place": self.place, "needs_sound": self.needs_sound,
                  "sounds": [{"key": k, "label": LABELS.get(k, k), "kind": v.get("kind", "")}
                             for k, v in self.sounds.items()],
                  "busy": self.busy(), "history": self.history(12),
                  "auto": self.watch is not None, "sim": self.sim, "playing": self.playing})
        return s

    # -- runs ---------------------------------------------------------------------------------------------------
    def start(self, sound: Optional[str]) -> tuple[bool, str]:
        if self.busy():
            return False, "Soniq is already on a run."
        if self.needs_sound and sound not in self.sounds:
            return False, "Pick which test sound is playing."
        self.stop_flag.clear()
        with self.lock:
            self.s = self._fresh("starting")
            self.s["sound"] = sound
            self.s["started_at"] = time.time()
            self.seq += 1
        self.thread = threading.Thread(target=self._run, args=(sound,), daemon=True)
        self.thread.start()
        return True, "started"

    def stop(self) -> None:
        self.stop_flag.set()

    def tick(self) -> None:
        """Start by itself: once for each new sound in a running simulation, while the app is open somewhere.
        Called every couple of seconds."""
        if self.watch is None or self.switching.locked() or time.time() - self.last_client > 20:
            return
        sim, self.sim = self.watch.sim()
        on = self.watch.playing()
        # with several speakers on, a newly switched one is the news; otherwise keep the one it knows
        new = [k for k in on if k != self.playing]
        self.playing = self.playing if self.playing in on and not (len(on) > 1 and self.handled is None) else (new or [None])[0]
        if self.sim != "running" or self.playing is None:
            self.handled = None  # it went quiet: the next sound is news, even the same one again
            return
        key = (sim, self.playing)
        if self.busy():
            if self.s["phase"] != "homing":
                if self.s["sound"] == self.playing:
                    self.handled = key  # already on its way
                else:
                    self.stop()  # another sound started: go for that one instead
            return
        if key == self.handled:
            if self.s["phase"] != "error" or self.tries >= 3:
                return
            self.tries += 1  # the sim had only just come up: try again
        else:
            self.handled, self.tries = key, 1
        self.start(self.playing)

    def watch_sim(self, watch, every_s: float = 2.0) -> None:
        self.watch = watch

        def loop():
            told = None
            while True:
                try:
                    self.tick()
                    told = None
                except Exception as e:
                    if str(e) != told:  # say it once
                        told = str(e)
                        print(f"  can't check the sim: {e}", flush=True)
                time.sleep(every_s)
        threading.Thread(target=loop, daemon=True).start()

    def pick(self, sound: Optional[str]) -> tuple[bool, str]:
        """A sound was picked in the app: switch its speaker on (Cyberwave) and go."""
        if sound not in self.sounds:
            return False, "Pick one of the sounds."

        def run():
            with self.switching:
                self.stop()
                if self.thread is not None:
                    self.thread.join(45)
                if self.watch is not None:
                    self._bump(**self._fresh("idle"))
                    try:
                        self.watch.play(sound)
                    except Exception as e:
                        self.log(f"couldn't switch the speaker: {e}")
                    sim, self.sim = self.watch.sim()
                    self.playing = sound
                    if self.sim != "running":
                        self.handled = None  # goes by itself once the sim runs
                        return
                    self.handled, self.tries = (sim, sound), 1
                self.start(sound)
        threading.Thread(target=run, daemon=True).start()
        return True, "going"

    def reset(self) -> tuple[bool, str]:
        """Stop, clear the screen and drive back to the start. Then wait for the next sound."""
        def run():
            with self.switching:
                self.stop()
                if self.thread is not None:
                    self.thread.join(45)
                self.stop_flag.clear()
                self._bump(**self._fresh("idle"))
                if self.watch is not None:
                    sim, self.sim = self.watch.sim()
                    self.handled = (sim, self.playing) if self.sim == "running" else None
                    if self.sim != "running":
                        return
                self.go_home()
        threading.Thread(target=run, daemon=True).start()
        return True, "resetting"

    def go_home(self) -> tuple[bool, str]:
        """Drive the rover back to its start spot for another take (sim only)."""
        if self.mode != "cyberwave":
            return False, "Each offline run already starts at the dock."
        if self.busy():
            return False, "Soniq is on a run."
        self.stop_flag.clear()
        with self.lock:
            self.s = self._fresh("homing")
            self.seq += 1

        def run():
            try:
                robot = self.make_robot(next(iter(self.sounds)))
                here = robot.position()
                path = self.plan.plan(tuple(here), tuple(self.plan.start)) or []
                for p in path + [tuple(self.plan.start)]:
                    if self.stop_flag.is_set():
                        raise Stopped()
                    robot.go(p)
                gap = float(np.linalg.norm(np.asarray(robot.position(), float) - np.asarray(self.plan.start, float)))
                if gap > 0.3:
                    raise RuntimeError(f"it stopped {gap:.1f} m from the start. Restart the simulation to put it back.")
                self._bump(phase="idle", message="Back at the start.")
            except Stopped:
                self._bump(phase="stopped", message="Stopped from the phone.")
            except Exception as e:
                self._bump(phase="error", error=f"Couldn't drive back: {e}")

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return True, "driving back"

    def _run(self, sound: Optional[str]) -> None:
        from .brain import Brain

        try:
            robot = self.make_robot(sound)
            w = Watched(robot, self, pace=self.pace)
            self._bump(audio_source=robot.describe_source())
            rep = Brain(w, self.plan, log=self.log, phase=self.phase).run()
            base = self.save(rep, robot, sound or "live", w.picture)
            found = self.with_alert(rep.to_dict())
            self._bump(run_id=os.path.basename(base), ended_at=time.time(),
                       phase="found" if rep.heard else "quiet", report=found)
            if rep.heard and self.on_found:
                try:  # sends in the background; the run is already saved and on screen
                    self.on_found(found, os.path.basename(base), picture=bool(w.picture), practice=self.mode == "offline")
                except Exception as e:
                    print(f"  phone alert not sent: {e}", flush=True)
        except Stopped:
            self._bump(phase="stopped", ended_at=time.time(), message="Stopped from the phone.")
        except Exception as e:  # shown on the phone as it is
            self._bump(phase="error", ended_at=time.time(), error=str(e) or e.__class__.__name__)
            print(f"  run failed: {e}", flush=True)

    def history(self, limit: int = 30) -> list[dict]:
        out = []
        for p in sorted(glob.glob(os.path.join(self.runs_dir, "*.json")), reverse=True)[:limit]:
            base = p[:-5]
            name = os.path.basename(base)
            try:
                with open(p) as f:
                    r = json.load(f)
                when = dt.datetime.strptime(name[:15], "%Y%m%d-%H%M%S").isoformat()
            except Exception:
                continue
            gain = (r.get("level_end_db") or 0) - (r.get("level_start_db") or 0)
            out.append({"id": name, "when": when, "when_ms": int(os.path.getmtime(p) * 1000), "sound": name[16:], "headline": r.get("headline", ""),
                        "label": r.get("label", ""), "alert": alert_for(r, self.plan) if r.get("label") else None, "heard": r.get("heard", [])[:3], "camera": r.get("camera"),
                        "gain_db": round(gain, 1), "metres": r.get("metres", 0), "moves": r.get("moves", 0),
                        "seconds": r.get("seconds", 0), "stopped_because": r.get("stopped_because", ""),
                        "synthetic": "synthetic" in (r.get("audio_source") or ""),
                        "audio_source": r.get("audio_source", ""),
                        "picture": os.path.exists(base + ".jpg"), "drawing": os.path.exists(base + ".svg")})
        return out


def random_seed() -> int:
    return random.randrange(1_000_000)
