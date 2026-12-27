"""Soniq's loop: hear something, follow it, name it, look, report.

The robot side is a small interface (`Robot`) so the same loop drives the Cyberwave sim or the offline home model.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Protocol

import numpy as np

from .audio import Detector, level_db
from .classify import WATER, Label, SoundNamer
from .scene import FloorPlan
from .search import WATERSIDE_M, BearingSearch, LoudnessSearch, SearchResult


class Robot(Protocol):
    def position(self) -> tuple[float, float]: ...
    def go(self, target: tuple[float, float]) -> tuple[float, float]: ...
    def listen(self, seconds: float) -> np.ndarray: ...
    def look(self, prompt: str, toward=None, height: float = 0.0) -> tuple[Optional[bytes], Optional[str]]: ...
    def report(self, report: "Report", picture: Optional[bytes]) -> None: ...
    def describe_source(self) -> str: ...


def look_prompt(rep: "Report") -> str:
    """What the camera model is asked. It is told what Soniq heard, as a hint and never as something it can see."""
    if rep.heard and rep.label != UNSURE:
        names = [rep.label] + [h["name"] for h in rep.heard if h["name"] != rep.label and h["score"] >= SURE]
        sure = max(h["score"] for h in rep.heard if h["name"] == rep.label)
        heard = (f"A sound recognizer that can't see thinks it is: {'; or '.join(names[:3])}. It is "
                 + ("fairly sure. " if sure >= 0.5 else "not very sure, so it may be something else. "))
    else:
        heard = "It couldn't tell what kind of sound it is. "
    return (
        "You are the camera on a small home robot that helps people who can't hear. It heard a sound, drove to where it "
        "was loudest and pointed you toward it. " + heard +
        "Answer in one or two short sentences for that person. "
        "Say what in the picture could be making the sound and where in the picture it is. "
        "If nothing you can see could be making it, say exactly: I can't see what's making the sound. "
        "Then say what is near the middle of the picture. "
        "Also mention any water, smoke, fire or person you can really see. "
        "Only describe what is visible: never say something is there because of the sound's name. "
        "The sound is still going, so don't say that all is fine or that nothing looks wrong. "
        "The home can be a simulation with plain shapes and flat colours, so say what a shape looks most like. "
        "Don't guess distances."
    )


_ALL_CLEAR = re.compile(
    r"(?:(?:^|(?<=[.!?;])\s*)|,?\s*\b(?:and|but|so|while)\s+)"  # a sentence of its own, or tacked on to one
    r"(?:(?:overall|otherwise|also),?\s+)?(?:(?:i|we)\s+(?:can\s+|do\s+)?(?:see|notice)\s+|there(?:'s| is| are)\s+)?"
    r"(?:nothing\b(?:\s+(?:here|else|in view))?(?:\s+(?:looks|look|appears|seems|is)(?:\s+to be)?)?\s+(?:\w+ly\s+)?(?:wrong|unsafe|dangerous|concerning|unusual|out of place)"
    r"|no\s+(?:\w+\s+)?(?:signs?\s+of\s+)?(?:danger|hazards?|safety (?:issues?|concerns?))"
    r"|(?:everything|all|it|the (?:area|room|scene))\s+(?:looks|appears|seems|is)\s+(?:safe|fine|normal|ok|okay)\b)"
    r"(?:(?![,;]?\s*\b(?:but|however|except|apart from|though|although)\b)[^.!?])*[.!?]?", re.I)  # stop at a "but": that part matters


def drop_all_clear(said: Optional[str]) -> Optional[str]:
    """Take "nothing looks wrong" out of the camera's words. One picture can't show that, and Soniq only looks
    because something is making a noise: next to a smoke alarm it would be false comfort."""
    if not said:
        return said
    cut = _ALL_CLEAR.sub(" ", said)
    if cut == said:
        return said
    kept = re.sub(r"(^|[.!?])[\s,;]*(?:but|however|except(?: for)?|apart from|though|although)\b[\s,]*(\w)",
                  lambda m: (m[1] + " " + m[2].upper()).lstrip(), cut, flags=re.I)
    kept = " ".join(kept.split()).strip(" ,;")
    if not re.search(r"\w", kept):
        return None
    return kept if kept[-1] in ".!?" else kept + "."


GENERIC = {"Beep, bleep", "Sound effect", "Animal", "Domestic animals, pets", "Music", "Speech", "Noise",
           "White noise", "Crying, sobbing", "Water", "Liquid", "Alarm", "Inside, small room"}


SURE = 0.10  # below this YAMNet is guessing, so Soniq says it isn't sure instead of naming the guess
NAME_S = 10.0  # seconds it listens before naming; 4 s of a dripping leak can hold only two or three drips
UNSURE = "Unclear sound"


HIGH_UP = ("alarm", "smoke", "siren", "bell", "buzzer")  # YAMNet names of things that hang on a wall or ceiling
UP_THERE = 28.0  # degrees: roughly where such a thing shows up from 1.4 m away


@dataclass
class Report:
    heard: list[dict] = field(default_factory=list)       # top labels at the loudest spot
    heard_first: list[dict] = field(default_factory=list)  # top labels when it first heard it
    level_start_db: float = 0.0
    level_end_db: float = 0.0
    background_db: float = 0.0
    start: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (0.0, 0.0)
    moves: int = 0
    metres: float = 0.0
    stopped_because: str = ""
    camera: Optional[str] = None
    seconds: float = 0.0
    heard_at: Optional[float] = None  # when it first heard the sound (seconds since 1970), for "heard 2 min ago"
    audio_source: str = ""
    method: str = ""
    estimate: Optional[dict] = None  # where the heard directions cross (sound map)
    track: list[dict] = field(default_factory=list)
    looked_from: Optional[tuple[float, float]] = None  # where the picture was taken
    camera_aim: Optional[dict] = None  # how the camera was turned for it (degrees)
    kept_off_water: bool = False  # it stopped short because water was in the way
    planner: str = "rules"  # who picked the stops: "rules" or "rl" (learned)
    planner_note: str = ""

    @property
    def label(self) -> str:
        """The most specific of YAMNet's top labels (skips broad ones like "Beep, bleep" when a close runner-up is specific)."""
        if not self.heard:
            return ""
        top = self.heard[0]
        if top["score"] < SURE:
            return UNSURE
        for h in self.heard:
            if h["name"] not in GENERIC and h["score"] >= 0.5 * top["score"]:
                return h["name"]
        return top["name"]

    @property
    def headline(self) -> str:
        if self.label == UNSURE:
            return "Soniq heard something but isn't sure what"
        return f"Soniq heard: {self.label}" if self.heard else "Soniq heard a sound"

    def text(self) -> str:
        lab = ", ".join(f"{h['name']} {h['score']:.2f}" for h in self.heard) or "no label"
        lines = [
            self.headline + ". It went to the loudest spot and looked.",
            f"Sound: {lab} (YAMNet). Got {self.level_end_db - self.level_start_db:+.1f} dB louder "
            f"over {self.metres:.1f} m in {self.moves} moves. Stopped: {self.stopped_because}.",
            f"Camera: {self.camera}" if self.camera else "Camera: no description this run.",
            f"Audio: {self.audio_source}.",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["headline"] = self.headline
        d["label"] = self.label
        return d


class Brain:
    def __init__(self, robot: Robot, plan: FloorPlan, namer: Optional[SoundNamer] = None,
                 clip_s: float = 4.0, margin_db: float = 10.0, max_wait_clips: int = 30, log=print, phase=None,
                 use_array: Optional[bool] = None, planner: Optional[str] = None, focus: Optional[bool] = None):
        self.planner = (planner or os.environ.get("SONIQ_PLANNER") or "rules").strip().lower()
        if self.planner not in ("rules", "rl"):
            raise ValueError(f"SONIQ_PLANNER is {self.planner!r}; use rules or rl")
        # "focused hearing": tell the new sound from the room's own hum. The learned planner needs it; the rules can use it too
        self.focus = (self.planner == "rl" or os.environ.get("SONIQ_FOCUS") == "1") if focus is None else focus
        self.robot, self.plan, self.clip_s, self.log = robot, plan, clip_s, log
        self.phase = phase or (lambda name, **info: None)  # lets the phone app follow along
        self.namer = namer or SoundNamer()
        self.detector = Detector(margin_db=margin_db)
        self.max_wait_clips = max_wait_clips
        # direction finding needs all 16 mics; robots that only give one channel use loudness alone
        self.use_array = (hasattr(robot, "listen_array") and getattr(robot, "array_ok", True)) if use_array is None else use_array
        self.steps_heard = 0
        self.loudest: list[tuple[float, np.ndarray]] = []  # the clips from the loudest stops, for naming
        self.stops: list[dict] = []  # what it heard where: the sound map
        self.watery = False  # does it sound like water? Then the floor near the sound could be wet
        self.toward: Optional[tuple[float, float]] = None  # the point the picture should show
        self.room, self.new, self.share = [], None, 1.0  # focused hearing: spectra of the room and of the new sound

    def _names(self, clip) -> list[dict]:
        return [{"name": l.name, "score": round(l.score, 3)} for l in self.namer.name(clip)]

    def _mind_water(self, names: list[dict]) -> None:
        """Once it has sounded like water, keep off the floor around where the sound seems to be."""
        if not self.watery and any(n["name"] in WATER and n["score"] >= SURE for n in names):
            self.watery = True
            self.log("that sounds like water: keeping the rover off the floor around it")
        if self.watery:
            heard = [(s["x"], s["y"], s["bearing"], s["db"]) for s in self._heard(self.stops) if s["confidence"] >= 0.35]
            self.plan.hear_water(heard, self.robot.position())

    def listen_level(self) -> float:
        return level_db(self.robot.listen(self.clip_s))

    def hear(self):
        """Loudness and direction at one stop (16-mic array, SRP-PHAT)."""
        from .array import srp_phat

        x = self.robot.listen_array(self.clip_s)
        heading = float(getattr(self.robot, "heading", 0.0) or 0.0)
        if self.new is None:
            b = srp_phat(x, heading)
        else:  # listen for the new sound: only in its frequencies, and don't trust a direction heard while it paused
            from .rl.timbre import focus

            self.share, weight = focus(x, self.room, self.new)
            b = srp_phat(x, heading, weight=weight)
            b.confidence *= min(1.0, 2 * self.share)
        lv = level_db(x)  # all 16 mics together: one mic alone jumps around with echoes
        self.steps_heard += 1
        pos = self.robot.position()
        top = self._names(x[0])[:3]
        self.loudest = sorted(self.loudest + [(lv, x[0])], key=lambda t: t[0], reverse=True)[:2]
        self.stops.append({"x": round(float(pos[0]), 2), "y": round(float(pos[1]), 2), "db": round(lv, 1),
                           "bearing": round(b.deg, 1), "confidence": round(b.confidence, 2)})
        est = self._where(self.stops)
        self._mind_water(top)
        self.phase("following", estimate=est, step={"n": self.steps_heard, "heading": round(float(np.degrees(heading)) % 360, 1), "top": top,"x": round(float(pos[0]), 2), "y": round(float(pos[1]), 2), "db": round(lv, 1),
                                      "bearing": round(b.deg, 1), "confidence": round(b.confidence, 2),
                                      "power": [round(float(v), 2) for v in b.power[::10]]})
        return lv, b

    def _heard(self, stops: list[dict]) -> list[dict]:
        """The stops whose direction counts. Heard from outside a room, every direction points at its doorway, so
        once the rover has gone through one, only what it heard from there on counts."""
        def through_door(s) -> bool:
            u = np.array([np.cos(np.radians(s["bearing"])), np.sin(np.radians(s["bearing"]))])
            for d in self.plan.doorways.values():
                r = np.asarray(d, float) - [s["x"], s["y"]]
                if np.dot(r, u) > 0.1 and np.linalg.norm(r - np.dot(r, u) * u) < 0.4:
                    return True
            return False

        heard = [s for s in stops if s.get("bearing") is not None]
        if any(self.plan.at_doorway((s["x"], s["y"])) for s in heard):
            inside = [s for s in heard if not through_door(s)]
            if heard[-1] in inside:
                heard = inside
        return heard

    def _where(self, stops: list[dict]):
        """Where the heard directions cross."""
        from .array import triangulate

        return triangulate(self._heard(stops))

    @staticmethod
    def _high_up(rep: Report) -> bool:
        return any(w in rep.label.lower() for w in HIGH_UP)

    def _step_back(self, rep: Report, far: float = 0.95, high_up: float = 1.4, run_up: float = 0.35) -> None:
        """At the loudest spot the rover can be 30 cm from a wall and facing along it. Back off to about
        `far` metres and drive the last bit toward the sound, so it ends up facing it."""
        if self._high_up(rep):
            far = high_up  # alarms hang on a wall: from close by, the rover's own microphone housing hides them
        end = np.asarray(rep.end, float)
        src = end
        near = WATERSIDE_M if rep.kept_off_water else 1.0  # water can keep it further away than that
        if rep.estimate and np.hypot(rep.estimate["x"] - end[0], rep.estimate["y"] - end[1]) < near:
            src = np.array([rep.estimate["x"], rep.estimate["y"]])
        elif not rep.estimate and not any(s.get("bearing") is not None for s in rep.track) and self.plan.water_gap(end) < 0.5:
            # following loudness alone it has no direction, but the loudest dry spot is at the edge of this puddle
            src = np.array(min(self.plan.water.values(), key=lambda w: np.hypot(w[0] - end[0], w[1] - end[1]) - w[2])[:2])
            rep.kept_off_water = True
        best, here = None, np.asarray(self.robot.position(), float)
        turn = getattr(self.robot, "turn_to", None)
        last = [s for s in rep.track if s.get("bearing") is not None]
        if last and src is not end and np.linalg.norm(src - here) < 0.5:
            # crossings this close are good for direction, poor for distance: look at least 60 cm that way
            th = np.radians(last[-1]["bearing"])
            src = here + 0.6 * np.array([np.cos(th), np.sin(th)])
        self.toward = tuple(src)
        if last and src is end:  # no good crossing: point the camera the way it last heard it from there
            th = np.radians(last[-1]["bearing"])
            self.toward = tuple(end + np.array([np.cos(th), np.sin(th)]))
        if turn and self.plan.maybe_wet and last:  # as near as it may get to water it can only hear: look from here
            est = rep.estimate
            if not est or np.hypot(est["x"] - here[0], est["y"] - here[1]) > 2.5:
                th = np.radians(last[-1]["bearing"])
                self.toward = tuple(here + np.array([np.cos(th), np.sin(th)]))
            else:
                self.toward = (est["x"], est["y"])
            off = turn(self.toward)
            rep.looked_from = (round(float(self.robot.position()[0]), 3), round(float(self.robot.position()[1]), 3))
            self.log(f"keeping off the floor by the water: looking from here ({off:.0f} degrees off)")
            return
        if turn and self.plan.at_doorway(here):  # looking in from a doorway: face the way the sound comes from
            heard = [s for s in rep.track if s.get("bearing") is not None and np.hypot(s["x"] - here[0], s["y"] - here[1]) < 0.3]
            if heard:
                th = np.radians(heard[-1]["bearing"])
                self.toward = tuple(here + np.array([np.cos(th), np.sin(th)]))
                off = turn(self.toward)
                rep.looked_from = (round(float(self.robot.position()[0]), 3), round(float(self.robot.position()[1]), 3))
                self.log(f"looking in from the doorway ({off:.0f} degrees off)")
                return
        if turn and src is not end:
            away = float(np.linalg.norm(src - here))
            broad = self.plan.broad_side(here, src)
            if far - 0.15 <= away <= far + 0.25 and (broad is None or broad >= 25) and not self.plan.walls_crossed(here, src):  # already a good view: just face it
                off = turn(tuple(src))
                rep.looked_from = (round(float(self.robot.position()[0]), 3), round(float(self.robot.position()[1]), 3))
                self.log(f"facing the sound from {away:.1f} m ({off:.0f} degrees off)")
                return
        for a, r in ((np.radians(a), far + r) for a in range(0, 360, 15) for r in (0.0, 0.15)):
            view = src + r * np.array([np.cos(a), np.sin(a)])
            if not self.plan.free(view) or self.plan.walls_crossed(view, src):
                continue
            if turn and self.plan.door_between(view, src):
                continue  # from the doorway is fine, from outside it the door frame hides too much
            for off in ((0,) if turn else (0, 20, -20, 40, -40)):  # the camera sees about 60 degrees to each side
                b = a + np.radians(off)
                begin = view + (0 if turn else run_up) * np.array([np.cos(b), np.sin(b)])
                if not self.plan.segment_free(begin, view):
                    continue
                route = self.plan.plan(tuple(here), tuple(begin))
                if not route:
                    continue
                pts = np.vstack([here, np.asarray(route, float)])
                cost = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) + abs(off) / 40 - min(self.plan.clearance(view), 0.8)
                cost -= min(self.plan.broad_side(view, src) or 0.0, 40.0) / 20  # show the furniture's long side, not its end
                if best is None or cost < best[0]:
                    best = (cost, route[:-1] + [tuple(begin), tuple(view)])
                break
        if best is None:
            if turn:
                off = turn(tuple(src))
                rep.looked_from = (round(float(here[0]), 3), round(float(here[1]), 3))
                self.log(f"no room to step back: facing the sound from here ({off:.0f} degrees off)")
            return
        for p in best[1]:
            self.robot.go(p)
        if turn:
            turn(tuple(src))
        p = self.robot.position()
        rep.looked_from = (round(float(p[0]), 3), round(float(p[1]), 3))
        self.log(f"stepped back to ({p[0]:.2f}, {p[1]:.2f}) to get it in view")

    def run(self) -> Report:
        t0 = time.time()
        rep = Report(audio_source=self.robot.describe_source())
        # 1. learn the room, then wait for anything clearly louder
        self.phase("learning")
        while not self.detector.ready:
            clip = self.robot.listen(self.clip_s)
            self.detector.learn(clip)
            self.room.append(clip)
        rep.background_db = round(self.detector.floor_db, 1)
        self.log(f"listening · room background {rep.background_db:.1f} dBFS")
        self.phase("listening", background_db=rep.background_db)
        first = None
        for _ in range(self.max_wait_clips):
            clip = self.robot.listen(self.clip_s)
            hit, lv = self.detector.heard(clip)
            if hit:
                first = clip
                break
        if first is None:
            rep.stopped_because = "nothing louder than the room was heard"
            rep.seconds = round(time.time() - t0, 1)
            self.phase("quiet")
            return rep
        rep.heard_at = round(time.time(), 1)
        rep.heard_first = self._names(first)
        self.plan.forget_heard_water()
        self._mind_water(rep.heard_first)
        self.phase("heard", heard_first=rep.heard_first, level_db=round(float(lv), 1))
        self.log(f"heard something {lv - rep.background_db:+.1f} dB over the room · first guess: "
                 + ", ".join(h["name"] for h in rep.heard_first))
        # 2. how steady is it? A sound that swells and fades (a cry) needs longer listening per spot
        clips = [self.robot.listen(self.clip_s) for _ in range(4)]
        steady = [level_db(c) for c in clips]
        if self.focus and self.use_array:
            from .rl.timbre import bands

            self.room = np.mean([bands(c) for c in self.room], axis=0)
            self.new = np.maximum(bands(max([first] + clips, key=level_db)) - self.room, 1e-3 * self.room)
        spread = float(np.std(steady))
        moves = {}
        if spread > 0.7:  # swelling sound: listen longer and take bigger probes so distance beats the swell
            self.clip_s = 8.0
            moves = dict(probe_m=0.8, step_m=0.8, window=8, patience=5)
        self.log(f"loudness varies {spread:.1f} dB at one spot · listening {self.clip_s:.0f} s per spot")
        # 3. follow it by loudness
        rep.start = tuple(round(v, 3) for v in self.robot.position())
        self.phase("following")
        if self.use_array:
            arr = {k: v for k, v in moves.items() if k in ("window", "patience")}
            kw = dict(go=self.robot.go, listen=self.listen_level, hear=self.hear, where=lambda: self._where(self.stops), **arr)
            if self.planner == "rl":
                from .rl.search import LearnedSearch

                search = LearnedSearch(self.plan, floor_db=self.detector.floor_db, share=lambda: self.share, **kw)
                self.log("the learned planner (RL) picks the stops, the rules stand by")
            else:
                search = BearingSearch(self.plan, **kw)
            self.log("hearing direction with the 16-mic array (SRP-PHAT)")
        else:
            search = LoudnessSearch(self.plan, go=self.robot.go, listen=self.listen_level, **moves)
        self.plan.forget_refused()
        res: SearchResult = search.run(rep.start)
        rep.track = [{"x": round(s.position[0], 3), "y": round(s.position[1], 3),
                      "db": None if s.kind == "via" else round(s.level_db, 1), "kind": s.kind,
                      "bearing": s.bearing, "confidence": s.confidence} for s in res.track]
        rep.method = "direction (16-mic SRP-PHAT) + loudness" if self.use_array else "loudness gradient"
        if self.use_array and self.planner == "rl":
            rep.planner, rep.planner_note = "rl", search.note
            rep.method += ", stops picked by the learned planner"
        if self.use_array:
            rep.estimate = self._where([t for t in rep.track if t["kind"] != "via"])
        rep.moves = len(res.track) - 1
        pts = np.array([s.position for s in res.track])
        rep.metres = round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 2)
        rep.level_start_db = round(res.track[0].level_db, 1)
        rep.level_end_db = round(res.end.level_db, 1)
        rep.end = tuple(round(v, 3) for v in res.end.position)
        rep.stopped_because = res.stopped_because
        if self.plan.maybe_wet or rep.estimate and self.plan.water_stops(rep.end, (rep.estimate["x"], rep.estimate["y"])):
            rep.kept_off_water = True
            if "water" not in rep.stopped_because:
                rep.stopped_because += ", and it keeps off the water"
        self.log(f"followed it {rep.metres} m in {rep.moves} moves · {rep.level_end_db - rep.level_start_db:+.1f} dB · {res.stopped_because}")
        # 4. name it where it is loudest
        self.phase("naming")
        final = self.robot.listen(max(self.clip_s, NAME_S))
        # name it from the last clip plus the two loudest clips heard on the way (one clip can mislead)
        rep.heard = self._names(np.concatenate([final] + [c for _, c in self.loudest]))
        self.log("sounds like: " + ", ".join(f"{h['name']} {h['score']:.2f}" for h in rep.heard))
        # 5. look, from far enough back that the camera sees what's there and not just the wall
        self.phase("looking", heard=rep.heard)
        self._step_back(rep)
        picture, said = self.robot.look(look_prompt(rep), toward=self.toward, height=UP_THERE if self._high_up(rep) else 0.0)
        rep.camera = drop_all_clear(said)
        if rep.camera != said:
            self.log("camera said nothing looked wrong: left that out of the alert")
        rep.camera_aim = getattr(self.robot, "camera_aim", None)
        self.log("camera: " + (rep.camera or "no description"))
        rep.seconds = round(time.time() - t0, 1)
        # 6. report
        self.robot.report(rep, picture)
        self.phase("found", report=rep.to_dict())
        return rep
