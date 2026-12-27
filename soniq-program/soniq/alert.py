"""What the alert says first: what it is, which room it's in, how urgent it looks, and one thing to do.

YAMNet knows 521 sounds. Every one gets a plain name here. Only a few kinds also get a colour and a line on what to do;
everything else stays neutral and gives no advice, and so does a sound Soniq isn't sure about. The numbers behind it all
stay in the report.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from .brain import UNSURE
from .scene import FloorPlan

# YAMNet's names that don't say it plainly. Any other sound goes by the first part of YAMNet's own name
PLAIN = {"Smoke detector, smoke alarm": "Smoke alarm", "Baby cry, infant cry": "Baby crying", "Crying, sobbing": "Crying",
         "Drip": "Dripping water", "Walk, footsteps": "Footsteps", "Burst, pop": "Pop", "Liquid": "Water", "Fill (with liquid)": "Water filling something", "Gush": "Rushing water",
         "Trickle, dribble": "Trickling water", "Pour": "Pouring water", "Splash, splatter": "Splashing water",
         "Water tap, faucet": "Water tap", "Sink (filling or washing)": "Water in a sink",
         "Bathtub (filling or washing)": "Water in a bathtub"}

# No phone number here: in Canada you can't just text 911. You sign up with your carrier first, then call to start it
KINDS = {
    "smoke": ({"Smoke detector, smoke alarm", "Fire alarm"}, "Get out now. Get help once you're outside."),
    "water": ({"Drip", "Water", "Liquid", "Gush", "Trickle, dribble", "Pour", "Splash, splatter", "Fill (with liquid)",
               "Water tap, faucet", "Sink (filling or washing)", "Bathtub (filling or washing)"},
              "Check for a leak. Turn the water off if it's safe to."),
    "baby": ({"Baby cry, infant cry"}, "Check on the baby."),
}
ARRIVED = ("it's right by the sound", "it came round to the sound", "no longer getting louder")
FAIRLY_SURE = 0.25  # below this score the name is only a best guess, and the alert says so
NEAR_M = 1.6  # a crossing further than this from where it stopped doesn't say which room


WIDER = "In the wider view, not this close-up: "  # what the camera step puts in front of words about its other picture
_END = re.compile(r"""[.!?]["'\u201d\u2019)]*(?=\s+["'\u201c\u2018(]*[A-Z0-9]|\s*$)""")


def one_sentence(said: Optional[str]) -> tuple[str, bool]:
    """The camera's first whole sentence, word for word, and whether it's about the wider view, not the picture shown."""
    said = " ".join((said or "").split())
    wide = said.startswith(WIDER)
    said = said[len(WIDER):] if wide else said
    end = _END.search(said)
    return (said[:end.end()] if end else said), wide


def plain_name(label: str) -> str:
    return PLAIN.get(label) or label.split(",")[0].split("(")[0].strip()


def arrived(rep: dict) -> bool:
    return any(a in (rep.get("stopped_because") or "") for a in ARRIVED)


def room_for(rep: dict, plan: Optional[FloorPlan]) -> str:
    """The room the sound is in, going only by where Soniq stopped and where the directions it heard cross. "" when it
    didn't get to the sound, when those two disagree, or when the floor plan has no name for that spot."""
    end = rep.get("end")
    if plan is None or not plan.rooms or not end or not (arrived(rep) or rep.get("kept_off_water")):
        return ""
    rooms = {plan.room_at(end)}
    e = rep.get("estimate")
    if e and np.hypot(e["x"] - end[0], e["y"] - end[1]) < NEAR_M:
        rooms.add(plan.room_at((e["x"], e["y"])))
    rooms.discard("")
    return rooms.pop() if len(rooms) == 1 else ""


def alert_for(rep: dict, plan: Optional[FloorPlan] = None) -> dict:
    """{"title", "room", "kind", "todo", "sure", "saw", "wide"}: "kind" picks the colour, "sure" is no, guess or yes,
    "saw" is one sentence from the camera and "wide" says it's about the wider view."""
    saw, wide = one_sentence(rep.get("camera"))
    return {**_what(rep, plan), "saw": saw, "wide": wide}


def _what(rep: dict, plan: Optional[FloorPlan]) -> dict:
    label = rep.get("label") or ""
    if not label and "heard" in rep:
        return {"title": "Nothing heard", "room": "", "kind": "other", "todo": "", "sure": "yes"}
    if not label or label == UNSURE:
        return {"title": "Unclear sound", "room": room_for(rep, plan), "kind": "unsure", "todo": "", "sure": "no"}
    kind = next((k for k, (names, _) in KINDS.items() if label in names), "other")
    score = max((h["score"] for h in rep.get("heard") or [] if h["name"] == label), default=1.0)
    return {"title": plain_name(label), "room": room_for(rep, plan), "kind": kind,
            "todo": KINDS[kind][1] if kind in KINDS else "", "sure": "yes" if score >= FAIRLY_SURE else "guess"}
