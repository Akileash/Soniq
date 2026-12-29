"""What the alert says first: what it is, which room it's in, how urgent it looks, and what to do about it.

YAMNet knows 521 sounds. Every one gets a plain name here, and the ones that can mean danger or that someone needs you
also get a line on what to do. That line goes by the sound first, then by what the camera saw. The camera's words come
from a model and can be wrong, so they only ever add to the advice: a picture that looks fine never makes it softer.
Any other sound stays neutral, and so does one Soniq isn't sure about. The numbers behind it all stay in the report.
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
         "Bathtub (filling or washing)": "Water in a bathtub",
         "Shatter": "Breaking glass", "Breaking": "Something breaking", "Smash, crash": "Crash", "Hiss": "Hissing",
         "Fire": "Possible fire", "Explosion": "Possible explosion", "Gunshot, gunfire": "Possible gunshot",
         "Machine gun": "Possible gunshots", "Fusillade": "Possible gunshots", "Artillery fire": "Possible explosion",
         "Beep, bleep": "Beeping", "Shout": "Shouting", "Yell": "Yelling", "Wail, moan": "Moaning", "Groan": "Groaning",
         "Gasp": "Gasping", "Wheeze": "Wheezing", "Thump, thud": "Thud", "Frying (food)": "Something frying",
         "Sizzle": "Sizzling", "Bark": "Dog barking", "Bow-wow": "Dog barking", "Yip": "Dog barking", "Howl": "Dog howling",
         "Growling": "Dog growling", "Whimper (dog)": "Dog whimpering", "Ding-dong": "Doorbell", "Knock": "Knocking",
         "Telephone": "Phone ringing", "Telephone bell ringing": "Phone ringing", "Ringtone": "Phone ringing"}

OUTSIDE = "Get help once you're outside."
# kind: the YAMNet names it covers, how soon it needs you, and what to do. Only the first kind is told flatly to get out.
# The others say "if" or "may", because one name covers both harmless and dangerous things: a Buzzer can be an oven or a
# smoke alarm. No phone number here: in Canada you can't just text 911. You sign up with your carrier first, then call.
KINDS = {
    "smoke": ({"Smoke detector, smoke alarm", "Fire alarm"}, "urgent", "Get out now. " + OUTSIDE),
    "blast": ({"Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Explosion"}, "urgent",
              "This could be dangerous. Keep away from it, get somewhere safe, then get help."),
    "alarm": ({"Alarm", "Buzzer", "Beep, bleep", "Alarm clock"}, "now",
              "If it's a smoke or carbon monoxide alarm, get out now. " + OUTSIDE),
    "siren": ({"Siren", "Civil defense siren", "Emergency vehicle", "Police car (siren)", "Ambulance (siren)",
               "Fire engine, fire truck (siren)"}, "now",
              "If it's an alarm in your home, get out now. If it's outside, check your phone for emergency alerts."),
    "fire": ({"Fire"}, "now", "If you see smoke or flames, get out now. " + OUTSIDE),
    "gas": ({"Hiss", "Steam"}, "now",
            "If you smell gas, leave right away. Don't touch switches or use a phone until you're outside."),
    "glass": ({"Shatter", "Breaking", "Smash, crash", "Glass"}, "now",
              "Watch for broken glass. If someone may have broken in, don't go closer. Get somewhere safe and get help."),
    "help": ({"Screaming", "Shout", "Yell", "Groan", "Wail, moan"}, "now",
             "Someone may need help. Check on them if it's safe to, or get help."),
    "breath": ({"Gasp", "Wheeze"}, "now", "Someone may be struggling to breathe. Check on them, and get help if they are."),
    "fall": ({"Thump, thud", "Bang", "Boom"}, "soon", "Something or someone may have fallen. Check that everyone's okay."),
    "water": ({"Drip", "Water", "Liquid", "Gush", "Trickle, dribble", "Pour", "Splash, splatter", "Fill (with liquid)"},
              "soon", "Check for a leak. Turn the water off if it's safe to."),
    "tap": ({"Water tap, faucet", "Sink (filling or washing)", "Bathtub (filling or washing)"},
            "soon", "Check for a leak or a tap left on. Turn the water off if it's safe to."),
    "stove": ({"Boiling", "Frying (food)", "Sizzle"}, "soon", "Check the stove. Something may have been left on."),
    "car": ({"Car alarm"}, "soon", "Check on your car. Look from a window first."),
    "baby": ({"Baby cry, infant cry"}, "you", "Check on the baby."),
    "crying": ({"Crying, sobbing", "Whimper"}, "you", "Someone may be upset or hurt. Check on them."),
    "door": ({"Doorbell", "Ding-dong", "Knock"}, "you", "Someone may be at your door."),
    "phone": ({"Telephone", "Telephone bell ringing", "Ringtone"}, "you", "Someone may be calling you."),
    "dog": ({"Dog", "Bark", "Bow-wow", "Yip", "Howl", "Growling", "Whimper (dog)"}, "", "See what the dog is reacting to."),
    "storm": ({"Thunder", "Thunderstorm"}, "", "Stay inside until the storm passes."),
}
SERIOUS = ("urgent", "now")
AS_IS = ("smoke", "water", "tap", "baby")  # a best guess at one of these is still worth its colour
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


# What the camera can add. Only dangers it says it sees count, never one it says isn't there
_NAMED_AFTER = (r"(?![-\u2010\u2011])(?!\s*(?:(?:/|or|and|fire|carbon|monoxide|co|heat|gas)\s*){0,5}\s*(?:alarms?|detectors?|sensors?|"
                r"extinguishers?|places?|escapes?|trucks?|engines?|hydrants?|doors?|sprinklers?)\b)")
_SEEN = {
    "fire": re.compile(r"\b(?:fire|flames?|smoke|smoky|burning)\b" + _NAMED_AFTER, re.I),
    "person": re.compile(r"\b(?:person|someone|somebody|man|woman|child|body)\b[^,;]{0,40}?\b(?:lying|laying|fallen|collapsed)\b"
                         r"(?![^.]*\b(?:bed|crib|sofa|couch|mattress)\b)", re.I),
    "water": re.compile(r"\b(?:puddles?|flood(?:ed|ing)?|wet floor|water)\b(?!\s*(?:heater|bottles?|taps?|coolers?|tanks?|pipes?|"
                        r"glass|jugs?|dispensers?|meter|fountain|colou?r))(?![-\u2010\u2011])", re.I),
    "glass": re.compile(r"\b(?:(?:broken|shattered)\s+(?:\w+\s+)?glass|shards?|(?:broken|shattered|smashed)\s+window)\b", re.I),
}
_NOT = re.compile(r"\b(?:no|not|nothing|none|never|without|neither|nor|free of|isn.t|aren.t|don.t|doesn.t|didn.t|can.t|cannot|couldn.t|won.t)\b", re.I)
_GONE = re.compile(r"\b(?:not|isn.t|aren.t|never)\s+(?:\w+\s+)?(?:visible|seen|present|there)\b", re.I)  # "smoke is not visible"
_TURN = re.compile(r"[.!?;\n]+(?=\s|$)|\b(?:but|however|though|although|except|just|only)\b|,\s*(?:and\s+)?(?=(?:there(?:.s| is| are)|i (?:can )?see)\b)", re.I)


def seen_in(said: Optional[str]) -> set[str]:
    """The dangers in the camera's words: fire, person (on the floor), water, glass. A "no" covers what comes after it in
    the same part of the sentence, so "I don't see any fire, smoke or water" adds nothing."""
    found = set()
    for part in _TURN.split((said or "").replace(WIDER, "")):  # its "not this close-up" isn't about what's there
        if _GONE.search(part):
            continue
        no = _NOT.search(part)
        part = part[:no.start()] if no else part
        found |= {k for k, r in _SEEN.items() if r.search(part)}
    return found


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


def what_to_do(kind: str, seen: set[str]) -> tuple[str, str]:
    """(what to do, level) for this kind of sound and what the camera saw. The sound decides, the camera can only add."""
    _, level, todo = KINDS.get(kind, ((), "", ""))
    if kind == "smoke":  # nothing in a picture changes this one
        return todo, level
    serious = level in SERIOUS
    if "fire" in seen:
        if "get out now" in todo:
            return "The camera may see fire or smoke. " + todo, "urgent"
        return f"The camera may see fire or smoke. If there's a fire, get out now. {OUTSIDE}" + (" " + todo if serious else ""), "urgent"
    if "person" in seen:
        if serious and kind not in ("help", "breath"):  # don't send anyone into it
            return todo + " The camera may see someone on the floor, so say that when you get help.", level
        return "The camera may see someone on the floor. Check on them, and get help if they're hurt.", "now"
    if "water" in seen:
        todo += " The camera may see water, so keep clear of it near plugs or cords." if kind in ("water", "tap") else \
            " The camera may see water on the floor. Watch your step, and check for a leak."
        level = level or "soon"
    if "glass" in seen and kind != "glass":
        todo += " The camera may see broken glass. Watch your step."
        level = level or "soon"
    return todo.strip(), level


def alert_for(rep: dict, plan: Optional[FloorPlan] = None) -> dict:
    """{"title", "room", "kind", "todo", "level", "sure", "saw", "wide"}: "level" is how soon it needs you (urgent, now,
    soon, you or nothing) and picks the colour, "sure" is no, guess or yes, "saw" is one sentence from the camera and
    "wide" says it's about the wider view."""
    saw, wide = one_sentence(rep.get("camera"))
    return {**_what(rep, plan), "saw": saw, "wide": wide}


def _what(rep: dict, plan: Optional[FloorPlan]) -> dict:
    label = rep.get("label") or ""
    if not label and "heard" in rep:
        return {"title": "Nothing heard", "room": "", "kind": "other", "todo": "", "level": "", "sure": "yes"}
    seen = seen_in(rep.get("camera"))
    if not label or label == UNSURE:  # no advice from the sound, only from what the camera saw
        todo, level = what_to_do("unsure", seen)
        return {"title": "Unclear sound", "room": room_for(rep, plan), "kind": "unsure", "todo": todo, "level": level, "sure": "no"}
    kind = next((k for k, (names, _, _) in KINDS.items() if label in names), "other")
    score = max((h["score"] for h in rep.get("heard") or [] if h["name"] == label), default=1.0)
    sure = "yes" if score >= FAIRLY_SURE else "guess"
    todo, level = what_to_do(kind, seen)
    if sure == "guess" and kind not in AS_IS and level == KINDS.get(kind, ((), "", ""))[1]:
        level = "guess"  # the camera didn't raise it, so don't call a guess urgent
    return {"title": plain_name(label), "room": room_for(rep, plan), "kind": kind, "todo": todo, "level": level, "sure": sure}
