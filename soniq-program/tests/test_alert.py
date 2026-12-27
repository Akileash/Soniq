"""What the alert says first: a plain name, the room, the kind (its colour) and one thing to do."""
import json
import os

import pytest

from soniq.alert import KINDS, WIDER, alert_for, one_sentence, plain_name
from soniq.brain import Report
from soniq.live import Hub
from soniq.push import message_for
from soniq.scene import FloorPlan

ROOT = os.path.dirname(os.path.dirname(__file__))
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
RIGHT_BY = "the learned planner says it's right by the sound"


def report(name, score=0.6, end=(0.51, -2.29), cross=(0.79, -2.86), why=RIGHT_BY, **kw):
    e = {"x": cross[0], "y": cross[1], "spread_m": 0.1, "used": 3} if cross else None
    return Report(heard=[{"name": name, "score": score}], end=end, estimate=e, stopped_because=why, **kw).to_dict()


# where Soniq really stopped on the Cyberwave sim on Dec 24 2026
@pytest.mark.parametrize("name,end,cross,title,room,kind", [
    ("Smoke detector, smoke alarm", (0.519, -2.29), (0.79, -2.86), "Smoke alarm", "Front door", "smoke"),
    ("Drip", (1.304, 0.103), (2.05, -0.01), "Dripping water", "Kitchen", "water"),
    ("Drip", (3.318, -1.488), (3.2, -2.67), "Dripping water", "Laundry corner", "water"),
    ("Baby cry, infant cry", (1.311, 2.501), (1.13, 2.36), "Baby crying", "Bedroom", "baby"),
])
def test_the_four_sounds(name, end, cross, title, room, kind):
    a = alert_for(report(name, end=end, cross=cross), FloorPlan.load(SCENE))
    assert (a["title"], a["room"], a["kind"], a["sure"]) == (title, room, kind, "yes")
    assert a["todo"] == KINDS[kind][1]


def test_no_advice_when_unsure_or_for_other_sounds():
    plan = FloorPlan.load(SCENE)
    unsure = alert_for(report("Smoke detector, smoke alarm", score=0.06), plan)
    assert unsure["title"] == "Unclear sound" and unsure["kind"] == "unsure" and unsure["sure"] == "no" and not unsure["todo"]
    for name in ("Doorbell", "Dog", "Alarm", "Beep, bleep", "Rain", "Toilet flush", "Crying, sobbing"):
        a = alert_for(report(name), plan)
        assert a["kind"] == "other" and not a["todo"], name
    assert alert_for(report("Drip", score=0.14), plan)["sure"] == "guess"
    assert alert_for(Report().to_dict(), plan)["title"] == "Nothing heard"


def test_advice_never_says_to_text_911():
    assert not any(ch.isdigit() for _, todo in KINDS.values() for ch in todo)


def test_no_room_when_it_isnt_clear():
    plan = FloorPlan.load(SCENE)

    def room(**kw):
        return alert_for(report("Drip", **kw), plan)["room"]
    assert room(why="move limit reached") == ""  # it never got to the sound
    assert room(why="move limit reached", kept_off_water=True) == "Front door"  # the water kept it from getting closer
    assert room(end=(1.0, 1.4), cross=(1.0, 2.2)) == "Bedroom"  # stopped in no room, heard it in one
    assert room(end=(1.55, -1.3), cross=(1.55, -1.9)) == "Front door"
    assert room(end=(2.5, -1.2), cross=(2.5, -2.0)) == ""  # kitchen or laundry?
    assert room(end=(0.0, 0.0), cross=(4.0, 0.0)) == ""  # a crossing that far off says nothing
    assert room(end=(0.0, 0.0), cross=None) == ""
    assert alert_for(report("Drip"), None)["room"] == ""
    plan.rooms = {}
    assert room() == ""


def test_the_room_never_comes_from_the_speaker():
    """The same speaker is on, but Soniq stopped somewhere else: the alert says where Soniq went."""
    a = alert_for(report("Smoke detector, smoke alarm", end=(1.31, 2.51), cross=(1.1, 2.4)), FloorPlan.load(SCENE))
    assert a["room"] == "Bedroom"


@pytest.mark.parametrize("said,saw,wide", [
    # the real answers from the Dec 24 2026 runs
    (WIDER + "I can see a small round device on the floor near the lower middle-left that looks like it could be making the sound. "
     "Near the middle of the picture there\u2019s a dark open doorway.",
     "I can see a small round device on the floor near the lower middle-left that looks like it could be making the sound.", True),
    (WIDER + "I can see a bright white room/doorway and, near the middle of the picture, a light-blue rectangular rug or mat on the floor. "
     "There are no visible people.",
     "I can see a bright white room/doorway and, near the middle of the picture, a light-blue rectangular rug or mat on the floor.", True),
    ("I can't see what's making the sound. A white box is in the middle.", "I can't see what's making the sound.", False),
    ("A puddle about 0.5 m wide is ahead. The wall is white.", "A puddle about 0.5 m wide is ahead.", False),
    ("A sign says \u201cExit.\u201d A door is open.", "A sign says \u201cExit.\u201d", False),
    ("A crib with no full stop", "A crib with no full stop", False), (None, "", False), ("", "", False),
])
def test_one_whole_sentence_from_the_camera(said, saw, wide):
    assert one_sentence(said) == (saw, wide)
    a = alert_for(report("Drip", camera=said))
    assert (a["saw"], a["wide"]) == (saw, wide) and saw in (said or "")


def test_plain_names():
    assert plain_name("Whimper (dog)") == "Whimper" and plain_name("Doorbell") == "Doorbell"
    assert plain_name("Water tap, faucet") == "Water tap" and plain_name("Vehicle horn, car horn, honking") == "Vehicle horn"


def test_lock_screen_says_the_room():
    rep = report("Smoke detector, smoke alarm", metres=3.6)
    rep["alert"] = alert_for(rep, FloorPlan.load(SCENE))
    m = message_for(rep, "r", picture=True, practice=False)
    assert m["title"] == "Smoke alarm, front door" and m["body"] == "Get out now. Tap to see the picture."
    rep["alert"] = alert_for(rep)
    assert message_for(rep, "r", picture=True, practice=False)["title"] == "Soniq heard: Smoke alarm"


def test_only_a_smoke_alarm_says_get_out_on_the_lock_screen():
    for name in ("Drip", "Baby cry, infant cry", "Doorbell", "Alarm", "Siren"):
        assert "Get out" not in message_for(report(name, metres=2.0), "r", picture=True, practice=False)["body"], name
    assert "Get out" not in message_for(report("Smoke detector, smoke alarm", score=0.06), "r", picture=True, practice=False)["body"]


def hub(tmp_path):
    return Hub(mode="offline", runs_dir=str(tmp_path), scene_path=SCENE, make_robot=None, plan=FloorPlan.load(SCENE),
               save=None, sounds={}, needs_sound=True, place="test")


def test_older_reports_get_it_too(tmp_path):
    (tmp_path / "20261224-191300-fire_alarm.json").write_text(json.dumps(report("Smoke detector, smoke alarm")))
    (tmp_path / "20261224-191000-fire_alarm.json").write_text(json.dumps(Report().to_dict()))
    new, quiet = hub(tmp_path).history()
    assert new["alert"]["title"] == "Smoke alarm" and new["alert"]["room"] == "Front door" and quiet["alert"] is None


def test_what_it_sounds_like_on_the_way(tmp_path):
    h = hub(tmp_path)
    assert h.snapshot()["sounds_like"] == ""
    h._bump(now_heard=[{"name": "Beep, bleep", "score": 0.58}, {"name": "Smoke detector, smoke alarm", "score": 0.41}])
    assert h.snapshot()["sounds_like"] == "Smoke alarm"
    h._bump(now_heard=[{"name": "Chewing, mastication", "score": 0.05}])
    assert h.snapshot()["sounds_like"] == ""
