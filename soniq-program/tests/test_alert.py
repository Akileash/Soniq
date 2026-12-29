"""What the alert says first: a plain name, the room, the kind (its colour) and one thing to do."""
import json
import os

import pytest

from soniq.alert import KINDS, PLAIN, WIDER, alert_for, one_sentence, plain_name, seen_in, what_to_do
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
    assert a["todo"] == KINDS[kind][2]


def test_no_advice_from_an_unsure_or_everyday_sound():
    plan = FloorPlan.load(SCENE)
    unsure = alert_for(report("Smoke detector, smoke alarm", score=0.06), plan)
    assert unsure["title"] == "Unclear sound" and unsure["kind"] == "unsure" and unsure["sure"] == "no" and not unsure["todo"]
    for name in ("Music", "Speech", "Rain", "Toilet flush", "Vacuum cleaner", "Vehicle", "Cough"):
        a = alert_for(report(name), plan)
        assert a["kind"] == "other" and not a["todo"], name
    assert alert_for(report("Drip", score=0.14), plan)["sure"] == "guess"
    assert alert_for(Report().to_dict(), plan)["title"] == "Nothing heard"


def test_advice_never_says_to_text_911():
    assert not any(ch.isdigit() for _, _, todo in KINDS.values() for ch in todo)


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
    assert plain_name("Rattle (instrument)") == "Rattle" and plain_name("Whimper (dog)") == "Dog whimpering" and plain_name("Doorbell") == "Doorbell"
    assert plain_name("Water tap, faucet") == "Water tap" and plain_name("Vehicle horn, car horn, honking") == "Vehicle horn"


def test_lock_screen_says_the_room():
    rep = report("Smoke detector, smoke alarm", metres=3.6)
    rep["alert"] = alert_for(rep, FloorPlan.load(SCENE))
    m = message_for(rep, "r", picture=True, practice=False)
    assert m["title"] == "Smoke alarm, front door" and m["body"] == "Get out now. Tap to see the picture."
    rep["alert"] = alert_for(rep)
    assert message_for(rep, "r", picture=True, practice=False)["title"] == "Soniq heard: Smoke alarm"


def test_only_a_smoke_alarm_says_get_out_with_no_if():
    for name in ("Drip", "Baby cry, infant cry", "Doorbell", "Alarm", "Siren", "Shatter", "Fire"):
        assert "Get out" not in message_for(report(name, metres=2.0), "r", picture=True, practice=False)["body"], name
    assert "Get out" not in message_for(report("Smoke detector, smoke alarm", score=0.06), "r", picture=True, practice=False)["body"]


def test_every_sound_name_is_one_yamnet_really_uses():
    import zipfile
    model = os.path.join(ROOT, "models", "yamnet.tflite")
    if not os.path.exists(model):
        pytest.skip("YAMNet model not downloaded")
    with zipfile.ZipFile(model) as z:
        names = set(z.read(z.namelist()[0]).decode().splitlines())
    used = [n for covers, _, _ in KINDS.values() for n in covers]
    assert set(used) <= names and set(PLAIN) <= names and len(used) == len(set(used))


@pytest.mark.parametrize("name,title,level,says", [
    ("Shatter", "Breaking glass", "now", "Watch for broken glass."),
    ("Screaming", "Screaming", "now", "Someone may need help."),
    ("Siren", "Siren", "now", "If it's an alarm in your home, get out now."),
    ("Buzzer", "Buzzer", "now", "If it's a smoke or carbon monoxide alarm, get out now."),
    ("Hiss", "Hissing", "now", "If you smell gas, leave right away."),
    ("Gunshot, gunfire", "Possible gunshot", "urgent", "This could be dangerous. Keep away from it"),
    ("Thump, thud", "Thud", "soon", "Something or someone may have fallen."),
    ("Doorbell", "Doorbell", "you", "Someone may be at your door."),
])
def test_other_dangers_say_what_to_do(name, title, level, says):
    rep = report(name, metres=2.0)
    a = alert_for(rep)
    assert (a["title"], a["level"], a["sure"]) == (title, level, "yes") and a["todo"].startswith(says)
    m = message_for(rep, "r", picture=True, practice=False)
    assert m["body"].startswith(says) and m["body"].endswith("Tap to see the picture.")
    assert message_for(rep, "r", picture=False, practice=True)["body"].startswith("Practice run. " + says)


def test_a_best_guess_is_not_called_urgent():
    rep = report("Gunshot, gunfire", score=0.14, metres=2.0)
    a = alert_for(rep)
    assert (a["sure"], a["level"]) == ("guess", "guess")
    assert message_for(rep, "r", picture=True, practice=False)["body"].startswith("Best guess. ")
    smoke = report("Smoke detector, smoke alarm", score=0.14)
    assert alert_for(smoke)["level"] == "urgent"  # a smoke alarm stays urgent
    assert message_for(smoke, "r", picture=True, practice=False)["body"] == "Get out now. Tap to see the picture."


@pytest.mark.parametrize("said,seen", [
    # the real answers from the Dec 24 2026 runs
    ("I can see a small round device on the floor. Near the middle there\u2019s a dark open doorway with white walls around it; I don\u2019t see any smoke, fire, water, or a person.", set()),
    ("Near the middle of the picture, there is a small blue puddle with a thin pipe above it. I don\u2019t see any fire, smoke, or a person.", {"water"}),
    ("There are no visible people, smoke, fire, or water in the image.", set()),
    (WIDER + "I can see a small blue circular puddle or bowl shape on the floor near the left-middle of the picture. I don\u2019t clearly see any person, smoke, or fire.", {"water"}),
    ("A red smoke alarm is on the wall.", set()), ("A smoke or carbon monoxide detector hangs there.", set()),
    ("There is smoke near the smoke detector.", {"fire"}), ("Flames are coming from the stove.", {"fire"}),
    ("Smoke is not visible.", set()), ("A fire extinguisher and a fireplace.", set()), ("A fire-red box.", set()),
    ("No smoke, just a puddle on the floor.", {"water"}), ("There's water on the floor and no smoke.", {"water"}),
    ("There is no fire, but there is broken glass.", {"glass"}), ("A water bottle on a table.", set()),
    ("A person is lying on the floor.", {"person"}), ("A child lying in a crib.", set()), ("A person standing by the door.", set()),
    ("", set()), (None, set()),
])
def test_what_the_camera_really_saw(said, seen):
    assert seen_in(said) == seen


ALL_SEEN = [set(), {"fire"}, {"person"}, {"water"}, {"glass"}, {"fire", "person", "water", "glass"}]
RANK = ["", "you", "soon", "now", "urgent"]


@pytest.mark.parametrize("kind", list(KINDS) + ["other", "unsure"])
def test_the_camera_can_only_add(kind):
    """Whatever the picture shows, the sound's own warning stays and it never gets less urgent."""
    _, level, todo = KINDS.get(kind, ((), "", ""))
    for seen in ALL_SEEN:
        said, now = what_to_do(kind, seen)
        assert RANK.index(now) >= RANK.index(level)
        if level in ("urgent", "now") and not ("person" in seen and kind in ("help", "breath")):
            assert todo in said, (kind, seen)
        if kind == "smoke":
            assert (said, now) == (todo, level)
        elif "fire" in seen:
            assert now == "urgent" and said.startswith("The camera may see fire or smoke.") and "get out now" in said


def test_a_calm_picture_never_softens_a_smoke_alarm():
    said = "I can see a white wall. There is no smoke and no fire."
    a, blind = (alert_for(report("Smoke detector, smoke alarm", camera=c)) for c in (said, None))
    assert (a["todo"], a["level"]) == (blind["todo"], blind["level"]) == ("Get out now. Get help once you're outside.", "urgent")


def test_the_camera_changes_the_advice():
    leak = report("Drip", metres=3.0, camera="A blue puddle is on the floor.")
    assert alert_for(leak)["todo"] == "Check for a leak. Turn the water off if it's safe to. The camera may see water, so keep clear of it near plugs or cords."
    bell = report("Doorbell", metres=3.0, camera="There are flames on the stove.")
    assert alert_for(bell)["level"] == "urgent"
    assert message_for(bell, "r", picture=True, practice=False)["body"] == \
        "The camera may see fire or smoke. If there's a fire, get out now. Get help once you're outside. Tap to see the picture."
    unclear = report("Chewing, mastication", score=0.05, metres=3.0, camera="A person is lying on the floor.")
    a = alert_for(unclear)
    assert a["sure"] == "no" and a["level"] == "now" and a["todo"].startswith("The camera may see someone on the floor.")
    assert message_for(unclear, "r", picture=True, practice=False)["body"].startswith("It isn't sure what. The camera may see")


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
