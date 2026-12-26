"""What the camera model is asked, and what of its answer goes in the alert."""
import pytest

from soniq.brain import Report, drop_all_clear, look_prompt


def test_the_sound_is_a_hint_and_not_a_fact():
    sure = look_prompt(Report(heard=[{"name": "Beep, bleep", "score": 0.6}, {"name": "Smoke detector, smoke alarm", "score": 0.54}]))
    assert "Smoke detector, smoke alarm; or Beep, bleep. It is fairly sure" in sure
    assert "never say something is there because of the sound's name" in sure and "I can't see what's making the sound" in sure
    assert "not very sure" in look_prompt(Report(heard=[{"name": "Drip", "score": 0.14}]))


@pytest.mark.parametrize("heard", [[], [{"name": "Chewing, mastication", "score": 0.06}]])
def test_an_unclear_sound_is_not_named(heard):
    asked = look_prompt(Report(heard=heard))
    assert "couldn't tell what kind of sound" in asked and "Chewing" not in asked


@pytest.mark.parametrize("said,kept", [
    # the real answers from the Dec 24 2026 test
    ("Directly ahead is a dark doorway, with a small red indicator near the top. Nothing looks wrong or unsafe\u2014no water, smoke, fire, or people in distress visible.",
     "Directly ahead is a dark doorway, with a small red indicator near the top."),
    ("There is a vertical metal pole. Nothing looks wrong or unsafe (no water, smoke, fire, or people in view).", "There is a vertical metal pole."),
    ("It looks like a railing, and I see nothing wrong or unsafe like water, smoke, fire, or a person in distress.", "It looks like a railing."),
    # never lose the part that matters
    ("There is nothing unusual about the wall, but water covers the floor.", "Water covers the floor."),
    ("Nothing looks wrong except a puddle on the floor.", "A puddle on the floor."),
    ("A crib is ahead and everything looks fine.", "A crib is ahead."),
    ("The floor is wet and unsafe. The door is normal.", "The floor is wet and unsafe. The door is normal."),
    ("I can't see what's making the sound. A white box is in the middle.", "I can't see what's making the sound. A white box is in the middle."),
    ("Nothing looks wrong.", None), (None, None), ("", ""),
])
def test_no_all_clear_in_the_alert(said, kept):
    assert drop_all_clear(said) == kept
