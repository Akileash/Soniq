"""Starting by itself, picking a sound in the settings and Reset, with a stand-in for Cyberwave's sim status."""
import threading
import time

import pytest

from soniq.live import Hub

SOUNDS = {"slow_leak": {}, "fire_alarm": {}}


class FakeWatch:
    def __init__(self):
        self.state, self.on, self.played = ("sim-1", "running"), [], []

    def sim(self):
        return self.state

    def playing(self):
        return list(self.on)

    def play(self, sound):
        self.played.append(sound)
        self.on = [sound]


@pytest.fixture()
def hub(tmp_path):
    h = Hub(mode="cyberwave", runs_dir=str(tmp_path), scene_path="", make_robot=None, plan=None, save=None,
            sounds=SOUNDS, needs_sound=True, place="test")
    h.watch, h.runs, h.homes, h.finish = FakeWatch(), [], [], threading.Event()
    h.last_client = time.time()

    def run(sound):
        h.runs.append(sound)
        while not h.finish.wait(0.01):
            if h.stop_flag.is_set():
                return h._bump(phase="stopped")
        h._bump(phase="found")
    h._run = run
    h.go_home = lambda: h.homes.append(1)
    yield h
    h.finish.set()


def settle(h):
    h.finish.set()
    h.thread.join(2)
    h.finish.clear()


def until(ok):
    end = time.time() + 3
    while not ok() and time.time() < end:
        time.sleep(0.01)
    assert ok()


def test_goes_once_when_a_sound_starts(hub):
    hub.tick()
    assert hub.runs == []  # nothing is playing
    hub.watch.on = ["fire_alarm"]
    hub.tick(); hub.tick()
    assert hub.runs == ["fire_alarm"]
    settle(hub)
    hub.tick()
    assert hub.runs == ["fire_alarm"]  # still the same alarm
    hub.watch.on = []
    hub.tick()
    hub.watch.on = ["fire_alarm"]
    hub.tick()
    assert hub.runs == ["fire_alarm"] * 2  # it went quiet and started again


def test_waits_for_the_sim_and_an_open_app(hub):
    hub.watch.on, hub.watch.state = ["slow_leak"], ("sim-1", "loading")
    hub.tick()
    assert hub.runs == []
    hub.watch.state, hub.last_client = ("sim-1", "running"), time.time() - 60
    hub.tick()
    assert hub.runs == []
    hub.last_client = time.time()
    hub.tick()
    assert hub.runs == ["slow_leak"]
    settle(hub)
    hub.watch.state = ("sim-2", "running")  # restarted sim: a new take
    hub.tick()
    assert hub.runs == ["slow_leak"] * 2


def test_switches_to_a_new_sound_mid_run(hub):
    hub.watch.on = ["slow_leak"]
    hub.tick()
    hub.watch.on = ["fire_alarm"]
    hub.tick()
    hub.thread.join(2)
    hub.tick()
    assert hub.runs == ["slow_leak", "fire_alarm"]


def test_pick_switches_the_speaker_and_goes_once(hub):
    assert not hub.pick("nope")[0]
    hub.pick("fire_alarm")
    until(lambda: hub.runs == ["fire_alarm"] and not hub.switching.locked())
    assert hub.watch.played == ["fire_alarm"]
    hub.tick()
    settle(hub)
    hub.tick()
    assert hub.runs == ["fire_alarm"]


def test_reset_stops_and_drives_home_then_waits(hub):
    hub.watch.on = ["fire_alarm"]
    hub.tick()
    hub.reset()
    until(lambda: hub.homes and not hub.switching.locked())
    assert hub.s["phase"] == "idle" and not hub.busy()
    hub.tick()
    assert hub.runs == ["fire_alarm"]  # waits for the next sound
