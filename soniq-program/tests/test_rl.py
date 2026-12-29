"""The learned planner (SONIQ_PLANNER=rl): only hears what Soniq hears, never drives into things, and the rules stand by."""
import json
import os

import numpy as np
import pytest

from soniq.array import Bearing, triangulate
from soniq.backends.offline import OfflineHome
from soniq.backends.tester import TesterHome, acoustics, make_case, make_layout
from soniq.brain import Brain
from soniq.rl.core import crossing
from soniq.rl.policy import Policy
from soniq.scene import FloorPlan

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")


def quiet(m):
    return None


def test_the_learned_planner_is_the_default(monkeypatch):
    monkeypatch.delenv("SONIQ_PLANNER", raising=False)
    home = OfflineHome(SCENE, "fire_alarm", seed=0)
    assert Brain(home, home.plan, log=quiet).planner == "rl"
    monkeypatch.setenv("SONIQ_PLANNER", "rules")
    assert Brain(home, home.plan, log=quiet).planner == "rules"
    monkeypatch.setenv("SONIQ_PLANNER", "magic")
    with pytest.raises(ValueError):
        Brain(home, home.plan, log=quiet)


@pytest.mark.parametrize("sound", ["fire_alarm", "crying_baby"])
def test_learned_planner_runs_the_whole_loop(sound):
    home = OfflineHome(SCENE, sound, seed=3)
    rep = Brain(home, home.plan, log=quiet, planner="rl").run()
    assert rep.planner == "rl" and rep.planner_note and rep.heard and rep.looked_from
    assert np.linalg.norm(np.asarray(rep.end) - home.source) < 0.8


def test_policy_never_sees_the_true_position():
    """Same hearings, sound moved elsewhere: exactly the same scores. The policy has no other way in."""
    plan = FloorPlan.load(SCENE)
    rng = np.random.default_rng(0)
    heard = [(-2.0, 0.0, -40.0, Bearing(20.0, 0.8, rng.random(360)), 0.9), (-1.0, 0.4, -36.0, Bearing(10.0, 0.7, rng.random(360)), 0.9)]
    p = Policy()
    a = p.rank(plan, heard, -60.0)[1]
    plan.test_sounds = {"x": (3.0, 1.0)}
    assert np.array_equal(a, p.rank(plan, heard, -60.0)[1])
    import inspect
    from soniq.rl import core, policy, search
    for m in (core, policy, search):
        assert not any(w in inspect.getsource(m) for w in (".source", "test_sounds", "dsrc", "priv"))


def test_every_spot_it_can_pick_is_free():
    plan = FloorPlan.load(SCENE)
    heard = [(-2.0, 0.0, -40.0, Bearing(20.0, 0.8, np.ones(360)), 0.9)]
    spots, score = Policy().rank(plan, heard, -60.0)
    ok = np.isfinite(score)
    assert ok.sum() > 20 and all(plan.free(s) for s in spots[ok][2:])


def test_rules_take_over_when_it_gets_stuck():
    class Dithers(Policy):
        def scores(self, pair, cand, glob, mask):
            s = np.where(mask, 0.0, -np.inf)
            s[1] = 1.0  # listens here for ever
            return s

    from soniq.rl import search as rl_search
    home = OfflineHome(SCENE, "fire_alarm", seed=0)
    real = rl_search.Policy
    rl_search.Policy = Dithers
    try:
        rep = Brain(home, home.plan, log=quiet, planner="rl").run()
    finally:
        rl_search.Policy = real
    assert rep.planner_note.startswith("rules took over")
    assert np.linalg.norm(np.asarray(rep.end) - home.source) < 0.8


def test_crossing_matches_the_sound_map():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(2, 8))
        src = rng.uniform(-3, 3, 2)
        x, y = rng.uniform(-4, 4, (2, n))
        deg = np.degrees(np.arctan2(src[1] - y, src[0] - x)) % 360 + rng.normal(0, 4, n)
        db, conf = rng.uniform(-50, -20, n), rng.uniform(0.2, 0.9, n)
        want = triangulate([dict(x=x[i], y=y[i], db=db[i], bearing=deg[i], confidence=conf[i]) for i in range(n)])
        ok, ex, ey, spread, used = crossing(x, y, db, deg, conf, n, np.zeros((0, 2)))
        assert ok == (want is not None)
        if ok:
            assert abs(ex - want["x"]) < 0.02 and abs(ey - want["y"]) < 0.02 and abs(spread - want["spread_m"]) < 0.02 and used == want["used"]


def test_tester_homes_are_fair():
    for seed in range(9000, 9012):
        c = make_case(seed, "slow_leak")
        assert c == make_case(seed, "slow_leak")  # repeatable
        home = TesterHome(c, seed=seed)
        assert home.plan.free(home.plan.start)
        near = np.asarray(home.plan.nearest_free(tuple(home.source)))
        assert np.linalg.norm(near - home.source) < 0.8


def test_shut_door_leaks_sound_but_blocks_the_way():
    for seed in range(9000, 9100):
        s = make_layout(seed)
        if s["shut_doors"]:
            break
    at = np.array(next(iter(s["shut_doors"].values())))
    box = s["walls"][next(iter(s["shut_doors"]))]
    out = np.array([0.5, 0.0]) if box[2] - box[0] < 0.2 else np.array([0.0, 0.5])
    straight = acoustics(s, at + out).paths(at - out)[0]
    assert straight[1] == pytest.approx(0.0 - 5.0)
    path = "/tmp/shut.json"
    with open(path, "w") as f:
        json.dump(s, f)
    assert not FloorPlan.load(path).segment_free(at + out, at - out)


def test_a_hum_does_not_pass_for_the_sound():
    """Focused hearing: next to the hum while the sound pauses, almost none of it is the new sound; next to the sound, most is."""
    from soniq.rl.timbre import bands, focus

    near_hum, near_sound = [], []
    for seed in range(9100, 9112):
        home = TesterHome(make_case(seed, ["slow_leak", "burst_pipe", "crying_baby"][seed % 3], second=True, stop_go=False), seed=seed)
        room = np.mean([bands(home.listen(4.0)) for _ in range(3)], axis=0)
        new = np.maximum(bands(home.listen(4.0)) - room, 1e-3 * room)
        home.pos = np.array(home.plan.nearest_free(tuple(home.source)))
        near_sound.append(focus(home.listen_array(4.0), room, new)[0])
        home.pos, home.gain_db = np.array(home.plan.nearest_free(tuple(home.scene["second_sound"]["position"]))), -90.0
        near_hum.append(focus(home.listen_array(4.0), room, new)[0])
    assert np.median(near_sound) > 0.8 and np.median(near_hum) < 0.2


def test_only_stops_where_it_heard_the_new_sound():
    plan = FloorPlan.load(SCENE)
    b = Bearing(20.0, 0.8, np.ones(360))
    assert not np.isfinite(Policy().rank(plan, [(-2.0, 0.0, -30.0, b, 0.05)], -60.0)[1][0])
    assert np.isfinite(Policy().rank(plan, [(-2.0, 0.0, -30.0, b, 0.9)], -60.0)[1][0])
