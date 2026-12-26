import numpy as np
from soniq.scene import FloorPlan
from soniq.search import LoudnessSearch

PLAN = FloorPlan(bounds=(-3, -3, 3, 3), obstacles={"box": (-0.5, -0.5, 0.5, 0.5)}, walls={}, radius=0.2, start=(-2, 0))


def run(src, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    pos = {"p": np.array(PLAN.start, float)}
    def go(t):
        assert PLAN.free(t), f"drove into something at {t}"
        pos["p"] = np.asarray(t, float); return tuple(pos["p"])
    def listen():
        r = max(0.25, np.linalg.norm(pos["p"] - src))
        return -20 * np.log10(r) + rng.normal(0, noise)
    return LoudnessSearch(PLAN, go, listen).run(PLAN.start)


def test_finds_source_around_obstacle():
    src = np.array([2.0, 0.0])  # straight line from the start goes through the box
    res = run(src)
    assert np.linalg.norm(np.asarray(res.end.position) - src) < 0.4


def test_never_drives_into_obstacles_with_noise():
    for seed in range(3):
        res = run(np.array([2.0, 1.0]), noise=0.3, seed=seed)
        assert all(PLAN.free(s.position) for s in res.track)


def test_plan_goes_around():
    path = PLAN.plan((-1.5, 0.0), (1.5, 0.0))
    assert path and all(PLAN.free(p) for p in path)


def test_srp_phat_finds_the_direction():
    import numpy as np
    from soniq.array import plane_wave, srp_phat

    rng = np.random.default_rng(3)
    t = np.arange(16000) / 16000
    sig = np.sin(2 * np.pi * 900 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + rng.normal(0, 0.3, len(t))
    for true in (0, 63, 150, 222, 300):
        for heading in (0.0, 1.2):
            x = plane_wave(sig, true, heading) + rng.normal(0, 0.05, (16, len(t)))
            b = srp_phat(x, heading)
            assert abs((b.deg - true + 180) % 360 - 180) <= 3
            assert b.confidence > 0.5
