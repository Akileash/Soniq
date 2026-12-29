"""Rules vs RL on the same tester homes, measured with the full pipeline (rendered 16-mic audio, SRP-PHAT, YAMNet).
SYNTHETIC hearing. "Found" means it stopped within 0.8 m of the sound, or within 1.6 m when it kept
off the floor by a water sound. Homes, spots and sounds here are never used in training (home numbers start at 1,000,000).
  python3 training/evaluate.py --planner rules|rules+focus|rl --cases 200 [--first 1000000] [--home soniq] > out.json"""
import argparse, json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("NUMBA_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
NAMES = ["slow_leak", "burst_pipe", "fire_alarm", "crying_baby"]
_namer = None


def one(job):
    global _namer
    from soniq.backends.tester import TesterHome, make_case
    from soniq.brain import Brain
    from soniq.classify import SoundNamer
    from soniq.search import WATERSIDE_M
    seed, planner, home = job
    _namer = _namer or SoundNamer(os.path.join(ROOT, "models", "yamnet.tflite"))
    scene = None
    if home == "soniq":
        with open(os.path.join(ROOT, "scenes", "soniq_home.json")) as f:
            scene = json.load(f)
    case = make_case(seed, NAMES[seed % 4], scene=scene)
    h = TesterHome(case, seed=seed)
    kw = {"rules": {"planner": "rules"}, "rules+focus": {"planner": "rules", "focus": True}, "rl": {"planner": "rl"}}[planner]
    t0 = time.time()
    row = dict(case["case"])
    try:
        r = Brain(h, h.plan, namer=_namer, log=lambda m: None, **kw).run()
    except RuntimeError as e:  # the offline home refuses any drive that would hit something
        return {**row, "error": str(e), "collision": "hits something" in str(e), "found": False, "aimed": False, "stops": None, "metres": round(h.travelled, 2)}
    if not r.track:
        return {**row, "found": False, "aimed": False, "not_heard": True, "stops": 0, "metres": 0.0, "collision": False}
    stops = sum(1 for t in r.track if t["kind"] != "via") - 1
    dist = float(np.linalg.norm(np.asarray(r.end) - h.source))
    at = np.asarray(r.looked_from or r.end); view = h.source - at
    aim = abs(float((np.degrees(np.arctan2(view[1], view[0]) - h.heading) + 180) % 360 - 180))
    return {**row, "found": bool(dist <= (WATERSIDE_M if r.kept_off_water else 0.8) and not h.plan.walls_crossed(r.end, h.source)), "dist": round(dist, 2), "kept_off_water": r.kept_off_water,
            "aimed": bool(aim <= 25 and np.linalg.norm(view) <= 1.8 and not h.plan.walls_crossed(at, h.source)),
            "stops": stops, "metres": r.metres, "label": r.label, "stopped_because": r.stopped_because, "collision": False,
            "fallback": getattr(r, "planner_note", ""), "wall_s": round(time.time() - t0, 1)}


def summary(rows):
    n = len(rows); ok = [r for r in rows if r["found"]]
    med = lambda k, rs: float(np.median([r[k] for r in rs])) if rs else None
    return {"runs": n, "found": len(ok), "aimed": sum(r["aimed"] for r in rows), "found_and_aimed": sum(r["found"] and r["aimed"] for r in rows),
            "collisions": sum(r["collision"] for r in rows), "median_stops_when_found": med("stops", ok), "median_metres_when_found": med("metres", ok),
            "mean_stops_all": float(np.mean([r["stops"] or 0 for r in rows])), "mean_metres_all": round(float(np.mean([r["metres"] for r in rows])), 2)}


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--planner", default="rules"); a.add_argument("--cases", type=int, default=200)
    a.add_argument("--first", type=int, default=1_000_000); a.add_argument("--home", default="random"); a.add_argument("--workers", type=int, default=4)
    a = a.parse_args()
    with Pool(a.workers) as p:
        rows = list(p.imap(one, [(a.first + i, a.planner, a.home) for i in range(a.cases)], chunksize=2))
    out = {"planner": a.planner, "home": a.home, "note": "offline, synthetic hearing", "all": summary(rows)}
    for key in ("second_sound", "stop_go"):
        for v in (False, True):
            out[f"{key}={v}"] = summary([r for r in rows if r[key] == v])
    out["shut_doors>0"] = summary([r for r in rows if r["shut_doors"]]); out["rooms>=4"] = summary([r for r in rows if r["rooms"] >= 4])
    print(json.dumps({**out, "rows": rows}, indent=1))
    print(json.dumps(out["all"]), file=sys.stderr)
