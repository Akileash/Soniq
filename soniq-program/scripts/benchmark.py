"""Offline benchmark: 8 runs per test sound in the offline home (SYNTHETIC hearing).
python3 scripts/benchmark.py [--rl | --loudness-only] [sound ...] > docs/offline-benchmark-<method>.json"""
import json, os, sys, statistics as st
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from soniq.backends.offline import OfflineHome
from soniq.brain import Brain
from soniq.classify import SoundNamer
from soniq.search import WATERSIDE_M

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
array = "--loudness-only" not in sys.argv
planner = "rl" if "--rl" in sys.argv else "rules"  # the numbers in the README are the hand-written rules
namer = SoundNamer(os.path.join(ROOT, "models", "yamnet.tflite"))
out = {"method": "direction (16-mic SRP-PHAT) + loudness" if array else "loudness gradient", "planner": planner,
       "found": "stopped within 0.8 m of the sound, or at the water's edge within 1.6 m of a sound that has a puddle around it, with no wall in between",
       "driest": "the smallest distance between the rover's edge and any puddle, over the whole drive (cm)",
       "pictured": "the camera then faced within 25 degrees of the sound, from under 1.8 m, with no wall in between"}
for snd in [a for a in sys.argv[1:] if not a.startswith("-")] or ["fire_alarm", "burst_pipe", "slow_leak", "crying_baby"]:
    rows = []
    for seed in range(8):
        h = OfflineHome(SCENE, snd, seed=seed)
        reach = float(np.linalg.norm(np.asarray(h.plan.nearest_free(tuple(h.source))) - h.source))
        way, go = [np.array(h.pos)], h.go
        h.go = lambda p: (go(p), way.append(np.array(h.pos)))[0]
        r = Brain(h, h.plan, namer=namer, log=lambda m: None, use_array=array, planner=planner).run()
        stops = sum(1 for t in r.track if t["kind"] != "via") - 1
        dist = float(np.linalg.norm(np.asarray(r.end) - h.source))
        at = r.looked_from or r.end
        view = h.source - np.asarray(at)
        aim = abs(float((np.degrees(np.arctan2(view[1], view[0]) - h.heading) + 180) % 360 - 180))
        ok = bool(dist <= (WATERSIDE_M if r.kept_off_water else 0.8) and not h.plan.walls_crossed(r.end, h.source))
        seen = bool(aim <= 25 and np.linalg.norm(view) <= 1.8 and not h.plan.walls_crossed(at, h.source))
        dry = min((h.plan.water_gap(a + (b - a) * t) for a, b in zip(way, way[1:]) for t in np.linspace(0, 1, 60)), default=9.0) - h.plan.body
        rows.append({"driest_cm": round(100 * dry), "found": ok, "pictured": seen, "aim_off_deg": round(aim, 1), "picture_from_m": round(float(np.linalg.norm(view)), 2),
                     "seed": seed, "dist": round(dist, 2), "closest_reachable": round(reach, 2), "extra": round(dist - reach, 2),
                     "stops": stops, "moves": r.moves, "metres": r.metres, "label": r.label})
    out[snd] = {"found": sum(x["found"] for x in rows), "pictured": sum(x["pictured"] for x in rows), "runs": len(rows),
                "driest_cm": min(x["driest_cm"] for x in rows),
                "median_dist": st.median(x["dist"] for x in rows), "median_extra": st.median(x["extra"] for x in rows), "median_stops": st.median(x["stops"] for x in rows),
                "median_metres": st.median(x["metres"] for x in rows),
                "labels": sorted({x["label"] for x in rows}), "rows": rows}
    print(snd, out[snd]["found"], out[snd]["median_dist"], out[snd]["median_extra"], out[snd]["median_stops"], out[snd]["median_metres"], out[snd]["labels"], file=sys.stderr)
print(json.dumps(out, indent=1))
