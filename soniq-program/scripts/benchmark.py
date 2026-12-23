"""Offline benchmark: 8 runs per test sound in the offline home (SYNTHETIC hearing).
python3 scripts/benchmark.py [--loudness-only] > docs/offline-benchmark-<method>.json"""
import json, os, sys, statistics as st
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from soniq.backends.offline import OfflineHome
from soniq.brain import Brain
from soniq.classify import SoundNamer

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
array = "--loudness-only" not in sys.argv
namer = SoundNamer(os.path.join(ROOT, "models", "yamnet.tflite"))
out = {"method": "direction (16-mic SRP-PHAT) + loudness" if array else "loudness gradient",
       "found": "stopped within 0.3 m of the closest spot the rover can reach (the baby is inside a crib, the leak inside a cabinet)"}
for snd in ["fire_alarm", "burst_pipe", "slow_leak", "crying_baby"]:
    rows = []
    for seed in range(8):
        h = OfflineHome(SCENE, snd, seed=seed)
        reach = float(np.linalg.norm(np.asarray(h.plan.nearest_free(tuple(h.source))) - h.source))
        r = Brain(h, h.plan, namer=namer, log=lambda m: None, use_array=array).run()
        stops = sum(1 for t in r.track if t["kind"] != "via") - 1
        dist = float(np.linalg.norm(np.asarray(r.end) - h.source))
        rows.append({"seed": seed, "dist": round(dist, 2), "closest_reachable": round(reach, 2), "extra": round(dist - reach, 2),
                     "stops": stops, "moves": r.moves, "metres": r.metres, "label": r.label})
    out[snd] = {"found": sum(x["extra"] <= 0.3 for x in rows), "runs": len(rows),
                "median_dist": st.median(x["dist"] for x in rows), "median_extra": st.median(x["extra"] for x in rows), "median_stops": st.median(x["stops"] for x in rows),
                "median_metres": st.median(x["metres"] for x in rows),
                "labels": sorted({x["label"] for x in rows}), "rows": rows}
    print(snd, out[snd]["found"], out[snd]["median_dist"], out[snd]["median_extra"], out[snd]["median_stops"], out[snd]["median_metres"], out[snd]["labels"], file=sys.stderr)
print(json.dumps(out, indent=1))
