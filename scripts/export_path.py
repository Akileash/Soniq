#!/usr/bin/env python3
"""Compute the Soniq search path on the box and export it as the run param 'path'
for the Cyberwave workflow "Soniq Loudness Gradient Search".

ALL POINTS COME FROM SYNTHETIC 16-MIC AUDIO generated on the box from the scene geometry,
not from Cyberwave sim audio (the cloud sim only provides one mono mic stream).

The path stops before the sink keep-out (island, cabinet doors, drain pipe, puddle): the last
step heads straight at the sound and stops search.arrival_standoff_m short of it. Points use
z = scene.path_z_m (0.06, the height Cyberwave's drive holds the rover at while driving).
The script checks every point and segment against the scene keep-outs and refuses to write a
path that breaks one.

Usage (from the repo root):
  python scripts/export_path.py            # SRP-PHAT bearings -> paths/soniq_path_srp.json
  python scripts/export_path.py loudness   # positional loudness-gradient bearings
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from soniq.config import load_config
from soniq.loudness_gradient import navigate, SPEAKER, START
from soniq import scene
import numpy as np


def main(argv):
    cfg = load_config()
    use = argv[1] if len(argv) > 1 else cfg["search"]["bearing_source"]
    if use not in ("srp", "loudness"):
        raise SystemExit("bearing source must be 'srp' or 'loudness'")
    s = cfg["search"]
    path, log = navigate(step=s["step_m"], stop_dist=s["stop_dist_m"], snr_db=s["snr_db"],
                         max_iter=s["max_iter"], seed=s["seed"], use=use,
                         standoff=s.get("arrival_standoff_m", 0.3))
    z = cfg["scene"]["path_z_m"]
    pts = [{"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "z": z} for p in path[1:]]
    if not pts:
        raise SystemExit("search produced no moves; nothing to export")
    report = scene.clearance_report([START] + [np.array([q["x"], q["y"]]) for q in pts])
    bad = {k: v for k, v in report.items() if v[0] < v[1] - 1e-9}
    if not all(scene.in_room(np.array([q["x"], q["y"]])) for q in pts):
        bad["room walls"] = (0.0, scene.ROVER_R, None)
    if bad:
        for k, (d, req, w) in bad.items():
            print(f"  too close: {k}: {d:.3f} m (needs {req:.2f} m)")
        raise SystemExit("path breaks a scene keep-out; not written")
    out_dir = os.path.join(ROOT, "paths")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"soniq_path_{use}.json")
    with open(out_path, "w") as f:
        json.dump({"path": pts}, f, indent=1)
    end = path[-1]
    stop = [row[0] for row in log if len(row) == 1]
    print(f"SYNTHETIC audio. bearing source: {use}")
    print(f"{len(pts)} points, ends ({end[0]:+.2f}, {end[1]:+.2f}), "
          f"{np.linalg.norm(SPEAKER - end):.2f} m from the speaker")
    for line in stop:
        print(" ", line)
    print(f"z {z} m on every point (Cyberwave's drive holds the rover base at 0.06 while driving)")
    print("closest approach (rover centre to footprint edge, needed in brackets):")
    for k, (d, req, _) in report.items():
        print(f"  {k}: {d:.3f} m ({req:.2f})")
    print(f"wrote {os.path.relpath(out_path, ROOT)}")
    print("Paste the path list from that file as the workflow run param 'path'.")


if __name__ == "__main__":
    main(sys.argv)
