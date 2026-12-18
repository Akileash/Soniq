"""Draw the box-side path plan as a top-down SVG (no extra packages).

The bearing behind this path comes from SYNTHETIC 16-mic audio. Obstacle footprints come from
the Cyberwave scene layout (soniq/scene.py), not from a sensor. Usage:
    python scripts/plot_path_svg.py [srp|loudness] [out.svg]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from soniq import scene  # noqa: E402

use = sys.argv[1] if len(sys.argv) > 1 else "srp"
out = sys.argv[2] if len(sys.argv) > 2 else "images/dec17-path-plan-topdown.svg"
root = os.path.join(os.path.dirname(__file__), "..")
path = json.load(open(os.path.join(root, "paths", f"soniq_path_{use}.json")))["path"]
cfg = scene._CFG
start = cfg["scene"].get("rover_start_xy", [-2.0, 0.0])
speaker = cfg["scene"]["speaker_xy"]

X0, X1, Y0, Y1 = -3.1, 3.2, -1.3, 1.5
W = 900
S = W / (X1 - X0)
H = int((Y1 - Y0) * S) + 70


def tx(x, y):
    return (x - X0) * S, (Y1 - y) * S


def poly(ob):
    c = np.array(ob["center_xy"], float)
    if ob["shape"] == "circle":
        x, y = tx(*c)
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{ob["radius_m"]*S:.1f}"'
    hx, hy = np.array(ob["size_xy"], float) / 2
    a = np.radians(ob.get("yaw_deg", 0.0))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = [c + R @ np.array(v) for v in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]]
    return '<polygon points="' + " ".join("%.1f,%.1f" % tx(*p) for p in pts) + '"'


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="13">',
       f'<rect width="{W}" height="{H}" fill="white"/>']
order = sorted(scene.OBSTACLES, key=lambda o: o.get("kind") != "floor_marker")
for ob in order:
    marker = ob.get("kind") == "floor_marker"
    fill = "#9cc9f0" if marker else ("#c9c9c9" if not ob.get("sink_zone") else "#b7b0a6")
    svg.append(poly(ob) + f' fill="{fill}" stroke="#555" stroke-width="1"/>')
    x, y = tx(*ob["center_xy"])
    label = ob["name"].split(" (")[0]
    if "Island" in label:
        y = tx(0, ob["center_xy"][1] + ob["size_xy"][1] / 2)[1] + 18
    if marker:
        label = "Puddle"
        y = tx(0, ob["center_xy"][1] + ob["size_xy"][0] / 2 + 0.25)[1] + 6
    if "Door" in label or "Pipe" in label:
        continue
    svg.append(f'<text x="{x:.1f}" y="{y-6:.1f}" text-anchor="middle" fill="#222">{label}</text>')
pts = [(p["x"], p["y"]) for p in path]
full = [tuple(start)] + pts
# rover footprint swept along the path (0.25 m radius)
d = " ".join(("M" if i == 0 else "L") + "%.1f,%.1f" % tx(*p) for i, p in enumerate(full))
svg.append(f'<path d="{d}" fill="none" stroke="#f3b23a" stroke-opacity="0.35" stroke-width="{2*scene.ROVER_R*S:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
svg.append(f'<path d="{d}" fill="none" stroke="#d2691e" stroke-width="2.5"/>')
for p in full:
    x, y = tx(*p)
    svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#d2691e"/>')
x, y = tx(*start); svg.append(f'<text x="{x:.1f}" y="{y+22:.1f}" text-anchor="middle">rover start (dock)</text>')
x, y = tx(*speaker); svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#7b2cbf"/><text x="{x+10:.1f}" y="{y+18:.1f}">sound (speaker)</text>')
x, y = tx(*pts[-1]); svg.append(f'<text x="{x-10:.1f}" y="{y+30:.1f}" text-anchor="end">stop ({pts[-1][0]:.3f}, {pts[-1][1]:.3f})</text>')
svg.append(f'<text x="10" y="{H-40}" font-weight="bold">Box-side path plan ({use}), z {path[0]["z"]}: bearing from SYNTHETIC 16-mic audio</text>')
svg.append(f'<text x="10" y="{H-20}">Orange band = 0.25 m rover radius. Footprints from the scene layout, not sensed. Puddle (blue) needs 0.15 m.</text>')
svg.append("</svg>")
open(os.path.join(root, out), "w").write("\n".join(svg))
print("wrote", out)
