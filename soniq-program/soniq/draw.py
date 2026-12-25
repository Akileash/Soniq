"""A clean top-down picture of a Soniq run (SVG, no plotting library needed)."""
from __future__ import annotations

from typing import Optional

from .scene import FloorPlan

INK, MUTE, LINE, ACCENT, PAPER = "#111111", "#737373", "#E5E5E5", "#2563EB", "#FAFAFA"


def run_svg(plan: FloorPlan, report: dict, source: Optional[tuple] = None, title: str = "", px: int = 90) -> str:
    bx0, by0, bx1, by1 = plan.bounds
    W, H = (bx1 - bx0) * px, (by1 - by0) * px
    pad, head = 24, 56
    X = lambda x: pad + (x - bx0) * px
    Y = lambda y: head + pad + (by1 - y) * px
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W + 2 * pad:.0f} {H + 2 * pad + head + 36:.0f}" '
           f'font-family="Geist, Inter, -apple-system, Segoe UI, sans-serif">',
           f'<rect width="100%" height="100%" fill="{PAPER}"/>',
           f'<text x="{pad}" y="34" font-size="20" font-weight="600" fill="{INK}">{_esc(title or report.get("headline", "Soniq run"))}</text>',
           f'<rect x="{X(bx0)}" y="{Y(by1)}" width="{W}" height="{H}" rx="10" fill="#FFFFFF" stroke="{LINE}" stroke-width="2"/>']
    for (x0, y0, x1, y1) in plan.obstacles.values():
        out.append(f'<rect x="{X(x0):.1f}" y="{Y(y1):.1f}" width="{(x1 - x0) * px:.1f}" height="{(y1 - y0) * px:.1f}" rx="3" fill="#F4F4F5" stroke="{LINE}"/>')
    for (x0, y0, x1, y1) in plan.walls.values():
        out.append(f'<rect x="{X(x0):.1f}" y="{Y(y1):.1f}" width="{(x1 - x0) * px:.1f}" height="{(y1 - y0) * px:.1f}" fill="#D4D4D8"/>')
    for (x, y, r) in plan.water.values():
        out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{r * px:.1f}" fill="#BFDBFE"/>')
    tr = report.get("track", [])
    for p in tr:  # where the 16-mic array heard it from at each stop
        if p.get("bearing") is not None:
            import math
            a = math.radians(p["bearing"])
            L = 0.42 * px
            x0, y0 = X(p["x"]), Y(p["y"])
            x1, y1 = x0 + L * math.cos(a), y0 - L * math.sin(a)
            op = 0.35 + 0.55 * float(p.get("confidence") or 0)
            out.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#16A34A" stroke-width="2.2" stroke-linecap="round" opacity="{op:.2f}"/>')
            out.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="2.6" fill="#16A34A" opacity="{op:.2f}"/>')
    if tr:
        pts = " ".join(f"{X(p['x']):.1f},{Y(p['y']):.1f}" for p in tr)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" opacity=".85"/>')
        for p in tr:
            if p["kind"] == "probe":
                out.append(f'<circle cx="{X(p["x"]):.1f}" cy="{Y(p["y"]):.1f}" r="2.5" fill="{MUTE}"/>')
        s, e = tr[0], tr[-1]
        out.append(f'<circle cx="{X(s["x"]):.1f}" cy="{Y(s["y"]):.1f}" r="7" fill="#FFFFFF" stroke="{INK}" stroke-width="2.5"/>')
        out.append(f'<circle cx="{X(e["x"]):.1f}" cy="{Y(e["y"]):.1f}" r="8" fill="{INK}"/>')
    est = report.get("estimate")
    if est:  # where the heard directions cross
        r = max(9, min(40, est.get("spread_m", 0.1) * px * 1.5))
        out.append(f'<circle cx="{X(est["x"]):.1f}" cy="{Y(est["y"]):.1f}" r="{r:.1f}" fill="#B45309" fill-opacity=".10" stroke="#B45309" stroke-width="1.6" stroke-dasharray="4 3"/>')
    if source is not None:
        sx, sy = X(source[0]), Y(source[1])
        for r, o in ((26, .10), (16, .18)):
            out.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r}" fill="{ACCENT}" opacity="{o}"/>')
        out.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5" fill="{ACCENT}"/>')
    heard = ", ".join(f"{h['name']} {h['score']:.2f}" for h in report.get("heard", [])[:2]) or "no label"
    stops = sum(1 for p in tr if p.get("kind") != "via") - 1
    foot = (f"Heard: {heard}  ·  {report.get('metres', 0):.1f} m, {stops} stops  ·  "
            f"{report.get('level_end_db', 0) - report.get('level_start_db', 0):+.1f} dB"
            + ("  ·  green: direction heard by the 16-mic array (synthetic)  ·  amber ring: where they cross" if any(p.get("bearing") is not None for p in tr) else ""))
    out.append(f'<text x="{pad}" y="{H + 2 * pad + head + 18:.0f}" font-size="14" fill="{MUTE}">{_esc(foot)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
