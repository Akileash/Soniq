"""Builds the web demo in this folder from the real phone app and the saved runs.

    python3 docs/build.py            (needs numpy)

It copies the app's own files from soniq-program/soniq/webapp, points them at saved runs instead of a live Soniq, and
works out every alert with soniq-program's own code. Run it again after changing the app or the alerts.
Only index.html, app.js, app.css, data.js and icons/ are written. If the app changed so much that a swap below no
longer fits, it stops and says which one.
"""
import argparse
import base64
import datetime as dt
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = os.path.join(HERE, "..", "soniq-program")
sys.path.insert(0, PROGRAM)
sys.dont_write_bytecode = True

from soniq.brain import Report  # noqa: E402
from soniq.live import LABELS, Hub  # noqa: E402
from soniq.scene import FloorPlan  # noqa: E402

SCENE = os.path.join(PROGRAM, "scenes", "soniq_home.json")
APP = os.path.join(PROGRAM, "soniq", "webapp")
SOUNDS = ["fire_alarm", "slow_leak", "burst_pipe", "crying_baby"]
WAIT_S = 4.0  # the wait for the camera's words took 18 to 28 s; the replay shortens it to this


def swap(text: str, *pairs) -> str:
    for old, new in pairs:
        if old not in text:
            sys.exit(f"the app changed: can't find {old!r}. Update the swap in docs/build.py.")
        text = text.replace(old, new)
    return text


def read(*p) -> str:
    with open(os.path.join(*p), encoding="utf-8") as f:
        return f.read()


def when(saved_at: str) -> dt.datetime:
    return dt.datetime.fromisoformat(saved_at.replace("Z", "+00:00"))


def timeline(path: np.ndarray, rep: dict) -> tuple[list[dict], float, float]:
    """What the phone showed and when, in seconds from the start of the run. Positions, facing, loudness and direction
    are the saved ones. When Soniq stopped and drove off comes from the recorded positions. The moments in between
    (like when it had finished listening at a stop) weren't saved, so they're placed inside those stops."""
    t = path[:, 0]

    def stay(x, y, since):
        d = np.hypot(path[:, 1] - x, path[:, 2] - y)
        i = int(np.argmax((d < 0.03) & (t >= since)))
        j = i
        while j + 1 < len(t) and d[j + 1] < 0.05:
            j += 1
        return float(t[i]), float(t[j])

    track, out, since, heard = rep["track"], [], 0.0, None
    first_leave = stay(track[0]["x"], track[0]["y"], 0.0)[1]
    if rep.get("heard_at"):
        heard = rep["heard_at"] - rep["_start"]
    heard = min(heard or 9e9, first_leave * 0.7)
    out += [{"t": 0, "phase": "learning"}, {"t": round(heard * 0.6, 2), "phase": "listening", "background_db": rep["background_db"]},
            {"t": round(heard, 2), "phase": "heard", "heard_first": rep["heard_first"], "level_db": rep["level_start_db"], "first_db": rep["level_start_db"]}]
    stops, metres, n = [], 0.0, 0
    look = rep.get("looked_from") or rep["end"]
    looked = stay(*look, since=0.0)[0]
    for i, p in enumerate(track):
        arrive, leave = stay(p["x"], p["y"], since)
        since = arrive
        if i:
            metres += float(np.hypot(p["x"] - track[i - 1]["x"], p["y"] - track[i - 1]["y"]))
            out.append({"t": round(arrive, 2), "metres": round(metres, 2), "moves": i})
        if p["kind"] == "via":
            continue
        n += 1
        if i == len(track) - 1 and leave - arrive > 4:
            leave = arrive + 3.0  # it took the picture from where it stopped
        at = arrive + (leave - arrive) * (0.85 if not i else 0.55)
        head = float(np.interp(at, t, path[:, 3])) % 360
        stops.append({"n": n, "x": p["x"], "y": p["y"], "db": p["db"], "bearing": p["bearing"], "confidence": p["confidence"],
                      "heading": round(head, 1), "top": []})
        out.append({"t": round(at, 2), "phase": "following", "level_db": p["db"], "bearing": p["bearing"], "confidence": p["confidence"],
                    "heading": round(head, 1), "steps": list(stops)})
        if i == len(track) - 1:
            out.append({"t": round(at + (leave - at) * 0.4, 2), "phase": "naming"})
            out.append({"t": round(max(leave - 0.1, at + 0.2), 2), "phase": "looking", "heard": rep["heard"]})
            looked = max(looked, leave)
    end = float(rep["seconds"])
    out.append({"t": end, "phase": "found"})
    return out, round(looked + 0.6, 2), end


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--one-file", metavar="PATH", help="also write the whole demo as one html file")
    args = ap.parse_args()
    plan = FloorPlan.load(SCENE)
    with open(SCENE) as f:
        sounds = json.load(f)["test_sounds"]
    data = {"runs": {}, "past": [], "reports": {}, "pictures": {}, "wait_s": WAIT_S}
    with tempfile.TemporaryDirectory() as tmp:  # the program's own code reads the saved reports, as it does on a computer
        hub = Hub(mode="cyberwave", runs_dir=tmp, scene_path=SCENE, make_robot=None, plan=plan, save=None, sounds=sounds,
                  needs_sound=False, place="a replay of saved Cyberwave runs")
        ids = {}
        for kind in ("run", "past"):
            for key in SOUNDS:
                with open(os.path.join(HERE, "saved", f"{kind}-{key}.json"), encoding="utf-8") as f:
                    x = json.load(f)
                at = when(x["saved_at"])
                name = f"{at:%Y%m%d-%H%M%S}-{key}"
                ids[name] = (kind, key, x, at)
                with open(os.path.join(tmp, name + ".json"), "w") as f:
                    json.dump(x["report"], f)
                shutil.copyfile(os.path.join(HERE, "saved", f"{kind}-{key}.jpg"), os.path.join(tmp, name + ".jpg"))
                os.utime(os.path.join(tmp, name + ".json"), (at.timestamp(), at.timestamp()))
        items = {h["id"]: h for h in hub.history(60)}
        for name, (kind, key, x, at) in ids.items():
            rep = hub.with_alert(x["report"])
            data["pictures"][name] = f"saved/{kind}-{key}.jpg"
            if kind == "past":
                data["past"].append(items[name])
                data["reports"][name] = rep
                continue
            path = np.array(x["path"], float)
            events, wait_from, wait_to = timeline(path, {**x["report"], "_start": at.timestamp() - x["report"]["seconds"]})
            like = {"heard": [], "now_heard": [], "heard_first": x["report"]["heard_first"]}
            data["runs"][key] = {"id": name, "saved_ms": int(at.timestamp() * 1000), "label": LABELS[key], "report": rep, "item": items[name],
                                 "path": x["path"], "events": events, "wait": [wait_from, wait_to], "source": sounds[key]["position"],
                                 "like_first": hub.sounds_like(like), "like": hub.sounds_like({**like, "heard": x["report"]["heard"]})}
        data["past"].sort(key=lambda h: -h["when_ms"])
        data["sounds"] = [{"key": k, "label": LABELS[k], "kind": sounds[k].get("kind", "")} for k in SOUNDS]
        data["place"] = hub.place
        data["fresh"] = hub._fresh("idle")
    assert Report  # the label rules come from the same place

    js = swap(read(APP, "app.js"),
              ('"/api/frame.jpg?t=" + s.frame_at', "DEMO.frame()"),
              ("im.src = `/runs/${h.id}.jpg`", "im.src = DEMO.picture(h.id)"),
              ("img.src = `/runs/${id}.jpg`", "img.src = DEMO.picture(id)"),
              ("picture ? `/runs/${id}.jpg`", "picture ? DEMO.picture(id)"),
              ("await fetch(", "await DEMO.fetch("),
              ('"Listening · waiting for the camera"', '"Replay · no live camera while it drives"'),
              ('"Waiting for the camera"', '"Replay of saved runs"'),
              ('"Tap a sound to switch its speaker on in the sim. Soniq goes straight away."', '"Tap a sound to replay its run."'),
              ('  if ("serviceWorker" in navigator && window.isSecureContext) navigator.serviceWorker.register("/sw.js").catch(() => {});\n', ""))
    page = swap(read(APP, "index.html"),
                ('<link rel="manifest" href="/manifest.webmanifest">\n', ""),
                ('href="/icons/', 'href="icons/'), ('src="/icons/', 'src="icons/'),
                ("<title>Soniq</title>", read(HERE, "src", "head.html").rstrip("\n")),
                ('content="#0C0C0E"', 'content="#FAFAFA"'),
                ('<link rel="stylesheet" href="/app.css">', '<link rel="stylesheet" href="app.css">\n<link rel="stylesheet" href="src/demo.css">'),
                ('<div class="phone" id="phone">', read(HERE, "src", "home.html") + '<div class="phone" id="phone">'),
                ('<script src="/app.js"></script>', '</main>\n<script src="data.js"></script>\n<script src="src/demo.js"></script>\n<script src="app.js"></script>'))
    note = "Made by docs/build.py from the phone app in soniq-program. Change it there, then run the build again."
    write = {"index.html": page.replace("<html", f"<!-- {note} -->\n<html", 1), "app.js": f"// {note}\n" + js,
             "app.css": f"/* {note} */\n" + read(APP, "app.css"),
             "data.js": f"// {note}\nwindow.SONIQ_DEMO = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"}
    for name, text in write.items():
        with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    os.makedirs(os.path.join(HERE, "icons"), exist_ok=True)
    for i in ("apple-touch-icon.png", "favicon-64.png", "icon-192.png"):
        shutil.copyfile(os.path.join(APP, "icons", i), os.path.join(HERE, "icons", i))
    print("built index.html, app.js, app.css, data.js and icons/")
    if args.one_file:
        one_file(args.one_file, write, data)


def one_file(out: str, write: dict, data: dict) -> None:
    def uri(p):
        kind = {".jpg": "jpeg", ".png": "png"}[os.path.splitext(p)[1]]
        with open(os.path.join(HERE, p), "rb") as f:
            return f"data:image/{kind};base64," + base64.b64encode(f.read()).decode()

    d = {**data, "pictures": {k: uri(v) for k, v in data["pictures"].items()}}
    page = write["index.html"]
    for p in ("icons/icon-192.png", "src/home.jpg", "src/rover.png"):
        page = page.replace(f'src="{p}"', f'src="{uri(p)}"').replace(f'href="{p}"', f'href="{uri(p)}"')
    page = page.replace('<link rel="icon" href="icons/favicon-64.png">\n', "").replace('<link rel="apple-touch-icon" href="icons/apple-touch-icon.png">\n', "")
    page = swap(page, ('<link rel="stylesheet" href="app.css">', "<style>" + write["app.css"] + "</style>"),
                ('<link rel="stylesheet" href="src/demo.css">', "<style>" + read(HERE, "src", "demo.css") + "</style>"),
                ('<script src="data.js"></script>', "<script>window.SONIQ_DEMO = " + json.dumps(d, ensure_ascii=False).replace("</", "<\\/") + "</script>"),
                ('<script src="src/demo.js"></script>', "<script>" + read(HERE, "src", "demo.js") + "</script>"),
                ('<script src="app.js"></script>', "<script>" + write["app.js"] + "</script>"))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", out, len(page) // 1024, "KB")


if __name__ == "__main__":
    main()
