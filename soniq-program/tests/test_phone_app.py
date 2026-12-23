"""The phone app server: serves the page, starts a run from the phone, shows the result and keeps history.
Runs the offline home (synthetic hearing). Needs the YAMNet model file in models/."""
import json
import os
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from soniq.backends.offline import OfflineHome
from soniq.live import Hub
from soniq.scene import FloorPlan
from soniq.web import make_handler

ROOT = os.path.dirname(os.path.dirname(__file__))
SCENE = os.path.join(ROOT, "scenes", "soniq_home.json")
MODEL = os.path.join(ROOT, "models", "yamnet.tflite")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="YAMNet model not downloaded")


@pytest.fixture()
def server(tmp_path):
    from soniq import cli

    plan = FloorPlan.load(SCENE)
    with open(SCENE) as f:
        sounds = json.load(f)["test_sounds"]
    cli.RUNS = str(tmp_path)

    def save(rep, robot, label, picture):
        return cli._save(rep, plan, tuple(robot.source), label, picture)

    hub = Hub(mode="offline", runs_dir=str(tmp_path), scene_path=SCENE, plan=plan, save=save, sounds=sounds,
              make_robot=lambda s: OfflineHome(SCENE, s, seed=1), needs_sound=True, place="offline test home")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", hub
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_and_install_files(server):
    url, _ = server
    for path, kind in [("/", "text/html"), ("/app.js", "javascript"), ("/app.css", "text/css"),
                       ("/manifest.webmanifest", "manifest"), ("/sw.js", "javascript"),
                       ("/icons/icon-192.png", "image/png"), ("/icons/icon-512.png", "image/png"), ("/icons/apple-touch-icon.png", "image/png")]:
        code, ctype, _ = get(url + path)
        assert code == 200 and kind in ctype, path
    for bad in ["/../soniq/web.py", "/runs/../x.json", "/runs/notarun.txt"]:
        with pytest.raises(urllib.error.HTTPError):
            get(url + bad)


def test_listen_from_phone_finds_the_alarm(server):
    url, hub = server
    code, body = post(url + "/api/listen", {"sound": "nope"})
    assert code == 409
    code, body = post(url + "/api/listen", {"sound": "fire_alarm"})
    assert code == 200 and body["ok"]
    deadline = time.time() + 120
    while time.time() < deadline:
        s = json.loads(get(url + "/api/state")[2])
        if s["phase"] in ("found", "quiet", "error"):
            break
        time.sleep(0.2)
    assert s["phase"] == "found", s.get("error")
    assert s["report"]["label"] == "Smoke detector, smoke alarm"
    assert s["moves"] > 0 and s["run_id"]
    assert s["history"][0]["id"] == s["run_id"] and s["history"][0]["synthetic"]
    code, ctype, raw = get(f"{url}/runs/{s['run_id']}.json")
    assert code == 200 and json.loads(raw)["label"] == "Smoke detector, smoke alarm"


def test_stop_from_phone(server):
    url, hub = server
    hub.pace = 1.0  # slow enough to stop mid-run
    post(url + "/api/listen", {"sound": "crying_baby"})
    time.sleep(1.0)
    post(url + "/api/stop", {})
    for _ in range(50):
        s = json.loads(get(url + "/api/state")[2])
        if s["phase"] == "stopped":
            break
        time.sleep(0.2)
    assert s["phase"] == "stopped" and not s["busy"]
