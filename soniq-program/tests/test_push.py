"""Lock screen alerts: off by default, encrypted right, only say what happened, and never get in the way of a run.
No phone, internet or account needed: a stand-in plays the push service."""
import http.client
import json
import os
import stat
import sys
import threading
import time
import types
from http.server import ThreadingHTTPServer

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from soniq import cli
from soniq.live import Hub
from soniq.push import Push, b64, encrypt, known_service, message_for, unb64
from soniq.tunnel import Tunnel, qr
from soniq.web import make_handler, open_to_phone

HOME = "https://soft-owl-tea.trycloudflare.com"
AUTH = b64(b"0123456789abcdef")
FOUND = {"label": "Smoke detector, smoke alarm", "metres": 3.6, "stopped_because": "it's right by the sound"}


def phone(name="a", host="web.push.apple.com"):
    k = ec.generate_private_key(ec.SECP256R1()).public_key().public_numbers()
    raw = b"\x04" + k.x.to_bytes(32, "big") + k.y.to_bytes(32, "big")
    return {"endpoint": f"https://{host}/{name}", "keys": {"p256dh": b64(raw), "auth": AUTH}}


class Service:
    """Stands in for Apple: answers with the given codes, or raises them."""
    def __init__(self, *answers):
        self.answers, self.got = list(answers), []

    def __call__(self, url, body, headers):
        self.got.append((url, body, headers))
        a = self.answers.pop(0) if self.answers else 201
        if isinstance(a, Exception):
            raise a
        return a


def push_with(tmp_path, *answers):
    said, service = [], Service(*answers)
    return Push(str(tmp_path / ".phone"), log=said.append, post=service, wait_s=0), service, said


def test_encryption_matches_the_standards_own_example():
    # RFC 8291, section 5 and appendix A
    mine = ec.derive_private_key(int.from_bytes(unb64("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"), ec.SECP256R1())
    out = encrypt(b"When I grow up, I want to be a watermelon",
                  "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4",
                  "BTBZMqHH6r4Tts7J_aSIgg", salt=unb64("DGv6ra1nlYgDCS1FRnbzlw"), mine=mine)
    assert b64(out) == ("DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6Tlz"
                        "AC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN")


def test_it_signs_who_is_sending(tmp_path):
    p, service, _ = push_with(tmp_path)
    assert p.add(phone(), HOME) == (True, "Alerts are on.")
    _, _, h = service.got[0]
    assert h["Content-Encoding"] == "aes128gcm" and h["Urgency"] == "high" and int(h["TTL"]) > 0
    token, public = h["Authorization"][len("vapid t="):].split(", k=")
    head, claims, sig = token.split(".")
    c = json.loads(unb64(claims))
    assert c["aud"] == "https://web.push.apple.com" and c["sub"].startswith("https://")
    assert 0 < c["exp"] - time.time() < 24 * 3600
    raw = unb64(sig)
    ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), unb64(public)).verify(
        encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")),
        f"{head}.{claims}".encode(), ec.ECDSA(hashes.SHA256()))
    p.send({"title": "x", "body": "y", "path": "/"})
    assert service.got[1][2]["Authorization"] == h["Authorization"]  # reused: Apple asks not to renew it often


def test_words_only_say_what_the_run_did():
    m = message_for(FOUND, "20261226-120000-fire_alarm", picture=True, practice=False)
    assert m == {"title": "Soniq heard: Smoke alarm", "body": "Get out now. Tap to see the picture.",
                 "path": "/?run=20261226-120000-fire_alarm"}
    assert message_for(FOUND, "r", picture=False, practice=False)["body"] == "Get out now. Tap to see what it found."
    assert message_for(FOUND, "r", picture=True, practice=True)["body"] == "Practice run. It drove over and took a picture. Tap to see it."

    def body(picture=True, practice=False, **kw):
        return message_for({**FOUND, "label": "Doorbell", **kw}, "r", picture=picture, practice=practice)["body"]
    assert "picture" not in body(picture=False)
    assert body(metres=0.0).startswith("It listened from where it was")
    assert body(stopped_because="move limit reached").startswith("It drove toward it")
    assert body(kept_off_water=True).startswith("It stopped short of the water")
    assert body(practice=True).startswith("Practice run.")
    unsure = message_for({**FOUND, "label": "Unclear sound"}, "r", picture=True, practice=False)
    assert unsure["title"] == "Soniq heard something" and "isn't sure what" in unsure["body"]


def test_only_real_push_services(tmp_path):
    assert known_service("https://web.push.apple.com/x") and known_service("https://fcm.googleapis.com/fcm/send/x")
    for bad in ["http://web.push.apple.com/x", "https://push.apple.com.evil.example/x", "https://evilpush.apple.com.co/x",
                "https://127.0.0.1/x", "https://web.push.apple.com:8443/x", "https://u@web.push.apple.com/x", "", None, 5]:
        assert not known_service(bad), bad
    p, service, _ = push_with(tmp_path)
    for sub, origin in [(phone(host="10.0.0.5"), HOME), (phone(), "http://x.example"), (phone(), None), (None, HOME),
                        ({"endpoint": "https://web.push.apple.com/a", "keys": {"p256dh": "AAAA", "auth": AUTH}}, HOME)]:
        assert not p.add(sub, origin)[0]
    assert not p.phones and not service.got


def test_keys_and_phones_last_and_stay_private(tmp_path):
    p, _, _ = push_with(tmp_path)
    p.add(phone(), HOME)
    again, _, _ = push_with(tmp_path)
    assert again.public == p.public and again.phones == p.phones
    if os.name == "posix":
        for f in ("key.pem", "phones.json"):
            assert stat.S_IMODE(os.stat(tmp_path / ".phone" / f).st_mode) == 0o600
    (tmp_path / ".phone" / "phones.json").write_text("{broken")
    assert push_with(tmp_path)[0].phones == []
    root = os.path.dirname(os.path.dirname(__file__))
    for f in (".gitignore", ".dockerignore"):
        if os.path.exists(os.path.join(root, f)):  # not in the image
            assert any(line.strip("/") == "runs" for line in open(os.path.join(root, f)).read().split())


def test_a_new_link_replaces_the_old_one(tmp_path):
    p, _, _ = push_with(tmp_path)
    p.add(phone("old"), HOME)
    p.add(phone("tail"), "https://laptop.example.ts.net")
    p.add(phone("new"), "https://other-words-here.trycloudflare.com")
    p.add(phone("second"), "https://other-words-here.trycloudflare.com")
    assert [x["endpoint"].rsplit("/", 1)[1] for x in p.phones] == ["tail", "new", "second"]


def test_failures_are_one_line_and_gone_phones_are_forgotten(tmp_path):
    p, service, said = push_with(tmp_path)
    p.add(phone(), HOME, hello=False)
    msg = message_for(FOUND, "r", picture=True, practice=False)
    service.answers = [OSError("no internet")] * 3
    assert p.send(msg) == 0 and len(service.got) == 3 and "no answer" in said[-1] and p.phones
    service.answers = [503, 201]
    assert p.send(msg) == 1
    service.answers = [403]
    assert p.send(msg) == 0 and "403" in said[-1] and len(service.got) == 6  # no point asking again
    service.answers = [410]
    assert p.send(msg) == 0 and p.phones == []
    ok, why = p.add(phone(), HOME)
    assert ok
    service.answers = [403]
    ok, why = p.add(phone(), HOME)
    assert not ok and "403" in why


# -- the runs ------------------------------------------------------------------------------------------------------
class Rep:
    def __init__(self, heard=True):
        self.heard = [{"name": "Drip", "score": 0.9}] if heard else []

    def to_dict(self):
        return {**FOUND, "heard": self.heard}


def run_once(monkeypatch, tmp_path, on_found, heard=True, mode="cyberwave"):
    import soniq.brain

    monkeypatch.setattr(soniq.brain, "Brain", lambda *a, **k: types.SimpleNamespace(run=lambda: Rep(heard)))
    robot = types.SimpleNamespace(describe_source=lambda: "test")
    hub = Hub(mode=mode, runs_dir=str(tmp_path), scene_path="", make_robot=lambda s: robot, plan=None,
              save=lambda rep, robot, label, picture: str(tmp_path / "20261226-120000-slow_leak"),
              sounds={"slow_leak": {}}, needs_sound=True, place="test")
    hub.on_found = on_found
    hub.start("slow_leak")
    hub.thread.join(10)
    return hub


def test_a_run_sends_one_alert_when_it_found_something(monkeypatch, tmp_path):
    p, service, said = push_with(tmp_path)
    p.add(phone(), HOME, hello=False)
    threads = []
    hub = run_once(monkeypatch, tmp_path, lambda *a, **k: threads.append(p.found(*a, **k)))
    threads[0].join(10)
    assert hub.s["phase"] == "found" and len(service.got) == 1 and said == ["alert sent to your phone"]
    run_once(monkeypatch, tmp_path, lambda *a, **k: threads.append(1), heard=False)
    assert len(threads) == 1  # nothing heard, nothing sent


def test_a_broken_alert_never_breaks_the_run(monkeypatch, tmp_path):
    def broken(*a, **k):
        raise RuntimeError("no")
    hub = run_once(monkeypatch, tmp_path, broken)
    assert hub.s["phase"] == "found" and hub.s["error"] is None and hub.s["report"]
    assert run_once(monkeypatch, tmp_path, None).s["phase"] == "found"


def test_off_unless_asked_for(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "RUNS", str(tmp_path))
    hub = types.SimpleNamespace(on_found=None)
    for v in (None, "", "0", "off", "yes please"):
        monkeypatch.delenv("SONIQ_PHONE_ALERTS", raising=False)
        if v is not None:
            monkeypatch.setenv("SONIQ_PHONE_ALERTS", v)
        assert cli._phone_alerts(hub) == (None, None) and hub.on_found is None
    assert not os.path.exists(tmp_path / ".phone")
    assert "cloudflare or own" in capsys.readouterr().out
    monkeypatch.setenv("SONIQ_PHONE_ALERTS", "own")
    push, tunnel = cli._phone_alerts(hub)
    assert push and tunnel is None and hub.on_found == push.found
    monkeypatch.setenv("SONIQ_PHONE_ALERTS", "cloudflare")
    assert cli._phone_alerts(hub)[1] is not None


# -- the two doors -------------------------------------------------------------------------------------------------
def open_door(hub, *a):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub, *a))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path, body=None, cookie=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None,
                  {"Cookie": cookie} if cookie else {})
        r = c.getresponse()
        return r.status, r.headers, r.read()
    return server, ask


@pytest.fixture()
def hub(tmp_path):
    (tmp_path / "20261226-120000-slow_leak.json").write_text("{}")
    calls = []

    def act(name):
        return lambda *a: calls.append(name) or (True, name)
    return types.SimpleNamespace(calls=calls, with_alert=lambda r: r, runs_dir=str(tmp_path), frame=b"jpg", last_client=0.0, snapshot=lambda: {"phase": "idle"},
                                 history=lambda n: [], start=act("start"), pick=act("pick"), reset=act("reset"),
                                 go_home=act("home"), stop=act("stop"))


def test_the_internet_door_needs_the_key(hub, tmp_path):
    p, _, _ = push_with(tmp_path)
    server, ask = open_door(hub, p, "the-key")
    try:
        private = ["/", "/index.html", "/api/state", "/api/check", "/api/history", "/api/frame.jpg", "/api/push",
                   "/runs/20261226-120000-slow_leak.json"]
        for cookie in (None, "soniq_key=wrong", "soniq_key=", "other=the-key", "soniq_key=\xe9", ";;="):
            for path in private + ["/api/state?key=wrong", "/api/state?key=", "/api/state?key=%FF"]:
                assert ask(path, cookie=cookie)[0] == 403, (path, cookie)
            for path in ["/api/listen", "/api/pick", "/api/reset", "/api/home", "/api/stop", "/api/push", "/api/push/off"]:
                assert ask(path, {}, cookie=cookie)[0] == 403, path
        assert hub.calls == [] and hub.last_client == 0.0
        # the phone fetches these without cookies when it adds the app: no home in them, and no key
        for path in ["/icons/apple-touch-icon.png", "/icons/icon-512.png", "/app.js", "/app.css", "/sw.js", "/manifest.webmanifest"]:
            code, h, raw = ask(path)
            assert code == 200 and b"the-key" not in raw and not h["Set-Cookie"], path
        code, h, raw = ask("/?key=the-key")
        assert code == 200 and b'/manifest.webmanifest?key=the-key"' in raw and h["Referrer-Policy"] == "no-referrer"
        assert "Secure" in h["Set-Cookie"] and "HttpOnly" in h["Set-Cookie"]
        cookie = h["Set-Cookie"].split(";")[0]
        assert json.loads(ask("/manifest.webmanifest?key=the-key")[2])["start_url"] == "/?key=the-key"
        for path in private:
            assert ask(path, cookie=cookie)[0] == 200, path
        assert ask("/api/listen", {"sound": "x"}, cookie=cookie)[0] == 200 and hub.calls == ["start"]
        for path in ["/runs/.phone/key.pem", "/runs/../.phone/key.pem", "/.phone/key.pem"]:
            assert ask(path, cookie=cookie)[0] == 404
    finally:
        server.shutdown()


def test_the_wifi_door_works_as_before(hub, tmp_path):
    server, ask = open_door(hub)
    try:
        code, h, raw = ask("/")
        assert code == 200 and b'href="/manifest.webmanifest"' in raw and not h["Set-Cookie"] and not h["Referrer-Policy"]
        assert ask("/api/state")[0] == 200 and ask("/api/listen", {"sound": "x"})[0] == 200
        assert ask("/api/push")[0] == 404 and ask("/api/push", {})[0] == 404
    finally:
        server.shutdown()


def test_a_phone_turns_alerts_on_and_off(hub, tmp_path):
    p, service, _ = push_with(tmp_path)
    server, ask = open_door(hub, p)
    try:
        assert json.loads(ask("/api/push")[2]) == {"key": p.public}
        sub = phone()
        assert ask("/api/push", {"subscription": sub, "origin": HOME})[0] == 200 and len(service.got) == 1
        assert ask("/api/push", {"subscription": sub, "origin": HOME, "again": True})[0] == 200 and len(service.got) == 1
        assert len(p.phones) == 1
        assert ask("/api/push", {"subscription": {}, "origin": HOME})[0] == 409
        assert ask("/api/push", [])[0] == 404
        ask("/api/push/off", {"endpoint": sub["endpoint"]})
        assert p.phones == []
    finally:
        server.shutdown()


# -- the link --------------------------------------------------------------------------------------------------------
def fake_cloudflared(tmp_path, script):
    f = tmp_path / "cloudflared"
    f.write_text(f"#!{sys.executable}\nimport os, sys, time\ndef say(x): print(x, file=sys.stderr, flush=True)\n{script}\n")
    f.chmod(0o755)
    return str(f)


@pytest.mark.skipif(os.name != "posix", reason="runs in Docker")
def test_the_link(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CYBERWAVE_API_KEY", "secret")
    cmd = fake_cloudflared(tmp_path, """
assert "CYBERWAVE_API_KEY" not in os.environ
assert sys.argv[1:] == ["tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:1234"]
say("INF Requesting https://api.trycloudflare.com/tunnel")
say("INF |  https://soft-owl-tea.trycloudflare.com  |")
say("INF Registered tunnel connection connIndex=0")
time.sleep(60)""")
    t = Tunnel(1234, log=print, command=cmd)
    door = types.SimpleNamespace(shutdown=lambda: 1 / 0, server_close=lambda: 1 / 0)
    monkeypatch.setattr("soniq.tunnel.time.sleep", lambda s, real=time.sleep: real(min(s, 0.05)))
    open_to_phone(t, door, "the-key")
    t.close()
    assert t.proc.poll() is not None
    out = capsys.readouterr().out
    assert "https://soft-owl-tea.trycloudflare.com/?key=the-key" in out and "closed" not in out
    assert len(qr("https://soft-owl-tea.trycloudflare.com/?key=" + "k" * 24).splitlines()) < 30


@pytest.mark.skipif(os.name != "posix", reason="runs in Docker")
@pytest.mark.parametrize("script", ['say("failed to request quick Tunnel: no network")\nsys.exit(1)', None])
def test_no_link_is_no_problem(tmp_path, capsys, script):
    cmd = fake_cloudflared(tmp_path, script) if script else str(tmp_path / "missing")
    closed = []
    open_to_phone(Tunnel(1234, command=cmd), types.SimpleNamespace(shutdown=lambda: None, server_close=lambda: closed.append(1)), "k")
    out = capsys.readouterr().out
    assert closed and "No phone link this time" in out and "Everything else works" in out and ("no network" in out) == bool(script)
