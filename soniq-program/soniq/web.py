"""The Soniq phone app: a small web server inside the container.

`soniq serve` starts it. Open the address it prints on a phone on the same Wi-Fi, or add it to the home
screen to use it like an app. No extra packages: Python's own http.server.
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import CookieError, SimpleCookie
from urllib.parse import parse_qs, quote, urlparse

from .live import Hub

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp")
RUN_FILE = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z_]+\.(json|svg|jpg)$")
TYPES = {".webmanifest": "application/manifest+json", ".js": "text/javascript", ".svg": "image/svg+xml"}


NO_KEY = b"""<!DOCTYPE html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Soniq</title><body style="font:17px/1.5 -apple-system,system-ui,sans-serif;max-width:22em;margin:20vh auto;padding:0 24px">
<h1 style="font-size:24px">Soniq needs its full link</h1><p>Scan the code that Soniq shows in the terminal again.</p>"""


def make_handler(hub: Hub, push=None, key: str | None = None):
    """`push` is set when phone alerts are on. With `key`, this is the door that's open to the internet: nothing about
    the home, and nothing that starts a run, answers without that key."""
    class Handler(BaseHTTPRequestHandler):
        server_version = "Soniq"
        new_cookie = None

        def _has_key(self) -> bool:
            self.new_cookie = None
            if key is None:
                return True
            given = parse_qs(urlparse(self.path).query).get("key", [""])[0]
            if hmac.compare_digest(given.encode(), key.encode()):
                self.new_cookie = f"soniq_key={key}; Path=/; Max-Age=2592000; Secure; HttpOnly; SameSite=Lax"
                return True
            try:
                kept = SimpleCookie(self.headers.get("Cookie") or "").get("soniq_key")
            except CookieError:
                kept = None
            return kept is not None and hmac.compare_digest(kept.value.encode(), key.encode())

        def log_message(self, fmt, *args):  # keep the terminal for Soniq's own lines
            return

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionResetError):  # the phone closed the page before the answer was ready
                self.close_connection = True

        def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            if key is not None:
                self.send_header("Referrer-Policy", "no-referrer")  # the link has the key in it
            if self.new_cookie:
                self.send_header("Set-Cookie", self.new_cookie)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj, default=float).encode(), "application/json")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = urlparse(self.path).path
            allowed = self._has_key()
            if not allowed and path in ("/", "/index.html"):
                return self._send(403, NO_KEY, "text/html; charset=utf-8")
            if not allowed and path.startswith(("/api/", "/runs/")):
                return self._json({"ok": False, "message": "This link needs its key."}, 403)
            if path == "/api/push" and push is not None:
                return self._json({"key": push.public})
            if path == "/api/state":
                return self._json(hub.snapshot())
            if path == "/api/check":
                fn = getattr(hub, "check", None)
                if fn is None:
                    return self._json({"rows": [{"name": "Offline test home", "ok": True, "fix": "",
                                                 "detail": "no API key, so Soniq runs the offline test home (synthetic hearing, no camera)"}]})
                try:
                    return self._json({"rows": fn()})
                except Exception as e:
                    return self._json({"rows": [{"name": "Check", "ok": False, "detail": str(e), "fix": ""}]})
            if path == "/api/history":
                return self._json(hub.history(60))
            if path == "/api/frame.jpg":
                hub.last_client = time.time()
                if hub.frame:
                    return self._send(200, hub.frame, "image/jpeg")
                return self._send(404, b"", "text/plain")
            if path.startswith("/runs/"):
                name = path[len("/runs/"):]
                full = os.path.join(hub.runs_dir, name)
                if RUN_FILE.match(name) and os.path.isfile(full):
                    with open(full, "rb") as f:
                        if name.endswith(".json"):
                            return self._json(hub.with_alert(json.load(f)))
                        return self._send(200, f.read(), TYPES.get(os.path.splitext(name)[1]) or
                                          mimetypes.guess_type(name)[0] or "application/octet-stream", "max-age=86400")
                return self._send(404, b"not found", "text/plain")
            name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            full = os.path.normpath(os.path.join(APP, name))
            if full.startswith(APP + os.sep) and os.path.isfile(full):
                ext = os.path.splitext(full)[1]
                with open(full, "rb") as f:
                    body = f.read()
                if key is not None and allowed:  # so the app on the home screen opens with the key too
                    if name == "index.html":
                        body = body.replace(b'href="/manifest.webmanifest"', b'href="/manifest.webmanifest?key=' + quote(key).encode() + b'"')
                    elif name == "manifest.webmanifest":
                        body = json.dumps({**json.loads(body), "start_url": "/?key=" + quote(key)}).encode()
                ctype = TYPES.get(ext) or mimetypes.guess_type(full)[0] or "application/octet-stream"
                if ext in (".html", ".js", ".css", ".webmanifest"):
                    ctype += "; charset=utf-8"
                return self._send(200, body, ctype, "no-cache")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path = urlparse(self.path).path
            n = min(int(self.headers.get("Content-Length") or 0), 4096)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            if not self._has_key():
                return self._json({"ok": False, "message": "This link needs its key."}, 403)
            if push is not None and isinstance(body, dict) and path == "/api/push":
                ok, msg = push.add(body.get("subscription"), body.get("origin"), hello=not body.get("again"))
                return self._json({"ok": ok, "message": msg}, 200 if ok else 409)
            if push is not None and isinstance(body, dict) and path == "/api/push/off":
                push.remove(body.get("endpoint"))
                return self._json({"ok": True, "message": "Alerts are off."})
            if path == "/api/listen":
                ok, msg = hub.start(body.get("sound"))
                return self._json({"ok": ok, "message": msg}, 200 if ok else 409)
            if path == "/api/pick":
                ok, msg = hub.pick(body.get("sound"))
                return self._json({"ok": ok, "message": msg}, 200 if ok else 409)
            if path == "/api/reset":
                ok, msg = hub.reset()
                return self._json({"ok": ok, "message": msg}, 200 if ok else 409)
            if path == "/api/home":
                ok, msg = hub.go_home()
                return self._json({"ok": ok, "message": msg}, 200 if ok else 409)
            if path == "/api/stop":
                hub.stop()
                return self._json({"ok": True})
            return self._json({"ok": False, "message": "unknown"}, 404)

    return Handler


def lan_addresses() -> list[str]:
    """Best guess at this computer's Wi-Fi address (inside Docker this is the container's own, so the README
    says how to find the computer's)."""
    out = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        out.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return out


def watch_camera(hub: Hub, grab, every_s: float = 1.5) -> None:
    """While a phone is looking, keep the newest camera frame from the sim."""
    def loop():
        fails = 0
        while True:
            if hub.busy() or time.time() - hub.last_client < 20:
                try:
                    jpg = grab()
                    if jpg:
                        hub.set_frame(jpg)
                        fails = 0
                except Exception:
                    fails += 1
                time.sleep(every_s if fails < 5 else 10)
            else:
                time.sleep(1.0)
    threading.Thread(target=loop, daemon=True).start()


def open_to_phone(tunnel, door, key: str) -> None:
    """Get the temporary https address and say how to open it. Soniq carries on without it if that fails."""
    from .tunnel import qr

    address = tunnel.open()
    if address is None:
        door.shutdown()
        door.server_close()
        print(f"  No phone link this time, so no lock screen alerts. Everything else works. ({tunnel.last or 'is there internet?'})\n", flush=True)
        return
    link = f"{address}/?key={quote(key)}"
    try:
        print("\n" + qr(link), flush=True)
    except Exception:  # an old terminal that can't draw it: the link below does the same
        pass
    print("  For alerts on your phone's lock screen, scan this with the phone's camera, or open:")
    print(f"  {link}")
    print("  Keep the link to yourself: whoever has it can start runs and see the pictures. It works until Soniq stops.\n", flush=True)


def serve(hub: Hub, port: int = 8080, host: str = "0.0.0.0", push=None, tunnel_for=None) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(hub, push))
    httpd.daemon_threads = True
    tunnel = None
    if push is not None and tunnel_for is not None:
        from .push import new_key

        # a second door on this computer only, which the https address leads to. This one asks for the key
        key = new_key()
        door = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub, push, key))
        door.daemon_threads = True
        threading.Thread(target=door.serve_forever, daemon=True).start()
        tunnel = tunnel_for(door.server_address[1])
        threading.Thread(target=open_to_phone, args=(tunnel, door, key), daemon=True).start()
    print(f"\nSoniq app is running · {hub.place}")
    print(f"  On this computer:  http://localhost:{port}")
    print(f"  On your phone:     http://<this computer's Wi-Fi address>:{port}  (same Wi-Fi; see README)")
    print("  Ctrl+C stops it.\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel is not None:
            tunnel.close()
        httpd.server_close()
