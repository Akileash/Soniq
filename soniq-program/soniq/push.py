"""Alerts on your phone's lock screen (Web Push), sent straight from this computer. Off unless SONIQ_PHONE_ALERTS is set.

The phone's own push service (Apple's for an iPhone) delivers them. The words are encrypted here with a key only that
phone has (RFC 8291), so the push service sees that something was sent, not what it says.

The keys and the list of phones are made on this computer and stay in runs/.phone, which git and Docker both ignore.
Nothing here may get in the way of a run: every failure ends as one line in the terminal.
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import struct
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Optional
from urllib.parse import urlsplit

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .alert import alert_for, arrived

CONTACT = "https://github.com/Akileash/Soniq"  # push services want to know which project is sending
# the push services browsers use. Soniq only ever sends to these, whatever address a phone hands it
SERVICES = ("push.apple.com", "fcm.googleapis.com", "push.services.mozilla.com", "notify.windows.com")
ORIGIN = re.compile(r"^https://[a-z0-9.-]+(:\d+)?$")
TEMPORARY = ".trycloudflare.com"  # these addresses change every time Soniq starts
MAX_PHONES = 10
ROOM_FOR = 130  # letters of advice a lock screen shows in full
KEEP_S = 3600  # a phone that's off gets the alert if it comes back within an hour


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _point(key: ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)


def _hkdf(salt: bytes, key: bytes, info: bytes, n: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=n, salt=salt, info=info).derive(key)


def encrypt(text: bytes, p256dh: str, auth: str, *, salt: Optional[bytes] = None,
            mine: Optional[ec.EllipticCurvePrivateKey] = None) -> bytes:
    """One aes128gcm message only the phone holding these keys can read (RFC 8291). `salt` and `mine` are fresh each
    time; tests pass the RFC's own."""
    phone = unb64(p256dh)
    salt = salt or os.urandom(16)
    mine = mine or ec.generate_private_key(ec.SECP256R1())
    me = _point(mine.public_key())
    shared = mine.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), phone))
    secret = _hkdf(unb64(auth), shared, b"WebPush: info\0" + phone + me, 32)
    key = _hkdf(salt, secret, b"Content-Encoding: aes128gcm\0", 16)
    nonce = _hkdf(salt, secret, b"Content-Encoding: nonce\0", 12)
    return salt + struct.pack("!IB", 4096, len(me)) + me + AESGCM(key).encrypt(nonce, text + b"\x02", None)


def _short(todo: str) -> str:
    """The advice in whole sentences, as many as fit. The first is always there."""
    out = ""
    for part in re.findall(r"[^.]+\.", todo):
        if out and len(out) + len(part) > ROOM_FOR:
            break
        out += part
    return out.strip()


def message_for(rep: dict, run_id: str, *, picture: bool, practice: bool) -> dict:
    """What the lock screen says: what to do comes first, then a way to the picture. Without advice, what this run did."""
    a = rep.get("alert") or alert_for(rep)
    unsure = a["sure"] == "no"
    if a["room"]:
        title = ("Unclear sound, " if unsure else a["title"] + ", ") + a["room"].lower()
    else:
        title = "Soniq heard something" if unsure else "Soniq heard: " + a["title"]
    moved = (rep.get("metres") or 0) >= 0.1
    if rep.get("kept_off_water"):
        did = "It stopped short of the water"
    elif not moved:
        did = "It listened from where it was"
    elif arrived(rep):
        did = "It drove over"
    else:
        did = "It drove toward it"
    body = did + (" and took a picture. Tap to see it." if picture else ". Tap to see what it found.")
    smoke = a["kind"] == "smoke"
    if a["todo"] and not (smoke and practice):  # a practice fire alarm doesn't tell you to get out
        todo = a["todo"].split(". ")[0] + "." if smoke else _short(a["todo"])
        body = todo + (" Tap to see the picture." if picture else " Tap to see what it found.")
    if unsure:
        body = "It isn't sure what. " + body
    elif a["sure"] == "guess" and not smoke:
        body = "Best guess. " + body
    if practice:
        body = "Practice run. " + body
    return {"title": title, "body": body, "path": f"/?run={run_id}"}


def payload(msg: dict, origin: str) -> bytes:
    """The standard format (Push API, "declarative"): newer iPhones show it by themselves, other browsers hand it to
    Soniq's service worker, which reads the same fields."""
    return json.dumps({"web_push": 8030, "notification": {
        "title": msg["title"], "body": msg["body"], "navigate": origin + msg["path"], "lang": "en"}}).encode()


def _post(url: str, body: bytes, headers: dict) -> int:
    class Stay(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a):
            return None

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.build_opener(Stay).open(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def known_service(endpoint) -> bool:
    try:
        u = urlsplit(endpoint)
        host, port = u.hostname or "", u.port
    except (ValueError, TypeError, AttributeError):
        return False
    return u.scheme == "https" and port in (None, 443) and not u.username and any(
        host == s or host.endswith("." + s) for s in SERVICES)


class Push:
    def __init__(self, folder: str, log: Callable[[str], None] = print, post=_post, wait_s: float = 2.0):
        self.folder, self.log, self.post, self.wait_s = folder, log, post, wait_s
        self.lock = threading.Lock()
        self.tokens: dict[str, tuple[float, str]] = {}
        os.makedirs(folder, mode=0o700, exist_ok=True)
        self.key = self._load_key()
        self.public = b64(_point(self.key.public_key()))
        self.phones: list[dict] = self._load_phones()

    # -- kept on this computer ----------------------------------------------------------------------------------
    def _write(self, name: str, data: bytes) -> None:
        path = os.path.join(self.folder, name)
        fd = os.open(path + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(path + ".new", path)

    def _load_key(self) -> ec.EllipticCurvePrivateKey:
        try:
            with open(os.path.join(self.folder, "key.pem"), "rb") as f:
                return serialization.load_pem_private_key(f.read(), None)
        except (OSError, ValueError):
            key = ec.generate_private_key(ec.SECP256R1())
            self._write("key.pem", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                     serialization.NoEncryption()))
            return key

    def _load_phones(self) -> list[dict]:
        try:
            with open(os.path.join(self.folder, "phones.json")) as f:
                d = json.load(f)
            # phones that signed up with an older key can't be reached with this one
            return [p for p in d["phones"] if p["endpoint"] and p["origin"]] if d["key"] == self.public else []
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def _save_phones(self) -> None:
        try:
            self._write("phones.json", json.dumps({"key": self.public, "phones": self.phones}, indent=1).encode())
        except OSError as e:  # works until Soniq stops, then the phone signs up again when its app opens
            self.log(f"couldn't save the list of phones: {e}")

    # -- phones -------------------------------------------------------------------------------------------------
    def add(self, sub, origin, hello: bool = True) -> tuple[bool, str]:
        """A phone turned alerts on. `hello` sends it a first notification, so you can see it works."""
        try:
            endpoint, p256dh, auth = sub["endpoint"], sub["keys"]["p256dh"], sub["keys"]["auth"]
            ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), unb64(p256dh))
            ok = len(unb64(auth)) == 16 and bool(ORIGIN.match(origin))
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            return False, "That isn't a phone Soniq can send to."
        if not known_service(endpoint):
            return False, "Soniq doesn't know this browser's push service."
        with self.lock:
            # Soniq's temporary address changed, so the app added from the old one is dead: don't alert the phone twice
            keep = [p for p in self.phones if p["endpoint"] != endpoint and not (
                p["origin"] != origin and p["origin"].endswith(TEMPORARY) and origin.endswith(TEMPORARY))]
            self.phones = (keep + [{"endpoint": endpoint, "p256dh": p256dh, "auth": auth, "origin": origin}])[-MAX_PHONES:]
            self._save_phones()
        if hello:
            code = self._send({"endpoint": endpoint, "p256dh": p256dh, "auth": auth, "origin": origin},
                              {"title": "Soniq alerts are on", "body": "You'll get one here when Soniq finds a sound.", "path": "/"}, tries=2)
            if code != "sent":
                return False, "Alerts are on, but the first one didn't go out: " + code
        return True, "Alerts are on."

    def remove(self, endpoint) -> None:
        with self.lock:
            left = [p for p in self.phones if p["endpoint"] != endpoint]
            if len(left) != len(self.phones):
                self.phones = left
                self._save_phones()

    # -- sending ------------------------------------------------------------------------------------------------
    def _token(self, endpoint: str) -> str:
        """Says who is sending (VAPID, RFC 8292). Good for 12 hours and reused, as Apple asks."""
        u = urlsplit(endpoint)
        aud = f"{u.scheme}://{u.hostname}"
        made, tok = self.tokens.get(aud, (0.0, ""))
        if time.time() - made > 6 * 3600:
            made = time.time()
            head = b64(json.dumps({"typ": "JWT", "alg": "ES256"}).encode())
            claims = b64(json.dumps({"aud": aud, "exp": int(made) + 12 * 3600, "sub": CONTACT}).encode())
            r, s = decode_dss_signature(self.key.sign(f"{head}.{claims}".encode(), ec.ECDSA(hashes.SHA256())))
            tok = f"{head}.{claims}.{b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"
            self.tokens[aud] = (made, tok)
        return tok

    def _send(self, phone: dict, msg: dict, tries: int = 3) -> str:
        """"sent", or what went wrong in plain words."""
        why = ""
        for n in range(tries):
            if n:
                time.sleep(self.wait_s * n)
            try:
                code = self.post(phone["endpoint"], encrypt(payload(msg, phone["origin"]), phone["p256dh"], phone["auth"]), {
                    "Authorization": f"vapid t={self._token(phone['endpoint'])}, k={self.public}",
                    "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream",
                    "TTL": str(KEEP_S), "Urgency": "high"})
            except Exception as e:  # no internet, or the service didn't answer
                why = f"no answer from the push service ({getattr(e, 'reason', None) or e.__class__.__name__})"
                continue
            if 200 <= code < 300:
                return "sent"
            if code in (404, 410):  # alerts were turned off, or the app was deleted from the phone
                self.remove(phone["endpoint"])
                return "this phone no longer takes alerts"
            why = f"the push service said {code}"
            if code != 429 and code < 500:
                break
        return why

    def send(self, msg: dict) -> int:
        """To every phone that turned alerts on. Returns how many it reached."""
        with self.lock:
            phones = list(self.phones)
        sent = 0
        for p in phones:
            result = self._send(p, msg)
            sent += result == "sent"
            if result != "sent":
                self.log(f"phone alert not sent: {result}")
        if sent:
            self.log("alert sent to your phone" if sent == 1 else f"alert sent to {sent} phones")
        return sent

    def found(self, rep: dict, run_id: str, *, picture: bool, practice: bool) -> threading.Thread:
        """A run found a sound. Sends in the background, so the run and the app never wait for it."""
        def go():
            try:
                self.send(message_for(rep, run_id, picture=picture, practice=practice))
            except Exception as e:
                self.log(f"phone alert not sent: {e}")
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t


def new_key() -> str:
    return secrets.token_urlsafe(18)
