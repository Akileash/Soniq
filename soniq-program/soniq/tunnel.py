"""A temporary https address for the phone app, so an iPhone can get alerts. Only used with SONIQ_PHONE_ALERTS=cloudflare.

Runs Cloudflare's own `cloudflared` (it's in the Docker image). No account needed; the address is random and works
until Soniq stops. Anyone could open it, so the server behind it asks for a secret key (see web.py), which is in the
link and the QR code that Soniq prints.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Callable, Optional

ADDRESS = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


class Tunnel:
    def __init__(self, port: int, log: Callable[[str], None] = print, command: str = "cloudflared"):
        self.port, self.log, self.command = port, log, command
        self.proc: Optional[subprocess.Popen] = None
        self.address: Optional[str] = None
        self.up = threading.Event()
        self.over = threading.Event()
        self.closing = False
        self.last = ""

    def open(self, wait_s: float = 45.0, settle_s: float = 3.0) -> Optional[str]:
        """The address, or None if it couldn't get one."""
        # cloudflared gets none of Soniq's settings, the Cyberwave key above all
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "SSL_CERT_FILE", "SSL_CERT_DIR", "SystemRoot")}
        try:
            self.proc = subprocess.Popen(
                [self.command, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace", env=env,
                start_new_session=True)  # Ctrl+C is for Soniq, which then closes this itself
        except OSError as e:
            self.last = str(e)
            return None
        threading.Thread(target=self._read, daemon=True).start()
        end = time.time() + wait_s
        while time.time() < end and not self.up.is_set() and not self.over.is_set():
            time.sleep(0.1)
        if not self.up.is_set() or self.over.is_set():
            self.close()
            return None
        time.sleep(settle_s)  # a brand new address takes a moment to work everywhere
        return self.address

    def _read(self) -> None:
        for line in self.proc.stderr:
            found = ADDRESS.search(line)
            if found and self.address is None:
                self.address = found.group(0)
            if " ERR " in line or line.startswith("failed"):
                self.last = line.split(" ERR ")[-1].strip()[:200]
            if self.address and "Registered tunnel connection" in line:
                self.up.set()
        self.over.set()
        if self.up.is_set() and not self.closing:
            self.log("the phone link closed. Soniq still works on this Wi-Fi; start it again for a new link.")

    def close(self) -> None:
        self.closing = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def qr(link: str) -> str:
    """The link as a QR code for the terminal."""
    import io

    import segno

    out = io.StringIO()
    segno.make(link, error="l", micro=False).terminal(out=out, border=2, compact=True)
    return out.getvalue()
