"""A phone that closes the page before an answer is ready must not fill the terminal with an error."""
import socket
import struct
import threading
import time
import types
from http.server import ThreadingHTTPServer

from soniq.web import make_handler


def test_a_closed_page_is_no_error(capfd):
    ready = threading.Event()

    def check():
        ready.wait(5)
        return [{"name": "x" * 1000, "ok": True, "detail": "", "fix": ""}] * 2000

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(types.SimpleNamespace(check=check)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    s = socket.create_connection(server.server_address)
    s.sendall(b"GET /api/check HTTP/1.1\r\nHost: x\r\n\r\n")
    time.sleep(0.2)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.close()
    ready.set()
    time.sleep(0.5)
    server.shutdown()
    server.server_close()
    assert "Traceback" not in capfd.readouterr().err
