"""Dashboard served by the car itself.

Read-only views (page, state, video) are open on the network. With
server.require_key set, anything that moves the car or changes settings
needs the session key printed in the terminal as part of the dashboard link
(after '#', so it is never sent in a URL or written to a log). By default
the key is not required and anyone on the network can drive the car.
"""

from __future__ import division

import json
import os
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from .calibration import CalibrationError

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8")}


class _Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(runtime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in STATIC:
                name, ctype = STATIC[path]
                with open(os.path.join(WEB, name), "rb") as f:
                    self._send(200, f.read(), ctype)
            elif path == "/api/state":
                self._send(200, runtime.state())
            elif path == "/frame.jpg":
                jpeg = runtime.snapshot()
                if jpeg is None:
                    self._send(503, {"error": "Chưa có ảnh camera."})
                else:
                    self._send(200, jpeg, "image/jpeg")
            elif path == "/stream.mjpg":
                self._stream()
            else:
                self._send(404, {"error": "Không có trang này."})

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            runtime.stream_open(+1)
            seq = -1
            try:
                while runtime.alive:
                    jpeg, seq2 = runtime.wait_debug(seq, 1.0)
                    if jpeg is None or seq2 == seq:
                        continue
                    seq = seq2
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg))
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (IOError, OSError):
                pass
            finally:
                runtime.stream_open(-1)
                self.close_connection = True

        def do_POST(self):
            if runtime.require_key and self.headers.get("X-Key") != runtime.token:
                self._send(403, {"error": "Mở bảng điều khiển bằng đường link có khoá in trong terminal."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > 4096:
                    raise ValueError
                body = json.loads(self.rfile.read(size).decode("utf-8") or "{}") if size else {}
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self._send(400, {"error": "Yêu cầu không hợp lệ."})
                return
            path = self.path.split("?", 1)[0]
            try:
                if path == "/api/heartbeat":
                    runtime.beat()
                    self._send(200, {"ok": True})
                elif path == "/api/start":
                    error = runtime.start_drive()
                    self._send(409 if error else 200, {"error": error} if error else {"ok": True})
                elif path == "/api/stop":
                    runtime.stop_drive()
                    self._send(200, {"ok": True})
                elif path == "/api/settings":
                    runtime.set_settings(_number(body, "v_max"), _number(body, "a_lat"), _number(body, "deadman_s"),
                                         _number(body, "edge_margin_m"), _number(body, "bend_offset_m"),
                                         _number(body, "a_decel"), _number(body, "entry_wide_m"))
                    self._send(200, {"ok": True})
                elif path == "/api/calibrate":
                    result = runtime.calibrate(float(body["distance_m"]), float(body.get("lateral_m", 0.0)),
                                               str(body.get("paper", "A4")))
                    self._send(200, result)
                elif path == "/api/lap/reset":
                    runtime.reset_lap()
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": "Không có lệnh này."})
            except CalibrationError as exc:
                self._send(422, {"error": str(exc)})
            except (KeyError, TypeError, ValueError):
                self._send(400, {"error": "Giá trị không hợp lệ."})

    return Handler


def _number(body, key):
    value = body.get(key)
    if value is None:
        return None
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError
    return value


def serve(runtime, port):
    server = _Server(("0.0.0.0", port), make_handler(runtime))
    thread = threading.Thread(target=server.serve_forever, name="dashboard")
    thread.daemon = True
    thread.start()
    return server
