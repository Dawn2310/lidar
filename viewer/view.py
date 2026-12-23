#!/usr/bin/env python3
"""Live view of the camera and the lidar, and lens calibration, in a web page.

This program never publishes to ROS, so it cannot move the car. It subscribes
to /scan and reads the camera from the ROS camera node when that runs, else
directly from the CSI port. Start it with start_view.sh.
"""

from __future__ import print_function

import argparse
import gzip
import json
import os
import signal
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from calib import Calibrator  # noqa: E402
from camera import CsiCamera, RosCamera  # noqa: E402

CAMERA_TOPIC = "/csi_cam_0/image_raw"
# Whole sensor. Asking for 640x480 makes the driver use 1280x720, which crops the
# view (to 78% x 58%) and squashes 16:9 into 4:3. A lens calibration is only
# valid for the mode it was made in.
SENSOR_MODE = (1640, 1232)
# Picture sizes the page may ask for: (width, height, JPEG quality).
SIZES = [(320, 240, 45), (480, 360, 55), (640, 480, 70)]


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


class Viewer(object):
    def __init__(self):
        self.alive = True
        self.lock = threading.Lock()
        self.scan = None
        self.scan_seq = 0
        self.scan_at = None
        self.scan_hz = 0.0
        self.camera_note = "Đang mở camera…"
        self.camera_mode = None     # sensor mode, when the camera is read directly
        self.camera_at = None
        self.camera_fps = 0.0
        self.frame = None
        self.frame_seq = 0
        self.frame_new = threading.Condition()

    # -- lidar ------------------------------------------------------------------
    def on_scan(self, msg):
        now = time.monotonic()
        # Millimetres as integers keep the JSON small; 0 means no valid echo.
        mm = [int(r * 1000) if msg.range_min <= r <= msg.range_max else 0 for r in msg.ranges]
        with self.lock:
            if self.scan_at is not None and now > self.scan_at:
                hz = 1.0 / (now - self.scan_at)
                self.scan_hz = hz if self.scan_hz == 0 else self.scan_hz + 0.1 * (hz - self.scan_hz)
            self.scan_at = now
            self.scan_seq += 1
            self.scan = {"angle_min": msg.angle_min, "angle_inc": msg.angle_increment,
                         "range_max": msg.range_max, "mm": mm}

    def state(self, seen):
        now = time.monotonic()
        with self.lock:
            out = {"seq": self.scan_seq,
                   "scan_age": None if self.scan_at is None else round(now - self.scan_at, 2),
                   "scan_hz": round(self.scan_hz, 1),
                   "camera_age": None if self.camera_at is None else round(now - self.camera_at, 2),
                   "camera_fps": round(self.camera_fps, 1),
                   "camera_note": self.camera_note}
            if self.scan is not None and seen != self.scan_seq:
                out["scan"] = self.scan
        return out

    # -- camera -----------------------------------------------------------------
    def open_camera(self, rospy):
        self.camera_mode = None
        topics = [name for name, _ in rospy.get_published_topics()]
        if CAMERA_TOPIC in topics:
            return RosCamera(CAMERA_TOPIC), "node ROS /csi_cam_0"
        camera = CsiCamera(640, 480, 30, log=log, capture_size=SENSOR_MODE)
        if camera.mode != SENSOR_MODE:
            log("Camera không nhận chế độ toàn cảm biến, đang dùng %s." % (camera.mode,))
        self.camera_mode = camera.mode
        return camera, "cổng CSI"

    def camera_loop(self, rospy):
        camera, seq, name, opened = None, None, "", 0.0
        while self.alive:
            if camera is None:
                try:
                    camera, name = self.open_camera(rospy)
                    seq, opened = None, time.monotonic()
                    self.camera_note = name
                    log("Camera: " + name)
                except Exception as exc:
                    self.camera_note = ("Chưa mở được camera (có thể chương trình khác đang giữ)." if os.path.exists("/dev/video0") else
                                        "Xe không thấy camera. Tắt nguồn, cắm lại cáp dẹt camera rồi bật lại.")
                    log("Camera lỗi, thử lại sau 10 s: %s" % exc)
                    self.pause(10)
                    continue
            item = camera.wait(seq, 1.0)
            now = time.monotonic()
            if item is None:
                if now - max(self.camera_at or 0.0, opened) > 5.0:
                    log("Camera ngừng gửi ảnh, mở lại.")
                    self.camera_note = "Camera ngừng gửi ảnh, đang mở lại…"
                    camera.close()
                    camera = None
                    self.pause(2)
                continue
            frame, _, seq = item
            if self.camera_at is not None and now > self.camera_at:
                self.camera_fps += 0.1 * (1.0 / (now - self.camera_at) - self.camera_fps)
            self.camera_at = now
            with self.frame_new:
                self.frame = frame
                self.frame_seq += 1
                self.frame_new.notify_all()
        if camera is not None:
            camera.close()

    def pause(self, seconds):
        end = time.monotonic() + seconds
        while self.alive and time.monotonic() < end:
            time.sleep(0.2)

    def newest(self, seen):
        """Newest frame, waiting briefly for one newer than ``seen`` (else None)."""
        with self.frame_new:
            if self.frame_seq == seen:
                self.frame_new.wait(1.0)
            if self.frame is None or self.frame_seq == seen:
                return None, self.frame_seq
            return self.frame, self.frame_seq

    def picture(self, seen, size):
        """JPEG of the newest frame."""
        frame, seq = self.newest(seen)
        if frame is None:
            return None, seq
        w, h, quality = SIZES[size]
        if frame.shape[1] != w:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return (data.tobytes() if ok else None), seq


class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):      # a closed browser tab is no error
            HTTPServer.handle_error(self, request, client_address)


def make_handler(viewer, calib):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 20

        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype, headers=()):
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            try:
                if path in ("/", "/calib"):
                    with open(os.path.join(HERE, "index.html" if path == "/" else "calib.html"), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                elif path == "/api/state":
                    seen = int(query[4:]) if query.startswith("seq=") and query[4:].isdigit() else -1
                    body = json.dumps(viewer.state(seen), separators=(",", ":")).encode("utf-8")
                    self._send(200, gzip.compress(body, 1), "application/json", [("Content-Encoding", "gzip")])
                elif path == "/calib/state":
                    self._send(200, json.dumps(calib.state()).encode("utf-8"), "application/json")
                elif path in ("/frame.jpg", "/calib/frame.jpg"):
                    # One picture per request: the page asks for the next one only
                    # after this one arrived, so a slow network never builds a queue.
                    args = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
                    seen = int(args["seq"]) if args.get("seq", "").isdigit() else -1
                    size = int(args["size"]) if args.get("size") in ("0", "1", "2") else 1
                    if path == "/frame.jpg":
                        jpeg, seq = viewer.picture(seen, size)
                    else:
                        jpeg, seq = calib.picture(seen, args.get("straight") == "1")
                    if jpeg is None:
                        self._send(503, b"", "text/plain")
                    else:
                        self._send(200, jpeg, "image/jpeg", [("X-Seq", str(seq))])
                else:
                    self._send(404, b"404", "text/plain")
            except OSError:
                self.close_connection = True  # the browser went away

        def do_POST(self):
            # These only record pictures and compute; nothing here moves the car.
            actions = {"/calib/start": calib.start, "/calib/stop": calib.stop, "/calib/compute": calib.compute}
            self.rfile.read(min(4096, int(self.headers.get("Content-Length") or 0)))
            if self.path not in actions:
                self._send(404, b"{}", "application/json")
                return
            error = actions[self.path]()
            self._send(409 if error else 200, json.dumps({"error": error}).encode("utf-8"), "application/json")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()

    import rospy
    from sensor_msgs.msg import LaserScan
    viewer = Viewer()
    server = Server(("0.0.0.0", args.port), make_handler(viewer, Calibrator(viewer, log)))  # fail early if the port is taken
    rospy.init_node("jnc_viewer", anonymous=True, disable_signals=True)
    rospy.Subscriber("/scan", LaserScan, viewer.on_scan, queue_size=1)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    camera = threading.Thread(target=viewer.camera_loop, args=(rospy,), daemon=True)
    camera.start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log("Trang xem trực tiếp: cổng %d. Ctrl+C để tắt." % args.port)
    while not stop.wait(0.5):
        pass
    viewer.alive = False
    server.shutdown()
    camera.join(5.0)  # releases the camera for the driving program
    rospy.signal_shutdown("exit")
    log("Đã tắt trang xem.")


if __name__ == "__main__":
    main()
