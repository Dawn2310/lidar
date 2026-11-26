"""Camera sources. Each keeps only the newest frame with its capture time.

All times are ``time.monotonic()`` seconds. ``latest()`` returns
(frame_bgr, capture_time, sequence) or None.
"""

from __future__ import division

import threading
import time

import cv2
import numpy as np


class _Latest(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = None
        self.seq = 0
        self.received = None
        self.new = threading.Event()

    def put(self, frame, stamp):
        with self.lock:
            self.frame, self.stamp = frame, stamp
            self.seq += 1
            self.received = time.monotonic()
        self.new.set()

    def latest(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame, self.stamp, self.seq

    def wait(self, seq, timeout):
        """Block until a frame newer than ``seq`` arrives (or timeout)."""
        end = time.monotonic() + timeout
        while True:
            item = self.latest()
            if item is not None and item[2] != seq:
                return item
            remaining = end - time.monotonic()
            if remaining <= 0:
                return None
            self.new.clear()
            self.new.wait(min(remaining, 0.05))


def gstreamer_pipeline(width, height, fps, flip_method=0, sensor_id=0, sensor_size=None):
    """Camera -> BGR frames of width x height. ``sensor_size`` picks the capture
    mode; the frame is then scaled in hardware by nvvidconv."""
    cap_w, cap_h = sensor_size or (width, height)
    return ("nvarguscamerasrc sensor-id=%d ! "
            "video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, format=(string)NV12, framerate=(fraction)%d/1 ! "
            "nvvidconv flip-method=%d ! video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
            "videoconvert ! video/x-raw, format=(string)BGR ! appsink drop=true max-buffers=1 sync=false"
            % (sensor_id, cap_w, cap_h, fps, flip_method, width, height))


# Capture modes tried in order. 4:3 modes first: they keep the full field of
# view, like the frames the road model was trained on.
SENSOR_MODES = [None, (1640, 1232), (3264, 2464), (1280, 720)]


class CsiCamera(_Latest):
    """Reads the CSI camera directly through GStreamer (lowest latency)."""

    def __init__(self, width, height, fps, flip_method=0, latency=0.03, log=print, capture_size=(640, 480)):
        """``width`` x ``height`` is what Python receives; the camera captures at
        ``capture_size`` (same request as the Waveshare node, so the same field
        of view) and the Jetson's video hardware scales the picture down."""
        _Latest.__init__(self)
        self.capture = None
        tried = []
        modes = [tuple(capture_size)] + [m for m in SENSOR_MODES[1:] if m != tuple(capture_size)]
        # The Nano B01 has two camera ports (sensor-id 0 = CAM0, 1 = CAM1).
        attempts = [(s, m) for s in (0, 1) for m in (modes if s == 0 else modes[:2])]
        for sensor, mode in attempts:
            rate = fps if mode != (3264, 2464) else min(fps, 21)
            capture = cv2.VideoCapture(gstreamer_pipeline(width, height, rate, flip_method, sensor, mode),
                                       cv2.CAP_GSTREAMER)
            ok = capture.isOpened()
            frame = None
            if ok:
                deadline = time.monotonic() + 4.0
                while frame is None and time.monotonic() < deadline:
                    good, img = capture.read()
                    frame = img if good else None
            label = "cổng %d %dx%d" % ((sensor,) + tuple(mode or (width, height)))
            if frame is not None:
                self.capture = capture
                log("Camera CSI: %s -> %dx%d" % (label, frame.shape[1], frame.shape[0]))
                break
            tried.append(label)
            capture.release()
            time.sleep(0.5)  # let nvargus-daemon release the sensor
        if self.capture is None:
            raise RuntimeError("Camera CSI không trả ảnh ở chế độ nào (%s). Kiểm tra cáp camera, "
                               "hoặc chạy: sudo systemctl restart nvargus-daemon" % ", ".join(tried))
        self.latency = latency
        self.running = True
        self.thread = threading.Thread(target=self._run, name="csi_camera")
        self.thread.daemon = True
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.capture.read()
            if ok:
                self.put(frame, time.monotonic() - self.latency)
            else:
                time.sleep(0.01)

    def close(self):
        self.running = False
        self.thread.join(1.0)
        self.capture.release()


def image_from_msg(msg):
    """sensor_msgs/Image -> BGR numpy array, without cv_bridge."""
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}
    if msg.encoding not in channels:
        raise ValueError("Unsupported image encoding %s" % msg.encoding)
    c = channels[msg.encoding]
    data = np.frombuffer(msg.data, dtype=np.uint8)
    img = data.reshape(msg.height, msg.step)[:, :msg.width * c].reshape(msg.height, msg.width, c)
    if msg.encoding == "rgb8":
        return img[:, :, ::-1].copy()
    if msg.encoding == "bgra8":
        return img[:, :, :3].copy()
    if msg.encoding == "rgba8":
        return img[:, :, 2::-1].copy()
    if msg.encoding == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


class RosCamera(_Latest):
    """Subscribes to a sensor_msgs/Image topic (default: the Waveshare camera node)."""

    def __init__(self, topic, latency=0.0):
        _Latest.__init__(self)
        import rospy
        from sensor_msgs.msg import Image
        self.rospy = rospy
        self.latency = latency
        self.sub = rospy.Subscriber(topic, Image, self._receive, queue_size=1, buff_size=2 ** 24)

    def _receive(self, msg):
        now_mono = time.monotonic()
        age = 0.0
        stamp = msg.header.stamp.to_sec()
        if stamp > 0:
            age = max(0.0, min(1.0, self.rospy.get_time() - stamp))
        try:
            frame = image_from_msg(msg)
        except ValueError:
            return
        self.put(frame, now_mono - age - self.latency)

    def close(self):
        self.sub.unregister()


class FileCamera(_Latest):
    """Plays images or a video file at a fixed rate, for testing without a car."""

    def __init__(self, paths, fps=15.0, loop=True):
        _Latest.__init__(self)
        import glob
        import os
        self.paths = []
        for path in paths:
            if os.path.isdir(path):
                self.paths.extend(sorted(glob.glob(os.path.join(path, "*.jpg")) + glob.glob(os.path.join(path, "*.png"))))
            else:
                self.paths.append(path)
        self.fps = fps
        self.loop = loop
        self.running = True
        self.thread = threading.Thread(target=self._run, name="file_camera")
        self.thread.daemon = True
        self.thread.start()

    def _frames(self):
        for path in self.paths:
            if path.lower().endswith((".mp4", ".avi", ".mkv", ".mov")):
                cap = cv2.VideoCapture(path)
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    yield frame
                cap.release()
            else:
                try:
                    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                except (IOError, OSError):
                    frame = None
                if frame is not None:
                    yield frame

    def _run(self):
        while self.running:
            for frame in self._frames():
                if not self.running:
                    return
                self.put(frame, time.monotonic())
                time.sleep(1.0 / self.fps)
            if not self.loop:
                return

    def close(self):
        self.running = False
