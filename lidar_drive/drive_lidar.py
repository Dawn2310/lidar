#!/usr/bin/env python3
"""Drive the car by lidar: avoid obstacles and build a map, with a web page.

Nothing moves before "Chạy" is pressed on the page, and the car stops when the
page stops answering. With --lidar-only the program never publishes /cmd_vel.
Start it with start_lidar.sh.
"""

from __future__ import division, print_function

import argparse
import gzip
import hashlib
import json
import math
import os
import signal
import socketserver
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from driver import LidarDriver, to_vehicle  # noqa: E402
from slam import transform  # noqa: E402

# What the speed panel may set: lowest and highest value.
LIMITS = {"v_max": (0.15, 1.0), "v_tight": (0.14, 0.40), "v_per_gap": (1.0, 6.0), "a_lat": (0.5, 2.5),
          "a_accel": (0.3, 2.0), "a_brake": (0.5, 1.5), "v_reverse": (0.14, 0.30)}
MODES = [
    ("An toàn", {"v_max": 0.35, "v_tight": 0.16, "v_per_gap": 1.6, "a_lat": 0.8, "a_accel": 0.6, "a_brake": 0.8, "v_reverse": 0.18}),
    ("Nhanh", {"v_max": 0.60, "v_tight": 0.20, "v_per_gap": 3.0, "a_lat": 1.4, "a_accel": 1.0, "a_brake": 0.8, "v_reverse": 0.20}),
    ("Rất nhanh", {"v_max": 0.80, "v_tight": 0.25, "v_per_gap": 5.0, "a_lat": 2.0, "a_accel": 1.5, "a_brake": 1.2, "v_reverse": 0.22}),
]
GIVE_UP_S = 60.0        # the car waits this long for a page that went silent
# The program files laptop/run.ps1 sends (flat, into /tmp on the car); start
# scripts are left out because run.ps1 rewrites their line ends on the car.
CODE_FILES = ("ros_io.py", "lidar_a1.py", "slam.py", "planner.py", "driver.py", "drive_lidar.py", "motion.py",
              "lidar.html")
_code = []


def code_version():
    """sha1 (12 hex digits) of CODE_FILES: the same in the car's /tmp folder and
    on the laptop (lidar_drive + common), so a log shows which version ran."""
    if not _code:
        h = hashlib.sha1()
        for name in CODE_FILES:
            for folder in (HERE, os.path.join(HERE, "..", "common")):
                path = os.path.join(folder, name)
                if os.path.isfile(path):
                    with open(path, "rb") as f:
                        h.update(name.encode("utf-8") + b"\0" + f.read() + b"\0")
                    break
            else:
                h.update(name.encode("utf-8") + b"\0-\0")
        _code.append(h.hexdigest()[:12])
    return _code[0]


def log(message):
    try:
        print(time.strftime("[%H:%M:%S] ") + message, flush=True)
    except (OSError, ValueError):       # the terminal is gone (Wi-Fi lost): never let that stop a thread
        pass


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Recorder(object):
    """Raw sensor log of one drive, for replay.py: one JSON line per message."""

    def __init__(self, folder):
        self.folder, self.lock, self.file = folder, threading.Lock(), None

    def open(self, config):
        if not os.path.isdir(self.folder):
            os.makedirs(self.folder)
        with self.lock:
            self.file = gzip.open(os.path.join(self.folder, "log.jsonl.gz"), "at", compresslevel=1, encoding="utf-8")
        self.add("config", config=config, code=code_version())

    def add(self, kind, **values):
        with self.lock:
            if self.file is not None:
                values["k"] = kind
                self.file.write(json.dumps(values, separators=(",", ":")) + "\n")

    def secure(self):
        """Get the log onto the card: the car may lose power at any moment."""
        with self.lock:
            if self.file is None:
                return
            self.file.flush()
            number = os.dup(self.file.buffer.fileno())
        try:
            os.fsync(number)                        # slow, so not while holding the lock
        finally:
            os.close(number)

    def close(self):
        with self.lock:
            if self.file is not None:
                self.file.close()
                self.file = None


class Battery(object):
    """Pack voltage from the INA219 on the Waveshare board (three cells: 12.6 V full)."""
    WARN, REFUSE = 10.8, 10.2

    def __init__(self):
        self.volts = self.lowest = None
        self.bus = self.address = None
        try:
            import smbus
            self.bus = smbus.SMBus(1)
            for address in range(0x40, 0x46):
                try:
                    if 6.0 < self._read(address) < 13.5:
                        self.address = address
                        break
                except OSError:
                    continue
        except Exception:
            pass                                    # no sensor: the page shows no voltage

    def _read(self, address):
        raw = self.bus.read_word_data(address, 2)
        return (((raw & 0xFF) << 8 | raw >> 8) >> 3) * 0.004

    def sample(self):
        """Read once. ``lowest`` is the deepest dip since it was last cleared."""
        if self.address is None:
            return
        try:
            v = self._read(self.address)
        except OSError:
            return
        self.volts = v if self.volts is None else self.volts + 0.1 * (v - self.volts)
        self.lowest = v if self.lowest is None else min(self.lowest, v)


class Odometry(object):
    """Speed from the wheels, turning rate from the gyro.

    The chassis reports its position in whole millimetres. The gyro is better
    for turning because wheels slip. Its zero offset can be large (0.5 rad/s on
    one car), so it is measured whenever the wheels stand and the rate is
    constant: a hand turning the car is never that steady.
    """

    def __init__(self, sink):
        self.sink = sink
        self.last = None
        self.gyro = None
        self.still = deque(maxlen=25)
        self.bias = None                    # unknown until the car stood still once
        self.agree = 0.0

    def on_imu(self, t, rate):
        self.gyro = (t, rate)

    def on_odom(self, t, x, y, yaw):
        last, self.last = self.last, (t, x, y, yaw)
        if last is None or not 0.0 < t - last[0] < 0.5:
            return
        dt = t - last[0]
        dx, dy = x - last[1], y - last[2]
        turn = (yaw - last[3] + math.pi) % (2 * math.pi) - math.pi
        mid = last[3] + 0.5 * turn
        v, omega = (dx * math.cos(mid) + dy * math.sin(mid)) / dt, turn / dt
        if abs(v) > 3.0 or abs(omega) > 12.0:
            return                                  # the chassis restarted its counter
        if self.gyro is not None and t - self.gyro[0] < 0.15:
            rate = self.gyro[1]
            if abs(v) < 0.005 and abs(omega) < 0.02:
                self.still.append(rate)
                if len(self.still) == self.still.maxlen and max(self.still) - min(self.still) < 0.03:
                    now = float(np.mean(self.still))
                    self.bias = now if self.bias is None else self.bias + 0.1 * (now - self.bias)
            else:
                self.still.clear()
            if self.bias is None:
                self.sink(t, v, omega)              # the wheels alone until then
                return
            rate -= self.bias
            if abs(rate) > 0.3 and abs(omega) > 0.3:
                self.agree = min(5.0, self.agree + (0.1 if rate * omega > 0 else -0.1))
            if self.agree > -1.0:                   # else its axis is mounted upside down
                omega = rate
        self.sink(t, v, omega)


class Car(object):
    def __init__(self, config, lidar_only, folder):
        self.config, self.lidar_only, self.folder = config, lidar_only, folder
        self.driver = LidarDriver(config)
        self.driver.background = threading.Thread()         # find the way beside the driving
        self.recorder = Recorder(folder)
        self.odometry = Odometry(self._on_motion)
        self.alive = True
        self.out = None
        self.page_at = 0.0
        self.trail = []
        self.scan_hz = self.slam_ms = self.step_ms = 0.0
        self.scan_last = None
        self.map_seq = 0
        self.pub = None
        self.odom_seen = None
        self.clockwise = self.driver.clockwise
        self.known = {}
        self.battery = Battery()
        self.battery_low = None             # lowest voltage in the last seconds
        self.keep_speed = None              # speed settings to remember for this car

    # -- ROS ------------------------------------------------------------------------------
    def connect(self):
        from ros_io import import_rospy
        self.rospy = rospy = import_rospy()
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry as OdometryMsg
        from sensor_msgs.msg import Imu, LaserScan
        rospy.init_node("lidar_drive", disable_signals=True)
        self.Twist = Twist
        if not self.lidar_only:
            self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/imu", Imu, self._imu, queue_size=5)
        rospy.Subscriber("/odom_raw", OdometryMsg, self._odom, queue_size=10)
        rospy.Subscriber("/scan", LaserScan, self._scan, queue_size=1, buff_size=2 ** 20)

    @staticmethod
    def _time(msg):
        """Header stamp on the monotonic clock."""
        now = time.monotonic()
        age = time.time() - msg.header.stamp.to_sec()
        return now - age if 0.0 <= age < 2.0 else now

    def _imu(self, msg):
        self.odometry.on_imu(self._time(msg), msg.angular_velocity.z)

    def _odom(self, msg):
        t, p = self._time(msg), msg.pose.pose
        yaw = yaw_of(p.orientation)
        self.odom_seen = time.monotonic()
        self.odometry.on_odom(t, p.position.x, p.position.y, yaw)
        gyro = self.odometry.gyro
        self.recorder.add("odom", t=round(t, 4), p=[round(p.position.x, 4), round(p.position.y, 4), round(yaw, 4)],
                          gyro=None if gyro is None else round(gyro[1], 4))

    def _on_motion(self, t, v, omega):
        self.driver.on_odom(t, v, omega)
        self.recorder.add("motion", t=round(t, 4), v=round(v, 4), w=round(omega, 4))

    def _scan(self, msg):
        try:
            t0 = self._time(msg)
            t1 = min(t0 + msg.scan_time, time.monotonic())
            start = time.monotonic()
            self.driver.on_scan(t0, t1, msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
            now = time.monotonic()
            self.slam_ms += 0.1 * (1000 * (now - start) - self.slam_ms)
            if self.scan_last is not None and now > self.scan_last:
                self.scan_hz += 0.1 * (1.0 / (now - self.scan_last) - self.scan_hz)
            self.scan_last = now
            self.map_seq += 1
            if self.driver.slam.scans == 1:         # the map starts again
                self.trail = []
            x, y, _ = self.driver.slam.pose
            if not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.04:
                self.trail.append((round(x, 2), round(y, 2)))
            if self.driver.clockwise != self.clockwise:
                self.clockwise = self.driver.clockwise
                self.trail = []
            while self.driver.notes:
                log(self.driver.notes.pop(0))
                self.save_profile()
            self.recorder.add("scan", t0=round(t0, 4), t1=round(t1, 4), a=[msg.angle_min, msg.angle_increment],
                              r=[msg.range_min, msg.range_max],
                              mm=[int(1000 * r) if msg.range_min <= r <= msg.range_max else 0 for r in msg.ranges])
        except Exception:
            log("Lỗi xử lý lidar:\n" + traceback.format_exc())

    def send(self, speed, steer):
        if self.pub is not None:
            msg = self.Twist()
            msg.linear.x, msg.angular.z = float(speed), float(steer)    # angular.z is the tyre angle, + = left
            self.pub.publish(msg)

    def watch(self):
        """Battery voltage 50 times a second: a brown-out is a short dip."""
        due = time.monotonic() + 1.0
        while self.alive:
            self.battery.sample()
            if time.monotonic() >= due:
                due = time.monotonic() + 1.0
                self.battery_low, self.battery.lowest = self.battery.lowest, None
                if self.battery_low is not None:
                    self.recorder.add("power", t=round(time.monotonic(), 2), low=round(self.battery_low, 2))
                try:
                    self.recorder.secure()
                except (OSError, ValueError):
                    pass
            time.sleep(0.02)

    # -- control ----------------------------------------------------------------------------
    def loop(self):
        period, quiet = 1.0 / self.config["drive"]["rate_hz"], 0
        due = time.monotonic()
        while self.alive:
            now = time.monotonic()
            try:
                if self.lidar_only and (self.odom_seen is None or now - self.odom_seen > 1.0):
                    self.driver.on_odom(now, 0.0, 0.0)          # no chassis: the scan matcher does it all
                # No page: stand still. It goes on by itself when the page is back.
                silent = now - self.page_at
                waiting = self.driver.running and silent > self.config["server"]["deadman_s"]
                if waiting != self.driver.waiting:
                    log("Trang web im lặng, xe đứng chờ." if waiting else "Trang web đã nối lại.")
                self.driver.waiting = waiting
                if waiting and silent > GIVE_UP_S:
                    self.stop("Mất trang web quá lâu")
                out = self.out = self.driver.step(time.monotonic())
                self.step_ms += 0.05 * (1000 * (time.monotonic() - now) - self.step_ms)
                # While idle the topic is left free for a joystick node.
                quiet = 0 if self.driver.running else quiet + 1
                if quiet < 20:
                    self.send(out.speed, out.steer)
                if self.driver.running:
                    self.recorder.add("cmd", t=round(now, 4), v=round(out.speed, 3), s=round(out.steer, 3),
                                      m=out.mode, why=out.reason)
            except Exception:
                self.send(0.0, 0.0)
                self.driver.stop("Lỗi chương trình, xem cửa sổ dòng lệnh")
                log("Lỗi điều khiển:\n" + traceback.format_exc())
            due = max(due + period, time.monotonic())
            time.sleep(max(0.0, due - time.monotonic()))

    def start(self):
        if self.lidar_only:
            return "Đang ở chế độ chỉ xem lidar, không lái được."
        if self.pub.get_num_connections() == 0:
            return "Driver khung xe chưa chạy (chưa có ai nhận /cmd_vel)."
        volts = self.battery.volts
        if volts is not None and volts < self.battery.REFUSE:
            return "Pin chỉ còn %.1f V, xe sẽ sập nguồn khi chạy. Sạc pin trước." % volts
        if self.odometry.gyro is not None and self.odometry.bias is None:
            return "Đang đo con quay. Để xe đứng yên 1 giây rồi bấm lại."
        others = self._other_publishers()
        if others:
            return "Chương trình khác cũng đang lái xe: %s. Tắt nó trước." % ", ".join(others)
        now = time.monotonic()
        d = self.driver
        if d.odom_time is None or now - d.odom_time > 0.5:
            return "Chưa có odometry từ khung xe."
        if d.scan_time is None or now - d.scan_time > 0.6:
            return "Chưa có dữ liệu lidar."
        if self.recorder.file is None:
            # The rules want a log of every run: no log, no run.
            try:
                where = self.recorder.folder
                while where and not os.path.isdir(where):
                    where = os.path.dirname(where)
                st = os.statvfs(where or "/")
                if st.f_bavail * st.f_frsize < 200e6:
                    return "Thẻ nhớ còn dưới 200 MB, không đủ chỗ ghi log. Xóa bớt dữ liệu cũ."
            except (AttributeError, OSError):
                pass
            try:
                self.recorder.open(self.config)
            except (IOError, OSError) as exc:
                return "Không ghi được log (%s), nên không cho chạy." % exc
        self.page_at = now
        # Every run drives by what the lidar sees now. The map so far is only kept as a file.
        if d.slam.scans > 30 and d.distance > 0.5:
            self.save_map()
        d.reset_map()
        d.start()
        log("CHẠY, tốc độ tối đa %.2f m/s" % d.v_max)
        return None

    def stop(self, reason="Đã dừng"):
        if self.driver.running:
            self.driver.stop(reason)
            log("DỪNG: " + reason)

    def _other_publishers(self):
        try:
            import rosgraph
            master = rosgraph.Master(self.rospy.get_name())
            nodes = [n for topic, names in master.getSystemState()[0] if topic == "/cmd_vel" for n in names]
            return [n for n in nodes if n != self.rospy.get_name() and self._alive(master, n)]
        except Exception:
            return []

    def save_profile(self):
        """Keep what the drive found out about this car, for the next time."""
        d = self.driver
        learned = {}
        if d.yaw_known and not d.car.get("lidar_checked"):
            learned.update(lidar_yaw_deg=d.yaw, lidar_checked=True)
        if d.sweep_known:
            learned["lidar_clockwise"] = d.clockwise
        if d.distance > 5.0 and abs(d.gain - d.car.get("steer_gain", 1.0)) > 0.03:
            learned["steer_gain"] = round(d.gain, 2)
        if d.steered >= 0.3 and not d.car.get("steer_checked"):
            learned["steer_checked"] = True
        if not learned and not self.keep_speed:
            return
        profile = dict(self.known, car=dict(self.known.get("car", {}), **learned))
        if self.keep_speed:
            profile["drive"] = dict(self.known.get("drive", {}), **self.keep_speed)
        self.known = profile
        folder = os.path.expanduser("~/jnc_data")
        if not os.path.isdir(folder):
            os.makedirs(folder)
        with open(os.path.join(folder, "car.json"), "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=1)
            f.flush()
            os.fsync(f.fileno())                    # the car may lose power

    def _alive(self, master, node):
        """A killed node stays listed by the ROS master; only ask about live ones."""
        import socket
        from urllib.parse import urlparse
        try:
            address = urlparse(master.lookupNode(node))
            socket.create_connection((address.hostname, address.port), 1.0).close()
            return True
        except Exception:
            return False

    def set_drive(self, values):
        """Change speed settings, also while driving. Raises ValueError."""
        new = {}
        for key, value in values.items():
            if key not in LIMITS or isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Không có thông số %s" % key)
            low, high = LIMITS[key]
            if not low <= value <= high:
                raise ValueError("%s phải trong khoảng %g đến %g" % (key, low, high))
            new[key] = float(value)
        with self.driver.lock:
            self.driver.drive.update(new)
            self.driver.v_max = self.driver.drive["v_max"]

    def reset_map(self):
        self.driver.reset_map()
        self.trail = []

    # -- map output ---------------------------------------------------------------------------
    def _crop(self, ways=False):
        slam = self.driver.slam
        log_odds = slam.log
        known = np.abs(log_odds) > 0.2
        rows, cols = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
        if not len(rows):
            return None
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        part = log_odds[r0:r1, c0:c1]
        image = np.full(part.shape, 205, np.uint8)                  # map_server's grey for unknown
        image[part < slam.FREE], image[part > slam.OCCUPIED] = 254, 0
        w = self.driver.explorer.ways
        if ways and w is not None:
            # For the page only: ways that lead on 120, dead ends 150 (on free ground).
            for key, grey in (("through", 120), ("dead", 150)):
                ra, ca = max(r0, w["r0"]), max(c0, w["c0"])
                rb, cb = min(r1, w["r0"] + w[key].shape[0]), min(c1, w["c0"] + w[key].shape[1])
                if ra < rb and ca < cb:
                    sub = image[ra - r0:rb - r0, ca - c0:cb - c0]
                    sub[w[key][ra - w["r0"]:rb - w["r0"], ca - w["c0"]:cb - w["c0"]] & (sub == 254)] = grey
        origin = (c0 * slam.res - slam.half, r0 * slam.res - slam.half)
        return image[::-1], origin, slam.res

    def map_png(self):
        crop = self._crop(ways=True)
        if crop is None:
            return None, (0, 0, 1)
        image, origin, res = crop
        return cv2.imencode(".png", image)[1].tobytes(), (origin[0], origin[1], res)

    def save_map(self):
        crop = self._crop()
        if crop is None:
            return None
        image, origin, res = crop
        if not os.path.isdir(self.folder):
            os.makedirs(self.folder)
        base = os.path.join(self.folder, time.strftime("map_%H%M%S"))
        cv2.imwrite(base + ".pgm", image)
        with open(base + ".yaml", "w") as f:
            f.write("image: %s.pgm\nresolution: %g\norigin: [%.3f, %.3f, 0.0]\nnegate: 0\n"
                    "occupied_thresh: 0.65\nfree_thresh: 0.196\n" % (os.path.basename(base), res, origin[0], origin[1]))
        log("Đã lưu bản đồ " + base + ".pgm")
        return base + ".pgm"

    def state(self):
        d, now = self.driver, time.monotonic()
        with d.lock:
            pose = d.map_pose(d.tracker.pose_at(now))
            cloud = d.clouds[-1] if d.clouds else None
            fix, plan, out = d.fix, d.plan, self.out
        s = {"running": d.running, "mode": out.mode if out else "IDLE", "reason": out.reason if out else "",
             "lidar_only": self.lidar_only, "yaw_known": d.yaw_known, "pose": [round(p, 3) for p in pose], "v": round(d.v_meas, 2),
             "speed": round(out.speed, 2) if out else 0, "drive": {k: d.drive[k] for k in LIMITS}, "dist": round(d.distance, 1),
             "scan_age": None if d.scan_time is None else round(now - d.scan_time, 2),
             "odom_age": None if self.odom_seen is None else round(now - self.odom_seen, 2),
             "hz": round(self.scan_hz, 1), "slam_ms": round(self.slam_ms), "step_ms": round(self.step_ms),
             "score": None if d.slam.score is None else round(d.slam.score, 2), "gain": round(d.gain, 2),
             "volts": None if self.battery.volts is None else round(self.battery.volts, 2),
             "volts_low": None if self.battery_low is None else round(self.battery_low, 2),
             "map_seq": self.map_seq, "trail": self.trail[-1500:],
             "car": [d.car["front_m"], d.car["rear_m"], d.car["half_width_m"]]}
        if cloud is not None and fix is not None:
            s["points"] = np.round(transform(to_vehicle(cloud[::2], fix[1]), fix[0]), 2).tolist()
        if plan is not None:
            s["path"] = np.round(transform(plan["path"], d.map_pose(plan["origin"])), 2).tolist()
            s["free"], s["clear"] = round(plan["free"], 2), round(plan["here"], 2)
        return s


class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):      # a closed browser tab is no error
            HTTPServer.handle_error(self, request, client_address)


def make_handler(car):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 20

        def log_message(self, *args):
            pass

        def _send(self, status, body, ctype="application/json", headers=()):
            if isinstance(body, dict):
                body = json.dumps(body, separators=(",", ":")).encode("utf-8")
                if len(body) > 600:
                    body, headers = gzip.compress(body, 1), [("Content-Encoding", "gzip")]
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
                if path == "/":
                    with open(os.path.join(HERE, "lidar.html"), "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                elif path == "/api/state":
                    if query == "driver=1":          # only the page that pressed Chạy keeps the car going
                        car.page_at = time.monotonic()
                    self._send(200, car.state())
                elif path == "/api/panel":
                    self._send(200, {"limits": LIMITS, "modes": MODES})
                elif path == "/map.png":
                    png, place = car.map_png()
                    if png is None:
                        self._send(503, b"", "text/plain")
                    else:
                        self._send(200, png, "image/png", [("X-Map", "%.3f %.3f %.4f" % place)])
                else:
                    self._send(404, b"404", "text/plain")
            except OSError:
                self.close_connection = True

        def do_POST(self):
            try:
                raw = self.rfile.read(min(4096, int(self.headers.get("Content-Length") or 0)))
                # A custom header: other web sites open in the browser cannot send it.
                if self.path != "/api/stop" and self.headers.get("X-Car") != "1":
                    self._send(403, {"error": "Thiếu X-Car"})
                    return
                error, extra = None, {}
                if self.path == "/api/start":
                    error = car.start()
                elif self.path == "/api/stop":
                    car.stop()
                elif self.path == "/api/trust":
                    car.driver.trust_yaw()
                elif self.path == "/api/reset":
                    car.reset_map()
                elif self.path == "/api/save":
                    extra["file"] = car.save_map()
                    error = None if extra["file"] else "Chưa có bản đồ."
                elif self.path == "/api/drive":
                    car.set_drive(json.loads(raw.decode("utf-8")))
                elif self.path == "/api/keep":
                    car.keep_speed = {k: car.driver.drive[k] for k in LIMITS}
                    car.save_profile()
                else:
                    self._send(404, {"error": "404"})
                    return
                self._send(409 if error else 200, dict(extra, error=error))
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, {"error": str(exc)})
            except OSError:
                self.close_connection = True

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lidar-only", action="store_true", help="map and preview only, never send /cmd_vel")
    p.add_argument("--config", default=os.path.join(HERE, "config.json"))
    p.add_argument("--code", action="store_true", help="print the code version (as in the logs) and quit")
    args = p.parse_args()
    if args.code:
        print(code_version())
        return
    log("Mã code: %s" % code_version())
    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    # What is known about this particular car (cars/<hostname>.json on the laptop).
    # The second file is there when the last run broke off before it was collected.
    known = {}
    for path in (os.path.join(HERE, "car.json"), os.path.expanduser("~/jnc_data/car.json")):
        try:
            with open(path, encoding="utf-8") as f:
                for section, values in json.load(f).items():
                    known.setdefault(section, {}).update(values)
        except (OSError, ValueError):               # none, or cut off by a power loss
            continue
    for section, values in known.items():
        config.setdefault(section, {}).update(values)
    if known:
        log("Dùng thông số riêng của xe này: %s" % json.dumps(known, ensure_ascii=False))
    cv2.setNumThreads(2)
    folder = os.path.join(os.path.expanduser("~/jnc_data/lidar_runs"), time.strftime("%Y%m%d_%H%M%S"))
    car = Car(config, args.lidar_only, folder)
    car.known = known
    car.connect()
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    control = threading.Thread(target=car.loop)
    control.daemon = True
    control.start()
    watch = threading.Thread(target=car.watch)
    watch.daemon = True
    watch.start()
    server = Server(("0.0.0.0", config["server"]["port"]), make_handler(car))
    web = threading.Thread(target=server.serve_forever)
    web.daemon = True
    web.start()
    log("Trang điều khiển: cổng %d%s" % (config["server"]["port"], " (chỉ xem, không lái)" if args.lidar_only else ""))
    done.wait()
    car.stop("Chương trình thoát")
    car.alive = False
    control.join(1.0)
    for _ in range(5):
        car.send(0.0, 0.0)
        time.sleep(0.02)
    if car.recorder.file is not None:
        car.save_map()
        car.recorder.close()
        log("Dữ liệu lượt chạy: " + folder)
    car.save_profile()
    server.shutdown()
    car.rospy.signal_shutdown("exit")


if __name__ == "__main__":
    main()
