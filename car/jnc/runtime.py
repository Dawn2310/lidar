"""The running car: perception thread, 50 Hz control loop, shared state."""

from __future__ import division

import glob
import math
import os
import threading
import time
import traceback
from binascii import hexlify

import cv2
import numpy as np

from . import config as config_mod
from .calibration import CalibrationError, PAPERS, find_sheet, ground_from_sheet, lens_from_road
from .control import DriveController
from .geometry import GroundModel
from .lap import LapProfile
from .motion import PoseTracker, to_vehicle
from .overlay import VIEW, render
from .perception import Perception, clean_mask


def cpu_temperature():
    temps = []
    for path in glob.glob("/sys/devices/virtual/thermal/thermal_zone*/temp"):
        try:
            with open(os.path.join(os.path.dirname(path), "type")) as f:
                kind = f.read().strip().lower()
            if "pmic" in kind:
                continue  # the Nano's PMIC zone always reads a fixed 100 C
            with open(path) as f:
                temps.append(int(f.read().strip()) / 1000.0)
        except (IOError, OSError, ValueError):
            pass
    return max(temps) if temps else None


class Runtime(object):
    def __init__(self, config, camera, segmenter, link, log=print):
        self.cfg = config
        self.camera = camera
        self.segmenter = segmenter
        self.link = link
        self.log = log
        self.lock = threading.RLock()
        self.vehicle = config["vehicle"]
        self.controller = DriveController(config["vehicle"], config["control"])
        self.tracker = PoseTracker()
        self.lap = LapProfile(config["lap"], self.controller.planner)
        if config["lap"].get("enabled", True):
            self.controller.preview = self.lap.preview
        self.token = hexlify(os.urandom(6)).decode("ascii")
        self.require_key = bool(config["server"].get("require_key", False))
        self.deadman = float(config["server"]["deadman_s"])
        self.heartbeat = None
        self.alive = True
        self.perception = None
        self.ground = None
        self.ground_view = None
        self.calibration = None
        self.load_calibration()
        # Shared outputs
        self.frame = None
        self.frame_stamp = None
        self.processed_at = None
        self.quality = {}
        self.last_cmd = None
        self.stats = {"fps": 0.0, "infer_ms": None, "lane_ms": None, "control_ms": None}
        self.debug_cond = threading.Condition()
        self.debug_jpeg = None
        self.debug_seq = 0
        self.stream_clients = 0
        self.last_debug = 0.0
        self.odom_ok = False
        self.temperature = cpu_temperature()
        self.temp_at = time.monotonic()

    # -- calibration -----------------------------------------------------------------
    def load_calibration(self):
        data = config_mod.read_json(config_mod.CALIBRATION)
        if not data:
            self.log("Chưa có hiệu chuẩn camera: %s" % config_mod.CALIBRATION)
            return
        try:
            self._apply_calibration(GroundModel.from_dict(data), data.get("lane_width_m"))
            self.calibration = data
        except (KeyError, ValueError) as exc:
            self.log("Bỏ qua file hiệu chuẩn hỏng: %s" % exc)

    def _apply_calibration(self, ground, lane_width):
        width = lane_width or self.vehicle["lane_width_m"]
        perception = Perception(ground, self.segmenter.size, width, self.cfg["perception"])
        with self.lock:
            self.ground = ground
            self.ground_view = ground.scaled(*VIEW)
            self.perception = perception
            self.controller.memory.clear()

    def calibrate(self, distance, lateral=0.0, paper="A4"):
        if self.controller.running:
            raise CalibrationError("Dừng xe trước khi hiệu chuẩn.")
        if paper not in PAPERS:
            raise CalibrationError("Khổ giấy không hỗ trợ.")
        frame = self.frame
        if frame is None:
            raise CalibrationError("Chưa có ảnh camera.")
        corners = find_sheet(frame)
        h, w = frame.shape[:2]
        # The sheet is a white hole in the road mask, which mask cleaning fills.
        prob, small = self.segmenter.predict(frame)
        road = clean_mask(cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5, frame)
        distortion, lens_note = lens_from_road(road, (w, h))
        ground = ground_from_sheet(corners, (w, h), distance, lateral, paper, distortion)
        # Measure the lane width through the new calibration.
        probe = Perception(ground, self.segmenter.size, self.vehicle["lane_width_m"], self.cfg["perception"])
        obs, _, _, _ = probe.process(prob, small)
        widths = [x for x in obs.widths if 0.25 <= x <= 1.2]
        lane_width = float(np.median(widths)) if len(widths) >= 5 else None
        data = ground.to_dict()
        data.update({"lane_width_m": lane_width, "paper": paper, "distance_m": distance, "lens": lens_note,
                     "lateral_m": lateral, "corners": corners.tolist(),
                     "created": time.strftime("%Y-%m-%d %H:%M:%S")})
        config_mod.write_json(config_mod.CALIBRATION, data)
        self._apply_calibration(ground, lane_width)
        self.calibration = data
        nearest, _ = ground.image_to_ground(np.array([[w / 2.0, h - 1.0]]))
        return {"lane_width_m": lane_width, "nearest_ground_m": float(nearest[0, 0]),
                "view_m": [float(v) for v in self.perception.bev.view_x], "lens": lens_note}

    # -- commands from the dashboard ------------------------------------------------------
    def start_drive(self):
        with self.lock:
            if self.perception is None:
                return "Chưa hiệu chuẩn camera."
            if self.processed_at is None or time.monotonic() - self.processed_at > 0.5:
                return "Chưa có ảnh camera mới."
            others = self.link.other_publishers()
            if others:
                return "Đang có node khác điều khiển xe: %s" % ", ".join(others)
            if not self.link.chassis_connected():
                return "Driver khung xe chưa nhận lệnh /cmd_vel."
            self.heartbeat = time.monotonic()
            self.lap.unsync()
            self.controller.start()
        return None

    def stop_drive(self, reason="Đã dừng từ bảng điều khiển"):
        with self.lock:
            self.controller.stop(reason)
        self.link.stop()
        self.save_learned()

    def save_learned(self):
        """Keep the learned steering gain for the next session."""
        gain = self.controller.steer_gain
        if abs(gain - self.vehicle.get("steer_gain", 1.0)) > 0.02:
            self.vehicle["steer_gain"] = gain
            try:
                config_mod.save_settings({"vehicle": {"steer_gain": round(gain, 3)}})
            except (IOError, OSError):
                pass

    def beat(self):
        self.heartbeat = time.monotonic()

    def set_settings(self, v_max=None, a_lat=None, deadman=None, edge_margin=None, bend_offset=None, a_decel=None, entry_wide=None):
        changes = {}
        with self.lock:
            self.controller.set_limits(v_max, a_lat, edge_margin, bend_offset, a_decel, entry_wide)
            changes["control"] = {"v_max": self.controller.planner.v_max, "a_lat": self.controller.planner.a_lat,
                                  "edge_margin_m": self.controller.edge_margin,
                                  "bend_offset_m": self.controller.bend_offset,
                                  "a_decel": self.controller.a_dec,
                                  "entry_wide_m": self.controller.entry_wide}
            if deadman is not None:
                self.deadman = max(0.0, min(float(deadman), 10.0))
                changes["server"] = {"deadman_s": self.deadman}
        config_mod.save_settings(changes)

    def reset_lap(self):
        with self.lock:
            self.lap.reset()

    # -- perception thread -------------------------------------------------------------
    def perception_loop(self):
        seq = None
        last = None
        while self.alive:
            item = self.camera.wait(seq, 0.5)
            if item is None:
                continue
            frame, stamp, seq = item
            try:
                prob, small = self.segmenter.predict(frame)
                self.stats["infer_ms"] = self.segmenter.last_ms
                t0 = time.monotonic()
                with self.lock:
                    pose = self.tracker.pose_at(stamp)
                    prior = self.controller.prior_for(pose)
                    perception = self.perception
                obs = grid = None
                if perception is not None:
                    obs, _, grid, quality = perception.process(prob, small, prior)
                    with self.lock:
                        self.controller.observe(stamp, obs.centres, obs.kinds, pose, quality, time.monotonic())
                        self.quality = quality
                now = time.monotonic()
                self.stats["lane_ms"] = 1000.0 * (now - t0)
                if last is not None and now > last:
                    self.stats["fps"] += 0.1 * (1.0 / (now - last) - self.stats["fps"])
                last = now
                self.frame, self.frame_stamp, self.processed_at = frame, stamp, now
                # The debug picture costs CPU on the Jetson: a few frames a second
                # are enough to watch, and none while nobody is watching.
                if self.stream_clients > 0 and now - self.last_debug >= 1.0 / 6:
                    self.last_debug = now
                    self._publish_debug(frame, prob, obs, grid, pose)
            except Exception:
                self.log("Lỗi xử lý ảnh:\n" + traceback.format_exc())
                time.sleep(0.05)

    def _publish_debug(self, frame, prob, obs, grid, pose):
        with self.lock:
            memory = self.controller.memory.points
            memory_v = to_vehicle(memory, pose) if memory is not None else None
            cmd = self.last_cmd
            target = None
            if cmd is not None and "target" in cmd.info:
                target = cmd.info["target"]
            ground_view = self.ground_view
            bev = self.perception.bev if self.perception is not None else None
        lines = []
        if cmd is not None:
            lines.append("%s %s" % (cmd.mode, cmd.reason) if cmd.reason else cmd.mode)
            lines.append("v %.2f m/s  steer %+.2f" % (cmd.speed, cmd.steer))
        lines.append("%.0f fps  %s %.0f ms" % (self.stats["fps"], self.segmenter.name, self.stats["infer_ms"] or 0))
        if ground_view is None:
            lines.append("CHUA HIEU CHUAN")
        view = render(frame, prob, ground_view, obs, memory_v, target, lines, grid, bev)
        ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.debug_cond:
                self.debug_jpeg = jpeg.tobytes()
                self.debug_seq += 1
                self.debug_cond.notify_all()

    def stream_open(self, delta):
        with self.debug_cond:
            self.stream_clients = max(0, self.stream_clients + delta)

    def wait_debug(self, seq, timeout=1.0):
        with self.debug_cond:
            if self.debug_seq == seq:
                self.debug_cond.wait(timeout)
            return self.debug_jpeg, self.debug_seq

    def snapshot(self, quality=95):
        frame = self.frame
        if frame is None:
            return None
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return jpeg.tobytes() if ok else None

    # -- control loop --------------------------------------------------------------------
    def control_loop(self):
        period = 1.0 / self.cfg["control"]["rate_hz"]
        yaw_from_odom = self.cfg["ros"].get("yaw_source") == "odom"
        wheelbase = self.vehicle["wheelbase_m"]
        next_tick = time.monotonic()
        was_running = False
        while self.alive:
            t = time.monotonic()
            odom = self.link.latest_odom()
            with self.lock:
                c = self.controller
                self.odom_ok = odom is not None and t - odom[0] < 0.3
                v = odom[1] if self.odom_ok else c.v_cmd
                omega = odom[2] if (self.odom_ok and yaw_from_odom) else v * c.curvature_now()
                self.tracker.update(t, v, omega)
                self.lap.update(t, v, c.curvature_now())
                if (c.running and self.deadman > 0 and self.heartbeat is not None
                        and t - self.heartbeat > self.deadman):
                    c.stop("Mất kết nối bảng điều khiển %.1f s" % (t - self.heartbeat))
                cmd = c.step(t, self.tracker.pose_at(t), v, self.processed_at)
                self.last_cmd = cmd
            spent = 1000.0 * (time.monotonic() - t)
            prev = self.stats["control_ms"]
            self.stats["control_ms"] = spent if prev is None else prev + 0.05 * (spent - prev)
            # Publish only while driving, so a teleop node can use /cmd_vel when idle.
            if c.running:
                self.link.send(cmd.speed, cmd.steer)
            elif was_running:
                self.link.stop()
            was_running = c.running
            if t - self.temp_at > 5.0:
                self.temp_at = t
                self.temperature = cpu_temperature()
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()

    # -- dashboard state -------------------------------------------------------------------
    def state(self):
        with self.lock:
            cmd = self.last_cmd
            c = self.controller
            q = dict(self.quality)
            info = dict(cmd.info) if cmd is not None else {}
            state = {
                "time": time.monotonic(),
                "running": c.running,
                "mode": cmd.mode if cmd is not None else "IDLE",
                "reason": (cmd.reason if cmd is not None else "") or c.reason,
                "speed_cmd": cmd.speed if cmd is not None else 0.0,
                "steer_cmd": cmd.steer if cmd is not None else 0.0,
                "speed_meas": info.get("v_meas"),
                "limit": info.get("limit"),
                "lane_error_m": info.get("lane_error"),
                "seen_ahead_m": info.get("seen_ahead"),
                "path_ahead_m": info.get("path_ahead"),
                "blind_m": info.get("blind_distance"),
                "lookahead_m": info.get("lookahead"),
                "odom_ok": self.odom_ok,
                "steer_gain": c.steer_gain,
                "require_key": self.require_key,
                "lane": {k: q.get(k) for k in ("observed_m", "both_fraction", "lane_width_m", "offset_m")},
                "lap": self.lap.summary(),
                "clearance_m": info.get("clearance"),
                "settings": {"v_max": c.planner.v_max, "a_lat": c.planner.a_lat, "deadman_s": self.deadman,
                             "edge_margin_m": c.edge_margin, "bend_offset_m": c.bend_offset, "a_decel": c.a_dec, "entry_wide_m": c.entry_wide,
                             "max_speed": self.vehicle["max_speed"]},
                "perception": {"fps": round(self.stats["fps"], 1), "infer_ms": self.stats["infer_ms"],
                               "lane_ms": self.stats["lane_ms"], "control_ms": self.stats["control_ms"],
                               "update_hz": round(1.0 / max(0.01, c.update_interval), 1),
                               "backend": self.segmenter.name},
                "calibrated": self.perception is not None,
                "calibration": {k: self.calibration.get(k) for k in ("created", "lane_width_m", "distance_m", "paper")}
                if self.calibration else None,
                "chassis": self.link.chassis_connected(),
                "temperature_c": self.temperature,
            }
        return state
