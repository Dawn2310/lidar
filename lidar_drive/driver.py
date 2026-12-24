"""The lidar driver without ROS: odometry and scans in, speed and steering out.

The same class runs on the car (drive_lidar.py) and in the simulator (sim.py).
Avoidance uses only the last scans placed with odometry, so it keeps working
when the map is wrong; the map only tells which way leads on.
"""

from __future__ import division

import math
import os
import sys
import threading
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from motion import PoseTracker, advance, to_vehicle  # noqa: E402
from planner import Explorer, HeadingField, LocalPlanner  # noqa: E402
from slam import GridSlam, between, compose, transform  # noqa: E402

V_UNPROVEN = 0.25      # m/s
# A lidar that keeps sending turns without echoes is broken, not looking at an
# empty room: such a turn is dropped (the car stops on "Mất lidar" as if it had
# none), and after a broken stretch GOOD_RUN good turns are needed again.
# A turn that only misses part of its echoes (something right at the lidar
# hides a sector) is still used: its other points are right, and the map keeps
# what earlier turns saw there.
MIN_ECHOES = 10        # fewer echoes than this in a turn: broken
GOOD_RUN = 3
# Going forward and back without getting anywhere: within LOOP_WINDOW_S the
# wheels covered LOOP_TRAVEL_M, the car changed direction LOOP_FLIPS times, yet
# it never left a circle of LOOP_RADIUS_M. Then the way it keeps trying is shut
# for LOOP_SHUT_S; the third time within LOOP_FORGET_S the car stops.
LOOP_WINDOW_S, LOOP_TRAVEL_M, LOOP_FLIPS, LOOP_RADIUS_M = 12.0, 1.2, 3, 0.30
LOOP_SHUT_S, LOOP_GIVE_UP, LOOP_FORGET_S = 60.0, 3, 90.0


class Output(object):
    __slots__ = ("speed", "steer", "mode", "reason")

    def __init__(self, speed, steer, mode, reason=""):
        self.speed, self.steer, self.mode, self.reason = speed, steer, mode, reason


class LidarDriver(object):
    def __init__(self, config):
        self.car, self.drive = config["car"], config["drive"]
        self.v_max = self.drive["v_max"]
        self.local = LocalPlanner(self.car, self.drive)
        self.explorer = Explorer(self.car, self.drive)
        self.slam = GridSlam(**config["map"])
        self.tracker = PoseTracker()
        self.lock = threading.RLock()
        self.clouds = deque(maxlen=3)          # obstacle points in the odometry frame
        self.bumps = []                        # (until, odometry points, map points) the car cannot pass
        self.gain = self.car.get("steer_gain", 1.0)
        self.curv_cmd = self.curv_lag = 0.0    # commanded tyre curvature, and after the servo lag
        self.scan_time = self.odom_time = None
        self.good_run, self.scan_fault = 0, None
        self.prev_ranges = None
        self.fix = None                        # (map pose, odometry pose) of the last scan
        self.want_reset = False
        self.clockwise = bool(self.car.get("lidar_clockwise", True))
        self.sweep_votes, self.sweep_known = 0.0, False
        self.yaw = float(self.car["lidar_yaw_deg"])
        self.yaw_known = bool(self.car.get("lidar_checked", False))
        self.notes = []                        # what was found out about this car, for the log
        self.explore_at = -1.0
        self.background = None                 # thread looking for the way; None: do it in place
        self.route_delay, self.route_wait = 0.0, []
        self.running = False
        # Seconds the car turned the way it was told. A car whose steering an
        # earlier run measured is not held at walking speed until the first bend.
        self.steered = 0.3 if self.car.get("steer_checked") or self.car.get("steer_gain", 1.0) != 1.0 else 0.0
        self.waiting = False                   # stand still for now, the run goes on later
        self.reason = "Chưa bắt đầu"
        self.v_meas = 0.0
        self.distance = 0.0
        self.plan = None
        self._halt()

    def _halt(self):
        self.v_cmd = 0.0
        self.kappa_cmd = 0.0
        self.t_last = None
        self.backing = None                    # {"legs", "from", ...} while backing out or turning round
        self.pause_until = 0.0
        self.useless, self.turn_again_at = 0.0, 0.0
        self.search = None                     # {"legs": ...} once plan_turn is done
        self.slow_since = None
        self.blocked_since = None
        self.nudge = None                      # {"slam", "odom", ...} while checking the lidar direction
        self.against = 0.0                     # seconds spent turning against the steering
        self.backed_at, self.tries = None, 0   # where the car last backed out, how often there
        self.track = deque()                   # (t, wheel distance, x, y) every 0.25 s while driving
        self.flips, self.gear = deque(), 0     # times the car changed direction, last direction
        self.traps = getattr(self, "traps", [])

    def start(self):
        with self.lock:
            self._halt()
            self.running, self.reason = True, ""

    def stop(self, reason="Đã dừng"):
        with self.lock:
            self.running, self.reason = False, reason

    def reset_map(self):
        self.want_reset = True                 # done by the scan thread, which owns the map

    # -- sensors ------------------------------------------------------------------------
    def on_odom(self, t, v, omega):
        with self.lock:
            if self.odom_time is not None:
                self.distance += abs(v) * min(0.2, max(0.0, t - self.odom_time))
                self._learn_gain(min(0.2, max(0.0, t - self.odom_time)), v, omega)
            self.tracker.update(t, v, omega)
            self.v_meas, self.odom_time = v, t

    def _learn_gain(self, dt, v, omega):
        """Measure how sharply the car really turns for the commanded steering.
        Servo play and tyre slip make it turn wider than the geometry says, and
        gaps it seems to fit through then are a few centimetres too tight."""
        self.curv_lag += (self.curv_cmd - self.curv_lag) * min(1.0, dt / 0.12)
        if abs(v) > 0.10 and abs(self.curv_lag) > 0.8 and abs(self.curv_cmd - self.curv_lag) < 0.15:
            ratio = omega / (v * self.curv_lag)
            # Turning against the command: a wrong sign somewhere. Never drive on.
            self.against = self.against + dt if ratio < -0.3 else 0.0
            if self.against > (0.4 if self.steered > 0.3 else 0.2) and self.running:
                self.stop("Xe quay ngược chiều lệnh lái, kiểm tra chiều servo và con quay")
            if 0.4 < ratio < 1.6:
                self.steered += dt
                self.gain += 0.8 * dt * (ratio - self.gain)
                self.gain = min(1.3, max(0.6, self.gain))

    def place_scan(self, t_start, t_end, ranges, angle_min, angle_inc, range_min, range_max):
        """Filtered echoes in the odometry frame, each placed where the car was
        when that beam was measured (one turn of the lidar takes 0.13 s)."""
        n = len(ranges)
        r = np.where(np.isfinite(ranges), ranges, 0.0)
        ok = (r > range_min) & (r < range_max)
        # A lone echo without neighbours counts only if the scan before had it too.
        near = np.zeros(n, bool)
        for k in (-2, -1, 1, 2):
            near |= np.abs(np.roll(r, k) - r) < 0.06 + 0.04 * r
        if self.prev_ranges is not None and len(self.prev_ranges) == n:
            for k in range(-5, 6):
                near |= np.abs(np.roll(self.prev_ranges, k) - r) < 0.12
        self.prev_ranges = np.where(ok, r, 0.0)
        ok &= near
        a = angle_min + np.arange(n) * angle_inc + math.radians(self.yaw)
        x, y = self.car["lidar_x_m"] + r * np.cos(a), r * np.sin(a)
        f = np.arange(n) / max(1.0, n - 1.0)
        p0, p1 = self.tracker.pose_at(t_start), self.tracker.pose_at(t_end)
        # Clockwise: the beam measured last is listed first.
        world, other = (self._unroll(x[ok], y[ok], g[ok], p0, p1)
                        for g in ((1.0 - f, f) if self.clockwise else (f, 1.0 - f)))
        return world, other, p0, p1

    @staticmethod
    def _unroll(x, y, f, p0, p1):
        th = p0[2] + f * (p1[2] - p0[2])
        c, s = np.cos(th), np.sin(th)
        return np.c_[p0[0] + f * (p1[0] - p0[0]) + c * x - s * y, p0[1] + f * (p1[1] - p0[1]) + s * x + c * y]

    def _check_sweep(self, world, other, p0, p1, delta):
        """Find the lidar's turning direction: while the car turns, only the
        right one makes the scan fit the map. The wrong one bends every wall."""
        if self.sweep_known or self.slam.scans < 8 or abs(p1[2] - p0[2]) < 0.05:
            return
        self.sweep_votes += (self.slam.fit(to_vehicle(world, p1), delta)
                             - self.slam.fit(to_vehicle(other, p1), delta))
        if abs(self.sweep_votes) > 1.5:
            self.sweep_known = True
            if self.sweep_votes < 0:
                self.clockwise = not self.clockwise
                self.notes.append("Lidar quay ngược với cấu hình: đã tự đổi lidar_clockwise thành %s và vẽ lại bản đồ."
                                  % str(self.clockwise).lower())
                self.want_reset = True          # the map so far was drawn with bent walls

    def _check_yaw(self, pose):
        """Compare the nudge forward (wheels) with how the walls moved (lidar)."""
        n = self.nudge
        if self.yaw_known or n is None or n["slam"] is None:
            return
        wheels, seen = between(n["odom"], pose), between(n["slam"], self.slam.pose)
        d, m = math.hypot(*wheels[:2]), math.hypot(*seen[:2])
        if d < 0.09:
            return
        angle = math.degrees(math.atan2(seen[1], seen[0]) - math.atan2(wheels[1], wheels[0]))
        turn = int(round(angle / 90.0)) % 4
        if not 0.6 < m / d < 1.5 or abs((angle - 90.0 * turn + 180.0) % 360.0 - 180.0) > 25.0:
            return                              # unclear; the nudge ends by itself
        self.yaw_known, self.nudge = True, None
        if turn:
            self.yaw = (self.yaw - 90.0 * turn) % 360.0
            self.notes.append("Lidar lắp khác cấu hình: đã tự đổi lidar_yaw_deg thành %.0f." % self.yaw)
            self.want_reset = True
            self.clouds.clear()                 # placed in the wrong direction
            self.scan_time = None               # wait for a scan in the right one
        else:
            self.notes.append("Hướng lắp lidar đúng như cấu hình (%.0f độ)." % self.yaw)

    def trust_yaw(self):
        """The person compared the map with the real surroundings: it is right."""
        with self.lock:
            self.yaw_known, self.nudge = True, None
            self.reason = "Đã xác nhận hướng lidar, bấm Chạy"
            self.notes.append("Hướng lắp lidar (%.0f độ) do người lái xác nhận." % self.yaw)

    def _nudge(self, t, pose):
        """First metres on an unknown car: creep 10 cm straight ahead to learn
        which way the lidar is mounted. Until then "ahead" may be any side, so
        all four must be free."""
        if self.nudge is None:
            points = to_vehicle(np.vstack(self.clouds), pose) - (self.car["lidar_x_m"], 0.0)
            room = 9.0
            for k in range(4):
                c, s = (1, 0, -1, 0)[k], (0, 1, 0, -1)[k]
                x = c * points[:, 0] - s * points[:, 1] + self.car["lidar_x_m"]
                y = s * points[:, 0] + c * points[:, 1]
                lane = x[(np.abs(y) < self.car["half_width_m"] + 0.03) & (x > self.car["front_m"] - 0.05)]
                room = min(room, lane.min() - self.car["front_m"]) if len(lane) else room
            if room < 0.16:                     # 11 cm of nudge and the stopping distance
                self.stop("Xe lạ, chưa biết lidar lắp hướng nào mà quanh xe lại hẹp. Nếu tường và thùng trên "
                          "bản đồ nằm đúng phía so với mũi xe thì bấm Bản đồ đúng hướng")
                return Output(0.0, 0.0, "IDLE", self.reason)
            self.nudge = {"slam": self.map_pose(pose), "odom": pose, "from": self.distance, "since": t}
        if self.distance - self.nudge["from"] > 0.15 or t - self.nudge["since"] > 4.0:
            self.stop("Chưa xác định được hướng lidar (bánh trượt hoặc xung quanh quá trống), thử lại ở gần tường")
            return Output(0.0, 0.0, "IDLE", self.reason)
        moving = self.distance - self.nudge["from"] < 0.11          # then stand until the scans catch up
        return Output(self.drive["v_min"] if moving else 0.0, 0.0, "DRIVE", "Nhích lên để kiểm tra hướng lidar")

    def scan_health(self, ranges, range_min, range_max, t_end):
        """True if this turn can be used; else the reason is kept in scan_fault."""
        r = np.asarray(ranges, float)
        n = int(np.count_nonzero(np.isfinite(r) & (r > range_min) & (r < range_max)))
        if self.scan_time is not None and t_end <= self.scan_time:
            why = "Thời gian lidar không tăng"
        elif n < MIN_ECHOES:
            why = "Lidar chỉ có %d điểm đo" % n
        else:
            self.good_run += 1
            if self.scan_fault is not None and self.good_run < GOOD_RUN:
                return False                    # just back: wait for a few good turns
            self.scan_fault = None
            return True
        self.scan_fault, self.good_run = why, 0
        return False

    def on_scan(self, t_start, t_end, ranges, angle_min, angle_inc, range_min=0.15, range_max=12.0):
        with self.lock:
            if self.odom_time is None:
                return
            if not self.scan_health(ranges, range_min, range_max, t_end):
                return
            world, other, before, pose = self.place_scan(t_start, t_end, np.asarray(ranges, float), angle_min,
                                                         angle_inc, range_min, range_max)
            self.clouds.append(world)
            self.scan_time = t_end
            if self.want_reset:
                self.want_reset = False
                self.slam.reset()
                self.explorer = Explorer(self.car, self.drive)      # a running search keeps the old one
                self.route_wait = []
                self.fix = None
                self.bumps = []
            delta = (0.0, 0.0, 0.0) if self.fix is None else between(self.fix[1], pose)
        # The map is updated outside the lock: steering must not wait for it.
        self._check_sweep(world, other, before, pose, delta)
        # Until the direction is known, only draw scans it cannot have bent.
        draw = self.sweep_known or abs(pose[2] - before[2]) < 0.02
        self.slam.update(to_vehicle(world, pose), delta, t_end, draw)
        self.fix = (self.slam.pose, pose)
        if self.slam.poor >= self.slam.LOST_AFTER:
            self.want_reset = True              # start a new map from what the lidar sees now
            if self.running:
                self.notes.append("Xung quanh khác hẳn bản đồ (xe bị nhấc hoặc vật cản bị dời): vẽ lại từ đầu.")
        with self.lock:
            self._check_yaw(pose)
        if self.route_wait and t_end >= self.route_wait[0][0]:          # simulation: the way takes time to find
            self.explorer.field = self.route_wait.pop(0)[1]
        if (t_end - self.explore_at > 0.5 or t_end < self.explore_at) and not self.route_wait:
            if self.background is None:
                self.explore_at = t_end
                self._find_way(t_end)
            elif not self.background.is_alive():
                self.explore_at = t_end
                self.background = threading.Thread(target=self._find_way, args=(t_end,))
                self.background.daemon = True
                self.background.start()

    def _find_way(self, t):
        """Where to go next. Takes most of a second on the Jetson, so there it has its own thread."""
        explorer, old = self.explorer, self.explorer.field
        with self.lock:
            fix, clouds = self.fix, list(self.clouds)
        live = transform(to_vehicle(np.vstack(clouds), fix[1]), fix[0]) if clouds and fix else ()
        explorer.update(self.slam.snapshot(), t, [p for b in list(self.bumps) for p in b[2]], live)
        if self.route_delay:
            self.route_wait = [(t + self.route_delay, explorer.field)]
            explorer.field = old

    def map_pose(self, odom_pose):
        fix = self.fix
        return (0.0, 0.0, 0.0) if fix is None else compose(fix[0], between(fix[1], odom_pose))

    # -- control ------------------------------------------------------------------------
    def obstacles(self, pose, t):
        self.bumps = [b for b in self.bumps if t < b[0]]
        clouds = list(self.clouds) + [b[1] for b in self.bumps]
        return to_vehicle(np.vstack(clouds), pose) if clouds else np.zeros((0, 2))

    def steer_of(self, kappa):
        limit = self.car["max_steer_rad"]
        return max(-limit, min(limit, math.atan(kappa / self.gain * self.car["wheelbase_m"])))

    def step(self, t):
        with self.lock:
            if abs(self.gain - self.local.gain) > 0.03:
                self.local.set_gain(self.gain)
            out = self._step(t)
            self._watch_loop(t, out.speed)
            self.curv_cmd = math.tan(out.steer) / self.car["wheelbase_m"]
            return out

    def _close_off(self, t, pose, seconds):
        """Remember an obstacle right in front of the car."""
        w = self.car["half_width_m"]
        line = np.c_[np.full(9, self.car["front_m"] + 0.03), np.linspace(-w, w, 9)]
        self.bumps.append((t + seconds, transform(line, pose), transform(line, self.map_pose(pose)).tolist()))

    def _hold(self, reason, mode="HOLD"):
        self.v_cmd = 0.0
        return Output(0.0, self.steer_of(self.kappa_cmd), mode, reason)

    def _step(self, t):
        cfg = self.drive
        dt = 0.0 if self.t_last is None else min(0.15, max(0.0, t - self.t_last))
        self.t_last = t
        fault = None
        if self.odom_time is None or t - self.odom_time > cfg["odom_timeout_s"]:
            fault = "Mất odometry"
        elif self.scan_time is None or t - self.scan_time > cfg["scan_timeout_s"]:
            fault = self.scan_fault or "Mất lidar"
        if fault:
            self.plan = None
            return self._hold(fault, "HOLD" if self.running else "IDLE")

        pose = self.tracker.pose_at(t)
        ahead = advance(pose, self.v_meas, self.kappa_cmd, cfg["delay_s"])
        to_go = self.explorer.to_go(self.map_pose(ahead))
        plan = self.local.plan(self.obstacles(ahead, t), self.kappa_cmd, to_go, abs(self.v_meas))
        self.plan = dict(plan, origin=ahead)
        if not self.running:
            self._halt()
            return Output(0.0, 0.0, "IDLE", self.reason)
        if self.waiting:
            self._halt()
            return Output(0.0, 0.0, "HOLD", "Mất trang web, xe đứng chờ nối lại")
        if not self.yaw_known:
            self.plan = None
            return self._nudge(t, pose)
        if self.backing is not None:
            return self._back(t, dt, plan)
        if t < self.pause_until:
            return self._hold("Đổi chiều")

        self._watch_stuck(t, pose)
        if plan["free"] < 0.24:
            # Ahead, left and right are blocked. Wait a moment (a person may just walk by),
            # then back out or turn round.
            self.blocked_since = t if self.blocked_since is None else self.blocked_since
            if t - self.blocked_since > 0.4 and abs(self.v_meas) < 0.05:
                found = self._begin_turn(t, plan, to_go)
                if found or found is None:
                    return self._hold(self.backing["name"] if found else "Bị chặn ba phía, đang tìm đường quay đầu", "REVERSE")
                # No such way within reach: back off on one arc and look again.
                again = self.backed_at is not None and math.hypot(pose[0] - self.backed_at[0],
                                                                  pose[1] - self.backed_at[1]) < 0.5
                self.tries = self.tries + 1 if again else 0
                if self.tries >= 2:             # this gap is too tight: take another way
                    self._close_off(t, pose, 45.0)
                back = self.local.plan_reverse(plan["field"], to_go, self.tries)
                if back is None:
                    return self._hold("Bị kẹt cả trước lẫn sau")
                self.backing = {"legs": [(-1, back["kappa"], back["length"])], "from": self.distance, "since": t,
                                "name": "Lùi để thoát"}
                self.pause_until = t + 0.3
                self.kappa_cmd = back["kappa"]
                self.backed_at = pose[:2]
            return self._hold("Vật cản trước mặt")
        self.blocked_since = None
        # Open ahead but it leads nowhere: turn round here instead of at the end of it.
        self.useless = self.useless + dt if plan["lead"] > 0.6 * HeadingField.FAR else 0.0
        if self.useless > 0.5 and t > self.turn_again_at:
            if abs(self.v_meas) > 0.05:
                return self._hold("Phía trước là ngõ cụt")
            found = self._begin_turn(t, plan, to_go)
            if found is None:
                return self._hold("Phía trước là ngõ cụt, đang tìm đường quay đầu", "REVERSE")
            self.useless, self.turn_again_at = 0.0, t + 5.0
            if found:
                return self._hold(self.backing["name"], "REVERSE")
        self.search = None                      # driving on: a half-done search is out of date

        self.kappa_cmd = plan["kappa"]
        room = max(0.0, plan["free"] - cfg["stop_gap_m"])
        # Slow down in time for the turns the way ahead needs, not only for the
        # arc driven now: at full speed the car otherwise came into a turn too
        # fast to make it and ended in the corner.
        reach = abs(self.v_meas) * cfg["delay_s"]
        bend = min([math.sqrt(cfg["a_lat"] / max(0.3, k) + 2 * cfg["a_brake"] * max(0.0, s - reach))
                    for s, k in self.explorer.bends(to_go, self.local.kappa_max)] or [9.0])
        # No speeding before a first bend showed that the steering works.
        limit = min(self.v_max, V_UNPROVEN if self.steered < 0.3 else self.v_max, math.sqrt(2 * cfg["a_brake"] * room), bend,
                    math.sqrt(cfg["a_lat"] / max(0.05, abs(plan["kappa"]))),
                    cfg["v_tight"] + cfg["v_per_gap"] * plan["clear"])
        self.v_cmd = min(limit, self.v_cmd + cfg["a_accel"] * dt)
        return Output(max(self.v_cmd, min(cfg["v_min"], self.v_max)), self.steer_of(self.kappa_cmd),
                      "DRIVE", self.explorer.mode)

    def _begin_turn(self, t, plan, to_go):
        """Look for a way out by going forward and back. True if there is one,
        None while still looking (0.8 s on the Jetson; the car stands still)."""
        if self.search is None:
            way = (lambda x, y, th: to_go(x, y, th, True)) if to_go is not None else (lambda x, y, th: 0.0 * x)
            self.search = search = {}

            def look():
                try:
                    search["legs"] = self.local.plan_turn(plan["field"], way)
                finally:
                    search.setdefault("legs", None)
            if self.background is None:
                look()
            else:
                thread = threading.Thread(target=look)
                thread.daemon = True
                thread.start()
        if "legs" not in self.search:
            return None
        legs, self.search = self.search["legs"], None
        if not legs:
            return False
        turned = abs(sum(gear * kappa * length for gear, kappa, length in legs))
        self.backing = {"legs": legs, "from": self.distance, "since": t,
                        "name": "Quay đầu" if turned > 1.6 else "Lùi để thoát"}
        self.pause_until = t + 0.3
        self.kappa_cmd = legs[0][1]
        return True

    def _back(self, t, dt, plan):
        """Drive the pieces found by ``plan_turn``."""
        b = self.backing
        gear, kappa, length = b["legs"][0]
        self.kappa_cmd = kappa
        if t < self.pause_until:                # let the wheels turn before moving
            return self._hold(b["name"], "REVERSE")
        done = self.distance - b["from"]
        left = length - done
        room = self.local.room_along(plan["field"], gear, kappa, min(max(left, 0.0), 0.4) + 0.06)
        if left < 0.015 + 0.1 * abs(self.v_meas) or room < 0.05 or t - b["since"] > 8.0:
            swap = len(b["legs"]) < 2 or b["legs"][1][0] != gear
            if left > 0.05 or len(b["legs"]) < 2:
                b["legs"] = []                  # something in the way, or the end: look again from here
            else:
                b["legs"] = b["legs"][1:]
                b["from"], b["since"] = self.distance, t
            if not b["legs"]:
                self.backing = self.blocked_since = self.slow_since = None
                self.pause_until = t + 0.3
                return self._hold("Đổi chiều")
            if swap:
                self.pause_until = t + 0.35
                return self._hold(b["name"], "REVERSE")
            gear, self.kappa_cmd, _ = b["legs"][0]
        if gear > 0 and all(leg[0] > 0 for leg in b["legs"]) and plan["free"] > 0.6:
            self.backing = self.blocked_since = self.slow_since = None      # the way ahead is open
        self.v_cmd = min(self.drive["v_reverse"], self.v_cmd + self.drive["a_accel"] * dt)
        return Output(gear * max(self.v_cmd, self.drive["v_min"]), self.steer_of(self.kappa_cmd),
                      "DRIVE" if gear > 0 else "REVERSE", b["name"])

    def _watch_loop(self, t, speed):
        """Forward, back, forward, back on the same spot: shut that way."""
        if not self.running or self.waiting:
            self.track.clear()
            self.flips.clear()
            return
        gear = 1 if speed > 0.02 else (-1 if speed < -0.02 else 0)
        if gear:
            if self.gear and gear != self.gear:
                self.flips.append(t)
            self.gear = gear
        if not self.track or t - self.track[-1][0] >= 0.25:
            pose = self.tracker.pose_at(t)
            self.track.append((t, self.distance, pose[0], pose[1]))
        while self.track and t - self.track[0][0] > LOOP_WINDOW_S:
            self.track.popleft()
        while self.flips and t - self.flips[0] > LOOP_WINDOW_S:
            self.flips.popleft()
        if (len(self.flips) < LOOP_FLIPS or t - self.track[0][0] < 0.8 * LOOP_WINDOW_S
                or self.track[-1][1] - self.track[0][1] < LOOP_TRAVEL_M):
            return
        xy = np.array([(x, y) for _, _, x, y in self.track])
        if np.hypot(*(xy - xy.mean(axis=0)).T).max() > LOOP_RADIUS_M:
            return
        self.traps = [x for x in self.traps if t - x < LOOP_FORGET_S] + [t]
        self.track.clear()
        self.flips.clear()
        if len(self.traps) >= LOOP_GIVE_UP:
            self.notes.append("Xe tiến lùi mãi ở một chỗ, đã thử %d lần: dừng." % len(self.traps))
            self.stop("Tiến lùi mãi ở một chỗ, không tìm được đường thoát")
            return
        self.notes.append("Xe tiến lùi mãi ở một chỗ: chặn hướng này %.0f s, tìm đường khác." % LOOP_SHUT_S)
        self._close_off(t, self.tracker.pose_at(t), LOOP_SHUT_S)
        self.backing = self.search = None
        self.tries = 0
        self.pause_until = t + 0.3

    def _watch_stuck(self, t, pose):
        """Wheels driven but the car does not move: it touches something the
        lidar cannot see (too low). Remember an obstacle there; the next plan
        is then blocked and the car backs out."""
        if self.v_cmd < 0.10 or abs(self.v_meas) > 0.03:
            self.slow_since = None
            return
        self.slow_since = t if self.slow_since is None else self.slow_since
        if t - self.slow_since > 1.2:
            self._close_off(t, pose, 30.0)
            self.slow_since = None
