"""Drive controller: path memory, latency compensation, steering and speed.

Perception hands over each traced centre line together with the pose the car
had when the frame was captured. The line is stored in the odom frame, so at
every control tick (50 Hz) it can be re-expressed in the pose the car will
have when the command takes effect: current odometry pose advanced by the
actuator delay. A missed frame therefore does not freeze the steering; the
controller keeps following the last line while odometry moves the car along
it, at reduced speed and for a bounded time.
"""

from __future__ import division

import math

import numpy as np

from .memory import LaneMemory
from .motion import advance, to_odom, to_vehicle
from .planning import PurePursuit, SpeedPlanner, curvature_profile


class Command(object):
    __slots__ = ("speed", "steer", "mode", "reason", "info")

    def __init__(self, speed, steer, mode, reason="", info=None):
        self.speed = speed
        self.steer = steer
        self.mode = mode
        self.reason = reason
        self.info = info or {}


class DriveController(object):
    def __init__(self, vehicle, control):
        self.pursuit = PurePursuit(
            wheelbase=vehicle["wheelbase_m"], max_steer=vehicle["max_steer_rad"],
            ld_base=control["lookahead_base_m"], ld_gain=control["lookahead_gain_s"],
            ld_min=control["lookahead_min_m"], ld_max=control["lookahead_max_m"])
        self.kappa_steer_max = math.tan(vehicle["max_steer_rad"]) / vehicle["wheelbase_m"]
        self.planner = SpeedPlanner(
            v_max=control["v_max"], a_lat=control["a_lat"], a_brake=control["a_brake"],
            v_creep=control["v_creep"], kappa_limit=self.kappa_steer_max,
            v_tight=control.get("v_tight", 0.45),
            reserve_start=control.get("steer_reserve_start", 0.5),
            reserve_full=control.get("steer_reserve_full", 0.75),
            curvature_window=control.get("curvature_window_m", 0.15))
        self.max_speed_limit = vehicle["max_speed"]
        self.steer_tau = vehicle["steer_time_constant_s"]
        self.delay = control["actuator_delay_s"]
        self.a_acc = control["a_accel"]
        self.a_dec = control["a_decel"]
        self.cmd_headroom = float(control.get("cmd_headroom", 0.15))
        self.steer_rate = control["steer_rate_rad_s"]
        self.frame_timeout = control["frame_timeout_s"]
        self.coast_after = control["coast_after_s"]
        self.coast_time = control["coast_time_s"]
        self.coast_distance = control["coast_distance_m"]
        self.coast_speed = control["coast_speed"]
        self.uncertain_speed = control["uncertain_speed"]
        self.confident_length = control["confident_length_m"]
        self.short_view_ramp = bool(control.get("short_view_ramp", False))
        self.short_view_top = float(control.get("short_view_top", 0.75))
        self.tight_lookahead = control["tight_lookahead"]
        self.memory = LaneMemory()
        self.odometer = 0.0
        self._tick = 0
        self._plan = None
        self._preview = None
        self._plan_prev_raw = 9.0
        self.plan_debounce = bool(control.get("plan_debounce", False))
        self.update_interval = 0.033      # shown on the dashboard only
        self._last_frame = None
        self.steer_gain = float(vehicle.get("steer_gain", 1.0))
        self.adapt_gain = bool(control.get("adapt_steer_gain", True))
        self.gain_time = float(control.get("steer_gain_time_s", 4.0))
        # Buffer between the wheels and the painted line (0 = off, as in `final`).
        self.edge_margin = 0.0
        # Outward shift of the steering target in bends (0 = off, as in `final`).
        self.bend_offset = 0.0
        # Wide entry: drift to the outside before a bend (0 = off, as in `final`).
        self.entry_wide = 0.0
        self.car_half_width = float(vehicle.get("car_half_width_m", 0.09))
        self.lane_width = float(vehicle.get("lane_width_m", 0.5))
        self.running = False
        self.reason = "Chưa bắt đầu"
        self.preview = None          # optional callable(path_vehicle) -> speed limit
        self._reset_motion()
        # A speed saved during an experiment with a higher limit must not
        # carry over to a run with the normal limit.
        self.set_limits(v_max=control["v_max"], edge_margin=control.get("edge_margin_m", 0.0),
                        bend_offset=control.get("bend_offset_m", 0.0), a_decel=control["a_decel"],
                        entry_wide=control.get("entry_wide_m", 0.0))

    # -- user commands -------------------------------------------------------------
    @property
    def v_max(self):
        return self.planner.v_max

    def set_limits(self, v_max=None, a_lat=None, edge_margin=None, bend_offset=None, a_decel=None, entry_wide=None):
        if v_max is not None:
            self.planner.v_max = max(0.0, min(float(v_max), self.max_speed_limit))
        if a_lat is not None:
            self.planner.a_lat = max(0.1, min(float(a_lat), 4.0))
        if edge_margin is not None:
            self.edge_margin = max(0.0, min(float(edge_margin), 0.08))
        if bend_offset is not None:
            self.bend_offset = max(0.0, min(float(bend_offset), 0.06))
        if entry_wide is not None:
            self.entry_wide = max(0.0, min(float(entry_wide), 0.04))
        if a_decel is not None:
            # Hardest normal slow-down (m/s^2). Stops for a lost lane or camera
            # are always immediate, whatever this value.
            self.a_dec = max(1.0, min(float(a_decel), 3.0))

    def start(self):
        self.running = True
        self.reason = ""
        self.v_cmd = 0.0
        # Start from a fresh lane map. The car is usually carried back to the
        # start line, which odometry does not see, so the remembered line
        # would lie 20-30 cm beside the car and make it swerve at the start.
        self.memory.clear()
        self.last_ok_time = None
        self._plan = None
        self._plan_prev_raw = 9.0

    def prior_for(self, pose):
        """Remembered centre line ahead of a vehicle at ``pose`` (for the tracer)."""
        if self.memory.points is None or len(self.memory.points) < 3:
            return None
        full = to_vehicle(self.memory.points, pose)
        k = int(np.argmin(np.hypot(full[:, 0], full[:, 1])))
        ahead = full[k:]
        return ahead if len(ahead) >= 3 else None

    def stop(self, reason="Đã dừng"):
        self.running = False
        self.reason = reason

    def _reset_motion(self):
        self.v_cmd = 0.0
        self.steer_cmd = 0.0
        self.steer_est = 0.0
        self.t_last = None

    # -- perception input -----------------------------------------------------------
    quality = None
    last_ok_time = None
    last_ok_odometer = 0.0

    def observe(self, t_capture, centres, kinds, pose_capture, quality, received=None):
        """Merge a traced centre line (vehicle frame at capture) into the lane memory.

        ``received`` is when the result became available; blindness is counted
        from then, so a constant pipeline latency does not count as lost lane."""
        self.quality = quality
        arrival = received if received is not None else t_capture
        if self._last_frame is not None and 0 < arrival - self._last_frame < 1.0:
            self.update_interval += 0.2 * (arrival - self._last_frame - self.update_interval)
        self._last_frame = arrival
        kinds = np.asarray(kinds)
        if not len(kinds):
            return
        points = to_odom(centres, pose_capture)
        seen = kinds >= 1
        # Inside a hairpin only a few centimetres of edge may be visible. Such a
        # short sighting still counts when it lies on the remembered line.
        short_but_consistent = (np.count_nonzero(seen) >= 2
                                and self.memory.agrees(points[seen]))
        if quality.get("ok") or short_but_consistent:
            self.memory.update(points, kinds, t_capture)
            self.last_ok_time = arrival
            self.last_ok_odometer = self.odometer

    def curvature_now(self):
        """Curvature the car is actually driving, from the servo estimate."""
        return self.steer_gain * self.pursuit.kappa_of(self.steer_est)

    def _learn_steer_gain(self, full, k, dt):
        """Learn actual/commanded curvature while holding a steady bend.

        The lane curvature under the car is measured by the camera in metres,
        independently of the steering calibration. When the car follows a
        bend steadily, its own curvature equals that of the lane, so the ratio
        to the curvature the servo command should give is the steering gain.
        """
        lo, hi = max(0, k - 6), min(len(full), k + 7)
        if hi - lo < 9 or not np.all(self.memory.kinds[lo:hi] >= 1):
            return
        _, _, kappa = curvature_profile(full[lo:hi], 0.03)
        lane = float(np.median(kappa))
        model = self.pursuit.kappa_of(self.steer_est)
        if abs(lane) < 1.0 or abs(model) < 0.5 or lane * model <= 0:
            return
        if abs(self.steer_cmd - self.steer_est) > 0.05:
            return                                    # servo still moving: not steady
        ratio = max(0.6, min(1.6, lane / model))
        self.steer_gain += min(1.0, dt / self.gain_time) * (ratio - self.steer_gain)

    def lane_error(self, path_v):
        """Signed distance of the rear axle from the remembered centre line
        (+ = car is left of the centre), or None if the line does not reach it."""
        if path_v is None or len(path_v) < 3:
            return None
        k = int(np.argmin(np.hypot(path_v[:, 0], path_v[:, 1])))
        if k == 0 or k == len(path_v) - 1:
            return None
        a, b = path_v[k - 1], path_v[k + 1]
        t = (b - a) / max(1e-9, np.hypot(*(b - a)))
        rel = -path_v[k]
        return float(t[0] * rel[1] - t[1] * rel[0])

    # -- control tick ------------------------------------------------------------------
    def step(self, t, pose_now, v_meas, frame_time):
        dt = 0.0 if self.t_last is None else max(0.0, min(t - self.t_last, 0.1))
        self.t_last = t
        if self.steer_tau > 0:
            self.steer_est += (self.steer_cmd - self.steer_est) * min(1.0, dt / self.steer_tau)
        else:
            self.steer_est = self.steer_cmd
        v_now = max(0.0, v_meas if v_meas is not None else self.v_cmd)
        self.odometer += v_now * dt
        if not self.running:
            self.v_cmd = 0.0
            return Command(0.0, 0.0, "IDLE", self.reason)

        kappa_now = self.curvature_now()
        pose = advance(pose_now, v_now, kappa_now, self.delay)
        info = {"v_meas": v_now, "steer_gain": self.steer_gain}
        hold = None
        path_v = None
        blind_time = blind_distance = None
        if frame_time is None or t - frame_time > self.frame_timeout:
            hold = "Không nhận được ảnh camera"
        elif self.memory.points is None or self.last_ok_time is None:
            hold = "Chưa thấy làn"
        else:
            self.memory.prune(np.asarray(pose_now[:2]))
            full = to_vehicle(self.memory.points, pose)
            info["lane_error"] = self.lane_error(full)
            k = int(np.argmin(np.hypot(full[:, 0], full[:, 1])))
            path_v, kinds = full[k:], self.memory.kinds[k:]
            ahead = float(np.hypot(*np.diff(path_v, axis=0).T).sum()) if len(path_v) > 1 else 0.0
            seen_ahead = float(np.count_nonzero(kinds >= 1)) * 0.03
            blind_time = t - self.last_ok_time
            blind_distance = self.odometer - self.last_ok_odometer
            info.update(blind_time=blind_time, blind_distance=blind_distance,
                        path_ahead=ahead, seen_ahead=seen_ahead)
            if blind_distance > self.coast_distance or blind_time > self.coast_time:
                hold = "Mất làn sau %.2f m" % blind_distance
            elif ahead < 0.12:
                hold = "Hết đoạn đường đã thấy"
            elif self.adapt_gain and blind_time < 0.2 and v_now > 0.15 and self._tick % 3 == 0:
                self._learn_steer_gain(full, k, 3 * dt)

        if hold is not None:
            # Stop at once; keep the wheels where they are so the car does not swerve.
            self.v_cmd = 0.0
            self._plan = None
            return Command(0.0, self.steer_cmd, "HOLD", hold, info)

        # The speed plan changes slowly; on the Jetson's CPU it is refreshed at
        # about 17 Hz while steering is recomputed at every tick.
        self._tick += 1
        if self._plan is None or self._tick % 3 == 0:
            self.planner.kappa_limit = self.steer_gain * self.kappa_steer_max
            self._preview = self.preview(t, path_v) if self.preview is not None else None
            new_plan = self.planner.plan(
                path_v, extra_distance=self._preview["extra"] if self._preview else 0.0)
            raw = new_plan["v"]
            if self.plan_debounce and self._plan is not None:
                # A single plan that suddenly asks for less speed is often a
                # wobble in the traced line on a straight. Use the higher of the
                # last two plans: a real bend shows up in consecutive plans.
                new_plan = dict(new_plan, v=max(raw, self._plan_prev_raw))
            self._plan_prev_raw = raw
            self._plan = new_plan
        preview, plan = self._preview, self._plan
        ld = self.pursuit.lookahead(max(v_now, self.v_cmd))
        s, curv = plan.get("profile", (None, None))
        if s is not None and len(s):
            near = np.abs(curv[s <= s[0] + 0.5])
            if len(near) and near.max() > 1e-3:
                # Shorter look-ahead in tight bends keeps the car from cutting the inside.
                ld = max(self.pursuit.ld_min, min(ld, self.tight_lookahead / near.max()))
        target = self.pursuit.target(path_v, ld)
        if (self.bend_offset > 0 or self.entry_wide > 0) and s is not None and len(s) > 1:
            # Pure pursuit aims at a point on the bend ahead and so cuts the
            # inside. Aim a little towards the outside instead, in proportion
            # to how tight the bend is at the look-ahead (full shift from 1/m).
            k_t = float(np.interp(ld, s, curv))
            ahead = self.pursuit.target(path_v, ld + 0.05)
            tangent = ahead - target
            norm = float(np.hypot(*tangent))
            if norm > 1e-3 and abs(k_t) > 0.2:
                left = np.array([-tangent[1], tangent[0]]) / norm
                shift = self.bend_offset * min(1.0, abs(k_t))
                # Out-in-out: aim wide while the bend is still ahead, and let
                # the shift fade once the car itself is in the bend.
                k_here = float(np.mean(np.abs(curv[s <= s[0] + 0.12]))) if len(curv) else 0.0
                shift += self.entry_wide * min(1.0, max(0.0, (abs(k_t) - k_here) / 1.0))
                target = target - math.copysign(shift, k_t) * left
                info["bend_shift"] = shift
        kappa = self.pursuit.curvature(target)
        # Buffer to the painted line: wheel clearance from the remembered lane.
        intrusion = 0.0
        error = info.get("lane_error")
        if error is not None:
            width = (self.quality or {}).get("lane_width_m") or self.lane_width
            clearance = 0.5 * width - self.car_half_width - abs(error)
            info["clearance"] = clearance
            if self.edge_margin > 0 and clearance < self.edge_margin:
                depth = self.edge_margin - clearance
                intrusion = min(1.0, depth / self.edge_margin)
                # Gentle push back towards the centre (at most about 3 degrees).
                kappa -= math.copysign(min(0.25, 6.0 * depth), error)
        # Command the tyre angle that gives the wanted curvature on the real car.
        steer_target = self.pursuit.steering(kappa / self.steer_gain)
        limits = {"max": self.planner.v_max,
                  "visible" if plan.get("v_stop", 9) <= plan["v"] + 1e-6 else "curve": plan["v"]}
        if abs(kappa) > 1e-3:
            limits["steer"] = math.sqrt(self.planner.a_lat / abs(kappa))
        if intrusion > 0:
            # Slow down smoothly the deeper the wheels are inside the buffer.
            limits["edge"] = 0.3 + (1.0 - intrusion) * max(0.0, self.planner.v_max - 0.3)
        mode = "DRIVE"
        if preview is not None:
            limits["lap"] = preview["v"]
        if blind_time > self.coast_after:
            limits["blind"] = self.coast_speed
            mode = "COAST"
        elif seen_ahead < self.confident_length:
            # Steering follows the camera even when the lap map knows the bend,
            # so a short view limits the speed in every case.
            if self.short_view_ramp:
                # Optional: slow down gradually as the view shortens instead of
                # dropping straight to uncertain_speed (less jerky braking).
                frac = min(1.0, max(0.0, (seen_ahead - 0.25) / max(0.05, self.confident_length - 0.25)))
                limits["short_view"] = self.uncertain_speed + frac * (self.short_view_top - self.uncertain_speed)
            else:
                limits["short_view"] = self.uncertain_speed
        binding = min(limits, key=limits.get)
        v_target = limits[binding]
        if binding == "lap":
            mode = "PREVIEW"
        info["limit"] = binding

        step = self.steer_rate * dt
        self.steer_cmd += max(-step, min(step, steer_target - self.steer_cmd))
        if v_target > self.v_cmd:
            self.v_cmd = min(v_target, self.v_cmd + self.a_acc * dt)
        else:
            self.v_cmd = max(v_target, self.v_cmd - self.a_dec * dt)
        if v_meas is not None and v_now > 0.3:
            # The motor tops out at about 1.15 m/s. A command far above the
            # measured speed only delays braking, so it stays within
            # cmd_headroom of what the car actually does.
            self.v_cmd = min(self.v_cmd, v_now + self.cmd_headroom)
        self.v_cmd = max(0.0, self.v_cmd)
        info.update(lookahead=ld, target=(float(target[0]), float(target[1])), kappa=kappa,
                    v_plan=plan["v"], kappa_max=plan["kappa_max"], v_target=v_target)
        return Command(self.v_cmd, self.steer_cmd, mode, "", info)
