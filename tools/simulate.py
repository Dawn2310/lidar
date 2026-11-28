"""Closed-loop simulation of the full driving stack on a synthetic track.

The simulated camera renders the true road mask through the same ground
homography the car uses, with latency, dropped frames and glare holes. The
mask goes through the real perception, controller and pose tracker code, and
the commands drive a kinematic bicycle with a lagging servo and motor.

    python tools/simulate.py --v-max 0.8 --laps 2 --plot sim.png
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "car"))

from jnc import config as config_mod  # noqa: E402
from jnc.control import DriveController  # noqa: E402
from jnc.geometry import GroundModel  # noqa: E402
from jnc.lap import LapProfile  # noqa: E402
from jnc.motion import PoseTracker, to_odom  # noqa: E402
from jnc.perception import Perception  # noqa: E402

MASK_SIZE = (192, 144)

# A closed loop with a hairpin S-section, similar in spirit to the lab mat.
SERPENTINE = [("S", 2.4), ("L", 90, 0.6), ("S", 0.8), ("L", 90, 0.6), ("S", 0.2),
              ("L", 90, 0.5), ("S", 0.3), ("R", 180, 0.5), ("S", 0.3), ("L", 90, 0.5),
              ("S", 0.2), ("L", 90, 0.6), ("S", 0.8), ("L", 90, 0.6)]


def default_camera(hfov_deg=88.0):
    focal = 320.0 / math.tan(math.radians(hfov_deg) / 2)
    return GroundModel.from_pinhole(640, 480, focal_px=focal, cam_x=0.17, cam_height=0.17,
                                    pitch_rad=math.radians(22.0))


class Track(object):
    def __init__(self, commands, width, res=0.01):
        pts = [np.zeros(2)]
        heading = 0.0
        for cmd in commands:
            if cmd[0] == "S":
                n = max(1, int(round(cmd[1] / res)))
                d = np.array([math.cos(heading), math.sin(heading)])
                origin = pts[-1].copy()
                pts.extend([origin + d * cmd[1] * (k + 1) / n for k in range(n)])
            else:
                sign = 1.0 if cmd[0] == "L" else -1.0
                angle, radius = math.radians(cmd[1]), cmd[2]
                n = max(2, int(round(angle * radius / res)))
                centre = pts[-1] + radius * np.array([-math.sin(heading), math.cos(heading)]) * sign
                start = heading - sign * math.pi / 2
                for k in range(1, n + 1):
                    a = start + sign * angle * k / n
                    pts.append(centre + radius * np.array([math.cos(a), math.sin(a)]))
                heading += sign * angle
        pts = np.array(pts)
        if np.hypot(*(pts[-1] - pts[0])) > 0.02:
            raise ValueError("Track does not close: end %s" % pts[-1])
        self.centre = pts[:-1]
        self.width = width
        self.length = float(np.hypot(*np.diff(np.vstack([self.centre, self.centre[:1]]), axis=0).T).sum())
        self.res = res
        lo = self.centre.min(axis=0) - 1.5
        hi = self.centre.max(axis=0) + 1.5
        self.origin = lo
        shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
        raster = np.zeros(shape, np.uint8)
        poly = np.round((np.vstack([self.centre, self.centre[:1]]) - lo) / res * 16).astype(np.int32)
        cv2.polylines(raster, [poly], False, 1, thickness=int(round(width / res)), shift=4)
        self.raster = raster.astype(bool)
        seg = np.diff(np.vstack([self.centre, self.centre[:1]]), axis=0)
        self.tangent = seg / np.hypot(seg[:, 0], seg[:, 1])[:, None]

    def road_at(self, xy):
        ij = np.floor((xy - self.origin) / self.res).astype(np.int64)
        h, w = self.raster.shape
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        out = np.zeros(len(xy), bool)
        out[inside] = self.raster[ij[inside, 1], ij[inside, 0]]
        return out

    def locate(self, p, hint, window=60):
        n = len(self.centre)
        idx = (hint + np.arange(-window, window + 1)) % n
        d = np.hypot(*(self.centre[idx] - p).T)
        k = int(idx[int(np.argmin(d))])
        t = self.tangent[k]
        rel = p - self.centre[k]
        return k, float(t[0] * rel[1] - t[1] * rel[0])


class Camera(object):
    """Renders the road mask the segmentation network would ideally output."""

    def __init__(self, ground, track, rng, glare=0.3, edge_noise=0.3):
        model = ground.scaled(*MASK_SIZE)
        w, h = MASK_SIZE
        uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        xy, front = model.image_to_ground(np.c_[uu.ravel(), vv.ravel()])
        self.visible = front & (xy[:, 0] > 0) & (np.hypot(*xy.T) < 6.0)
        self.points = xy[self.visible]
        self.track = track
        self.rng = rng
        self.glare = glare
        self.edge_noise = edge_noise

    def render(self, pose):
        w, h = MASK_SIZE
        road = np.zeros(w * h, np.float32)
        road[self.visible] = self.track.road_at(to_odom(self.points, pose))
        road = road.reshape(h, w)
        bgr = np.full((h, w, 3), 150, np.uint8)
        vis = self.visible.reshape(h, w)
        bgr[vis] = (30, 30, 190)
        bgr[road > 0] = (25, 25, 25)
        if self.rng.random() < self.edge_noise:
            k = np.ones((3, 3), np.uint8)
            op = cv2.erode if self.rng.random() < 0.5 else cv2.dilate
            road = op(road, k) * vis
        if self.rng.random() < self.glare:
            # A glare hole: the network misses road where the lamp reflects.
            cx, cy = self.rng.uniform(0.25 * w, 0.75 * w), self.rng.uniform(0.55 * h, 0.95 * h)
            axes = (int(self.rng.uniform(6, 22)), int(self.rng.uniform(4, 14)))
            hole = np.zeros((h, w), np.uint8)
            cv2.ellipse(hole, (int(cx), int(cy)), axes, self.rng.uniform(0, 180), 0, 360, 1, -1)
            hole = hole.astype(bool) & (road > 0)
            road[hole] = 0
            bgr[hole] = (235, 235, 235)
        return road, bgr


def run(args, config=None):
    config = config or config_mod.load()
    rng = np.random.default_rng(args.seed)
    track = Track(SERPENTINE, args.lane_width)
    ground = default_camera(args.hfov)
    camera = Camera(ground, track, rng, glare=args.glare, edge_noise=args.edge_noise)
    perception = Perception(ground, MASK_SIZE, args.lane_width, config["perception"])
    vehicle, control = dict(config["vehicle"]), dict(config["control"])
    control["v_max"] = args.v_max
    control["a_lat"] = args.a_lat
    control["adapt_steer_gain"] = args.adapt
    controller = DriveController(vehicle, control)
    lap = LapProfile(config["lap"], controller.planner) if args.lap_learning else None
    if lap is not None:
        controller.preview = lap.preview
    tracker = PoseTracker()
    controller.start()

    true_wheelbase = vehicle["wheelbase_m"] * (1 + args.wheelbase_error)
    pose = np.array([0.6, 0.0, 0.0])          # rear axle on the start straight
    v, steer = 0.0, 0.0
    steer_target = speed_target = 0.0
    steer_queue, speed_queue = [], []
    dt = 0.002
    frame_period = 1.0 / args.fps
    next_frame = 0.0
    next_control = 0.0
    pending = []                               # (ready_time, capture_time, mask, bgr)
    last_frame_time = None
    hint, progress, last_idx = 0, 0.0, 0
    log = []
    holds = 0
    prev_mode = None
    t = 0.0
    laps_done = []
    lap_start = 0.0
    prior = None
    half_track = 0.08
    worst = -1.0
    outside_time = 0.0
    while t < args.max_time and len(laps_done) < args.laps:
        if t >= next_frame:
            next_frame += frame_period
            if rng.random() >= args.drop:
                mask, bgr = camera.render(tuple(pose))
                pending.append((t + args.latency, t, mask, bgr))
        while pending and pending[0][0] <= t:
            _, captured, mask, bgr = pending.pop(0)
            last_frame_time = t
            capture_pose = tracker.pose_at(captured)
            obs, _, _, quality = perception.process(mask, bgr, controller.prior_for(capture_pose))
            controller.observe(captured, obs.centres, obs.kinds, capture_pose, quality, t)
        if t >= next_control:
            next_control += 1.0 / control["rate_hz"]
            v_odom = max(0.0, v * (1 + args.odom_scale_error) + rng.normal(0, 0.005))
            tracker.update(t, v_odom, v_odom * controller.curvature_now())
            cmd = controller.step(t, tracker.pose_at(t), v_odom, last_frame_time)
            if lap is not None:
                lap.update(t, v_odom, controller.curvature_now())
            steer_queue.append((t + args.transport, cmd.steer * args.steer_gain + args.steer_bias))
            speed_queue.append((t + args.transport, cmd.speed))
            if cmd.mode == "HOLD" and prev_mode != "HOLD":
                holds += 1
            prev_mode = cmd.mode
            log.append((t, pose[0], pose[1], v, cmd.speed, cmd.steer, cmd.mode))
        while steer_queue and steer_queue[0][0] <= t:
            target = steer_queue.pop(0)[1]
            steer_target = max(-0.6, min(0.6, target))
        while speed_queue and speed_queue[0][0] <= t:
            speed_target = speed_queue.pop(0)[1]
        rate = 6.0 * dt
        steer += max(-rate, min(rate, (steer_target - steer) * min(1.0, dt / args.servo_tau)))
        v += (speed_target - v) * min(1.0, dt / args.motor_tau)
        kappa = math.tan(steer) / true_wheelbase
        if v > 0.05:
            # Tyres saturate: the car cannot turn tighter than the grip allows.
            kappa = math.copysign(min(abs(kappa), args.grip / (v * v)), kappa)
        th = pose[2]
        pose = pose + np.array([v * math.cos(th + 0.5 * v * kappa * dt) * dt,
                                v * math.sin(th + 0.5 * v * kappa * dt) * dt, v * kappa * dt])
        t += dt
        idx, err_rear = track.locate(pose[:2], hint)
        front = pose[:2] + true_wheelbase * np.array([math.cos(pose[2]), math.sin(pose[2])])
        _, err_front = track.locate(front, idx)
        step = (idx - last_idx) % len(track.centre)
        if step > len(track.centre) // 2:
            step -= len(track.centre)
        progress += step * track.res
        hint, last_idx = idx, idx
        excess = max(abs(err_rear), abs(err_front)) + half_track - 0.5 * args.lane_width
        worst = max(worst, excess)
        if excess > 0:
            outside_time += dt
        if progress >= track.length * (len(laps_done) + 1):
            laps_done.append(t - lap_start)
            lap_start = t
    result = {
        "laps": [round(x, 2) for x in laps_done],
        "completed": len(laps_done) >= args.laps,
        "time_s": round(t, 2),
        "track_m": round(track.length, 2),
        "max_wheel_over_line_m": round(worst, 3),
        "time_over_line_s": round(outside_time, 2),
        "holds": holds,
        "mean_speed": round(float(np.mean([r[3] for r in log])) if log else 0.0, 3),
        "max_speed": round(float(np.max([r[3] for r in log])) if log else 0.0, 3),
        "lap_profile": lap.summary() if lap is not None else None,
        # Jerk: commanded speed falling by more than 0.25 m/s within 0.5 s.
        "speed_drops": speed_drops(log),
        "speed_dips": speed_dips(log),
        "coast_entries": sum(1 for a, b in zip(log, log[1:]) if b[6] == "COAST" and a[6] != "COAST"),
        "steer_gain_learned": round(controller.steer_gain, 3),
        "steer_trim_learned": round(controller.steer_trim, 4),
        "steer_gain_true": round(args.steer_gain / (1 + args.wheelbase_error), 3),
    }
    if args.plot:
        plot(track, log, args.plot)
    return result


def speed_drops(log, drop=0.25, window=0.5):
    count, i = 0, 0
    times = [r[0] for r in log]
    cmds = [r[4] for r in log]
    while i < len(log):
        j = i
        while j < len(log) and times[j] - times[i] <= window:
            if cmds[i] - cmds[j] > drop:
                count += 1
                i = j
                break
            j += 1
        i += 1
    return count


def speed_dips(log, depth=0.12, span=15):
    """Spurious slow-downs: the commanded speed falls by `depth` and climbs back
    by `depth` within `span` control ticks on each side (a dip, not braking)."""
    cmds = [r[4] for r in log]
    count, last = 0, -10 * span
    for i in range(span, len(cmds) - span):
        c = cmds[i]
        if c == min(cmds[i - span:i + span + 1]) and max(cmds[i - span:i]) - c > depth                 and max(cmds[i + 1:i + span + 1]) - c > depth and i - last > span:
            count, last = count + 1, i
    return count


def plot(track, log, path):
    scale = 120
    lo = track.centre.min(axis=0) - 0.6
    hi = track.centre.max(axis=0) + 0.6
    size = ((hi - lo) * scale).astype(int) + 1
    img = np.full((size[1], size[0], 3), (40, 40, 170), np.uint8)
    to_px = lambda p: np.round(((p - lo) * scale) * 16).astype(np.int32)
    cv2.polylines(img, [to_px(np.vstack([track.centre, track.centre[:1]]))], False, (235, 235, 235),
                  int(round((track.width + 0.04) * scale)), shift=4)
    cv2.polylines(img, [to_px(np.vstack([track.centre, track.centre[:1]]))], False, (25, 25, 25),
                  int(round(track.width * scale)), shift=4)
    vmax = max(0.1, max(r[3] for r in log))
    for a, b in zip(log, log[1:]):
        c = int(255 * b[3] / vmax)
        color = (0, 0, 255) if b[6] == "HOLD" else (255 - c, c, 255 if b[6] == "COAST" else 0)
        cv2.line(img, tuple(to_px(np.array(a[1:3])) // 16), tuple(to_px(np.array(b[1:3])) // 16), color, 2)
    img = cv2.flip(img, 0)
    cv2.putText(img, "speed: blue slow -> green fast", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imencode(".png", img)[1].tofile(str(path))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v-max", type=float, default=0.8)
    p.add_argument("--a-lat", type=float, default=0.9)
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--max-time", type=float, default=120.0)
    p.add_argument("--lane-width", type=float, default=0.50)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--hfov", type=float, default=88.0, help="camera horizontal field of view, degrees")
    p.add_argument("--latency", type=float, default=0.07, help="capture to perception result, s")
    p.add_argument("--transport", type=float, default=0.03, help="command to actuator, s")
    p.add_argument("--servo-tau", type=float, default=0.06)
    p.add_argument("--motor-tau", type=float, default=0.20)
    p.add_argument("--grip", type=float, default=3.0, help="max lateral acceleration, m/s^2")
    p.add_argument("--drop", type=float, default=0.05, help="fraction of camera frames lost")
    p.add_argument("--glare", type=float, default=0.3)
    p.add_argument("--edge-noise", type=float, default=0.3)
    p.add_argument("--wheelbase-error", type=float, default=0.05, help="true/configured - 1")
    p.add_argument("--steer-gain", type=float, default=0.92, help="actual/commanded tyre angle")
    p.add_argument("--steer-bias", type=float, default=0.0, help="tyre angle added by a mis-trimmed servo, rad (+ = left)")
    p.add_argument("--odom-scale-error", type=float, default=0.03)
    p.add_argument("--lap-learning", action="store_true", help="use the learned lap profile for speed")
    p.add_argument("--no-adapt", dest="adapt", action="store_false", help="do not learn the steering gain")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--plot", type=Path)
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=1))
