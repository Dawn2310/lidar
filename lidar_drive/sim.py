"""Closed-loop simulation of the lidar driver in an arena with obstacles.

The simulated lidar turns at 7.4 Hz while the car moves, has noise, lost
echoes and a blind zone, and its scans arrive late. Wheel odometry has a scale
error, the gyro drifts, the servo and motor lag. The driver is the same class
that runs on the car. ``--method disparity`` drives with the disparity
extender used by many F1TENTH teams, for comparison.

    python lidar_drive/sim.py --world boxes --seed 3 --plot run.png
"""

from __future__ import division, print_function

import argparse
import copy
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from driver import LidarDriver, Output  # noqa: E402

RES = 0.01
WORLDS = ("boxes", "track", "deadend", "moving")


def make_world(kind, seed):
    """Occupancy picture [row = y, column = x] at 1 cm, start pose, moving objects."""
    rng = np.random.default_rng(seed)
    w, h = (6.4, 3.6)
    grid = np.ones((int(h / RES) + 60, int(w / RES) + 60), np.uint8)
    grid[30:-30, 30:-30] = 0
    start = (0.3 + 0.8, 0.3 + 0.5, 0.0)
    movers = []

    def box(x, y, a, b, yaw=0.0, value=1):
        c = cv2.boxPoints(((x / RES, y / RES), (a / RES, b / RES), math.degrees(yaw)))
        cv2.fillPoly(grid, [np.round(c).astype(np.int32)], value)

    if kind in ("boxes", "moving"):
        placed = [start[:2]]
        while len(placed) < (9 if kind == "boxes" else 6):
            p = (rng.uniform(0.9, w - 0.3), rng.uniform(0.8, h - 0.2))
            if min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in placed) < 0.95:
                placed.append(placed[0]) if rng.random() < 0.002 else None
                continue
            placed.append(p)
            box(p[0], p[1], rng.uniform(0.15, 0.42), rng.uniform(0.15, 0.35), rng.uniform(0, 3.1))
        if kind == "moving":
            movers = [{"a": (2.2, 0.6), "b": (2.2, 3.2), "v": 0.25, "r": 0.12},
                      {"a": (5.2, 3.2), "b": (4.2, 0.7), "v": 0.3, "r": 0.12}]
    elif kind == "track":
        # A ring road between an outer wall and a long island, with boxes on it.
        box(0.3 + w / 2, 0.3 + h / 2, w - 2.4, h - 2.4)
        for x, y in ((2.6, 0.62), (4.6, 1.15), (6.3, 2.0), (4.2, 3.6), (2.2, 3.1), (0.65, 2.1)):
            box(x + rng.uniform(-.2, .2), y + rng.uniform(-.06, .06), 0.22, 0.2, rng.uniform(0, 3.1))
    elif kind == "deadend":
        # A pocket straight ahead of the start: the widest, longest opening leads nowhere.
        box(2.9, 1.62, 3.4, 0.06)
        box(4.6, 0.95, 0.06, 1.35)
        box(3.2, 2.7, 0.35, 0.3, 0.4)
        box(5.5, 2.0, 0.3, 0.3, 0.9)
        start = (2.2, 0.95, 0.0)
    return grid, start, movers


class World(object):
    def __init__(self, grid, movers):
        self.base, self.movers = grid, movers
        self.at(0.0)

    def at(self, t):
        if self.movers:
            self.grid = self.base.copy()
            for m in self.movers:
                a, b = np.array(m["a"]), np.array(m["b"])
                length = np.hypot(*(b - a))
                s = (t * m["v"]) % (2 * length)
                p = a + (b - a) * (s if s < length else 2 * length - s) / length
                cv2.circle(self.grid, (int(p[0] / RES), int(p[1] / RES)), int(m["r"] / RES), 1, -1)
        else:
            self.grid = self.base
        if self.movers or not hasattr(self, "dist"):
            self.dist = cv2.distanceTransform(1 - self.grid, cv2.DIST_L2, 5) * RES

    def cast(self, x, y, angle, far=12.0):
        """Ranges by sphere tracing on the distance field."""
        d = np.zeros(len(angle))
        c, s = np.cos(angle), np.sin(angle)
        h, w = self.grid.shape
        for _ in range(60):
            i = np.clip(((x + d * c) / RES).astype(int), 0, w - 1)
            j = np.clip(((y + d * s) / RES).astype(int), 0, h - 1)
            step = self.dist[j, i]
            d += np.maximum(step - 0.4 * RES, 0)
            if step.max() < RES:
                break
        return np.minimum(d, far)

    def gap(self, pose, car):
        """Smallest distance from the car's outline to an obstacle."""
        return float(self._outline(self.dist, pose, car).min())

    def hits(self, pose, car):
        """Does the car's rectangle overlap an obstacle?"""
        return bool(self._outline(self.grid, pose, car).any())

    @staticmethod
    def _outline(grid, pose, car):
        f, r, w = car["front_m"] - 0.005, -car["rear_m"] + 0.005, car["half_width_m"] - 0.005
        u = np.r_[np.linspace(r, f, 15), np.linspace(r, f, 15), np.full(9, f), np.full(9, r)]
        v = np.r_[np.full(15, w), np.full(15, -w), np.linspace(-w, w, 9), np.linspace(-w, w, 9)]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x, y = pose[0] + c * u - s * v, pose[1] + s * u + c * v
        return grid[np.clip((y / RES).astype(int), 0, grid.shape[0] - 1),
                    np.clip((x / RES).astype(int), 0, grid.shape[1] - 1)]


class DisparityDriver(LidarDriver):
    """Baseline: the disparity extender (UNC/F1TENTH) on the newest scan."""

    def on_scan(self, t_start, t_end, ranges, angle_min, angle_inc, range_min=0.15, range_max=12.0):
        LidarDriver.on_scan(self, t_start, t_end, ranges, angle_min, angle_inc, range_min, range_max)
        r = np.where(np.isfinite(ranges) & (np.asarray(ranges) > range_min), ranges, 0.0)
        a = angle_min + np.arange(len(r)) * angle_inc + math.radians(self.car["lidar_yaw_deg"])
        a = (a + math.pi) % (2 * math.pi) - math.pi
        order = np.argsort(a)
        a, r = a[order], np.minimum(r[order], 4.0)
        for k in range(1, 3):                  # fill lost echoes from their neighbours
            r = np.where(r <= 0, np.maximum(np.roll(r, k), np.roll(r, -k)), r)
        out, half = r.copy(), self.car["half_width_m"] + 0.05
        for i in np.flatnonzero(np.abs(np.diff(r)) > 0.15):
            near, step = (i, 1) if r[i] < r[i + 1] else (i + 1, -1)
            if r[near] <= 0:
                continue
            count = int(math.ceil(math.atan2(half, r[near]) / angle_inc))
            idx = np.clip(near + step * np.arange(1, count + 1), 0, len(r) - 1)
            out[idx] = np.minimum(out[idx], r[near])
        front = np.abs(a) < math.radians(90)
        best = np.flatnonzero(front & (out > out[front].max() - 0.05))
        k = best[np.argmin(np.abs(a[best]))]
        self.choice = (a[k], out[np.abs(a) < math.radians(8)].min(), r[np.abs(a - math.radians(90)) < .9].min(),
                       r[np.abs(a + math.radians(90)) < .9].min())

    def _step(self, t):
        if self.scan_time is None or not hasattr(self, "choice"):
            return Output(0.0, 0.0, "HOLD", "")
        angle, ahead, left, right = self.choice
        room = ahead - (self.car["front_m"] - self.car["lidar_x_m"])
        steer = max(-0.55, min(0.55, angle))
        if (steer > 0 and left < 0.14) or (steer < 0 and right < 0.14):
            steer = 0.0                         # the published method's side check
        if room < 0.06:
            return Output(0.0, steer, "HOLD", "Vật cản trước mặt")
        return Output(max(0.14, min(self.v_max, math.sqrt(2 * 0.8 * max(0, room - 0.06)))), steer, "DRIVE", "")


def run(args, config=None):
    config = copy.deepcopy(config) if config else json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
    if args.v_max is not None:
        config["drive"]["v_max"] = args.v_max
    for item in args.set:
        key, value = item.split("=")
        config["drive"][key] = float(value)
    rng = np.random.default_rng(args.seed + 1000)
    grid, start, movers = make_world(args.world, args.seed)
    world = World(grid, movers)
    driver = (DisparityDriver if args.method == "disparity" else LidarDriver)(config)
    car = dict(config["car"])                 # the real car; the driver keeps the configured one
    for key in ("half_width_m", "front_m", "rear_m"):
        car[key] += args.grow
    driver.yaw -= args.yaw_error
    driver.route_delay = args.route_delay
    if args.wrong_sweep:
        driver.clockwise = not driver.clockwise
    n, inc = 720, 2 * math.pi / 720
    angle_min = -math.pi + inc
    pose = np.array(start)
    v = steer = 0.0
    speed_t = steer_t = 0.0
    queue, dt, t = [], 0.005, 0.0
    period, sweep_start = 1 / 7.4, 0.0
    parts, pending = np.zeros(n), []
    next_odom = next_ctrl = 0.0
    gyro_bias = rng.normal(0, 0.004)
    trace, crashes, struck, crash_free = [], 0, 0, 0.0
    visited = np.zeros(grid.shape, np.uint8)
    moved_at, hold_time, errors = 0.0, 0.0, []
    last_pose = pose.copy()
    events, gaps = [], []
    next_drop = args.drop
    driver.start()
    while t < args.time:
        if args.drop and t >= next_drop:
            # A person puts a box on the floor 1.1 m in front of the moving car.
            next_drop += args.drop
            p = pose[:2] + 1.1 * np.array([math.cos(pose[2]), math.sin(pose[2])])
            i, j = int(p[0] / RES), int(p[1] / RES)
            if 25 <= j < grid.shape[0] - 25 and 25 <= i < grid.shape[1] - 25 and not world.base[j - 25:j + 25, i - 25:i + 25].any():
                c = cv2.boxPoints(((i, j), (0.2 / RES, 0.2 / RES), math.degrees(pose[2])))
                cv2.fillPoly(world.base, [np.round(c).astype(np.int32)], 1)
                world.dist = cv2.distanceTransform(1 - world.base, cv2.DIST_L2, 5) * RES
                world.at(t)
                events.append((round(t, 2), "drop", [round(float(q), 2) for q in p], 0.0, ""))
        if movers and int(t / 0.05) != int((t - dt) / 0.05):
            world.at(t)
        # Lidar: beams measured during this step, clockwise, listed in reverse.
        f0, f1 = (t - sweep_start) / period, (t + dt - sweep_start) / period
        k = np.arange(int(round(f0 * n)), min(n, int(round(f1 * n))))
        if len(k):
            idx = n - 1 - k
            a = angle_min + idx * inc + math.radians(car["lidar_yaw_deg"]) + pose[2]
            lx = pose[0] + car["lidar_x_m"] * math.cos(pose[2])
            ly = pose[1] + car["lidar_x_m"] * math.sin(pose[2])
            r = world.cast(lx, ly, a)
            r = r * (1 + rng.normal(0, 0.004, len(r))) + rng.normal(0, 0.004, len(r))
            r[(r < 0.15) | (r > 12) | (rng.random(len(r)) < 0.06)] = np.inf
            ghost = rng.random(len(r)) < 0.0005
            r[ghost] = rng.uniform(0.2, 2.0, ghost.sum())
            parts[idx] = r
        if f1 >= 1.0:
            pending.append((t + args.latency, sweep_start, t + dt, parts.copy(), pose.copy()))
            sweep_start = t + dt
        while pending and pending[0][0] <= t:
            _, t0, t1, r, true = pending.pop(0)
            driver.on_scan(t0, t1, r, angle_min, inc)
            # Map pose error: the map starts at the first scan's pose.
            if driver.scan_time == t1 and driver.slam.scans == 1:
                origin, errors = true, []
            if driver.fix is None:
                continue
            # Where the driver believes the car is: the last map fix carried on by
            # odometry (the same as the map pose when this turn was used).
            m = driver.map_pose(driver.tracker.pose_at(t1))
            c, s = math.cos(origin[2]), math.sin(origin[2])
            mx, my = origin[0] + c * m[0] - s * m[1], origin[1] + s * m[0] + c * m[1]
            errors.append(math.hypot(mx - true[0], my - true[1]))
        if t >= next_odom:
            next_odom += 0.04
            kappa = math.tan(steer) / car["wheelbase_m"]
            driver.on_odom(t, v * 1.03 + rng.normal(0, 0.008), v * kappa + gyro_bias + rng.normal(0, 0.01))
        if t >= next_ctrl:
            next_ctrl += 1.0 / config["drive"]["rate_hz"]
            out = driver.step(t)
            queue.append((t + 0.05, out.speed, out.steer * args.steer_gain))
            gaps.append(world.gap(pose, car))
            trace.append((t, pose[0], pose[1], v, out.mode))
            if out.mode == "HOLD":
                hold_time += 1.0 / config["drive"]["rate_hz"]
        while queue and queue[0][0] <= t:
            _, speed_t, steer_t = queue.pop(0)
        steer += np.clip((steer_t - steer) * dt / 0.07, -6 * dt, 6 * dt)
        v += (speed_t - v) * dt / 0.15
        kappa = math.tan(steer) / car["wheelbase_m"]
        th = pose[2] + 0.5 * v * kappa * dt
        new = pose + np.array([v * math.cos(th) * dt, v * math.sin(th) * dt, v * kappa * dt])
        if world.hits(new, car):
            # Touching without having moved means that a moving object ran into the car.
            hit_by_mover = world.hits(pose, car)
            if t - crash_free > 1.0:
                struck += hit_by_mover
                crashes += not hit_by_mover
                events.append((round(t, 2), "struck" if hit_by_mover else "crash", [round(float(q), 2) for q in pose],
                               round(v, 2), trace[-1][4] if trace else ""))
            crash_free = t
            if hit_by_mover:
                pose = new
            else:
                v = 0.0
        else:
            pose = new
        cv2.circle(visited, (int(pose[0] / RES), int(pose[1] / RES)), int(0.35 / RES), 1, -1)
        if math.hypot(*(pose - last_pose)[:2]) > 0.25:
            last_pose, moved_at = pose.copy(), t
        t += dt
        if t - moved_at > 25:
            break
    free = grid == 0
    reach = cv2.erode(free.astype(np.uint8), np.ones((23, 23), np.uint8)) > 0
    label = cv2.connectedComponents(reach.astype(np.uint8))[1]
    reach = label == label[int(start[1] / RES), int(start[0] / RES)]
    # Backing up: time driven backwards and how often the car changed direction.
    period = 1.0 / config["drive"]["rate_hz"]
    reverse_s = period * sum(1 for x in trace if x[3] < -0.02)
    signs = [1 if x[3] > 0.02 else -1 for x in trace if abs(x[3]) > 0.02]
    reversals = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    result = {"world": args.world, "seed": args.seed, "method": args.method, "crashes": crashes, "struck": struck,
              "reverse_s": round(reverse_s, 1), "reversals": reversals,
              "stuck": t < args.time - 0.1, "time_s": round(t, 1),
              "distance_m": round(float(sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(trace, trace[1:]))), 1),
              "covered": round(float((visited[reach] > 0).mean()), 2), "hold_s": round(hold_time, 1),
              "min_gap_cm": round(100 * min(gaps), 1),
              "map_error_cm": round(100 * float(np.median(errors)), 1),
              "map_error_max_cm": round(100 * float(np.max(errors)), 1),
              "lost_scans": driver.slam.lost, "gain": round(driver.gain, 2),
              "sweep_ok": driver.clockwise, "yaw": driver.yaw, "yaw_known": driver.yaw_known, "stopped": "" if driver.running else driver.reason, "sweep_votes": round(driver.sweep_votes, 2), "events": events}
    if args.plot:
        picture(grid, trace, driver, args.plot)
    return result


def picture(grid, trace, driver, path):
    im = np.full(grid.shape + (3,), 255, np.uint8)
    im[grid > 0] = (70, 70, 70)
    colour = {"DRIVE": (200, 120, 30), "REVERSE": (40, 40, 230), "HOLD": (0, 170, 240)}
    for a in trace:
        cv2.circle(im, (int(a[1] / RES), int(a[2] / RES)), 2, colour.get(a[4], (0, 0, 0)), -1)
    log = driver.slam.log
    mp = np.full(log.shape, 160, np.uint8)
    mp[log < -0.3], mp[log > 0.8] = 255, 0
    ys, xs = np.nonzero(np.abs(log) > 0.2)
    mp = mp[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mp = cv2.resize(mp, None, fx=im.shape[0] / mp.shape[0], fy=im.shape[0] / mp.shape[0],
                    interpolation=cv2.INTER_NEAREST)
    both = np.hstack([im[::-1], np.full((im.shape[0], 10, 3), 128, np.uint8), cv2.cvtColor(mp[::-1], cv2.COLOR_GRAY2BGR)])
    cv2.imencode(".png", both)[1].tofile(str(path))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", choices=WORLDS, default="boxes")
    p.add_argument("--method", choices=("ours", "disparity"), default="ours")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--time", type=float, default=90.0)
    p.add_argument("--v-max", type=float, help="instead of the value in config.json")
    p.add_argument("--latency", type=float, default=0.06, help="end of a scan to the driver, s")
    p.add_argument("--steer-gain", type=float, default=0.95, help="actual/commanded tyre angle")
    p.add_argument("--wrong-sweep", action="store_true", help="the driver assumes the wrong turning direction")
    p.add_argument("--yaw-error", type=float, default=0.0, help="lidar mounted this many degrees off the config")
    p.add_argument("--grow", type=float, default=0.0, help="real car larger than configured on each side, m")
    p.add_argument("--route-delay", type=float, default=0.9, help="time the Jetson needs to find the way, s")
    p.add_argument("--set", action="append", default=[], help="drive setting, e.g. --set a_lat=1.5")
    p.add_argument("--drop", type=float, default=0.0, help="every this many seconds a box lands 1.1 m in front of the car")
    p.add_argument("--plot")
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=1))
