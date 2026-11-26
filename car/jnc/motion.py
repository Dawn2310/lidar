"""Planar pose bookkeeping: odometry integration, history and frame changes."""

from __future__ import division

import bisect
import math
from collections import deque

import numpy as np


def advance(pose, v, kappa, dt):
    """Pose after driving dt seconds at speed v on a path of curvature kappa."""
    x, y, th = pose
    ds = v * dt
    dth = kappa * ds
    if abs(dth) < 1e-6:
        return (x + ds * math.cos(th + 0.5 * dth), y + ds * math.sin(th + 0.5 * dth), th + dth)
    r = 1.0 / kappa
    return (x + r * (math.sin(th + dth) - math.sin(th)),
            y - r * (math.cos(th + dth) - math.cos(th)), th + dth)


def to_vehicle(points, pose):
    """Odom-frame points -> frame of a vehicle at ``pose``."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    d = np.asarray(points, dtype=np.float64).reshape(-1, 2) - (x, y)
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def to_odom(points, pose):
    """Vehicle-frame points of a vehicle at ``pose`` -> odom frame."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return np.c_[x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]]


class PoseTracker(object):
    """Dead-reckoned pose from speed and yaw-rate samples, with time lookup.

    ``update`` integrates with the trapezoid rule between samples. Gaps longer
    than ``max_gap`` are not integrated (the car is assumed to have held its
    pose), which keeps a dropped odometry stream from producing a jump.
    """

    def __init__(self, keep=4.0, max_gap=0.3, max_extrapolate=0.35):
        self.keep = keep
        self.max_gap = max_gap
        self.max_extrapolate = max_extrapolate
        self.times = deque()
        self.poses = deque()
        self.v = 0.0
        self.omega = 0.0

    def reset(self):
        self.times.clear()
        self.poses.clear()
        self.v = self.omega = 0.0

    @property
    def last_time(self):
        return self.times[-1] if self.times else None

    def update(self, t, v, omega):
        if not self.times:
            self.times.append(t)
            self.poses.append((0.0, 0.0, 0.0))
        else:
            dt = t - self.times[-1]
            if dt <= 0:
                self.v, self.omega = v, omega
                return
            pose = self.poses[-1]
            if dt <= self.max_gap:
                vm = 0.5 * (self.v + v)
                wm = 0.5 * (self.omega + omega)
                x, y, th = pose
                mid = th + 0.5 * wm * dt
                pose = (x + vm * dt * math.cos(mid), y + vm * dt * math.sin(mid), th + wm * dt)
            self.times.append(t)
            self.poses.append(pose)
        self.v, self.omega = v, omega
        while len(self.times) > 2 and self.times[-1] - self.times[0] > self.keep:
            self.times.popleft()
            self.poses.popleft()

    def pose_at(self, t):
        if not self.times:
            return (0.0, 0.0, 0.0)
        if t >= self.times[-1]:
            dt = min(t - self.times[-1], self.max_extrapolate)
            x, y, th = self.poses[-1]
            mid = th + 0.5 * self.omega * dt
            return (x + self.v * dt * math.cos(mid), y + self.v * dt * math.sin(mid), th + self.omega * dt)
        if t <= self.times[0]:
            return self.poses[0]
        times = self.times
        k = bisect.bisect_right(times, t)
        t0, t1 = times[k - 1], times[k]
        a = (t - t0) / (t1 - t0)
        p0, p1 = self.poses[k - 1], self.poses[k]
        return (p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]), p0[2] + a * (p1[2] - p0[2]))

    def distance_since(self, t):
        """Path length driven since time t (approximate, from stored poses)."""
        if not self.times or t >= self.times[-1]:
            return 0.0
        k = max(0, bisect.bisect_left(self.times, t) - 1)
        pts = list(self.poses)[k:]
        return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])))
