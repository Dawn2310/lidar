"""Small 2D lidar SLAM: scan-to-map matching on a distance field.

Same principle as LaMa's Online SLAM (github.com/iris-ua/iris_lama): every
scan is aligned to the map by Gauss-Newton on the distance to the nearest
mapped obstacle, starting from odometry. Written from scratch in numpy and
OpenCV for one 7 Hz lidar on a Jetson Nano. There is no loop closure, which a
room-sized arena does not need: the lidar sees the same walls all the time.

Poses are (x, y, heading) of the rear axle, in metres and radians.
"""

from __future__ import division

import math

import cv2
import numpy as np


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def between(a, b):
    """Pose b expressed in the frame of pose a."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi)


def transform(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * points[:, 0] - s * points[:, 1], pose[1] + s * points[:, 0] + c * points[:, 1]]


class GridSlam(object):
    HIT, MISS, LOW, HIGH = 0.9, -0.5, -1.5, 2.5
    LOST_AFTER = 20                 # bad scans in a row: the car was carried or everything moved
    OCCUPIED, FREE = 0.8, -0.3
    CLIP = 0.35                     # m, distances beyond this carry no gradient

    def __init__(self, resolution_m=0.04, size_m=20.0, max_range_m=8.0):
        self.res = float(resolution_m)
        self.n = int(round(size_m / self.res))
        self.half = 0.5 * self.n * self.res
        self.max_range = float(max_range_m)
        self.reset()

    def reset(self):
        self.log = np.zeros((self.n, self.n), np.float32)   # [row = y, column = x]
        self.field = None
        self.pose = (0.0, 0.0, 0.0)
        self.scans = 0
        self.lost = 0
        self.score = None
        self.poor = 0                   # scans in a row that fit badly
        self.last_insert = None
        self.hit_at = np.full((self.n, self.n), -1e9, np.float32)   # when each cell last gave an echo
        self.in_view = np.zeros((self.n, self.n), bool)             # seen to be free by the newest scan

    def cells(self, xy):
        return (np.asarray(xy) + self.half) / self.res - 0.5

    # -- matching -----------------------------------------------------------------
    def _sample(self, xy):
        """Distance to the nearest obstacle and its gradient, bilinear."""
        g = self.cells(xy)
        i = np.clip(np.floor(g).astype(np.intp), 0, self.n - 2)
        f = g - i
        x, y, fx, fy = i[:, 0], i[:, 1], f[:, 0], f[:, 1]
        D = self.field
        a, b, c, d = D[y, x], D[y, x + 1], D[y + 1, x], D[y + 1, x + 1]
        top, bot = a + fx * (b - a), c + fx * (d - c)
        return top + fy * (bot - top), ((b - a) * (1 - fy) + (d - c) * fy) / self.res, (bot - top) / self.res

    def _quality(self, points, pose):
        d = self._sample(transform(points, pose))[0]
        return float(np.mean(np.exp(-(d / 0.06) ** 2)))

    def _refine(self, points, prior, start):
        pose = np.array(start, float)
        # Odometry holds the pose where the walls do not (a long corridor).
        info = np.diag([1 / 0.06 ** 2, 1 / 0.06 ** 2, 1 / 0.08 ** 2])
        for _ in range(12):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            rx, ry = c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]
            d, gx, gy = self._sample(np.c_[pose[0] + rx, pose[1] + ry])
            J = np.c_[gx, gy, gy * rx - gx * ry]
            w = min(1.0, 60.0 / len(points)) / 0.03 ** 2 / (1.0 + (d / 0.07) ** 2) ** 2
            H = J.T.dot(J * w[:, None]) + info
            step = np.linalg.solve(H, J.T.dot(w * d) + info.dot(pose - prior))
            pose -= np.clip(step, -0.1, 0.1)
            if np.abs(step).max() < 2e-4:
                break
        return tuple(pose)

    def fit(self, points, delta):
        """How well a scan fits the map near the odometry guess, 0..1. Changes nothing."""
        points = points[np.hypot(points[:, 0], points[:, 1]) < self.max_range]
        use = points[::max(1, len(points) // 300)]
        prior = compose(self.pose, delta)
        return self._quality(use, self._refine(use, np.array(prior), prior))

    def update(self, points, delta, now=0.0, draw=True):
        """``points``: scan in the car frame; ``delta``: odometry since the last
        scan; ``draw``: may this scan change the map?"""
        points = points[np.hypot(points[:, 0], points[:, 1]) < self.max_range]
        prior = compose(self.pose, delta)
        if len(points) < 40:
            self.pose, self.score = prior, 0.0
            self.lost += 1
            return self.pose
        if self.scans == 0:
            self.pose, self.scans = prior, 1
            self._insert(points, now)
            return self.pose
        use = points[::max(1, len(points) // 300)]
        best = self._refine(use, np.array(prior), prior)
        score = self._quality(use, best)
        if score < 0.6:
            # Possibly a wheel slip: search around the odometry guess.
            for dth in (-0.2, -0.1, 0.1, 0.2):
                trial = self._refine(use, np.array(prior), (prior[0], prior[1], prior[2] + dth))
                q = self._quality(use, trial)
                if q > score + 0.03:
                    best, score = trial, q
        self.score = score
        if score < 0.35 and self.scans > 5:
            # Do not write a misplaced scan into the map.
            self.pose = prior
            self.lost += 1
            self.poor += 1
            return self.pose
        self.pose, self.lost = best, 0
        self.poor = self.poor + 1 if score < 0.6 else 0
        if self.poor:                   # drawn now it would leave walls where there are none
            return self.pose
        moved = between(self.last_insert[0], self.pose)
        if draw and (self.scans < 8 or math.hypot(moved[0], moved[1]) > 0.02 or abs(moved[2]) > 0.02
                     or now - self.last_insert[1] > 0.4):
            self._insert(points, now)
        self.scans += 1
        return self.pose

    # -- map ------------------------------------------------------------------------
    def _insert(self, points, now):
        # Sorted by bearing, the echoes outline a polygon whose inside was seen
        # free. Where echoes are missing the outline goes back to the lidar.
        a = np.arctan2(points[:, 1], points[:, 0])
        order = np.argsort(a)
        a, p = a[order], points[order]
        r = np.hypot(p[:, 0], p[:, 1])
        short = p * (np.maximum(0.0, r - 1.5 * self.res) / np.maximum(r, 1e-6))[:, None]
        gap = np.flatnonzero(np.diff(np.r_[a, a[0] + 2 * math.pi]) > math.radians(2.5))
        outline = np.insert(short, gap + 1, 0.0, axis=0)
        free = np.zeros(self.log.shape, np.uint8)
        cv2.fillPoly(free, [np.round(self.cells(transform(outline, self.pose)) * 16).astype(np.int32)], 1, shift=4)
        c = np.round(self.cells(transform(p, self.pose))).astype(np.intp)
        ok = (c >= 0).all(axis=1) & (c < self.n).all(axis=1)
        hit = np.zeros(self.log.shape, bool)
        hit[c[ok, 1], c[ok, 0]] = True
        log = self.log.copy()           # readers keep a consistent picture
        log[(free > 0) & ~hit] += self.MISS
        log[hit] += self.HIT
        self.log = np.clip(log, self.LOW, self.HIGH)
        hit_at = self.hit_at.copy()
        hit_at[hit] = now
        self.hit_at, self.in_view = hit_at, (free > 0) & ~hit
        self.last_insert = (self.pose, now)
        occupied = self.occupied()
        if occupied.any():
            self.field = np.minimum(
                cv2.distanceTransform((~occupied).astype(np.uint8), cv2.DIST_L2, 5) * self.res, self.CLIP)

    def snapshot(self):
        """What a slow reader needs, unchanged while the map goes on."""
        copy = object.__new__(GridSlam)
        copy.__dict__.update(self.__dict__)     # ``log`` is replaced, never changed in place
        return copy

    def occupied(self):
        return self.log > self.OCCUPIED

    def known_free(self):
        return self.log < self.FREE
