"""Local lane map: the centre line stitched across frames in the odom frame.

A forward camera loses most of a hairpin while the car is inside it, but it
saw the bend from farther back. Each new observation replaces the part of the
remembered line it covers. Where the new line ends, the remembered line
continues if the two meet within ``join_tolerance`` and the remembered part
was itself observed (not extrapolated). Behind the car the line is kept for a
short distance, so the car's own offset from the lane centre is measurable.
"""

from __future__ import division

import numpy as np

from .lane import ONE


class LaneMemory(object):
    def __init__(self, join_tolerance=0.06, keep_behind=0.5, max_points=400):
        self.join_tolerance = join_tolerance
        self.keep_behind = keep_behind
        self.max_points = max_points
        self.clear()

    def clear(self):
        self.points = None
        self.kinds = None
        self.time = None

    def update(self, points, kinds, t):
        """Merge an observation (odom frame, ordered from near to far)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        kinds = np.asarray(kinds, dtype=np.int8)
        seen = np.flatnonzero(kinds >= ONE)
        if not len(seen):
            return
        self.time = t
        if self.points is None or len(self.points) < 2:
            self.points, self.kinds = points, kinds
            return
        last = int(seen[-1])
        # Remembered part before the new line's start (around and behind the car).
        d_start = np.hypot(*(self.points - points[0]).T)
        i0 = int(np.argmin(d_start))
        prefix = self.points[:i0] if d_start[i0] <= 2 * self.join_tolerance else self.points[:0]
        prefix_k = self.kinds[:len(prefix)]
        # Remembered, observed continuation past the end of the new observation.
        d_end = np.hypot(*(self.points - points[last]).T)
        j = int(np.argmin(d_end))
        tail = self.points[j + 1:]
        tail_k = self.kinds[j + 1:]
        if d_end[j] <= self.join_tolerance and j > i0:
            observed = np.flatnonzero(tail_k >= ONE)
            tail, tail_k = (tail[:observed[-1] + 1], tail_k[:observed[-1] + 1]) if len(observed) else (tail[:0], tail_k[:0])
        else:
            tail, tail_k = tail[:0], tail_k[:0]
        # The new observation's extrapolated tail is a guess; a remembered,
        # observed continuation always wins over it.
        if len(tail) < 3:
            tail, tail_k = points[last + 1:], kinds[last + 1:]
        self.points = np.vstack([prefix, points[:last + 1], tail])
        self.kinds = np.r_[prefix_k, kinds[:last + 1], tail_k].astype(np.int8)
        if len(self.points) > self.max_points:
            self.points = self.points[-self.max_points:]
            self.kinds = self.kinds[-self.max_points:]

    def agrees(self, points):
        """True if the points lie on the remembered line (median distance)."""
        if self.points is None or len(self.points) < 2 or not len(points):
            return False
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        d = np.hypot(pts[:, None, 0] - self.points[None, :, 0], pts[:, None, 1] - self.points[None, :, 1])
        return float(np.median(d.min(axis=1))) <= self.join_tolerance

    def prune(self, car_xy):
        """Drop points more than keep_behind (along the line) behind the car."""
        if self.points is None or len(self.points) < 2:
            return
        k = int(np.argmin(np.hypot(*(self.points - car_xy).T)))
        seg = np.hypot(*np.diff(self.points[:k + 1], axis=0).T) if k else np.zeros(0)
        behind = np.r_[np.cumsum(seg[::-1])[::-1], 0.0] if k else np.zeros(1)
        first = int(np.argmax(behind <= self.keep_behind)) if k else 0
        if first:
            self.points = self.points[first:]
            self.kinds = self.kinds[first:]
