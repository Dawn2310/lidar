"""Lap learning: remember the track's curvature to plan speed beyond the camera.

While driving, the curvature the car actually follows is logged against the
distance travelled. Once the latest full lap matches the lap before it and
the heading turned by one full revolution in between, the lap length is
known and the last lap becomes the track profile (after two laps). From then on the position
along the lap is predicted from odometry and re-synchronised by matching the
recent curvature against the profile in every bend.

The profile only feeds the speed planner. Steering always follows the camera.
It lowers the speed limit before a bend that is not yet visible and, while
the position is certain, lets the planner count on the road continuing past
the end of the visible path.
"""

from __future__ import division

import math

import numpy as np


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


class LapProfile(object):
    STEP = 0.05          # m per profile sample
    WINDOW = 3.0         # m of recent driving used for matching
    MIN_SPREAD = 0.35    # 1/m: curvature std needed for a meaningful match

    def __init__(self, settings, planner):
        self.enabled = settings.get("enabled", True)
        self.min_lap = settings["min_lap_m"]
        self.max_lap = settings["max_lap_m"]
        self.preview_m = settings["preview_m"]
        self.planner = planner
        self.reset()

    def reset(self):
        self.t_last = None
        self.distance = 0.0
        self.bin_sum = 0.0
        self.bin_len = 0.0
        self.curv = []
        self.lap_length = None
        self.profile = None
        self.origin = None        # distance at which profile index 0 was driven
        self.sync_distance = None
        self.laps = 0
        self.next_check = 0.0

    def unsync(self):
        """Forget the position along the lap (the car was moved by hand). The
        learned profile is kept and the next bend re-synchronises it."""
        if self.profile is not None:
            self.sync_distance = self.distance - 1e3

    # -- learning --------------------------------------------------------------------
    def update(self, t, v, kappa):
        # Learning always runs (it is cheap and shown on the dashboard);
        # ``enabled`` only decides whether the controller uses the preview.
        if self.t_last is None or v is None:
            self.t_last = t
            return
        dt = max(0.0, min(t - self.t_last, 0.1))
        self.t_last = t
        ds = max(0.0, v) * dt
        self.distance += ds
        self.bin_sum += kappa * ds
        self.bin_len += ds
        if self.bin_len < self.STEP - 1e-9:
            return
        # Samples must be exactly STEP apart along the path: carry the remainder
        # into the next bin instead of dropping it.
        while self.bin_len >= self.STEP - 1e-9:
            mean = self.bin_sum / self.bin_len
            self.curv.append(mean)
            self.bin_len = max(0.0, self.bin_len - self.STEP)
            self.bin_sum = mean * self.bin_len
        limit = int((2 * self.max_lap + 2 * self.WINDOW) / self.STEP)
        if len(self.curv) > limit:
            drop = len(self.curv) - limit
            del self.curv[:drop]
        if self.distance >= self.next_check:
            self.next_check = self.distance + 0.25
            if self.profile is None:
                self._detect()
            else:
                self._resync()

    def _detect(self):
        w = int(self.WINDOW / self.STEP)
        k = np.asarray(self.curv)
        if len(k) < w + int(self.min_lap / self.STEP):
            return
        recent = k[-w:]
        if recent.std() < self.MIN_SPREAD:
            return
        heading = np.r_[0.0, np.cumsum(k) * self.STEP]
        best = None
        for lag in range(int(self.min_lap / self.STEP), min(int(self.max_lap / self.STEP), len(k) - w) + 1):
            turn = abs(heading[-1] - heading[-1 - lag])
            if not 0.75 * 2 * math.pi <= turn <= 1.3 * 2 * math.pi:
                continue
            # Part of a lap can also turn by 360 degrees, and a serpentine shifted
            # by a metre still looks alike over a few metres. The repetition must
            # therefore hold over a whole lap: two laps of history are needed.
            span = len(k) - lag
            if span < max(w, lag):
                continue
            score = ncc(k[-span:], k[:span])
            if score >= 0.85 and (best is None or score > best[0]):
                best = (score, lag)
        if best is None:
            return
        lag = best[1]
        self.lap_length = lag * self.STEP
        self.profile = k[-lag:].copy()
        self.origin = self.distance - self.lap_length
        self.sync_distance = self.distance
        self.laps = 1

    def _index(self, distance):
        return ((distance - self.origin) / self.STEP) % len(self.profile)

    def _resync(self):
        w = int(self.WINDOW / self.STEP)
        recent = np.asarray(self.curv[-w:])
        if len(recent) < w or recent.std() < self.MIN_SPREAD:
            return
        n = len(self.profile)
        end = int(round(self._index(self.distance)))
        lost = self.uncertainty() > 0.6
        # After the car was moved by hand, search the whole lap; the best match
        # must then clearly beat every match more than half a metre away.
        shifts = range(-n // 2, n // 2) if lost else range(-8, 9)
        scores = []
        for shift in shifts:
            idx = (np.arange(end - w + shift, end + shift)) % n
            scores.append((ncc(recent, self.profile[idx]), shift))
        best = max(scores)
        if best[0] < (0.88 if lost else 0.8):
            return
        if lost:
            gap = int(0.5 / self.STEP)
            rivals = [s for s, k in scores if min(abs(k - best[1]), n - abs(k - best[1])) > gap]
            if rivals and best[0] - max(rivals) < 0.1:
                return
        self.origin -= best[1] * self.STEP
        self.sync_distance = self.distance
        # Blend the newest lap into the profile so it tracks the car's own line.
        idx = (np.arange(end - w + best[1], end + best[1])) % n
        self.profile[idx] = 0.8 * self.profile[idx] + 0.2 * recent
        if self.distance - self.origin >= (self.laps + 1) * self.lap_length:
            self.laps += 1

    # -- use ---------------------------------------------------------------------------
    def uncertainty(self):
        if self.profile is None:
            return None
        return 0.08 + 0.03 * (self.distance - self.sync_distance)

    def preview(self, t, path_vehicle=None):
        """Speed limit and extra known road length from the learned profile."""
        u = self.uncertainty()
        if u is None or u > 0.6:
            return None
        n = len(self.profile)
        reach = int(round(u / self.STEP))
        start = self._index(self.distance)
        offsets = np.arange(0, int(self.preview_m / self.STEP) + 1)
        idx = (np.round(start + offsets).astype(int)) % n
        k = np.abs(self.profile)
        if reach:
            k = np.max(np.stack([np.roll(k, r) for r in range(-reach, reach + 1)]), axis=0)
        kk = np.maximum(k[idx], 1e-3)
        v_curve = np.sqrt(self.planner.a_lat / kk)
        dist = np.maximum(0.0, offsets * self.STEP - u)
        v = float(np.min(np.sqrt(v_curve ** 2 + 2 * self.planner.a_brake * dist)))
        # Knowing the road goes on only relaxes the stop-within-sight rule where
        # it goes on nearly straight: steering in a bend still needs the camera.
        near = kk[:int(1.0 / self.STEP) + 1]
        extra = max(0.0, self.preview_m - u - 0.5) if near.max() < 0.8 else 0.0
        return {"v": v, "extra": extra}

    def summary(self):
        return {"lap_m": round(self.lap_length, 2) if self.lap_length else None,
                "laps": self.laps, "distance_m": round(self.distance, 2),
                "uncertainty_m": round(self.uncertainty(), 2) if self.profile is not None else None}
