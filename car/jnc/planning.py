"""Path geometry, curvature-limited speed planning and pure-pursuit steering."""

from __future__ import division

import math

import numpy as np


def resample(points, step):
    """Uniformly spaced points along a polyline, with their arc lengths."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts, np.zeros(len(pts))
    seg = np.hypot(*np.diff(pts, axis=0).T)
    keep = np.r_[True, seg > 1e-9]
    pts = pts[keep]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if s[-1] < step:
        return pts, s
    grid = np.arange(0.0, s[-1] + 1e-9, step)
    return np.c_[np.interp(grid, s, pts[:, 0]), np.interp(grid, s, pts[:, 1])], grid


def smooth(values, window):
    if window <= 1 or len(values) < 3:
        return values
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    if window < 3:
        return values
    pad = window // 2
    padded = np.r_[np.repeat(values[0], pad), values, np.repeat(values[-1], pad)]
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def median5(values):
    if len(values) < 5:
        return values
    padded = np.r_[values[:2][::-1], values, values[-2:][::-1]]
    stacked = np.stack([padded[i:i + len(values)] for i in range(5)])
    return np.median(stacked, axis=0)


def curvature_profile(points, step, window=0.15):
    """Signed curvature (1/m, + = left) at each resampled point.

    The traced centre line carries about a centimetre of noise per point, which
    a plain second difference turns into curvature spikes of several 1/m. The
    positions are smoothed first, then the heading, and a 5-point median
    removes what is left at the joins between stitched observations.
    """
    pts, s = resample(points, step)
    if len(pts) < 4:
        return pts, s, np.zeros(len(pts))
    w = max(3, int(round(window / step)) | 1)
    smooth_pts = np.c_[smooth(pts[:, 0], w), smooth(pts[:, 1], w)]
    d = np.gradient(smooth_pts, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    heading = smooth(heading, w)
    kappa = median5(smooth(np.gradient(heading) / step, w))
    return pts, s, kappa


def ahead_of_car(path):
    """Part of a vehicle-frame path from its point nearest the rear axle onward."""
    path = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(path) < 2:
        return path
    k = int(np.argmin(np.hypot(path[:, 0], path[:, 1])))
    return path[k:]


class SpeedPlanner(object):
    """Fastest speed from which the car can follow the visible path.

    Each path point limits the speed to sqrt(a_lat / |kappa|). The car must be
    able to brake from the current speed to every one of those limits by the
    time it gets there, and to a stop before the end of the known path.
    """

    def __init__(self, v_max=0.6, a_lat=0.9, a_brake=1.2, v_creep=0.12, stop_margin=0.10,
                 kappa_limit=3.0, step=0.03, v_tight=0.45, reserve_start=0.5, reserve_full=0.75,
                 curvature_window=0.15):
        self.v_max = v_max
        self.a_lat = a_lat
        self.a_brake = a_brake
        self.v_creep = v_creep
        self.stop_margin = stop_margin
        self.kappa_limit = kappa_limit      # tightest curvature the steering can reach
        self.step = step
        self.v_tight = v_tight
        self.reserve_start = reserve_start    # fraction of steering capacity
        self.reserve_full = reserve_full
        self.curvature_window = curvature_window   # m of path smoothed per curvature value

    def plan(self, path, extra_distance=0.0):
        """``path`` is in the current vehicle frame. ``extra_distance`` extends
        the stopping allowance when the path is known to continue (lap map)."""
        ahead = ahead_of_car(path)
        if len(ahead) < 3:
            return {"v": 0.0, "kappa_max": None, "binding_s": 0.0, "length": 0.0}
        pts, s, kappa = curvature_profile(ahead, self.step, self.curvature_window)
        s = s + float(np.hypot(*pts[0]))
        # A bend tighter than the steering allows is driven at the steering limit.
        k = np.clip(np.abs(kappa), 1e-3, self.kappa_limit)
        v_curve = np.sqrt(self.a_lat / k)
        # Keep steering in reserve for corrections: from reserve_start of the
        # steering capacity on, blend towards v_tight, reached at reserve_full.
        span = max(1e-3, self.reserve_full - self.reserve_start)
        tight = np.clip((k / self.kappa_limit - self.reserve_start) / span, 0.0, 1.0)
        v_curve = np.minimum(v_curve, (1 - tight) * v_curve + tight * self.v_tight)
        reach = np.sqrt(v_curve ** 2 + 2.0 * self.a_brake * s)
        i = int(np.argmin(reach))
        free = s[-1] - self.stop_margin + extra_distance
        v_stop = math.sqrt(2.0 * self.a_brake * free) if free > 0 else 0.0
        v = min(self.v_max, float(reach[i]), v_stop)
        if free > 0:
            v = max(v, min(self.v_creep, self.v_max))
        return {"v": v, "kappa_max": float(np.max(np.abs(kappa))), "binding_s": float(s[i]),
                "length": float(s[-1]), "v_stop": v_stop, "profile": (s, kappa)}


class PurePursuit(object):
    """Pure pursuit on the rear axle with a speed-dependent look-ahead."""

    def __init__(self, wheelbase=0.20, max_steer=0.55, ld_base=0.22, ld_gain=0.55,
                 ld_min=0.30, ld_max=0.95):
        self.wheelbase = wheelbase
        self.max_steer = max_steer
        self.ld_base = ld_base
        self.ld_gain = ld_gain
        self.ld_min = ld_min
        self.ld_max = ld_max

    def lookahead(self, v):
        return min(self.ld_max, max(self.ld_min, self.ld_base + self.ld_gain * abs(v)))

    @staticmethod
    def target(path, distance):
        """First point along the path at ``distance`` from the rear axle."""
        ahead = ahead_of_car(path)
        if len(ahead) == 0:
            return None
        r = np.hypot(ahead[:, 0], ahead[:, 1])
        beyond = np.flatnonzero(r >= distance)
        if not len(beyond):
            return ahead[-1]
        k = int(beyond[0])
        if k == 0:
            return ahead[0]
        a, b = ahead[k - 1], ahead[k]
        # Solve |a + t (b - a)| = distance for t in [0, 1].
        d = b - a
        qa, qb, qc = d.dot(d), 2 * a.dot(d), a.dot(a) - distance ** 2
        disc = max(0.0, qb * qb - 4 * qa * qc)
        t = (-qb + math.sqrt(disc)) / (2 * qa) if qa > 0 else 0.0
        return a + min(1.0, max(0.0, t)) * d

    def curvature(self, target):
        x, y = target
        d2 = x * x + y * y
        return 2.0 * y / d2 if d2 > 1e-6 else 0.0

    def steering(self, kappa):
        delta = math.atan(self.wheelbase * kappa)
        return max(-self.max_steer, min(self.max_steer, delta))

    def kappa_of(self, delta):
        return math.tan(delta) / self.wheelbase
