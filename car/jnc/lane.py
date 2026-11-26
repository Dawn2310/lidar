"""Trace the lane centre line on the bird's-eye road grid.

The tracer walks along the lane from the nearest visible ground. At every step
it casts two rays perpendicular to its heading and stops each ray at the first
non-road cell. A ray that leaves the camera view first gives no information
about that edge. The centre comes from both edges when the measured width
agrees with the lane width, from one edge plus half the lane width otherwise,
and is extrapolated along the current curvature for a short distance when
nothing is observed. Because the rays follow the lane heading, the same code
works on straights, S-bends and hairpins.
"""

from __future__ import division

import math

import numpy as np

BOTH, ONE, NONE = 2, 1, 0


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def fit_curvature(points):
    """Signed curvature (+ = left) of a least-squares circle through ordered points."""
    if len(points) < 5:
        return 0.0
    p = np.asarray(points, dtype=np.float64)
    centre = p.mean(axis=0)
    q = p - centre
    # Kasa fit: x^2 + y^2 + D x + E y + F = 0
    A = np.c_[q, np.ones(len(q))]
    b = -(q ** 2).sum(axis=1)
    sol = np.linalg.lstsq(A, b, rcond=-1)[0]
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if r2 <= 1e-6:
        return 0.0
    radius = math.sqrt(r2)
    if radius > 20:
        return 0.0
    d = q[-1] - q[0]
    to_centre = np.array([cx, cy]) - q[0]
    sign = 1.0 if d[0] * to_centre[1] - d[1] * to_centre[0] > 0 else -1.0
    return sign / radius


class LaneObservation(object):
    def __init__(self, centres, kinds, left, right, widths, step):
        self.centres = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
        self.kinds = np.asarray(kinds, dtype=np.int8)
        self.left = left            # list of (x, y) edge points
        self.right = right
        self.widths = widths        # widths measured with both edges visible
        self.step = step

    @property
    def ok(self):
        return len(self.centres) >= 3 and self.observed_length >= 0.15

    @property
    def observed_length(self):
        return float(np.count_nonzero(self.kinds >= ONE) * self.step)

    @property
    def length(self):
        if len(self.centres) < 2:
            return 0.0
        return float(np.hypot(*np.diff(self.centres, axis=0).T).sum())

    @property
    def both_fraction(self):
        seen = np.count_nonzero(self.kinds >= ONE)
        return float(np.count_nonzero(self.kinds == BOTH)) / seen if seen else 0.0

    def first_offset(self):
        """Lateral position of the first observed centre point (m, + = left of
        the car's axis) and the lane heading there (rad). Display only: the
        road between the car and that point is not seen, so it is not
        extrapolated back to the axle."""
        pts = self.centres[self.kinds >= ONE][:6]
        if len(pts) < 3:
            return None, None
        heading = math.atan2(pts[-1, 1] - pts[0, 1], pts[-1, 0] - pts[0, 0])
        return float(pts[0, 1]), float(heading)


class LaneTracer(object):
    def __init__(self, bev, step=0.03, max_length=2.4, extrapolate=0.15, start_range=0.9,
                 width_tolerance=(0.72, 1.35), max_curvature=4.5):
        self.bev = bev
        self.step = float(step)
        self.max_length = float(max_length)
        self.extrapolate = float(extrapolate)
        self.start_range = float(start_range)
        self.width_tolerance = width_tolerance
        self.max_curvature = float(max_curvature)
        self.ray_step = bev.res * 0.5
        self._road = None
        self._grid = None
        self._rays = {}
        self._inv = 1.0 / bev.res

    # -- grid access -------------------------------------------------------------
    # The tracer reads the grid thousands of times per frame. On the Jetson's
    # ARM cores each small numpy call is costly, so the codes are prepared once
    # per frame in a padded int8 grid and looked up with one index operation.
    def _prepare(self, road):
        if self._road is road:
            return
        bev = self.bev
        grid = np.full((bev.nx + 2, bev.ny + 2), -1, np.int8)
        grid[1:-1, 1:-1] = np.where(bev.valid, road, -1)
        self._grid, self._road = grid, road

    def codes(self, road, pts):
        """1 road, 0 visible non-road, -1 outside the camera view."""
        self._prepare(road)
        pts = np.asarray(pts, dtype=np.float64)
        bev = self.bev
        i = np.clip((pts[..., 0] - bev.x_min) * self._inv + 1.0, 0, bev.nx + 1).astype(np.intp)
        j = np.clip((pts[..., 1] + bev.y_half) * self._inv + 1.0, 0, bev.ny + 1).astype(np.intp)
        return self._grid[i, j]

    def code_at(self, road, x, y):
        self._prepare(road)
        bev = self.bev
        i = min(max((x - bev.x_min) * self._inv + 1.0, 0.0), bev.nx + 1)
        j = min(max((y + bev.y_half) * self._inv + 1.0, 0.0), bev.ny + 1)
        return int(self._grid[int(i), int(j)])

    def _ray(self, reach):
        key = int(reach / self.ray_step)
        if key not in self._rays:
            self._rays[key] = np.arange(1, key + 1) * self.ray_step
        return self._rays[key]

    def cast2(self, road, p, n, reach):
        """Distances from p to the road edge along +n and -n (None if unseen)."""
        d = self._ray(reach)
        offsets = d[:, None] * n[None, :]
        c = self.codes(road, np.concatenate([p + offsets, p - offsets])).reshape(2, -1)
        out = []
        for row in c:
            k = int(np.argmax(row != 1))
            out.append(None if row[k] != 0 else float(d[k] - 0.5 * self.ray_step))
        return out

    def cast(self, road, p, n, reach):
        """Distance from p along unit vector n to the road edge, or None if unseen."""
        return self.cast2(road, p, n, reach)[0]

    def recentre(self, road, p, n, reach):
        """Nearest road cell to p along the normal, if any."""
        d = np.arange(1, int(reach / self.ray_step) + 1) * self.ray_step
        offsets = np.r_[d, -d]
        order = np.argsort(np.abs(offsets), kind="mergesort")
        pts = p[None, :] + offsets[order, None] * n[None, :]
        c = self.codes(road, pts)
        hit = np.flatnonzero(c == 1)
        return pts[hit[0]] if len(hit) else None

    # -- tracing ------------------------------------------------------------------
    def _start(self, road, width, prior):
        x0 = self.bev.view_x[0]
        if x0 is None:
            return None
        for x in np.arange(x0 + 0.5 * self.step, x0 + self.start_range, self.step):
            y, heading = prior(x) if prior is not None else (0.0, 0.0)
            p = np.array([x, y])
            n = np.array([-math.sin(heading), math.cos(heading)])
            if self.code_at(road, x, y) != 1:
                p = self.recentre(road, p, n, 0.8 * width)
                if p is None:
                    continue
            dl, dr = self.cast2(road, p, n, 1.6 * width)
            if dl is None and dr is None:
                continue
            if prior is not None:
                # The start must agree with the remembered lane centre.
                centre = None
                if dl is not None and dr is not None and 0.72 * width <= dl + dr <= 1.35 * width:
                    centre = p + 0.5 * (dl - dr) * n
                elif dl is not None:
                    centre = p + (dl - 0.5 * width) * n
                else:
                    centre = p - (dr - 0.5 * width) * n
                if abs(float((centre - np.array([x, y])).dot(n))) > 0.35 * width:
                    continue
            return p, heading
        return None

    def trace(self, road, width, prior=None):
        """Trace the lane on a boolean (nx, ny) road grid.

        ``prior(x) -> (y, heading)`` gives the previous centre-line estimate in
        this frame and selects the lane when several dark strips are visible.
        """
        self._prepare(road)
        start = self._start(road, width, prior)
        if start is None:
            return LaneObservation([], [], [], [], [], self.step)
        p, heading = start
        lo, hi = self.width_tolerance
        reach = 1.6 * width
        centres, kinds, left, right, widths, headings = [], [], [], [], [], []
        run_left, run_right = [], []
        le = re = None
        extrapolate_curvature = None
        unseen_run = 0.0
        travelled = 0.0
        while travelled <= self.max_length:
            n = np.array([-math.sin(heading), math.cos(heading)])
            code = self.code_at(road, p[0], p[1])
            kind = NONE
            centre = p.copy()
            if code == 0:
                moved = self.recentre(road, p, n, 0.45 * width)
                if moved is None:
                    break
                p = moved
                code = 1
            if code == 1:
                dl, dr = self.cast2(road, p, n, reach)
                le = p + dl * n if dl is not None else None
                re = p - dr * n if dr is not None else None
                candidates = []
                if le is not None:
                    candidates.append(le - 0.5 * width * n)
                if re is not None:
                    candidates.append(re + 0.5 * width * n)
                if le is not None and re is not None and lo * width <= dl + dr <= hi * width:
                    centre, kind = 0.5 * (le + re), BOTH
                    widths.append(dl + dr)
                elif candidates:
                    # A glare hole or a merged strip makes the width implausible:
                    # keep the edge that agrees with where the lane should be.
                    best = min(candidates, key=lambda c: np.hypot(*(c - p)))
                    if np.hypot(*(best - p)) <= 0.4 * width or not centres:
                        centre, kind = best, ONE
                if kind != NONE:
                    if le is not None:
                        left.append(tuple(le))
                    if re is not None:
                        right.append(tuple(re))
            for run, edge in ((run_left, le if kind != NONE else None),
                              (run_right, re if kind != NONE else None)):
                if edge is None:
                    del run[:]
                else:
                    run.append(edge)
            if kind == NONE:
                unseen_run += self.step
                if unseen_run > self.extrapolate:
                    break
            else:
                unseen_run = 0.0
                extrapolate_curvature = None
            centres.append(centre)
            kinds.append(kind)
            headings.append(heading)
            # New heading: the direction of the painted edges just traced, which
            # does not lag in a tight bend; else a short baseline of centres.
            if kind != NONE:
                raws = []
                for run in (run_left, run_right):
                    if len(run) >= 3:
                        d = run[-1] - run[-3]
                        a = math.atan2(d[1], d[0])
                        # The rim of a glare hole is closed and would turn the
                        # trace around; a real edge stays close to the heading.
                        if np.hypot(*d) > 0.5 * self.step and abs(wrap(a - heading)) < math.pi / 3:
                            raws.append(a)
                if not raws and len(centres) >= 2:
                    base = centres[-1] - centres[max(0, len(centres) - 4)]
                    a = math.atan2(base[1], base[0])
                    if np.hypot(*base) > 0.5 * self.step and abs(wrap(a - heading)) < math.pi / 3:
                        raws.append(a)
                if raws:
                    raw = math.atan2(sum(math.sin(a) for a in raws), sum(math.cos(a) for a in raws))
                    limit = self.max_curvature * self.step
                    heading += max(-limit, min(limit, 0.8 * wrap(raw - heading)))
            else:
                # Out of view: continue on the curvature of the last observed stretch.
                if extrapolate_curvature is None:
                    seen = [c for c, k in zip(centres, kinds) if k != NONE][-10:]
                    extrapolate_curvature = fit_curvature(seen)
                curvature = max(-self.max_curvature, min(self.max_curvature, extrapolate_curvature))
                heading += curvature * self.step
            p = centre + self.step * np.array([math.cos(heading), math.sin(heading)])
            travelled += self.step
        return LaneObservation(centres, kinds, left, right, widths, self.step)


class LaneWidth(object):
    """Lane width in the calibrated ground frame, learned from both-edge rows.

    Using the width measured through the same homography keeps one-edge
    centring consistent with the calibration, even if its scale is a few
    percent off.
    """

    def __init__(self, nominal, low=0.75, high=1.3, rate=0.08):
        self.nominal = float(nominal)
        self.value = float(nominal)
        self.bounds = (low * nominal, high * nominal)
        self.rate = rate
        self.samples = 0

    def update(self, widths):
        if len(widths) < 6:
            return self.value
        measured = float(np.median(widths))
        if self.bounds[0] <= measured <= self.bounds[1]:
            self.samples += 1
            rate = max(self.rate, 1.0 / self.samples)
            self.value += rate * (measured - self.value)
        return self.value


def path_prior(path):
    """Prior function for LaneTracer.trace from a vehicle-frame polyline."""
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 3:
        return None
    seg = np.diff(path, axis=0)
    headings = np.arctan2(seg[:, 1], seg[:, 0])

    def prior(x):
        # Closest path point by x among the forward-going part near the car.
        idx = int(np.argmin(np.abs(path[:-1, 0] - x) + 0.5 * np.abs(path[:-1, 1])))
        h = float(headings[idx])
        if abs(h) > 1.3:
            return float(path[idx, 1]), h
        y = path[idx, 1] + (x - path[idx, 0]) * math.tan(h)
        return float(y), h
    return prior
