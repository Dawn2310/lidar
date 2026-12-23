"""Obstacle avoidance and exploration for a car that cannot turn on the spot.

Follow-the-gap style methods (common on F1TENTH cars) steer at the widest
opening of a single scan. They know neither the turning circle nor the map, so
they run into dead ends. Here instead:

* LocalPlanner drives the car's real footprint along a hundred two-piece arcs
  it can actually steer and drops those that touch an obstacle.
* Explorer gives every place a distance-to-go over the map built so far, so
  the surviving arcs are ranked by how well they lead on to unseen ground.
"""

from __future__ import division

import math

import cv2
import numpy as np


class LocalPlanner(object):
    RES = 0.015
    X0, X1, Y1 = -1.9, 2.5, 1.9       # window around the rear axle, m
    STEP = 0.06
    LENGTH = 1.8

    def __init__(self, car, drive):
        self.car, self.drive = car, drive
        # The body is covered by five discs along its axis.
        length = car["front_m"] + car["rear_m"]
        self.discs = [-car["rear_m"] + length * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
        self.radius = math.hypot(length / 10.0, car["half_width_m"])
        self.nx, self.ny = int((self.X1 - self.X0) / self.RES), int(2 * self.Y1 / self.RES)
        self.set_gain(car.get("steer_gain", 1.0))

    def set_gain(self, gain):
        """Lay out the arcs the car can steer. ``gain``: real / commanded curvature."""
        self.gain = gain
        self.kappa_max = 0.95 * math.tan(self.car["max_steer_rad"]) / self.car["wheelbase_m"] * gain
        u = np.linspace(-1, 1, 25)
        first = self.kappa_max * np.sign(u) * np.abs(u) ** 1.3
        second = self.kappa_max * np.array([-1, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1])
        self.forward = self._arcs([(a, b) for a in first for b in second], 0.42, self.LENGTH, 1)
        self.reverse = self._arcs([(a, a) for a in self.kappa_max * np.linspace(-1, 1, 9)], 0.3, 0.6, -1)

    def _arcs(self, pairs, split, length, sign):
        n = int(round(length / self.STEP))
        s = self.STEP * np.arange(1, n + 1)
        pairs = np.asarray(pairs)
        kappa = np.where(s[None, :] <= split, pairs[:, :1], pairs[:, 1:])
        th = np.cumsum(kappa * self.STEP, axis=1) * sign
        mid = th - 0.5 * kappa * self.STEP * sign
        x = np.cumsum(np.cos(mid), axis=1) * self.STEP * sign
        y = np.cumsum(np.sin(mid), axis=1) * self.STEP * sign
        cx = np.stack([x + d * np.cos(th) for d in self.discs], -1)
        cy = np.stack([y + d * np.sin(th) for d in self.discs], -1)
        return {"kappa": pairs, "s": s, "x": x, "y": y, "th": th, "i": self._index(cx, cy)}

    def _index(self, x, y):
        i = np.clip(((x - self.X0) / self.RES).astype(np.intp), 0, self.nx - 1)
        j = np.clip(((y + self.Y1) / self.RES).astype(np.intp), 0, self.ny - 1)
        return i * self.ny + j

    def clearance_field(self, points):
        free = np.ones(self.nx * self.ny, np.uint8)
        if len(points):
            c, x, y = self.car, points[:, 0], points[:, 1]
            own = ((x > -c["rear_m"] + 0.02) & (x < c["front_m"] - 0.02) & (np.abs(y) < c["half_width_m"] - 0.02))
            p = points[(x > self.X0) & (x < self.X1 - self.RES) & (np.abs(y) < self.Y1 - self.RES) & ~own]
            free[self._index(p[:, 0], p[:, 1])] = 0
        if free.all():
            return np.full(self.nx * self.ny, 3.0, np.float32)
        return (cv2.distanceTransform(free.reshape(self.nx, self.ny), cv2.DIST_L2, 5) * self.RES).ravel()

    def follow(self, field, arcs):
        """Body clearance along each arc, and how far each arc stays clear."""
        clear = field[arcs["i"]].min(axis=2) - self.radius
        here = float(field[self._index(np.array(self.discs), np.zeros(len(self.discs)))].min()) - self.radius
        # Already inside the margin: only arcs that move away from the obstacle.
        # Without the slope the car creeps closer a few millimetres per plan.
        hit = clear < np.minimum(self.drive["margin_m"], here - 0.004 + 0.1 * arcs["s"])
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), hit.shape[1])
        return clear, self.STEP * first, here

    def plan(self, points, kappa_now, to_go, v=0.0):
        """``to_go(x, y, th)`` gives the distance-to-go of car-frame poses, or is None.
        ``v``: the car's speed now, m/s."""
        field = self.clearance_field(points)
        a = self.forward
        clear, free, here = self.follow(field, a)
        n = len(a["s"])
        # Judge each arc where the car would be if it stopped before the obstacle.
        end = np.clip(np.round(free / self.STEP).astype(int) - 2, 0, n - 1)
        rows = np.arange(len(free))
        used = np.arange(n)[None, :] <= end[:, None]
        lead = 0.0                              # best way still to go after any arc
        tight = np.exp(-np.maximum(clear, 0.0) / self.drive["comfort_m"])
        near = np.exp(-a["s"] / 0.8)[None, :] * used
        cost = (tight * near).sum(axis=1) / near.sum(axis=1)
        cost += 0.35 * (self.LENGTH - free)
        # An arc blocked within the distance the car needs to stop, and a bit
        # more, ends in a stop in front of the obstacle: turn off early instead.
        # At full speed the car drove straight at a box put in its way and
        # stopped 20 cm before it.
        d = self.drive
        need = v * v / (2 * d["a_brake"]) + v * d["delay_s"] + d["stop_gap_m"] + 0.4
        cost += 2.0 * np.maximum(0.0, need - free) * (free < self.LENGTH - 1e-6)
        # Steady steering: at speed the wheels went left and right some 47 times a minute.
        cost += 0.15 * np.abs(a["kappa"][:, 0] - kappa_now) + 0.03 * np.abs(a["kappa"][:, 0])
        if to_go is not None:
            ex, ey, eth = a["x"][rows, end], a["y"][rows, end], a["th"][rows, end]
            # The route is found on the map about once a second; a box put down
            # since then is only in the newest scans. Around the car the way on
            # is therefore found again on those, each step.
            cost += 0.9 * np.maximum(to_go(ex, ey, eth), self.live_way(field, to_go, ex, ey))
            way = to_go(a["x"][rows, end], a["y"][rows, end], a["th"][rows, end], True)[free >= 0.24]
            lead = float(way.min()) if len(way) else HeadingField.FAR
        cost[free < 0.24] += 10.0
        k = int(np.argmin(cost))
        ahead = clear[k, :max(1, int(0.5 / self.STEP))]
        return {"free": float(free[k]), "kappa": float(a["kappa"][k, 0]), "here": here, "lead": lead,
                "clear": float(max(0.0, ahead.min())), "field": field,
                "path": np.c_[a["x"][k, :end[k] + 1], a["y"][k, :end[k] + 1]]}

    CELL = 0.06

    def live_way(self, field, to_go, x, y):
        """Way to go from car-frame points, measured round the obstacles of the
        newest scans: from the edge of the window on, the route's own values.
        Relative to the car, like ``to_go``; 4 where the car cannot get."""
        k = int(round(self.CELL / self.RES))
        grid = field.reshape(self.nx, self.ny)[k // 2::k, k // 2::k]       # [x, y]
        open_ = grid > self.radius + 0.01
        gx = self.X0 + (np.arange(grid.shape[0]) + 0.5) * self.CELL
        gy = -self.Y1 + (np.arange(grid.shape[1]) + 0.5) * self.CELL
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        edge = np.zeros(grid.shape, bool)
        edge[:2], edge[-2:], edge[:, :2], edge[:, -2:] = True, True, True, True
        big = 1e3
        value = np.full(grid.shape, big, np.float32)
        seeds = edge & open_
        value[seeds] = to_go(X[seeds], Y[seeds], np.arctan2(Y[seeds], X[seeds]), True)
        blocked = ~open_
        square = np.ones((3, 3), np.uint8)
        for _ in range(int(max(grid.shape) * 1.5)):
            nxt = np.minimum(value, cv2.erode(value, square) + self.CELL)
            nxt[blocked] = big
            if np.array_equal(nxt, value):
                break
            value = nxt
        i = np.clip(((x - self.X0) / self.CELL).astype(np.intp), 0, grid.shape[0] - 1)
        j = np.clip(((y + self.Y1) / self.CELL).astype(np.intp), 0, grid.shape[1] - 1)
        ci, cj = int(-self.X0 / self.CELL), int(self.Y1 / self.CELL)
        here = value[max(0, ci - 2):ci + 4, max(0, cj - 2):cj + 3].min()      # about the car's body
        if here >= big:
            return np.full(len(x), -2.0)        # boxed in: leave it to the route
        return np.clip(value[i, j] - here, -2.0, 4.0)

    def body_clear(self, field, x, y, th):
        """Room around the body at any poses (arrays, car frame)."""
        c, s = np.cos(th), np.sin(th)
        return np.min([field[self._index(x + d * c, y + d * s)] for d in self.discs], axis=0) - self.radius

    def room_along(self, field, gear, kappa, length):
        """How far the car can go forward (gear 1) or back (-1) on this curve, up to ``length``."""
        s = np.arange(0.03, length + 0.03, 0.03)
        th = gear * kappa * s
        x, y = ((np.sin(th) / kappa, (1 - np.cos(th)) / kappa) if abs(kappa) > 1e-3 else (gear * s, 0 * s))
        clear = self.body_clear(field, x, y, th)
        here = float(self.body_clear(field, np.zeros(1), np.zeros(1), np.zeros(1))[0])
        hit = clear < np.minimum(0.015, here - 0.006 + 0.1 * s)
        return float(s[hit.argmax()] - 0.03) if hit.any() else float(length)

    def plan_turn(self, field, value):
        """Forward and backward pieces that bring a boxed-in car to a pose from
        which it can drive on, e.g. a three-point turn in a dead end.

        Searches all poses reachable with full lock or straight wheels, shortest
        first; changing between forward and back costs extra. ``value(x, y, th)``
        is the way still to go from a pose. Returns [(gear, curvature, length)]
        or None."""
        step, swap, deep = 0.08, 3, 60
        turns = np.array([-self.kappa_max, 0.0, self.kappa_max])
        here = float(self.body_clear(field, np.zeros(1), np.zeros(1), np.zeros(1))[0])
        ahead = 0.1 * np.arange(1, 8)
        probe = [(np.sin(k * ahead) / k if k else ahead, (1 - np.cos(k * ahead)) / k if k else 0 * ahead, k * ahead)
                 for k in self.kappa_max * np.linspace(-1, 1, 7)]
        todo = {0: [np.array([[0, 0, 0, 1, -1, 0], [0, 0, 0, -1, -1, 0]], float)]}     # x, y, th, gear, parent, turn
        seen, rows, best = np.zeros(0, np.int64), np.zeros((0, 6)), None
        for layer in range(deep):
            if not todo or len(rows) > 60000 or (best is not None and layer * step >= best[0]):
                break
            new = todo.pop(layer, None)
            if new is None:
                continue
            new = np.vstack(new)
            key = ((np.floor(new[:, 0] / 0.04).astype(np.int64) + 500) * 1000 + np.floor(new[:, 1] / 0.04).astype(np.int64) + 500) \
                * 80 + np.floor(new[:, 2] / (2 * math.pi) * 36).astype(np.int64) % 36 * 2 + (new[:, 3] > 0)
            key, first = np.unique(key, return_index=True)
            fresh = ~np.in1d(key, seen)
            new, seen = new[first[fresh]], np.r_[seen, key[fresh]]
            if not len(new):
                continue
            base, rows = len(rows), np.vstack([rows, new])
            x, y, th = new[:, 0], new[:, 1], new[:, 2]
            if layer:
                # Judged a little ahead of the nose: backing up to a place is not facing the way on.
                way = np.maximum(value(x, y, th), value(x + 0.3 * np.cos(th), y + 0.3 * np.sin(th), th) + 0.3)
                good = np.flatnonzero(way < HeadingField.FAR * 0.6)
                if best is not None:
                    good = good[layer * step + way[good] < best[0]]
                if len(good):
                    c, s = np.cos(th[good])[:, None], np.sin(th[good])[:, None]
                    free = np.zeros(len(good), bool)
                    for px, py, pt in probe:
                        free |= (self.body_clear(field, x[good][:, None] + c * px - s * py, y[good][:, None] + s * px + c * py,
                                                 th[good][:, None] + pt) > 0.03).all(axis=1)
                    if free.any():
                        total = layer * step + way[good[free]]
                        k = int(np.argmin(total))
                        if best is None or total[k] < best[0]:
                            best = (float(total[k]), base + int(good[free][k]))
            for gear in (1, -1):
                for i, kappa in enumerate(turns):
                    mid = th + 0.5 * gear * kappa * step
                    nx, ny, nt = x + gear * step * np.cos(mid), y + gear * step * np.sin(mid), th + gear * kappa * step
                    ok = self.body_clear(field, nx, ny, nt) > min(0.025, here - 0.004 + 0.1 * step * (layer + 1))
                    same, steady = new[:, 3] == gear, new[:, 5] == i
                    for extra, which in ((0, same & steady), (1, same & ~steady), (swap, ~same)):
                        use = np.flatnonzero(ok & which)
                        if len(use):
                            at = layer + 1 + (extra if layer else 0)
                            todo.setdefault(at, []).append(np.c_[nx[use], ny[use], nt[use], np.full(len(use), gear),
                                                                 base + use, np.full(len(use), i)])
        if best is None:
            return None
        legs, k = [], best[1]
        while rows[k, 4] >= 0:
            gear, kappa = int(rows[k, 3]), float(turns[int(rows[k, 5])])
            if legs and legs[-1][0] == gear and legs[-1][1] == kappa:
                legs[-1][2] += step
            else:
                legs.append([gear, kappa, step])
            k = int(rows[k, 4])
        return [tuple(leg) for leg in legs[::-1]]

    def reverse_free(self, field, kappa):
        _, free, _ = self.follow(field, self.reverse)
        return float(free[int(np.argmin(np.abs(self.reverse["kappa"][:, 0] - kappa)))])

    def plan_reverse(self, field, to_go=None, tries=0):
        """Backward arc after which the car can drive away best, or None if boxed in.

        ``tries``: how often the car already backed out here. Each time it wants
        more room, so it cannot shuttle on one arc that only just fails."""
        _, free, _ = self.follow(field, self.reverse)
        r, best = self.reverse, None
        for k in range(len(free)):
            for m in range(2, int(round(free[k] / self.STEP)), 2):
                x, y, th = r["x"][k, m], r["y"][k, m], r["th"][k, m]
                value = self._openness(field, x, y, th, 0.02 + 0.02 * min(tries, 4))
                value -= (0.35 if tries < 2 else -0.3) * r["s"][m]
                if to_go is not None:
                    value -= 0.25 * float(to_go(np.array([x]), np.array([y]), np.array([th]))[0])
                if best is None or value > best[0]:
                    best = (value, float(r["kappa"][k, 0]), float(r["s"][m]))
        return None if best is None else {"kappa": best[1], "length": best[2]}

    def _openness(self, field, x, y, th, extra):
        """Mean clear length of the best quarter of the forward arcs from another
        pose: several ways out count for more than a single one that just fits."""
        a, c, s, worst = self.forward, math.cos(th), math.sin(th), None
        rows = np.arange(0, len(a["x"]), 3)
        px, py, pt = a["x"][rows], a["y"][rows], a["th"][rows]
        for d in self.discs:
            u, v = px + d * np.cos(pt), py + d * np.sin(pt)
            f = field[self._index(x + c * u - s * v, y + s * u + c * v)]
            worst = f if worst is None else np.minimum(worst, f)
        hit = worst - self.radius < self.drive["margin_m"] + extra
        free = np.sort(np.where(hit.any(axis=1), hit.argmax(axis=1), hit.shape[1]))
        return self.STEP * float(free[-(len(free) // 4):].mean())


class HeadingField(object):
    """Distance-to-go for (x, y, heading), for a car that cannot turn on the spot.

    A plain distance map says "the gap is over there" but not that the car must
    come at it straight, so the car circled in front of narrow gaps. Here every
    cell holds one value per heading: the cheapest of a few short arcs from it,
    repeated until nothing changes (value iteration)."""
    N, STEP, FAR = 24, 0.24, 30.0

    def __init__(self, car):
        length = car["front_m"] + car["rear_m"]
        self.discs = [-car["rear_m"] + length * f for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
        self.radius = math.hypot(length / 10.0, car["half_width_m"])
        tight = 0.85 * math.tan(car["max_steer_rad"]) / car["wheelbase_m"]
        self.turns = [k * tight for k in (-1.0, -0.5, 0.0, 0.5, 1.0)]

    @staticmethod
    def _at(image, dx, dy, outside):
        """``image`` looked up (dx, dy) cells further on, bilinear."""
        move = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(image, move, image.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=outside)

    def _moves(self, room, res, gear=1):
        """Room around the body for every heading, and the short arcs, forward
        (gear 1) or back: (heading, next heading a, b, weight of b, dx, dy in cells)."""
        clears, arcs = [], []
        for h in range(self.N):
            th = 2 * math.pi * h / self.N
            clears.append(np.min([self._at(room, d * math.cos(th) / res, d * math.sin(th) / res, 0.0)
                                  for d in self.discs], axis=0) - self.radius)
            for kappa in self.turns:
                turn = gear * kappa * self.STEP
                mid = th + 0.5 * turn
                f = ((th + turn) / (2 * math.pi) * self.N) % self.N
                arcs.append((h, int(f) % self.N, (int(f) + 1) % self.N, f - int(f),
                             gear * self.STEP * math.cos(mid) / res, gear * self.STEP * math.sin(mid) / res))
        return clears, arcs

    def viable(self, room, seen, res, gear=1):
        """Poses from which the car can drive on forward for ever: it can go
        round a loop or circle somewhere. Found by striking out every pose whose
        arcs all hit a wall or lead to poses already struck out. What remains
        false is a dead end: the car that goes in there must back out or turn
        round. With gear -1: poses the car can have come to forward from far
        away. Shape [heading, row, column]."""
        room = np.where(seen, room, 0.0).astype(np.float32)
        clears, arcs = self._moves(room, res, gear)
        ok = np.array([c > 0.005 for c in clears])
        alive = ok.astype(np.float32)
        for _ in range(300):
            before = int(alive.sum())
            for h in range(self.N):
                on = np.zeros(alive.shape[1:], np.float32)
                for _, a, b, f, dx, dy in arcs[h * len(self.turns):(h + 1) * len(self.turns)]:
                    nxt = self._at(cv2.addWeighted(alive[a], 1 - f, alive[b], f, 0.0), dx, dy, 0.0)
                    cv2.max(on, nxt, dst=on)
                alive[h] = (ok[h] & (on > 0.5)).astype(np.float32)
            if int(alive.sum()) == before:
                break
        return alive > 0.5

    def compute(self, room, seen, goal, res, trap=None):
        """``room``: distance to the nearest wall, ``seen``: ground known to be
        free, ``goal``: distance still to go from there, FAR where the way is
        to be planned. ``trap``: poses in a dead end [heading, row, column],
        costly to enter. Pictures [row = y, column = x]."""
        room = np.where(seen | (goal < self.FAR), room, 0.0).astype(np.float32)
        clears, arcs = self._moves(room, res)
        cost = []
        for h, clear in enumerate(clears):
            # Close to a wall costs extra: the middle of a gap, and open ground
            # over a way along walls and into corners.
            clear = np.maximum(clear, 0.0)
            price = self.STEP * (1.0 + 0.8 * np.exp(-clear / 0.05) + 0.6 * np.exp(-clear / 0.15))
            if trap is not None:
                price = price + np.where(trap[h], 1.5, 0.0)     # about six metres of detour per step
            cost.append(np.where(clear > 0.005, price, self.FAR).astype(np.float32))
        value = np.repeat(goal[None], self.N, axis=0)
        if trap is not None:
            value += np.where(trap, 6.0, 0.0).astype(np.float32)   # at the goal facing a wall is no arrival
        for i in range(40):
            before = float(value.sum())
            for h, a, b, f, dx, dy in (arcs if i % 2 else arcs[::-1]):
                ahead = cv2.addWeighted(value[a], 1 - f, value[b], f, 0.0)
                ahead = cv2.add(self._at(ahead, dx, dy, self.FAR), cost[h])
                cv2.min(value[h], ahead, dst=value[h])
            if before - float(value.sum()) < 4e-3 * before:
                break
        return value


class Explorer(object):
    """Distance-to-go over the map: to unseen ground first, then to places not visited lately."""
    RES = 0.08
    FAR = 20.0
    MEMORY = 20.0
    WINDOW = 2.6            # m around the car where headings are planned, beyond that only distance
    WAYS_EVERY = 5.0        # s between new judgements of the dead ends (about 1.5 s on the Jetson)

    def __init__(self, car, drive):
        self.inflate = car["half_width_m"] + drive["margin_m"]
        self.headings = HeadingField(car)
        self.reset()

    def reset(self):
        self.field = None
        self.ways = None        # once the arena is closed: which ground leads on, which is a dead end
        self.visited = {}
        self.goal = None
        self.goal_since = None
        self.mode = ""

    def update(self, slam, now, blocked=(), live=()):
        """``blocked``: map points where the car found no way through.
        ``live``: the newest echoes, map frame. Where the lidar looks right now
        only these count, so a removed obstacle is gone at once. The map only
        fills in what is hidden, and forgets that after ``MEMORY`` seconds."""
        log, pose = slam.log.copy(), slam.pose
        occupied = log > slam.OCCUPIED
        log[occupied & (slam.in_view | (now - slam.hit_at > self.MEMORY))] = slam.LOW
        if len(live):
            c = np.round(slam.cells(np.asarray(live))).astype(np.intp)
            c = c[(c >= 0).all(axis=1) & (c < slam.n).all(axis=1)]
            log[c[:, 1], c[:, 0]] = slam.HIGH
        k = max(1, int(round(self.RES / slam.res)))
        res = k * slam.res
        known = np.abs(log) > 0.2
        rows, cols = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
        if not len(rows):
            return
        r0, r1 = max(0, rows[0] - 2 * k) // k * k, min(slam.n, rows[-1] + 3 * k) // k * k
        c0, c1 = max(0, cols[0] - 2 * k) // k * k, min(slam.n, cols[-1] + 3 * k) // k * k
        shape = ((r1 - r0) // k, k, (c1 - c0) // k, k)
        part = log[r0:r1, c0:c1].reshape(shape)
        wall = (part > slam.OCCUPIED).any(axis=(1, 3))
        free = (part < slam.FREE).mean(axis=(1, 3)) > 0.5
        x0, y0 = c0 * slam.res - slam.half, r0 * slam.res - slam.half
        for bx, by in blocked:
            col, row = int((bx - x0) / res), int((by - y0) / res)
            if 0 <= row < wall.shape[0] and 0 <= col < wall.shape[1]:
                wall[row, col] = True
        # Room is measured on the fine map: with these coarse cells a 35 cm gap looked closed.
        solid = log[r0:r1, c0:c1] > slam.OCCUPIED
        for row, col in np.argwhere(wall & ~solid.reshape(shape).any(axis=(1, 3))):     # ``blocked``
            solid[row * k:(row + 1) * k, col * k:(col + 1) * k] = True
        room = (cv2.distanceTransform((~solid).astype(np.uint8), cv2.DIST_L2, 5) * slam.res if solid.any()
                else np.full(solid.shape, 9.0))
        near = room.reshape(shape).max(axis=(1, 3))
        passable = ((part < slam.FREE) & (room.reshape(shape) > self.inflate)).any(axis=(1, 3))
        px = min(max(int((pose[0] - x0) / res), 0), wall.shape[1] - 1)
        py = min(max(int((pose[1] - y0) / res), 0), wall.shape[0] - 1)
        open_ = passable
        yy, xx = np.ogrid[:wall.shape[0], :wall.shape[1]]
        open_ |= ((xx - px) ** 2 + (yy - py) ** 2 <= 9) & ~wall         # the car is where it is
        self.visited[(int(math.floor(pose[0] / res)), int(math.floor(pose[1] / res)))] = now
        open_[py, px] = True
        label = cv2.connectedComponents(open_.astype(np.uint8), connectivity=4)[1]
        reach = label == label[py, px]

        # Unseen areas at least ~0.3 m wide that touch reachable ground.
        unseen = cv2.morphologyEx((~free & ~wall).astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
        edge = cv2.dilate(unseen, np.ones((3, 3), np.uint8)) > 0
        # Only openings with room to drive: a pocket behind a box or in a corner
        # is not worth going into.
        frontier = edge & reach & (near > self.inflate + 0.15)
        # Once the arena is known, a few unseen cells (a box seen from a new
        # side) must not pull the car back to exploring: each switch picked a
        # new target and the car swung round into a corner.
        if frontier.sum() >= (4 if self.mode != "Tuần tra" else 16):
            self.mode, self.goal, target = "Khám phá", None, frontier
        else:
            self.mode = "Tuần tra"
            if self.ways is None or now - self.ways["t"] > self.WAYS_EVERY:
                self._find_ways(slam, log, r0, r1, c0, c1, room, now)
            here = np.array(pose[:2])
            # The next goal is picked a metre before this one, so that the car
            # flows on instead of driving at the goal point itself.
            if self.goal is None or np.hypot(*(self.goal - here)) < 1.0 or now - self.goal_since > 25.0:
                good = reach & (near > self.inflate + 0.12)
                on = self._through(x0, y0, res, good.shape)
                if (good & on).any():
                    good &= on          # never pick a goal in a dead end
                self._choose(good, near - self.inflate, x0, y0, res, now, pose)
            if self.goal is None:
                self.field = None
                return
            gx, gy = int((self.goal[0] - x0) / res), int((self.goal[1] - y0) / res)
            target = np.zeros(reach.shape, bool)
            target[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2] = True
        wave = self._wave(target, reach) * res
        self.field = self._with_headings(slam, log[r0:r1, c0:c1], room, target, wave, k, (x0, y0), pose) or \
            (wave[None], x0, y0, res)               # no drivable way found: at least the direction

    def _find_ways(self, slam, log, r0, r1, c0, c1, room, now):
        """The arena is closed: judge every pose of the whole map once."""
        seen = log[r0:r1, c0:c1] < slam.FREE
        viable = self.headings.viable(room, seen, slam.res)
        # On the way through: reached forward from the rest of the arena and left
        # forward again. Facing out of a narrow pocket the car could leave, but it
        # never gets there without backing.
        through = (viable & self.headings.viable(room, seen, slam.res, -1)).any(axis=0)
        passable = seen & (room > self.inflate)
        self.ways = {"t": now, "r0": r0, "c0": c0, "viable": viable, "passable": passable,
                     "x0": c0 * slam.res - slam.half, "y0": r0 * slam.res - slam.half, "res": slam.res,
                     "through": passable & through, "dead": passable & ~through}

    def _through(self, x0, y0, res, shape):
        """Coarse cells [row, column] from ``x0, y0`` that lie on a way that leads on."""
        w = self.ways
        if w is None:
            return np.ones(shape, bool)
        # On the way through and half a metre clear of any dead end: a goal at
        # the edge of a corner was reached nose to the wall, and the car backed out.
        clear = cv2.distanceTransform((~w["dead"]).astype(np.uint8), cv2.DIST_L2, 5) * w["res"]
        fine = w["through"] & (clear > 0.5)
        rows = ((y0 + (np.arange(shape[0]) + 0.5) * res - w["y0"]) / w["res"]).astype(int)
        cols = ((x0 + (np.arange(shape[1]) + 0.5) * res - w["x0"]) / w["res"]).astype(int)
        inside = ((rows >= 0) & (rows < fine.shape[0]))[:, None] & ((cols >= 0) & (cols < fine.shape[1]))[None, :]
        return fine[np.clip(rows, 0, fine.shape[0] - 1)][:, np.clip(cols, 0, fine.shape[1] - 1)] & inside

    def _trap(self, x0, y0, rows, cols):
        """Dead-end poses [heading, row, column] in a window of the fine map at x0, y0."""
        w = self.ways
        if w is None:
            return None
        a, b, c, d = 0, rows, 0, cols
        trap = np.zeros((self.headings.N, rows, cols), bool)
        dr, dc = int(round((y0 - w["y0"]) / w["res"])), int(round((x0 - w["x0"]) / w["res"]))
        v = w["viable"]
        ra, rb = max(0, dr), min(v.shape[1], dr + b - a)
        ca, cb = max(0, dc), min(v.shape[2], dc + d - c)
        if ra < rb and ca < cb:
            trap[:, ra - dr:rb - dr, ca - dc:cb - dc] = ~v[:, ra:rb, ca:cb] & w["passable"][ra:rb, ca:cb]
        return trap

    def _with_headings(self, slam, log, room, target, wave, k, corner, pose):
        """Plan headings in a window around the car. Where the window ends, the
        plain distance to the target goes on."""
        col, row = int((pose[0] - corner[0]) / slam.res), int((pose[1] - corner[1]) / slam.res)
        half = int(self.WINDOW / slam.res)
        a, b = max(0, row - half) // k * k, min(log.shape[0], row + half) // k * k
        c, d = max(0, col - half) // k * k, min(log.shape[1], col + half) // k * k
        if b - a < 4 * k or d - c < 4 * k:
            return None
        coarse = wave[a // k:b // k, c // k:d // k].copy()
        inner = np.zeros(coarse.shape, bool)
        inner[0 if a == 0 else 1:None if b >= log.shape[0] // k * k else -1,
              0 if c == 0 else 1:None if d >= log.shape[1] // k * k else -1] = True
        coarse[inner & ~target[a // k:b // k, c // k:d // k]] = self.headings.FAR
        goal = np.minimum(np.kron(coarse, np.ones((k, k), np.float32)), self.headings.FAR).astype(np.float32)
        trap = self._trap(corner[0] + c * slam.res, corner[1] + a * slam.res, b - a, d - c)
        value = self.headings.compute(room[a:b, c:d], log[a:b, c:d] < slam.FREE, goal, slam.res, trap)
        row, col = row - a, col - c
        around = value[:, max(0, row - 3):row + 4, max(0, col - 3):col + 4]
        if not around.size or around.min() > 0.8 * self.headings.FAR:
            return None
        return value, corner[0] + c * slam.res, corner[1] + a * slam.res, slam.res

    def _choose(self, reach, room, x0, y0, res, now, pose):
        """The reachable place the car has stayed away from longest, rather ahead
        than behind, and rather in the open than by a wall."""
        age = np.full(reach.shape, 1e3, np.float32)
        for (ix, iy), t in self.visited.items():
            c, r = int(((ix + 0.5) * res - x0) / res), int(((iy + 0.5) * res - y0) / res)
            if 0 <= r < age.shape[0] and 0 <= c < age.shape[1]:
                age[r, c] = min(age[r, c], now - t)
        age = cv2.erode(age, np.ones((9, 9), np.uint8))           # passing within 0.35 m counts
        yy, xx = np.mgrid[:reach.shape[0], :reach.shape[1]]
        dx, dy = (xx + 0.5) * res + x0 - pose[0], (yy + 0.5) * res + y0 - pose[1]
        d = np.hypot(dx, dy)
        ahead = (dx * math.cos(pose[2]) + dy * math.sin(pose[2])) / np.maximum(d, 0.1)
        # Keep going the way the car drives: the way is measured from in front of
        # the car with the ground just behind it shut, so a place behind a wall
        # straight ahead counts as far. About 2.5 m on, on open ground: far enough
        # that the route bends smoothly. The time since a visit only breaks ties.
        front = reach & (d < 0.35) & (ahead > 0.5)
        if front.any():
            way = self._wave(front, reach & ~((d < 0.6) & (ahead < 0.2))) * res
            value = np.minimum(age, 120.0) / 60.0 - 0.5 * np.abs(way - 2.5) + 3.0 * np.minimum(room, 0.4)
            value = np.where(reach & (way > 1.2) & (way < 0.9 * self.FAR), value, -1e9)
        else:
            value = np.full(reach.shape, -1e9)
        if value.max() < -1e8:                  # nothing on ahead: turn round
            value = np.minimum(age, 120.0) / 60.0 - 0.3 * np.abs(d - 2.0) + 0.5 * ahead + 3.0 * np.minimum(room, 0.4)
            value = np.where(reach & (d > 1.2), value, -1e9)
        r, c = np.unravel_index(int(np.argmax(value)), value.shape)
        self.goal = None
        if value[r, c] > -1e8:
            self.goal = np.array([(c + 0.5) * res + x0, (r + 0.5) * res + y0])
            self.goal_since = now

    def _wave(self, target, reach):
        """Path length in cells from the target through reachable cells."""
        out = np.full(reach.shape, self.FAR / self.RES, np.float32)
        front, ok = target.astype(np.uint8), (reach | target).astype(np.uint8)
        out[target] = 0
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        square = np.ones((3, 3), np.uint8)
        dist, total = 0.0, int(front.sum())
        for i in range(400):
            # Alternating kernels approximate straight-line length within 8%.
            front = cv2.dilate(front, cross if i % 2 else square) & ok
            dist += 1.0 if i % 2 else 1.1
            count = cv2.countNonZero(front)
            if count == total and i % 2:
                break
            total = count
            out[(front > 0) & (out > dist)] = dist
        return out

    def bends(self, to_go, kappa_max, length=2.4, step=0.12):
        """How sharply the way ahead turns: follow the route from the car,
        each step on the arc that lowers the way to go most. Returns
        (distance, curvature) pairs, car frame; empty if nothing is known."""
        if to_go is None:
            return []
        kappas = np.linspace(-kappa_max, kappa_max, 9)
        x = y = th = 0.0
        heading = [0.0]
        for _ in range(int(length / step)):
            mid = th + 0.5 * kappas * step
            nx, ny, nth = x + step * np.cos(mid), y + step * np.sin(mid), th + kappas * step
            value = to_go(nx, ny, nth, True) + 0.02 * np.abs(kappas)
            k = int(np.argmin(value))
            if value[k] >= 0.8 * HeadingField.FAR:
                break
            x, y, th = nx[k], ny[k], nth[k]
            heading.append(th)
            if value[k] < 0.3:                  # at the goal
                break
        heading = np.array(heading)
        span = 3                                # judge the turn over 0.36 m, not every wiggle
        if len(heading) <= span:
            return []
        bend = np.abs(heading[span:] - heading[:-span]) / (span * step)
        return list(zip(step * np.arange(len(bend)), bend))

    def to_go(self, pose):
        """Function for LocalPlanner.plan, or None when nothing is known yet."""
        if self.field is None:
            return None
        field, x0, y0, res = self.field
        c, s = math.cos(pose[2]), math.sin(pose[2])
        n, h, w = field.shape

        def sample(x, y, th):
            col = np.clip(((pose[0] + c * x - s * y - x0) / res).astype(np.intp), 0, w - 1)
            row = np.clip(((pose[1] + s * x + c * y - y0) / res).astype(np.intp), 0, h - 1)
            f = ((pose[2] + th) / (2 * math.pi) * n) % n
            a = f.astype(np.intp) % n
            return field[a, row, col] * (1 - f % 1) + field[(a + 1) % n, row, col] * (f % 1)
        # The best value near the car, as the zero point.
        gx, gy, gt = np.meshgrid((-0.1, 0.0, 0.1), (-0.1, 0.0, 0.1), 2 * math.pi * np.arange(n) / n - pose[2])
        here = float(sample(gx.ravel(), gy.ravel(), gt.ravel()).min())

        def function(x, y, th, plain=False):
            if plain and n == 1:                # no headings known: judge where the nose points to
                return sample(x + 0.4 * np.cos(th), y + 0.4 * np.sin(th), th) + 0.4
            return sample(x, y, th) if plain else np.clip(sample(x, y, th) - here, -2.0, 4.0)
        return function
