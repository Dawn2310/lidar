"""Image <-> ground-plane mapping and the bird's-eye grid built on it."""

from __future__ import division

import math

import cv2
import numpy as np


def undistort_points(uv, size, distortion):
    """Division-model lens correction about the image centre (barrel: < 0)."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if not distortion:
        return uv
    c = np.array([size[0] / 2.0, size[1] / 2.0])
    d = uv - c
    return c + d / (1.0 + distortion * (d * d).sum(axis=1))[:, None]


def distort_points(uv, size, distortion):
    """Inverse of undistort_points; also returns which points are representable."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if not distortion:
        return uv, np.ones(len(uv), bool)
    c = np.array([size[0] / 2.0, size[1] / 2.0])
    d = uv - c
    ru = np.hypot(d[:, 0], d[:, 1])
    disc = 1.0 - 4.0 * distortion * ru * ru
    ok = disc >= 0
    root = np.sqrt(np.where(ok, disc, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        rd = np.where(ru > 1e-9, (1.0 - root) / (2.0 * distortion * np.maximum(ru, 1e-12)), ru)
        scale = np.where(ru > 1e-9, rd / np.maximum(ru, 1e-12), 1.0)
    ok &= np.isfinite(scale) & (scale > 0)
    return c + d * np.where(ok, scale, 1.0)[:, None], ok


class GroundModel(object):
    """Image pixels <-> ground points (vehicle frame) for a flat floor.

    Pixels are first corrected for lens distortion (one-parameter division
    model about the image centre), then mapped by a 3x3 homography H with
    (x, y, 1) ~ H (u, v, 1), all at ``image_size`` = (width, height). The sign
    of H is normalised so that visible ground has a positive homogeneous
    coordinate; points behind the camera therefore come out invalid.
    """

    def __init__(self, image_to_ground, image_size, distortion=0.0):
        H = np.asarray(image_to_ground, dtype=np.float64).reshape(3, 3)
        width, height = int(image_size[0]), int(image_size[1])
        if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-15:
            raise ValueError("Calibration homography is singular.")
        bottom = H.dot([width / 2.0, height - 1.0, 1.0])
        if bottom[2] < 0:
            H = -H
        self.H = H
        self.G = np.linalg.inv(H)
        self.size = (width, height)
        self.distortion = float(distortion or 0.0)
        near, ok = self.image_to_ground(np.array([[width / 2.0, height - 1.0]]))
        if not ok[0] or near[0, 0] <= 0:
            raise ValueError("The bottom of the image does not look at the ground ahead of the car.")

    # -- mapping ---------------------------------------------------------------
    def undistort(self, uv):
        return undistort_points(uv, self.size, self.distortion)

    def image_to_ground(self, uv):
        uv = self.undistort(uv)
        h = np.c_[uv, np.ones(len(uv))].dot(self.H.T)
        valid = h[:, 2] > 1e-9
        w = np.where(valid, h[:, 2], 1.0)
        return h[:, :2] / w[:, None], valid

    def ground_to_image(self, xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        h = np.c_[xy, np.ones(len(xy))].dot(self.G.T)
        valid = h[:, 2] > 1e-9
        w = np.where(valid, h[:, 2], 1.0)
        uv, ok = distort_points(h[:, :2] / w[:, None], self.size, self.distortion)
        return uv, valid & ok

    def horizon_v(self):
        """Row of the horizon in lens-corrected pixels (may lie outside the image)."""
        # Horizon: pixels with H[2] . (u, v, 1) == 0, evaluated at the centre column.
        a, b, c = self.H[2]
        u = self.size[0] / 2.0
        return -(a * u + c) / b if abs(b) > 1e-12 else -1e9

    def scaled(self, width, height):
        """The same mapping for an image resized to (width, height)."""
        sx = self.size[0] / float(width)
        sy = self.size[1] / float(height)
        S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1.0]])
        # Lens-corrected coordinates scale with the image; the division
        # coefficient scales with 1 / pixel size squared.
        return GroundModel(self.H.dot(S), (width, height), self.distortion * sx * sy)

    # -- construction ------------------------------------------------------------
    @classmethod
    def from_pinhole(cls, width, height, focal_px, cam_x, cam_height, pitch_rad, cam_y=0.0, yaw_rad=0.0,
                     distortion=0.0):
        """Pinhole camera at (cam_x, cam_y, cam_height), pitched down by pitch_rad,
        optionally with division-model lens distortion."""
        cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
        # Ground point relative to the camera, in a yawed frame (f forward, l left).
        # f = cy*(x-cx) + sy*(y-cy0); l = -sy*(x-cx) + cy*(y-cy0); up = -h
        R = np.array([[cy, sy, -(cy * cam_x + sy * cam_y)],
                      [-sy, cy, (sy * cam_x - cy * cam_y)]])
        forward, left = R[0], R[1]
        # Camera axes: x right = -left, y down, z optical (pitched down).
        x_c = -left
        y_c = -sp * forward + np.array([0, 0, cam_height * cp])
        z_c = cp * forward + np.array([0, 0, cam_height * sp])
        K = np.array([[focal_px, 0, width / 2.0], [0, focal_px, height / 2.0], [0, 0, 1.0]])
        G = K.dot(np.vstack([x_c, y_c, z_c]))
        return cls(np.linalg.inv(G), (width, height), distortion)

    def to_dict(self):
        return {"image_to_ground": self.H.tolist(), "image_size": list(self.size),
                "distortion": self.distortion}

    @classmethod
    def from_dict(cls, data):
        return cls(data["image_to_ground"], data["image_size"], data.get("distortion", 0.0))


def estimate_distortion(road, search=(-3.5e-6, 1.0e-6)):
    """Lens distortion that makes the edges of a straight lane straight.

    ``road`` is a boolean mask of a frame taken on a straight section. Returns
    (coefficient for the mask's resolution, rms residual px, rms without
    correction px, number of edge points), or None if too few edge points.
    The search range is for a 640x480 image and is rescaled to the mask.
    """
    h, w = road.shape
    left, right = [], []
    for v in range(int(0.42 * h), int(0.98 * h)):
        row = road[v]
        c = w // 2
        if not row[c]:
            continue
        if (row[:c] == 0).any():
            l = c - int(np.argmax(row[c::-1] == 0))
            if l > 2:
                left.append((l + 0.5, v + 0.5))
        if (row[c:] == 0).any():
            r = c + int(np.argmax(row[c:] == 0))
            if r < w - 3:
                right.append((r - 0.5, v + 0.5))
    sets = [np.array(s) for s in (left, right) if len(s) >= max(20, int(0.15 * h))]
    if not sets:
        return None
    scale = (640.0 / w) * (480.0 / h)

    def cost(lam):
        total, count = 0.0, 0
        for pts in sets:
            u = undistort_points(pts, (w, h), lam)
            centred = u - u.mean(axis=0)
            total += np.linalg.svd(centred, compute_uv=False)[-1] ** 2
            count += len(pts)
        return total / count

    grid = np.linspace(search[0] * scale, search[1] * scale, 181)
    costs = np.array([cost(l) for l in grid])
    k = int(np.argmin(costs))
    fine = np.linspace(grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)], 41)
    best = min(fine, key=cost)
    return float(best), math.sqrt(cost(best)), math.sqrt(cost(0.0)), int(sum(len(s) for s in sets))


class BirdsEye(object):
    """Metric top-down grid in the vehicle frame, resampled from a mask.

    Cell (i, j) covers x = x_min + (i + 0.5) * res and y = -y_half + (j + 0.5) * res.
    ``valid`` marks cells the camera sees with a ground footprint finer than
    ``max_footprint`` metres per mask pixel.
    """

    def __init__(self, ground, mask_size, x_range=(0.0, 2.2), y_half=1.1, res=0.0125,
                 max_footprint=0.05):
        self.res = float(res)
        self.x_min, self.x_max = float(x_range[0]), float(x_range[1])
        self.y_half = float(y_half)
        self.nx = int(round((self.x_max - self.x_min) / self.res))
        self.ny = int(round(2 * self.y_half / self.res))
        width, height = mask_size
        model = ground.scaled(width, height)
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.res
        ys = -self.y_half + (np.arange(self.ny) + 0.5) * self.res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        uv, front = model.ground_to_image(np.c_[gx.ravel(), gy.ravel()])
        u = uv[:, 0].reshape(self.nx, self.ny)
        v = uv[:, 1].reshape(self.nx, self.ny)
        inside = front.reshape(self.nx, self.ny) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        # Ground length covered by one mask pixel around each cell.
        step = 1.0
        up, _ = model.image_to_ground(np.c_[u.ravel(), v.ravel() - step])
        footprint = np.hypot(up[:, 0] - gx.ravel(), up[:, 1] - gy.ravel()).reshape(self.nx, self.ny)
        self.valid = inside & (footprint <= max_footprint) & np.isfinite(footprint)
        self.map_u = np.where(self.valid, u, -10).astype(np.float32)
        self.map_v = np.where(self.valid, v, -10).astype(np.float32)
        self.ground = model
        self.mask_size = (width, height)
        rows = np.flatnonzero(self.valid.any(axis=1))
        self.view_x = (xs[rows[0]], xs[rows[-1]]) if len(rows) else (None, None)

    def warp(self, prob):
        """Resample a (height, width) float map onto the grid; invalid cells get 0."""
        # The output takes the shape of the maps: (nx, ny).
        out = cv2.remap(prob.astype(np.float32), self.map_u, self.map_v,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return np.where(self.valid, out, 0.0).astype(np.float32)

    def index(self, xy):
        """Integer cell indices for metric points; -1 where outside the grid."""
        xy = np.asarray(xy, dtype=np.float64)
        i = np.floor((xy[..., 0] - self.x_min) / self.res).astype(np.int64)
        j = np.floor((xy[..., 1] + self.y_half) / self.res).astype(np.int64)
        inside = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.where(inside, i, -1), np.where(inside, j, -1)

    def cell_centres(self):
        xs = self.x_min + (np.arange(self.nx) + 0.5) * self.res
        ys = -self.y_half + (np.arange(self.ny) + 0.5) * self.res
        return xs, ys
