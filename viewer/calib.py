"""Lens calibration from a printed chessboard, captured automatically.

While running, every sharp and steady view of the board that differs from the
ones already kept is saved. When the views cover the picture well enough the
camera matrix and the lens distortion are computed and written to
~/jnc_data/camera_calib/camera_intrinsics.json. The driving program does
not read that file by itself.
"""

from __future__ import division

import json
import os
import threading
import time

import cv2
import numpy as np

BOARD = (9, 6)             # inner corners
SQUARE_M = 0.025
GRID = (4, 3)              # picture cells that must be covered by corners
NEED = {"views": 30, "cells": 12, "tilt_h": 5, "tilt_v": 5, "near": 4, "far": 4}
IMAGES = os.path.expanduser("~/jnc_data/camera_calib")
RESULT = os.path.expanduser("~/jnc_data/camera_calib/camera_intrinsics.json")
REGIONS = [["trên-trái", "trên, hơi trái", "trên, hơi phải", "trên-phải"],
           ["bên trái", "giữa, hơi trái", "giữa, hơi phải", "bên phải"],
           ["dưới-trái", "dưới, hơi trái", "dưới, hơi phải", "dưới-phải"]]


def board_points():
    obj = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_M
    return obj


def find_board(gray):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, BOARD, flags=flags)
    if not ok:
        return None
    # The search window must stay inside one square, or far boards get worse.
    p = corners.reshape(BOARD[1], BOARD[0], 2)
    side = min(np.hypot(*np.diff(p, axis=1).reshape(-1, 2).T).min(),
               np.hypot(*np.diff(p, axis=0).reshape(-1, 2).T).min())
    if side < 7:
        return None
    win = int(max(2, min(7, side * 0.4)))
    cv2.cornerSubPix(gray, corners, (win, win), (-1, -1),
                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return corners.reshape(-1, 2)


def describe(corners, size):
    """Where the board is, how big it looks and how it is tilted."""
    w, h = size
    p = corners.reshape(BOARD[1], BOARD[0], 2)
    quad = np.array([p[0, 0], p[0, -1], p[-1, -1], p[-1, 0]], np.float32)
    quad = quad[np.argsort(np.arctan2(*(quad - quad.mean(0)).T[::-1]))]
    # First edge = the one lying closest to horizontal in the picture's top half.
    mids = (quad + np.roll(quad, -1, axis=0)) / 2
    quad = np.roll(quad, -int(np.argmin(mids[:, 1])), axis=0)
    top, right, bottom, left = np.hypot(*(np.roll(quad, -1, axis=0) - quad).T)
    return {"x": float(corners[:, 0].mean() / w), "y": float(corners[:, 1].mean() / h),
            "size": float(np.sqrt(cv2.contourArea(quad) / (w * h))),
            "tilt_v": float(np.log(top / bottom)), "tilt_h": float(np.log(left / right))}


def solve(views, size):
    """Camera matrix and distortion; views that fit badly are dropped once."""
    obj = board_points()
    views = list(views)
    dropped = 0
    for _ in range(2):
        rms, K, dist, rvecs, tvecs, _, _, errors = cv2.calibrateCameraExtended(
            [obj] * len(views), [v.reshape(-1, 1, 2).astype(np.float32) for v in views], size, None, None)
        errors = errors.ravel()
        good = errors <= max(0.5, 2.5 * np.median(errors))
        if good.all() or good.sum() < 15:
            break
        dropped += int((~good).sum())
        views = [v for v, g in zip(views, good) if g]
    return {"rms_px": float(rms), "camera_matrix": K.tolist(), "distortion": dist.ravel().tolist(),
            "views_used": len(views), "views_dropped": dropped}


class Calibrator(object):
    def __init__(self, viewer, log):
        self.viewer = viewer
        self.log = log
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.computing = False
        self.result = None
        self.maps = None
        self.error = ""
        self.reset()
        try:
            with open(RESULT) as f:
                self.use(json.load(f))
        except (IOError, OSError, ValueError, KeyError):
            pass

    def reset(self):
        self.views, self.info = [], []
        self.cells = np.zeros((GRID[1], GRID[0]), int)
        self.last = None            # corners seen in the newest picture
        self.hint = ""
        self.folder = None

    # -- commands ---------------------------------------------------------------
    def start(self):
        if not self.viewer.camera_mode:
            return "Camera phải được đọc trực tiếp (tắt node /csi_cam_0 rồi bật lại trang xem)."
        with self.lock:
            if self.running or self.computing:
                return None
            self.reset()
            self.error, self.result, self.maps = "", None, None
            self.folder = os.path.join(IMAGES, time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self.folder)
            self.running = True
            self.thread = threading.Thread(target=self._run, name="calib")
            self.thread.daemon = True
            self.thread.start()
        return None

    def stop(self):
        self.running = False

    def compute(self):
        with self.lock:
            if self.computing:
                return None
            if len(self.views) < 15:
                return "Cần ít nhất 15 ảnh."
            self.running = False
            self.computing = True
        threading.Thread(target=self._compute, name="calib_solve").start()
        return None

    # -- capture ----------------------------------------------------------------
    def _run(self):
        seq, before, saved_at = -1, None, 0.0
        while self.running and self.viewer.alive:
            frame, seq = self.viewer.newest(seq)
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_board(gray)
            self.last = corners
            if corners is None:
                before = None
                self.hint = "Chưa thấy đủ bảng. Đưa cả bảng vào khung, tránh loá và đừng che góc."
                continue
            steady = before is not None and np.abs(corners - before).max() < 1.5
            before = corners
            size = (frame.shape[1], frame.shape[0])
            d = describe(corners, size)
            if not self._new(d):
                self.hint = self._advice()
                continue
            if not steady or time.monotonic() - saved_at < 0.4:
                self.hint = "Giữ yên…"
                continue
            saved_at = time.monotonic()
            with self.lock:
                cv2.imwrite(os.path.join(self.folder, "%03d.png" % (len(self.views) + 1)), frame)
                self.views.append(corners)
                self.info.append(d)
                cx = np.clip(corners[:, 0] / size[0] * GRID[0], 0, GRID[0] - 1).astype(int)
                cy = np.clip(corners[:, 1] / size[1] * GRID[1], 0, GRID[1] - 1).astype(int)
                np.add.at(self.cells, (cy, cx), 1)
            self.hint = self._advice()
            have = self.progress()
            if all(have[k] >= NEED[k] for k in NEED) or len(self.views) >= 80:
                self.compute()
        self.last = None

    def _new(self, d):
        keys, scale = ("x", "y", "size", "tilt_h", "tilt_v"), (1.0, 1.0, 1.2, 0.8, 0.8)
        for old in self.info:
            if sum((s * (d[k] - old[k])) ** 2 for k, s in zip(keys, scale)) < 0.11 ** 2:
                return False
        return True

    def progress(self):
        return {"views": len(self.views), "cells": int((self.cells >= 6).sum()),
                "tilt_h": sum(abs(d["tilt_h"]) > 0.12 for d in self.info),
                "tilt_v": sum(abs(d["tilt_v"]) > 0.12 for d in self.info),
                "near": sum(d["size"] > 0.40 for d in self.info),
                "far": sum(d["size"] < 0.25 for d in self.info)}

    def _advice(self):
        have = self.progress()
        empty = np.argwhere(self.cells < 6)
        if len(empty):
            r, c = empty[0]
            return "Đưa bảng tới vùng %s của ảnh." % REGIONS[r][c]
        if have["near"] < NEED["near"]:
            return "Đưa bảng lại gần hơn, cho bảng chiếm gần nửa khung hình."
        if have["far"] < NEED["far"]:
            return "Đưa bảng ra xa hơn."
        if have["tilt_h"] < NEED["tilt_h"]:
            return "Xoay bảng sang trái hoặc phải, như mở cánh cửa, khoảng 30°."
        if have["tilt_v"] < NEED["tilt_v"]:
            return "Ngả bảng ra trước hoặc ra sau khoảng 30°."
        return "Đổi sang vị trí hoặc góc nghiêng khác."

    # -- result -----------------------------------------------------------------
    def _compute(self):
        try:
            views = list(self.views)
            frame = self.viewer.frame
            size = (frame.shape[1], frame.shape[0])
            data = solve(views, size)
            # Solve again without every fifth view and predict those: an honest
            # error for pictures that were not used in the fit.
            held = views[::5]
            part = solve([v for i, v in enumerate(views) if i % 5], size)
            K, dist, errors = np.array(part["camera_matrix"]), np.array(part["distortion"]), []
            for v in held:
                ok, r, t = cv2.solvePnP(board_points(), v.reshape(-1, 1, 2).astype(np.float64), K, dist)
                if ok:
                    p = cv2.projectPoints(board_points(), r, t, K, dist)[0].reshape(-1, 2)
                    errors.append(float(np.sqrt(((p - v) ** 2).sum(1).mean())))
            data.update(image_size=list(size), sensor_mode=list(self.viewer.camera_mode), model="plumb_bob",
                        held_out_px=float(np.median(errors)) if errors else None, square_m=SQUARE_M,
                        images=self.folder, created=time.strftime("%Y-%m-%d %H:%M:%S"))
            if not os.path.isdir(os.path.dirname(RESULT)):
                os.makedirs(os.path.dirname(RESULT))
            for path in (RESULT, os.path.join(self.folder, "camera_intrinsics.json")):
                with open(path + ".tmp", "w") as f:
                    json.dump(data, f, indent=1)
                os.replace(path + ".tmp", path)
            self.use(data)
            self.log("Hiệu chỉnh ống kính: RMS %.2f px, %d ảnh" % (data["rms_px"], data["views_used"]))
        except Exception as exc:
            self.error = "Không tính được: %s" % exc
            self.log(self.error)
        finally:
            self.computing = False

    def use(self, data):
        K, dist, size = np.array(data["camera_matrix"]), np.array(data["distortion"]), tuple(data["image_size"])
        new, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0.3)
        self.maps = cv2.initUndistortRectifyMap(K, dist, None, new, size, cv2.CV_16SC2)
        self.result = data

    def state(self):
        have = self.progress()
        return {"running": self.running, "computing": self.computing, "hint": self.hint, "error": self.error,
                "have": have, "need": NEED, "cells": (self.cells >= 6).astype(int).tolist(),
                "seen": self.last is not None,
                "result": None if self.result is None else
                {k: self.result.get(k) for k in ("rms_px", "held_out_px", "views_used", "views_dropped", "created")}}

    def picture(self, seen, straight):
        frame, seq = self.viewer.newest(seen)
        if frame is None:
            return None, seq
        if straight and self.maps is not None:
            frame = cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
        elif self.running:
            frame = frame.copy()
            h, w = frame.shape[:2]
            for r in range(GRID[1]):
                for c in range(GRID[0]):
                    if self.cells[r, c] >= 6:
                        cv2.rectangle(frame, (c * w // GRID[0] + 2, r * h // GRID[1] + 2),
                                      ((c + 1) * w // GRID[0] - 3, (r + 1) * h // GRID[1] - 3), (80, 185, 63), 2)
            last = self.last
            if last is not None:
                for x, y in last:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 220, 255), -1)
        ok, data = cv2.imencode(".jpg", cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA),
                                [cv2.IMWRITE_JPEG_QUALITY, 60])
        return (data.tobytes() if ok else None), seq
