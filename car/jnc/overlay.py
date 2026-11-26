"""Debug picture: camera view with road mask, traced lane, memory and target."""

from __future__ import division

import cv2
import numpy as np

from .lane import BOTH, ONE

VIEW = (320, 240)


def ascii_text(text):
    """OpenCV fonts have no Vietnamese glyphs: drop the diacritics."""
    import unicodedata
    text = text.replace(u"đ", "d").replace(u"Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if ord(c) < 128)
COLORS = {BOTH: (80, 255, 80), ONE: (0, 220, 255), 0: (0, 0, 255)}


def _project(ground, points):
    if ground is None or points is None or not len(points):
        return np.zeros((0, 2), np.int32)
    uv, ok = ground.ground_to_image(points)
    inside = ok & (uv[:, 0] > -50) & (uv[:, 0] < VIEW[0] + 50) & (uv[:, 1] > -50) & (uv[:, 1] < VIEW[1] + 50)
    return np.round(uv[inside]).astype(np.int32)


def render(frame, prob, ground_view=None, obs=None, memory_vehicle=None, target=None,
           lines=(), grid=None, bev=None):
    """``ground_view`` is the GroundModel scaled to VIEW; points are in the vehicle
    frame of the captured image."""
    view = cv2.resize(frame, VIEW, interpolation=cv2.INTER_AREA)
    if prob is not None:
        mask = cv2.resize(prob, VIEW, interpolation=cv2.INTER_LINEAR) > 0.5
        tint = view[mask].astype(np.float32)
        tint[:, 1] = tint[:, 1] * 0.6 + 100
        view[mask] = tint.astype(np.uint8)
    if memory_vehicle is not None and len(memory_vehicle) > 1:
        pts = _project(ground_view, memory_vehicle)
        if len(pts) > 1:
            cv2.polylines(view, [pts], False, (255, 160, 0), 2, cv2.LINE_AA)
    if obs is not None and len(obs.centres):
        for edge in (obs.left, obs.right):
            for p in _project(ground_view, np.asarray(edge).reshape(-1, 2)):
                cv2.circle(view, tuple(p), 1, (255, 0, 255), -1)
        uv, ok = ground_view.ground_to_image(obs.centres) if ground_view is not None else (None, None)
        if uv is not None:
            for (u, v), good, kind in zip(uv, ok, obs.kinds):
                if good:
                    cv2.circle(view, (int(round(u)), int(round(v))), 2, COLORS[int(kind)], -1)
    if target is not None:
        pts = _project(ground_view, np.asarray([target]))
        if len(pts):
            cv2.circle(view, tuple(pts[0]), 6, (0, 0, 255), 2)
    if grid is not None and bev is not None:
        inset = np.zeros(grid.shape + (3,), np.uint8)
        inset[bev.valid] = (45, 45, 45)
        inset[grid] = (170, 170, 170)
        inset = inset[::-1, ::-1]
        inset = cv2.resize(inset, (96, 96), interpolation=cv2.INTER_NEAREST)
        if obs is not None and len(obs.centres):
            scale = 96.0 / grid.shape[0]
            for (x, y), kind in zip(obs.centres, obs.kinds):
                i = int((bev.x_max - x) / bev.res * scale)
                j = int((bev.y_half - y) / bev.res * scale)
                if 0 <= i < 96 and 0 <= j < 96:
                    inset[i, j] = COLORS[int(kind)]
        view[4:100, VIEW[0] - 100:VIEW[0] - 4] = inset
        cv2.rectangle(view, (VIEW[0] - 101, 3), (VIEW[0] - 3, 101), (200, 200, 200), 1)
    y = 18
    for text in lines:
        text = ascii_text(text)
        cv2.putText(view, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 17
    return view
