import math

import cv2
import numpy as np
import pytest

from jnc.calibration import CalibrationError, find_sheet, ground_from_sheet, lens_from_road
from jnc.geometry import GroundModel

PROBES = np.array([[0.3, 0.0], [0.6, 0.2], [1.0, -0.25], [1.5, 0.25]])


def render(model, sheet_at=0.40, lateral=0.0, lane=0.5, noise=3.0, seed=0):
    """Synthetic camera frame: red mat, white borders, black lane, white A4 sheet."""
    W, H = model.size
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    xy, ok = model.image_to_ground(np.c_[uu.ravel(), vv.ravel()])
    x, y = xy[:, 0].reshape(H, W), xy[:, 1].reshape(H, W)
    ok = ok.reshape(H, W) & (x > 0) & (x < 8)
    img = np.full((H, W, 3), (170, 165, 160), np.uint8)
    img[ok] = (40, 40, 190)
    img[ok & (np.abs(y) < lane / 2 + 0.04)] = (235, 235, 235)
    road = ok & (np.abs(y) < lane / 2)
    img[road] = (30, 28, 28)
    if sheet_at is not None:
        sheet = ok & (x >= sheet_at) & (x <= sheet_at + 0.297) & (np.abs(y - lateral) <= 0.105)
        img[sheet] = (245, 245, 245)
    rng = np.random.default_rng(seed)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0), road


def error_m(truth, model):
    uv, _ = truth.ground_to_image(PROBES)
    est, _ = model.image_to_ground(uv)
    return np.hypot(*(est - PROBES).T).max()


def test_sheet_calibration_without_distortion(camera):
    img, _ = render(camera, lateral=0.02)
    corners = find_sheet(img)
    model = ground_from_sheet(corners, camera.size, 0.40, lateral=0.02)
    assert error_m(camera, model) < 0.01


def test_sheet_calibration_with_lens_distortion(camera):
    truth = GroundModel(camera.H, camera.size, -2.0e-6)
    img, road = render(truth)
    lam, note = lens_from_road(road, truth.size)
    assert lam == pytest.approx(-2.0e-6, rel=0.15), note
    model = ground_from_sheet(find_sheet(img), truth.size, 0.40, distortion=lam)
    assert error_m(truth, model) < 0.03
    # Ignoring the distortion is much worse at the edge of the view.
    plain = ground_from_sheet(find_sheet(img), truth.size, 0.40)
    assert error_m(truth, plain) > 2 * error_m(truth, model)


def test_no_sheet_is_reported(camera):
    img, _ = render(camera, sheet_at=None)
    with pytest.raises(CalibrationError):
        find_sheet(img)


def test_wrong_distance_is_rejected(camera):
    img, _ = render(camera)
    with pytest.raises(CalibrationError):
        ground_from_sheet(find_sheet(img), camera.size, 3.0)
