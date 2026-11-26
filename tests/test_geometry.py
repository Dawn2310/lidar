import numpy as np

from jnc.geometry import BirdsEye, GroundModel, distort_points, undistort_points

GROUND = np.array([[0.3, 0.0], [0.5, 0.2], [1.0, -0.3], [1.8, 0.4]])


def test_round_trip(camera):
    uv, ok = camera.ground_to_image(GROUND)
    assert ok.all()
    back, ok2 = camera.image_to_ground(uv)
    assert ok2.all()
    assert np.abs(back - GROUND).max() < 1e-9


def test_left_is_left_in_the_image(camera):
    uv, _ = camera.ground_to_image(np.array([[1.0, 0.2], [1.0, -0.2]]))
    assert uv[0, 0] < 320 < uv[1, 0]


def test_points_behind_camera_are_invalid(camera):
    _, ok = camera.ground_to_image(np.array([[-1.0, 0.0]]))
    assert not ok[0]
    _, ok = camera.image_to_ground(np.array([[320.0, 5.0]]))  # above the horizon
    assert not ok[0]


def test_scaled_model_agrees(camera):
    small = camera.scaled(192, 144)
    uv, _ = camera.ground_to_image(GROUND)
    uv_small, _ = small.ground_to_image(GROUND)
    assert np.abs(uv_small - uv * 0.3).max() < 1e-6


def test_distortion_round_trip():
    pts = np.array([[10.0, 12.0], [320.0, 240.0], [600.0, 470.0], [100.0, 400.0]])
    for lam in (-2.2e-6, 0.0, 4e-7):
        u = undistort_points(pts, (640, 480), lam)
        d, ok = distort_points(u, (640, 480), lam)
        assert ok.all()
        assert np.abs(d - pts).max() < 1e-6


def test_distorted_model_round_trip_and_scaling(camera):
    model = GroundModel(camera.H, camera.size, -2.0e-6)
    uv, ok = model.ground_to_image(GROUND)
    back, _ = model.image_to_ground(uv)
    assert ok.all() and np.abs(back - GROUND).max() < 1e-6
    small = model.scaled(320, 240)
    uv_small, _ = small.ground_to_image(GROUND)
    assert np.abs(uv_small - uv * 0.5).max() < 1e-4


def test_birds_eye_view(camera):
    bev = BirdsEye(camera, (192, 144), x_range=(0.0, 2.2), y_half=1.1, res=0.0125)
    assert bev.valid.any()
    assert 0.15 < bev.view_x[0] < 0.5
    warped = bev.warp(np.ones((144, 192), np.float32))
    assert np.all(warped[bev.valid] > 0.99)
    assert np.all(warped[~bev.valid] == 0)


def test_serialisation(camera):
    model = GroundModel(camera.H, camera.size, -1e-6)
    again = GroundModel.from_dict(model.to_dict())
    assert np.allclose(again.H, model.H) and again.distortion == model.distortion
