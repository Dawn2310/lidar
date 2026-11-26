import math

import numpy as np
import pytest

from jnc.memory import LaneMemory
from jnc.motion import PoseTracker, advance, to_odom, to_vehicle
from jnc.planning import PurePursuit, SpeedPlanner, curvature_profile


def arc(radius, length, step=0.03, sign=1):
    s = np.arange(0, length, step)
    return np.c_[radius * np.sin(s / radius), sign * radius * (1 - np.cos(s / radius))]


def test_pure_pursuit_is_exact_on_a_circle():
    pp = PurePursuit(wheelbase=0.2)
    for r in (0.5, 1.0, 2.0):
        target = pp.target(arc(r, 2.0), 0.4)
        assert pp.curvature(target) == pytest.approx(1 / r, rel=0.02)
        assert pp.steering(pp.curvature(target)) == pytest.approx(math.atan(0.2 / r), rel=0.02)


def test_right_turn_is_negative():
    pp = PurePursuit()
    assert pp.curvature(pp.target(arc(0.8, 1.5, sign=-1), 0.4)) < 0


def test_curvature_profile_is_smooth_despite_noise():
    rng = np.random.default_rng(0)
    pts = arc(0.6, 1.2) + rng.normal(0, 0.006, (40, 2))
    _, _, k = curvature_profile(pts, 0.03)
    assert abs(np.median(k[5:-5]) - 1 / 0.6) < 0.3
    assert np.abs(k).max() < 4.0


def test_speed_planner():
    planner = SpeedPlanner(v_max=1.0, a_lat=0.5, a_brake=0.5, kappa_limit=3.0)
    straight = np.c_[np.linspace(0.3, 2.5, 80), np.zeros(80)]
    assert planner.plan(straight)["v"] == pytest.approx(1.0)
    # A bend of radius 0.5 starting 0.5 m from the axle: v^2 = a_lat R + 2 a_brake s.
    lead = np.c_[np.linspace(0.3, 0.5, 8), np.zeros(8)][:-1]
    bend = np.vstack([lead, arc(0.5, 1.2) + [0.5, 0]])
    expected = math.sqrt(0.5 * 0.5 + 2 * 0.5 * 0.5)
    assert planner.plan(bend)["v"] == pytest.approx(expected, rel=0.1)
    # A short visible path limits speed to what can stop in time.
    short = np.c_[np.linspace(0.3, 0.6, 11), np.zeros(11)]
    assert planner.plan(short)["v"] == pytest.approx(math.sqrt(2 * 0.5 * (0.6 - 0.1)), abs=0.05)


def test_pose_tracker_closes_a_circle():
    tracker = PoseTracker(keep=20)
    v, w = 0.5, 1.0
    for k in range(0, 629):
        tracker.update(k * 0.01, v, w)
    x, y, th = tracker.pose_at(6.28)
    assert abs(x) < 0.01 and abs(y) < 0.01


def test_frames_round_trip():
    pose = (1.0, 2.0, 0.7)
    pts = np.array([[0.5, 0.1], [1.0, -0.3]])
    assert np.allclose(to_vehicle(to_odom(pts, pose), pose), pts)
    moved = advance((0, 0, 0), 1.0, 1.0, math.pi)  # half circle of radius 1
    assert np.allclose(moved, (0, 2, math.pi), atol=1e-9)


def test_memory_keeps_the_bend_seen_earlier():
    memory = LaneMemory()
    far = np.vstack([np.c_[np.linspace(0.3, 1.0, 24), np.zeros(24)], arc(0.5, 0.8) + [1.0, 0]])
    memory.update(far, np.ones(len(far), int), 0.0)
    near = np.c_[np.linspace(0.5, 0.95, 16), np.zeros(16)]        # short new sighting
    memory.update(near, np.ones(len(near), int), 0.1)
    assert memory.points[-1][1] > 0.2                                # the bend is still there
    assert np.hypot(*(memory.points[-1] - far[-1])) < 1e-9
