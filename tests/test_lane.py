import math

import numpy as np

from conftest import lane_grid
from jnc.lane import BOTH, LaneTracer, LaneWidth, path_prior


def test_straight_centred(bev):
    obs = LaneTracer(bev).trace(lane_grid(bev, lambda x: 0 * x), 0.5)
    assert obs.ok
    assert np.abs(obs.centres[obs.kinds >= 1, 1]).max() < 0.015
    assert obs.both_fraction > 0.5
    assert abs(np.median(obs.widths) - 0.5) < 0.02


def test_offset_lane(bev):
    obs = LaneTracer(bev).trace(lane_grid(bev, lambda x: 0.15 + 0 * x), 0.5)
    seen = obs.centres[obs.kinds >= 1]
    assert np.abs(seen[:, 1] - 0.15).max() < 0.02


def test_left_bend(bev):
    # Quarter circle of radius 0.8 starting at the car, turning left.
    radius = 0.8
    xs, ys = bev.cell_centres()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    grid = (np.abs(np.hypot(X, Y - radius) - radius) < 0.25) & (Y < radius + 0.1) & bev.valid
    obs = LaneTracer(bev).trace(grid, 0.5)
    seen = obs.centres[obs.kinds >= 1]
    assert len(seen) > 8
    dist = np.hypot(seen[:, 0], seen[:, 1] - radius)
    assert np.abs(dist - radius).max() < 0.03


def test_one_edge_gives_centre(bev):
    # Car hugging the left border: the right border lies outside the view near the car.
    obs = LaneTracer(bev).trace(lane_grid(bev, lambda x: 0.0 * x - 0.18), 0.5)
    seen = obs.centres[obs.kinds >= 1]
    assert np.abs(seen[:, 1] + 0.18).max() < 0.025


def test_glare_hole_does_not_turn_the_trace_around(bev):
    grid = lane_grid(bev, lambda x: 0 * x)
    xs, ys = bev.cell_centres()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    grid &= ~(((X - 0.42) / 0.12) ** 2 + ((Y - 0.05) / 0.08) ** 2 < 1)   # hole near the car
    prior = np.c_[np.linspace(0.3, 1.5, 40), np.zeros(40)]
    obs = LaneTracer(bev).trace(grid, 0.5, path_prior(prior))
    assert obs.ok
    assert np.all(np.diff(obs.centres[:, 0]) > 0)          # always moving away from the car
    assert np.abs(obs.centres[obs.kinds >= 1, 1]).max() < 0.06


def test_lane_width_learning():
    w = LaneWidth(0.5)
    for _ in range(40):
        w.update([0.47] * 10)
    assert abs(w.value - 0.47) < 0.005
    w.update([0.2] * 10)          # implausible: ignored
    assert abs(w.value - 0.47) < 0.005
