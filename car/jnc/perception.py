"""From a road-probability mask to a metric lane observation."""

from __future__ import division

import cv2
import numpy as np

from .geometry import BirdsEye
from .lane import LaneTracer, LaneWidth, path_prior


def red_pixels(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 10) | (h >= 160)) & (s >= 90) & (v >= 60)


def clean_mask(road, bgr=None, max_hole=0.25, max_red=0.25, min_area=40):
    """Remove specks and fill enclosed holes that are not red mat.

    Glare on the glossy vinyl can punch a hole in the predicted road. The red
    island inside a hairpin can also look enclosed by road, so a hole is only
    filled when the camera shows little red inside it.
    """
    road = road.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=4)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    road = keep[labels].astype(np.uint8)
    h, w = road.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - road, connectivity=4)
    red = red_pixels(bgr) if bgr is not None else None
    for k in range(1, count):
        x, y, bw, bh, area = stats[k]
        if x == 0 or y == 0 or x + bw == w or y + bh == h or area > max_hole * h * w:
            continue
        hole = labels == k
        if red is not None and red[hole].mean() > max_red:
            continue
        road[hole] = 1
    return road.astype(bool)


class Perception(object):
    def __init__(self, ground, mask_size, lane_width, settings):
        self.bev = BirdsEye(ground, mask_size, x_range=(0.0, settings["bev_range_m"]),
                            y_half=settings["bev_half_width_m"], res=settings["bev_resolution_m"],
                            max_footprint=settings["max_footprint_m"])
        self.tracer = LaneTracer(self.bev, step=settings["trace_step_m"],
                                 max_length=settings["trace_length_m"],
                                 extrapolate=settings["extrapolate_m"])
        self.width = LaneWidth(lane_width)
        self.half_car = settings["car_half_width_m"]
        self.confident_length = settings["confident_length_m"]

    def process(self, road_prob, bgr_small=None, prior_path=None):
        """``road_prob`` is a float map in [0, 1] at the mask size."""
        mask = clean_mask(road_prob > 0.5, bgr_small)
        grid = self.bev.warp(mask.astype(np.float32)) > 0.5
        prior = path_prior(prior_path) if prior_path is not None else None
        obs = self.tracer.trace(grid, self.width.value, prior)
        if not obs.ok and prior is not None:
            obs = self.tracer.trace(grid, self.width.value, None)
        width = self.width.update(obs.widths)
        offset, heading = obs.first_offset()
        quality = {
            "ok": obs.ok,
            "observed_m": obs.observed_length,
            "length_m": obs.length,
            "both_fraction": obs.both_fraction,
            "lane_width_m": width,
            "offset_m": offset,
            "heading_rad": heading,
            "confident": obs.observed_length >= self.confident_length,
        }
        return obs, mask, grid, quality
