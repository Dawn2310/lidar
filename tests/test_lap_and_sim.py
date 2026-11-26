import math

import numpy as np
import pytest

import simulate
from jnc import config as config_mod
from jnc.lap import LapProfile
from jnc.planning import SpeedPlanner, curvature_profile


def driven_curvature(laps, noise, seed=0):
    track = simulate.Track(simulate.SERPENTINE, 0.5)
    pts = np.vstack([track.centre] * laps)
    _, _, k = curvature_profile(pts, 0.01, window=0.05)
    rng = np.random.default_rng(seed)
    return k + rng.normal(0, noise, len(k)), track.length


def test_lap_length_is_learned_not_half_a_lap():
    kappa, length = driven_curvature(3, noise=0.15)
    lap = LapProfile(config_mod.load()["lap"], SpeedPlanner())
    v = 0.6
    for i, k in enumerate(kappa):
        lap.update(i * 0.01 / v, v, k)
    assert lap.lap_length == pytest.approx(length, rel=0.03)


def test_preview_slows_down_before_the_hairpin():
    kappa, length = driven_curvature(3, noise=0.05)
    planner = SpeedPlanner(v_max=1.2, a_lat=1.0, a_brake=1.0)
    lap = LapProfile(config_mod.load()["lap"], planner)
    v = 0.6
    speeds = []
    for i, k in enumerate(kappa):
        lap.update(i * 0.01 / v, v, k)
        if lap.profile is not None and i % 10 == 0:
            p = lap.preview(0)
            if p is not None:
                speeds.append(p["v"])
    assert speeds, "the profile never became usable"
    # Somewhere along the lap the learned bends must limit the speed well below v_max.
    assert min(speeds) < 0.9 and max(speeds) > min(speeds) + 0.2


@pytest.mark.slow
def test_closed_loop_lap_at_default_settings():
    args = simulate.parser().parse_args(["--laps", "1", "--v-max", "0.5", "--a-lat", "0.9"])
    result = simulate.run(args)
    assert result["completed"]
    assert result["max_wheel_over_line_m"] < 0
    assert result["holds"] <= 1          # only the wait for the first camera frame
