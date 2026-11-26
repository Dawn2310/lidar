import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "car"))
sys.path.insert(0, str(ROOT / "tools"))

from jnc.geometry import BirdsEye, GroundModel  # noqa: E402


@pytest.fixture
def camera():
    """Pinhole camera like the simulator's: 100 deg HFOV, 17 cm high, 22 deg down."""
    f = 320.0 / math.tan(math.radians(50))
    return GroundModel.from_pinhole(640, 480, f, 0.17, 0.17, math.radians(22))


@pytest.fixture
def bev(camera):
    return BirdsEye(camera, (192, 144), x_range=(0.0, 2.2), y_half=1.1, res=0.0125, max_footprint=0.05)


def lane_grid(bev, centre_y, width=0.5):
    """Boolean road grid for a lane whose centre is y = centre_y(x)."""
    xs, ys = bev.cell_centres()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return (np.abs(Y - centre_y(X)) < width / 2) & bev.valid
