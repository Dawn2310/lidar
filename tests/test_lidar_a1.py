"""The serial reader against packets made the way the RPLIDAR A1 makes them."""

import importlib.util
import math
import os

import numpy as np
import pytest

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common", "lidar_a1.py")
spec = importlib.util.spec_from_file_location("lidar_a1", PATH)
a1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a1)


def packet(start, degrees, millimetres):
    """Encode 32 points; ``degrees`` are their true clockwise angles."""
    p = bytearray(84)
    q6 = int(round((start % 360) * 64)) % (360 * 64)
    p[2], p[3] = q6 & 255, q6 >> 8
    step = STEP
    for c in range(16):
        nibbles = []
        for j in (0, 1):
            k = 2 * c + j
            offset = int(round((start + step * k - degrees[k]) * 8)) & 63
            raw = (int(millimetres[k]) << 2) | (offset >> 4)
            p[4 + 5 * c + 2 * j], p[5 + 5 * c + 2 * j] = raw & 255, raw >> 8
            nibbles.append(offset & 15)
        p[8 + 5 * c] = nibbles[0] | (nibbles[1] << 4)
    x = 0
    for b in p[2:]:
        x ^= b
    p[0], p[1] = 0xA0 | (x & 15), 0x50 | (x >> 4)
    return p


STEP = 360 * 7.4 / 4000


def room(deg):
    """Distance in mm from inside a 3 x 2 m room; + x is the lidar's zero mark, clockwise angles."""
    a = np.radians(-np.asarray(deg))
    c, s = np.cos(a), np.sin(a)
    with np.errstate(divide="ignore"):
        return 1000 * np.minimum(np.where(c > 0, 2.0, 1.0) / np.abs(c), np.where(s > 0, 0.5, 1.5) / np.abs(s))


def stream(packets):
    out = []
    for n in range(packets):
        start = 32 * n * STEP
        true = start + STEP * np.arange(32) + 0.5 * np.sin(np.arange(32))
        out.append(packet(start, true, room(true)))
    return out


def read(chunks):
    got = []
    turns = a1.Turns(lambda t0, t1, r: got.append((t0, t1, r)))
    for data, t in chunks:
        turns.feed(data, t)
    return got, turns


def test_room_is_read_back():
    packets = stream(90)
    got, turns = read([(p, 0.008 * (n + 1)) for n, p in enumerate(packets)])
    assert turns.bad == 0 and len(got) >= 3
    t0, t1, r = got[1]
    assert 1 / (t1 - t0) == pytest.approx(7.4, abs=0.2)
    bearing = -180 + 0.5 * np.arange(720)               # as published: the zero mark is at +-180
    truth = room(180 - bearing) / 1000
    ok = np.isfinite(r)
    assert ok.mean() > 0.6
    smooth = np.abs(np.gradient(truth)) < 0.01
    assert np.abs(r - truth)[ok & smooth].max() < 0.03
    # 0.5 m on the side counter-clockwise (left) of the zero mark: bearing -90.
    assert r[178:183][np.isfinite(r[178:183])].min() == pytest.approx(0.5, abs=0.01)


def test_damaged_bytes_lose_packets_not_turns():
    data = bytearray().join(stream(90))
    for k in range(1000, len(data), 1500):
        data[k] ^= 0x41
    data = data[17:]                                    # starts in the middle of a packet
    got, turns = read([(data[k:k + 100], k / 10500.0) for k in range(0, len(data), 100)])
    assert turns.bad > 0 and len(got) >= 2
    truth = room(180 - (-180 + 0.5 * np.arange(720))) / 1000
    for _, _, r in got:
        ok = np.isfinite(r) & (np.abs(np.gradient(truth)) < 0.01)
        assert np.abs(r - truth)[ok].max() < 0.03
