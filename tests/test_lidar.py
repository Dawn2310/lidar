"""Lidar driving: avoidance, mapping and the conditions that must stop the car."""

import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lidar_drive")


def load(name):
    """The car runs these files from one flat folder, so they are not a package."""
    sys.path.insert(0, ROOT)
    try:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]
    finally:
        sys.path.remove(ROOT)


slam, planner, driver = load("slam"), load("planner"), load("driver")
sim, node = load("sim"), load("drive_lidar")


def config():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def run(*argv):
    return sim.run(sim.parser().parse_args([str(a) for a in argv]))


@pytest.mark.parametrize("world", ["boxes", "track", "deadend"])
def test_static_arena_without_touching(world):
    r = run("--world", world, "--seed", 5, "--time", 40)
    assert r["crashes"] == 0 and not r["stuck"]
    assert r["distance_m"] > 8
    assert r["map_error_cm"] < 5


def test_weak_steering_is_measured_and_still_safe():
    r = run("--world", "boxes", "--seed", 1, "--time", 60, "--steer-gain", 0.8)
    assert r["crashes"] == 0 and not r["stuck"]
    assert 0.65 < r["gain"] < 0.85


def test_wrong_sweep_direction_is_found():
    r = run("--world", "deadend", "--seed", 3, "--time", 40, "--wrong-sweep")
    assert r["sweep_ok"] and r["crashes"] == 0


@pytest.mark.parametrize("error", [0, 90, 180, -90])
def test_lidar_mounted_any_way_round_is_found(error):
    r = run("--world", "boxes", "--seed", 3, "--time", 30, "--yaw-error", error)
    assert r["yaw_known"] and r["yaw"] == 180 and r["crashes"] == 0 and r["distance_m"] > 5


class Feed(object):
    """A car standing in a 3 x 2 m room."""

    def __init__(self, **car):
        c = config()
        c["car"].update(car, lidar_checked=True)
        self.d, self.t = driver.LidarDriver(c), 0.0
        a = -math.pi + np.arange(720) * math.pi / 360 + math.pi
        with np.errstate(divide="ignore"):
            self.ranges = np.minimum(np.where(np.cos(a) > 0, 2.0, 1.0) / np.abs(np.cos(a)), 1.0 / np.abs(np.sin(a)))

    def go(self, seconds, v=0.0, omega=0.0, scan=True, odom=True):
        out = None
        for _ in range(int(round(seconds / 0.05))):
            self.t += 0.05
            if odom:
                self.d.on_odom(self.t, v, omega(self.d) if callable(omega) else omega)
            if scan and int(self.t / 0.05) % 3 == 0:
                self.d.on_scan(self.t - 0.13, self.t, self.ranges, -math.pi, math.pi / 360)
            out = self.d.step(self.t)
        return out


def test_moves_only_after_start_and_stops_on_lost_sensors():
    f = Feed()
    assert f.go(1.0).speed == 0
    f.d.start()
    assert f.go(0.5).speed > 0
    assert f.go(0.6, scan=False).speed == 0         # lidar gone
    assert f.go(0.5).speed > 0
    assert f.go(0.6, odom=False).speed == 0         # chassis gone
    assert f.go(0.5).speed > 0
    f.d.stop()
    assert f.go(0.1).speed == 0


def test_turns_without_echoes_stop_the_car_like_a_lost_lidar():
    """The lidar keeps sending turns at the normal rate, but every one is empty
    ("inf"): a broken lidar, not an empty room. Never drive on such turns."""
    f = Feed()
    f.go(1.0)
    f.d.start()
    assert f.go(0.5).speed > 0
    good = f.ranges
    f.ranges = np.full(720, np.inf)
    out = f.go(0.6)
    assert out.speed == 0 and "điểm đo" in out.reason
    f.ranges = np.where(np.arange(720) < 5, good, np.inf)            # five echoes left
    assert f.go(0.6).speed == 0
    f.ranges = good                                                 # working again
    f.go(0.2)
    assert f.go(0.5).speed > 0
    # Something right at the lidar hides half the view: the other half is still right.
    before = f.d.scan_time
    f.ranges = np.where(np.arange(720) < 360, good, np.inf)
    f.go(0.3)
    assert f.d.scan_fault is None and f.d.scan_time > before


def _rock(d, pose_at, seconds):
    """Forward 2 s, back 2 s, ... as the driver commands, with the car at pose_at(t)."""
    d.tracker.pose_at = pose_at
    shut = []
    d._close_off = lambda t, pose, s: shut.append(s)
    t = 0.0
    while t < seconds and d.running:
        t += 0.05
        speed = 0.3 if int(t / 2) % 2 == 0 else -0.3
        d.distance += abs(speed) * 0.05
        d._watch_loop(t, speed)
    return shut


def test_forward_and_back_on_one_spot_shuts_that_way_then_gives_up():
    f = Feed()
    f.go(1.0)
    f.d.start()
    shut = _rock(f.d, lambda t: (0.05 * math.sin(t), 0.0, 0.0), 40)
    assert shut == [driver.LOOP_SHUT_S] * (driver.LOOP_GIVE_UP - 1)
    assert not f.d.running and "Tiến lùi" in f.d.reason


def test_forward_and_back_while_getting_somewhere_is_left_alone():
    f = Feed()
    f.go(1.0)
    f.d.start()
    assert _rock(f.d, lambda t: (0.1 * t, 0.0, 0.0), 40) == [] and f.d.running


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_stops_when_it_turns_against_the_steering(seed):
    r = run("--world", "boxes", "--seed", seed, "--time", 30, "--steer-gain", -0.95)
    assert "ngược" in r["stopped"] and r["distance_m"] < 4 and r["crashes"] == 0


def test_does_not_creep_towards_a_wall_beside_it():
    r = run("--world", "deadend", "--seed", 408, "--time", 45)
    assert r["crashes"] == 0 and r["min_gap_cm"] > 2


def test_unknown_car_in_a_tight_spot_waits_for_the_person():
    f = Feed()
    f.d.yaw_known = False
    f.ranges = np.minimum(f.ranges, 0.25)
    f.go(1.0)
    f.d.start()
    assert f.go(0.5).speed == 0 and not f.d.running and "đúng hướng" in f.d.reason
    f.d.trust_yaw()
    assert f.d.yaw_known and not f.d.running            # confirming never starts the car


def test_wall_in_front_blocks_every_arc():
    c = config()
    local = planner.LocalPlanner(c["car"], c["drive"])
    y = np.linspace(-1.5, 1.5, 200)
    plan = local.plan(np.c_[np.full(200, c["car"]["front_m"] + 0.08), y], 0.0, None)
    assert plan["free"] < 0.24
    assert local.plan_reverse(plan["field"]) is not None


def test_matcher_recovers_a_known_move():
    g = slam.GridSlam()
    a = np.linspace(-math.pi, math.pi, 500, endpoint=False)
    a += 0.001
    walls = np.c_[np.cos(a), np.sin(a)] * np.minimum(2.0 / np.abs(np.cos(a)), 1.3 / np.abs(np.sin(a)))[:, None]
    for k in range(5):
        g.update(walls, (0, 0, 0), 0.1 * k)
    true = (0.05, -0.03, 0.06)
    c, s = math.cos(true[2]), math.sin(true[2])
    moved = np.c_[c * (walls[:, 0] - true[0]) + s * (walls[:, 1] - true[1]),
                  -s * (walls[:, 0] - true[0]) + c * (walls[:, 1] - true[1])]
    pose = g.update(moved, (0, 0, 0), 1.0)
    assert math.hypot(pose[0] - true[0], pose[1] - true[1]) < 0.025 and abs(pose[2] - true[2]) < 0.01  # half a map cell


def test_odometry_uses_gyro_without_its_offset_and_survives_a_restart():
    got = []
    o = node.Odometry(lambda t, v, w: got.append((v, w)))
    t = 0.0
    for _ in range(50):
        t += 0.04
        o.on_imu(t, 0.02)
        o.on_odom(t, 0.0, 0.0, 0.0)
    assert abs(got[-1][1]) < 1e-6
    x = 0.0
    for k in range(20):
        t, x = t + 0.04, x + 0.012
        o.on_imu(t, 0.52)
        o.on_odom(t, x, 0.0, 0.0)
    assert got[-1] == pytest.approx((0.3, 0.5), abs=0.01)
    n = len(got)
    o.on_odom(t + 0.04, -5.0, 2.0, 1.0)             # counter restarted: not a movement
    assert len(got) == n


def test_page_silence_waits_resumes_then_gives_up(tmp_path, monkeypatch):
    import threading
    car = node.Car(config(), False, str(tmp_path))
    car.send = lambda v, s: None
    car.config["server"]["deadman_s"] = 0.2
    monkeypatch.setattr(node, "GIVE_UP_S", 1.2)
    car.driver.start()
    car.page_at = time.monotonic()
    thread = threading.Thread(target=car.loop)
    thread.start()
    try:
        time.sleep(0.6)
        assert car.driver.running and car.driver.waiting        # silent: stands still
        car.page_at = time.monotonic()
        time.sleep(0.12)
        assert car.driver.running and not car.driver.waiting    # back: goes on
        time.sleep(1.6)
        assert not car.driver.running and "trang web" in car.driver.reason
    finally:
        car.alive = False
        thread.join()


def test_waiting_car_stands_still_and_goes_on():
    d = driver.LidarDriver(config())
    d.yaw_known = True
    t, speeds = 0.0, []
    for k in range(120):
        t += 0.05
        d.on_odom(t, 0.0, 0.0)
        if k % 2 == 0:
            d.on_scan(t - 0.1, t, np.full(360, 3.0), 0.0, 2 * math.pi / 360)
        if k == 20:
            d.start()
        d.waiting = 40 <= k < 80
        speeds.append(d.step(t).speed)
    assert speeds[39] > 0 and speeds[81] > 0
    assert d.running and not any(speeds[40:80])


def test_log_names_the_code_version(tmp_path):
    import gzip
    rec = node.Recorder(str(tmp_path / "run"))
    rec.open({"a": 1})
    rec.close()
    with gzip.open(str(tmp_path / "run" / "log.jsonl.gz"), "rt", encoding="utf-8") as f:
        first = json.loads(f.readline())
    assert first["k"] == "config" and first["code"] == node.code_version() and len(first["code"]) == 12


def test_speed_panel_limits(tmp_path):
    car = node.Car(config(), False, str(tmp_path))
    for _, values in node.MODES:
        assert set(values) == set(node.LIMITS)
        car.set_drive(values)
        assert car.driver.v_max == values["v_max"] and car.driver.local.drive["a_lat"] == values["a_lat"]
    for bad in ({"v_max": 3}, {"margin_m": 0}, {"v_max": "1"}, {"v_max": float("nan")}, {"v_max": True}):
        with pytest.raises(ValueError):
            car.set_drive(bad)
    assert car.driver.v_max == node.MODES[-1][1]["v_max"]


def test_large_gyro_offset_is_removed():
    """One real car reports 0.516 rad/s while standing still."""
    seen = []
    o = node.Odometry(lambda t, v, w: seen.append((v, w)))
    t = x = 0.0
    for k in range(60):
        t += 0.02
        o.on_imu(t, 0.516 + 0.001 * (k % 2))
        o.on_odom(t, x, 0.0, 0.0)
    assert abs(o.bias - 0.5165) < 0.002 and abs(seen[-1][1]) < 0.01
    for k in range(50):                                 # driving straight
        t, x = t + 0.02, x + 0.006
        o.on_imu(t, 0.516)
        o.on_odom(t, x, 0.0, 0.0)
    assert abs(seen[-1][1]) < 0.01 and abs(seen[-1][0] - 0.3) < 0.01


def test_turns_round_in_a_dead_end():
    d = driver.LidarDriver(config())
    y = np.arange(-1.6, 0.45, 0.02)
    walls = np.vstack([np.c_[y, 0 * y + 0.3], np.c_[y, 0 * y - 0.3], np.c_[0 * y[:30] + 0.45, np.linspace(-.3, .3, 30)]])
    field = d.local.clearance_field(walls)
    # The way on is behind: good is a pose that looks back.
    legs = d.local.plan_turn(field, lambda x, y, th: 2 + x + 25.0 * (np.cos(th) > -0.5))
    assert legs and any(g < 0 for g, _, _ in legs)
    x = y = th = 0.0
    for gear, kappa, length in legs:
        for _ in range(int(round(length / 0.02))):
            x, y, th = x + gear * 0.02 * math.cos(th), y + gear * 0.02 * math.sin(th), th + gear * kappa * 0.02
            assert d.local.body_clear(field, np.array([x]), np.array([y]), np.array([th]))[0] > -0.01
    assert math.cos(th) < -0.4


def test_removed_obstacle_leaves_the_route_at_once():
    cfg = config()
    cfg["car"]["lidar_checked"] = True
    d, n = driver.LidarDriver(cfg), 720
    inc, t = 2 * math.pi / n, 0.0
    angles = -math.pi + inc + np.arange(n) * inc + math.pi
    ways = []
    for k in range(50):
        g = np.zeros((300, 400), np.uint8)
        g[:6] = g[-6:] = g[:, :6].T[:] = 1
        g[:, -6:] = 1
        if k < 40:
            g[60:240, 180:200] = 1
        t += 0.13
        d.on_odom(t - 0.06, 0, 0)
        d.on_odom(t, 0, 0)
        d.on_scan(t - 0.13, t, sim.World(g, []).cast(1.1, 1.5, angles), -math.pi + inc, inc)
        ways.append(float(d.explorer.to_go((0, 0, 0))(np.array([1.0]), np.zeros(1), np.zeros(1), True)[0]))
    assert ways[38] > 20 and ways[-1] < 10                  # 1.3 s after it was taken away


def test_known_steering_starts_at_full_speed():
    cfg = config()
    assert driver.LidarDriver(cfg).steered < 0.3            # a new car: slow until a first bend
    cfg["car"]["steer_gain"] = 1.22                         # measured on an earlier run
    assert driver.LidarDriver(cfg).steered >= 0.3


def test_slows_down_before_a_turn_the_way_needs():
    """A corridor goes 1.2 m straight on, then turns left. The look-ahead must
    see the turn coming while the car still drives straight."""
    import cv2
    e = planner.Explorer(config()["car"], config()["drive"])
    res, x0, y0 = 0.04, -0.6, -1.0
    xx, yy = np.meshgrid(x0 + res * (np.arange(75) + 0.5), y0 + res * (np.arange(90) + 0.5))
    free = ((xx > -0.5) & (xx < 1.8) & (np.abs(yy) < 0.35)) | ((xx > 1.1) & (xx < 1.8) & (yy > -0.35) & (yy < 2.4))
    room = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * res
    goal = np.where(free & (yy > 2.2), 0.0, e.headings.FAR).astype(np.float32)
    e.field = (e.headings.compute(room.astype(np.float32), free, goal, res), x0, y0, res)
    bends = e.bends(e.to_go((0.0, 0.0, 0.0)), 3.0)
    sharp = [s for s, k in bends if k > 1.2]
    assert sharp and 0.5 < sharp[0] < 1.5
    assert max(k for s, k in bends if s < 0.3) < 1.0


def test_dead_ends_of_a_closed_arena_are_found():
    """A ring road round an island, and a narrow pocket off it: the car can drive
    the ring for ever, but in the pocket it must back out."""
    import cv2
    e = planner.Explorer(config()["car"], config()["drive"])
    res = 0.04
    wall = np.ones((125, 150), np.uint8)
    wall[3:97, 3:147] = 0                                   # arena 5.8 m x 3.8 m
    wall[30:70, 35:115] = 1                                 # island: ring road about 1.1 m wide
    wall[97:122, 72:82] = 0                                 # pocket 40 cm wide, 1 m deep, off the ring
    free = wall == 0
    room = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) * res
    through = (e.headings.viable(room, free, res) & e.headings.viable(room, free, res, -1)).any(axis=0)
    assert through[15, 75] and through[85, 20] and through[90, 77]  # on the ring, also at the pocket's mouth
    assert not through[112, 77]                                     # deep in the pocket


def test_turns_off_early_at_speed_for_a_box_put_down_ahead():
    """The route was found before the box was there and says: straight on.
    Slow, the car may drive closer first; fast, it must turn off now."""
    cfg = config()
    cfg["drive"]["a_brake"] = 1.0
    local = planner.LocalPlanner(cfg["car"], cfg["drive"])

    def to_go(x, y, th, plain=False):
        v = 5.0 - x + 2.0 * np.abs(y) + 1.0 * np.abs(np.sin(th))
        return v if plain else np.clip(v - 5.0, -2, 4)
    y = np.linspace(-0.2, 0.2, 25)
    box = np.vstack([np.c_[np.full(25, 1.4), y], np.c_[np.full(25, 1.6), y]])
    assert abs(local.plan(box, 0.0, to_go, 1.0)["kappa"]) > 0.5
    assert abs(local.plan(box, 0.0, to_go, 0.2)["kappa"]) < 0.3
