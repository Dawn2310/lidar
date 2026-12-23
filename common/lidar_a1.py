#!/usr/bin/env python3
"""Read an RPLIDAR A1 from its serial port and publish /scan.

Replaces the rplidar_ros package, which some cars do not have. Uses the A1's
express scan: 4000 points/s, about 540 per turn. The message follows the
rplidar_ros convention, so the rest of the code works with either.

    python3 lidar_a1.py                 # publish /scan
    python3 lidar_a1.py --test          # no ROS: print what the lidar sees
"""

from __future__ import division, print_function

import argparse
import glob
import math
import os
import signal
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BINS = 720                          # half a degree
RANGE_MIN, RANGE_MAX = 0.15, 12.0
PACKET = 84


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def holders(port):
    """Other processes that have the port open: [(pid, command line)]."""
    real, found = os.path.realpath(port), []
    for link in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if os.path.realpath(link) != real:
                continue
            pid = int(link.split("/")[2])
            if pid != os.getpid() and pid not in [p for p, _ in found]:
                with open("/proc/%d/cmdline" % pid, "rb") as f:
                    found.append((pid, f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()))
        except (OSError, ValueError):
            continue
    return found


def checksum_ok(p):
    value = 0
    for b in bytearray(p[2:]):
        value ^= b
    return value == (p[0] & 0x0F) | ((p[1] & 0x0F) << 4)


def start_angle(p):
    return ((p[2] | (p[3] << 8)) & 0x7FFF) / 64.0


def points(packets, following):
    """(angle in degrees, distance in m) of express packets, 32 points each.
    Angles run clockwise from each packet's start angle and are spread up to the
    start angle of the ``following`` packet."""
    raw = np.frombuffer(b"".join(bytes(p) for p in packets), np.uint8).reshape(-1, PACKET)
    cabins = raw[:, 4:].reshape(-1, 16, 5).astype(np.int32)
    d = np.empty((len(raw), 32))
    offset = np.empty((len(raw), 32), np.int32)
    for k, (lo, hi, nibble) in enumerate(((0, 1, cabins[:, :, 4] & 15), (2, 3, cabins[:, :, 4] >> 4))):
        value = cabins[:, :, lo] | (cabins[:, :, hi] << 8)
        d[:, k::2] = (value & 0xFFFC) / 4000.0
        value = nibble | ((value & 3) << 4)
        offset[:, k::2] = np.where(value >= 32, value - 64, value)      # 6 bits, signed
    a0 = np.array([start_angle(p) for p in packets])[:, None]
    step = ((np.array(following)[:, None] - a0) % 360.0) / 32.0
    return a0 + step * np.arange(32) - offset / 8.0, d


class Turns(object):
    """Collects packets into whole turns: calls sink(t_start, t_end, ranges).

    ``ranges`` has BINS entries in the rplidar_ros order: bearing -180..180
    counter-clockwise, the lidar's own zero mark at +-180; inf = no echo."""

    def __init__(self, sink):
        self.sink = sink
        self.data = bytearray()
        self.last = None                       # newest good packet, waiting for its successor
        self.packets, self.following = [], []
        self.carry = (np.zeros(0), np.zeros(0))
        self.t0 = None
        self.bad = 0

    def feed(self, data, now):
        self.data.extend(data)
        while len(self.data) >= PACKET:
            p = self.data[:PACKET]
            if p[0] >> 4 != 0xA or p[1] >> 4 != 0x5 or not checksum_ok(p):
                del self.data[0]
                self.bad += 1
                self.last = None
                continue
            del self.data[:PACKET]
            # Packets still waiting in the buffer arrived later than this one.
            t = now - len(self.data) / PACKET * 32 / 4000.0
            if self.last is not None:
                a, b = start_angle(self.last), start_angle(p)
                self.packets.append(self.last)
                self.following.append(b)
                if b < a - 180.0:
                    self._turn(t)
            self.last = p

    def _turn(self, t):
        """The newest packet crosses the zero mark: everything before it is one turn."""
        angle, distance = points(self.packets, self.following)
        after = angle[-1] >= 360.0
        end = t - after.sum() / 4000.0
        angle = np.concatenate([self.carry[0], angle.ravel()])
        distance = np.concatenate([self.carry[1], distance.ravel()])
        new = np.zeros(len(angle), bool)
        new[-32:] = after
        if self.t0 is not None and 0.05 < end - self.t0 < 0.5 and len(angle) > 300:
            ok = (distance > 0) & ~new
            ranges = np.full(BINS, np.inf)
            k = np.round((180.0 - angle[ok]) / (360.0 / BINS)).astype(int) + BINS // 2
            np.minimum.at(ranges, k % BINS, distance[ok])
            self.sink(self.t0, end, ranges)
        self.carry = (angle[new], distance[new])
        self.t0 = end
        self.packets, self.following = [], []


def find_port():
    """The lidar's port: its own USB adapter if it has one, else the second
    port of the Waveshare board. /dev/ttyACM0 is the chassis: never touched."""
    adapters = sorted(glob.glob("/dev/serial/by-id/*CP210*") + glob.glob("/dev/serial/by-id/*Silicon_Labs*"))
    return adapters[0] if adapters else "/dev/ttyACM1"


class Port(object):
    """A raw serial port, so that the car needs no pyserial."""

    def __init__(self, path, timeout=0.3):
        import fcntl
        import termios
        self.termios, self.timeout = termios, timeout
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)          # nobody else may open it now
            speed = termios.B115200
            mode = termios.CS8 | termios.CREAD | termios.CLOCAL
            chars = termios.tcgetattr(self.fd)[6]
            termios.tcsetattr(self.fd, termios.TCSANOW, [0, 0, mode, 0, speed, speed, chars])
            fcntl.ioctl(self.fd, termios.TIOCMBIC, struct.pack("I", termios.TIOCM_DTR))   # low DTR runs the motor
        except Exception:
            os.close(self.fd)
            raise

    def read(self, size):
        """Up to ``size`` bytes; fewer when the timeout passes."""
        import select
        out, end = bytearray(), time.monotonic() + self.timeout
        while len(out) < size:
            left = end - time.monotonic()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                break
            part = os.read(self.fd, size - len(out))
            if not part:
                raise RuntimeError("Mất cổng lidar (rút dây?).")
            out += part
        return out

    def write(self, data):
        os.write(self.fd, bytes(data))

    def reset_input_buffer(self):
        self.termios.tcflush(self.fd, self.termios.TCIFLUSH)

    def close(self):
        os.close(self.fd)


class LidarA1(object):
    def __init__(self, port):
        self.port = Port(port)

    def _command(self, code, reply, payload=None):
        """Send a request; returns the reply's data, or None."""
        frame = bytearray([0xA5, code])
        if payload is not None:
            frame += bytearray([len(payload)]) + payload
            value = 0
            for b in frame:
                value ^= b
            frame.append(value)
        self.port.reset_input_buffer()
        self.port.write(frame)
        head, end = bytearray(), time.monotonic() + 1.5
        while time.monotonic() < end:
            head += self.port.read(1)
            if len(head) >= 7 and head[-7:-5] == b"\xa5\x5a":
                size = struct.unpack("<I", bytes(head[-5:-1]))[0] & 0x3FFFFFFF
                return bytearray(self.port.read(size)) if reply else bytearray()
        return None

    def start(self):
        self.stop()
        info = self._command(0x50, True)
        if not info or len(info) < 20:
            self.port.write(b"\xa5\x40")        # restart it: it may hang after a power dip
            time.sleep(1.0)
            raise RuntimeError("Lidar không trả lời. Kiểm tra dây lidar và nguồn.")
        health = self._command(0x52, True)
        if health and health[0] == 2:
            self.port.write(b"\xa5\x40")        # reset after a protection stop
            time.sleep(1.0)
            raise RuntimeError("Lidar báo lỗi bảo vệ, đã khởi động lại nó.")
        if self._command(0x82, False, bytearray(5)) is None:
            raise RuntimeError("Lidar không chịu bắt đầu quét.")
        return "model %d, firmware %d.%02d" % (info[0], info[2], info[1])

    def stop(self):
        self.port.write(b"\xa5\x25")
        time.sleep(0.05)
        self.port.reset_input_buffer()

    def run(self, sink, alive):
        turns, heard = Turns(sink), time.monotonic()
        while alive():
            data = self.port.read(PACKET)
            now = time.monotonic()
            if data:
                heard = now
                turns.feed(data, now)
            elif now - heard > 2.0:
                raise RuntimeError("Lidar ngừng gửi dữ liệu.")

    def close(self):
        try:
            self.stop()
        except Exception:
            pass
        self.port.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="default: found by itself")
    p.add_argument("--holders", action="store_true", help="only list the process ids that hold the port")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    args.port = args.port or find_port()
    if args.holders:
        print(" ".join(str(pid) for pid, _ in holders(args.port)))
        return
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: done.set())
    busy = holders(args.port)
    if busy:
        log("Cổng lidar %s đang bị chương trình khác giữ:" % args.port)
        for pid, command in busy:
            print("   %d  %s" % (pid, command[:150]))
        sys.exit(3)

    if args.test:
        def sink(t0, t1, r):
            ok = (r > RANGE_MIN) & (r < RANGE_MAX)
            def near(deg):     # 0 = the lidar's zero mark, + = counter-clockwise
                idx = np.arange(int((deg + 180 - 10) * 2), int((deg + 180 + 10) * 2)) + BINS // 2
                part = r[idx % BINS]
                part = part[np.isfinite(part)]
                return "%.2f" % part.min() if len(part) else "--"
            print("%.1f vòng/s  %d điểm  0°:%s  90°:%s  180°:%s  -90°:%s" % (
                1 / (t1 - t0), ok.sum(), near(-180), near(-90), near(0), near(90)), flush=True)
    else:
        from ros_io import import_rospy
        rospy = import_rospy()
        from sensor_msgs.msg import LaserScan
        rospy.init_node("jnc_lidar", disable_signals=True)
        pub = rospy.Publisher("/scan", LaserScan, queue_size=2)

        def sink(t0, t1, r):
            m = LaserScan()
            m.header.stamp = rospy.Time.from_sec(time.time() - (time.monotonic() - t0))
            m.header.frame_id = "laser_frame"
            m.angle_min, m.angle_max, m.angle_increment = -math.pi, math.pi - 2 * math.pi / BINS, 2 * math.pi / BINS
            m.scan_time, m.time_increment = t1 - t0, (t1 - t0) / BINS
            m.range_min, m.range_max = RANGE_MIN, RANGE_MAX
            m.ranges = r.tolist()
            pub.publish(m)

    while not done.is_set():
        lidar = None
        try:
            lidar = LidarA1(args.port)
            log("Lidar A1: " + lidar.start())
            lidar.run(sink, lambda: not done.is_set())
        except Exception as exc:
            log("%s Thử lại sau 2 s." % exc)
            done.wait(2.0)
        finally:
            if lidar is not None:
                lidar.close()


if __name__ == "__main__":
    main()
