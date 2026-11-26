"""ROS Melodic link from Python 3: /cmd_vel out, wheel odometry in.

ROS Melodic ships rospy for Python 2, but its code also runs on Python 3 once
the pure-Python helpers rospkg and catkin_pkg are importable. If they are not
installed for Python 3, the Python 2 copies are borrowed through a small
shim directory, which avoids needing internet access on the car.
"""

from __future__ import division

import os
import sys
import tempfile
import threading
import time


def import_rospy():
    try:
        import rospy  # noqa: F401
        return rospy
    except ImportError as first:
        shim = os.path.join(tempfile.gettempdir(), "jnc-py2-shim")
        if not os.path.isdir(shim):
            os.makedirs(shim)
        for name in ("rospkg", "catkin_pkg"):
            target = os.path.join("/usr/lib/python2.7/dist-packages", name)
            link = os.path.join(shim, name)
            if os.path.isdir(target) and not os.path.exists(link):
                os.symlink(target, link)
        if shim not in sys.path:
            sys.path.append(shim)
        try:
            import rospy  # noqa: F811
            return rospy
        except ImportError:
            raise ImportError("rospy is not usable from Python 3 (%s). Run: pip3 install --user rospkg catkin_pkg"
                              % first)


class RosLink(object):
    """Publishes drive commands and reports wheel odometry."""

    def __init__(self, cmd_topic, odom_topic, on_odom=None):
        rospy = import_rospy()
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        self.rospy = rospy
        self.Twist = Twist
        rospy.init_node("jetson_nano_claude", anonymous=False, disable_signals=True)
        self.pub = rospy.Publisher(cmd_topic, Twist, queue_size=1)
        self.on_odom = on_odom
        self.odom_lock = threading.Lock()
        self.odom = None  # (monotonic time, speed m/s, yaw rate rad/s)
        self.sub = rospy.Subscriber(odom_topic, Odometry, self._odom, queue_size=5)
        self.cmd_topic = cmd_topic

    def _odom(self, msg):
        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z
        if v != v or w != w:  # NaN
            return
        sample = (time.monotonic(), float(v), float(w))
        with self.odom_lock:
            self.odom = sample
        if self.on_odom is not None:
            self.on_odom(*sample)

    def latest_odom(self):
        with self.odom_lock:
            return self.odom

    def other_publishers(self):
        """Other nodes publishing on the command topic (teleop, old lane nodes)."""
        try:
            import rosgraph
            master = rosgraph.Master(self.rospy.get_name())
            publishers, _, _ = master.getSystemState()
            for topic, nodes in publishers:
                if topic == self.cmd_topic:
                    return [n for n in nodes if n != self.rospy.get_name()]
        except Exception:
            pass
        return []

    def chassis_connected(self):
        return self.pub.get_num_connections() > 0

    def send(self, speed, steer):
        msg = self.Twist()
        msg.linear.x = float(speed)
        # The Waveshare driver reads angular.z as the front tyre angle in rad (+ = left).
        msg.angular.z = float(steer)
        self.pub.publish(msg)

    def stop(self, repeats=5):
        for _ in range(repeats):
            try:
                self.pub.publish(self.Twist())
            except Exception:
                return
            time.sleep(0.02)

    def shutdown(self):
        self.stop()
        self.rospy.signal_shutdown("exit")


class NullLink(object):
    """Stand-in when running without ROS (preview on a laptop)."""

    def __init__(self, *args, **kwargs):
        self.last = (0.0, 0.0)

    def latest_odom(self):
        return None

    def other_publishers(self):
        return []

    def chassis_connected(self):
        return False

    def send(self, speed, steer):
        self.last = (speed, steer)

    def stop(self, repeats=5):
        self.last = (0.0, 0.0)

    def shutdown(self):
        pass
