"""Use ROS Melodic from Python 3.

ROS Melodic ships rospy for Python 2, but its code also runs on Python 3 once
the pure-Python helpers rospkg and catkin_pkg are importable. If they are not
installed for Python 3, the Python 2 copies are borrowed through a small
shim directory, which avoids needing internet access on the car.
"""

import os
import sys
import tempfile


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
