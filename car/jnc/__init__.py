"""Jetson Nano Claude: metric lane perception and control for the Waveshare JetRacer ROS.

The modules in this package are free of ROS and wall-clock calls so the same
code runs on the car, in the offline replay tool and in the simulator. Every
time value is passed in explicitly, in seconds.

Frames:
  image   pixels (u right, v down) at a stated resolution
  vehicle metres, origin at the rear-axle centre, x forward, y left
  odom    metres, a fixed frame in which the car's pose is integrated
"""

__version__ = "1.0.0"
