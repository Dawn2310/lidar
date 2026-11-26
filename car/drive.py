#!/usr/bin/env python3
"""Jetson Nano Claude: autonomous lane driving for the Waveshare JetRacer ROS.

    python3 drive.py                     # on the car (ROS master running)
    python3 drive.py --camera csi        # read the CSI camera directly
    python3 drive.py --no-ros --camera files --files a.jpg b.jpg   # laptop preview

The car starts idle. Open the dashboard link printed below, calibrate once
with a sheet of paper, then press Start.
"""

from __future__ import print_function

import argparse
import os
import signal
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from jnc import __version__, config as config_mod  # noqa: E402
from jnc.camera import CsiCamera, FileCamera, RosCamera  # noqa: E402
from jnc.ros_io import NullLink, RosLink  # noqa: E402
from jnc.runtime import Runtime  # noqa: E402
from jnc.segmenter import RoadSegmenter  # noqa: E402
from jnc.server import serve  # noqa: E402


def local_ip():
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))  # no packet is sent for UDP connect
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="extra JSON merged over config.json")
    parser.add_argument("--camera", choices=("ros", "csi", "files"))
    parser.add_argument("--files", nargs="*", default=[], help="images or videos for --camera files")
    parser.add_argument("--model", help="ONNX road model (default from config)")
    parser.add_argument("--backend", choices=("auto", "tensorrt", "onnxruntime", "opencv"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-ros", action="store_true", help="run without ROS (no driving)")
    args = parser.parse_args()

    cfg = config_mod.load(args.config)
    cam_cfg = cfg["camera"]
    source = args.camera or cam_cfg["source"]
    model = args.model or os.path.join(HERE, cfg["inference"]["model"])
    port = args.port or cfg["server"]["port"]
    log("Jetson Nano Claude %s" % __version__)

    link = NullLink()
    if not args.no_ros:
        link = RosLink(cfg["ros"]["cmd_topic"], cfg["ros"]["odom_topic"])
        log("ROS: gửi %s, đọc %s" % (cfg["ros"]["cmd_topic"], cfg["ros"]["odom_topic"]))

    if source == "csi":
        camera = CsiCamera(cam_cfg.get("output_width", 320), cam_cfg.get("output_height", 240),
                           cam_cfg["fps"], cam_cfg["flip_method"], cam_cfg["latency_s"], log,
                           capture_size=(cam_cfg["width"], cam_cfg["height"]))
    elif source == "ros":
        if args.no_ros:
            parser.error("--camera ros needs ROS")
        camera = RosCamera(cam_cfg["topic"], cam_cfg["latency_s"])
    else:
        if not args.files:
            parser.error("--camera files needs --files")
        camera = FileCamera(args.files)
    log("Camera: %s" % source)

    segmenter = RoadSegmenter(model, args.backend or cfg["inference"]["backend"], config_mod.CACHE_DIR,
                              cfg["inference"]["fp16"], log)
    log("Mô hình đường: %s, đầu vào %dx%d" % (segmenter.name, segmenter.size[0], segmenter.size[1]))
    for error in segmenter.fallback_errors:
        log("  bỏ qua %s" % error)

    runtime = Runtime(cfg, camera, segmenter, link, log)
    server = serve(runtime, port)
    threading.Thread(target=runtime.perception_loop, name="perception", daemon=True).start()
    url = "http://%s:%d/" % (local_ip(), port)
    if runtime.require_key:
        url += "#key=" + runtime.token
    log("Bảng điều khiển: " + url)
    log("Xe đang đứng yên. Nhấn Ctrl+C để thoát.")

    stop = threading.Event()

    def on_signal(*_):
        stop.set()
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    control = threading.Thread(target=runtime.control_loop, name="control", daemon=True)
    control.start()
    try:
        while not stop.wait(0.2):
            if not control.is_alive():
                log("Vòng điều khiển đã dừng bất thường.")
                break
    finally:
        runtime.controller.stop("Thoát chương trình")
        runtime.alive = False
        link.stop()
        runtime.save_learned()
        server.shutdown()
        camera.close()
        link.shutdown()
        log("Đã dừng xe và thoát.")


if __name__ == "__main__":
    main()
