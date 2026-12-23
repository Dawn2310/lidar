"""Run the driver again on a recorded drive (log.jsonl.gz) and draw the map.

    python lidar_drive/replay.py log.jsonl.gz --out map.png [--config lidar_drive/config.json]

Use it to try other settings on real data without the car.
"""

from __future__ import division, print_function

import argparse
import gzip
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from driver import LidarDriver  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--out", default="replay.png")
    p.add_argument("--config")
    args = p.parse_args()
    driver, scores, trail = None, [], []
    with gzip.open(args.log, "rt", encoding="utf-8") as f:
        try:
            for line in f:
                m = json.loads(line)
                if m["k"] == "config":
                    config = json.load(open(args.config, encoding="utf-8")) if args.config else m["config"]
                    driver = driver or LidarDriver(config)
                elif m["k"] == "motion":
                    driver.on_odom(m["t"], m["v"], m["w"])
                elif m["k"] == "cmd":
                    driver.curv_cmd = np.tan(m["s"]) / driver.car["wheelbase_m"]
                elif m["k"] == "scan":
                    driver.on_scan(m["t0"], m["t1"], np.array(m["mm"]) / 1000.0, m["a"][0], m["a"][1], *m["r"])
                    scores.append(driver.slam.score or 0.0)
                    trail.append(driver.slam.pose[:2])
        except EOFError:
            print("File log bị cắt giữa chừng, dùng phần đọc được.")
    slam = driver.slam
    print("%d vòng quét, khớp bản đồ trung bình %.0f%%, thấp nhất %.0f%%, chiều quét %s (phiếu %.2f), độ lái %.2f" % (
        len(scores), 100 * np.mean(scores), 100 * np.min(scores[5:] or [0]),
        "thuận" if driver.clockwise else "ngược", driver.sweep_votes, driver.gain))
    known = np.abs(slam.log) > 0.2
    r, c = np.flatnonzero(known.any(axis=1)), np.flatnonzero(known.any(axis=0))
    image = np.full(slam.log.shape + (3,), 160, np.uint8)
    image[slam.known_free()], image[slam.occupied()] = (255, 255, 255), (0, 0, 0)
    for q in np.round(slam.cells(np.array(trail))).astype(int):
        cv2.circle(image, tuple(int(v) for v in q), 0, (200, 120, 30), -1)
    image = image[r[0]:r[-1] + 1, c[0]:c[-1] + 1][::-1]
    cv2.imencode(".png", cv2.resize(image, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST))[1].tofile(args.out)


if __name__ == "__main__":
    main()
