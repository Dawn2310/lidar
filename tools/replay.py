"""Run the car's perception on recorded frames and save annotated pictures.

    python tools/replay.py FRAMES_DIR --calibration calibration.json --out replay/
    python tools/replay.py FRAMES_DIR --estimate-from straight.jpg --hfov 100 --out replay/

Without a paper calibration, ``--estimate-from`` derives a provisional one from
a frame on a straight with the car centred and parallel: the vanishing point
of the two lane edges gives the camera pitch and yaw, and the rate at which
the lane widens down the image gives the camera height for the given lane
width. The horizontal field of view must be assumed, so distances along the
road are only approximate. Use it to inspect perception, not to drive.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "car"))

from jnc import config as config_mod  # noqa: E402
from jnc.calibration import lens_from_road  # noqa: E402
from jnc.geometry import GroundModel, undistort_points  # noqa: E402
from jnc.overlay import VIEW, render  # noqa: E402
from jnc.perception import Perception, clean_mask  # noqa: E402
from jnc.segmenter import RoadSegmenter  # noqa: E402


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def estimate_calibration(road, hfov_deg, lane_width, cam_x=0.15):
    """Pinhole calibration with lens correction from a straight-lane road mask
    at full image resolution."""
    h, w = road.shape
    distortion, lens_note = lens_from_road(road, (w, h))
    pts_left, pts_right = [], []
    for v in range(int(0.5 * h), int(0.97 * h)):
        line = road[v]
        c = w // 2
        if not line[c] or not (line[:c] == 0).any() or not (line[c:] == 0).any():
            continue
        left = c - int(np.argmax(line[c::-1] == 0))
        right = c + int(np.argmax(line[c:] == 0))
        if left <= 2 or right >= w - 3:
            continue
        pts_left.append((left + 0.5, v + 0.5))
        pts_right.append((right - 0.5, v + 0.5))
    if len(pts_left) < 10:
        raise ValueError("Both lane edges must be visible in the lower half of the frame.")
    L = undistort_points(pts_left, (w, h), distortion)
    R = undistort_points(pts_right, (w, h), distortion)
    al, bl = np.polyfit(L[:, 1], L[:, 0], 1)
    ar, br = np.polyfit(R[:, 1], R[:, 0], 1)
    v0 = (bl - br) / (ar - al)
    u0 = al * v0 + bl
    slope = ar - al                       # lane width in px per row below the horizon
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2)
    pitch = math.atan((h / 2.0 - v0) / f)
    height = lane_width * math.cos(pitch) / slope
    yaw = math.atan((u0 - w / 2.0) * math.cos(pitch) / f)
    model = GroundModel.from_pinhole(w, h, f, cam_x, height, pitch, yaw_rad=yaw, distortion=distortion)
    return model, {"pitch_deg": math.degrees(pitch), "height_m": height, "yaw_deg": math.degrees(yaw),
                   "vanishing_point": [u0, v0], "hfov_deg": hfov_deg, "distortion": distortion,
                   "lens": lens_note}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", type=Path, help="folder of .jpg frames or a single image")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--estimate-from", type=Path)
    p.add_argument("--hfov", type=float, default=100.0)
    p.add_argument("--lane-width", type=float, default=0.50)
    p.add_argument("--model", type=Path, default=ROOT / "car" / "models" / "road.onnx")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--sheet", type=int, default=12, help="frames on the contact sheet")
    args = p.parse_args()
    cfg = config_mod.load()
    seg = RoadSegmenter(str(args.model), "onnxruntime")
    if args.calibration:
        data = json.loads(args.calibration.read_text(encoding="utf-8"))
        ground = GroundModel.from_dict(data)
        width = data.get("lane_width_m") or args.lane_width
        info = {"source": str(args.calibration)}
    elif args.estimate_from:
        frame = read(args.estimate_from)
        prob, _ = seg.predict(frame)
        full = cv2.resize(prob, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.5
        ground, info = estimate_calibration(clean_mask(full, frame), args.hfov, args.lane_width)
        width = args.lane_width
    else:
        p.error("give --calibration or --estimate-from")
    print("calibration:", json.dumps(info))
    perception = Perception(ground, seg.size, width, cfg["perception"])
    ground_view = ground.scaled(*VIEW)
    frames = sorted(args.frames.glob("*.jpg")) if args.frames.is_dir() else [args.frames]
    frames = frames[::args.every]
    args.out.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for path in frames:
        frame = read(path)
        prob, small = seg.predict(frame)
        obs, _, grid, q = perception.process(prob, small)
        view = render(frame, prob, ground_view, obs, None, None,
                      [path.stem, "seen %.2f m  both %.0f%%  W %.2f" % (q["observed_m"], 100 * q["both_fraction"],
                                                                      q["lane_width_m"])], grid, perception.bev)
        cv2.imencode(".jpg", view)[1].tofile(str(args.out / (path.stem + ".jpg")))
        rows.append({"frame": path.stem, **{k: q[k] for k in ("ok", "observed_m", "both_fraction", "lane_width_m")}})
        tiles.append(view)
    if tiles:
        pick = [tiles[i] for i in np.linspace(0, len(tiles) - 1, min(args.sheet, len(tiles))).astype(int)]
        while len(pick) % 4:
            pick.append(np.zeros_like(pick[0]))
        sheet = np.vstack([np.hstack(pick[i:i + 4]) for i in range(0, len(pick), 4)])
        cv2.imencode(".jpg", sheet)[1].tofile(str(args.out / "_sheet.jpg"))
    ok = [r for r in rows if r["ok"]]
    summary = {"frames": len(rows), "ok": len(ok),
               "observed_m_median": float(np.median([r["observed_m"] for r in rows])) if rows else None,
               "both_edges_median": float(np.median([r["both_fraction"] for r in rows])) if rows else None,
               "lane_width_final": rows[-1]["lane_width_m"] if rows else None}
    (args.out / "summary.json").write_text(json.dumps({"calibration": info, "summary": summary, "frames": rows},
                                                      indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
