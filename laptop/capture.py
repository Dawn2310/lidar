"""Save raw camera frames from the running car for labelling.

    python laptop/capture.py --jetson 10.3.94.32 --lap cua-u-1            # 3 frames/s until Ctrl+C
    python laptop/capture.py --jetson 10.3.94.32 --lap toi --manual       # one frame per Enter

Frames come from the car's dashboard server (/frame.jpg, the unprocessed
camera image) and go to data/raw/<time>_<lap>/ next to this folder.
Label them in CVAT with polygons named "road", then add the folder and its
export to training/sources.json.
"""

import argparse
import ipaddress
import json
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"


def grab(url):
    with urlopen(url, timeout=3) as r:
        data = r.read(5 * 1024 * 1024 + 1)
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("not a complete JPEG")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jetson", type=ipaddress.IPv4Address, default=ipaddress.IPv4Address("10.3.94.32"))
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--lap", required=True)
    p.add_argument("--fps", type=float, default=3.0)
    p.add_argument("--manual", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.lap):
        p.error("--lap: chữ không dấu, số, - hoặc _")
    url = "http://%s:%d/frame.jpg" % (args.jetson, args.port)
    folder = ROOT / ("%s_%s" % (datetime.now().strftime("%Y%m%d_%H%M%S"), args.lap)) / "images"
    folder.mkdir(parents=True)
    saved = 0
    print("Lưu ảnh vào", folder)
    try:
        while True:
            if args.manual:
                input("Enter để chụp (Ctrl+C để kết thúc) ")
            tick = time.monotonic()
            try:
                jpeg = grab(url)
            except (OSError, ValueError) as exc:
                print("Chưa lấy được ảnh:", exc)
                time.sleep(0.5)
                continue
            saved += 1
            (folder / ("%06d.jpg" % saved)).write_bytes(jpeg)
            if args.manual or saved % 20 == 0:
                print("Đã lưu", saved, "ảnh")
            if not args.manual:
                time.sleep(max(0.0, 1.0 / args.fps - (time.monotonic() - tick)))
    except (KeyboardInterrupt, EOFError):
        pass
    (folder.parent / "capture.json").write_text(json.dumps(
        {"source": url, "lap": args.lap, "images": saved, "mode": "manual" if args.manual else "auto",
         "fps": None if args.manual else args.fps}, indent=1), encoding="utf-8")
    print("\nĐã lưu %d ảnh." % saved)


if __name__ == "__main__":
    main()
