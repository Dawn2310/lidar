"""Build the road-segmentation dataset from CVAT polygon exports.

Every capture is split along time: the frame range is cut into eight equal
chunks, chunk 2 goes to validation, chunk 5 to test, and frames within GAP
frames of a held-out chunk are dropped so near-duplicate neighbours of a
held-out frame never reach training.
"""

import argparse
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
VAL_CHUNKS = (2,)
TEST_CHUNKS = (5,)
CHUNKS = 8
GAP = 4


def read_cvat(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            return ElementTree.fromstring(archive.read("annotations.xml"))
    return ElementTree.parse(str(path)).getroot()


def split_of(frame, first, last):
    span = (last - first + 1) / CHUNKS
    chunk = min(CHUNKS - 1, int((frame - first) / span))
    if chunk in VAL_CHUNKS:
        return "val"
    if chunk in TEST_CHUNKS:
        return "test"
    for held in VAL_CHUNKS + TEST_CHUNKS:
        start = first + held * span
        end = first + (held + 1) * span
        if start - GAP <= frame < end + GAP:
            return "gap"
    return "train"


def rasterize(frame_xml, size):
    mask = np.zeros((size[1], size[0]), np.uint8)
    polygons = [p for p in frame_xml.findall("polygon") if p.get("label", "").lower() == "road"]
    for polygon in polygons:
        points = [tuple(map(float, xy.split(","))) for xy in polygon.get("points").split(";")]
        # Rasterize with 1/16 px precision so edges keep their sub-pixel position.
        pts = np.round(np.asarray(points) * 16).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_8, shift=4)
    return mask, len(polygons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=HERE / "sources.json")
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text(encoding="utf-8"))
    base = args.sources.resolve().parent
    if args.output.exists():
        shutil.rmtree(args.output)
    (args.output / "images").mkdir(parents=True)
    (args.output / "masks").mkdir()
    samples, counts = [], Counter()
    for capture in sources["captures"]:
        images = (base / capture["images"]).resolve()
        root = read_cvat((base / capture["labels"]).resolve())
        labelled = []
        for frame in root.findall("image"):
            size = (int(frame.get("width")), int(frame.get("height")))
            mask, polygons = rasterize(frame, size)
            if polygons:
                labelled.append((int(Path(frame.get("name")).stem), frame.get("name"), mask))
        if not labelled:
            raise ValueError("No road polygons in %s" % capture["labels"])
        first = min(f for f, _, _ in labelled)
        last = max(f for f, _, _ in labelled)
        for number, name, mask in labelled:
            split = split_of(number, first, last)
            counts[(capture["name"], split)] += 1
            if split == "gap":
                continue
            source = images / Path(name).name
            photo = cv2.imdecode(np.fromfile(str(source), np.uint8), cv2.IMREAD_COLOR)
            if photo is None or photo.shape[:2] != mask.shape:
                raise ValueError("Image missing or size differs from its label: %s" % source)
            if mask.min() == mask.max():
                raise ValueError("Label has no background or no road: %s" % source)
            sample_id = "%s_%06d" % (capture["name"], number)
            shutil.copyfile(str(source), str(args.output / "images" / (sample_id + ".jpg")))
            ok, png = cv2.imencode(".png", mask)
            png.tofile(str(args.output / "masks" / (sample_id + ".png")))
            samples.append({"id": sample_id, "capture": capture["name"], "frame": number,
                            "split": split, "image": "images/%s.jpg" % sample_id,
                            "mask": "masks/%s.png" % sample_id})
    manifest = {"labels": {"background": 0, "road": 255}, "samples": samples}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for (name, split), count in sorted(counts.items()):
        print("%s %-5s %d" % (name, split, count))
    print("Dataset written to %s (%d samples)" % (args.output, len(samples)))


if __name__ == "__main__":
    main()
