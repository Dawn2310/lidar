"""Train the road segmenter and export it to ONNX for the Jetson.

    python train.py                       # select on validation, evaluate on test
    python train.py --include-val         # final model: train on train+val

Outputs go to runs/<timestamp>/: road.onnx, best.pt, metrics.json and
worst_test.png (held-out frames with label in green, prediction in red).
"""

import argparse
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from model import INPUT_HEIGHT, INPUT_WIDTH, RoadNet

HERE = Path(__file__).resolve().parent
WORK_SIZE = (320, 240)  # augmentation source resolution


# ----------------------------------------------------------------------------- data
def load_split(root, samples, splits):
    items = []
    for s in samples:
        if s["split"] not in splits:
            continue
        image = cv2.imdecode(np.fromfile(str(root / s["image"]), np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(str(root / s["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, WORK_SIZE, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.float32) / 255.0, WORK_SIZE, interpolation=cv2.INTER_AREA)
        items.append((s, image, mask))
    return items


def eval_tensors(items):
    size = (INPUT_WIDTH, INPUT_HEIGHT)
    images = np.stack([cv2.resize(img, size, interpolation=cv2.INTER_AREA) for _, img, _ in items])
    masks = np.stack([cv2.resize(m, size, interpolation=cv2.INTER_AREA) > 0.5 for _, _, m in items])
    return (torch.from_numpy(images).permute(0, 3, 1, 2).float(), masks)


# ---------------------------------------------------------------------- augmentation
def random_homography(rng):
    w, h = WORK_SIZE
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    tw, th = INPUT_WIDTH, INPUT_HEIGHT
    angle = math.radians(rng.uniform(-4, 4))
    scale = rng.uniform(0.92, 1.14)
    shift = np.array([rng.uniform(-0.07, 0.07) * tw, rng.uniform(-0.05, 0.06) * th])
    centre = np.array([tw / 2, th / 2])
    dst = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    # Camera pitch and yaw change the far part of the image more than the near part.
    dst[:2, 1] += rng.uniform(-0.05, 0.05) * th
    dst[:2, 0] += rng.uniform(-0.04, 0.04, 2) * tw
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    dst = (dst - centre) @ rot.T * scale + centre + shift
    if rng.random() < 0.5:
        dst[:, 0] = tw - dst[:, 0]
        dst = dst[[1, 0, 3, 2]]
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32))


def add_glare(img, rng):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.uniform(0, w), rng.uniform(h * 0.25, h)
        sx = rng.uniform(4, 40)
        sy = sx / rng.uniform(1.0, 7.0) if rng.random() < 0.5 else sx * rng.uniform(0.3, 1.0)
        a = rng.uniform(0, math.pi)
        dx, dy = xx - cx, yy - cy
        u = (dx * math.cos(a) + dy * math.sin(a)) / sx
        v = (-dx * math.sin(a) + dy * math.cos(a)) / sy
        g = np.exp(-0.5 * (u * u + v * v)) * rng.uniform(0.35, 1.0)
        img += (255.0 - img) * g[..., None]
    return img


def add_shadow(img, rng):
    h, w = img.shape[:2]
    poly = np.stack([rng.uniform(-0.2, 1.2, 5) * w, rng.uniform(0.2, 1.2, 5) * h], 1)
    shade = np.zeros((h, w), np.float32)
    cv2.fillPoly(shade, [cv2.convexHull(poly.astype(np.int32))], 1.0)
    shade = cv2.GaussianBlur(shade, (0, 0), rng.uniform(2, 8))
    return img * (1.0 - shade[..., None] * rng.uniform(0.15, 0.55))


def photometric(img, rng):
    img = img.astype(np.float32)
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
        hsv[..., 1] *= rng.uniform(0.6, 1.4)
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    mean = img.mean()
    img = (img - mean) * rng.uniform(0.75, 1.25) + mean
    img = img * rng.uniform(0.65, 1.35) * rng.uniform(0.88, 1.12, 3)
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.75, 1.35)
    if rng.random() < 0.45:
        img = add_glare(img, rng)
    if rng.random() < 0.25:
        img = add_shadow(img, rng)
    if rng.random() < 0.25:
        if rng.random() < 0.5:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.3))
        else:
            n = int(rng.integers(3, 8))
            kernel = np.zeros((n, n), np.float32)
            kernel[n // 2] = 1.0 / n
            rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1)
            kernel = cv2.warpAffine(kernel, rot, (n, n))
            img = cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))
    if rng.random() < 0.4:
        img = img + rng.normal(0, rng.uniform(2, 8), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 91))])
        img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    return img


def augment(image, mask, rng):
    size = (INPUT_WIDTH, INPUT_HEIGHT)
    if rng.random() < 0.1:
        return (cv2.resize(image, size, interpolation=cv2.INTER_AREA),
                cv2.resize(mask, size, interpolation=cv2.INTER_AREA),
                np.ones(size[::-1], np.float32))
    H = random_homography(rng)
    img = cv2.warpPerspective(image, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    target = cv2.warpPerspective(mask, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    valid = cv2.warpPerspective(np.ones(WORK_SIZE[::-1], np.float32), H, size,
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Reflected borders are plausible pixels, but their labels are not real.
    return photometric(img, rng), target, (valid > 0.999).astype(np.float32)


def make_batch(items, indices, rng, device):
    imgs, targets, weights = [], [], []
    for i in indices:
        _, image, mask = items[i]
        img, target, valid = augment(image, mask, rng)
        hard = (target > 0.5).astype(np.uint8)
        edge = cv2.morphologyEx(hard, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        edge = cv2.dilate(edge, np.ones((5, 5), np.uint8))
        imgs.append(img)
        targets.append(target)
        weights.append(valid * (1.0 + 3.0 * edge))
    to = lambda a: torch.from_numpy(np.stack(a)).to(device, non_blocking=True)
    return to(imgs).permute(0, 3, 1, 2).float(), to(targets)[:, None], to(weights)[:, None]


# --------------------------------------------------------------------------- metrics
def loss_fn(logits, target, weight):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * weight).sum() / weight.sum().clamp_min(1)
    valid = (weight > 0).float()
    prob = torch.sigmoid(logits) * valid
    t = target * valid
    dice = 1 - (2 * (prob * t).sum((1, 2, 3)) + 1) / (prob.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def boundary_f1(pred, truth, tol=2.0):
    """F1 of road-edge pixels within ``tol`` px. The image frame is not an
    edge: road running off the picture says nothing about the lane border."""
    inner = np.zeros(pred.shape, bool)
    inner[2:-2, 2:-2] = True

    def edges(m):
        m = m.astype(np.uint8)
        e = (m - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)).astype(bool)
        return e & inner
    pe, te = edges(pred), edges(truth)
    if not pe.any() or not te.any():
        return float(pe.any() == te.any())
    dt = cv2.distanceTransform((~te).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~pe).astype(np.uint8), cv2.DIST_L2, 3)
    precision = (dt[pe] <= tol).mean()
    recall = (dp[te] <= tol).mean()
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


@torch.inference_mode()
def predict(model, images, device, batch=16):
    model.eval()
    out = [model(images[i:i + batch].to(device)).float().cpu() for i in range(0, len(images), batch)]
    return torch.cat(out)[:, 0].numpy()


def evaluate(model, tensors, device):
    images, masks = tensors
    logits = predict(model, images, device)
    preds = logits > 0
    ious = [(p & m).sum() / max(1, (p | m).sum()) for p, m in zip(preds, masks)]
    bfs = [boundary_f1(p, m) for p, m in zip(preds, masks)]
    return float(np.mean(ious)), float(np.mean(bfs)), ious, bfs, preds


def save_worst(items, tensors, preds, scores, path, count=6):
    order = np.argsort(scores)[:count]
    tiles = []
    for i in order:
        img = tensors[0][i].permute(1, 2, 0).numpy().astype(np.uint8).copy()
        for m, color in ((tensors[1][i], (0, 255, 0)), (preds[i], (0, 0, 255))):
            contours = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2]
            cv2.drawContours(img, contours, -1, color, 1)
        img = cv2.resize(img, (384, 288), interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, "%s %.3f" % (items[i][0]["id"], scores[i]), (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imencode(".png", grid)[1].tofile(str(path))


# ---------------------------------------------------------------------------- export
def export_onnx(model, path):
    model = model.cpu().eval()
    dummy = torch.zeros(1, 3, INPUT_HEIGHT, INPUT_WIDTH)
    torch.onnx.export(model, dummy, str(path), input_names=["bgr"], output_names=["road_logit"],
                      opset_version=11, do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(path)))
    rng = np.random.default_rng(0)
    probe = rng.uniform(0, 255, (1, 3, INPUT_HEIGHT, INPUT_WIDTH)).astype(np.float32)
    with torch.inference_mode():
        reference = model(torch.from_numpy(probe)).numpy()
    report = {}
    try:
        import onnxruntime
        session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        report["onnxruntime_max_diff"] = float(np.abs(session.run(None, {"bgr": probe})[0] - reference).max())
    except ImportError:
        report["onnxruntime_max_diff"] = None
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setInput(probe)
    report["opencv_dnn_max_diff"] = float(np.abs(net.forward() - reference).max())
    return report


# ------------------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--views", type=int, default=3, help="augmented passes over the training set per epoch")
    parser.add_argument("--include-val", action="store_true", help="train on train+val and keep the final weights")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = args.output or HERE / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=True)

    samples = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))["samples"]
    train_items = load_split(args.data, samples, {"train", "val"} if args.include_val else {"train"})
    val_items = load_split(args.data, samples, {"val"})
    test_items = load_split(args.data, samples, {"test"})
    val_t, test_t = eval_tensors(val_items), eval_tensors(test_items)
    print("device %s | train %d | val %d | test %d" % (device, len(train_items), len(val_items), len(test_items)), flush=True)

    model = RoadNet(pretrained=not args.no_pretrained).to(device)
    encoder = set(id(p) for p in model.encoder_parameters())
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) in encoder], "lr": 4e-4},
              {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in encoder], "lr": 2e-3}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_items) * args.views / args.batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups], total_steps=args.epochs * steps_per_epoch, pct_start=0.15)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.98), use_buffers=True)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, best_epoch, history = -1.0, 0, []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.concatenate([rng.permutation(len(train_items)) for _ in range(args.views)])
        total = 0.0
        for start in range(0, len(order), args.batch):
            images, targets, weights = make_batch(train_items, order[start:start + args.batch], rng, device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(images)
            loss = loss_fn(logits.float(), targets, weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update_parameters(model)
            total += loss.item() * len(images)
        iou, bf, _, _, _ = evaluate(ema.module, val_t, device)
        score = 0.5 * (iou + bf)
        history.append({"epoch": epoch, "loss": total / len(order), "val_iou": iou, "val_boundary_f1": bf})
        mark = ""
        if args.include_val or score > best:
            best, best_epoch, mark = score, epoch, " *"
            torch.save(ema.module.state_dict(), output / "best.pt")
        print("epoch %3d | loss %.4f | val IoU %.4f | boundary F1 %.4f%s" %
              (epoch, total / len(order), iou, bf, mark), flush=True)

    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    iou, bf, ious, bfs, preds = evaluate(model, test_t, device)
    per_capture = {}
    for (s, _, _), a, b in zip(test_items, ious, bfs):
        per_capture.setdefault(s["capture"], []).append((a, b))
    save_worst(test_items, test_t, preds, [0.5 * (a + b) for a, b in zip(ious, bfs)], output / "worst_test.png")
    export = export_onnx(model, output / "road.onnx")
    metrics = {
        "best_epoch": best_epoch, "train_seconds": time.perf_counter() - started,
        "selection": "final epoch (train+val)" if args.include_val else "best validation score",
        "test_iou": iou, "test_boundary_f1": bf,
        "test_per_capture": {k: {"iou": float(np.mean([a for a, _ in v])),
                                 "boundary_f1": float(np.mean([b for _, b in v])), "frames": len(v)}
                             for k, v in per_capture.items()},
        "test_frames": [{"id": s["id"], "iou": float(a), "boundary_f1": float(b)}
                        for (s, _, _), a, b in zip(test_items, ious, bfs)],
        "input": {"width": INPUT_WIDTH, "height": INPUT_HEIGHT, "layout": "NCHW", "channels": "BGR",
                  "range": [0, 255]},
        "output": {"name": "road_logit", "road": "logit > 0"},
        "export_check": export, "history": history,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print("test IoU %.4f | boundary F1 %.4f | best epoch %d" % (iou, bf, best_epoch))
    print("export check %s" % export)
    print("saved %s" % output)


if __name__ == "__main__":
    main()
