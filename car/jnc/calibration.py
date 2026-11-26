"""Ground calibration from a sheet of paper lying flat on the road.

Place a sheet (A4 by default, long side pointing forward) flat on the black
road, centred in front of the car. Measure the distance from the rear axle to
the near edge of the sheet. The four corners of the white sheet are found in
the image and mapped to their known ground positions, which fixes the
image-to-ground homography exactly for a flat floor.
"""

from __future__ import division

import cv2
import numpy as np

from .geometry import GroundModel, estimate_distortion, undistort_points

PAPERS = {"A4": (0.210, 0.297), "A3": (0.297, 0.420), "letter": (0.216, 0.279)}


class CalibrationError(ValueError):
    pass


def find_sheet(bgr):
    """Corners of the white sheet, ordered near-left, near-right, far-right, far-left."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower = gray[h // 3:]
    otsu, _ = cv2.threshold(lower, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (gray >= max(130, otsu)) & (hsv[..., 1] <= 90)
    bright = bright.astype(np.uint8) * 255
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.002 * h * w:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue  # lane lines run off the image; the sheet does not
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        if cv2.contourArea(approx) < 0.9 * area:
            continue
        if best is None or area > best[0]:
            best = (area, approx.reshape(4, 2).astype(np.float32))
    if best is None:
        raise CalibrationError("Không tìm thấy tờ giấy. Đặt giấy phẳng, nằm trọn giữa mặt đường đen, "
                               "không chạm vạch trắng và không bị che.")
    pts = best[1]
    order = np.argsort(pts[:, 1])
    far, near = pts[order[:2]], pts[order[2:]]
    near = near[np.argsort(near[:, 0])]
    far = far[np.argsort(far[:, 0])]
    corners = np.array([near[0], near[1], far[1], far[0]], np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    return corners


def lens_from_road(road, image_size):
    """Distortion coefficient (for ``image_size``) from a straight-lane road
    mask, or 0 with a note when the edges do not allow a reliable estimate."""
    found = estimate_distortion(road)
    if found is None:
        return 0.0, "Không đủ mép làn để đo độ méo ống kính; bỏ qua hiệu chỉnh méo."
    lam, rms, rms0, count = found
    # Accept only when the corrected edges are really straight and the
    # correction clearly helps; a bend ahead would otherwise bias the fit.
    if rms > 1.2 or rms > 0.8 * rms0:
        return 0.0, "Mép làn chưa thẳng (%.1f px); bỏ qua hiệu chỉnh méo. Hiệu chuẩn trên đoạn thẳng." % rms
    h, w = road.shape
    lam_image = lam * (w / float(image_size[0])) * (h / float(image_size[1]))
    return lam_image, "Độ méo ống kính %.2f%% ở góc ảnh (mép làn lệch %.1f → %.1f px)." % (
        100 * lam_image * ((image_size[0] / 2.0) ** 2 + (image_size[1] / 2.0) ** 2), rms0, rms)


def ground_from_sheet(corners, image_size, distance, lateral=0.0, paper="A4", distortion=0.0):
    """Homography from sheet corners; ``distance`` from the rear axle to the near edge."""
    if paper not in PAPERS:
        raise CalibrationError("Khổ giấy không hỗ trợ: %s" % paper)
    width, length = PAPERS[paper]
    if not 0.05 <= distance <= 2.0:
        raise CalibrationError("Khoảng cách tới mép giấy phải từ 0,05 đến 2 m.")
    half = width / 2.0
    ground = np.array([[distance, lateral + half], [distance, lateral - half],
                       [distance + length, lateral - half], [distance + length, lateral + half]], np.float32)
    corrected = undistort_points(corners, image_size, distortion).astype(np.float32)
    H = cv2.getPerspectiveTransform(corrected, ground)
    try:
        model = GroundModel(H, image_size, distortion)
    except ValueError as exc:
        raise CalibrationError("Kết quả hiệu chuẩn không hợp lệ: %s" % exc)
    check(model, corrected)
    return model


def check(model, corners):
    """``corners`` in lens-corrected pixels."""
    w, h = model.size
    horizon = model.horizon_v()
    if horizon >= corners[:, 1].min():
        raise CalibrationError("Đường chân trời tính ra nằm dưới tờ giấy. Kiểm tra lại vị trí giấy.")
    near, ok = model.image_to_ground(np.array([[w / 2.0, h - 1.0]]))
    if not ok[0] or not 0.02 <= near[0, 0] <= 1.0:
        raise CalibrationError("Mép dưới ảnh tính ra cách trục sau %.2f m, không hợp lý. "
                               "Kiểm tra khoảng cách đã đo." % near[0, 0])
    return {"horizon_v": float(horizon), "nearest_ground_m": float(near[0, 0])}
