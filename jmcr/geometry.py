"""Contour fitting, mask-derived references and static corner alignment."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def order_quad(q):
    q = np.asarray(q, np.float32).reshape(4, 2)
    a = np.arctan2(q[:, 1] - q[:, 1].mean(), q[:, 0] - q[:, 0].mean())
    q = q[np.argsort(a)]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def quad_sizes(q):
    lens = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    # Conservative projected dimensions: both edges of each pair must qualify.
    return sorted([float(min(lens[0], lens[2])), float(min(lens[1], lens[3]))])


def corner_errors(pred, target):
    """Unordered static corners. Do NOT use this matching for temporal ID tests."""
    pred, target = order_quad(pred), order_quad(target)
    candidates = [np.roll(pred, k, axis=0) for k in range(4)]
    candidates += [np.roll(pred[::-1], k, axis=0) for k in range(4)]
    errors = [np.linalg.norm(p - target, axis=1) for p in candidates]
    return min(errors, key=lambda x: x.mean())


def polygon_mask(poly, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1)
    return mask


def polygon_iou(a, b):
    a = cv2.convexHull(np.asarray(a, np.float32)).reshape(-1, 2)
    b = cv2.convexHull(np.asarray(b, np.float32)).reshape(-1, 2)
    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    try:
        inter = float(cv2.intersectConvexConvex(a, b)[0])
    except cv2.error:
        return 0.0
    return inter / max(area_a + area_b - inter, 1e-6)


def contour_quad(contour, fit=True):
    """Reduce convex hull to four vertices, then robustly fit its four sides."""
    pts = np.asarray(contour, np.float32).reshape(-1, 2)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    if len(hull) < 4:
        return order_quad(cv2.boxPoints(cv2.minAreaRect(pts)))
    while len(hull) > 4:
        prev, nxt = np.roll(hull, 1, axis=0), np.roll(hull, -1, axis=0)
        v1, v2 = hull - prev, nxt - hull
        cost = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        hull = np.delete(hull, int(np.argmin(cost)), axis=0)
    q = order_quad(hull)
    if not fit:
        return q
    lines = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        v = b - a
        length = np.linalg.norm(v)
        if length < 2:
            return q
        v /= length
        normal = np.array([-v[1], v[0]])
        relative = pts - a
        t = relative @ v / length
        dist = np.abs(relative @ normal)
        keep = (t > 0.08) & (t < 0.92) & (dist < max(2.0, min(5.0, length * 0.025)))
        selected = pts[keep]
        if len(selected) < 4:
            lines.append((v, (a + b) / 2))
        else:
            vx, vy, x, y = cv2.fitLine(selected, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([vx, vy]), np.array([x, y])))
    refined = intersect_lines(lines, q)
    if np.max(np.linalg.norm(refined - q, axis=1)) > 10:
        return q
    return refined


def intersect_lines(lines, fallback):
    result = []
    for i in range(4):
        va, pa = lines[(i - 1) % 4]
        vb, pb = lines[i]
        m = np.column_stack([va, -vb])
        if abs(np.linalg.det(m)) < 0.03:
            return fallback.copy()
        t = np.linalg.solve(m, pb - pa)[0]
        result.append(pa + va * t)
    result = np.asarray(result, np.float32)
    if not cv2.isContourConvex(result):
        return fallback.copy()
    return result


def mask_objects(label, min_area=20, *, foreground=2):
    """Extract reference objects from a class-index mask. SSP uses class 2."""
    binary = (label == foreground).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    objects = []
    height, width = label.shape
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or len(c) < 4:
            continue
        x, y, w, h = cv2.boundingRect(c)
        rect = cv2.minAreaRect(c)
        short, long = sorted(rect[1])
        q = contour_quad(c)
        qmask = polygon_mask(q - [x, y], (h, w))
        local = binary[y : y + h, x : x + w]
        fit_iou = float(
            np.logical_and(qmask, local).sum() / max(1, np.logical_or(qmask, local).sum())
        )
        # SSP masks can leave a one-pixel background rim at a cropped image edge.
        clipped = x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2
        poly = cv2.approxPolyDP(c, 0.65, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        objects.append(
            dict(
                bbox=[x, y, x + w, y + h],
                polygon=poly.astype(float).tolist(),
                quad=q.astype(float).tolist(),
                area=float(area),
                short=float(short),
                long=float(long),
                clipped=bool(clipped),
                quad_fit_iou=fit_iou,
                eligible=bool(short >= 15 and long >= 60),
                corner_proxy=bool(
                    short >= 15 and long >= 60 and not clipped and fit_iou >= 0.90
                ),
            )
        )
    return sorted(objects, key=lambda o: (o["bbox"][0], o["bbox"][1]))


def box_iou(a, b):
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max(
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6
    )


def match(pred, gt, mode="box", threshold=0.5):
    if not pred or not gt:
        return []
    matrix = np.array(
        [
            [
                (
                    box_iou(p["bbox"], g["bbox"])
                    if mode == "box"
                    else polygon_iou(p["quad"], g["polygon"])
                )
                for g in gt
            ]
            for p in pred
        ]
    )
    # Prefer the maximum number of threshold-valid matches, then their IoUs.
    rows, cols = linear_sum_assignment(-((matrix >= threshold) * 1000 + matrix))
    return [
        (int(r), int(c), float(matrix[r, c]))
        for r, c in zip(rows, cols)
        if matrix[r, c] >= threshold
    ]
