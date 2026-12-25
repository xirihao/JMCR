"""Crop construction and the R2 decoder. No annotations enter this module."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import contour_quad


def crop_bounds(obj, shape, padding=0.15):
    x0, y0, x1, y1 = np.asarray(obj["bbox"], float)
    px = max(6.0, (x1 - x0) * padding)
    py = max(6.0, (y1 - y0) * padding)
    lo = np.maximum(np.floor([x0 - px, y0 - py]), 0).astype(int)
    hi = np.minimum(np.ceil([x1 + px, y1 + py]), [shape[1], shape[0]]).astype(int)
    return lo, hi


def make_input(image, obj, size=128, padding=0.15):
    lo, hi = crop_bounds(obj, image.shape, padding)
    if np.any(hi - lo < 3):
        return None, None
    crop = image[lo[1] : hi[1], lo[0] : hi[0]]
    coarse = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(coarse, [np.rint(np.asarray(obj["polygon"]) - lo).astype(np.int32)], 255)
    bgr = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([bgr, mask[:, :, None]], axis=2), (lo, hi)


def decode_mask(prob, obj, bounds, threshold=0.5):
    lo, hi = bounds
    wh = hi - lo
    binary = (
        cv2.resize(prob, tuple(map(int, wh)), interpolation=cv2.INTER_LINEAR) >= threshold
    ).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.asarray(obj["polygon"], np.float32), False
    # Select the region most overlapping the predicted mask; no GT is consulted.
    prior = np.zeros_like(binary)
    polygon = np.asarray(obj["polygon"], np.float32) - lo
    cv2.fillPoly(prior, [np.rint(polygon).astype(np.int32)], 1)
    best = None
    best_score = -1
    for c in contours:
        if len(c) < 4 or cv2.contourArea(c) < 6:
            continue
        cm = np.zeros_like(binary)
        cv2.fillPoly(cm, [c], 1)
        overlap = np.logical_and(cm, prior).sum()
        score = overlap / (max(prior.sum(), 1))
        if score > best_score:
            best, best_score = c, score
    if best is None or best_score < 0.35:
        return np.asarray(obj["polygon"], np.float32), False
    p = best.reshape(-1, 2).astype(np.float32)
    p += lo
    ratio = cv2.contourArea(p.astype(np.float32)) / max(
        cv2.contourArea(np.asarray(obj["polygon"], np.float32)), 1
    )
    if not 0.45 < ratio < 1.8:
        return np.asarray(obj["polygon"], np.float32), False
    return p.astype(np.float32), True


def subpixel(heat, point):
    """2-D log-quadratic peak; negative Hessian + bounded step, else centroid."""
    x, y = map(int, point)
    h, w = heat.shape
    if 1 <= x < w - 1 and 1 <= y < h - 1:
        p = np.log(np.maximum(heat[y - 1 : y + 2, x - 1 : x + 2].astype(np.float64), 1e-8))
        dx = (p[1, 2] - p[1, 0]) * 0.5
        dy = (p[2, 1] - p[0, 1]) * 0.5
        xx = p[1, 2] + p[1, 0] - 2 * p[1, 1]
        yy = p[2, 1] + p[0, 1] - 2 * p[1, 1]
        xy = (p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) * 0.25
        det = xx * yy - xy * xy
        if xx < -1e-6 and yy < -1e-6 and det > 1e-8:
            delta = np.array([(xy * dy - yy * dx) / det, (xy * dx - xx * dy) / det])
            if np.isfinite(delta).all() and np.max(np.abs(delta)) <= 1:
                return np.array([x, y], float) + delta
    x0 = max(x - 2, 0)
    x1 = min(x + 3, w)
    y0 = max(y - 2, 0)
    y1 = min(y + 3, h)
    p = heat[y0:y1, x0:x1]
    gy, gx = np.mgrid[y0:y1, x0:x1]
    mass = max(float(p.sum()), 1e-8)
    return np.array([(gx * p).sum() / mass, (gy * p).sum() / mass])


def valid_quad(q, seed):
    q = np.asarray(q, np.float32)
    seed = np.asarray(seed, np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return False
    ratio = cv2.contourArea(q) / max(cv2.contourArea(seed), 1.0)
    return 0.6 < ratio < 1.5


def decode_unordered(seed_native, heat, bounds):
    lo, hi = bounds
    scale = (hi - lo) / heat.shape[0]
    seed = (np.asarray(seed_native) - lo + 0.5) / scale - 0.5
    maximum = cv2.dilate(heat, np.ones((7, 7), np.uint8))
    ys, xs = np.where((heat >= maximum - 1e-7) & (heat >= 0.12))
    if len(xs) < 4:
        return seed_native
    strength = heat[ys, xs]
    keep = np.argsort(-strength)[:20]
    points = np.column_stack([xs[keep], ys[keep]])
    distance = np.linalg.norm(seed[:, None] - points[None], axis=2)
    ri, ci = linear_sum_assignment(distance**2 / 1800 - np.log(strength[keep][None] + 1e-6))
    if len(ri) != 4 or np.any(distance[ri, ci] > 30):
        return seed_native
    refined = np.empty((4, 2), float)
    for row, col in zip(ri, ci):
        refined[row] = subpixel(heat, points[col])
    q = ((refined + 0.5) * scale - 0.5 + lo).astype(np.float32)
    return q if valid_quad(q, seed_native) else seed_native


def decode(probabilities, proposal, bounds):
    """Return four corners, the mask contour in image pixels and its acceptance flag."""
    if probabilities.shape != (2, 128, 128) or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite foreground and heatmap arrays of shape (2, 128, 128)")
    polygon, accepted = decode_mask(probabilities[0], proposal, bounds)
    seed = contour_quad(polygon)
    corners = decode_unordered(seed, probabilities[1], bounds)
    return corners, polygon, bool(accepted)
