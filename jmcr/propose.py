"""Export predictions from a trained, single-class YOLO11n-seg front end."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .geometry import box_iou, contour_quad
from .io import read_image, records, save_rows


def _fallback_quad(image, bbox):
    """Use only a detector bbox and RGB pixels to estimate the array quadrilateral."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = np.array(bbox, dtype=float)
    pad = max(3, int(min(x1 - x0, y1 - y0) * 0.08))
    left, top = max(0, int(x0) - pad), max(0, int(y0) - pad)
    right, bottom = min(w, int(x1) + pad + 1), min(h, int(y1) + pad + 1)
    roi = image[top:bottom, left:right]
    fallback = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    if roi.size == 0 or min(roi.shape[:2]) < 5:
        return fallback
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    masks = [
        dark,
        255 - dark,
        cv2.morphologyEx(cv2.Canny(gray, 25, 80), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
    ]
    candidates = []
    target = np.array(bbox) - [left, top, left, top]
    target_area = max((x1 - x0) * (y1 - y0), 1)
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < target_area * 0.12 or len(c) < 4:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            iou = box_iou([x, y, x + bw, y + bh], target)
            if iou < 0.35:
                continue
            q = contour_quad(c)
            ratio = area / max(cv2.contourArea(q), 1)
            solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1)
            score = iou * 0.75 + min(1, ratio) * 0.15 + solidity * 0.1
            candidates.append((score, q + [left, top]))
    return max(candidates, key=lambda x: x[0])[1].astype(np.float32) if candidates else fallback


def yolo_proposals(model, image, device, confidence=0.65):
    """Require a mask polygon for each proposal. Coordinates refer to the source image."""
    result = model.predict(
        source=image,
        imgsz=640,
        conf=confidence,
        iou=0.5,
        device=device,
        half=str(device).startswith("cuda"),
        verbose=False,
        rect=True,
        retina_masks=True,
        max_det=20,
    )[0]
    if not len(result.boxes):
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    polygons = result.masks.xy if result.masks is not None else []
    objects = []
    for index, (box, score) in enumerate(zip(boxes, scores, strict=True)):
        poly = polygons[index] if index < len(polygons) else []
        if len(poly) < 3:
            poly = _fallback_quad(image, box)
        objects.append(dict(bbox=box.tolist(), confidence=float(score), polygon=poly.tolist()))
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Supply an existing panel segmentation checkpoint")
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.task != "segment" or len(model.names) != 1:
        raise ValueError("Use a YOLO checkpoint trained for the single solar panel class")
    rows = records(args.manifest)
    save_rows(
        args.output,
        (
            {
                "id": k,
                "objects": yolo_proposals(model, read_image(args.manifest, r), args.device),
            }
            for k, r in rows.items()
        ),
    )


if __name__ == "__main__":
    main()
