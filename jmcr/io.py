"""UTF-8 JSON Lines and lossless class-index images."""

import json
from pathlib import Path

import cv2
import numpy as np


def records(path):
    rows = {}
    with Path(path).open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("id")
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"{path}, line {i}: expected a unique nonempty string id")
            rows[key] = row
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def paired_rows(manifest, predictions):
    rows, outputs = records(manifest), records(predictions)
    if rows.keys() != outputs.keys():
        raise ValueError(
            "Include one prediction record per input image, even when objects is empty"
        )
    for key in sorted(rows):
        objects = outputs[key]["objects"]
        if not isinstance(objects, list):
            raise TypeError(f"{key}: expected a list of objects")
        yield rows[key], objects


def read_image(manifest, row, field="image"):
    path = Path(manifest).parent / row[field]
    mode = cv2.IMREAD_COLOR if field == "image" else cv2.IMREAD_UNCHANGED
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def proposals(objects):
    """Validate only predictions. Do not pass labels or reference corners to the model."""
    out = []
    for obj in objects:
        box = np.asarray(obj["bbox"], float)
        poly = np.asarray(obj["polygon"], float)
        if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
            raise ValueError("Invalid xyxy bounding box")
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.isfinite(poly).all():
            raise ValueError("An initial mask needs at least three finite vertices")
        p = {"bbox": box.tolist(), "polygon": poly.tolist()}
        if "confidence" in obj:
            p["confidence"] = float(obj["confidence"])
        out.append(p)
    return out


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
