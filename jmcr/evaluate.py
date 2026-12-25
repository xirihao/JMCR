"""Evaluate frozen proposals and JMCR with identical box associations."""

import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import contour_quad
from .io import paired_rows
from .labels import annotation

THRESHOLDS = (1, 3, 5)


def size_group(g):
    if not g["eligible"]:
        return "below_60x15"
    long = g.get("long", max(g["bbox"][2] - g["bbox"][0], g["bbox"][3] - g["bbox"][1]))
    return "60_to_119" if long < 120 else "120_to_239" if long < 240 else "240_plus"


def score_record(row, gt):
    from .geometry import corner_errors, match

    objects = row["objects"]
    paired = {j: i for i, j, _ in match(objects, gt)}
    targets = []
    for j, g in enumerate(gt):
        item = dict(
            id=row["id"],
            gt_index=j,
            eligible=bool(g["eligible"]),
            corner_proxy=bool(g["corner_proxy"]),
            size_group=size_group(g),
            matched=j in paired,
            status="detection_missed",
            errors=None,
        )
        if j in paired:
            p = objects[paired[j]]
            item["prediction_index"] = paired[j]
            item["status"] = "no_corner_reference"
            if g["corner_proxy"]:
                q = np.asarray(p.get("quad"), float)
                if p.get("corner_failure") or q.shape != (4, 2) or not np.isfinite(q).all():
                    item["status"] = "corner_output_failed"
                    item["failure_reason"] = p.get(
                        "corner_failure", "invalid_corner_shape_or_values"
                    )
                else:
                    errors = corner_errors(q, g["quad"])
                    item["errors"] = errors.astype(float).tolist()
                    item["status"] = "valid_corner_output"
        targets.append(item)
    return targets, len(paired), len(objects) - len(paired)


def _bucket(items):
    refs = [x for x in items if x["corner_proxy"]]
    errors = np.asarray([x["errors"] for x in refs if x["errors"] is not None], float)
    means = errors.mean(1) if len(errors) else np.asarray([])
    maxima = errors.max(1) if len(errors) else np.asarray([])
    return dict(
        objects_gt=len(items),
        matched=sum(x["matched"] for x in items),
        corner_proxy_gt=len(refs),
        corner_proxy_matched=sum(x["matched"] for x in refs),
        valid_corner_outputs=len(errors),
        proxy_detection_misses=sum(not x["matched"] for x in refs),
        proxy_corner_output_failures=sum(x["status"] == "corner_output_failed" for x in refs),
        proxy_mean_corner_error_px=float(means.mean()) if len(means) else None,
        proxy_median_target_mean_px=float(np.median(means)) if len(means) else None,
        proxy_p95_max_corner_error_px=float(np.percentile(maxima, 95)) if len(maxima) else None,
        all4_thresholds={
            str(t): dict(
                count=int(np.sum(maxima <= t)),
                rate_all_proxies=float(np.sum(maxima <= t) / len(refs)) if refs else None,
                rate_valid_outputs=float(np.mean(maxima <= t)) if len(maxima) else None,
            )
            for t in THRESHOLDS
        },
    )


def segmentation_counts(objects, label, foreground):
    import cv2
    import numpy as np

    assert label.ndim == 2
    predicted = np.zeros(label.shape, np.uint8)
    for o in objects:
        polygon = np.asarray(o.get("refined_polygon", o["polygon"]), np.float64)
        if (
            polygon.ndim != 2
            or polygon.shape[1:] != (2,)
            or len(polygon) < 3
            or not np.isfinite(polygon).all()
        ):
            raise ValueError("Invalid predicted mask polygon")
        cv2.fillPoly(predicted, [np.rint(polygon).astype(np.int32)], 1)
    truth = label == foreground
    intersection = int(((predicted > 0) & truth).sum())
    pred_count, true_count = int(predicted.sum()), int(truth.sum())
    union = pred_count + true_count - intersection
    return dict(
        intersection=intersection,
        union=union,
        predicted=pred_count,
        truth=true_count,
        iou=intersection / union if union else 1.0,
        dice=2 * intersection / (pred_count + true_count) if pred_count + true_count else 1.0,
    )


def summarize(targets, detections, intersection, union):
    result = _bucket(targets)
    matched = result["matched"]
    eligible = [t for t in targets if t["eligible"]]
    rates = result["all4_thresholds"]
    counts = dict(
        annotations=len(targets),
        detections=detections,
        matched=matched,
        references=result["corner_proxy_gt"],
        valid=result["valid_corner_outputs"],
    )
    return dict(
        counts=counts,
        precision_pct=100 * matched / max(1, detections),
        recall_pct=100 * matched / max(1, len(targets)),
        recall_60x15_pct=100 * sum(t["matched"] for t in eligible) / max(1, len(eligible)),
        mce_px=result["proxy_mean_corner_error_px"],
        p95_max_px=result["proxy_p95_max_corner_error_px"],
        **{
            f"A{t}_pct": (
                100 * rates[str(t)]["rate_all_proxies"] if counts["references"] else None
            )
            for t in THRESHOLDS
        },
        foreground_iou_pct=100 * intersection / union if union else None,
    )


def evaluate(manifest, predictions, *, direct=False):
    targets = []
    detections = intersection = union = 0
    for row, objects in paired_rows(manifest, predictions):
        binary, references = annotation(manifest, row)
        if direct:
            # Preserve the frozen detector boxes. Use only its initial contour.
            objects = [
                dict(
                    bbox=p["bbox"],
                    polygon=p["polygon"],
                    quad=contour_quad(p["polygon"]).tolist(),
                )
                for p in objects
            ]
        counts = segmentation_counts(objects, binary, 1)
        intersection += counts["intersection"]
        union += counts["union"]
        detections += len(objects)
        per_object, _, _ = score_record({"id": row["id"], "objects": objects}, references)
        targets.extend(per_object)
    return summarize(targets, detections, intersection, union)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--direct", action="store_true", help="Fit the initial contour as a baseline"
    )
    args = parser.parse_args()
    metrics = evaluate(args.manifest, args.predictions, direct=args.direct)
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
