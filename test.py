"""Run SSP segmentation and joint refinement on images, with optional evaluation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from jmcr.evaluate import evaluate
from jmcr.io import read_image, save_rows
from jmcr.model import load_model
from jmcr.predict import refine
from jmcr.propose import yolo_proposals

WEIGHTS = Path(__file__).resolve().parent / "weights"
FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def image_files(source):
    if source.is_file() and source.suffix.lower() in FORMATS:
        return [source]
    if not source.is_dir():
        raise ValueError("Choose an image or a directory of images.")
    paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
    if not paths:
        raise ValueError(f"No supported images in {source}")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Use a unique filename stem for each input image.")
    return paths


def save_visuals(folder, stem, image, panels):
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for panel in panels:
        polygon = panel.get("refined_polygon", panel["polygon"])
        points = np.rint(polygon).astype(np.int32)
        cv2.fillPoly(mask, [points], 255)

    overlay = image.copy()
    overlay[mask > 0] = cv2.addWeighted(
        image, 0.68, np.full_like(image, (125, 151, 0)), 0.32, 0
    )[mask > 0]
    width = max(1, round(min(image.shape[:2]) / 500))
    for panel in panels:
        if "quad" not in panel:
            continue
        corners = np.rint(panel["quad"]).astype(np.int32)
        cv2.polylines(overlay, [corners], True, (220, 202, 0), width, cv2.LINE_AA)
        for xy in corners:
            cv2.circle(overlay, tuple(xy), 3 * width + 1, (36, 22, 9), -1, cv2.LINE_AA)
            cv2.circle(overlay, tuple(xy), 3 * width, (73, 207, 255), -1, cv2.LINE_AA)

    for name, array in (("masks", mask), ("overlays", overlay)):
        ok, encoded = cv2.imencode(".png", array)
        if not ok:
            raise OSError(f"Failed to encode {stem}")
        (folder / name / f"{stem}.png").write_bytes(encoded.tobytes())


def run(args):
    paths = image_files(args.source.resolve())
    detector_path = WEIGHTS / "SSP_YOLO11n-seg.pt"
    refiner_path = WEIGHTS / "SSP_S11.pt"
    for p in (detector_path, refiner_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
    if args.labels is not None:
        labels = args.labels.resolve()
        if not labels.is_dir():
            raise ValueError("--labels must point to a directory of SSP class-index PNG files.")
        for p in paths:
            label = labels / f"{p.stem}.png"
            if not label.is_file():
                raise FileNotFoundError(f"No label for {p.name}: {label}")

    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use an empty or new output directory: {output}")
    detector = YOLO(str(detector_path))
    if detector.task != "segment" or len(detector.names) != 1:
        raise ValueError("Expected the SSP solar panel segmentation checkpoint.")
    model = load_model(refiner_path, args.device)
    for name in ("masks", "overlays"):
        (output / name).mkdir(exist_ok=True, parents=True)

    def predictions():
        for i, path in enumerate(paths, start=1):
            image = read_image(results, {"image": str(path)})
            objects = yolo_proposals(detector, image, args.device)
            panels = refine(model, image, objects)
            save_visuals(output, path.stem, image, panels)
            print(f"[{i}/{len(paths)}] {path.name}  {len(panels)} detections")
            yield {"id": path.stem, "objects": panels}

    results = output / "predictions.jsonl"
    save_rows(results, predictions())
    if args.labels is not None:
        manifest = output / "manifest.jsonl"
        save_rows(
            manifest,
            (
                {
                    "id": p.stem,
                    "image": str(p),
                    "label": str(labels / f"{p.stem}.png"),
                    "foreground_class": 2,
                }
                for p in paths
            ),
        )
        scores = {
            "direct_contour_fitting": evaluate(manifest, results, direct=True),
            "jmcr": evaluate(manifest, results),
        }
        report = json.dumps(scores, indent=2, allow_nan=False)
        (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
        print(report)
    print(f"Results saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Image file or directory")
    parser.add_argument("--labels", type=Path, help="Optional SSP label directory")
    parser.add_argument("--output", type=Path, default=Path("results"), help="New output folder")
    default = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default, help="cpu or cuda:0")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
