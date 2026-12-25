"""Run the refiner on proposals from a frozen segmentation model."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .decode import decode, make_input
from .io import paired_rows, proposals, read_image, save_rows
from .model import load_model


@torch.inference_mode()
def refine(model, image, objects):
    """Return one object per proposal. All coordinates are in the original image."""
    output = proposals(objects)
    selected = []
    crops = []
    for obj in output:
        x, bounds = make_input(image, obj)
        if x is None:
            obj["corner_failure"] = "invalid_crop"
            continue
        selected.append((obj, bounds))
        crops.append(x.transpose(2, 0, 1))
    if not crops:
        return output
    x = torch.from_numpy(np.stack(crops)).to(next(model.parameters()))
    maps = model(x / 255.0).sigmoid().float().cpu().numpy()
    for (obj, bounds), prob in zip(selected, maps, strict=True):
        if not np.isfinite(prob).all():
            obj["corner_failure"] = "nonfinite_output"
            continue
        corners, polygon, accepted = decode(prob, obj, bounds)
        obj.update(
            quad=corners.tolist(),
            refined_polygon=polygon.tolist(),
            roi_refinement_accepted=accepted,
        )
    return output


def infer_images(model, manifest, proposal_path):
    for row, objects in paired_rows(manifest, proposal_path):
        yield {"id": row["id"], "objects": refine(model, read_image(manifest, row), objects)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--half", action="store_true", help="FP16 inference on CUDA")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device, half=args.half)
    save_rows(args.output, infer_images(model, args.manifest, args.proposals))


if __name__ == "__main__":
    main()
