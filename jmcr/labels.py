"""Read the frozen data split without altering its class labels."""

import numpy as np

from .geometry import mask_objects
from .io import read_image


def decode_palette(bgr):
    """Exact nearest RGB-cube palette, including JPEG deviations, without erosion."""
    # Cube vertex 111 (white) is absent from the official seven-color palette.
    bits = bgr > 127
    code = bits[:, :, 0].astype(np.uint8) * 4 + bits[:, :, 1] * 2 + bits[:, :, 2]
    white = code == 7
    if white.any():
        # Nearest allowed cube vertex drops the smallest B/G/R channel.
        drop = np.argmin(bgr[white], axis=1)
        code[white] = 7 - np.array([4, 2, 1], np.uint8)[drop]
    lut = np.array([0, 1, 2, 4, 3, 5, 6, 0], np.uint8)
    return lut[code]


def annotation(manifest, row):
    """Accept a class index image or the original TriM-SOD color palette."""
    mask = read_image(manifest, row, "label")
    if row.get("palette") == "trim":
        if mask.ndim != 3 or mask.shape[-1] != 3:
            raise ValueError("Expected a TriM-SOD color annotation")
        binary = (decode_palette(mask) == 3).astype(np.uint8)
    else:
        if mask.ndim != 2:
            raise ValueError(
                "Provide a single-channel class-index image or specify palette=trim"
            )
        binary = (mask == row["foreground_class"]).astype(np.uint8)
    return binary, mask_objects(binary, foreground=1)
