"""Shared encoder and decoder used for all segmentation models."""

from pathlib import Path

import torch
from torch import nn

from ._vendor.unet import unet_parts as _parts


class JMCR(nn.Module):
    """Map BGR plus an initial mask to two logits at the input resolution.

    Channel 0 is foreground. Channel 1 is the shared corner heatmap.
    Module names match the original research checkpoints.
    """

    def __init__(self):
        width, outputs = 16, 2
        super().__init__()
        self.inc = _parts.DoubleConv(4, width)
        self.d1 = _parts.Down(width, width * 2)
        self.d2 = _parts.Down(width * 2, width * 4)
        self.d3 = _parts.Down(width * 4, width * 4)
        self.u1 = _parts.Up(width * 8, width * 2)
        self.u2 = _parts.Up(width * 4, width)
        self.u3 = _parts.Up(width * 2, width)
        self.out = _parts.OutConv(width, outputs)

    def forward(self, x):
        a = self.inc(x)
        b = self.d1(a)
        c = self.d2(b)
        d = self.d3(c)
        return self.out(self.u3(self.u2(self.u1(d, c), b), a))


def fuse(model):
    """Fold batch normalization into convolutions for inference in place."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Sequential):
            for i in range(len(module) - 1):
                if isinstance(module[i], nn.Conv2d) and isinstance(
                    module[i + 1], nn.BatchNorm2d
                ):
                    module[i] = torch.nn.utils.fuse_conv_bn_eval(module[i], module[i + 1])
                    module[i + 1] = nn.Identity()
    return model


def load_model(checkpoint, device="cpu", *, fuse_bn=True, half=False):
    """Read a JMCR training checkpoint or a plain state dictionary."""
    device = torch.device(device)
    if half and device.type != "cuda":
        raise ValueError("Use CUDA for half precision")
    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    model = JMCR()
    model.load_state_dict(state, strict=True)
    model.eval()
    if fuse_bn:
        fuse(model)
    model.to(device)
    return model.half() if half else model
