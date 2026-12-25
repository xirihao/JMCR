# Joint Mask and Corner Refinement for Spacecraft Solar Panels

**JMCR** refines the initial mask of each solar panel and locates its four corners in the original image. It works with different segmentation models.

## Release Status

- [x] 🎬 Release demonstration videos.
- [x] 📦 Release model weights and evaluation code for SSP.
- [ ] 💻 Release the full source code (coming soon).

## Inference pipeline · 60 s

https://github.com/user-attachments/assets/3f158693-a0cc-47e1-b20e-320773936dda

## Tilt and translation

Each clip compares framewise localization (left) with tracking (right). Corner error and processing time update on each frame.

**SSP**

https://github.com/user-attachments/assets/1961d33d-99ce-4cdb-9a84-8f62dc74829a

**UESD**

https://github.com/user-attachments/assets/2743fd33-70b4-474a-8e32-be8309a297a0

**TriM-SOD**

https://github.com/user-attachments/assets/4d51a15a-6d4d-415c-ab17-d3e82454e90f

[Original videos](media/videos)

## Figure 11 · Solar panel localization

[![Contour fitting versus JMCR on three datasets](media/figures/fig11.png)](media/figures/fig11.pdf)

## Quick start

Tested with Python 3.10. Both SSP checkpoints are in [weights](weights).

```bash
python -m pip install -r requirements.txt
python test.py --source path/to/images --output results
```

For a single image, pass its path to `--source`. The output includes masks, overlays and corner coordinates in original image pixels.
