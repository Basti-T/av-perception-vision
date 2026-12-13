"""Color thresholding in the RGB color model: binary masks and masked images."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

if not os.environ.get("DISPLAY"):  # headless machines (e.g. Codespaces without a desktop)
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as an RGB uint8 array of shape (H, W, 3)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def create_mask(image: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Return a binary mask of shape (H, W).

    A pixel gets 1 only when all three channels are strictly higher than the
    threshold `color`, and 0 otherwise. This matches the threshold example in the README, where
    the threshold (128, 128, 128) keeps bright pixels.

    Equal values count as "not higher", so a pixel exactly at the threshold gets 0.
    """
    above = image > np.asarray(color, dtype=np.int64)  # broadcast over H and W
    return np.all(above, axis=-1).astype(np.uint8)


def mask_and_display(
    image: np.ndarray, mask: np.ndarray, save_path: Path | None = None
) -> None:
    """Show the original image, the binary mask and the masked image side by side.

    If `save_path` is given, the figure is written to that file instead of opened.
    """
    masked = image * mask[..., None]  # zero out pixels where the mask is 0
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [
        (image, None, "Original RGB"),
        (mask, "gray", "Binary mask"),
        (masked, None, "Masked RGB"),
    ]
    for ax, (data, cmap, title) in zip(axes, panels):
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1 if cmap else None)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=120)
    else:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True,
                        help="folder with RGB images (kept out of git)")
    parser.add_argument("--threshold", type=int, nargs=3, default=(128, 128, 128),
                        metavar=("R", "G", "B"), help="per-channel threshold")
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="write figures here instead of opening windows")
    args = parser.parse_args()

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for path in paths:
        image = load_rgb(path)
        mask = create_mask(image, tuple(args.threshold))
        save_path = None if args.save_dir is None else args.save_dir / f"{path.stem}_mask.png"
        mask_and_display(image, mask, save_path)
        print(f"{path.name}: {int(mask.sum())} of {mask.size} pixels above threshold")


if __name__ == "__main__":
    main()
