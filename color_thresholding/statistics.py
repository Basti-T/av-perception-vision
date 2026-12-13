"""Channel-wise statistics and pixel value histograms for a set of RGB images."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable
from pathlib import Path

import matplotlib

if not os.environ.get("DISPLAY"):  # headless machines
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from masking import IMAGE_SUFFIXES, load_rgb  # noqa: E402

CHANNEL_NAMES = ("Red", "Green", "Blue")
CHANNEL_COLORS = ("tab:red", "tab:green", "tab:blue")


def calculate_mean_std(images: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return the channel-wise mean and standard deviation over all pixels of all images.

    Both outputs have shape (1, 3). Sums are accumulated image by image in float64,
    so the full stack of images never has to fit in memory at once.
    """
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for image in images:
        pixels = image.reshape(-1, 3).astype(np.float64)
        total += pixels.sum(axis=0)
        total_sq += (pixels ** 2).sum(axis=0)
        count += pixels.shape[0]
    if count == 0:
        raise ValueError("no pixels: the list of images is empty")
    mean = total / count
    variance = np.maximum(total_sq / count - mean ** 2, 0.0)  # clip tiny negative rounding
    return mean.reshape(1, 3), np.sqrt(variance).reshape(1, 3)


def channel_histogram(images: Iterable[np.ndarray], save_path: Path | None = None) -> None:
    """Plot the pixel value distribution of each channel, colored red, green and blue.

    Counts are taken over all pixels of all images. If `save_path` is given, the
    figure is written to that file instead of opened.
    """
    counts = np.zeros((3, 256), dtype=np.int64)
    for image in images:
        for channel in range(3):
            counts[channel] += np.bincount(image[..., channel].ravel(), minlength=256)

    values = np.arange(256)
    fig, ax = plt.subplots(figsize=(10, 4))
    for channel in range(3):
        ax.plot(values, counts[channel], color=CHANNEL_COLORS[channel],
                label=CHANNEL_NAMES[channel], linewidth=1.2)
    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel value (0-255)")
    ax.set_ylabel("Number of pixels")
    ax.set_title("Pixel value distribution per channel")
    ax.legend()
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
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="write the histogram here instead of opening a window")
    args = parser.parse_args()

    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"no images found in {args.image_dir}")
    mean, std = calculate_mean_std(load_rgb(p) for p in paths)
    print(f"images: {len(paths)}")
    for name, m, s in zip(CHANNEL_NAMES, mean[0], std[0]):
        print(f"{name:>5}: mean {m:7.2f}  std {s:6.2f}")

    save_path = None
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        save_path = args.save_dir / "channel_histogram.png"
    channel_histogram((load_rgb(p) for p in paths), save_path)


if __name__ == "__main__":
    main()
