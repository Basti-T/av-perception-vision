"""Draw the augmentation examples used in the README.

Run from this folder:  python make_figures.py
Writes PNG files to figures/. Uses the hand-placed boxes in ../annotations/.
"""

import os
from pathlib import Path

import matplotlib

if not os.environ.get("DISPLAY"):  # headless machines
    matplotlib.use("Agg")

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from augmentations import hflip, random_crop, resize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMAGE = ROOT / "sample_images" / "day_overcast_urban_crosswalk_bike_lane.jpeg"
ANNOTATIONS = ROOT / "annotations" / "ground_truth.json"
OUT_DIR = Path(__file__).parent / "figures"
CLASS_NAMES = {1: "Vehicle", 2: "Pedestrian", 3: "Sign", 4: "Cyclist"}
COLORS = {1: "tab:blue", 2: "tab:orange", 3: "tab:purple", 4: "tab:green"}
CROP_SIZE = (500, 620)  # (height, width) of the random crop
MIN_AREA = 2000  # pixels a box needs inside the crop to be kept
SEED = 3


def load_entry() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (image, boxes, classes) for the crosswalk image from the shared annotation file."""
    import json

    entry = next(e for e in json.loads(ANNOTATIONS.read_text()) if e["filename"] == IMAGE.name)
    image = np.array(Image.open(IMAGE).convert("RGB"))
    return image, np.array(entry["boxes"], dtype=float), np.array(entry["classes"])


def draw(ax, image, boxes, classes, title, dropped=None):
    ax.imshow(image)
    for box, cls in zip(boxes, classes):
        y1, x1, y2, x2 = box
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor=COLORS[int(cls)], linewidth=2.2))
        ax.text(x1, y1 - 5, CLASS_NAMES[int(cls)], color=COLORS[int(cls)], fontsize=8, weight="bold",
                bbox={"facecolor": "white", "alpha": 0.7, "pad": 1, "edgecolor": "none"})
    for box in dropped or []:
        y1, x1, y2, x2 = box
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor="tab:red", linewidth=1.5, linestyle="--"))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    image, boxes, classes = load_entry()
    h, w = image.shape[:2]

    flipped, flipped_boxes = hflip(image, boxes)
    resized, resized_boxes = resize(image, boxes, (h // 2, w // 2))

    # Random crop: keep the boxes that still have enough area; show the dropped ones as dashed red.
    rng = np.random.default_rng(SEED)
    cropped, kept_boxes, kept_classes = random_crop(image, boxes, classes, CROP_SIZE, MIN_AREA, rng)
    all_cropped = random_crop(image, boxes, classes, CROP_SIZE, 0, np.random.default_rng(SEED))
    dropped = [b for b in all_cropped[1] if not any(np.allclose(b, k) for k in kept_boxes)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    draw(axes[0], image, boxes, classes, "Original: Pedestrian on the left, cars in the middle")
    draw(axes[1], flipped, flipped_boxes, classes, "Horizontal flip: the same objects, mirrored")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hflip_example.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    draw(axes[0], image, boxes, classes, f"Original: {w} x {h} pixels")
    draw(axes[1], resized, resized_boxes, classes, f"Resized to half: {w // 2} x {h // 2} pixels")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "resize_example.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    draw(ax, cropped, kept_boxes, kept_classes, "Random crop: kept boxes (solid), dropped boxes (dashed red)",
         dropped=dropped)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "crop_example.png", dpi=120)
    plt.close(fig)
    print("wrote", OUT_DIR)


if __name__ == "__main__":
    main()
