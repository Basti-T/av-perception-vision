"""Draw an example of the visualization on a street image with hand-placed boxes.

The ground truth boxes and the predictions are placed by hand on the image, so the
correct answer is known. This shows the same layout as visualization.py, without
any dataset data.

Run from this folder:
    python make_example_figure.py --image path/to/street.jpeg
Writes example_output.png next to this script.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT_PATH = Path(__file__).parent / "example_output.png"

CLASS_COLORS = {"Vehicle": "tab:blue", "Pedestrian": "tab:orange", "Sign": "tab:purple"}

# Ground truth: (x1, y1, x2, y2) in pixels and class name, placed by hand on the image.
GROUND_TRUTH = [
    ((236, 380, 340, 575), "Pedestrian"),
    ((1068, 385, 1152, 565), "Pedestrian"),
    ((430, 355, 505, 412), "Vehicle"),
    ((533, 348, 616, 422), "Vehicle"),
    ((653, 360, 752, 425), "Vehicle"),
    ((350, 322, 436, 405), "Vehicle"),
    ((950, 165, 1008, 192), "Sign"),
]

# Predictions: (box, predicted class, is it correct?). Synthetic, made from the ground truth by hand.
PREDICTIONS = [
    ((240, 378, 343, 572), "Pedestrian", True),
    ((432, 357, 503, 410), "Vehicle", True),
    ((535, 350, 614, 420), "Vehicle", True),
    ((352, 324, 434, 403), "Vehicle", True),
    ((651, 358, 750, 424), "Pedestrian", False),  # wrong class: a car predicted as a pedestrian
    ((795, 235, 845, 300), "Vehicle", False),  # empty area: no object there
    ((950, 166, 1006, 190), "Sign", True),
]


def draw_box(ax, box, color, label, linestyle="-"):
    x1, y1, x2, y2 = box
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=color, linewidth=2.2, linestyle=linestyle))
    ax.text(x1, y1 - 6, label, color=color, fontsize=8, weight="bold",
            bbox={"facecolor": "white", "alpha": 0.7, "pad": 1, "edgecolor": "none"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="a street image")
    args = parser.parse_args()

    image = np.array(Image.open(args.image).convert("RGB"))
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(image)
    for box, cls in GROUND_TRUTH:
        draw_box(ax, box, CLASS_COLORS[cls], f"{cls} (ground truth)")
    for box, cls, correct in PREDICTIONS:
        if correct:
            draw_box(ax, box, "tab:green", f"prediction {cls}: correct", linestyle="--")
        else:
            draw_box(ax, box, "tab:red", f"prediction {cls}: wrong", linestyle="--")
    ax.set_title("Solid: ground truth (colour by class). Dashed: predictions, green = correct, red = wrong")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=110)
    plt.close(fig)
    print("wrote", OUT_PATH)


if __name__ == "__main__":
    main()
