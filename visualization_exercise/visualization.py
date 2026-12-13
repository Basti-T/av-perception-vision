"""Visualize ground truth and predictions on several images in one figure.

Each image gets two panels:

- Left: ground truth boxes, colored by class, with the class name.
- Right: predictions with score >= SCORE_THRESHOLD, colored by result:
  true positive (TP), false positive (FP), and missed ground truth (dashed).

Run it with:

    python visualization.py

The figure is saved to visualization.png and also shown with plt.show().
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.image import imread

from matching import match_predictions
from utils import DATA_DIR, get_data, get_predictions

# Class ids as used by the dataset's label_pb2.Label.Type.
CLASS_NAMES = {1: "Vehicle", 2: "Pedestrian", 3: "Sign", 4: "Cyclist"}
# Short names for the text next to each box.
CLASS_ABBREVIATIONS = {1: "Veh", 2: "Ped", 3: "Sign", 4: "Cyc"}
CLASS_COLORS = {
    1: "#e6194b",  # red
    2: "#3cb44b",  # green
    3: "#ffe119",  # yellow
    4: "#4363d8",  # blue
}
FALLBACK_COLOR = "#ffffff"

# Colors for the prediction panel. They differ from the class colors on purpose.
TP_COLOR = "#42d4f4"  # cyan: correct prediction
FP_COLOR = "#f032e6"  # magenta: false alarm
MISSED_COLOR = "#f58231"  # orange, dashed: ground truth without a prediction

SCORE_THRESHOLD = 0.5

OUTPUT_FILE = Path(__file__).parent / "visualization.png"


def draw_box(ax, box, color, label, linestyle="-"):
    """Draw one [y1, x1, y2, x2] box with a text label above its top-left corner."""
    y1, x1, y2, x2 = box
    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
    )
    ax.add_patch(rect)
    ax.text(
        x1,
        y1,
        label,
        color="black",
        fontsize=7,
        va="bottom",
        bbox={"facecolor": color, "edgecolor": "none", "pad": 1.2},
    )


def draw_ground_truth(ax, entry):
    """Left panel: all ground truth boxes, colored by class."""
    for box, cls in zip(entry["boxes"], entry["classes"]):
        cls = int(cls)
        draw_box(
            ax,
            box,
            CLASS_COLORS.get(cls, FALLBACK_COLOR),
            CLASS_ABBREVIATIONS.get(cls, str(cls)),
        )


def draw_predictions(ax, gt, pred):
    """Right panel: predictions above the threshold, and missed ground truth.

    Matching uses only the predictions that are shown, so the panel is
    consistent with itself.

    Returns the counts (TP, FP, missed).
    """
    keep = pred["scores"] >= SCORE_THRESHOLD
    boxes = pred["boxes"][keep]
    classes = pred["classes"][keep]
    scores = pred["scores"][keep]

    pred_is_tp, gt_is_matched = match_predictions(
        gt["boxes"], gt["classes"], boxes, classes, scores
    )

    for box, cls, score, is_tp in zip(boxes, classes, scores, pred_is_tp):
        abbreviation = CLASS_ABBREVIATIONS.get(int(cls), str(cls))
        draw_box(
            ax,
            box,
            TP_COLOR if is_tp else FP_COLOR,
            f"{abbreviation} {score:.2f}",
        )

    for box, cls, matched in zip(gt["boxes"], gt["classes"], gt_is_matched):
        if matched:
            continue
        abbreviation = CLASS_ABBREVIATIONS.get(int(cls), str(cls))
        draw_box(ax, box, MISSED_COLOR, f"missed {abbreviation}", linestyle="--")

    tp = int(pred_is_tp.sum())
    fp = int((~pred_is_tp).sum())
    missed = int((~gt_is_matched).sum())
    return tp, fp, missed


def visualize(ground_truth, predictions):
    """One row per image: ground truth on the left, predictions on the right."""
    filenames = sorted(ground_truth)
    fig, axes = plt.subplots(len(filenames), 2, figsize=(14, len(filenames) * 5.0))
    axes = np.atleast_2d(axes)

    for row, filename in enumerate(filenames):
        image = imread(DATA_DIR / "images" / filename)
        gt = ground_truth[filename]
        pred = predictions[filename]

        left, right = axes[row]
        left.imshow(image)
        draw_ground_truth(left, gt)
        left.set_title(f"{filename}\nGround truth: {len(gt['boxes'])} boxes", fontsize=10)
        left.axis("off")

        right.imshow(image)
        tp, fp, missed = draw_predictions(right, gt, pred)
        right.set_title(
            f"{filename}\nPredictions (score >= {SCORE_THRESHOLD}): "
            f"{tp} TP, {fp} FP, {missed} missed",
            fontsize=10,
        )
        right.axis("off")

    class_handles = [
        patches.Patch(color=CLASS_COLORS[cid], label=CLASS_NAMES[cid])
        for cid in sorted(CLASS_NAMES)
    ]
    result_handles = [
        patches.Patch(color=TP_COLOR, label="Prediction: TP"),
        patches.Patch(color=FP_COLOR, label="Prediction: FP"),
        patches.Patch(color=MISSED_COLOR, label="Ground truth: missed"),
    ]
    fig.legend(
        handles=class_handles,
        title="Left panel: class",
        loc="lower left",
        ncol=len(class_handles),
        fontsize=10,
        title_fontsize=10,
        frameon=False,
    )
    fig.legend(
        handles=result_handles,
        title="Right panel: result",
        loc="lower right",
        ncol=len(result_handles),
        fontsize=10,
        title_fontsize=10,
        frameon=False,
    )

    fig.suptitle("Ground truth vs. predictions (synthetic predictions)", fontsize=14)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(OUTPUT_FILE, dpi=100)
    print(f"Saved {OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    visualize(get_data(), get_predictions())
