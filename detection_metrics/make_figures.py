"""Draw the figures used in the README: an IoU example and the synthetic test results.

Run from this folder:  python make_figures.py
Writes PNG files to figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import numpy as np  # noqa: E402

from iou import calculate_iou  # noqa: E402
from utils import get_data  # noqa: E402

OUT_DIR = Path(__file__).parent / "figures"
IOU_THRESHOLD = 0.5


def draw_box(ax, box, color, label, linestyle="-", label_below=False):
    x1, y1, x2, y2 = box
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=color, linewidth=2.5, linestyle=linestyle))
    if label_below:  # ground truth labels go under the box, predictions above it
        ax.text(x1, y2 + 10, label, color=color, fontsize=9, weight="bold", va="top")
    else:
        ax.text(x1, y1 - 8, label, color=color, fontsize=9, weight="bold")


def match_status(gt: dict, pred: dict) -> tuple[list[str], list[float], list[bool]]:
    """Return (status per prediction, IoU of each prediction's best match, matched flag per ground truth).

    Mirrors the rule in precision_recall.py: each ground truth box takes the
    unmatched prediction with the same class and the highest IoU, if IoU >= 0.5.
    """
    status = ["FP"] * len(pred["boxes"])
    best_iou = [0.0] * len(pred["boxes"])
    gt_matched = [False] * len(gt["boxes"])
    for i, (g_box, g_cls) in enumerate(zip(gt["boxes"], gt["classes"])):
        candidates = [
            (calculate_iou(g_box, p_box), j)
            for j, (p_box, p_cls) in enumerate(zip(pred["boxes"], pred["classes"]))
            if p_cls == g_cls and status[j] == "FP"
        ]
        if not candidates:
            continue
        iou_value, j = max(candidates)
        if iou_value >= IOU_THRESHOLD:
            status[j] = "TP"
            best_iou[j] = iou_value
            gt_matched[i] = True
    return status, best_iou, gt_matched


def iou_example(path: Path) -> None:
    """Two 100x100 boxes shifted by 50 pixels: intersection 5,000, union 15,000, IoU 0.33."""
    a = [0, 0, 100, 100]
    b = [50, 0, 150, 100]
    fig, ax = plt.subplots(figsize=(6, 4))
    draw_box(ax, a, "tab:green", "box A")
    draw_box(ax, b, "tab:orange", "box B")
    ax.add_patch(patches.Rectangle((50, 0), 50, 100, color="tab:purple", alpha=0.25))
    ax.text(75, 50, "overlap\n5,000 px²", ha="center", va="center", fontsize=9)
    ax.set_xlim(-20, 170)
    ax.set_ylim(120, -20)
    ax.set_aspect("equal")
    ax.set_title("IoU = overlap / union = 5,000 / 15,000 ≈ 0.33")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def test_results(path: Path) -> None:
    """One panel per test image: ground truth (dashed green), predictions (solid, TP blue or FP red)."""
    gt_all, pred_all = get_data()
    names = list(gt_all.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(15, 5.5))
    for ax, name in zip(axes, names):
        gt, pred = gt_all[name], pred_all[name]
        status, best_iou, gt_matched = match_status(gt, pred)
        for box, cls, matched in zip(gt["boxes"], gt["classes"], gt_matched):
            label = f"GT class {cls}" + ("" if matched else " (missed)")
            draw_box(ax, box, "tab:green", label, linestyle="--", label_below=True)
        for box, cls, st, value in zip(pred["boxes"], pred["classes"], status, best_iou):
            color = "tab:blue" if st == "TP" else "tab:red"
            label = f"{st} class {cls}" + (f" IoU {value:.2f}" if st == "TP" else "")
            draw_box(ax, box, color, label)
        ax.set_xlim(-20, 760)
        ax.set_ylim(760, -20)
        ax.set_aspect("equal")
        tp = status.count("TP")
        ax.set_title(f"{name}\nTP {tp}, FP {len(status) - tp}, GT {len(gt['boxes'])}")
    fig.suptitle("Blue: true positive. Red: false positive. Dashed green: ground truth (the answer).",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    iou_example(OUT_DIR / "iou_example.png")
    test_results(OUT_DIR / "test_results.png")
    print("wrote", OUT_DIR / "iou_example.png", "and", OUT_DIR / "test_results.png")


if __name__ == "__main__":
    main()
