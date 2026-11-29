"""Intersection over Union (IoU) for axis-aligned bounding boxes.

Boxes use the [x1, y1, x2, y2] format, with (x1, y1) the upper-left and
(x2, y2) the lower-right corner. Run this file directly to check the implementation.
"""

import numpy as np


def calculate_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Intersection over Union of two boxes in [x1, y1, x2, y2] format (x1 < x2, y1 < y2)."""
    box_a = np.asarray(box_a, dtype=float)
    box_b = np.asarray(box_b, dtype=float)

    # Corners of the intersection rectangle
    inter_x1 = max(box_a[0], box_b[0])
    inter_y1 = max(box_a[1], box_b[1])
    inter_x2 = min(box_a[2], box_b[2])
    inter_y2 = min(box_a[3], box_b[3])

    # Boxes that do not overlap give an empty intersection
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    return float(inter_area / union_area) if union_area > 0 else 0.0


if __name__ == "__main__":
    # Non-overlapping boxes -> IoU 0
    assert calculate_iou(np.array([0, 0, 100, 100]), np.array([101, 101, 200, 200])) == 0.0
    # Identical boxes -> IoU 1
    assert calculate_iou(np.array([0, 0, 100, 100]), np.array([0, 0, 100, 100])) == 1.0
    # Half overlap: intersection 50x100 = 5000, union 10000 + 10000 - 5000 = 15000 -> 1/3
    assert abs(calculate_iou(np.array([0, 0, 100, 100]), np.array([50, 0, 150, 100])) - 1 / 3) < 1e-9
    print("All IoU checks passed.")
