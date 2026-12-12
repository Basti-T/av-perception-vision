"""Match predictions to ground truth boxes, for coloring the visualization.

A prediction is a true positive (TP) if it has the same class as a ground
truth box and an IoU of at least 0.5 with it. Otherwise it is a false
positive (FP). A ground truth box with no matching prediction is a missed
object (FN).

Boxes use the [y1, x1, y2, x2] format.

Run this file to check the logic on small examples:

    python matching.py
"""

import numpy as np

IOU_THRESHOLD = 0.5


def iou(box_a, box_b):
    """Intersection over union of two [y1, x1, y2, x2] boxes."""
    y1 = max(box_a[0], box_b[0])
    x1 = max(box_a[1], box_b[1])
    y2 = min(box_a[2], box_b[2])
    x2 = min(box_a[3], box_b[3])
    intersection = max(0.0, y2 - y1) * max(0.0, x2 - x1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(gt_boxes, gt_classes, pred_boxes, pred_classes, scores):
    """Greedy matching, highest score first.

    Each prediction is matched to the unmatched ground truth box of the same
    class with the highest IoU, if that IoU is at least IOU_THRESHOLD.

    Returns:
        pred_is_tp: bool array, one per prediction.
        gt_is_matched: bool array, one per ground truth box.
    """
    pred_is_tp = np.zeros(len(pred_boxes), dtype=bool)
    gt_is_matched = np.zeros(len(gt_boxes), dtype=bool)

    for p in np.argsort(-np.asarray(scores, dtype=float)):
        best_gt, best_iou = None, IOU_THRESHOLD
        for g in range(len(gt_boxes)):
            if gt_is_matched[g] or gt_classes[g] != pred_classes[p]:
                continue
            value = iou(pred_boxes[p], gt_boxes[g])
            if value >= best_iou:
                best_gt, best_iou = g, value
        if best_gt is not None:
            pred_is_tp[p] = True
            gt_is_matched[best_gt] = True

    return pred_is_tp, gt_is_matched


if __name__ == "__main__":
    # IoU: identical boxes, no overlap, and half overlap (1/3 for 100x100 shifted by 50 px).
    assert abs(iou([0, 0, 100, 100], [0, 0, 100, 100]) - 1.0) < 1e-9
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 100, 100], [0, 50, 100, 150]) - 1 / 3) < 1e-9

    gt_boxes = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)
    gt_classes = np.array([1, 2])
    pred_boxes = np.array([
        [0, 5, 100, 105],     # matches GT 0, class 1, high IoU -> TP
        [200, 200, 300, 300], # matches GT 1 but wrong class -> FP
        [400, 400, 450, 450], # no GT here -> FP
    ], dtype=float)
    pred_classes = np.array([1, 1, 2])
    scores = np.array([0.9, 0.8, 0.7])

    pred_is_tp, gt_is_matched = match_predictions(gt_boxes, gt_classes, pred_boxes, pred_classes, scores)
    assert pred_is_tp.tolist() == [True, False, False], pred_is_tp
    assert gt_is_matched.tolist() == [True, False], gt_is_matched

    # A second prediction on an already matched object is a false positive.
    pred_is_tp, _ = match_predictions(
        gt_boxes[:1], gt_classes[:1],
        np.array([[0, 0, 100, 100], [0, 0, 100, 100]], dtype=float),
        np.array([1, 1]),
        np.array([0.9, 0.5]),
    )
    assert pred_is_tp.tolist() == [True, False], pred_is_tp

    print("matching.py: all checks passed")
