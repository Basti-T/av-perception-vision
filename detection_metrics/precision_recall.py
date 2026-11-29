"""Precision and recall for object detection predictions.

A prediction is a true positive if it matches a ground truth box of the same
class with IoU >= 0.5. Each ground truth box can be matched only once. Run this
file directly to check the implementation.
"""

import numpy as np

IOU_THRESHOLD = 0.5


def precision_recall(ious: np.ndarray, pred_classes: np.ndarray, gt_classes: np.ndarray):
    """
    Precision and recall for one set of predictions.

    ious[x, y] = IoU between ground truth x (N of them) and prediction y (M of them).
    A prediction is a true positive if it matches a not-yet-matched ground truth of the
    same class with IoU >= IOU_THRESHOLD. Each ground truth can be matched at most once.
    """
    ious = np.asarray(ious, dtype=float)
    pred_classes = np.asarray(pred_classes)
    gt_classes = np.asarray(gt_classes)

    num_gt, num_pred = ious.shape
    matched_preds = np.zeros(num_pred, dtype=bool)
    true_positives = 0

    for gt_idx in range(num_gt):
        # Candidate predictions: unmatched, same class, IoU above threshold
        candidates = [
            p for p in range(num_pred)
            if not matched_preds[p]
            and pred_classes[p] == gt_classes[gt_idx]
            and ious[gt_idx, p] >= IOU_THRESHOLD
        ]
        if candidates:
            best = max(candidates, key=lambda p: ious[gt_idx, p])
            matched_preds[best] = True
            true_positives += 1

    false_positives = num_pred - true_positives
    false_negatives = num_gt - true_positives

    precision = true_positives / (true_positives + false_positives) if num_pred > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if num_gt > 0 else 0.0
    return precision, recall


if __name__ == "__main__":
    # Worked example: one TP (class 1), one FP, one FN -> precision 0.5, recall 0.5
    precision, recall = precision_recall(
        np.array([[0.5, 0.1], [0.8, 0.1]]),
        np.array([1, 2]),
        np.array([1, 0]),
    )
    assert abs(precision - 0.5) < 1e-9 and abs(recall - 0.5) < 1e-9

    # Perfect predictions
    precision, recall = precision_recall(np.array([[0.9, 0.0], [0.0, 0.7]]), np.array([3, 4]), np.array([3, 4]))
    assert precision == 1.0 and recall == 1.0

    # No predictions -> precision 0 (guarded), recall 0
    precision, recall = precision_recall(np.zeros((2, 0)), np.array([]), np.array([1, 2]))
    assert precision == 0.0 and recall == 0.0

    print("All precision/recall checks passed.")
