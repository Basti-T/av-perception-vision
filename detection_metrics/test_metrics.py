"""Tests with a small hand-made dataset (data/synthetic_*.json).

All expected values were calculated by hand, not taken from any external dataset.
Run with: python -m unittest test_metrics
"""

import unittest
from pathlib import Path

import numpy as np

from iou import calculate_iou
from precision_recall import precision_recall
from utils import load_observations

DATA_DIR = Path(__file__).parent / "data"


class TestIoU(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertEqual(calculate_iou(np.array([0, 0, 100, 100]), np.array([0, 0, 100, 100])), 1.0)

    def test_disjoint_boxes(self):
        self.assertEqual(calculate_iou(np.array([0, 0, 10, 10]), np.array([50, 50, 60, 60])), 0.0)

    def test_touching_edges_have_no_overlap(self):
        # Share the edge x = 10, so the intersection has zero width
        self.assertEqual(calculate_iou(np.array([0, 0, 10, 10]), np.array([10, 0, 20, 10])), 0.0)

    def test_half_overlap(self):
        # Intersection 50 x 100 = 5000, union 10000 + 10000 - 5000 = 15000
        self.assertAlmostEqual(calculate_iou(np.array([0, 0, 100, 100]), np.array([50, 0, 150, 100])), 1 / 3)

    def test_box_inside_another(self):
        # Intersection 50 x 50 = 2500, union 10000 (the big box)
        self.assertAlmostEqual(calculate_iou(np.array([0, 0, 100, 100]), np.array([25, 25, 75, 75])), 0.25)


class TestPrecisionRecallSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt = load_observations(DATA_DIR / "synthetic_test.json")
        cls.pred = load_observations(DATA_DIR / "synthetic_predictions.json")

    def evaluate(self, filename):
        g, p = self.gt[filename], self.pred[filename]
        ious = np.array([[calculate_iou(gb, pb) for pb in p["boxes"]] for gb in g["boxes"]]).reshape(
            len(g["boxes"]), len(p["boxes"])
        )
        return precision_recall(ious, p["classes"], g["classes"])

    def test_mixed_image(self):
        # Ground truth: 3 boxes. Predictions: 4 boxes.
        # Box 1 matches (IoU 1.0, class 1). Box 2 matches (IoU 0.82, class 2).
        # Box 3 is class 1 but the prediction is class 2 -> no match (FN).
        # Prediction 3 is in an empty area -> FP. Prediction 2 has the wrong class -> FP.
        # TP = 2, FP = 2, FN = 1 -> precision 0.5, recall 2/3
        precision, recall = self.evaluate("synthetic_001.png")
        self.assertAlmostEqual(precision, 0.5)
        self.assertAlmostEqual(recall, 2 / 3)

    def test_no_ground_truth_and_one_prediction(self):
        # Nothing to find, so the single prediction is a FP. Recall is 0 by convention.
        precision, recall = self.evaluate("synthetic_002.png")
        self.assertEqual(precision, 0.0)
        self.assertEqual(recall, 0.0)

    def test_ground_truth_but_no_predictions(self):
        # One object is missed entirely -> precision 0 (guarded), recall 0
        precision, recall = self.evaluate("synthetic_003.png")
        self.assertEqual(precision, 0.0)
        self.assertEqual(recall, 0.0)


if __name__ == "__main__":
    unittest.main()
