"""Load the ground truth and the predictions from data/."""

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"


def get_data(ground_truth_file: str = "ground_truth.json"):
    """Return the ground truth as a dict keyed by filename.

    Each value has "boxes" (float array, shape (n, 4), [y1, x1, y2, x2]) and
    "classes" (int array, shape (n,)).
    """
    with open(DATA_DIR / ground_truth_file) as f:
        observations = json.load(f)
    return {
        obs["filename"]: {
            "boxes": np.array(obs["boxes"], dtype=float).reshape(-1, 4),
            "classes": np.array(obs["classes"], dtype=int),
        }
        for obs in observations
    }


def get_predictions(predictions_file: str = "predictions.json"):
    """Return the predictions as a dict keyed by filename.

    Like get_data(), plus "scores" (float array, shape (n,)).
    """
    with open(DATA_DIR / predictions_file) as f:
        observations = json.load(f)
    return {
        obs["filename"]: {
            "boxes": np.array(obs["boxes"], dtype=float).reshape(-1, 4),
            "classes": np.array(obs["classes"], dtype=int),
            "scores": np.array(obs["scores"], dtype=float),
        }
        for obs in observations
    }
