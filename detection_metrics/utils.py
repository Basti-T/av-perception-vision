"""Helpers for loading the ground truth and prediction JSON files from data/."""

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"


def load_observations(path: Path) -> dict:
    """Load a JSON list of {filename, boxes, classes} into a dict keyed by filename."""
    with open(path) as f:
        observations = json.load(f)
    return {
        obs["filename"]: {
            "boxes": np.array(obs["boxes"], dtype=float).reshape(-1, 4),
            "classes": np.array(obs["classes"], dtype=int),
        }
        for obs in observations
    }


def get_data(ground_truth_file: str = "synthetic_test.json", predictions_file: str = "synthetic_predictions.json"):
    """Return (ground_truth, predictions) as dicts keyed by filename. Files are read from data/."""
    ground_truth = load_observations(DATA_DIR / ground_truth_file)
    predictions = load_observations(DATA_DIR / predictions_file)
    return ground_truth, predictions
