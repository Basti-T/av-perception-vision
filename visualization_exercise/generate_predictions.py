"""Create synthetic predictions by perturbing the ground truth.

The predictions are not from a real detector. They are made so that the
visualization has correct, wrong and missing cases to show:

- some ground truth boxes are kept, with small random shifts of their edges,
- a few boxes are kept with a wrong class,
- some ground truth boxes are dropped (missed objects),
- a few random boxes are added as false alarms, with low scores.

Output: data/predictions.json, with the format {filename, boxes, classes, scores}.
The random seed is fixed, so the output is the same on every run.

Usage:

    python generate_predictions.py
"""

import json

import numpy as np
from PIL import Image

from utils import DATA_DIR, SAMPLE_DIR, get_data

SEED = 0
CLASS_IDS = [1, 2, 3, 4]  # Vehicle, Pedestrian, Sign, Cyclist
KEEP_PROBABILITY = 0.8  # chance that a ground truth box is detected
WRONG_CLASS_PROBABILITY = 0.1  # chance that a detected box gets another class
JITTER_PIXELS = 8  # maximum shift of each box edge
FALSE_ALARMS_PER_IMAGE = (0, 3)  # random range, inclusive


def perturb_box(box, rng, height, width):
    """Shift each edge by a random amount, keeping the box inside the image."""
    y1, x1, y2, x2 = box + rng.integers(-JITTER_PIXELS, JITTER_PIXELS + 1, size=4)
    y1, y2 = np.clip([y1, y2], 0, height)
    x1, x2 = np.clip([x1, x2], 0, width)
    if y2 - y1 < 2 or x2 - x1 < 2:
        return None
    return [int(y1), int(x1), int(y2), int(x2)]


def random_box(rng, height, width):
    """A random box with a size between 30 and 150 pixels."""
    h = rng.integers(30, 151)
    w = rng.integers(30, 151)
    y1 = rng.integers(0, max(1, height - h))
    x1 = rng.integers(0, max(1, width - w))
    return [int(y1), int(x1), int(min(height, y1 + h)), int(min(width, x1 + w))]


def main():
    rng = np.random.default_rng(SEED)
    ground_truth = get_data()
    predictions = []

    for filename in sorted(ground_truth):
        entry = ground_truth[filename]
        width, height = Image.open(SAMPLE_DIR / filename).size
        boxes, classes, scores = [], [], []

        for box, cls in zip(entry["boxes"], entry["classes"]):
            if rng.random() > KEEP_PROBABILITY:
                continue  # missed object
            new_box = perturb_box(box, rng, height, width)
            if new_box is None:
                continue
            new_cls = int(cls)
            if rng.random() < WRONG_CLASS_PROBABILITY:
                new_cls = int(rng.choice([c for c in CLASS_IDS if c != cls]))
            boxes.append(new_box)
            classes.append(new_cls)
            scores.append(round(float(rng.uniform(0.6, 0.99)), 2))

        for _ in range(rng.integers(FALSE_ALARMS_PER_IMAGE[0], FALSE_ALARMS_PER_IMAGE[1] + 1)):
            boxes.append(random_box(rng, height, width))
            classes.append(int(rng.choice(CLASS_IDS)))
            scores.append(round(float(rng.uniform(0.3, 0.7)), 2))

        predictions.append({"filename": filename, "boxes": boxes, "classes": classes, "scores": scores})
        print(f"{filename}: {len(boxes)} predictions")

    DATA_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR / "predictions.json", "w") as f:
        json.dump(predictions, f, indent=2)
    print(f"Wrote {DATA_DIR / 'predictions.json'}")


if __name__ == "__main__":
    main()
