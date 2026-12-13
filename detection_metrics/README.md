# Detection Metrics

## In short

- **What it does:** measures how well a detector's boxes match the real objects, using IoU, precision and recall.
- **Why it matters for self-driving cars:** "it found the pedestrian" is not a number. These measures turn a detector's output into numbers that can be compared between models and tracked over time, which is how a team decides whether a model is safe enough to release.
- **Status: foundation knowledge, still the standard today.** These measures are used in current detection benchmarks and in production evaluation. The method is decades old, but nothing newer has replaced it.

A small project on evaluating object detection. It covers:

1. computing the **Intersection over Union (IoU)** between two bounding boxes,
2. computing **precision** and **recall** for a set of predicted boxes against the ground truth.

All data in this project is hand-made (see [Data](#data)).

## Why we do this

A detector outputs boxes and class labels. "It found the traffic sign" is not a number we can compare across models or track over time. IoU and precision/recall turn the output into numbers:

- IoU measures how well each predicted box matches a real object.
- Precision and recall measure how many predictions were correct and how many real objects were found.

## Background

### Intersection over Union (IoU)

IoU measures the overlap of two boxes as a value between 0 and 1:

```
IoU = area of intersection / area of union
```

- The **intersection** is the region where both boxes overlap.
- The **union** is the area covered by both boxes together, with the overlap counted once.

Example: two 100×100 boxes shifted by 50 pixels horizontally.

- Intersection: 50 × 100 = 5,000
- Union: 10,000 + 10,000 − 5,000 = 15,000
- IoU = 5,000 / 15,000 ≈ **0.33**

![Two boxes shifted by 50 pixels, with the overlap shaded](figures/iou_example.png)

Reading the values:

- **1.0**: identical boxes.
- **0.0**: no overlap.
- **≥ 0.5**: the threshold used here for counting a detection as correct.

Dividing by the union, not by one of the boxes, means a small box inside a large one does not get a high score automatically.

### Precision and recall

Each predicted box is classified as one of:

- **True positive (TP):** matches a real object (same class, IoU ≥ 0.5, and the object is not already matched).
- **False positive (FP):** does not match any real object.
- **False negative (FN):** a real object that no prediction matched.

Then:

```
Precision = TP / (TP + FP)    "Of all predictions, how many were correct?"
Recall    = TP / (TP + FN)    "Of all real objects, how many were found?"
```

Precision measures how trustworthy the predictions are. Recall measures how complete the detections are. There is a trade-off: a model that predicts only when very sure has high precision but may miss objects, while a model that predicts everything has high recall but many false alarms.

## Files

```
detection_metrics/
├── iou.py                         IoU between two boxes
├── precision_recall.py            precision and recall from an IoU matrix
├── utils.py                       loads the JSON files
├── test_metrics.py                unit tests
├── make_figures.py                draws the figures in figures/
├── figures/                       pictures used in this README
├── data/
│   ├── synthetic_test.json        hand-made ground truth
│   └── synthetic_predictions.json hand-made predictions
└── README.md
```

### `iou.py`

- `calculate_iou(box_a, box_b)` takes two boxes in `[x1, y1, x2, y2]` format, where `(x1, y1)` is the upper-left corner and `(x2, y2)` the lower-right corner.
- The intersection rectangle uses the larger of the two left and top edges and the smaller of the two right and bottom edges. If it has no width or height, the overlap is 0.
- Returns intersection / union, or 0 if the union is 0.
- Running the file checks three cases: no overlap (0), identical boxes (1), and a half overlap (1/3).

### `precision_recall.py`

- `precision_recall(ious, pred_classes, gt_classes)` takes:
  - `ious`: an N×M matrix where `ious[x, y]` is the IoU of ground truth box `x` and prediction `y`,
  - `pred_classes` and `gt_classes`: the class labels of the predictions and ground truth boxes.
- For each ground truth box, it looks for unmatched predictions with the same class and IoU ≥ 0.5, and matches the one with the highest IoU.
- TP is the number of matches. FP = M − TP and FN = N − TP.
- Returns precision and recall. If there are no predictions or no ground truth boxes, the corresponding value is 0.
- Running the file checks a worked example, a perfect match, and the case with no predictions.

### `utils.py`

- `get_data()` reads `data/synthetic_test.json` and `data/synthetic_predictions.json` by default. Other file names can be passed as arguments.
- Each file is a list of observations with `filename`, `boxes`, and `classes`. The function returns two dictionaries keyed by filename, with boxes as NumPy arrays of shape (n, 4) and classes as integer arrays.

### `test_metrics.py`

Unit tests for the IoU function and for precision and recall on the synthetic data. The expected values were calculated by hand. Comments in the file explain the less obvious cases.

- IoU: identical, disjoint, touching edges, half overlap, and a box inside another box.
- Precision and recall: a mixed image, an image with no ground truth, and an image with no predictions.

## Data

All data is hand-made for this project. It is not taken from any external dataset.

- `data/synthetic_test.json`: three images with hand-placed ground truth boxes and classes.
- `data/synthetic_predictions.json`: predictions for the same three images. Some are correct, some have the wrong class, some are in empty areas, and one image has no predictions.

## Requirements

- Python 3
- numpy: `pip install numpy`

## Usage

Run the built-in checks:

```bash
python iou.py
python precision_recall.py
```

Run the unit tests:

```bash
python -m unittest test_metrics
```

Evaluate the predictions against the ground truth:

```python
import numpy as np
from utils import get_data
from iou import calculate_iou
from precision_recall import precision_recall

gt, pred = get_data()
for filename, p in pred.items():
    g = gt[filename]
    ious = np.array([[calculate_iou(gb, pb) for pb in p["boxes"]] for gb in g["boxes"]]).reshape(
        len(g["boxes"]), len(p["boxes"])
    )
    precision, recall = precision_recall(ious, p["classes"], g["classes"])
    print(filename, precision, recall)
```

## Results

Computed from `data/synthetic_test.json` and `data/synthetic_predictions.json`:

| Image | Ground truth | Predictions | TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `synthetic_001.png` | 3 | 4 | 2 | 2 | 1 | 0.50 | 0.67 |
| `synthetic_002.png` | 0 | 1 | 0 | 1 | 0 | 0.00 | 0.00 |
| `synthetic_003.png` | 1 | 0 | 0 | 0 | 1 | 0.00 | 0.00 |
| **Total** | **4** | **5** | **2** | **3** | **2** | **0.40** | **0.50** |

What this shows:

- **Image 1** has one correct match for each of two objects. The third object is predicted with the wrong class, so it counts as a miss. Two predictions are wrong: one has the wrong class, and one is in an empty area.
- **Image 2** has no objects, so its single prediction is a false positive. Recall is 0 by convention.
- **Image 3** has one object and no predictions, so it is a miss. Precision is 0 by convention.

![Predictions for the three test images, matched and unmatched](figures/test_results.png)

The figure shows the same results. Blue boxes are true positives with their IoU, red boxes are false positives, and the dashed green boxes are the ground truth. "Missed" marks a real object that no prediction matched.

**Conclusion:** the metrics behave as expected, and each case is traceable to the boxes by hand. These numbers say nothing about the quality of a real detector. The dataset is too small and was designed to test edge cases, not to measure performance.

## Notes and limitations

- Matching is greedy and follows the order of the ground truth boxes. It does not find the globally best assignment. The predictions have no confidence scores, so there is no confidence order to use. In general, the result can depend on the order.
- Empty inputs return 0 instead of raising a division error.

## Operations & System Context

- **SAE level and feature:** these metrics are not a driving function. They are used at every SAE level to decide whether a detector is good enough to ship. A Level 3 or Level 4 system has to show its detection performance for a defined operating domain, and recall for pedestrians and cyclists is one of the numbers that decides it.
- **Operational design domain (ODD):** a metric is only meaningful for the conditions it was measured in. A single average across day, night, rain and snow can hide a weak case, such as night recall. Test sets should be split by ODD, and each split should report its own numbers.
- **Compute and hardware:** the metrics take microseconds per frame on a laptop. The real cost is labeling the ground truth and running the detector on large test sets. This runs offline, in the lab or on the depot's servers, and never in the vehicle.
- **SOTIF and failure modes:** the 0.5 IoU threshold and the greedy matching are choices that change the numbers. A wrong class counts as both a miss and a false alarm, so class confusion shows up twice. Small test sets give unreliable numbers, and wrong ground truth labels make a good detector look bad, or a bad one look good. Operations should ask for the test set size, the split by conditions and the label quality, not only the headline precision and recall.
