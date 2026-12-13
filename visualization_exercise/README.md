# Visualization Exercise: Ground Truth and Predictions

## In short

- **What it does:** draws the labeled objects (the answers) and the predictions on camera pictures, so you can see where a detector agrees and where it is wrong.
- **Why it matters for self-driving cars:** before anyone trusts a detector's numbers, an engineer looks at the pictures. This is how errors such as a missed cyclist or a box on the wrong object are found and explained.
- **Status: foundation knowledge.** Drawing labels on images is a basic step in every computer vision project. Fleet teams do the same kind of review with recorded drives.

Draw color-coded ground truth bounding boxes on several images in a single figure, with the class name next to each box. As the optional extension, show the predictions next to the ground truth and mark each prediction as correct or wrong.

The images and labels come from the Waymo Open Dataset sample files in the `tutorial/` folder of the [waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset) repository. The data consists of the front camera images of 6 frames, with 2D boxes from `projected_lidar_labels`.

The predictions are **synthetic**. They are made from the ground truth by controlled changes (see Step 3), not by a real detector. This makes the correct answer known, so the figure can be checked.

Reproducing this takes about 5 minutes, needs no Waymo account, and needs no GPU.

**The pictures are not in the repository.** The Waymo images, the generated `data/` folder and `visualization.png` are not committed. Each person has to create them locally by following Step 2 (download the sample files) and Step 3 (build the data), then Step 5 (make the figure). Do not copy the images from someone else's machine.

## Contents

```
visualization_exercise/
├── prepare_data.py           builds data/ground_truth.json and data/images/ from the raw Waymo files
├── generate_predictions.py   builds data/predictions.json from the ground truth (synthetic)
├── matching.py               IoU and matching of predictions to ground truth
├── visualization.py          draws the two-panel figure and saves visualization.png
├── utils.py                  loads ground truth and predictions
├── visualization.png         generated figure (not in git, see Sources and terms of use)
├── make_example_figure.py    draws the example picture below on any street image (no Waymo data)
├── example_output.png        example picture made by make_example_figure.py
├── data/
│   ├── ground_truth.json     one entry per image: filename, boxes, classes
│   ├── predictions.json      one entry per image: filename, boxes, classes, scores
│   └── images/               front camera images (PNG)
└── README.md
```

Box format: `[y1, x1, y2, x2]` in pixels, with `(x1, y1)` the top-left and `(x2, y2)` the bottom-right corner. Classes are Waymo label types: `1` Vehicle, `2` Pedestrian, `3` Sign, `4` Cyclist.

## Step 1: Python environment

The Waymo protobufs are needed only by `prepare_data.py`. TensorFlow is not needed. Run these commands from any folder. Tested with Python 3.14.2 on Linux.

```bash
python3 -m venv ~/.venvs/waymo
~/.venvs/waymo/bin/pip install protobuf==3.20.3 numpy pillow matplotlib
~/.venvs/waymo/bin/pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.7
```

Check that the protobufs load:

```bash
~/.venvs/waymo/bin/python -c "from waymo_open_dataset import dataset_pb2; print('ok')"
```

It should print `ok`.

The `--no-deps` flag is needed. Without it, pip installs TensorFlow 2.13, which is large and not needed here.

`generate_predictions.py`, `matching.py` and `visualization.py` need only `numpy`, `pillow` and `matplotlib`, so the same venv works for all steps.

## Step 2: Download the raw sample files

These three files are the input for `prepare_data.py`. Total size is about 35 MB. No account is needed.

```bash
mkdir -p ~/waymo_raw && cd ~/waymo_raw
BASE=https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/tutorial
curl -sSLO "$BASE/frames"
curl -sSLO "$BASE/frames_with_maps.tfrecord"
curl -sSLO "$BASE/frame_with_keypoints.tfrecord"
```

The file `frames` has no extension. This is correct.

Check the sizes. They should be about 8.6 MB, 18.4 MB and 8.9 MB:

```bash
ls -l ~/waymo_raw
```

## Step 3: Build the data

`data/` is not in the repository. The images and JSON files are generated locally, so run these steps before Step 4 and Step 5.

```bash
cd visualization_exercise
~/.venvs/waymo/bin/python prepare_data.py ~/waymo_raw
~/.venvs/waymo/bin/python generate_predictions.py
```

`prepare_data.py` writes the PNG images and `data/ground_truth.json`. Expected last line:

```
Wrote 6 observations to .../data/ground_truth.json
```

`generate_predictions.py` writes `data/predictions.json`. It uses a fixed random seed, so the result is the same on every run. For each ground truth box it does the following:

- keeps the box with probability 0.8 (otherwise it counts as a missed object),
- shifts each edge by up to 8 pixels,
- gives the box a wrong class with probability 0.1,
- gives it a random score between 0.6 and 0.99.

It also adds 0 to 3 random false alarms per image, with scores between 0.3 and 0.7.

Parameters are at the top of `generate_predictions.py`.

## Step 4: Check the matching logic (optional)

`matching.py` decides which predictions are correct. It has built-in checks that need no data:

```bash
cd visualization_exercise
~/.venvs/waymo/bin/python matching.py
```

Expected output: `matching.py: all checks passed`.

The rules:

- Only predictions with score ≥ 0.5 are shown and matched.
- A prediction is a **true positive (TP)** if it has the same class as a ground truth box and an IoU ≥ 0.5 with it. Predictions are matched in order of decreasing score, and each ground truth box can be matched only once.
- Every other shown prediction is a **false positive (FP)**.
- A ground truth box with no matching prediction is **missed**.

## Step 5: Draw the figure

```bash
cd visualization_exercise
~/.venvs/waymo/bin/python visualization.py
```

The figure is saved to `visualization.png` and shown in a window. On a machine without a display, such as a remote Codespace, use:

```bash
MPLBACKEND=Agg ~/.venvs/waymo/bin/python visualization.py
```

Then open `visualization.png` in the editor.

**Example output:** the figure below is what `visualization.py` produces with no options. Each row is one image: ground truth on the left, predictions with score ≥ 0.5 on the right. Synthetic predictions are used, so the correct answer is known.

The picture below uses the same layout on a street image, with hand-placed ground truth and synthetic predictions. It is made by `make_example_figure.py` and contains no Waymo data.

![Example of the visualization layout: ground truth (solid) and predictions (dashed, green correct, red wrong)](example_output.png)

The figure has one row per image:

- **Left:** ground truth, colored by class (red Vehicle, green Pedestrian, yellow Sign, blue Cyclist).
- **Right:** predictions with score ≥ 0.5. Cyan is TP, magenta is FP, and orange dashed boxes are missed ground truth. The title of each row gives the counts.

The labels use short names (`Veh`, `Ped`, `Sign`, `Cyc`). The legend uses the full names.

## Troubleshooting

- **Import of `waymo_open_dataset` fails or the protobufs raise an error on import**: the protobuf version is probably too new for the generated code. Reinstall `protobuf==3.20.3` as in Step 1. Newer versions were not tested.
- **`FileNotFoundError` in `prepare_data.py`**: the three files from Step 2 are not in the folder given as argument. Check with `ls ~/waymo_raw`.
- **`FileNotFoundError` in `generate_predictions.py`**: run `prepare_data.py` first, so that `data/ground_truth.json` and the images exist.
- **No window appears in `visualization.py`**: use `MPLBACKEND=Agg` as shown in Step 5.

## Sources and terms of use

- **Images and ground truth:** taken from the sample files in the `tutorial/` folder of [waymo-research/waymo-open-dataset](https://github.com/waymo-research/waymo-open-dataset). These files are Waymo Open Dataset data and are licensed under the **Waymo Dataset License Agreement for Non-Commercial Use (August 2019)**, see [waymo.com/open/terms](https://waymo.com/open/terms/). Read those terms before you reuse or redistribute the data or any figure that shows it.
- **Upstream code:** the waymo-open-dataset code repository is licensed under Apache License 2.0. That license covers the code only, not the dataset. The scripts in this folder do not copy code from that repository. They use the `waymo-open-dataset-tf-2-12-0` package for the protobuf definitions.
- **Citation:** the Waymo repository asks for a citation of the dataset in publications. For the Perception dataset, see the citation in the [waymo-open-dataset README](https://github.com/waymo-research/waymo-open-dataset#citation).
- **Predictions:** synthetic, generated by `generate_predictions.py` from the ground truth. They are not output from a real model.
- **Figure:** `visualization.png` shows Waymo images with the ground truth and synthetic predictions drawn on them. It is not included in the repository and is generated locally by `visualization.py`. It is a check of the visualization and the matching logic, not a benchmark result.
- **Code:** the scripts in this folder are part of the course repository. The repository currently has no license file, so no license is stated for the code.

## Notes and limitations

- The ground truth boxes are the projections of Waymo's LiDAR-synced 3D boxes into the image, not hand-drawn 2D annotations. Boxes of objects at the image edge or under occlusion may be less exact.
- No filtering is applied to the ground truth. Every label of the front camera is drawn, including very small and distant objects. This is why frames with many objects look crowded.
- The predictions are synthetic. The metrics in the figure show how the matching works, not how good a detector is.
- The exercise expects 20 observations. This data set has 6, which is enough to test the visualization.
- Matching is greedy by score and does not find the globally best assignment. It works differently from `detection_metrics/precision_recall.py`, which goes through the ground truth boxes in order and matches each one to its best prediction.

## Operations & System Context

- **SAE level and feature:** drawing labels on images is not a driving function. It is the human check on the perception data behind Level 2 and higher systems. The same kind of picture is used when an incident is reviewed, to see what the sensors saw and what the system labeled.
- **Operational design domain (ODD):** the review only covers the frames that were looked at. This exercise uses six frames from one kind of scene. A real review has to sample across the ODD, including night, rain, fog and roadworks, and not just the easy frames.
- **Compute and hardware:** cheap. The drawing runs on a laptop in seconds. The cost is the human time to review frames, and the rules for handling camera images, which are not for public sharing under the dataset license.
- **SOTIF and failure modes:** a person looking at the picture catches errors that a number can miss, such as a box on the wrong object or a missing label. The review is slow and subjective, and crowded frames make it harder. Synthetic predictions show the logic works, but they say nothing about a real detector. For operations, the question to ask is how many frames are reviewed per release, how the review is documented, and who signs it off.
