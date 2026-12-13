# Camera Calibration: Undistorting Real Camera Images

## In short

- **What it does:** removes the bending that a camera lens adds to a picture, using the calibration values stored with each dataset frame.
- **Why it matters for self-driving cars:** the car uses the position of objects in the picture to judge lanes and distances. A bent picture gives wrong positions, and sensors that are misaligned after a repair give wrong results too.
- **Status: foundation knowledge, used in production.** Lens correction is a standard step. The chessboard method used to find calibration values is classic. Fleets rely on stored calibration values and check them after repairs.

This folder shows what camera calibration does, using real front-camera images from the driving dataset. Each frame in the dataset stores the calibration of its cameras, so we use those values to remove the lens distortion from the images.

## Scope of this exercise

- **No calibration was estimated.** We used the values stored in the dataset. The chessboard procedure is how these values are found when they are not given. It is the right method for a new lens or a new camera, and it needs a printed pattern and many photos. It is not part of this exercise.
- **The check is numerical on a few edges only.** Task 2 measures how straight twelve hand-chosen edges in four frames are, with and without the distortion. A stronger test would compare projected lidar points with image edges. That is not done here.

## Why calibration matters

A camera does not record the world exactly as it is. The lens bends light, and the image is distorted:

- **Radial distortion** (the most common) makes straight lines curve. On a wide-angle lens, lines near the edges bow outward (barrel distortion). Lane markings, road edges and building lines look bent.
- **Tangential distortion** happens when the lens is not exactly parallel to the sensor. Objects shift sideways in the image.

The position of an object in the image is used to work out its direction and distance. If the image is distorted, those values are wrong, and the error changes across the image. Lane decisions depend on these positions, so a distorted image gives wrong lane positions.

Calibration has two parts:

1. **Intrinsic calibration** describes the camera itself: its focal length, its image centre and its lens distortion. This is what this exercise uses.
2. **Extrinsic calibration** describes where the camera sits on the vehicle, relative to the lidar and the radar. Without it, the sensors cannot be fused.

Both need to be right before the vehicle drives. Calibration can also drift after a camera or windscreen is replaced, after a collision or after work on the mounting. That is why operations check calibration at the depot.

## What the dataset gives us

Each dataset frame contains `context.camera_calibrations`, one entry per camera. For the front camera, the intrinsic values are 9 numbers in this order:

| Value | Meaning |
| --- | --- |
| `f_u`, `f_v` | focal length in pixels, horizontal and vertical |
| `c_u`, `c_v` | image centre in pixels |
| `k1`, `k2`, `k3` | radial distortion |
| `p1`, `p2` | tangential distortion |

They follow the OpenCV definitions, as documented in the dataset source code (`waymo_open_dataset/v2/perception/context.py`). The values belong to the image size stored with the calibration, 1920 × 1280 for the front camera, so the image must not be resized before undistorting.

For the sample frame used here, the values are:

- `f_u = f_v = 2066.1`, `c_u = 954.6`, `c_v = 649.3`
- `k1 = 0.037`, `k2 = -0.339`, `p1 = 0.0007`, `p2 = -0.0006`, `k3 = 0`

The large `k2` value is the reason the image bends at the edges.

## What the code does

- `undistort.py`
  - `camera_matrix_and_distortion()` turns the 9 numbers into the camera matrix `K` and the distortion vector.
  - `cal_undistort()` removes the distortion with `cv2.undistort`. The output has the same size, so pixels can be compared directly.
  - `distortion_field()` and `distortion_shift()` measure how far the lens moves points, in pixels, over the image.
- `make_figures.py` reads the first frame of a dataset TFRecord, takes the front image and its calibration from the same frame, and saves `before_after.png`.
- `straightness_check.py` (Task 2) measures how straight the hand-chosen edges in `segments.json` are, with no distortion, with the dataset values, and at the best grid value. It saves `straightness_check.png`, which is now replaced by the simulated figure (see below).
- `make_synthetic_figures.py` makes `before_after.png` and `straightness_check.png` from any street image, using a simulated lens with known parameters. It needs no dataset data: `python make_synthetic_figures.py --image path/to/street.jpeg`.

## How to run

The dataset protos and OpenCV are needed. Use the same venv as `tf_records_exercise/` (see `tf_records_exercise/README.md`, section 3.1), with OpenCV installed:

```bash
~/.venvs/tfrec/bin/pip install opencv-python-headless matplotlib
cd camera_calibration_exercise
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
MPLBACKEND=Agg ~/.venvs/tfrec/bin/python make_figures.py -f ~/perception_raw/frames_with_maps.tfrecord
```

The raw files come from `visualization_exercise/README.md`, Step 2.

## Result

On the front camera of the sample frame, the lens moves points by 3.8 px on average, and up to 32.6 px at the corners. These numbers come from the dataset sample frame, which is not in this repository.

The picture below is a simulated lens with the parameters above, applied to a street image. It is not the dataset sample frame, so it shows the same effect but not the same numbers. It is made by `make_synthetic_figures.py`.

![Simulated lens: the captured image and the image after undistortion](before_after.png)

With this barrel-type distortion, straight lines near the edges bow outward. The straight lines of the road, the lane markings and the buildings are straighter after undistortion.

## Why this is useful in operations

The displacement numbers can be used as a simple health check:

- Store the mean and maximum displacement of a calibrated camera, from the calibration that was delivered with the vehicle.
- After a repair or a sensor change, compare the new calibration with the stored one. A large change means the camera or its mount has changed, and the vehicle should be checked before it drives.

This exercise does not yet include that comparison. It is a natural next step.

## Task 2: Check the dataset calibration on straight edges

The task has two parts.

1. **Measure whether the dataset calibration straightens real edges.** Straight edges in the world should be straight in the undistorted image. We measure how straight they are with and without the distortion.
2. **Try to estimate the distortion from the image, without a chessboard.** Search for the (k1, k2) that makes the edges straightest.

**Method.** We use four front-camera frames from three dataset files. Each frame's image and calibration come from the same frame. The frames are 1920 × 1280 or 3040 × 2804, so the lens moves points by different amounts. The edges were chosen by hand from long line candidates that the computer found. They are road markings, building and bridge edges, and a tower leg, and most lie near the image corners, where the distortion is largest. Each edge's pixels come from a Canny edge map, within 3 px of the chosen segment. The straightness of an edge is the ratio of its spread across the best-fit line to its spread along it. 0 means perfectly straight.

Run it with:

```bash
MPLBACKEND=Agg ~/.venvs/tfrec/bin/python straightness_check.py -r ~/perception_raw
```

**Result (12 edges).**

| Edge | Frame | Edge pixels | No distortion | Dataset (k1, k2) |
| --- | --- | --- | --- | --- |
| crosswalk stripe, lower | keypoints 0 | 762 | 1.57e-05 | 1.36e-05 |
| crosswalk stripe, upper | keypoints 0 | 726 | 1.98e-05 | 1.58e-05 |
| building, right vertical | keypoints 0 | 403 | 4.83e-05 | 4.82e-05 |
| building, left cornice | keypoints 0 | 454 | 1.09e-05 | 9.99e-06 |
| billboard catwalk | maps 0 | 577 | 7.21e-05 | 7.44e-05 |
| lane, left | maps 0 | 741 | 2.01e-04 | 1.97e-04 |
| bridge rail | maps 1 | 436 | 4.02e-05 | 3.37e-05 |
| bridge edge | maps 1 | 362 | 3.43e-05 | 3.00e-05 |
| bridge soffit | maps 1 | 327 | 6.32e-05 | 6.18e-05 |
| bridge soffit | maps 2 | 521 | 1.20e-05 | 1.23e-05 |
| bridge edge | maps 2 | 288 | 3.44e-05 | 2.82e-05 |
| tower leg | frames 0 | 490 | 1.42e-04 | 1.57e-04 |
| **mean** | | | **5.78e-05** | **5.68e-05** |

The dataset values make 9 of the 12 edges straighter. Three edges get slightly worse: the billboard catwalk, the left lane, and the tower leg, which is the largest change. The mean falls by about 2%.

**Estimate.** The search for one shared (k1, k2) over all edges finds its best value at the corner of the search range, with almost no gain (5.62e-05). The frames come from three files with different calibrations, so a single shared value is also an assumption. The data does not determine k1 and k2.

**What this shows.** On most of these edges the dataset calibration straightens the image. This is evidence for the dataset values, not a measurement of their accuracy.

**What it does not show.** The estimate is not done, and some edges disagree with the dataset values. A cleaner test needs edges chosen with more care, sub-pixel edge localisation, and more frames.

The picture below illustrates the same idea with a simulated lens and a known answer. Straight world lines (red) curve in the captured image, and they are straight again after undistortion (green). The dataset frames and the 12 edges of the check above are not in this repository, so the picture does not show them.

![Simulated straight-line test: lines curve in the captured image and are straight after undistortion](straightness_check.png)

## Limits

- **Only front-camera images** are used, from four frames in three files. The estimate in Task 2 is not done. The scope above lists the other limits.

## Operations & System Context

- **SAE level and feature:** at SAE Level 1 and 2, lane keeping and lane departure warning use the camera's view of the lane lines, so a wrong calibration moves the car's perceived lane position. At Level 3 and 4, camera, lidar and radar are fused into one picture of the world, and that fusion depends on correct intrinsic calibration (this exercise) and correct extrinsic calibration between the sensors, which this exercise does not cover.
- **Operational design domain (ODD):** the stored values are valid for the lens, the image size and the temperature they were measured at. Any change of image size, such as a resize before undistorting, breaks them. The values also assume the camera has not moved, so a check after each repair belongs in the depot routine.
- **Compute and hardware:** the undistortion is a fixed correction, computed once and then applied to every frame at very little cost. The calibration itself needs a target board or a calibration bay with known patterns, which is a workshop or depot task, not an in-vehicle one.
- **SOTIF and failure modes:** a camera shifted after a windscreen replacement or a minor collision gives wrong lane and distance estimates, and the system does not report this by itself. Wrong values copied from another vehicle, a resized image, or a wrong distortion model also give silent errors. The straight-edge check here is a weak test. It shows that the dataset values straighten the chosen edges, not that they are accurate. A stronger check projects lidar points onto the image and measures the offset. For operations, the question to ask is how the depot verifies calibration after a repair, and how often.
