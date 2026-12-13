# Camera Calibration: Undistorting Camera Images

## In short

- **What it does:** removes the bending that a camera lens adds to a picture, using the calibration values of the camera. It also shows how to estimate those values from straight lines when they are not known.
- **Why it matters for self-driving cars:** the car uses the position of objects in the picture to judge lanes and distances. A bent picture gives wrong positions, and sensors that are misaligned after a repair give wrong results too.
- **Status: foundation knowledge, used in production.** Lens correction is a standard step. The chessboard method used to find calibration values is classic. Fleets rely on stored calibration values and check them after repairs.

![Simulated lens: the captured image and the image after undistortion](before_after.png)

The picture uses a simulated lens with known settings, applied to a street image. The left panel shows what the lens records. The right panel shows the image after undistortion.

## Scope of this exercise

- **The lens is simulated.** Every number in this exercise is chosen by hand, so the correct answer is known. This is not a real camera, and the figures show the method, not the accuracy of any product.
- **No chessboard.** The chessboard procedure is how calibration values are found for a real lens. It needs a printed pattern and many photos, and it is not part of this exercise.
- **The estimate uses only straight lines.** The straight-line check estimates the distortion from straight lines, which is one way to check a calibration without a pattern. A stronger test would compare projected lidar points with image edges. That is not done here.

## Why calibration matters

A camera does not record the world exactly as it is. The lens bends light, and the image is distorted:

- **Radial distortion** (the most common) makes straight lines curve. On a wide-angle lens, lines near the edges bow outward (barrel distortion). Lane markings, road edges and building lines look bent.
- **Tangential distortion** happens when the lens is not exactly parallel to the sensor. Objects shift sideways in the image.

The position of an object in the image is used to work out its direction and distance. If the image is distorted, those values are wrong, and the error changes across the image. Lane decisions depend on these positions, so a distorted image gives wrong lane positions.

Calibration has two parts:

1. **Intrinsic calibration** describes the camera itself: its focal length, its image centre and its lens distortion. This is what this exercise uses.
2. **Extrinsic calibration** describes where the camera sits on the vehicle, relative to the lidar and the radar. Without it, the sensors cannot be fused.

Both need to be right before the vehicle drives. Calibration can also drift after a camera or windscreen is replaced, after a collision or after work on the mounting. That is why operations check calibration at the depot.

## The calibration values

A calibration is stored as 9 numbers, in this order:

| Value | Meaning |
| --- | --- |
| `f_u`, `f_v` | focal length in pixels, horizontal and vertical |
| `c_u`, `c_v` | image centre in pixels |
| `k1`, `k2`, `k3` | radial distortion |
| `p1`, `p2` | tangential distortion |

They follow the OpenCV definitions. The values belong to one image size, so the image must not be resized before undistorting.

The simulated lens in this exercise uses:

- `f_u = f_v = 900`, `c_u = 576`, `c_v = 432` for a 1152 × 864 image
- `k1 = 0.35`, `k2 = -0.10`, `p1 = p2 = 0`, `k3 = 0`

With these values, points at the image corners move by up to about 90 px, and the average move is about 33 px. The large `k1` value is the reason the image bends at the edges.

## What the code does

- `undistort.py`
  - `camera_matrix_and_distortion()` turns the 9 numbers into the camera matrix `K` and the distortion vector.
  - `cal_undistort()` removes the distortion with `cv2.undistort`. The output has the same size, so pixels can be compared directly.
  - `distortion_field()` and `distortion_shift()` measure how far the lens moves points, in pixels, over the image.
- `make_figures.py` simulates the lens on a street image and saves `before_after.png`.
- `straightness_check.py` estimates `k1` and `k2` from straight lines and compares the estimate with the true values. It saves `straightness_check.png`.

## How to run

Install OpenCV, numpy, Pillow and matplotlib in a new virtual environment:

```bash
python3 -m venv ~/.venvs/camera
~/.venvs/camera/bin/pip install opencv-python-headless numpy pillow matplotlib
cd camera_calibration_exercise
~/.venvs/camera/bin/python make_figures.py --image ../sample_images/day_overcast_urban_crosswalk_bike_lane.jpeg
~/.venvs/camera/bin/python straightness_check.py --image ../sample_images/day_overcast_urban_crosswalk_bike_lane.jpeg
```

Both scripts accept any street image from `../sample_images/`.

## Result

The picture above shows the effect of the simulated lens. Straight lines near the edges bow outward in the captured image. After undistortion, the road markings and buildings are straight again. The black corners are the area outside the captured view.

## Estimate the distortion from straight lines

The straight-line check works like this:

1. Take points on six straight world lines, as the simulated lens records them, with a random error of 0.3 px. A real edge detector also gives noisy points.
2. Undistort the points with a candidate `(k1, k2)` and measure how far they lie from their best-fit line, in pixels. 0 means perfectly straight.
3. Search a grid of `(k1, k2)` values and keep the one that straightens the lines best.

Run it with the command in "How to run". The output on the sample image is:

| Case | Straightness (px) |
| --- | --- |
| No correction | 5.23 |
| True values (k1 = 0.35, k2 = -0.10) | 0.26 |
| Best grid value | 0.26 at k1 = 0.350, k2 = -0.100 |

The estimate matches the true values because the points come from the same lens model. The noise of 0.3 px sets the floor of about 0.26 px.

![Straight-line test: lines curve in the captured image and are straight after undistortion with the estimate](straightness_check.png)

**What this shows.** Straight lines carry enough information to estimate the distortion, as long as there are several lines in different parts of the image.

**What it does not show.** A real image has more noise, fewer clear lines and changing lighting. The estimate would then be less exact, and it would need many more lines to be reliable.

## Limits

- **The lens is simulated** with one set of values. A real camera has its own values, which must be measured.
- **Only one image size** is used, 1152 × 864. The values change if the image is resized.
- **The estimate assumes the same lens model** as the simulation. If the real lens has a different shape of distortion, the estimate will be wrong.

## Operations & System Context

- **SAE level and feature:** at SAE Level 1 and 2, lane keeping and lane departure warning use the camera's view of the lane lines, so a wrong calibration moves the car's perceived lane position. At Level 3 and 4, camera, lidar and radar are fused into one picture of the world, and that fusion depends on correct intrinsic calibration (this exercise) and correct extrinsic calibration between the sensors, which this exercise does not cover.
- **Operational design domain (ODD):** the stored values are valid for the lens, the image size and the temperature they were measured at. Any change of image size, such as a resize before undistorting, breaks them. The values also assume the camera has not moved, so a check after each repair belongs in the depot routine.
- **Compute and hardware:** the undistortion is a fixed correction, computed once and then applied to every frame at very little cost. The calibration itself needs a target board or a calibration bay with known patterns, which is a workshop or depot task, not an in-vehicle one.
- **SOTIF and failure modes:** a camera shifted after a windscreen replacement or a minor collision gives wrong lane and distance estimates, and the system does not report this by itself. Wrong values copied from another vehicle, a resized image, or a wrong distortion model also give silent errors. The straight-line check here is a simulation with a known answer. It shows that the method works when the model is right, not that it works on a real camera. A stronger check projects lidar points onto the image and measures the offset. For operations, the question to ask is how the depot verifies calibration after a repair, and how often.
