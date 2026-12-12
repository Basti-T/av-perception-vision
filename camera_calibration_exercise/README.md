# Camera Calibration: Undistorting Real Camera Images

This folder shows what camera calibration does, using real front-camera images from the Waymo Open Dataset. Each frame in the dataset stores the calibration of its cameras, so we use those values to remove the lens distortion from the images.

## Scope of this exercise

- **No calibration was estimated.** We used the values stored in the dataset. The chessboard procedure is how these values are found when they are not given. It is the right method for a new lens or a new camera, and it needs a printed pattern and many photos. It is not part of this exercise.
- **The check is visual.** The undistorted image looks straight where the scene is straight, but we did not measure line curvature. A stronger test would compare projected lidar points with image edges.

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

Each Waymo frame contains `context.camera_calibrations`, one entry per camera. For the front camera, the intrinsic values are 9 numbers in this order:

| Value | Meaning |
| --- | --- |
| `f_u`, `f_v` | focal length in pixels, horizontal and vertical |
| `c_u`, `c_v` | image centre in pixels |
| `k1`, `k2`, `k3` | radial distortion |
| `p1`, `p2` | tangential distortion |

They follow the OpenCV definitions, as documented in the Waymo source code (`waymo_open_dataset/v2/perception/context.py`). The values belong to the image size stored with the calibration, 1920 × 1280 for the front camera, so the image must not be resized before undistorting.

For the sample frame used here, the values are:

- `f_u = f_v = 2066.1`, `c_u = 954.6`, `c_v = 649.3`
- `k1 = 0.037`, `k2 = -0.339`, `p1 = 0.0007`, `p2 = -0.0006`, `k3 = 0`

The large `k2` value is the reason the image bends at the edges.

## What the code does

- `undistort.py`
  - `camera_matrix_and_distortion()` turns the 9 numbers into the camera matrix `K` and the distortion vector.
  - `cal_undistort()` removes the distortion with `cv2.undistort`. The output has the same size, so pixels can be compared directly.
  - `distortion_field()` and `distortion_shift()` measure how far the lens moves points, in pixels, over the image.
- `make_figures.py` reads the first frame of a Waymo TFRecord, takes the front image and its calibration from the same frame, and saves `before_after.png`.

## How to run

The Waymo protos and OpenCV are needed. Use the same venv as `tf_records_exercise/` (see `tf_records_exercise/README.md`, section 3.1), with OpenCV installed:

```bash
~/.venvs/tfrec/bin/pip install opencv-python-headless matplotlib
cd camera_calibration_exercise
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
MPLBACKEND=Agg ~/.venvs/tfrec/bin/python make_figures.py -f ~/waymo_raw/frames_with_maps.tfrecord
```

The raw files come from `visualization_exercise/README.md`, Step 2.

## Result

On the front camera of the sample frame, the lens moves points by 3.8 px on average, and up to 32.6 px at the corners. The figure has three panels:

1. the raw image
2. the undistorted image, with the same size
3. arrows showing the displacement at each point, scaled ×4

![Front camera before and after undistortion, with the lens displacement](before_after.png)

The arrows grow toward the edges and point outward. That is the barrel pattern. The straight lines of the road, the lane markings and the buildings are straighter in the undistorted image.

## Why this is useful in operations

The displacement numbers can be used as a simple health check:

- Store the mean and maximum displacement of a calibrated camera, from the calibration that was delivered with the vehicle.
- After a repair or a sensor change, compare the new calibration with the stored one. A large change means the camera or its mount has changed, and the vehicle should be checked before it drives.

This exercise does not yet include that comparison. It is a natural next step.

## Limits

- **Only the front camera** is used, and only one frame. The scope above lists the other limits.
