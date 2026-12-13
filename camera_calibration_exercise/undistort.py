"""Undistort camera images with the calibration that comes with the driving dataset.

The camera model is the pinhole model with lens distortion:

    camera matrix K = [[f_u, 0, c_u], [0, f_v, c_v], [0, 0, 1]]
    distortion      = (k1, k2, p1, p2, k3), with the OpenCV definitions

The dataset frames store these values per camera as 9 numbers in this order:
f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3. The intrinsics belong to the image
size stored with the calibration (1920 x 1280 for the front camera), so the
image must not be resized before undistorting it.
"""

import cv2
import numpy as np


def camera_matrix_and_distortion(intrinsic):
    """Return (K, dist) from the 9 dataset intrinsic values."""
    f_u, f_v, c_u, c_v, k1, k2, p1, p2, k3 = intrinsic
    K = np.array([[f_u, 0.0, c_u], [0.0, f_v, c_v], [0.0, 0.0, 1.0]])
    dist = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return K, dist


def cal_undistort(img, K, dist):
    """Return the image with the lens distortion removed.

    The output keeps the same size and the same camera matrix, so pixels
    before and after can be compared directly.
    """
    return cv2.undistort(img, K, dist, None, K)


def distortion_field(K, dist, width, height, step=160):
    """Where the lens moves points, sampled on a grid over the distorted image.

    Returns (grid, vectors): grid is (n, 2) pixel positions in the raw image,
    and vectors is (n, 2) the displacement from the raw position to the
    position the point would have without lens distortion.
    """
    xs = np.arange(0, width + 1, step, dtype=np.float64)
    ys = np.arange(0, height + 1, step, dtype=np.float64)
    grid = np.array([[x, y] for y in ys for x in xs], dtype=np.float64)

    # undistortPoints maps observed pixels to ideal pixels when P = K.
    ideal = cv2.undistortPoints(grid.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    return grid, ideal - grid


def distortion_shift(K, dist, width, height, step=160):
    """Mean and maximum displacement in pixels. A value of 0 means no distortion."""
    _, vectors = distortion_field(K, dist, width, height, step)
    shift = np.linalg.norm(vectors, axis=1)
    return float(shift.mean()), float(shift.max())
