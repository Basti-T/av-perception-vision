"""Show one real front-camera image before and after undistortion.

Usage (inside the venv from README.md):

    MPLBACKEND=Agg python make_figures.py -f ~/perception_raw/frames_with_maps.tfrecord

Reads the first frame of a dataset TFRecord, takes the FRONT camera image and
its calibration from the same frame, undistorts it, and saves the comparison
as before_after.png. It also prints how far the lens moves points at the edges.
"""

import argparse
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow.compat.v1 as tf
from PIL import Image
from waymo_open_dataset import dataset_pb2 as open_dataset

from undistort import (
    cal_undistort,
    camera_matrix_and_distortion,
    distortion_field,
    distortion_shift,
)

CAMERA = open_dataset.CameraName.FRONT
OUTPUT_FILE = Path(__file__).parent / "before_after.png"


def load_front_camera(path, index=0):
    """Return (image as RGB array, intrinsic values) for the FRONT camera of one frame."""
    raw = next(iter(tf.data.TFRecordDataset(str(path)).skip(index).take(1)))
    frame = open_dataset.Frame()
    frame.ParseFromString(raw.numpy())

    image_proto = next(im for im in frame.images if im.name == CAMERA)
    image = np.array(Image.open(io.BytesIO(image_proto.image)).convert("RGB"))

    calibration = next(c for c in frame.context.camera_calibrations if c.name == CAMERA)
    assert (calibration.width, calibration.height) == (image.shape[1], image.shape[0]), \
        "calibration size does not match the image"
    return image, list(calibration.intrinsic)


def make_figure(image, K, dist, output):
    undistorted = cal_undistort(image, K, dist)
    mean_px, max_px = distortion_shift(K, dist, image.shape[1], image.shape[0])

    grid, vectors = distortion_field(K, dist, image.shape[1], image.shape[0])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), dpi=100)
    axes[0].imshow(image)
    axes[0].set_title("Raw image (lens distortion)", fontsize=11)
    axes[1].imshow(undistorted)
    axes[1].set_title("Undistorted with the dataset calibration", fontsize=11)
    axes[2].imshow(image, alpha=0.35)
    # Arrows point from where a point is seen to where it would be without the lens.
    # Scaled 4x so that the pattern is visible.
    axes[2].quiver(grid[:, 0], grid[:, 1], vectors[:, 0], vectors[:, 1],
                   color="#e6194b", angles="xy", scale_units="xy", scale=0.25, width=0.004)
    axes[2].set_title("Lens displacement (arrows x4)", fontsize=11)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"Front camera, 1920 x 1280. Lens moves points by {mean_px:.1f} px on average "
        f"and up to {max_px:.1f} px at the edges",
        fontsize=12)
    fig.tight_layout()
    fig.savefig(output)
    print(f"Saved {output}")
    return mean_px, max_px


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--file", required=True, type=str,
                        help="driving dataset tf record, for example frames_with_maps.tfrecord")
    parser.add_argument("-i", "--index", default=0, type=int, help="frame index in the file")
    parser.add_argument("-o", "--output", default=str(OUTPUT_FILE), type=str)
    args = parser.parse_args()

    image, intrinsic = load_front_camera(Path(args.file), args.index)
    K, dist = camera_matrix_and_distortion(intrinsic)
    print("camera matrix K:\n", np.round(K, 2))
    print("distortion (k1, k2, p1, p2, k3):", np.round(dist, 4))
    make_figure(image, K, dist, Path(args.output))
