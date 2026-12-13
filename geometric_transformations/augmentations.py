"""Geometric augmentations for images with bounding boxes, written from scratch with NumPy.

Each function changes the image and the boxes together, so the boxes stay on the
objects. Boxes use the [y1, x1, y2, x2] format in pixels, as in the rest of the
repository. Images are arrays of shape (H, W, 3).

Run this file to check the functions on small examples:

    python augmentations.py
"""

import numpy as np


def hflip(image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror the image left to right. An object on the left ends up on the right.

    The x coordinates change: x becomes W - x, so x1 and x2 swap their roles.
    The y coordinates do not change.
    """
    height, width = image.shape[:2]
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    flipped_boxes = boxes.copy()
    flipped_boxes[:, 1] = width - boxes[:, 3]  # new x1 comes from the old x2
    flipped_boxes[:, 3] = width - boxes[:, 1]  # new x2 comes from the old x1
    return image[:, ::-1].copy(), flipped_boxes


def resize(image: np.ndarray, boxes: np.ndarray, target_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Scale the image to target_size = (height, width) with nearest-neighbour sampling.

    Each output pixel copies the input pixel at the scaled position. The boxes are
    scaled by the same ratios, so they stay on the same objects.
    """
    height, width = image.shape[:2]
    target_height, target_width = target_size
    rows = np.minimum((np.arange(target_height) * height / target_height).astype(int), height - 1)
    cols = np.minimum((np.arange(target_width) * width / target_width).astype(int), width - 1)
    resized = image[rows][:, cols]

    scale_y = target_height / height
    scale_x = target_width / width
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scaled_boxes = boxes * np.array([scale_y, scale_x, scale_y, scale_x])
    return resized, scaled_boxes


def random_crop(
    image: np.ndarray,
    boxes: np.ndarray,
    classes: np.ndarray,
    crop_size: tuple[int, int],
    min_area: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut a random window of crop_size = (height, width) out of the image.

    Boxes are moved into the crop and clipped to it. A box that is left with less
    than min_area pixels inside the crop is discarded, because too little of the
    object is visible to be a useful annotation.

    Returns the cropped image, the kept boxes and their classes.
    """
    height, width = image.shape[:2]
    crop_height, crop_width = crop_size
    if not (0 < crop_height <= height and 0 < crop_width <= width):
        raise ValueError(f"crop_size {crop_size} must fit inside the image {(height, width)}")
    rng = rng if rng is not None else np.random.default_rng()

    top = int(rng.integers(0, height - crop_height + 1))
    left = int(rng.integers(0, width - crop_width + 1))
    cropped = image[top:top + crop_height, left:left + crop_width].copy()

    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    classes = np.asarray(classes)
    shifted = boxes - np.array([top, left, top, left])
    shifted[:, [0, 2]] = shifted[:, [0, 2]].clip(0, crop_height)
    shifted[:, [1, 3]] = shifted[:, [1, 3]].clip(0, crop_width)

    areas = (shifted[:, 2] - shifted[:, 0]).clip(0) * (shifted[:, 3] - shifted[:, 1]).clip(0)
    keep = areas >= min_area
    return cropped, shifted[keep], classes[keep]


if __name__ == "__main__":
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[:, :20] = 255  # a bright stripe on the left
    boxes = np.array([[10, 20, 30, 50]], dtype=float)  # y1, x1, y2, x2

    # hflip: the stripe moves to the right edge, and x1/x2 are mirrored: 200 - 50 = 150, 200 - 20 = 180.
    flipped_image, flipped_boxes = hflip(image, boxes)
    assert flipped_image[:, -20:].min() == 255 and flipped_image[:, :20].max() == 0
    assert flipped_boxes.tolist() == [[10, 150, 30, 180]], flipped_boxes
    assert np.array_equal(hflip(flipped_image, flipped_boxes)[0], image)  # flipping twice gives the original

    # resize: half the size scales the boxes by one half.
    small, small_boxes = resize(image, boxes, (50, 100))
    assert small.shape == (50, 100, 3)
    assert small_boxes.tolist() == [[5, 10, 15, 25]], small_boxes

    # random_crop: a box inside the crop is kept, a box outside is dropped.
    rng = np.random.default_rng(0)
    crop_image, crop_boxes, crop_classes = random_crop(
        image, np.array([[0, 0, 100, 200]], dtype=float), np.array([1]), (50, 50), min_area=100, rng=rng
    )
    assert crop_image.shape == (50, 50, 3)
    assert crop_boxes.shape == (1, 4) and crop_classes.tolist() == [1]

    print("augmentations.py: all checks passed")
