"""Unit tests for the geometric augmentations."""

from __future__ import annotations

import unittest

import numpy as np

from augmentations import hflip, random_crop, resize


class HflipTest(unittest.TestCase):
    def test_box_moves_to_mirrored_position(self) -> None:
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        _, boxes = hflip(image, np.array([[10, 20, 30, 50]], dtype=float))
        np.testing.assert_allclose(boxes, [[10, 150, 30, 180]])

    def test_flipping_twice_gives_the_original(self) -> None:
        image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        boxes = np.array([[1, 2, 3, 5]], dtype=float)
        flipped, flipped_boxes = hflip(image, boxes)
        back, back_boxes = hflip(flipped, flipped_boxes)
        np.testing.assert_array_equal(back, image)
        np.testing.assert_allclose(back_boxes, boxes)

    def test_image_pixels_are_mirrored(self) -> None:
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        image[:, 0] = 255
        flipped, _ = hflip(image, np.zeros((0, 4)))
        self.assertEqual(int(flipped[:, -1].min()), 255)
        self.assertEqual(int(flipped[:, 0].max()), 0)


class ResizeTest(unittest.TestCase):
    def test_boxes_scale_with_the_image(self) -> None:
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        resized, boxes = resize(image, np.array([[10, 20, 30, 50]], dtype=float), (50, 100))
        self.assertEqual(resized.shape, (50, 100, 3))
        np.testing.assert_allclose(boxes, [[5, 10, 15, 25]])

    def test_upscaling_doubles_the_boxes(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        _, boxes = resize(image, np.array([[1, 2, 3, 4]], dtype=float), (20, 20))
        np.testing.assert_allclose(boxes, [[2, 4, 6, 8]])


class _CornerRng:
    """Stands in for a random generator and always picks a fixed corner of the crop range."""

    def __init__(self, pick: str) -> None:
        self.pick = pick

    def integers(self, low: int, high: int) -> int:
        return low if self.pick == "low" else high - 1


class RandomCropTest(unittest.TestCase):
    def test_box_inside_the_crop_is_kept_and_moved(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        boxes = np.array([[40, 40, 60, 60]], dtype=float)
        classes = np.array([2])
        # A crop of the full image with the same size must keep the box where it is.
        cropped, kept, kept_classes = random_crop(image, boxes, classes, (100, 100), 1, np.random.default_rng(0))
        np.testing.assert_allclose(kept, boxes)
        self.assertEqual(kept_classes.tolist(), [2])
        self.assertEqual(cropped.shape, (100, 100, 3))

    def test_box_outside_the_crop_is_dropped(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        boxes = np.array([[0, 0, 10, 10]], dtype=float)
        # The crop is pinned to the bottom-right corner (rows and columns 50 to 100), so the box is outside.
        cropped, kept, kept_classes = random_crop(image, boxes, np.array([1]), (50, 50), 1, _CornerRng("high"))
        self.assertEqual(len(kept), 0)
        self.assertEqual(len(kept_classes), 0)

    def test_partly_visible_box_is_clipped_or_dropped_by_min_area(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        # A box covering the whole width of the image and 20 rows.
        boxes = np.array([[0, 0, 20, 100]], dtype=float)
        # The crop is pinned to the top-left corner. The box is clipped to 20 x 50 = 1000 pixels.
        _, kept, _ = random_crop(image, boxes, np.array([1]), (50, 50), 500, _CornerRng("low"))
        self.assertEqual(len(kept), 1)
        np.testing.assert_allclose(kept, [[0, 0, 20, 50]])
        _, dropped, _ = random_crop(image, boxes, np.array([1]), (50, 50), 10_000, _CornerRng("low"))
        self.assertEqual(len(dropped), 0)

    def test_crop_larger_than_image_raises(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            random_crop(image, np.zeros((0, 4)), np.array([]), (20, 5), 1)


if __name__ == "__main__":
    unittest.main()
