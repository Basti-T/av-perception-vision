"""Unit tests for create_mask and calculate_mean_std on small hand-made arrays."""

from __future__ import annotations

import unittest

import numpy as np

from masking import create_mask
from statistics import calculate_mean_std


class CreateMaskTest(unittest.TestCase):
    def test_all_channels_must_be_higher(self) -> None:
        image = np.array(
            [
                [[200, 200, 200], [200, 200, 100]],  # all higher / one channel too low
                [[128, 200, 200], [129, 129, 129]],  # equal to threshold / just above
            ],
            dtype=np.uint8,
        )
        mask = create_mask(image, (128, 128, 128))
        np.testing.assert_array_equal(mask, np.array([[1, 0], [0, 1]], dtype=np.uint8))

    def test_equal_to_threshold_is_not_selected(self) -> None:
        image = np.full((2, 2, 3), 128, dtype=np.uint8)
        self.assertEqual(int(create_mask(image, (128, 128, 128)).sum()), 0)

    def test_mask_has_image_spatial_shape(self) -> None:
        image = np.zeros((5, 7, 3), dtype=np.uint8)
        self.assertEqual(create_mask(image, (10, 10, 10)).shape, (5, 7))

    def test_per_channel_threshold(self) -> None:
        image = np.array([[[50, 200, 10]]], dtype=np.uint8)
        self.assertEqual(int(create_mask(image, (40, 150, 5)).sum()), 1)
        self.assertEqual(int(create_mask(image, (40, 150, 20)).sum()), 0)


class CalculateMeanStdTest(unittest.TestCase):
    def test_constant_image_has_zero_std(self) -> None:
        image = np.full((4, 4, 3), (10, 20, 30), dtype=np.uint8)
        mean, std = calculate_mean_std([image])
        self.assertEqual(mean.shape, (1, 3))
        self.assertEqual(std.shape, (1, 3))
        np.testing.assert_allclose(mean, [[10.0, 20.0, 30.0]])
        np.testing.assert_allclose(std, [[0.0, 0.0, 0.0]], atol=1e-9)

    def test_known_values_over_two_images(self) -> None:
        # Red channel is 0 in one image and 100 in the other: mean 50, std 50.
        dark = np.zeros((2, 2, 3), dtype=np.uint8)
        bright = np.zeros((2, 2, 3), dtype=np.uint8)
        bright[..., 0] = 100
        mean, std = calculate_mean_std([dark, bright])
        np.testing.assert_allclose(mean[0, 0], 50.0)
        np.testing.assert_allclose(std[0, 0], 50.0)
        np.testing.assert_allclose(mean[0, 1:], [0.0, 0.0])

    def test_empty_list_raises(self) -> None:
        with self.assertRaises(ValueError):
            calculate_mean_std([])


if __name__ == "__main__":
    unittest.main()
