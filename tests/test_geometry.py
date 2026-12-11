"""Unit tests for quad ordering, angles, margins and perspective cropping."""

from __future__ import annotations

import unittest

import numpy as np

from src.geometry import (
    expand_quad_margin,
    order_quad_points,
    perspective_crop,
    quad_area_fraction,
    quad_aspect_ratio,
    quad_interior_angles,
    quad_side_lengths,
)


class OrderQuadPointsTests(unittest.TestCase):
    def test_orders_shuffled_points_as_tl_tr_br_bl(self) -> None:
        expected = np.asarray(
            [[100.0, 100.0], [400.0, 100.0], [400.0, 700.0], [100.0, 700.0]],
            dtype=np.float32,
        )
        shuffled = expected[[2, 0, 3, 1]]
        ordered = order_quad_points(shuffled)
        np.testing.assert_allclose(ordered, expected)

    def test_order_is_deterministic_for_reversed_input(self) -> None:
        points = [[400.0, 700.0], [100.0, 700.0], [100.0, 100.0], [400.0, 100.0]]
        first = order_quad_points(points)
        second = order_quad_points(points)
        np.testing.assert_allclose(first, second)
        self.assertAlmostEqual(float(first[0, 0]), 100.0)
        self.assertAlmostEqual(float(first[0, 1]), 100.0)

    def test_orders_rotated_quad(self) -> None:
        quad = np.asarray(
            [[300.0, 100.0], [500.0, 300.0], [300.0, 500.0], [100.0, 300.0]],
            dtype=np.float32,
        )
        ordered = order_quad_points(quad[[2, 3, 0, 1]])
        np.testing.assert_allclose(ordered, quad)


class QuadMeasurementTests(unittest.TestCase):
    def test_side_lengths(self) -> None:
        quad = [[100.0, 100.0], [400.0, 100.0], [400.0, 700.0], [100.0, 700.0]]
        top_w, bottom_w, left_h, right_h = quad_side_lengths(quad)
        self.assertAlmostEqual(top_w, 300.0)
        self.assertAlmostEqual(bottom_w, 300.0)
        self.assertAlmostEqual(left_h, 600.0)
        self.assertAlmostEqual(right_h, 600.0)
        self.assertAlmostEqual(quad_aspect_ratio(quad), 2.0)

    def test_interior_angles_are_right_angles(self) -> None:
        quad = [[100.0, 100.0], [900.0, 100.0], [900.0, 1000.0], [100.0, 1000.0]]
        angles = quad_interior_angles(quad)
        self.assertEqual(angles.shape, (4,))
        for angle in angles:
            self.assertAlmostEqual(float(angle), 90.0, places=5)

    def test_interior_angles_of_rotated_square(self) -> None:
        quad = [
            [300.0, 100.0],
            [500.0, 300.0],
            [300.0, 500.0],
            [100.0, 300.0],
        ]
        angles = quad_interior_angles(quad)
        for angle in angles:
            self.assertAlmostEqual(float(angle), 90.0, places=4)

    def test_area_fraction(self) -> None:
        shape = (1000, 1000)
        half = [[0.0, 0.0], [500.0, 0.0], [500.0, 1000.0], [0.0, 1000.0]]
        self.assertAlmostEqual(quad_area_fraction(half, shape), 0.5)
        full = [[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]]
        self.assertAlmostEqual(quad_area_fraction(full, shape), 1.0)

    def test_expand_quad_margin_grows_and_clips(self) -> None:
        shape = (1000, 1000)
        quad = [[100.0, 100.0], [900.0, 100.0], [900.0, 900.0], [100.0, 900.0]]
        expanded = expand_quad_margin(quad, 0.015, shape)
        self.assertLess(float(expanded[0, 0]), 100.0)
        self.assertGreater(float(expanded[2, 0]), 900.0)
        self.assertTrue(np.all(expanded >= 0.0))
        self.assertTrue(np.all(expanded[:, 0] <= 999.0))
        self.assertTrue(np.all(expanded[:, 1] <= 999.0))

        edge_quad = [[0.0, 0.0], [999.0, 0.0], [999.0, 999.0], [0.0, 999.0]]
        clipped = expand_quad_margin(edge_quad, 0.2, shape)
        self.assertTrue(np.all(clipped >= 0.0))
        self.assertTrue(np.all(clipped[:, 0] <= 999.0))
        self.assertTrue(np.all(clipped[:, 1] <= 999.0))


class PerspectiveCropTests(unittest.TestCase):
    def test_crop_preserves_7x9_aspect(self) -> None:
        image = np.zeros((1200, 1200, 3), dtype=np.uint8)
        image[:] = (110, 150, 190)
        quad = np.asarray(
            [[200.0, 100.0], [900.0, 100.0], [900.0, 1000.0], [200.0, 1000.0]],
            dtype=np.float32,
        )
        crop = perspective_crop(image, quad)
        self.assertIsNotNone(crop)
        assert crop is not None
        height, width = crop.shape[:2]
        self.assertAlmostEqual(width, 700.0, delta=2.0)
        self.assertAlmostEqual(height, 900.0, delta=2.0)
        self.assertAlmostEqual(height / width, 9.0 / 7.0, delta=0.01)

    def test_crop_handles_rotated_quad(self) -> None:
        image = np.zeros((900, 900, 3), dtype=np.uint8)
        image[:] = (40, 120, 200)
        quad = np.asarray(
            [[450.0, 80.0], [820.0, 450.0], [450.0, 820.0], [80.0, 450.0]],
            dtype=np.float32,
        )
        crop = perspective_crop(image, quad)
        self.assertIsNotNone(crop)
        assert crop is not None
        height, width = crop.shape[:2]
        self.assertAlmostEqual(height / width, 1.0, delta=0.02)

    def test_crop_rejects_degenerate_quad(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        quad = [[10.0, 10.0], [10.0, 10.0], [10.0, 10.0], [10.0, 10.0]]
        self.assertIsNone(perspective_crop(image, quad))


if __name__ == "__main__":
    unittest.main()
