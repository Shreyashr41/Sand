"""End-to-end detector/crop/QC tests on synthetic sand-grid sheets."""

from __future__ import annotations

import unittest

import numpy as np

from src.boundary_detector import detect_boundary
from src.config import Settings
from src.cropper import crop_from_detection
from src.crosshair_detector import _build_cross_kernel, detect_crosshair_quad
from src.geometry import order_quad_points
from src.models import DetectionResult
from src.quality_control import evaluate_quality
from tests.synthetic_utils import box_for_area, make_sand_grid_image


def _run_pipeline(image: np.ndarray):
    cfg = Settings()
    detection = detect_boundary(image, cfg)
    crop = crop_from_detection(image, detection, cfg) if detection.success else None
    quality = evaluate_quality(crop, detection, cfg)
    return cfg, detection, crop, quality


class CrosshairKernelTests(unittest.TestCase):
    def test_kernel_shape_and_balanced_quadrants(self) -> None:
        for radius in (5, 7, 8, 11, 16, 24):
            kernel = _build_cross_kernel(radius)
            self.assertEqual(kernel.shape, (2 * radius + 1, 2 * radius + 1))
            positive = float(kernel[kernel > 0].sum())
            negative = float(-kernel[kernel < 0].sum())
            self.assertGreater(positive, 0.0)
            self.assertGreater(negative, 0.0)
            self.assertAlmostEqual(negative, 0.9 * positive, places=4)

    def test_negative_weight_is_only_in_diagonal_quadrants(self) -> None:
        radius = 11
        kernel = _build_cross_kernel(radius)
        center = radius
        # The horizontal and vertical arms must remain positive.
        self.assertTrue(np.all(kernel[center, 2 : 2 * radius - 1] > 0.0))
        self.assertTrue(np.all(kernel[2 : 2 * radius - 1, center] > 0.0))


class DistanceInvariantDetectionTests(unittest.TestCase):
    def _assert_detects_and_crops(self, image, expected_corners, max_corner_error):
        _, detection, crop, quality = _run_pipeline(image)

        self.assertTrue(detection.success, msg=detection.notes)
        self.assertEqual(detection.method, "crosshair_quad")
        self.assertIsNotNone(detection.quad)
        self.assertIsNotNone(crop)
        self.assertEqual(len(detection.peaks), 4)

        expected = order_quad_points(expected_corners)
        found = order_quad_points(detection.quad)
        errors = np.linalg.norm(found - expected, axis=1)
        self.assertLess(
            float(errors.max()),
            max_corner_error,
            msg=f"corner errors: {errors.tolist()}",
        )

        assert crop is not None
        height, width = crop.shape[:2]
        self.assertAlmostEqual(height / width, 9.0 / 7.0, delta=0.03)
        self.assertAlmostEqual(detection.aspect_ratio, 9.0 / 7.0, delta=0.05)
        self.assertGreaterEqual(detection.confidence, Settings().auto_accept_confidence)

        self.assertEqual(quality.reasons, [], msg=quality.reasons)
        self.assertTrue(quality.has_sand)
        self.assertTrue(quality.is_acceptable)
        return detection, crop, quality

    def test_normal_distance(self) -> None:
        box_w, box_h = box_for_area(1600, 2000, 0.50)
        image, corners = make_sand_grid_image(
            1600,
            2000,
            box_w,
            box_h,
            rotation_deg=1.5,
            seed=11,
        )
        self._assert_detects_and_crops(image, corners, max_corner_error=10.0)

    def test_close_up_distance(self) -> None:
        box_w, box_h = box_for_area(1200, 1500, 0.82)
        image, corners = make_sand_grid_image(
            1200,
            1500,
            box_w,
            box_h,
            rotation_deg=0.8,
            seed=13,
        )
        self._assert_detects_and_crops(image, corners, max_corner_error=10.0)

    def test_far_distance_about_five_percent_area(self) -> None:
        box_w, box_h = box_for_area(2000, 2500, 0.05)
        image, corners = make_sand_grid_image(
            2000,
            2500,
            box_w,
            box_h,
            rotation_deg=0.0,
            seed=17,
        )
        detection, crop, quality = self._assert_detects_and_crops(
            image, corners, max_corner_error=10.0
        )
        self.assertGreater(detection.area_fraction, 0.03)
        self.assertLess(detection.area_fraction, 0.08)


class OcclusionTests(unittest.TestCase):
    def test_three_corners_never_synthesize_a_fourth(self) -> None:
        box_w, box_h = box_for_area(1600, 2000, 0.50)
        image, _ = make_sand_grid_image(
            1600,
            2000,
            box_w,
            box_h,
            rotation_deg=0.0,
            corner_indices=(0, 1, 2),  # bottom-left blue mark removed
            seed=21,
        )

        cfg = Settings()
        detection = detect_crosshair_quad(image, cfg)
        self.assertFalse(detection.success)
        self.assertIsNone(detection.quad)
        self.assertLessEqual(detection.confidence, 0.45)
        self.assertLess(detection.confidence, cfg.auto_accept_confidence)

        boundary = detect_boundary(image, cfg)
        self.assertFalse(boundary.success)
        self.assertIsNone(boundary.quad)
        self.assertLessEqual(boundary.confidence, 0.45)

    def test_three_corners_routes_to_review(self) -> None:
        box_w, box_h = box_for_area(1400, 1800, 0.45)
        image, _ = make_sand_grid_image(
            1400,
            1800,
            box_w,
            box_h,
            corner_indices=(0, 1, 3),  # bottom-right blue mark removed
            seed=23,
        )
        _, detection, crop, quality = _run_pipeline(image)
        self.assertFalse(detection.success)
        self.assertIsNone(crop)
        self.assertFalse(quality.is_acceptable)
        self.assertIn("detection_failed", quality.reasons)


class LandscapeOrientationQcTests(unittest.TestCase):
    def test_rotated_9x7_grid_passes_aspect_check(self) -> None:
        # A 90-degree camera rotation makes the perspective crop landscape
        # (width > height) even though it still holds the portrait 7x9 grid.
        box_w, box_h = box_for_area(2000, 2500, 0.50)
        image, _ = make_sand_grid_image(
            2000,
            2500,
            box_w,
            box_h,
            rotation_deg=90.0,
            seed=41,
        )

        cfg, detection, crop, quality = _run_pipeline(image)
        self.assertTrue(detection.success, msg=detection.notes)
        assert crop is not None
        self.assertGreater(crop.shape[1], crop.shape[0])  # landscape crop
        self.assertLess(quality.aspect_ratio, 1.0)  # raw height/width
        self.assertNotIn("aspect_ratio_out_of_range", quality.reasons)
        self.assertTrue(quality.is_acceptable, msg=quality.reasons)
        self.assertTrue(quality.has_sand)


class SandFractionThresholdTests(unittest.TestCase):
    _QUAD = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)

    def _crop_with_sand_fraction(self, sand_fraction: float) -> np.ndarray:
        height, width = 1200, 900
        # Light, slightly tinted paper avoids the near-white rejection while a
        # controlled patch of saturated sand drives the measured sand_fraction.
        crop = np.full((height, width, 3), np.array([198, 202, 206], np.uint8))
        sand = np.array([150, 166, 182], np.uint8)  # BGR: HSV S/V above thresholds
        count = int(round(sand_fraction * height * width))
        flat = crop.reshape(-1, 3)
        flat[:count] = sand
        return flat.reshape(height, width, 3)

    def _detection(self) -> DetectionResult:
        return DetectionResult(
            success=True,
            method="crosshair_quad",
            quad=self._QUAD,
            confidence=1.0,
            aspect_ratio=9.0 / 7.0,
        )

    def test_low_sand_sheet_is_flagged_no_sand(self) -> None:
        cfg = Settings()
        # The empty no-sand sheet IMG20261028151631.jpg measures ~0.022.
        for fraction in (0.022, 0.028):
            quality = evaluate_quality(
                self._crop_with_sand_fraction(fraction), self._detection(), cfg
            )
            self.assertLess(quality.sand_fraction, cfg.min_sand_fraction)
            self.assertFalse(quality.has_sand)
            self.assertIn("no_sand_detected", quality.reasons)
            self.assertFalse(quality.is_acceptable)

    def test_real_sand_minimum_is_still_accepted(self) -> None:
        # The lowest sand_fraction across the 257 real images is 0.0578.
        cfg = Settings()
        quality = evaluate_quality(
            self._crop_with_sand_fraction(0.0578), self._detection(), cfg
        )
        self.assertGreaterEqual(quality.sand_fraction, cfg.min_sand_fraction)
        self.assertTrue(quality.has_sand)
        self.assertNotIn("no_sand_detected", quality.reasons)
        self.assertTrue(quality.is_acceptable, msg=quality.reasons)


class EmptySheetTests(unittest.TestCase):
    def test_no_sand_grid_is_flagged_even_with_four_corners(self) -> None:
        box_w, box_h = box_for_area(1600, 2000, 0.50)
        image, _ = make_sand_grid_image(
            1600,
            2000,
            box_w,
            box_h,
            rotation_deg=0.0,
            with_sand=False,
            seed=31,
        )

        cfg, detection, crop, quality = _run_pipeline(image)
        self.assertTrue(detection.success, msg=detection.notes)
        self.assertIsNotNone(crop)
        self.assertLess(quality.sand_fraction, cfg.min_sand_fraction)
        self.assertFalse(quality.has_sand)
        self.assertIn("no_sand_detected", quality.reasons)
        self.assertFalse(quality.is_acceptable)


if __name__ == "__main__":
    unittest.main()
