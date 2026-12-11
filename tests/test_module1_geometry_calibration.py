"""Module 1 Step 3 tests: geometry validation, single-warp crop, calibration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.calibration import (
    MICRONS_PER_INCH,
    MM_PER_INCH,
    calibrate_from_crop,
    undistort_with_intrinsics,
    write_calibration_json,
)
from src.config import Settings
from src.cropper import crop_from_detection, crop_with_metadata
from src.geometry import (
    compute_homography_matrix,
    expand_quad_margin,
    is_quad_convex,
    order_quad_points,
    perspective_crop_with_homography,
    validate_quad_geometry,
)
from src.models import DetectionResult


def _rect(width: float, height: float, left: float = 250.0, top: float = 150.0) -> np.ndarray:
    return np.asarray(
        [
            [left, top],
            [left + width, top],
            [left + width, top + height],
            [left, top + height],
        ],
        dtype=np.float32,
    )


def _detection(quad: np.ndarray) -> DetectionResult:
    return DetectionResult(
        success=True,
        method="crosshair_quad",
        quad=quad,
        confidence=0.95,
        aspect_ratio=9.0 / 7.0,
    )


class QuadConvexityTests(unittest.TestCase):
    def test_rectangle_is_strictly_convex(self) -> None:
        self.assertTrue(is_quad_convex(_rect(700.0, 900.0)))

    def test_bowtie_is_not_convex(self) -> None:
        bowtie = np.asarray(
            [[100.0, 100.0], [400.0, 100.0], [100.0, 700.0], [400.0, 700.0]],
            dtype=np.float32,
        )
        self.assertFalse(is_quad_convex(bowtie))


class QuadValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = Settings()
        self.shape = (1200, 1200)

    def test_valid_portrait_quad(self) -> None:
        result = validate_quad_geometry(_rect(700.0, 900.0), self.shape, self.cfg)
        self.assertTrue(result.is_valid, msg=result.reasons)
        self.assertTrue(result.is_convex)
        self.assertEqual(result.reasons, [])
        self.assertAlmostEqual(result.aspect_ratio, 900.0 / 700.0, places=4)
        self.assertAlmostEqual(result.width_to_height_ratio, 700.0 / 900.0, places=4)
        self.assertAlmostEqual(result.canonical_aspect_ratio, 9.0 / 7.0, places=4)
        self.assertIsNotNone(result.homography_cond)
        self.assertLess(
            float(result.homography_cond), self.cfg.geometry.max_homography_cond
        )
        self.assertEqual(len(result.edge_lengths), 4)
        self.assertAlmostEqual(result.edge_lengths[0], 700.0, places=4)
        self.assertAlmostEqual(result.edge_lengths[2], 900.0, places=4)
        self.assertEqual(len(result.interior_angles_deg), 4)
        for angle in result.interior_angles_deg:
            self.assertAlmostEqual(angle, 90.0, places=4)
        payload = result.as_dict()
        self.assertTrue(payload["is_valid"])
        self.assertEqual(payload["reasons"], [])

    def test_rotated_landscape_quad_stays_valid(self) -> None:
        result = validate_quad_geometry(_rect(900.0, 700.0), self.shape, self.cfg)
        self.assertTrue(result.is_valid, msg=result.reasons)
        self.assertLess(result.aspect_ratio, 1.0)  # height / width
        self.assertGreater(result.width_to_height_ratio, 1.0)
        self.assertAlmostEqual(result.canonical_aspect_ratio, 9.0 / 7.0, places=4)

    def test_non_convex_bowtie_is_rejected(self) -> None:
        bowtie = np.asarray(
            [[250.0, 150.0], [950.0, 1050.0], [950.0, 150.0], [250.0, 1050.0]],
            dtype=np.float32,
        )
        result = validate_quad_geometry(bowtie, self.shape, self.cfg)
        self.assertFalse(result.is_valid)
        self.assertFalse(result.is_convex)
        self.assertIn("non_convex", result.reasons)

    def test_short_edge_is_rejected(self) -> None:
        quad = np.asarray(
            [[250.0, 150.0], [260.0, 150.0], [260.0, 1050.0], [250.0, 1050.0]],
            dtype=np.float32,
        )
        result = validate_quad_geometry(quad, self.shape, self.cfg)
        self.assertFalse(result.is_valid)
        self.assertIn("edge_length_below_min", result.reasons)

    def test_extreme_perspective_trapezoid_is_rejected(self) -> None:
        trapezoid = np.asarray(
            [[350.0, 150.0], [650.0, 150.0], [1100.0, 1050.0], [100.0, 1050.0]],
            dtype=np.float32,
        )
        result = validate_quad_geometry(trapezoid, self.shape, self.cfg)
        self.assertFalse(result.is_valid)
        self.assertGreater(result.opposite_width_ratio, 1.65)
        self.assertIn("opposite_edge_ratio_exceeded", result.reasons)

    def test_unstable_homography_is_rejected(self) -> None:
        unstable = np.diag([1e9, 1.0, 1.0]).astype(np.float64)
        result = validate_quad_geometry(
            _rect(700.0, 900.0), self.shape, self.cfg, homography=unstable
        )
        self.assertFalse(result.is_valid)
        self.assertIn("homography_cond_too_high", result.reasons)

    def test_homography_helper_returns_float64_and_condition(self) -> None:
        src = _rect(700.0, 900.0)
        dst = np.asarray(
            [[0.0, 0.0], [699.0, 0.0], [699.0, 899.0], [0.0, 899.0]],
            dtype=np.float64,
        )
        matrix, cond = compute_homography_matrix(src, dst)
        self.assertIsNotNone(matrix)
        self.assertIsNotNone(cond)
        assert matrix is not None and cond is not None
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(matrix.dtype, np.float64)
        self.assertLess(cond, Settings().geometry.max_homography_cond)


class SingleWarpCropTests(unittest.TestCase):
    def _image(self) -> np.ndarray:
        image = np.zeros((1200, 1200, 3), dtype=np.uint8)
        image[:] = (110, 150, 190)
        return image

    def test_crop_with_metadata_exposes_corners_and_homography(self) -> None:
        cfg = Settings()
        image = self._image()
        quad = _rect(700.0, 900.0)
        detection = _detection(quad)

        output = crop_with_metadata(image, detection, cfg)
        self.assertIsNotNone(output.cropped_image)
        self.assertIsNotNone(output.homography)
        self.assertIsNotNone(output.detected_corners)
        self.assertIsNotNone(output.expanded_corners)
        self.assertIsNotNone(output.quad_validation)
        assert output.homography is not None
        assert output.detected_corners is not None
        assert output.expanded_corners is not None
        assert output.quad_validation is not None
        assert output.cropped_image is not None

        self.assertEqual(output.homography.shape, (3, 3))
        self.assertEqual(output.homography.dtype, np.float64)
        np.testing.assert_allclose(output.detected_corners, order_quad_points(quad))
        np.testing.assert_allclose(
            output.expanded_corners,
            expand_quad_margin(quad, cfg.safe_margin_fraction, image.shape[:2]),
        )
        self.assertTrue(output.quad_validation.is_valid, msg=output.quad_validation.reasons)
        self.assertTrue(output.cropping_complete)
        self.assertTrue(output.perspective_valid)
        self.assertFalse(output.margin_clipped)

        direct_crop, direct_h, info = perspective_crop_with_homography(
            image, output.expanded_corners
        )
        self.assertIsNotNone(direct_crop)
        self.assertIsNotNone(direct_h)
        assert direct_crop is not None and direct_h is not None
        np.testing.assert_array_equal(output.cropped_image, direct_crop)
        np.testing.assert_allclose(output.homography, direct_h)
        self.assertEqual(info["dst_width"], output.cropped_image.shape[1])
        self.assertEqual(info["dst_height"], output.cropped_image.shape[0])
        self.assertIsNotNone(info["homography_cond"])

        legacy_crop = crop_from_detection(image, detection, cfg)
        self.assertIsNotNone(legacy_crop)
        assert legacy_crop is not None
        np.testing.assert_array_equal(legacy_crop, output.cropped_image)

    def test_margin_clipping_is_detected(self) -> None:
        cfg = Settings()
        image = np.zeros((1000, 1000, 3), dtype=np.uint8)
        quad = np.asarray(
            [[5.0, 5.0], [900.0, 5.0], [900.0, 900.0], [5.0, 900.0]],
            dtype=np.float32,
        )
        output = crop_with_metadata(image, _detection(quad), cfg)
        self.assertTrue(output.margin_clipped)
        self.assertIsNotNone(output.cropped_image)
        self.assertTrue(output.cropping_complete)

    def test_failed_detection_returns_empty_metadata(self) -> None:
        output = crop_with_metadata(
            self._image(), DetectionResult(success=False, method="none"), Settings()
        )
        self.assertIsNone(output.cropped_image)
        self.assertIsNone(output.homography)
        self.assertFalse(output.cropping_complete)
        self.assertFalse(output.perspective_valid)


def _synthetic_calibration(
    width_px: float,
    height_px: float,
    *,
    crop_shape: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(source_corners, H, crop)`` with exact grid pixel dimensions."""

    corners = np.asarray(
        [
            [123.0, 77.0],
            [123.0 + width_px, 77.0],
            [123.0 + width_px, 77.0 + height_px],
            [123.0, 77.0 + height_px],
        ],
        dtype=np.float64,
    )
    dst = np.asarray(
        [
            [0.0, 0.0],
            [width_px, 0.0],
            [width_px, height_px],
            [0.0, height_px],
        ],
        dtype=np.float64,
    )
    matrix, cond = compute_homography_matrix(corners, dst)
    assert matrix is not None and cond is not None
    if crop_shape is None:
        crop_shape = (int(round(height_px)), int(round(width_px)), 3)
    crop = np.zeros(crop_shape, dtype=np.uint8)
    return corners, matrix, crop


class CalibrationTests(unittest.TestCase):
    def test_exact_200_ppi_grid_and_low_resolution_warning(self) -> None:
        corners, matrix, crop = _synthetic_calibration(1400.0, 1800.0)
        result = calibrate_from_crop(
            crop,
            matrix,
            corners,
            Settings(),
            image_id="sv_00_test",
            category_name="53 M",
            size_microns=53,
        )
        calibration = result.calibration

        self.assertEqual(result.image_id, "sv_00_test")
        self.assertEqual(result.category_name, "53 M")
        self.assertEqual(result.output_dimensions, {"width": 1400, "height": 1800})
        self.assertAlmostEqual(calibration["pixels_per_inch"], 200.0, places=4)
        self.assertAlmostEqual(calibration["pixels_per_inch_x"], 200.0, places=4)
        self.assertAlmostEqual(calibration["pixels_per_inch_y"], 200.0, places=4)
        self.assertAlmostEqual(
            calibration["pixels_per_mm_x"], 200.0 / MM_PER_INCH, places=4
        )
        self.assertAlmostEqual(calibration["microns_per_pixel"], 127.0, places=4)
        self.assertAlmostEqual(
            calibration["microns_per_pixel_x"], MICRONS_PER_INCH / 200.0, places=4
        )
        self.assertEqual(calibration["orientation"], "portrait")
        self.assertAlmostEqual(
            calibration["nonuniform_scaling_fraction"], 0.0, places=4
        )
        self.assertTrue(calibration["low_resolution_warning"])
        self.assertAlmostEqual(
            calibration["pixels_per_smallest_particle"], 53.0 / 127.0, places=4
        )
        self.assertEqual(calibration["smallest_particle_microns"], 53.0)
        self.assertIn(
            "low_spatial_resolution_53um_below_nyquist_2px",
            calibration["warnings"],
        )
        self.assertEqual(calibration["calibration_status"], "warning")
        self.assertLess(calibration["calibration_confidence"], 1.0)
        self.assertFalse(calibration["intrinsic_undistortion_applied"])

        self.assertEqual(result.detected_corners["TL"], [123.0, 77.0])
        self.assertIsNotNone(result.homography["matrix"])
        self.assertEqual(len(result.homography["matrix"]), 3)
        self.assertIsNotNone(result.homography["cond"])
        payload = result.as_dict()
        for key in (
            "image_id",
            "category_name",
            "size_microns",
            "grid",
            "detected_corners",
            "homography",
            "output_dimensions",
            "calibration",
        ):
            self.assertIn(key, payload)

    def test_high_resolution_grid_has_no_low_resolution_warning(self) -> None:
        corners, matrix, crop = _synthetic_calibration(
            8400.0, 10800.0, crop_shape=(108, 84, 3)
        )
        result = calibrate_from_crop(crop, matrix, corners, Settings())
        calibration = result.calibration

        self.assertAlmostEqual(calibration["pixels_per_inch"], 1200.0, places=4)
        self.assertAlmostEqual(
            calibration["microns_per_pixel"], 25400.0 / 1200.0, places=4
        )
        self.assertGreater(calibration["pixels_per_smallest_particle"], 2.0)
        self.assertFalse(calibration["low_resolution_warning"])
        self.assertEqual(calibration["calibration_status"], "ok")
        self.assertEqual(calibration["warnings"], [])
        self.assertEqual(calibration["orientation"], "portrait")

    def test_rotated_landscape_grid_uses_orientation_aware_spans(self) -> None:
        corners, matrix, crop = _synthetic_calibration(1800.0, 1400.0)
        result = calibrate_from_crop(crop, matrix, corners, Settings())
        calibration = result.calibration

        self.assertEqual(calibration["orientation"], "landscape")
        # 9 inches across, 7 inches down after the 90-degree rotation.
        self.assertAlmostEqual(calibration["pixels_per_inch_x"], 1800.0 / 9.0, places=4)
        self.assertAlmostEqual(calibration["pixels_per_inch_y"], 1400.0 / 7.0, places=4)
        self.assertAlmostEqual(calibration["pixels_per_inch"], 200.0, places=4)
        self.assertAlmostEqual(calibration["microns_per_pixel"], 127.0, places=4)

    def test_safe_margin_does_not_bias_pixels_per_inch(self) -> None:
        image = np.zeros((2800, 2000, 3), dtype=np.uint8)
        quad = np.asarray(
            [[300.0, 400.0], [1700.0, 400.0], [1700.0, 2200.0], [300.0, 2200.0]],
            dtype=np.float32,
        )
        detection = _detection(quad)

        cfg_no_margin = Settings().with_overrides(safe_margin_fraction=0.0)
        no_margin = crop_with_metadata(image, detection, cfg_no_margin)
        result_no_margin = calibrate_from_crop(no_margin, cfg=cfg_no_margin)

        cfg_margin = Settings().with_overrides(safe_margin_fraction=0.20)
        with_margin = crop_with_metadata(image, detection, cfg_margin)
        self.assertFalse(with_margin.margin_clipped)
        result_margin = calibrate_from_crop(with_margin, cfg=cfg_margin)

        self.assertAlmostEqual(
            result_margin.calibration["pixels_per_inch"],
            result_no_margin.calibration["pixels_per_inch"],
            delta=0.5,
        )
        self.assertAlmostEqual(
            result_margin.calibration["microns_per_pixel"], 127.0, delta=0.5
        )

    def test_nonuniform_scaling_triggers_warning(self) -> None:
        # 200 PPI across (7 in) but 180 PPI down (9 in).
        corners, matrix, crop = _synthetic_calibration(1400.0, 1620.0)
        result = calibrate_from_crop(crop, matrix, corners, Settings())
        calibration = result.calibration

        self.assertAlmostEqual(calibration["pixels_per_inch_x"], 200.0, places=4)
        self.assertAlmostEqual(calibration["pixels_per_inch_y"], 180.0, places=4)
        self.assertAlmostEqual(
            calibration["nonuniform_scaling_fraction"], 0.1, places=4
        )
        self.assertIn("nonuniform_scaling_warning", calibration["warnings"])
        self.assertEqual(calibration["calibration_status"], "warning")

    def test_missing_homography_fails_gracefully(self) -> None:
        result = calibrate_from_crop(np.zeros((10, 10, 3), np.uint8), None, None)
        calibration = result.calibration
        self.assertEqual(calibration["calibration_status"], "failed")
        self.assertEqual(calibration["calibration_confidence"], 0.0)
        self.assertIn("invalid_homography", calibration["warnings"])
        self.assertIsNone(result.homography["matrix"])

    def test_undistort_hook_noop_and_active_paths(self) -> None:
        image = np.full((40, 50, 3), 100, dtype=np.uint8)

        same, applied = undistort_with_intrinsics(image)
        self.assertFalse(applied)
        self.assertIs(same, image)

        camera_matrix = np.asarray(
            [[60.0, 0.0, 25.0], [0.0, 60.0, 20.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros(5, dtype=np.float64)
        undistorted, applied = undistort_with_intrinsics(
            image, camera_matrix, dist_coeffs
        )
        self.assertTrue(applied)
        self.assertEqual(undistorted.shape, image.shape)
        self.assertEqual(undistorted.dtype, image.dtype)

    def test_write_calibration_json_schema_and_summary(self) -> None:
        corners_ok, matrix_ok, crop_ok = _synthetic_calibration(
            8400.0, 10800.0, crop_shape=(108, 84, 3)
        )
        ok_record = calibrate_from_crop(crop_ok, matrix_ok, corners_ok, Settings())

        corners_warn, matrix_warn, crop_warn = _synthetic_calibration(1400.0, 1800.0)
        warn_record = calibrate_from_crop(
            crop_warn, matrix_warn, corners_warn, Settings()
        )

        failed_record = calibrate_from_crop(
            np.zeros((10, 10, 3), np.uint8), None, None
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            returned = write_calibration_json(
                [ok_record, warn_record, failed_record], path
            )
            self.assertEqual(returned, path)
            self.assertTrue(path.exists())
            data = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(data["total_images"], 3)
            self.assertEqual(data["calibrated_count"], 2)
            self.assertEqual(data["warning_count"], 1)
            self.assertEqual(data["failed_count"], 1)
            self.assertEqual(data["summary"]["total_images"], 3)
            self.assertEqual(data["summary"]["calibrated_count"], 2)
            self.assertEqual(len(data["images"]), 3)
            self.assertAlmostEqual(
                data["mean_pixels_per_inch"], (1200.0 + 200.0) / 2.0, places=4
            )
            self.assertAlmostEqual(data["min_pixels_per_inch"], 200.0, places=4)
            self.assertAlmostEqual(data["max_pixels_per_inch"], 1200.0, places=4)
            self.assertAlmostEqual(
                data["mean_microns_per_pixel"],
                (25400.0 / 1200.0 + 127.0) / 2.0,
                places=4,
            )
            self.assertAlmostEqual(
                data["min_microns_per_pixel"], 25400.0 / 1200.0, places=4
            )
            self.assertAlmostEqual(
                data["max_microns_per_pixel"], 127.0, places=4
            )

            image_record = data["images"][0]
            for key in (
                "image_id",
                "category_name",
                "size_microns",
                "grid",
                "detected_corners",
                "homography",
                "output_dimensions",
                "calibration",
            ):
                self.assertIn(key, image_record)
            self.assertEqual(
                set(image_record["detected_corners"]), {"TL", "TR", "BR", "BL"}
            )
            self.assertEqual(set(image_record["homography"]), {"matrix", "cond"})
            self.assertEqual(
                image_record["calibration"]["orientation"], "portrait"
            )
            # Atomic writer leaves only the target file behind.
            self.assertEqual(
                sorted(item.name for item in Path(tmp).iterdir()),
                ["calibration.json"],
            )

            no_aggregate = Path(tmp) / "calibration_records.json"
            write_calibration_json([ok_record], no_aggregate, aggregate=False)
            raw_data = json.loads(no_aggregate.read_text(encoding="utf-8"))
            self.assertNotIn("total_images", raw_data)
            self.assertEqual(len(raw_data["images"]), 1)


if __name__ == "__main__":
    unittest.main()
