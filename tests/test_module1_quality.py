"""Module 1 Step 4 tests: image quality assessment package and QC integration."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.config import Settings, load_settings
from src.models import DetectionResult
from src.quality import (
    BlurMetrics,
    ExposureMetrics,
    ImageQualityReport,
    assess_blur,
    assess_exposure,
    assess_image_quality,
)
from src.quality_control import evaluate_quality, evaluate_quality_detailed

_WIDTH = 700
_HEIGHT = 900
# BGR saturated sand tint: HSV S/V sit above the sand thresholds.
_BASE_BGR = np.array([150.0, 166.0, 182.0])


def _textured(
    seed: int = 3,
    mean: tuple[float, float, float] | None = None,
    std: float = 14.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = _BASE_BGR if mean is None else np.asarray(mean, dtype=np.float64)
    noise = rng.normal(0.0, std, size=(_HEIGHT, _WIDTH, 3))
    return np.clip(base.reshape(1, 1, 3) + noise, 0, 255).astype(np.uint8)


def _detection(
    confidence: float = 0.95,
    *,
    success: bool = True,
) -> DetectionResult:
    quad = np.asarray(
        [[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32
    )
    return DetectionResult(
        success=success,
        method="crosshair_quad",
        quad=quad if success else None,
        confidence=confidence,
        aspect_ratio=9.0 / 7.0,
    )


class BlurAssessmentTests(unittest.TestCase):
    def test_sharp_texture_beats_gaussian_blur(self) -> None:
        sharp_image = _textured()
        blurred_image = cv2.GaussianBlur(sharp_image, (21, 21), 0)

        sharp = assess_blur(sharp_image)
        blurred = assess_blur(blurred_image)

        self.assertIsInstance(sharp, BlurMetrics)
        self.assertFalse(sharp.is_blurry)
        self.assertTrue(blurred.is_blurry)
        self.assertGreater(sharp.laplacian_variance, blurred.laplacian_variance)
        self.assertGreater(sharp.gradient_sharpness, blurred.gradient_sharpness)
        self.assertAlmostEqual(sharp.threshold, 8.0)

    def test_accepts_grayscale_and_degenerate_inputs(self) -> None:
        gray = cv2.cvtColor(_textured(), cv2.COLOR_BGR2GRAY)
        metrics = assess_blur(gray)
        self.assertFalse(metrics.is_blurry)
        self.assertGreater(metrics.laplacian_variance, 8.0)

        empty = assess_blur(np.empty((0, 0, 3), dtype=np.uint8))
        self.assertTrue(empty.is_blurry)
        self.assertEqual(empty.laplacian_variance, 0.0)
        self.assertAlmostEqual(empty.threshold, 8.0)


class ExposureAssessmentTests(unittest.TestCase):
    def test_balanced_texture_is_well_exposed(self) -> None:
        metrics = assess_exposure(_textured())
        self.assertIsInstance(metrics, ExposureMetrics)
        self.assertFalse(metrics.is_underexposed)
        self.assertFalse(metrics.is_overexposed)
        self.assertFalse(metrics.is_low_contrast)
        self.assertGreater(metrics.mean_brightness, 40.0)
        self.assertLess(metrics.mean_brightness, 235.0)
        self.assertGreater(metrics.contrast_std, 8.0)

    def test_dark_crop_is_underexposed(self) -> None:
        dark = _textured(seed=5, mean=(20.0, 20.0, 20.0), std=8.0)
        metrics = assess_exposure(dark)
        self.assertTrue(metrics.is_underexposed)
        self.assertFalse(metrics.is_overexposed)

    def test_bright_crop_is_overexposed(self) -> None:
        bright = _textured(seed=6, mean=(250.0, 250.0, 250.0), std=6.0)
        metrics = assess_exposure(bright)
        self.assertTrue(metrics.is_overexposed)
        self.assertFalse(metrics.is_underexposed)

    def test_flat_mid_gray_is_low_contrast(self) -> None:
        flat = np.full((_HEIGHT, _WIDTH, 3), 128, dtype=np.uint8)
        metrics = assess_exposure(flat)
        self.assertTrue(metrics.is_low_contrast)
        self.assertFalse(metrics.is_underexposed)
        self.assertFalse(metrics.is_overexposed)

    def test_near_white_matches_colour_and_grayscale_definitions(self) -> None:
        white = np.full((_HEIGHT, _WIDTH, 3), 255, dtype=np.uint8)
        self.assertAlmostEqual(assess_exposure(white).near_white_fraction, 1.0)

        gray_white = np.full((_HEIGHT, _WIDTH), 220, dtype=np.uint8)
        self.assertAlmostEqual(assess_exposure(gray_white).near_white_fraction, 1.0)

        sand = np.full((_HEIGHT, _WIDTH, 3), _BASE_BGR.astype(np.uint8), dtype=np.uint8)
        self.assertAlmostEqual(assess_exposure(sand).near_white_fraction, 0.0)


class ImageQualityReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_settings()
        self.good = _textured()
        self.detection = _detection()

    def test_acceptable_textured_sand_passes(self) -> None:
        report = assess_image_quality(self.good, self.detection, self.cfg)

        self.assertIsInstance(report, ImageQualityReport)
        self.assertTrue(report.is_acceptable, msg=report.reasons)
        self.assertEqual(report.status, "accepted")
        self.assertEqual(report.reasons, [])
        self.assertTrue(report.dimensions_valid)
        self.assertTrue(report.has_sand)
        self.assertTrue(report.marker_confidence_valid)
        self.assertTrue(report.perspective_valid)
        self.assertTrue(report.cropping_complete)
        self.assertFalse(report.is_blurry)
        self.assertFalse(report.is_low_contrast)
        self.assertTrue(report.sand_fraction > self.cfg.min_sand_fraction)
        self.assertAlmostEqual(report.aspect_ratio, 9.0 / 7.0, places=3)
        self.assertAlmostEqual(report.normalized_aspect_ratio, 9.0 / 7.0, places=3)
        self.assertEqual(report.sharpness, report.laplacian_variance)
        self.assertGreater(report.brightness, 40.0)
        self.assertLess(report.brightness, 235.0)

    def test_blurred_crop_fails(self) -> None:
        blurred = cv2.GaussianBlur(self.good, (21, 21), 0)
        report = assess_image_quality(blurred, self.detection, self.cfg)

        self.assertFalse(report.is_acceptable)
        self.assertIn("blurry_image", report.reasons)
        self.assertEqual(report.status, "review")

    def test_underexposed_crop_fails(self) -> None:
        dark = _textured(seed=8, mean=(20.0, 20.0, 20.0), std=8.0)
        report = assess_image_quality(dark, self.detection, self.cfg)

        self.assertIn("underexposed", report.reasons)
        self.assertTrue(report.is_underexposed)
        self.assertFalse(report.is_acceptable)

    def test_overexposed_crop_fails(self) -> None:
        bright = _textured(seed=9, mean=(250.0, 250.0, 250.0), std=6.0)
        report = assess_image_quality(bright, self.detection, self.cfg)

        self.assertIn("overexposed", report.reasons)
        self.assertTrue(report.is_overexposed)
        self.assertFalse(report.is_acceptable)

    def test_low_contrast_crop_fails(self) -> None:
        flat = np.full((_HEIGHT, _WIDTH, 3), _BASE_BGR.astype(np.uint8), dtype=np.uint8)
        report = assess_image_quality(flat, self.detection, self.cfg)

        self.assertIn("low_contrast", report.reasons)
        self.assertTrue(report.is_low_contrast)
        self.assertFalse(report.is_acceptable)

    def test_low_marker_confidence_fails(self) -> None:
        report = assess_image_quality(self.good, _detection(0.20), self.cfg)

        self.assertEqual(report.reasons, ["low_confidence"])
        self.assertFalse(report.is_acceptable)
        self.assertFalse(report.marker_confidence_valid)
        self.assertAlmostEqual(report.marker_confidence, 0.20)

    def test_invalid_perspective_fails(self) -> None:
        report = assess_image_quality(
            self.good,
            self.detection,
            self.cfg,
            perspective_valid=False,
        )

        self.assertEqual(report.reasons, ["invalid_perspective"])
        self.assertFalse(report.is_acceptable)
        self.assertFalse(report.perspective_valid)

    def test_incomplete_crop_fails(self) -> None:
        report = assess_image_quality(
            self.good,
            self.detection,
            self.cfg,
            cropping_complete=False,
        )

        self.assertEqual(report.reasons, ["incomplete_crop"])
        self.assertFalse(report.is_acceptable)
        self.assertFalse(report.cropping_complete)

    def test_crop_output_flags_are_extracted(self) -> None:
        crop_output = SimpleNamespace(perspective_valid=False, cropping_complete=True)
        report = assess_image_quality(
            self.good,
            self.detection,
            self.cfg,
            crop_output=crop_output,
        )
        self.assertIn("invalid_perspective", report.reasons)

        override = assess_image_quality(
            self.good,
            self.detection,
            self.cfg,
            crop_output=crop_output,
            perspective_valid=True,
        )
        self.assertEqual(override.reasons, [])

    def test_missing_crop_reports_detection_and_crop_failure(self) -> None:
        failed_detection = _detection(success=False)
        report = assess_image_quality(None, failed_detection, self.cfg)

        self.assertEqual(report.reasons, ["detection_failed", "crop_failed"])
        self.assertEqual(report.width, 0)
        self.assertEqual(report.height, 0)
        self.assertFalse(report.dimensions_valid)
        self.assertEqual(report.status, "review")

        no_detection = assess_image_quality(None, None, self.cfg)
        self.assertEqual(no_detection.reasons, ["crop_failed"])

    def test_crop_too_small_is_reported(self) -> None:
        tiny = np.zeros((1, 5, 3), dtype=np.uint8)
        report = assess_image_quality(tiny, self.detection, self.cfg)

        self.assertEqual(report.reasons, ["crop_too_small"])
        self.assertFalse(report.dimensions_valid)
        self.assertFalse(report.is_acceptable)

    def test_report_as_dict_is_json_serialisable(self) -> None:
        report = assess_image_quality(self.good, self.detection, self.cfg)
        payload = report.as_dict()
        json.dumps(payload)
        self.assertEqual(payload["status"], "accepted")
        self.assertEqual(payload["reasons"], [])


class QualityControlIntegrationTests(unittest.TestCase):
    def test_evaluate_quality_matches_detailed_report(self) -> None:
        cfg = load_settings()
        crop = _textured()
        detection = _detection()

        legacy = evaluate_quality(crop, detection, cfg)
        report = assess_image_quality(crop, detection, cfg)
        detailed = evaluate_quality_detailed(crop, detection, cfg)

        self.assertIsInstance(detailed, ImageQualityReport)
        self.assertEqual(legacy, report.to_quality_metrics())
        self.assertEqual(detailed.reasons, report.reasons)
        self.assertEqual(detailed.status, report.status)

    def test_settings_defaults_keep_phase1_flat_crop_acceptable(self) -> None:
        cfg = Settings()
        self.assertFalse(cfg.quality.blur_detection)
        self.assertFalse(cfg.quality.exposure_detection)
        self.assertFalse(cfg.quality.contrast_detection)

        flat = np.full((_HEIGHT, _WIDTH, 3), _BASE_BGR.astype(np.uint8), dtype=np.uint8)
        legacy = evaluate_quality(flat, _detection(), cfg)

        self.assertTrue(legacy.is_acceptable, msg=legacy.reasons)
        self.assertNotIn("blurry_image", legacy.reasons)
        self.assertNotIn("low_contrast", legacy.reasons)

        # Omitting cfg loads config/settings.yaml, where all gates are enabled.
        yaml_report = assess_image_quality(flat, _detection())
        self.assertIn("blurry_image", yaml_report.reasons)
        self.assertIn("low_contrast", yaml_report.reasons)

    def test_load_settings_enables_every_gate(self) -> None:
        cfg = load_settings()
        self.assertTrue(cfg.quality.blur_detection)
        self.assertTrue(cfg.quality.exposure_detection)
        self.assertTrue(cfg.quality.contrast_detection)


if __name__ == "__main__":
    unittest.main()
