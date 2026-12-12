"""Unit tests for Module 3 colour analysis and colour-based segmentation."""

from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

from src.segmentation.color_analysis import (
    analyze_sample_colors,
    segment_color_based,
)
from src.segmentation.config import ColorSegmentationConfig

_HEIGHT = 200
_WIDTH = 240
_CENTERS = ((45, 45), (115, 55), (190, 45), (65, 140), (145, 150), (205, 135))
_RADIUS = 13


def _draw_scene(
    background_bgr: tuple[int, int, int],
    grain_colours: list[tuple[int, int, int]],
    *,
    noise_sigma: float = 1.2,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image = np.full((_HEIGHT, _WIDTH, 3), background_bgr, dtype=np.float32)
    if noise_sigma > 0:
        image += rng.normal(0.0, noise_sigma, size=image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    ground_truth = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)

    for index, (cx, cy) in enumerate(_CENTERS):
        colour = grain_colours[index % len(grain_colours)]
        cv2.circle(image, (cx, cy), _RADIUS, colour, -1)
        cv2.circle(ground_truth, (cx, cy), _RADIUS, 255, -1)

    return image, ground_truth


def _overlap(mask: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    predicted = mask > 0
    truth = ground_truth > 0
    intersection = float(np.count_nonzero(predicted & truth))
    recall = intersection / max(float(np.count_nonzero(truth)), 1.0)
    precision = intersection / max(float(np.count_nonzero(predicted)), 1.0)
    return recall, precision


def _assert_binary_mask(
    testcase: unittest.TestCase, mask: np.ndarray, shape: tuple[int, int]
) -> None:
    testcase.assertEqual(mask.dtype, np.uint8)
    testcase.assertEqual(mask.ndim, 2)
    testcase.assertEqual(mask.shape, shape)
    testcase.assertTrue(set(np.unique(mask).tolist()).issubset({0, 255}))


class ColorSegmentationTests(unittest.TestCase):
    def test_warm_brown_sand_on_off_white_background(self) -> None:
        image, ground_truth = _draw_scene(
            (238, 242, 246), [(60, 105, 160)]
        )
        cfg = ColorSegmentationConfig()

        result = segment_color_based(image, cfg)

        self.assertEqual(result.method_name, "color")
        self.assertEqual(result.family, "color")
        self.assertEqual(result.polarity, "dark_on_light")
        self.assertGreaterEqual(result.processing_time_ms, 0.0)
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))

        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

        self.assertIn("bg_lab", result.params)
        self.assertIn("bg_hsv", result.params)
        self.assertIn("bg_bgr", result.params)
        self.assertEqual(len(result.params["bg_lab"]), 3)
        self.assertGreater(float(result.params["foreground_fraction"]), 0.0)

    def test_pale_quartz_and_dark_mineral_grains(self) -> None:
        image, ground_truth = _draw_scene(
            (200, 202, 205),
            [(252, 250, 246), (42, 38, 34)],
        )
        cfg = ColorSegmentationConfig()

        result = segment_color_based(image, cfg)

        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.8)
        self.assertGreater(precision, 0.8)

        # Both polarities of deviation should be represented.
        truth = ground_truth > 0
        self.assertGreater(float(np.count_nonzero(result.mask[truth])), 0.5)
        self.assertIn(result.polarity, {"dark_on_light", "light_on_dark"})

    def test_blue_grains_on_white_without_hardcoded_sand_colour(self) -> None:
        image, ground_truth = _draw_scene(
            (245, 245, 245), [(205, 70, 30)]
        )
        cfg = ColorSegmentationConfig()

        result = segment_color_based(image, cfg)

        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_red_grains_on_grey(self) -> None:
        image, ground_truth = _draw_scene(
            (165, 165, 165), [(40, 40, 210)]
        )
        cfg = ColorSegmentationConfig()

        result = segment_color_based(image, cfg)

        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_explicit_lab_range_captures_low_contrast_colour(self) -> None:
        # Slightly warm grains on neutral grey: too subtle for the automatic
        # thresholds, but a lab_b* range should isolate them.
        image, ground_truth = _draw_scene(
            (200, 200, 200), [(192, 195, 200)], noise_sigma=0.0
        )

        automatic = segment_color_based(image, ColorSegmentationConfig())
        automatic_recall, _ = _overlap(automatic.mask, ground_truth)
        self.assertLess(automatic_recall, 0.5)

        custom = segment_color_based(
            image, ColorSegmentationConfig(lab_b_range=(0.5, 12.0))
        )

        self.assertTrue(bool(custom.params["explicit_range_override"]))
        self.assertIn("lab_b_range", custom.params["explicit_ranges_applied"])
        _assert_binary_mask(self, custom.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(custom.mask, ground_truth)
        self.assertGreater(recall, 0.8)
        self.assertGreater(precision, 0.8)

    def test_explicit_hsv_range_selects_blue_grains(self) -> None:
        image, ground_truth = _draw_scene(
            (245, 245, 245), [(205, 70, 30)]
        )
        cfg = ColorSegmentationConfig(
            hsv_hue_range=(100, 135), hsv_sat_range=(90, 255)
        )

        result = segment_color_based(image, cfg)

        self.assertTrue(bool(result.params["explicit_range_override"]))
        self.assertEqual(
            result.params["explicit_ranges_applied"]["hsv_hue_range"],
            [100.0, 135.0],
        )
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_explicit_rgb_range_selects_dark_mineral_grains(self) -> None:
        image, ground_truth = _draw_scene(
            (210, 210, 210), [(50, 55, 60)]
        )
        cfg = ColorSegmentationConfig(rgb_range=(0, 120))

        result = segment_color_based(image, cfg)

        self.assertTrue(bool(result.params["explicit_range_override"]))
        self.assertIn("rgb_range", result.params["explicit_ranges_applied"])
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_result_params_are_json_serialisable(self) -> None:
        image, _ = _draw_scene((238, 242, 246), [(60, 105, 160)])
        result = segment_color_based(image, ColorSegmentationConfig())

        json.dumps(result.params)
        self.assertAlmostEqual(
            float(result.params["lab_delta_e_threshold"]), 25.0
        )


class SampleColorStatsTests(unittest.TestCase):
    def test_reports_robust_statistics_across_colour_spaces(self) -> None:
        image, _ = _draw_scene((238, 242, 246), [(60, 105, 160)])

        stats = analyze_sample_colors(image)

        self.assertEqual(stats["image_shape"], [_HEIGHT, _WIDTH])
        self.assertIn(stats["polarity"], {"dark_on_light", "light_on_dark"})
        for space in ("rgb", "hsv", "lab"):
            self.assertIn(space, stats)
            self.assertEqual(len(stats[space]["median"]), 3)
            self.assertEqual(len(stats[space]["p10"]), 3)
            self.assertEqual(len(stats[space]["p90"]), 3)

        self.assertGreaterEqual(float(stats["saturation_spread"]), 0.0)
        self.assertGreater(float(stats["b_warmth_spread"]), 0.0)
        self.assertGreaterEqual(float(stats["lab"]["chroma_median"]), 0.0)

        background = stats["background"]
        self.assertEqual(len(background["rgb_median"]), 3)
        self.assertEqual(len(background["hsv_median"]), 3)
        self.assertEqual(len(background["lab_median"]), 3)
        self.assertGreater(float(background["gray_median"]), 150.0)
        self.assertGreaterEqual(float(background["gray_mad_sigma"]), 0.0)

        sample = stats["sample"]
        self.assertGreater(float(sample["pixel_fraction"]), 0.0)
        self.assertLess(float(sample["pixel_fraction"]), 1.0)
        self.assertEqual(len(sample["rgb_median"]), 3)
        self.assertEqual(len(sample["lab_median"]), 3)

        # The mapping must be safe to dump to JSON without custom encoders.
        json.dumps(stats)

    def test_off_white_background_median_is_recovered(self) -> None:
        background_bgr = (230, 236, 242)
        image, _ = _draw_scene(background_bgr, [(70, 110, 150)])

        stats = analyze_sample_colors(image)
        rgb_median = stats["background"]["rgb_median"]

        self.assertAlmostEqual(rgb_median[0], background_bgr[2], delta=6.0)
        self.assertAlmostEqual(rgb_median[1], background_bgr[1], delta=6.0)
        self.assertAlmostEqual(rgb_median[2], background_bgr[0], delta=6.0)

    def test_does_not_assume_a_fixed_sand_colour(self) -> None:
        blue_image, _ = _draw_scene((245, 245, 245), [(205, 70, 30)])
        red_image, _ = _draw_scene((160, 160, 160), [(40, 40, 210)])

        blue_stats = analyze_sample_colors(blue_image)
        red_stats = analyze_sample_colors(red_image)

        # The extracted statistics must differ when the sample colour differs.
        self.assertNotEqual(
            blue_stats["sample"]["lab_median"], red_stats["sample"]["lab_median"]
        )
        self.assertGreaterEqual(float(blue_stats["saturation_spread"]), 0.0)
        self.assertGreaterEqual(float(red_stats["saturation_spread"]), 0.0)


if __name__ == "__main__":
    unittest.main()
