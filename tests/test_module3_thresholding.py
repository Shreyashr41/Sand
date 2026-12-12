"""Unit tests for Module 3 global thresholding candidates."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.segmentation.config import GlobalThresholdConfig
from src.segmentation.thresholding import (
    SUPPORTED_CHANNELS,
    detect_polarity,
    extract_threshold_channel,
    run_global_thresholding,
    segment_auto_threshold,
    segment_fixed,
    segment_otsu,
)

_HEIGHT = 180
_WIDTH = 220
_CENTERS = ((45, 45), (110, 55), (175, 45), (60, 130), (150, 135), (110, 105))
_RADIUS = 13


def _make_scene(
    polarity: str = "dark_on_light",
    *,
    noise_sigma: float = 0.0,
    blur_sigma: float = 0.0,
    seed: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if polarity == "dark_on_light":
        background, grain = 222.0, 48.0
    elif polarity == "light_on_dark":
        background, grain = 33.0, 212.0
    else:  # pragma: no cover - defensive
        raise ValueError(polarity)

    image = np.full((_HEIGHT, _WIDTH, 3), background, dtype=np.float32)
    if noise_sigma > 0:
        image += rng.normal(0.0, noise_sigma, size=image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)

    ground_truth = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    for cx, cy in _CENTERS:
        cv2.circle(image, (cx, cy), _RADIUS, (grain, grain, grain), -1)
        cv2.circle(ground_truth, (cx, cy), _RADIUS, 255, -1)

    if blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=blur_sigma)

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


class ChannelAndPolarityTests(unittest.TestCase):
    def test_all_supported_channels_are_uint8_2d(self) -> None:
        image, _ = _make_scene()
        for channel in SUPPORTED_CHANNELS:
            out = extract_threshold_channel(image, channel)
            self.assertEqual(out.dtype, np.uint8, msg=channel)
            self.assertEqual(out.ndim, 2, msg=channel)
            self.assertEqual(out.shape, (_HEIGHT, _WIDTH), msg=channel)

    def test_l_inv_or_dark_inverts_luminance(self) -> None:
        image, _ = _make_scene()
        gray = extract_threshold_channel(image, "gray")
        inverted = extract_threshold_channel(image, "l_inv_or_dark")

        # The bright background dominates, so inversion makes the mean darker.
        self.assertLess(float(inverted.mean()), float(gray.mean()))
        # Dark grains become bright in the inverted channel.
        self.assertGreater(float(inverted[45, 45]), float(inverted[5, 5]))

    def test_unknown_channel_raises(self) -> None:
        image, _ = _make_scene()
        with self.assertRaises(ValueError):
            extract_threshold_channel(image, "not_a_channel")

    def test_detect_dark_on_light(self) -> None:
        image, _ = _make_scene("dark_on_light")
        self.assertEqual(
            detect_polarity(extract_threshold_channel(image, "gray")),
            "dark_on_light",
        )

    def test_detect_light_on_dark(self) -> None:
        image, _ = _make_scene("light_on_dark")
        self.assertEqual(
            detect_polarity(extract_threshold_channel(image, "gray")),
            "light_on_dark",
        )

    def test_detect_handles_sparse_foreground(self) -> None:
        channel = np.full((120, 120), 225, dtype=np.uint8)
        channel[10:14, 10:14] = 35  # ~0.1 % very dark pixels
        self.assertEqual(detect_polarity(channel), "dark_on_light")


class GlobalOtsuTests(unittest.TestCase):
    def test_otsu_dark_on_light(self) -> None:
        image, ground_truth = _make_scene("dark_on_light")
        cfg = GlobalThresholdConfig(color_channel="l_inv_or_dark")

        result = segment_otsu(image, cfg)

        self.assertEqual(result.method_name, "otsu")
        self.assertEqual(result.family, "global")
        self.assertEqual(result.polarity, "dark_on_light")
        self.assertIsNotNone(result.threshold_value)
        self.assertGreaterEqual(result.processing_time_ms, 0.0)
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))

        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_otsu_light_on_dark(self) -> None:
        image, ground_truth = _make_scene("light_on_dark")
        cfg = GlobalThresholdConfig(color_channel="l_inv_or_dark")

        result = segment_otsu(image, cfg)

        self.assertEqual(result.polarity, "light_on_dark")
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_otsu_with_explicit_polarity(self) -> None:
        image, ground_truth = _make_scene("dark_on_light")
        cfg = GlobalThresholdConfig(
            color_channel="l_inv_or_dark", polarity="dark_on_light"
        )

        result = segment_otsu(image, cfg)

        self.assertEqual(result.polarity, "dark_on_light")
        recall, _ = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)

    def test_otsu_constant_channel_returns_empty_mask(self) -> None:
        image = np.full((40, 50, 3), 180, dtype=np.uint8)

        result = segment_otsu(image, GlobalThresholdConfig())

        _assert_binary_mask(self, result.mask, (40, 50))
        self.assertEqual(int(np.count_nonzero(result.mask)), 0)


class GlobalFixedAndAutoTests(unittest.TestCase):
    def test_fixed_threshold(self) -> None:
        image, ground_truth = _make_scene("dark_on_light")
        cfg = GlobalThresholdConfig(
            color_channel="l_inv_or_dark", fixed_threshold=140
        )

        result = segment_fixed(image, cfg)

        self.assertEqual(result.method_name, "fixed")
        self.assertEqual(result.family, "global")
        self.assertEqual(result.polarity, "dark_on_light")
        self.assertEqual(result.threshold_value, 140.0)
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_auto_threshold_dark_on_light(self) -> None:
        image, ground_truth = _make_scene("dark_on_light")
        cfg = GlobalThresholdConfig(color_channel="l_inv_or_dark")

        result = segment_auto_threshold(image, cfg)

        self.assertEqual(result.method_name, "auto_threshold")
        self.assertEqual(result.family, "global")
        self.assertEqual(result.polarity, "dark_on_light")
        self.assertIsNotNone(result.threshold_value)
        self.assertIn("background_median", result.params)
        self.assertIn("drop", result.params)
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_auto_threshold_light_on_dark(self) -> None:
        image, ground_truth = _make_scene("light_on_dark")
        cfg = GlobalThresholdConfig(color_channel="l_inv_or_dark")

        result = segment_auto_threshold(image, cfg)

        self.assertEqual(result.polarity, "light_on_dark")
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.85)
        self.assertGreater(precision, 0.85)

    def test_auto_threshold_uses_minimum_drop_on_flat_noise(self) -> None:
        rng = np.random.default_rng(9)
        image = np.clip(
            200.0 + rng.normal(0.0, 1.5, size=(60, 70, 3)), 0, 255
        ).astype(np.uint8)
        cfg = GlobalThresholdConfig(
            color_channel="gray", auto_sigma_k=3.4, auto_min_drop=16.0
        )

        result = segment_auto_threshold(image, cfg)

        self.assertGreaterEqual(float(result.params["drop"]), 16.0)


class GlobalRunAndRobustnessTests(unittest.TestCase):
    def test_run_global_thresholding_respects_enable_flags(self) -> None:
        image, _ = _make_scene()

        all_results = run_global_thresholding(image, GlobalThresholdConfig())
        self.assertEqual(
            [result.method_name for result in all_results],
            ["otsu", "fixed", "auto_threshold"],
        )

        some_results = run_global_thresholding(
            image,
            GlobalThresholdConfig(enable_otsu=False, enable_auto=False),
        )
        self.assertEqual([result.method_name for result in some_results], ["fixed"])

        none_results = run_global_thresholding(
            image,
            GlobalThresholdConfig(
                enable_otsu=False, enable_fixed=False, enable_auto=False
            ),
        )
        self.assertEqual(none_results, [])

    def test_noise_and_blur_resilience(self) -> None:
        image, ground_truth = _make_scene(
            "dark_on_light", noise_sigma=8.0, blur_sigma=1.6
        )
        cfg = GlobalThresholdConfig(color_channel="l_inv_or_dark")

        otsu = segment_otsu(image, cfg)
        auto = segment_auto_threshold(image, cfg)
        fixed = segment_fixed(
            image, GlobalThresholdConfig(color_channel="l_inv_or_dark", fixed_threshold=140)
        )

        for result in (otsu, auto, fixed):
            _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
            recall, precision = _overlap(result.mask, ground_truth)
            self.assertGreater(recall, 0.8, msg=result.method_name)
            # The background-deviation auto threshold intentionally keeps a
            # small blur halo around grains, so its precision floor is lower.
            precision_floor = 0.7 if result.method_name == "auto_threshold" else 0.8
            self.assertGreater(
                precision, precision_floor, msg=result.method_name
            )

    def test_every_global_method_returns_exact_binary_uint8(self) -> None:
        image, _ = _make_scene("light_on_dark")
        cfg = GlobalThresholdConfig(
            color_channel="min_bgr", polarity="light_on_dark"
        )

        for result in run_global_thresholding(image, cfg):
            _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
            self.assertEqual(result.mask.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
