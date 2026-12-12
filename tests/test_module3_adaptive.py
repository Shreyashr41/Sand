"""Unit tests for Module 3 adaptive thresholding candidates."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.segmentation.adaptive_segmentation import (
    run_adaptive_segmentation,
    segment_adaptive_gaussian,
    segment_adaptive_mean,
)
from src.segmentation.config import AdaptiveThresholdConfig

_HEIGHT = 200
_WIDTH = 240
_CENTERS = ((40, 40), (110, 50), (190, 45), (55, 140), (135, 150), (205, 135))
_RADIUS = 12


def _uneven_scene(
    polarity: str = "dark_on_light",
    *,
    noise_sigma: float = 2.0,
    seed: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0.0, 1.0, _WIDTH, dtype=np.float32)[None, :]
    ramp = np.repeat(ramp, _HEIGHT, axis=0)

    if polarity == "dark_on_light":
        background = 132.0 + 100.0 * ramp
        grain = np.full((_HEIGHT, _WIDTH), 42.0, dtype=np.float32)
    elif polarity == "light_on_dark":
        background = 32.0 + 95.0 * ramp
        grain = np.clip(background + 100.0, 0, 255)
    else:  # pragma: no cover - defensive
        raise ValueError(polarity)

    image = np.repeat(background[:, :, None], 3, axis=2)
    image += rng.normal(0.0, noise_sigma, size=image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    ground_truth = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)

    for cx, cy in _CENTERS:
        colour = int(round(float(grain[cy, cx])))
        cv2.circle(image, (cx, cy), _RADIUS, (colour, colour, colour), -1)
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


class AdaptiveIlluminationTests(unittest.TestCase):
    def test_gaussian_handles_uneven_illumination_dark_on_light(self) -> None:
        image, ground_truth = _uneven_scene("dark_on_light")
        cfg = AdaptiveThresholdConfig(
            block_size=41, c_gaussian=10.0, polarity="auto"
        )

        result = segment_adaptive_gaussian(image, cfg)

        self.assertEqual(result.method_name, "adaptive_gaussian")
        self.assertEqual(result.family, "adaptive")
        self.assertEqual(result.polarity, "dark_on_light")
        self.assertGreaterEqual(result.processing_time_ms, 0.0)
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        self.assertEqual(result.params["channel"], "gray")

        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.65)
        self.assertGreater(precision, 0.6)

    def test_gaussian_handles_uneven_illumination_light_on_dark(self) -> None:
        image, ground_truth = _uneven_scene("light_on_dark")
        cfg = AdaptiveThresholdConfig(
            block_size=41, c_gaussian=10.0, polarity="auto"
        )

        result = segment_adaptive_gaussian(image, cfg)

        self.assertEqual(result.polarity, "light_on_dark")
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.65)
        self.assertGreater(precision, 0.6)

    def test_mean_handles_uneven_illumination_dark_on_light(self) -> None:
        image, ground_truth = _uneven_scene("dark_on_light")
        cfg = AdaptiveThresholdConfig(block_size=41, c_mean=11.0, polarity="auto")

        result = segment_adaptive_mean(image, cfg)

        self.assertEqual(result.method_name, "adaptive_mean")
        self.assertEqual(result.family, "adaptive")
        self.assertEqual(result.polarity, "dark_on_light")
        _assert_binary_mask(self, result.mask, (_HEIGHT, _WIDTH))
        recall, precision = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.6)
        self.assertGreater(precision, 0.55)

    def test_explicit_polarity_is_honoured(self) -> None:
        image, ground_truth = _uneven_scene("dark_on_light")
        cfg = AdaptiveThresholdConfig(
            block_size=41,
            c_gaussian=10.0,
            polarity="dark_on_light",
            use_background_guard=False,
        )

        result = segment_adaptive_gaussian(image, cfg)

        self.assertEqual(result.polarity, "dark_on_light")
        recall, _ = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.6)

    def test_block_size_is_clamped_odd_and_inside_image(self) -> None:
        image, _ = _uneven_scene()
        cfg = AdaptiveThresholdConfig(block_size=1000, c_gaussian=8.0)

        result = segment_adaptive_gaussian(image, cfg)

        block = int(result.params["block_size"])
        self.assertGreaterEqual(block, 3)
        self.assertEqual(block % 2, 1)
        self.assertLessEqual(block, min(_HEIGHT, _WIDTH))


class AdaptiveBackgroundGuardTests(unittest.TestCase):
    def _flat_patch(self, sigma: float, seed: int = 11) -> np.ndarray:
        rng = np.random.default_rng(seed)
        base = np.full((96, 96, 3), 205.0, dtype=np.float32)
        base += rng.normal(0.0, sigma, size=base.shape)
        return np.clip(base, 0, 255).astype(np.uint8)

    def test_guard_suppresses_speckle_on_flat_noisy_background(self) -> None:
        # Noise sigma is deliberately larger than the adaptive C so that the
        # unguarded mask contains visible speckle for the guard to remove.
        image = self._flat_patch(8.0)
        guarded_cfg = AdaptiveThresholdConfig(
            block_size=31,
            c_gaussian=5.0,
            polarity="dark_on_light",
            use_background_guard=True,
            background_guard_sigma=2.2,
        )
        unguarded_cfg = AdaptiveThresholdConfig(
            block_size=31,
            c_gaussian=5.0,
            polarity="dark_on_light",
            use_background_guard=False,
        )

        guarded = segment_adaptive_gaussian(image, guarded_cfg)
        unguarded = segment_adaptive_gaussian(image, unguarded_cfg)

        guarded_fraction = float(np.count_nonzero(guarded.mask)) / guarded.mask.size
        unguarded_fraction = (
            float(np.count_nonzero(unguarded.mask)) / unguarded.mask.size
        )

        _assert_binary_mask(self, guarded.mask, (96, 96))
        self.assertEqual(
            bool(guarded.params["background_guard_applied"]), True
        )
        self.assertEqual(
            bool(unguarded.params["background_guard_applied"]), False
        )
        self.assertGreater(unguarded_fraction, 0.0)
        self.assertLess(guarded_fraction, unguarded_fraction)
        self.assertLess(guarded_fraction, 0.02)

    def test_guard_on_constant_flat_patch_returns_empty_mask(self) -> None:
        image = np.full((80, 90, 3), 190, dtype=np.uint8)
        cfg = AdaptiveThresholdConfig(block_size=31, c_mean=8.0)

        result = segment_adaptive_mean(image, cfg)

        _assert_binary_mask(self, result.mask, (80, 90))
        self.assertEqual(int(np.count_nonzero(result.mask)), 0)

    def test_guard_does_not_erase_high_contrast_grains(self) -> None:
        image, ground_truth = _uneven_scene("dark_on_light")
        cfg = AdaptiveThresholdConfig(
            block_size=41,
            c_gaussian=10.0,
            use_background_guard=True,
            background_guard_sigma=2.2,
        )

        result = segment_adaptive_gaussian(image, cfg)

        recall, _ = _overlap(result.mask, ground_truth)
        self.assertGreater(recall, 0.6)


class AdaptiveRunTests(unittest.TestCase):
    def test_run_respects_enable_flags(self) -> None:
        image, _ = _uneven_scene()

        defaults = run_adaptive_segmentation(image, AdaptiveThresholdConfig())
        self.assertEqual(
            [result.method_name for result in defaults], ["adaptive_gaussian"]
        )

        both = run_adaptive_segmentation(
            image,
            AdaptiveThresholdConfig(enable_mean=True, enable_gaussian=True),
        )
        self.assertEqual(
            [result.method_name for result in both],
            ["adaptive_mean", "adaptive_gaussian"],
        )

        none = run_adaptive_segmentation(
            image,
            AdaptiveThresholdConfig(enable_mean=False, enable_gaussian=False),
        )
        self.assertEqual(none, [])


if __name__ == "__main__":
    unittest.main()
