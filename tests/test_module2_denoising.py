"""Unit tests for Module 2.3 denoising (src/enhancement/denoising.py)."""

from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

from src.enhancement.config import DenoisingConfig
from src.enhancement.denoising import (
    SUPPORTED_METHODS,
    compare_denoising_methods,
    denoise_image,
)
from src.enhancement.models import DenoiseResult

_HEIGHT = 140
_WIDTH = 170
_BASE_BGR = np.array([150.0, 166.0, 182.0])


def _sand_texture(seed: int = 3) -> np.ndarray:
    """Smooth sand background with 2 px dark grains (detail to preserve)."""

    rng = np.random.default_rng(seed)
    image = _BASE_BGR.reshape(1, 1, 3) + rng.normal(
        0.0, 8.0, size=(_HEIGHT, _WIDTH, 3)
    )
    image = np.clip(image, 0, 255).astype(np.uint8)
    for _ in range(40):
        x = int(rng.integers(0, _WIDTH - 3))
        y = int(rng.integers(0, _HEIGHT - 3))
        cv2.rectangle(image, (x, y), (x + 2, y + 2), (90, 100, 110), -1)
    return image


def _gaussian_noisy(seed: int = 5, sigma: float = 14.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = _sand_texture(seed).astype(np.float32) + rng.normal(
        0.0, sigma, size=(_HEIGHT, _WIDTH, 3)
    )
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _salt_and_pepper(seed: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = _sand_texture(seed + 1)
    salt = rng.random((_HEIGHT, _WIDTH)) < 0.03
    pepper = rng.random((_HEIGHT, _WIDTH)) < 0.03
    image[salt] = 255
    image[pepper] = 0
    return image


def _two_pixel_grains() -> np.ndarray:
    """Alternating 2 px vertical stripes: a harsh 1-2 px boundary stress test."""

    image = np.full((_HEIGHT, _WIDTH, 3), 160, dtype=np.uint8)
    for x in range(0, _WIDTH, 4):
        image[:, x : x + 2] = (80, 90, 100)
    return image


class DenoiseResultTests(unittest.TestCase):
    def test_bilateral_is_default_and_reduces_noise(self) -> None:
        image = _gaussian_noisy()
        cfg = DenoisingConfig()

        result = denoise_image(image, cfg)

        self.assertIsInstance(result, DenoiseResult)
        self.assertEqual(result.method, "bilateral")
        self.assertEqual(result.image.shape, image.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertTrue(np.isfinite(result.image.astype(np.float32)).all())
        self.assertGreater(result.noise_level_before, 0.0)
        self.assertLess(result.noise_level_after, result.noise_level_before)
        self.assertGreater(result.edge_retention, 0.0)
        self.assertLessEqual(result.edge_retention, 1.0)
        self.assertEqual(result.params["bilateral_d"], cfg.bilateral_d)

    def test_bilateral_preserves_two_pixel_grain_edges(self) -> None:
        image = _two_pixel_grains()

        bilateral = denoise_image(image, DenoisingConfig(), method="bilateral")
        gaussian = denoise_image(
            image, DenoisingConfig(gaussian_ksize=5, gaussian_sigma=1.0), method="gaussian"
        )

        self.assertGreater(bilateral.edge_retention, 0.9)
        self.assertGreater(bilateral.edge_retention, gaussian.edge_retention)

    def test_gaussian_method_branch(self) -> None:
        image = _gaussian_noisy()
        cfg = DenoisingConfig(gaussian_ksize=3, gaussian_sigma=0.65)

        result = denoise_image(image, cfg, method="gaussian")

        self.assertEqual(result.method, "gaussian")
        self.assertEqual(result.image.shape, image.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertLess(result.noise_level_after, result.noise_level_before)
        self.assertEqual(result.params["gaussian_ksize"], 3)

    def test_even_ksizes_are_normalized_to_odd(self) -> None:
        image = _gaussian_noisy()
        result = denoise_image(
            image, DenoisingConfig(gaussian_ksize=4, median_ksize=4), method="gaussian"
        )
        self.assertEqual(result.params["gaussian_ksize"], 5)
        median = denoise_image(
            image, DenoisingConfig(median_ksize=4), method="median"
        )
        self.assertEqual(median.params["median_ksize"], 5)

    def test_median_method_removes_salt_and_pepper(self) -> None:
        image = _salt_and_pepper()

        result = denoise_image(image, DenoisingConfig(median_ksize=3), method="median")

        self.assertEqual(result.method, "median")
        self.assertLess(result.noise_level_after, result.noise_level_before)
        self.assertLess(
            float(np.mean(result.image == 255)), float(np.mean(image == 255))
        )
        self.assertLess(
            float(np.mean(result.image == 0)), float(np.mean(image == 0))
        )

    def test_nlm_method_branch_color(self) -> None:
        image = _gaussian_noisy()
        cfg = DenoisingConfig(nlm_h=10.0, nlm_h_color=10.0)

        result = denoise_image(image, cfg, method="nlm")

        self.assertEqual(result.method, "nlm")
        self.assertEqual(result.image.shape, image.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertLess(result.noise_level_after, result.noise_level_before)
        self.assertEqual(result.params["nlm_template_window"], 7)

    def test_nlm_method_branch_grayscale(self) -> None:
        gray = cv2.cvtColor(_gaussian_noisy(), cv2.COLOR_BGR2GRAY)
        result = denoise_image(gray, DenoisingConfig(nlm_h=10.0), method="nlm")

        self.assertEqual(result.image.shape, gray.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertLess(result.noise_level_after, result.noise_level_before)

    def test_none_method_is_identity_copy(self) -> None:
        image = _gaussian_noisy()
        result = denoise_image(image, DenoisingConfig(), method="none")

        self.assertEqual(result.method, "none")
        self.assertTrue(np.array_equal(result.image, image))
        self.assertFalse(np.shares_memory(result.image, image))
        self.assertAlmostEqual(result.noise_level_after, result.noise_level_before)
        self.assertEqual(result.edge_retention, 1.0)

    def test_method_argument_overrides_config(self) -> None:
        image = _gaussian_noisy()
        result = denoise_image(image, DenoisingConfig(method="bilateral"), method="none")
        self.assertEqual(result.method, "none")

    def test_compare_denoising_methods_covers_every_branch(self) -> None:
        image = _gaussian_noisy()
        cfg = DenoisingConfig(nlm_h=10.0, nlm_h_color=10.0)

        comparison = compare_denoising_methods(image, cfg)

        self.assertEqual(set(comparison), set(SUPPORTED_METHODS))
        self.assertEqual(
            list(comparison), ["bilateral", "gaussian", "median", "nlm", "none"]
        )
        for name, result in comparison.items():
            self.assertIsInstance(result, DenoiseResult)
            self.assertEqual(result.method, name)
            self.assertEqual(result.image.shape, image.shape)
            self.assertEqual(result.image.dtype, np.uint8)
            self.assertTrue(np.isfinite(result.image.astype(np.float32)).all())

    def test_grayscale_and_single_channel_shape_preserved(self) -> None:
        gray = cv2.cvtColor(_gaussian_noisy(), cv2.COLOR_BGR2GRAY)
        for method in SUPPORTED_METHODS:
            result = denoise_image(
                gray, DenoisingConfig(nlm_h=10.0), method=method
            )
            self.assertEqual(result.image.shape, gray.shape)

        single = gray[:, :, None]
        result = denoise_image(single, DenoisingConfig(), method="gaussian")
        self.assertEqual(result.image.shape, single.shape)

    def test_empty_image_is_handled_safely(self) -> None:
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        result = denoise_image(empty, DenoisingConfig())

        self.assertEqual(result.image.shape, empty.shape)
        self.assertEqual(result.noise_level_before, 0.0)
        self.assertEqual(result.noise_level_after, 0.0)
        self.assertEqual(result.edge_retention, 1.0)

    def test_input_is_not_mutated(self) -> None:
        image = _gaussian_noisy()
        snapshot = image.copy()
        for method in SUPPORTED_METHODS:
            denoise_image(image, DenoisingConfig(nlm_h=10.0), method)
        self.assertTrue(np.array_equal(image, snapshot))

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            denoise_image(_gaussian_noisy(), DenoisingConfig(), method="magic")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            denoise_image(None, DenoisingConfig())  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            denoise_image(np.zeros((10, 10, 4), dtype=np.uint8), DenoisingConfig())

    def test_result_as_dict_is_json_serialisable(self) -> None:
        result = denoise_image(_gaussian_noisy(), DenoisingConfig())
        payload = result.as_dict()
        json.dumps(payload)
        self.assertEqual(payload["method"], "bilateral")
        self.assertIn("edge_retention", payload)


if __name__ == "__main__":
    unittest.main()
