"""Unit tests for Module 2.2 illumination normalization (src/enhancement/illumination.py)."""

from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

from src.enhancement.config import IlluminationConfig
from src.enhancement.illumination import (
    SUPPORTED_METHODS,
    compare_illumination_methods,
    normalize_illumination,
)
from src.enhancement.models import IlluminationResult

_HEIGHT = 200
_WIDTH = 260
_BASE_BGR = np.array([150.0, 166.0, 182.0])


def _shaded_sand(seed: int = 4, noise_std: float = 7.0) -> np.ndarray:
    """Sand texture with a strong left-to-right + top-to-bottom shading ramp."""

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:_HEIGHT, 0:_WIDTH]
    shade = 0.55 + 0.55 * (xx / (_WIDTH - 1)) * (0.7 + 0.3 * (yy / (_HEIGHT - 1)))
    image = _BASE_BGR.reshape(1, 1, 3) * shade[:, :, None]
    image = image + rng.normal(0.0, noise_std, size=(_HEIGHT, _WIDTH, 3))
    image = np.clip(image, 0, 255).astype(np.uint8)
    # Dark particles must be excluded from the background estimate.
    for _ in range(80):
        x = int(rng.integers(0, _WIDTH - 3))
        y = int(rng.integers(0, _HEIGHT - 3))
        cv2.rectangle(image, (x, y), (x + 2, y + 2), (70, 80, 90), -1)
    return image


def _uniform_sand(seed: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = _BASE_BGR.reshape(1, 1, 3) + rng.normal(
        0.0, 6.0, size=(_HEIGHT, _WIDTH, 3)
    )
    return np.clip(image, 0, 255).astype(np.uint8)


def _region_mean(gray: np.ndarray, left: bool) -> float:
    half = gray.shape[1] // 2
    region = gray[:, : half // 2] if left else gray[:, -(half // 2) :]
    return float(region.mean())


class IlluminationResultTests(unittest.TestCase):
    def test_gaussian_preserves_shape_dtype_and_improves_uniformity(self) -> None:
        image = _shaded_sand()
        cfg = IlluminationConfig(gaussian_sigma=21.0, target_background_level=195.0)

        result = normalize_illumination(image, cfg)

        self.assertIsInstance(result, IlluminationResult)
        self.assertEqual(result.method, "gaussian")
        self.assertEqual(result.image.shape, image.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertTrue(np.isfinite(result.image.astype(np.float32)).all())
        self.assertIsNotNone(result.background_map)
        self.assertEqual(result.background_map.shape, image.shape)
        self.assertEqual(result.background_map.dtype, np.uint8)
        self.assertGreaterEqual(result.background_uniformity_before, 0.0)
        self.assertLessEqual(result.background_uniformity_before, 1.0)
        self.assertGreater(
            result.background_uniformity_after,
            result.background_uniformity_before,
        )
        self.assertIn("gaussian_sigma", result.params)

    def test_gaussian_flattens_left_right_shading_gradient(self) -> None:
        image = _shaded_sand()
        cfg = IlluminationConfig(gaussian_sigma=21.0)

        before_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        after_gray = cv2.cvtColor(
            normalize_illumination(image, cfg).image, cv2.COLOR_BGR2GRAY
        )

        before_ratio = _region_mean(before_gray, True) / _region_mean(before_gray, False)
        after_ratio = _region_mean(after_gray, True) / _region_mean(after_gray, False)
        self.assertLess(before_ratio, 0.7)
        self.assertLess(abs(np.log(after_ratio)), abs(np.log(before_ratio)))
        self.assertGreater(after_ratio, 0.9)

    def test_gaussian_does_not_blow_highlights(self) -> None:
        image = _shaded_sand()
        bright = image.copy()
        bright[10:30, 10:40] = 252
        cfg = IlluminationConfig(gaussian_sigma=21.0, target_background_level=195.0)

        result = normalize_illumination(bright, cfg)

        corr = result.image[10:30, 10:40]
        self.assertLess(float(corr.max()), 256)
        self.assertGreater(float(corr.mean()), 240.0)
        self.assertLess(float(np.mean(corr == 255)), 0.25)

    def test_morphological_method_branch(self) -> None:
        image = _shaded_sand()
        cfg = IlluminationConfig(morph_kernel_size=31, target_background_level=195.0)

        result = normalize_illumination(image, cfg, method="morphological")

        self.assertEqual(result.method, "morphological")
        self.assertEqual(result.image.shape, image.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertIsNotNone(result.background_map)
        self.assertGreater(
            result.background_uniformity_after,
            result.background_uniformity_before,
        )
        self.assertIn("morph_kernel_size", result.params)

    def test_clahe_l_method_branch(self) -> None:
        image = _shaded_sand()
        cfg = IlluminationConfig(clahe_clip_limit=1.4, clahe_tile_grid_size=(8, 8))

        result = normalize_illumination(image, cfg, method="clahe_l")

        self.assertEqual(result.method, "clahe_l")
        self.assertIsNone(result.background_map)
        self.assertEqual(result.image.shape, image.shape)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertGreaterEqual(result.background_uniformity_after, 0.0)
        self.assertLessEqual(result.background_uniformity_after, 1.0)
        self.assertEqual(result.params["clahe_tile_grid_size"], [8, 8])

    def test_none_method_is_identity_copy(self) -> None:
        image = _shaded_sand()
        result = normalize_illumination(image, IlluminationConfig(), method="none")

        self.assertEqual(result.method, "none")
        self.assertIsNone(result.background_map)
        self.assertTrue(np.array_equal(result.image, image))
        self.assertAlmostEqual(
            result.background_uniformity_after,
            result.background_uniformity_before,
        )
        self.assertFalse(np.shares_memory(result.image, image))

    def test_method_argument_overrides_config(self) -> None:
        image = _uniform_sand()
        cfg = IlluminationConfig(method="gaussian")

        result = normalize_illumination(image, cfg, method="none")

        self.assertEqual(result.method, "none")

    def test_config_method_is_used_by_default(self) -> None:
        image = _uniform_sand()
        result = normalize_illumination(image, IlluminationConfig(method="clahe_l"))
        self.assertEqual(result.method, "clahe_l")

    def test_compare_illumination_methods_covers_every_branch(self) -> None:
        image = _shaded_sand()
        cfg = IlluminationConfig(gaussian_sigma=21.0, morph_kernel_size=31)

        comparison = compare_illumination_methods(image, cfg)

        self.assertEqual(set(comparison), set(SUPPORTED_METHODS))
        self.assertEqual(
            list(comparison), ["gaussian", "morphological", "clahe_l", "none"]
        )
        for name, result in comparison.items():
            self.assertIsInstance(result, IlluminationResult)
            self.assertEqual(result.method, name)
            self.assertEqual(result.image.shape, image.shape)
            self.assertEqual(result.image.dtype, np.uint8)
            self.assertTrue(np.isfinite(result.image.astype(np.float32)).all())

    def test_grayscale_input_keeps_2d_shape(self) -> None:
        gray = cv2.cvtColor(_shaded_sand(), cv2.COLOR_BGR2GRAY)
        cfg = IlluminationConfig(gaussian_sigma=21.0)

        for method in SUPPORTED_METHODS:
            result = normalize_illumination(gray, cfg, method=method)
            self.assertEqual(result.image.shape, gray.shape)
            self.assertEqual(result.image.dtype, np.uint8)

    def test_single_channel_3d_input_keeps_shape(self) -> None:
        gray = cv2.cvtColor(_shaded_sand(), cv2.COLOR_BGR2GRAY)[:, :, None]
        result = normalize_illumination(gray, IlluminationConfig(), method="gaussian")
        self.assertEqual(result.image.shape, gray.shape)

    def test_empty_image_is_handled_safely(self) -> None:
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        result = normalize_illumination(empty, IlluminationConfig())

        self.assertEqual(result.image.shape, empty.shape)
        self.assertEqual(result.background_uniformity_before, 0.0)
        self.assertEqual(result.background_uniformity_after, 0.0)

    def test_input_is_not_mutated(self) -> None:
        image = _shaded_sand()
        snapshot = image.copy()
        for method in SUPPORTED_METHODS:
            normalize_illumination(image, IlluminationConfig(gaussian_sigma=21.0), method)
        self.assertTrue(np.array_equal(image, snapshot))

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            normalize_illumination(_uniform_sand(), IlluminationConfig(), method="magic")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            normalize_illumination(None, IlluminationConfig())  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            normalize_illumination(
                np.zeros((10, 10, 2), dtype=np.uint8), IlluminationConfig()
            )

    def test_result_as_dict_is_json_serialisable(self) -> None:
        result = normalize_illumination(_shaded_sand(), IlluminationConfig())
        payload = result.as_dict()
        json.dumps(payload)
        self.assertEqual(payload["method"], "gaussian")
        self.assertIn("background_uniformity_after", payload)


if __name__ == "__main__":
    unittest.main()
