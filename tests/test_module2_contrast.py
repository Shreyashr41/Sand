"""Unit tests for Module 2.4 contrast enhancement (src/enhancement/contrast.py)."""

from __future__ import annotations

import json
import unittest

import cv2
import numpy as np

from src.enhancement.config import ContrastConfig
from src.enhancement.contrast import SUPPORTED_METHODS, enhance_contrast
from src.enhancement.models import ContrastResult

_HEIGHT = 160
_WIDTH = 200
_BASE_BGR = np.array([150.0, 166.0, 182.0])


def _low_contrast_sand(seed: int = 2) -> np.ndarray:
    """Low-contrast sand with 2 px grains so detail retention is exercised."""

    rng = np.random.default_rng(seed)
    image = _BASE_BGR.reshape(1, 1, 3) + rng.normal(
        0.0, 3.0, size=(_HEIGHT, _WIDTH, 3)
    )
    image = np.clip(image, 0, 255).astype(np.uint8)
    for _ in range(60):
        x = int(rng.integers(0, _WIDTH - 3))
        y = int(rng.integers(0, _HEIGHT - 3))
        cv2.rectangle(image, (x, y), (x + 2, y + 2), (125, 140, 155), -1)
    return image


class ContrastResultTests(unittest.TestCase):
    def test_clahe_is_default_and_increases_contrast(self) -> None:
        image = _low_contrast_sand()
        cfg = ContrastConfig()

        result = enhance_contrast(image, cfg)

        self.assertIsInstance(result, ContrastResult)
        self.assertEqual(result.method, "clahe")
        self.assertEqual(result.image_bgr.shape, image.shape)
        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertTrue(np.isfinite(result.image_bgr.astype(np.float32)).all())
        self.assertIsNotNone(result.image_gray)
        self.assertEqual(result.image_gray.shape, image.shape[:2])
        self.assertEqual(result.image_gray.dtype, np.uint8)
        self.assertGreater(result.contrast_std_after, result.contrast_std_before)
        self.assertGreaterEqual(result.clipped_fraction, 0.0)
        self.assertLess(result.clipped_fraction, 0.1)
        self.assertEqual(result.params["clahe_tile_grid_size"], [8, 8])

    def test_clahe_preserves_chromaticity(self) -> None:
        image = _low_contrast_sand()

        result = enhance_contrast(image, ContrastConfig(), method="clahe")

        before_ratio = float(image[:, :, 1].mean()) / max(float(image[:, :, 0].mean()), 1.0)
        after_ratio = float(result.image_bgr[:, :, 1].mean()) / max(
            float(result.image_bgr[:, :, 0].mean()), 1.0
        )
        self.assertAlmostEqual(before_ratio, after_ratio, places=2)

    def test_produce_grayscale_false_returns_none(self) -> None:
        result = enhance_contrast(
            _low_contrast_sand(), ContrastConfig(produce_grayscale=False)
        )
        self.assertIsNone(result.image_gray)

    def test_adaptive_hist_method_branch(self) -> None:
        image = _low_contrast_sand()

        result = enhance_contrast(image, ContrastConfig(), method="adaptive_hist")

        self.assertEqual(result.method, "adaptive_hist")
        self.assertEqual(result.image_bgr.shape, image.shape)
        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertGreater(result.contrast_std_after, result.contrast_std_before)
        self.assertLess(result.clipped_fraction, 0.1)

    def test_gamma_method_branch_and_identity_gamma(self) -> None:
        image = _low_contrast_sand()

        shifted = enhance_contrast(image, ContrastConfig(gamma=1.6), method="gamma")
        self.assertEqual(shifted.method, "gamma")
        self.assertEqual(shifted.image_bgr.shape, image.shape)
        self.assertEqual(shifted.image_bgr.dtype, np.uint8)
        self.assertFalse(np.array_equal(shifted.image_bgr, image))

        identity = enhance_contrast(image, ContrastConfig(gamma=1.0), method="gamma")
        self.assertTrue(np.array_equal(identity.image_bgr, image))

    def test_gamma_out_of_range_is_clamped(self) -> None:
        result = enhance_contrast(
            _low_contrast_sand(), ContrastConfig(gamma=0.0), method="gamma"
        )
        self.assertEqual(result.params["gamma"], 0.05)
        self.assertEqual(result.image_bgr.dtype, np.uint8)

    def test_lab_method_stretches_and_enhances(self) -> None:
        image = _low_contrast_sand()
        cfg = ContrastConfig(clip_percentiles=(0.5, 99.5), lab_l_weight=0.65)

        result = enhance_contrast(image, cfg, method="lab")

        self.assertEqual(result.method, "lab")
        self.assertEqual(result.image_bgr.shape, image.shape)
        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertGreater(result.contrast_std_after, result.contrast_std_before * 2.0)
        self.assertLess(result.clipped_fraction, 0.1)
        self.assertEqual(result.params["clip_percentiles"], [0.5, 99.5])

    def test_none_method_is_identity_copy(self) -> None:
        image = _low_contrast_sand()
        result = enhance_contrast(image, ContrastConfig(), method="none")

        self.assertEqual(result.method, "none")
        self.assertTrue(np.array_equal(result.image_bgr, image))
        self.assertFalse(np.shares_memory(result.image_bgr, image))
        self.assertAlmostEqual(result.contrast_std_after, result.contrast_std_before)
        self.assertEqual(result.clipped_fraction, 0.0)

    def test_method_argument_overrides_config(self) -> None:
        image = _low_contrast_sand()
        result = enhance_contrast(image, ContrastConfig(method="lab"), method="none")
        self.assertEqual(result.method, "none")

    def test_grayscale_input_produces_bgr_and_gray_output(self) -> None:
        gray = cv2.cvtColor(_low_contrast_sand(), cv2.COLOR_BGR2GRAY)

        result = enhance_contrast(gray, ContrastConfig(), method="clahe")

        self.assertEqual(result.image_bgr.shape, (_HEIGHT, _WIDTH, 3))
        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertIsNotNone(result.image_gray)
        self.assertEqual(result.image_gray.shape, gray.shape)

    def test_single_channel_3d_input(self) -> None:
        gray = cv2.cvtColor(_low_contrast_sand(), cv2.COLOR_BGR2GRAY)[:, :, None]
        result = enhance_contrast(gray, ContrastConfig(), method="clahe")
        self.assertEqual(result.image_bgr.shape, (_HEIGHT, _WIDTH, 3))

    def test_every_supported_method_returns_valid_output(self) -> None:
        image = _low_contrast_sand()
        cfg = ContrastConfig(gamma=1.6)

        for method in SUPPORTED_METHODS:
            result = enhance_contrast(image, cfg, method=method)
            self.assertEqual(result.method, method)
            self.assertEqual(result.image_bgr.shape, image.shape)
            self.assertEqual(result.image_bgr.dtype, np.uint8)
            self.assertIsNotNone(result.image_gray)
            self.assertGreaterEqual(result.clipped_fraction, 0.0)
            self.assertLessEqual(result.clipped_fraction, 1.0)
            self.assertTrue(np.isfinite(result.contrast_std_after))

    def test_empty_image_is_handled_safely(self) -> None:
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        result = enhance_contrast(empty, ContrastConfig())

        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertEqual(result.image_bgr.size, 0)
        self.assertEqual(result.contrast_std_before, 0.0)
        self.assertEqual(result.contrast_std_after, 0.0)
        self.assertEqual(result.clipped_fraction, 0.0)

    def test_input_is_not_mutated(self) -> None:
        image = _low_contrast_sand()
        snapshot = image.copy()
        for method in SUPPORTED_METHODS:
            enhance_contrast(image, ContrastConfig(gamma=1.6), method)
        self.assertTrue(np.array_equal(image, snapshot))

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            enhance_contrast(_low_contrast_sand(), ContrastConfig(), method="magic")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            enhance_contrast(None, ContrastConfig())  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            enhance_contrast(np.zeros((10, 10, 5), dtype=np.uint8), ContrastConfig())

    def test_result_as_dict_is_json_serialisable(self) -> None:
        result = enhance_contrast(_low_contrast_sand(), ContrastConfig())
        payload = result.as_dict()
        json.dumps(payload)
        self.assertEqual(payload["method"], "clahe")
        self.assertIn("clipped_fraction", payload)


if __name__ == "__main__":
    unittest.main()
