"""Unit tests for SandVision Module 2.6 grid suppression."""

from __future__ import annotations

import numpy as np
import pytest

from src.enhancement.config import GridDetectionConfig, GridSuppressionConfig
from src.enhancement.grid_detection import detect_grid
from src.enhancement.grid_suppression import (
    compare_suppression_methods,
    render_suppression_debug_overlay,
    suppress_grid,
)
from tests.test_module2_grid_detection import _make_synthetic_grid_image


@pytest.mark.parametrize(
    "method",
    [
        "soft_suppression",
        "local_background",
        "inpaint_telea",
        "inpaint_ns",
        "directional_filter",
    ],
)
def test_suppress_grid_all_methods_preserve_shape_and_reduce_grid(method: str) -> None:
    img, y_lines, x_lines = _make_synthetic_grid_image()
    gd_cfg = GridDetectionConfig(
        morph_kernel_length_px=91,
        line_half_width_px=3,
        max_line_half_width_px=5,
        particle_blob_min_width_px=13,
    )
    gd = detect_grid(img, gd_cfg)

    gs_cfg = GridSuppressionConfig(method=method, soft_strength=0.75, protect_particles=True)
    res = suppress_grid(img, gd, gs_cfg)

    assert res.suppressed_image.shape == img.shape
    assert res.suppressed_image.dtype == np.uint8
    assert res.minimal_enhanced_image.shape == img.shape
    assert np.array_equal(res.minimal_enhanced_image, img)
    assert 0.0 < res.modified_fraction < 0.18

    # Unobstructed line pixels should become noticeably brighter (closer to ~180 paper).
    eff = res.effective_mask > 0
    assert np.any(eff)
    before_mean = float(img[eff].mean())
    after_mean = float(res.suppressed_image[eff].mean())
    assert after_mean > before_mean + 35.0

    # Protected amber grain at intersection (y_lines[4], x_lines[3]) must remain intact.
    cy, cx = int(round(y_lines[4])), int(round(x_lines[3]))
    assert np.allclose(res.suppressed_image[cy, cx], img[cy, cx], atol=2)

    # Fine 2x2 grain inside cell must remain intact.
    gy, gx = int(y_lines[2] + 35), int(x_lines[2] + 35)
    assert np.array_equal(res.suppressed_image[gy : gy + 2, gx : gx + 2], img[gy : gy + 2, gx : gx + 2])


def test_compare_suppression_methods_and_debug_overlay() -> None:
    img, _, _ = _make_synthetic_grid_image(height=360, width=280)
    gd = detect_grid(
        img,
        GridDetectionConfig(morph_kernel_length_px=51, line_half_width_px=3, particle_blob_min_width_px=13),
    )
    variants = compare_suppression_methods(img, gd, GridSuppressionConfig())
    assert set(variants.keys()) == {
        "inpaint_telea",
        "inpaint_ns",
        "directional_filter",
        "local_background",
        "soft_suppression",
    }
    overlay = render_suppression_debug_overlay(img, variants["soft_suppression"].suppressed_image, variants["soft_suppression"])
    assert overlay.ndim == 3
    assert overlay.shape[2] == 3
    assert overlay.dtype == np.uint8
