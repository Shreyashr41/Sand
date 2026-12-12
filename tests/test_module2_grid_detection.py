"""Unit tests for SandVision Module 2.5 grid detection."""

from __future__ import annotations

import numpy as np

from src.enhancement.config import GridDetectionConfig
from src.enhancement.grid_detection import detect_grid, render_grid_debug_overlay


def _make_synthetic_grid_image(
    height: int = 720,
    width: int = 560,
    *,
    cols: int = 7,
    rows: int = 9,
    margin_frac: float = 0.015,
    bow_px: float = 4.0,
    with_particles: bool = True,
) -> tuple[np.ndarray, list[float], list[float]]:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Mild uneven paper illumination around gray ~190.
    bg = 192.0 - 18.0 * (yy / height) - 10.0 * (xx / width)
    img = np.stack([bg - 4.0, bg, bg + 3.0], axis=2)

    mh = margin_frac * height
    mw = margin_frac * width
    y_lines = np.linspace(mh + 4.0, height - 1 - mh - 4.0, rows + 1)
    x_lines = np.linspace(mw + 4.0, width - 1 - mw - 4.0, cols + 1)

    xs_norm = (xx / max(1, width - 1)) - 0.5
    ys_norm = (yy / max(1, height - 1)) - 0.5

    for idx, yc in enumerate(y_lines):
        # Slight barrel bow across width.
        curve = yc + (bow_px if idx % 2 == 0 else -bow_px * 0.5) * (1.0 - 4.0 * xs_norm[0, :] ** 2)
        dist = np.abs(yy - curve[None, :])
        mask = dist <= 2.5
        img[mask] = np.array([70.0, 72.0, 74.0], dtype=np.float32)

    for idx, xc in enumerate(x_lines):
        curve = xc + (bow_px * 0.5) * (1.0 - 4.0 * ys_norm[:, 0] ** 2)
        dist = np.abs(xx - curve[:, None])
        mask = dist <= 2.5
        img[mask] = np.array([70.0, 72.0, 74.0], dtype=np.float32)

    if with_particles:
        # Large amber grain sitting right on an interior grid intersection.
        cy, cx = int(round(y_lines[4])), int(round(x_lines[3]))
        grain_mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= 16.0**2
        img[grain_mask] = np.array([45.0, 95.0, 155.0], dtype=np.float32)

        # Fine 2x2 dark grains inside cells away from grid lines.
        for gy, gx in [(int(y_lines[2] + 35), int(x_lines[2] + 35)), (int(y_lines[6] + 25), int(x_lines[4] + 28))]:
            img[gy : gy + 2, gx : gx + 2] = np.array([60.0, 62.0, 65.0], dtype=np.float32)

    return np.clip(img, 0, 255).astype(np.uint8), y_lines.tolist(), x_lines.tolist()


def test_detect_grid_finds_7x9_lines_and_protects_grain() -> None:
    img, y_lines, x_lines = _make_synthetic_grid_image()
    cfg = GridDetectionConfig(
        morph_kernel_length_px=91,
        line_half_width_px=3,
        max_line_half_width_px=5,
        particle_blob_min_width_px=13,
    )

    res = detect_grid(img, cfg)
    assert res.combined_mask.shape == img.shape[:2]
    assert res.horizontal_mask.dtype == np.uint8
    assert res.vertical_mask.dtype == np.uint8
    assert res.confidence_map.dtype == np.float32

    assert len(res.horizontal_positions) >= 8
    assert len(res.vertical_positions) >= 6
    assert res.overall_confidence >= 0.35
    assert 0.02 <= res.coverage_fraction <= 0.20

    # Grain center on intersection (y_lines[4], x_lines[3]) must be protected, not suppressed as grid.
    cy, cx = int(round(y_lines[4])), int(round(x_lines[3]))
    assert res.particle_protection_mask[cy, cx] > 0
    assert res.combined_mask[cy, cx] == 0

    # Fine 2x2 grain inside cell must not be flagged as grid.
    gy, gx = int(y_lines[2] + 35), int(x_lines[2] + 35)
    assert res.combined_mask[gy, gx] == 0

    overlay = render_grid_debug_overlay(img, res)
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8


def test_detect_grid_without_geometry_prior() -> None:
    img, _, _ = _make_synthetic_grid_image(cols=3, rows=4, margin_frac=0.12, with_particles=False)
    cfg = GridDetectionConfig(use_geometry_prior=False, morph_kernel_length_px=71, line_half_width_px=3)
    res = detect_grid(img, cfg)
    assert len(res.horizontal_positions) >= 4
    assert len(res.vertical_positions) >= 3
    assert res.overall_confidence > 0.35


def test_detect_grid_blank_image_returns_low_confidence() -> None:
    blank = np.full((320, 260, 3), 195, dtype=np.uint8)
    res = detect_grid(blank, GridDetectionConfig())
    assert len(res.horizontal_positions) == 0
    assert len(res.vertical_positions) == 0
    assert res.overall_confidence == 0.0
    assert res.coverage_fraction == 0.0
