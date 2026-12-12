"""SandVision Module 2 — Diagnostic overlays, 7-panel per-image comparisons, and category sheets."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .grid_detection import render_grid_debug_overlay
from .models import (
    EnhancedInputRecord,
    EnhancementQualityMetrics,
    GridDetectionResult,
    NormalizedImageBundle,
)


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return np.clip(img, 0, 255).astype(np.uint8)


def _fit_panel(
    img: np.ndarray,
    label: str,
    panel_w: int = 380,
    panel_h: int = 490,
) -> np.ndarray:
    bgr = _to_bgr(img)
    h, w = bgr.shape[:2]
    header_h = 34
    avail_h = max(32, panel_h - header_h)
    scale = min(float(panel_w) / float(max(1, w)), float(avail_h) / float(max(1, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)

    canvas = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
    canvas[:header_h, :] = np.array([38, 42, 48], dtype=np.uint8)
    cv2.putText(
        canvas,
        label[:42],
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    y0 = header_h + max(0, (avail_h - nh) // 2)
    x0 = max(0, (panel_w - nw) // 2)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(canvas, (0, 0), (panel_w - 1, panel_h - 1), (70, 76, 84), 1)
    return canvas


def render_per_image_comparison_sheet(
    record: EnhancedInputRecord,
    bundle: NormalizedImageBundle,
    grid_result: GridDetectionResult,
    metrics: EnhancementQualityMetrics,
    *,
    panel_w: int = 380,
    panel_h: int = 490,
    grid_overlay: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render an 8-slot (7 image stages + metrics card) 2x4 comparison sheet."""

    overlay = (
        grid_overlay
        if grid_overlay is not None
        else render_grid_debug_overlay(bundle.contrast_enhanced, grid_result)
    )

    p1 = _fit_panel(bundle.original_crop, "1. Original M1 Crop", panel_w, panel_h)
    p2 = _fit_panel(bundle.illumination_corrected, "2. Illumination Norm", panel_w, panel_h)
    p3 = _fit_panel(bundle.denoised, "3. Denoised", panel_w, panel_h)
    p4 = _fit_panel(bundle.contrast_enhanced, "4. Contrast Enhanced", panel_w, panel_h)
    p5 = _fit_panel(overlay, f"5. Grid Overlay (conf={grid_result.overall_confidence:.2f})", panel_w, panel_h)
    p6 = _fit_panel(bundle.grid_suppressed, "6. Grid Suppressed", panel_w, panel_h)
    p7 = _fit_panel(bundle.segmentation_ready, "7. Segmentation-Ready", panel_w, panel_h)

    card = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
    card[:34, :] = np.array([38, 42, 48], dtype=np.uint8)
    cv2.putText(
        card,
        "8. Quality & Calibration",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    lines = [
        f"Category: {record.category_name} ({record.size_microns or '?'} um)",
        f"File: {record.filename[:28]}",
        f"Size: {record.width}x{record.height} px",
        f"Scale: {record.microns_per_pixel:.2f} um/px",
        f"PPI: {record.pixels_per_inch:.2f} ({record.calibration_status})",
        f"Grid H/V: {len(grid_result.horizontal_positions)}/{len(grid_result.vertical_positions)}",
        f"Grid Conf: {metrics.grid_mask_confidence:.3f}",
        f"Coverage: {metrics.estimated_grid_coverage * 100:.2f}%",
        f"Modified: {metrics.percent_image_modified * 100:.2f}%",
        f"Edge Pres: {metrics.edge_preservation_score:.3f}",
        f"Grad Ret: {metrics.gradient_magnitude_retention:.3f}",
        f"NonGrid SSIM: {metrics.non_grid_ssim:.3f}",
        f"Status: {metrics.status.upper()}",
    ]
    y_cursor = 64
    for line in lines:
        color = (220, 228, 235)
        if line.startswith("Status:"):
            color = (
                (90, 220, 120)
                if metrics.status == "accepted"
                else (80, 200, 250)
                if metrics.status == "review"
                else (90, 90, 240)
            )
        cv2.putText(
            card,
            line,
            (14, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
        y_cursor += 30
    cv2.rectangle(card, (0, 0), (panel_w - 1, panel_h - 1), (70, 76, 84), 1)

    row1 = np.hstack([p1, p2, p3, p4])
    row2 = np.hstack([p5, p6, p7, card])
    return np.vstack([row1, row2])


def render_category_sample_row(
    record: EnhancedInputRecord,
    bundle: NormalizedImageBundle,
    grid_result: GridDetectionResult,
    metrics: EnhancementQualityMetrics,
    *,
    panel_w: int = 340,
    panel_h: int = 430,
    grid_overlay: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render a single compact 4-panel row for a category comparison sheet."""

    overlay = (
        grid_overlay
        if grid_overlay is not None
        else render_grid_debug_overlay(bundle.contrast_enhanced, grid_result)
    )
    c1 = _fit_panel(bundle.original_crop, f"{record.filename[:20]} | Orig", panel_w, panel_h)
    c2 = _fit_panel(bundle.contrast_enhanced, "Minimal Enhanced", panel_w, panel_h)
    c3 = _fit_panel(
        overlay,
        f"Grid (c={metrics.grid_mask_confidence:.2f}, H{len(grid_result.horizontal_positions)}/V{len(grid_result.vertical_positions)})",
        panel_w,
        panel_h,
    )
    c4 = _fit_panel(
        bundle.segmentation_ready,
        f"Ready (edge={metrics.edge_preservation_score:.2f}, {metrics.status})",
        panel_w,
        panel_h,
    )
    return np.hstack([c1, c2, c3, c4])


def render_category_sample_row_from_images(
    filename: str,
    original_crop: np.ndarray,
    minimal_enhanced: Optional[np.ndarray],
    grid_overlay: Optional[np.ndarray],
    segmentation_ready: np.ndarray,
    *,
    grid_confidence: float,
    h_lines: Optional[int],
    v_lines: Optional[int],
    edge_preservation_score: float,
    status: str,
    panel_w: int = 340,
    panel_h: int = 430,
) -> np.ndarray:
    """Render a 4-panel category row from already-saved stage images (used on --resume)."""

    min_img = minimal_enhanced if minimal_enhanced is not None else original_crop
    ov_img = grid_overlay if grid_overlay is not None else min_img
    hv_label = (
        f"H{h_lines}/V{v_lines}" if (h_lines is not None and v_lines is not None) else "7x9"
    )
    c1 = _fit_panel(original_crop, f"{filename[:20]} | Orig", panel_w, panel_h)
    c2 = _fit_panel(min_img, "Minimal Enhanced", panel_w, panel_h)
    c3 = _fit_panel(ov_img, f"Grid (c={grid_confidence:.2f}, {hv_label})", panel_w, panel_h)
    c4 = _fit_panel(segmentation_ready, f"Ready (edge={edge_preservation_score:.2f}, {status})", panel_w, panel_h)
    return np.hstack([c1, c2, c3, c4])


def assemble_category_comparison_sheet(
    category: str,
    rows: Sequence[np.ndarray],
    *,
    panel_w: int = 340,
) -> np.ndarray:
    """Stack pre-rendered category sample rows with a category banner."""

    if not rows:
        blank = np.full((200, 900, 3), 24, dtype=np.uint8)
        cv2.putText(
            blank,
            f"No samples available for category {category}",
            (30, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        return blank

    banner_w = rows[0].shape[1] if rows else panel_w * 4
    banner = np.full((46, banner_w, 3), 30, dtype=np.uint8)
    cv2.putText(
        banner,
        f"SandVision Module 2 Category Comparison — {category} ({len(rows)} samples)",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([banner, *rows])


def render_category_comparison_sheet(
    category: str,
    samples: Sequence[Tuple[EnhancedInputRecord, NormalizedImageBundle, GridDetectionResult, EnhancementQualityMetrics]],
    *,
    panel_w: int = 340,
    panel_h: int = 430,
) -> np.ndarray:
    """Render a multi-row category sheet comparing Original, Minimal, Grid Overlay, and Suppressed."""

    rows = [
        render_category_sample_row(
            record, bundle, grid_result, metrics, panel_w=panel_w, panel_h=panel_h
        )
        for record, bundle, grid_result, metrics in samples
    ]
    return assemble_category_comparison_sheet(category, rows, panel_w=panel_w)


__all__ = [
    "assemble_category_comparison_sheet",
    "render_category_comparison_sheet",
    "render_category_sample_row",
    "render_category_sample_row_from_images",
    "render_per_image_comparison_sheet",
]
