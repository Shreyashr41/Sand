"""Module 3.8 — Overlays, background visualizations, candidate sheets & debug panels."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .models import (
    BackgroundEstimate,
    CandidateMaskResult,
    MaskRefinementResult,
    SegmentationInputRecord,
    SegmentationSelectionResult,
)


def _resize_fit(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    interp = cv2.INTER_AREA if img.shape[1] >= target_w else cv2.INTER_LINEAR
    return cv2.resize(img, (target_w, target_h), interpolation=interp)


def _label_tile(tile: np.ndarray, title: str, *, color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (24, 24, 24), -1)
    cv2.putText(
        out,
        title[:62],
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        1,
        cv2.LINE_AA,
    )
    return out


def render_foreground_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.42,
    uncertain_grid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render semi-transparent green foreground mask + magenta contours + amber grid uncertainty."""

    out = image_bgr.copy()
    fg = mask > 0
    if np.any(fg):
        tint = out.copy()
        tint[fg] = (40, 210, 60)
        cv2.addWeighted(tint, float(alpha), out, 1.0 - float(alpha), 0.0, dst=out)
        contours, _ = cv2.findContours(
            fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, (0, 190, 0), 1)

    if uncertain_grid_mask is not None and uncertain_grid_mask.shape[:2] == mask.shape[:2]:
        ug = uncertain_grid_mask > 0
        if np.any(ug):
            out[ug] = (
                0.55 * out[ug].astype(np.float32)
                + 0.45 * np.array([0, 180, 255], dtype=np.float32)
            ).astype(np.uint8)
    return out


def render_background_visualization(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    bg_estimate: Optional[BackgroundEstimate] = None,
) -> np.ndarray:
    """Visualize background-only pixels (foreground masked out) + illumination map side-by-side."""

    bg_only = image_bgr.copy()
    bg_only[mask > 0] = (35, 35, 45)
    if bg_estimate is None:
        return bg_only

    bg_heat = cv2.applyColorMap(bg_estimate.background_map, cv2.COLORMAP_VIRIDIS)
    h, w = image_bgr.shape[:2]
    tw = min(680, max(320, w // 3))
    th = max(180, int(round(h * (tw / float(max(1, w))))))
    left = _label_tile(_resize_fit(bg_only, tw, th), "Background Only (FG Masked)")
    right = _label_tile(
        _resize_fit(bg_heat, tw, th),
        f"Local BG Est (med={bg_estimate.bg_gray_median:.1f}, unif={bg_estimate.illumination_uniformity:.3f})",
    )
    return np.hstack([left, right])


def render_candidate_comparison(
    image_bgr: np.ndarray,
    candidates: Sequence[CandidateMaskResult],
    selection: SegmentationSelectionResult,
    refinement: Optional[MaskRefinementResult] = None,
) -> np.ndarray:
    """Render a tiled visual comparison of input, candidates, and final refined mask."""

    h, w = image_bgr.shape[:2]
    tw = 420
    th = max(200, int(round(h * (tw / float(max(1, w))))))

    eval_map = {e.method_name: e for e in selection.evaluations}
    tiles: List[np.ndarray] = [
        _label_tile(_resize_fit(image_bgr, tw, th), "Input (M2 Enhanced)"),
    ]

    for cand in candidates:
        ev = eval_map.get(cand.method_name)
        is_sel = selection.selected_method == cand.method_name
        fg_pct = ev.metrics.foreground_percentage if ev else 100.0 * float(np.mean(cand.mask > 0))
        score_txt = f"sc={ev.selection_score:.2f}" if ev else ""
        tag = "*SELECTED* " if is_sel else ("" if (ev and ev.passed_quality) else "[FAIL] ")
        col = (100, 255, 120) if is_sel else ((255, 255, 255) if (ev and ev.passed_quality) else (120, 120, 255))
        title = f"{tag}{cand.method_name} ({fg_pct:.1f}%, {score_txt})"
        tiles.append(_label_tile(_resize_fit(cand.mask, tw, th), title, color=col))

    if refinement is not None:
        final_overlay = render_foreground_overlay(
            image_bgr,
            refinement.refined_mask,
            uncertain_grid_mask=refinement.uncertain_grid_mask,
        )
        tiles.append(
            _label_tile(
                _resize_fit(final_overlay, tw, th),
                f"Refined Overlay ({selection.status.upper()})",
                color=(120, 255, 160) if selection.status == "accepted" else (120, 180, 255),
            )
        )
        tiles.append(
            _label_tile(
                _resize_fit(refinement.refined_mask, tw, th),
                f"Final Binary Mask (minA={refinement.min_component_area_px}px)",
            )
        )

    cols = 3 if len(tiles) <= 6 else 4
    while len(tiles) % cols != 0:
        tiles.append(np.zeros_like(tiles[0]))

    rows = [
        np.hstack(tiles[i : i + cols])
        for i in range(0, len(tiles), cols)
    ]
    return np.vstack(rows)


def render_per_image_comparison_sheet(
    record: SegmentationInputRecord,
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    refinement: MaskRefinementResult,
    selection: SegmentationSelectionResult,
    bg_estimate: Optional[BackgroundEstimate] = None,
) -> np.ndarray:
    """Render a 2x3 diagnostic comparison sheet for one segmented image."""

    h, w = image_bgr.shape[:2]
    tw = 480
    th = max(240, int(round(h * (tw / float(max(1, w))))))

    overlay = render_foreground_overlay(
        image_bgr,
        refinement.refined_mask,
        uncertain_grid_mask=refinement.uncertain_grid_mask,
    )
    bg_only = image_bgr.copy()
    bg_only[refinement.refined_mask > 0] = (32, 32, 40)

    sel_ev = selection.selected_evaluation
    fg_pct = sel_ev.metrics.foreground_percentage if sel_ev else 100.0 * float(np.mean(refinement.refined_mask > 0))
    cc = sel_ev.metrics.connected_component_count if sel_ev else 0

    t1 = _label_tile(_resize_fit(image_bgr, tw, th), f"{record.category_name} | {record.filename}")
    t2 = _label_tile(_resize_fit(raw_mask, tw, th), f"Raw Selected: {selection.selected_method or 'NONE'}")
    t3 = _label_tile(_resize_fit(refinement.refined_mask, tw, th), f"Refined Mask (FG={fg_pct:.2f}%, CC={cc})")
    t4 = _label_tile(_resize_fit(overlay, tw, th), f"Overlay (status={selection.status})")
    t5 = _label_tile(_resize_fit(bg_only, tw, th), "Background Check (FG removed)")

    if bg_estimate is not None:
        bg_heat = cv2.applyColorMap(bg_estimate.background_map, cv2.COLORMAP_VIRIDIS)
        t6 = _label_tile(
            _resize_fit(bg_heat, tw, th),
            f"BG Map (med={bg_estimate.bg_gray_median:.1f}, sigma={bg_estimate.bg_gray_mad_sigma:.1f})",
        )
    elif record.grid_mask is not None:
        t6 = _label_tile(_resize_fit(record.grid_mask, tw, th), "Module 2 Grid Mask")
    else:
        t6 = _label_tile(np.zeros((th, tw, 3), dtype=np.uint8), "No Grid/BG Map")

    top = np.hstack([t1, t2, t3])
    bot = np.hstack([t4, t5, t6])
    return np.vstack([top, bot])


def render_category_sample_row(
    image_bgr: np.ndarray,
    refined_mask: np.ndarray,
    filename: str,
    selected_method: str,
    fg_pct: float,
) -> np.ndarray:
    """Render one compact 3-panel row (Input | Refined Mask | Overlay) for category sheets."""

    h, w = image_bgr.shape[:2]
    tw = 420
    th = max(180, int(round(h * (tw / float(max(1, w))))))
    overlay = render_foreground_overlay(image_bgr, refined_mask)
    p1 = _label_tile(_resize_fit(image_bgr, tw, th), filename)
    p2 = _label_tile(_resize_fit(refined_mask, tw, th), f"{selected_method} | FG={fg_pct:.2f}%")
    p3 = _label_tile(_resize_fit(overlay, tw, th), "Foreground Overlay")
    return np.hstack([p1, p2, p3])


def assemble_category_comparison_sheet(
    category: str,
    rows: Sequence[np.ndarray],
) -> np.ndarray:
    if not rows:
        return np.zeros((120, 1260, 3), dtype=np.uint8)
    target_w = rows[0].shape[1]
    banner = np.zeros((44, target_w, 3), dtype=np.uint8)
    banner[:] = (18, 26, 36)
    cv2.putText(
        banner,
        f"SandVision Module 3 — {category} Segmentation Samples ({len(rows)} shown)",
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (235, 245, 255),
        2,
        cv2.LINE_AA,
    )
    resized_rows = [
        r if r.shape[1] == target_w else _resize_fit(r, target_w, r.shape[0])
        for r in rows
    ]
    return np.vstack([banner, *resized_rows])


__all__ = [
    "assemble_category_comparison_sheet",
    "render_background_visualization",
    "render_candidate_comparison",
    "render_category_sample_row",
    "render_foreground_overlay",
    "render_per_image_comparison_sheet",
]
