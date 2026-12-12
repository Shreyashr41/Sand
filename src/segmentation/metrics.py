"""Module 3.10 — Reference-free proxy metrics and optional ground-truth evaluation."""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from .background_analysis import analyze_background_residual
from .models import (
    BackgroundEstimate,
    GroundTruthEvaluationResult,
    SegmentationProxyMetrics,
)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a > 0
    b = mask_b > 0
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(a & b))
    return float(inter) / float(union)


def evaluate_against_ground_truth(
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray],
) -> GroundTruthEvaluationResult:
    """Compute IoU/Dice/Precision/Recall ONLY when an explicit ground-truth mask exists."""

    if gt_mask is None or gt_mask.shape[:2] != pred_mask.shape[:2]:
        return GroundTruthEvaluationResult(
            ground_truth_available=False,
            iou=None,
            dice=None,
            precision=None,
            recall=None,
            notes="no_ground_truth_available",
        )

    p = pred_mask > 0
    g = gt_mask > 0
    tp = float(np.count_nonzero(p & g))
    fp = float(np.count_nonzero(p & (~g)))
    fn = float(np.count_nonzero((~p) & g))

    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)

    return GroundTruthEvaluationResult(
        ground_truth_available=True,
        iou=iou,
        dice=dice,
        precision=precision,
        recall=recall,
        notes="evaluated_with_external_ground_truth",
    )


def _count_holes(fg_u8: np.ndarray) -> int:
    if not np.any(fg_u8):
        return 0
    inv = (1 - (fg_u8 > 0).astype(np.uint8)).astype(np.uint8)
    num_lbl, labels, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if num_lbl <= 1:
        return 0
    border = set(np.unique(labels[0, :]).tolist())
    border.update(np.unique(labels[-1, :]).tolist())
    border.update(np.unique(labels[:, 0]).tolist())
    border.update(np.unique(labels[:, -1]).tolist())
    border.discard(0)
    return max(0, (num_lbl - 1) - len(border))


def compute_proxy_metrics(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    bg_estimate: Optional[BackgroundEstimate] = None,
    grid_mask: Optional[np.ndarray] = None,
    grad_mag: Optional[np.ndarray] = None,
    other_masks: Optional[Dict[str, np.ndarray]] = None,
    processing_time_ms: float = 0.0,
) -> SegmentationProxyMetrics:
    """Compute reference-free segmentation proxy metrics (never claimed as GT accuracy)."""

    h, w = image_bgr.shape[:2]
    total_px = max(1, h * w)

    invalid_count = int(np.count_nonzero((mask != 0) & (mask != 255)))
    fg_bool = mask > 0
    fg_u8 = fg_bool.astype(np.uint8)
    fg_count = int(np.count_nonzero(fg_bool))
    fg_pct = 100.0 * float(fg_count) / float(total_px)
    bg_pct = 100.0 - fg_pct

    # Connected-component statistics (8-connected).
    if fg_count > 0:
        num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        cc_count = max(0, num_lbl - 1)
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64) if cc_count > 0 else np.array([], dtype=np.int64)
    else:
        cc_count = 0
        areas = np.array([], dtype=np.int64)

    if areas.size > 0:
        area_min = int(np.min(areas))
        area_med = float(np.median(areas))
        area_p95 = float(np.percentile(areas, 95.0))
        area_max = int(np.max(areas))
        tiny_count = int(np.count_nonzero(areas <= 2))
        noise_est = float(tiny_count) / float(areas.size)
    else:
        area_min = 0
        area_med = 0.0
        area_p95 = 0.0
        area_max = 0
        noise_est = 0.0

    # Boundary-to-area ratio and boundary-edge alignment.
    if fg_count > 0:
        eroded = cv2.erode(fg_u8, np.ones((3, 3), dtype=np.uint8), iterations=1)
        boundary = (fg_u8 > 0) & (eroded == 0)
        boundary_px = int(np.count_nonzero(boundary))
        b_to_a = float(boundary_px) / float(fg_count)
    else:
        boundary = np.zeros((h, w), dtype=bool)
        boundary_px = 0
        b_to_a = 0.0

    if grad_mag is None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)

    if boundary_px > 0 and float(np.max(grad_mag)) > 1e-6:
        # Mean gradient along mask boundary normalized by p95 image gradient.
        g_sample = grad_mag[::4, ::4] if min(h, w) >= 256 else grad_mag
        g_ref = float(np.percentile(g_sample, 95.0))
        g_ref = max(g_ref, 12.0)
        mean_b_grad = float(np.mean(grad_mag[boundary]))
        edge_align = float(np.clip(mean_b_grad / g_ref, 0.0, 1.0))
    else:
        edge_align = 0.0

    # Mask density: ratio of foreground area to sum of component bounding-box areas.
    if cc_count > 0:
        bbox_area = np.maximum(
            1.0,
            stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
            * stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64),
        )
        mask_density = float(np.clip(float(fg_count) / float(np.sum(bbox_area)), 0.0, 1.0))
    else:
        mask_density = 0.0

    holes = _count_holes(fg_u8)

    if bg_estimate is not None:
        bg_res = analyze_background_residual(
            image_bgr, mask, bg_estimate, grid_mask=grid_mask
        )
        bg_contam = float(bg_res["background_contamination_fraction"])
    else:
        bg_contam = 0.0

    if grid_mask is not None and grid_mask.shape[:2] == (h, w) and fg_count > 0:
        gm_bool = grid_mask > 0
        grid_overlap = float(np.count_nonzero(fg_bool & gm_bool)) / float(fg_count)
    else:
        grid_overlap = 0.0

    if other_masks:
        ious = [compute_mask_iou(mask, om) for om in other_masks.values()]
        disagreement = float(1.0 - np.mean(ious)) if ious else 0.0
    else:
        disagreement = 0.0

    return SegmentationProxyMetrics(
        foreground_percentage=fg_pct,
        background_percentage=bg_pct,
        connected_component_count=cc_count,
        component_area_min=area_min,
        component_area_median=area_med,
        component_area_p95=area_p95,
        component_area_max=area_max,
        boundary_to_area_ratio=b_to_a,
        mask_density=mask_density,
        hole_count=holes,
        noise_estimate=noise_est,
        background_contamination=bg_contam,
        boundary_edge_alignment=edge_align,
        grid_region_overlap=grid_overlap,
        method_disagreement=disagreement,
        processing_time_ms=float(processing_time_ms),
        invalid_pixel_count=invalid_count,
    )


__all__ = [
    "compute_mask_iou",
    "compute_proxy_metrics",
    "evaluate_against_ground_truth",
]
