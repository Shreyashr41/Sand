"""SandVision Module 2.8 — Enhancement quality evaluation and integrity gates."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .config import EnhancementQualityConfig
from .metrics import compute_detail_preservation_metrics, compute_grid_suppression_metrics
from .models import (
    EnhancedInputRecord,
    EnhancementQualityMetrics,
    GridDetectionResult,
    GridSuppressionResult,
    NormalizedImageBundle,
)


def _check_finite_non_empty(arr: Optional[np.ndarray]) -> tuple[bool, bool]:
    if arr is None or arr.size == 0:
        return False, False
    is_finite = bool(np.all(np.isfinite(arr)))
    # Check not completely constant/blank empty region (all zeros or all 255).
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    not_empty = not (mn == 0.0 and mx == 0.0)
    return is_finite, not_empty


def evaluate_enhancement_quality(
    record: EnhancedInputRecord,
    bundle: NormalizedImageBundle,
    grid_result: GridDetectionResult,
    suppression_result: GridSuppressionResult,
    cfg: EnhancementQualityConfig,
    reference_bgr: Optional[np.ndarray] = None,
) -> EnhancementQualityMetrics:
    """Validate structural integrity, grid suppression, and non-grid particle preservation."""

    reasons: List[str] = []

    dimensions_retained = bool(
        bundle.dimensions_match
        and bundle.segmentation_ready.shape[:2] == bundle.original_crop.shape[:2]
    )
    if not dimensions_retained:
        reasons.append("dimensions_mismatch")

    finite_ok, non_empty_ok = _check_finite_non_empty(bundle.segmentation_ready)
    if not finite_ok:
        reasons.append("non_finite_values")
    if not non_empty_ok:
        reasons.append("empty_output_image")

    valid_encoding = bool(
        bundle.segmentation_ready.dtype == np.uint8
        and bundle.segmentation_ready.ndim in (2, 3)
    )
    if not valid_encoding:
        reasons.append("invalid_encoding_dtype")

    calibration_preserved = bool(
        record.calibration_present and record.pixels_per_inch > 0.0 and record.microns_per_pixel > 0.0
    )
    if not calibration_preserved:
        reasons.append("calibration_missing")

    no_corruption = bool(
        finite_ok
        and non_empty_ok
        and valid_encoding
        and float(np.std(bundle.segmentation_ready)) > 0.5
    )
    if finite_ok and non_empty_ok and not no_corruption:
        reasons.append("flat_or_corrupt_output")

    ref = reference_bgr if reference_bgr is not None else bundle.contrast_enhanced
    grid_m = compute_grid_suppression_metrics(
        ref, bundle.grid_suppressed, grid_result, suppression_result
    )
    detail_m = compute_detail_preservation_metrics(
        ref, bundle.segmentation_ready, bundle.grid_mask
    )

    reject = not (
        dimensions_retained
        and non_empty_ok
        and finite_ok
        and valid_encoding
        and no_corruption
    )
    review = False

    if detail_m["edge_preservation_score"] < float(cfg.min_edge_preservation):
        reasons.append(
            f"low_edge_preservation:{detail_m['edge_preservation_score']:.3f}<{cfg.min_edge_preservation:.3f}"
        )
        reject = True
    if detail_m["gradient_magnitude_retention"] < float(cfg.min_gradient_retention):
        reasons.append(
            f"low_gradient_retention:{detail_m['gradient_magnitude_retention']:.3f}<{cfg.min_gradient_retention:.3f}"
        )
        reject = True
    if detail_m["local_contrast_retention"] < float(cfg.min_contrast_retention):
        reasons.append(
            f"low_contrast_retention:{detail_m['local_contrast_retention']:.3f}<{cfg.min_contrast_retention:.3f}"
        )
        review = True
    if detail_m["laplacian_variance_retention"] < float(cfg.min_laplacian_retention):
        reasons.append(
            f"low_laplacian_retention:{detail_m['laplacian_variance_retention']:.3f}<{cfg.min_laplacian_retention:.3f}"
        )
        review = True
    if detail_m["non_grid_ssim"] < float(cfg.min_non_grid_ssim):
        reasons.append(
            f"low_non_grid_ssim:{detail_m['non_grid_ssim']:.3f}<{cfg.min_non_grid_ssim:.3f}"
        )
        review = True
    if grid_m["percent_image_modified"] > float(cfg.max_modified_fraction):
        reasons.append(
            f"excessive_modification:{grid_m['percent_image_modified']:.3f}>{cfg.max_modified_fraction:.3f}"
        )
        review = True
    if (
        cfg.flag_low_confidence_for_review
        and grid_m["grid_mask_confidence"] < float(cfg.min_grid_confidence)
    ):
        reasons.append(
            f"low_grid_confidence:{grid_m['grid_mask_confidence']:.3f}<{cfg.min_grid_confidence:.3f}"
        )
        review = True
    if not calibration_preserved:
        review = True

    if reject:
        status = "rejected"
    elif review:
        status = "review"
    else:
        status = "accepted"

    return EnhancementQualityMetrics(
        estimated_grid_coverage=grid_m["estimated_grid_coverage"],
        grid_line_residual_intensity=grid_m["grid_line_residual_intensity"],
        horizontal_line_residual=grid_m["horizontal_line_residual"],
        vertical_line_residual=grid_m["vertical_line_residual"],
        grid_mask_confidence=grid_m["grid_mask_confidence"],
        percent_image_modified=grid_m["percent_image_modified"],
        edge_preservation_score=detail_m["edge_preservation_score"],
        gradient_magnitude_retention=detail_m["gradient_magnitude_retention"],
        local_contrast_retention=detail_m["local_contrast_retention"],
        laplacian_variance_retention=detail_m["laplacian_variance_retention"],
        non_grid_ssim=detail_m["non_grid_ssim"],
        dimensions_retained=dimensions_retained,
        no_empty_regions=non_empty_ok,
        no_nan_inf=finite_ok,
        valid_encoding=valid_encoding,
        calibration_preserved=calibration_preserved,
        no_corruption=no_corruption,
        status=status,
        is_acceptable=(status != "rejected"),
        reasons=reasons,
    )


__all__ = ["evaluate_enhancement_quality"]
