"""Unit tests for SandVision Module 2.7 normalization and Module 2.8 quality metrics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.enhancement.config import (
    ContrastConfig,
    DenoisingConfig,
    EnhancementQualityConfig,
    GridDetectionConfig,
    GridSuppressionConfig,
    IlluminationConfig,
)
from src.enhancement.contrast import enhance_contrast
from src.enhancement.denoising import denoise_image
from src.enhancement.grid_detection import detect_grid
from src.enhancement.grid_suppression import suppress_grid
from src.enhancement.illumination import normalize_illumination
from src.enhancement.metrics import (
    compute_detail_preservation_metrics,
    compute_grid_suppression_metrics,
)
from src.enhancement.models import EnhancedInputRecord
from src.enhancement.normalization import build_normalized_bundle
from src.enhancement.quality import evaluate_enhancement_quality
from tests.test_module2_grid_detection import _make_synthetic_grid_image


def _make_record() -> EnhancedInputRecord:
    return EnhancedInputRecord(
        image_id="img_001",
        category_name="150 M",
        category_id=3,
        size_microns=150,
        filename="IMG_001.jpg",
        source_path=Path("dataset/processed/150 M/IMG_001.jpg"),
        width=320,
        height=420,
        calibration_present=True,
        calibration_status="calibrated",
        pixels_per_inch=369.0,
        microns_per_pixel=68.83,
    )


def test_build_normalized_bundle_and_quality_accepted() -> None:
    img, _, _ = _make_synthetic_grid_image(height=420, width=320)
    rec = _make_record()

    illum = normalize_illumination(img, IlluminationConfig())
    den = denoise_image(illum.image, DenoisingConfig())
    con = enhance_contrast(den.image, ContrastConfig())
    gd = detect_grid(
        con.image_bgr,
        GridDetectionConfig(morph_kernel_length_px=55, line_half_width_px=3, max_line_half_width_px=5),
    )
    gs = suppress_grid(con.image_bgr, gd, GridSuppressionConfig())

    bundle = build_normalized_bundle(rec, img, illum, den, con, gd, gs)
    assert bundle.dimensions_match is True
    assert bundle.segmentation_ready.shape == img.shape

    g_m = compute_grid_suppression_metrics(con.image_bgr, gs.suppressed_image, gd, gs)
    d_m = compute_detail_preservation_metrics(con.image_bgr, bundle.segmentation_ready, gd.combined_mask)
    assert g_m["grid_mask_confidence"] >= 0.35
    assert d_m["edge_preservation_score"] >= 0.85
    assert d_m["non_grid_ssim"] >= 0.90

    q = evaluate_enhancement_quality(
        rec, bundle, gd, gs, EnhancementQualityConfig(), reference_bgr=con.image_bgr
    )
    assert q.status == "accepted"
    assert q.is_acceptable is True
    assert q.dimensions_retained is True
    assert q.calibration_preserved is True


def test_quality_flags_review_on_low_grid_confidence() -> None:
    img, _, _ = _make_synthetic_grid_image(height=320, width=260)
    rec = _make_record()
    illum = normalize_illumination(img, IlluminationConfig(method="none"))
    den = denoise_image(illum.image, DenoisingConfig(method="none"))
    con = enhance_contrast(den.image, ContrastConfig(method="none"))
    gd = detect_grid(np.full_like(img, 195), GridDetectionConfig())
    gs = suppress_grid(con.image_bgr, gd, GridSuppressionConfig())
    bundle = build_normalized_bundle(rec, img, illum, den, con, gd, gs)

    q = evaluate_enhancement_quality(
        rec, bundle, gd, gs, EnhancementQualityConfig(min_grid_confidence=0.35)
    )
    assert q.status == "review"
    assert q.is_acceptable is True
    assert any("low_grid_confidence" in r for r in q.reasons)


def test_quality_rejects_dimension_mismatch_and_blurred_output() -> None:
    img, _, _ = _make_synthetic_grid_image(height=320, width=260)
    rec = _make_record()
    illum = normalize_illumination(img, IlluminationConfig(method="none"))
    den = denoise_image(illum.image, DenoisingConfig(method="none"))
    con = enhance_contrast(den.image, ContrastConfig(method="none"))
    gd = detect_grid(img, GridDetectionConfig(morph_kernel_length_px=45, line_half_width_px=3))
    gs = suppress_grid(con.image_bgr, gd, GridSuppressionConfig())

    # Mismatched dimension triggers rejection.
    bad_supp = suppress_grid(con.image_bgr, gd, GridSuppressionConfig())
    bad_supp.suppressed_image = cv2.resize(con.image_bgr, (100, 100))
    bad_bundle = build_normalized_bundle(rec, img, illum, den, con, gd, bad_supp)
    assert bad_bundle.dimensions_match is False
    q_bad_dim = evaluate_enhancement_quality(rec, bad_bundle, gd, bad_supp, EnhancementQualityConfig())
    assert q_bad_dim.status == "rejected"
    assert q_bad_dim.is_acceptable is False

    # Heavy blur destroys edge/gradient retention -> rejected.
    blurred_supp = suppress_grid(con.image_bgr, gd, GridSuppressionConfig())
    blurred_supp.suppressed_image = cv2.GaussianBlur(con.image_bgr, (25, 25), 9.0)
    blur_bundle = build_normalized_bundle(rec, img, illum, den, con, gd, blurred_supp)
    q_blur = evaluate_enhancement_quality(rec, blur_bundle, gd, blurred_supp, EnhancementQualityConfig())
    assert q_blur.status == "rejected"
    assert q_blur.is_acceptable is False
