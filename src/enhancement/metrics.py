"""SandVision Module 2.8 — Quantitative grid-suppression and detail-preservation metrics."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from .models import GridDetectionResult, GridSuppressionResult


def _gray_f32(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[:, :, 0].astype(np.float32)
    return arr.astype(np.float32)


def _line_residual(
    suppressed_gray: np.ndarray,
    line_mask: np.ndarray,
    combined_mask: np.ndarray,
    protection_mask: np.ndarray,
) -> float:
    """Measure residual darkness of suppressed grid lines vs local background (0..1 scale)."""

    eff = (line_mask > 0) & (protection_mask == 0)
    if not np.any(eff):
        return 0.0

    # Estimate local paper background from dilated surrounding ring outside grid mask.
    ring = cv2.dilate(eff.astype(np.uint8) * 255, np.ones((15, 15), dtype=np.uint8), iterations=1) > 0
    bg_ring = ring & (combined_mask == 0) & (protection_mask == 0)
    if np.any(bg_ring):
        bg_level = float(np.median(suppressed_gray[bg_ring]))
    else:
        non_mask = combined_mask == 0
        bg_level = float(np.median(suppressed_gray[non_mask])) if np.any(non_mask) else float(np.median(suppressed_gray))

    line_level = float(np.mean(suppressed_gray[eff]))
    deficit = max(0.0, bg_level - line_level)
    return float(np.clip(deficit / max(1.0, bg_level), 0.0, 1.0))


def compute_grid_suppression_metrics(
    reference_bgr: np.ndarray,
    suppressed_bgr: np.ndarray,
    grid_result: GridDetectionResult,
    suppression_result: GridSuppressionResult,
) -> Dict[str, float]:
    """Compute Module 2.8 grid-suppression metrics."""

    sup_gray = _gray_f32(suppressed_bgr)
    if sup_gray.shape != grid_result.combined_mask.shape:
        return {
            "estimated_grid_coverage": float(grid_result.coverage_fraction),
            "grid_line_residual_intensity": 0.0,
            "horizontal_line_residual": 0.0,
            "vertical_line_residual": 0.0,
            "grid_mask_confidence": float(grid_result.overall_confidence),
            "percent_image_modified": float(suppression_result.modified_fraction),
        }

    prot = (
        grid_result.particle_protection_mask
        if grid_result.particle_protection_mask.shape == sup_gray.shape
        else np.zeros_like(grid_result.combined_mask)
    )
    comb = grid_result.combined_mask

    h_res = _line_residual(sup_gray, grid_result.horizontal_mask, comb, prot)
    v_res = _line_residual(sup_gray, grid_result.vertical_mask, comb, prot)
    comb_res = _line_residual(sup_gray, comb, comb, prot)

    return {
        "estimated_grid_coverage": float(grid_result.coverage_fraction),
        "grid_line_residual_intensity": comb_res,
        "horizontal_line_residual": h_res,
        "vertical_line_residual": v_res,
        "grid_mask_confidence": float(grid_result.overall_confidence),
        "percent_image_modified": float(suppression_result.modified_fraction),
    }


def _non_grid_ssim(ref_g: np.ndarray, enh_g: np.ndarray, non_grid: np.ndarray) -> float:
    """Fast windowed SSIM evaluated strictly over non-grid pixels."""

    h, w = ref_g.shape[:2]
    if min(h, w) >= 1024:
        sw, sh = max(64, w // 2), max(64, h // 2)
        ref_g = cv2.resize(ref_g, (sw, sh), interpolation=cv2.INTER_AREA)
        enh_g = cv2.resize(enh_g, (sw, sh), interpolation=cv2.INTER_AREA)
        non_grid = cv2.resize(non_grid.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    k = (11, 11)
    sig = 1.5

    mu1 = cv2.GaussianBlur(ref_g, k, sig)
    mu2 = cv2.GaussianBlur(enh_g, k, sig)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(ref_g * ref_g, k, sig) - mu1_sq)
    sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(enh_g * enh_g, k, sig) - mu2_sq)
    sigma12 = cv2.GaussianBlur(ref_g * enh_g, k, sig) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-6)

    # Erode non_grid slightly so filter window ignores suppressed grid borders.
    eroded = cv2.erode(non_grid.astype(np.uint8) * 255, np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
    region = eroded if np.any(eroded) else non_grid
    if not np.any(region):
        return 1.0
    return float(np.clip(np.mean(ssim_map[region]), 0.0, 1.0))


def compute_detail_preservation_metrics(
    reference_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    grid_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute non-grid edge, gradient, local-contrast, Laplacian, and SSIM retention."""

    ref_g = _gray_f32(reference_bgr)
    enh_g = _gray_f32(enhanced_bgr)
    if ref_g.shape != enh_g.shape:
        return {
            "edge_preservation_score": 0.0,
            "gradient_magnitude_retention": 0.0,
            "local_contrast_retention": 0.0,
            "laplacian_variance_retention": 0.0,
            "non_grid_ssim": 0.0,
        }

    mask_2d = grid_mask[:, :, 0] if grid_mask.ndim == 3 else grid_mask
    # Exclude grid mask plus a 2px collar from non-grid detail evaluation.
    grid_dil = cv2.dilate((mask_2d > 0).astype(np.uint8) * 255, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
    non_grid = ~grid_dil
    if not np.any(non_grid):
        non_grid = np.ones_like(grid_dil, dtype=bool)

    gx_r = cv2.Sobel(ref_g, cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(ref_g, cv2.CV_32F, 0, 1, ksize=3)
    grad_r = np.hypot(gx_r, gy_r)

    gx_e = cv2.Sobel(enh_g, cv2.CV_32F, 1, 0, ksize=3)
    gy_e = cv2.Sobel(enh_g, cv2.CV_32F, 0, 1, ksize=3)
    grad_e = np.hypot(gx_e, gy_e)

    # 1. Edge preservation: cosine similarity / Pearson correlation of gradient magnitudes on non-grid pixels.
    gr_v = grad_r[non_grid]
    ge_v = grad_e[non_grid]
    denom_cos = float(np.linalg.norm(gr_v) * np.linalg.norm(ge_v))
    if denom_cos > 1e-6:
        edge_pres = float(np.clip(np.dot(gr_v, ge_v) / denom_cos, 0.0, 1.0))
    else:
        edge_pres = 1.0 if np.allclose(gr_v, ge_v, atol=1e-3) else 0.0

    # 2. Gradient magnitude retention.
    mean_gr = float(np.mean(gr_v))
    mean_ge = float(np.mean(ge_v))
    grad_ret = 1.0 if mean_gr <= 1e-6 else float(np.clip(mean_ge / mean_gr, 0.0, 2.0))

    # 3. Local contrast retention (ratio of local stds).
    mu_r = cv2.boxFilter(ref_g, -1, (15, 15))
    std_r = np.sqrt(np.maximum(0.0, cv2.boxFilter(ref_g * ref_g, -1, (15, 15)) - mu_r * mu_r))
    mu_e = cv2.boxFilter(enh_g, -1, (15, 15))
    std_e = np.sqrt(np.maximum(0.0, cv2.boxFilter(enh_g * enh_g, -1, (15, 15)) - mu_e * mu_e))
    mean_sr = float(np.mean(std_r[non_grid]))
    mean_se = float(np.mean(std_e[non_grid]))
    contrast_ret = 1.0 if mean_sr <= 1e-6 else float(np.clip(mean_se / mean_sr, 0.0, 2.0))

    # 4. Laplacian variance retention.
    lap_r = cv2.Laplacian(ref_g, cv2.CV_32F, ksize=3)[non_grid]
    lap_e = cv2.Laplacian(enh_g, cv2.CV_32F, ksize=3)[non_grid]
    var_r = float(np.var(lap_r))
    var_e = float(np.var(lap_e))
    lap_ret = 1.0 if var_r <= 1e-6 else float(np.clip(var_e / var_r, 0.0, 2.0))

    # 5. Non-grid SSIM.
    ssim = _non_grid_ssim(ref_g, enh_g, non_grid)

    return {
        "edge_preservation_score": edge_pres,
        "gradient_magnitude_retention": grad_ret,
        "local_contrast_retention": contrast_ret,
        "laplacian_variance_retention": lap_ret,
        "non_grid_ssim": ssim,
    }


__all__ = [
    "compute_detail_preservation_metrics",
    "compute_grid_suppression_metrics",
]
