"""Module 3.D — Illumination-aware local background estimation and segmentation."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .config import IlluminationAwareConfig
from .models import BackgroundEstimate, CandidateMaskResult


def _odd_kernel(size: int) -> int:
    k = max(3, int(size))
    return k if k % 2 == 1 else k + 1


def _detect_polarity_from_gray(gray: np.ndarray) -> str:
    sample = gray[::4, ::4] if min(gray.shape[:2]) >= 256 else gray
    p5, p50, p95 = np.percentile(sample, [5.0, 50.0, 95.0])
    dark_tail = float(p50 - p5)
    bright_tail = float(p95 - p50)
    if p50 >= 127.5:
        return "light_on_dark" if bright_tail > dark_tail * 2.0 and p50 < 140 else "dark_on_light"
    return "dark_on_light" if dark_tail > bright_tail * 2.0 and p50 > 115 else "light_on_dark"


def estimate_local_background(
    image_bgr: np.ndarray,
    cfg: Optional[IlluminationAwareConfig] = None,
    *,
    grid_mask: Optional[np.ndarray] = None,
) -> BackgroundEstimate:
    """Estimate smooth local background illumination without aggressive re-enhancement."""

    cfg = cfg or IlluminationAwareConfig()
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    scale = float(np.clip(cfg.bg_downscale_factor, 0.1, 1.0))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small_gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    k_small = _odd_kernel(max(9, int(round(cfg.bg_kernel_size * scale))))
    # Median filter ignores compact grains; Gaussian smooths residual transitions.
    if k_small <= 31:
        bg_small = cv2.medianBlur(small_gray, k_small)
    else:
        bg_small = cv2.GaussianBlur(small_gray, (k_small, k_small), sigmaX=k_small / 4.0)
    bg_small = cv2.GaussianBlur(bg_small, (_odd_kernel(max(5, k_small // 3)), _odd_kernel(max(5, k_small // 3))), 0)
    bg_map = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)

    polarity = cfg.polarity
    if polarity == "auto":
        polarity = _detect_polarity_from_gray(gray)

    # Sample background pixels robustly (away from grid mask and particle extremes).
    valid = np.ones((h, w), dtype=bool)
    if grid_mask is not None and grid_mask.shape[:2] == (h, w):
        valid &= grid_mask == 0

    diff_from_bg = gray.astype(np.float32) - bg_map.astype(np.float32)
    if polarity == "dark_on_light":
        bg_pixels = valid & (diff_from_bg >= -12.0)
    else:
        bg_pixels = valid & (diff_from_bg <= 12.0)

    if int(np.count_nonzero(bg_pixels)) < 64:
        bg_pixels = valid if int(np.count_nonzero(valid)) >= 64 else np.ones((h, w), dtype=bool)

    # Downsample for median BGR/LAB/HSV/gray reference to avoid giant fancy-index overhead.
    step = max(1, min(h, w) // 512)
    sub_mask = bg_pixels[::step, ::step]
    if not np.any(sub_mask):
        sub_mask = np.ones(gray[::step, ::step].shape, dtype=bool)

    bg_vals = gray[::step, ::step][sub_mask].astype(np.float32)
    bg_med = float(np.median(bg_vals))
    mad = float(np.median(np.abs(bg_vals - bg_med)))
    mad_sigma = max(1.0, 1.4826 * mad)

    bgr_sub = image_bgr[::step, ::step][sub_mask]
    lab_sub = lab[::step, ::step][sub_mask]
    hsv_sub = hsv[::step, ::step][sub_mask]

    bg_median_bgr = tuple(float(x) for x in np.median(bgr_sub, axis=0))
    bg_median_lab = tuple(float(x) for x in np.median(lab_sub, axis=0))
    bg_median_hsv = tuple(float(x) for x in np.median(hsv_sub, axis=0))

    bg_map_vals = bg_map[::step, ::step][sub_mask]
    uniformity = max(0.0, 1.0 - float(np.std(bg_map_vals)) / max(bg_med, 1.0))

    return BackgroundEstimate(
        background_map=bg_map,
        bg_median_bgr=(bg_median_bgr[0], bg_median_bgr[1], bg_median_bgr[2]),
        bg_median_lab=(bg_median_lab[0], bg_median_lab[1], bg_median_lab[2]),
        bg_median_hsv=(bg_median_hsv[0], bg_median_hsv[1], bg_median_hsv[2]),
        bg_gray_median=bg_med,
        bg_gray_mad_sigma=mad_sigma,
        polarity=polarity,
        illumination_uniformity=uniformity,
        params={
            "bg_downscale_factor": scale,
            "bg_kernel_size": int(cfg.bg_kernel_size),
        },
    )


def segment_illumination_aware(
    image_bgr: np.ndarray,
    cfg: Optional[IlluminationAwareConfig] = None,
    *,
    minimal_enhanced_bgr: Optional[np.ndarray] = None,
    grid_mask: Optional[np.ndarray] = None,
    background_estimate: Optional[BackgroundEstimate] = None,
) -> Tuple[CandidateMaskResult, BackgroundEstimate]:
    """Segment particles using local background intensity + CIELAB chroma deviation."""

    t0 = time.perf_counter()
    cfg = cfg or IlluminationAwareConfig()
    bg = background_estimate or estimate_local_background(
        image_bgr, cfg, grid_mask=grid_mask
    )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_f = bg.background_map.astype(np.float32)

    if bg.polarity == "dark_on_light":
        intensity_diff = bg_f - gray
    else:
        intensity_diff = gray - bg_f

    int_thresh = max(float(cfg.min_intensity_diff), float(cfg.mad_sigma_k) * bg.bg_gray_mad_sigma)
    intensity_fg = intensity_diff >= int_thresh

    # Color deviation catches translucent/warm quartz particles whose L is close to bg.
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_bg, a_bg, b_bg = bg.bg_median_lab
    cw = float(cfg.chroma_weight)
    # Local L difference + global a/b chroma shift relative to neutral sheet.
    d_l = (bg_f - lab[:, :, 0]) if bg.polarity == "dark_on_light" else (lab[:, :, 0] - bg_f)
    d_l_pos = np.maximum(0.0, d_l)
    d_ab = np.sqrt(cw * ((lab[:, :, 1] - a_bg) ** 2 + (lab[:, :, 2] - b_bg) ** 2))
    delta_e = np.sqrt(d_l_pos ** 2 + d_ab ** 2)

    # Also catch strong pure chromatic grains (even pale yellow/amber grains).
    chroma_fg = (delta_e >= float(cfg.chroma_delta_e_threshold)) & (
        (d_l_pos >= 6.0) | (d_ab >= float(cfg.chroma_delta_e_threshold) * 0.8)
    )

    combined = intensity_fg | chroma_fg

    # Optional cross-check with minimal_enhanced inside grid_mask to reinforce grid-crossing grains.
    if (
        cfg.use_minimal_enhanced_cross_check
        and minimal_enhanced_bgr is not None
        and minimal_enhanced_bgr.shape == image_bgr.shape
        and grid_mask is not None
        and grid_mask.shape[:2] == image_bgr.shape[:2]
    ):
        min_lab = cv2.cvtColor(minimal_enhanced_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        min_ab = np.sqrt(cw * ((min_lab[:, :, 1] - a_bg) ** 2 + (min_lab[:, :, 2] - b_bg) ** 2))
        gm_bool = grid_mask > 0
        combined |= gm_bool & (min_ab >= float(cfg.chroma_delta_e_threshold) * 1.1)

    mask = np.where(combined, np.uint8(255), np.uint8(0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Normalized confidence map [0..1] for visualization/diagnostics.
    score_map = np.maximum(
        np.clip(intensity_diff / max(int_thresh, 1.0), 0.0, 2.0),
        np.clip(delta_e / max(float(cfg.chroma_delta_e_threshold), 1.0), 0.0, 2.0),
    )
    conf_u8 = np.clip(score_map * 127.5, 0.0, 255.0).astype(np.uint8)

    result = CandidateMaskResult(
        method_name="illumination_aware",
        family="illumination_aware",
        mask=mask,
        confidence_map=conf_u8,
        params={
            "intensity_threshold": round(float(int_thresh), 3),
            "chroma_delta_e_threshold": float(cfg.chroma_delta_e_threshold),
            "bg_gray_median": round(float(bg.bg_gray_median), 3),
            "bg_mad_sigma": round(float(bg.bg_gray_mad_sigma), 4),
            "illumination_uniformity": round(float(bg.illumination_uniformity), 4),
        },
        threshold_value=float(int_thresh),
        polarity=bg.polarity,
        processing_time_ms=elapsed_ms,
        notes="local_bg_plus_lab_chroma",
    )
    return result, bg


def analyze_background_residual(
    image_bgr: np.ndarray,
    fg_mask: np.ndarray,
    bg_estimate: BackgroundEstimate,
    *,
    grid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Measure residual darkness/contamination in pixels labeled as background."""

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_f = bg_estimate.background_map.astype(np.float32)

    bg_region = fg_mask == 0
    if grid_mask is not None and grid_mask.shape[:2] == fg_mask.shape[:2]:
        bg_region &= grid_mask == 0

    total_bg = int(np.count_nonzero(bg_region))
    if total_bg == 0:
        return {
            "background_pixel_count": 0,
            "background_mean_intensity": 0.0,
            "background_std_intensity": 0.0,
            "background_contamination_fraction": 1.0,
        }

    diff = (
        (bg_f - gray)
        if bg_estimate.polarity == "dark_on_light"
        else (gray - bg_f)
    )
    thresh = max(16.0, 3.5 * bg_estimate.bg_gray_mad_sigma)
    contaminated = bg_region & (diff >= thresh)
    bg_vals = gray[bg_region]

    return {
        "background_pixel_count": total_bg,
        "background_mean_intensity": round(float(np.mean(bg_vals)), 3),
        "background_std_intensity": round(float(np.std(bg_vals)), 4),
        "background_contamination_fraction": round(
            float(np.count_nonzero(contaminated)) / float(total_bg), 6
        ),
    }


__all__ = [
    "analyze_background_residual",
    "estimate_local_background",
    "segment_illumination_aware",
]
