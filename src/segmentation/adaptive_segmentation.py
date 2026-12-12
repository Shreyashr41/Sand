"""Adaptive thresholding candidate segmenters for SandVision Module 3.

Adaptive mean/gaussian thresholding handles uneven illumination far better than
global thresholds.  A background guard additionally removes residual speckle in
flat background regions by suppressing candidates whose deviation from the
global background median (and from a smooth local background estimate) stays
below a robust noise envelope.
"""

from __future__ import annotations

import time
from typing import List, Tuple

import cv2
import numpy as np

from .config import AdaptiveThresholdConfig
from .models import CandidateMaskResult
from .thresholding import (
    _as_bgr_u8,
    _channel_polarity,
    _elapsed_ms,
    _foreground_fraction,
    _resolve_image_polarity,
    _robust_sigma,
    _sample_for_stats,
    extract_threshold_channel,
)


def _adaptive_channel(image_bgr: np.ndarray) -> np.ndarray:
    """Grayscale channel used by adaptive thresholding (polarity-aware later)."""

    return extract_threshold_channel(_as_bgr_u8(image_bgr), "gray")


def _clamp_block_size(block_size: int, height: int, width: int) -> int:
    """Return an odd block size that fits inside the image."""

    block = max(3, int(block_size))
    if block % 2 == 0:
        block += 1
    largest = min(int(height), int(width))
    if largest % 2 == 0:
        largest -= 1
    if largest >= 3:
        block = min(block, largest)
    return max(3, block)


def _apply_background_guard(
    mask: np.ndarray,
    channel: np.ndarray,
    cfg: AdaptiveThresholdConfig,
    block_size: int,
) -> Tuple[np.ndarray, dict]:
    """Suppress flat-background noise below the configured robust deviation."""

    values = channel.astype(np.float32)
    background_median = float(np.median(_sample_for_stats(values)))
    global_sigma = _robust_sigma(values)
    guard_sigma = max(float(cfg.background_guard_sigma), 0.0)

    global_guard = guard_sigma * global_sigma
    if global_guard <= 1e-6:
        # Perfectly flat channel: still treat tiny deviations as background.
        global_guard = max(guard_sigma, 1.0)

    # Smooth local background provides a second, illumination-invariant test so
    # legitimate particles on a strong gradient are never mistaken for noise.
    blur_sigma = max(float(block_size) / 3.0, 1.0)
    h, w = values.shape[:2]
    if min(h, w) >= 256 and blur_sigma >= 4.0:
        sw = max(32, w // 4)
        sh = max(32, h // 4)
        small = cv2.resize(values, (sw, sh), interpolation=cv2.INTER_AREA)
        small_blur = cv2.GaussianBlur(
            small, (0, 0), sigmaX=max(blur_sigma * 0.25, 1.0), sigmaY=max(blur_sigma * 0.25, 1.0),
            borderType=cv2.BORDER_REFLECT101,
        )
        local_background = cv2.resize(small_blur, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        local_background = cv2.GaussianBlur(
            values, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma,
            borderType=cv2.BORDER_REFLECT101,
        )
    local_residual = values - local_background
    local_sigma = _robust_sigma(local_residual)
    local_guard = guard_sigma * max(local_sigma, 1.0)
    if local_guard <= 1e-6:
        local_guard = max(guard_sigma, 1.0)

    global_deviation = np.abs(values - background_median)
    local_deviation = np.abs(local_residual)

    suppress = (global_deviation < global_guard) & (local_deviation < local_guard)
    guarded = mask.copy()
    guarded[suppress] = 0

    suppressed_frac = float(np.count_nonzero(suppress)) / float(max(1, suppress.size))
    params = {
        "background_guard_applied": True,
        "background_guard_sigma": guard_sigma,
        "background_median": round(background_median, 4),
        "global_mad_sigma": round(global_sigma, 4),
        "global_guard_threshold": round(float(global_guard), 4),
        "local_mad_sigma": round(local_sigma, 4),
        "local_guard_threshold": round(float(local_guard), 4),
        "guard_suppressed_fraction": round(suppressed_frac, 6),
    }
    return guarded, params


def _segment_adaptive(
    image_bgr: np.ndarray,
    cfg: AdaptiveThresholdConfig,
    *,
    method_name: str,
    adaptive_method: int,
    c_value: float,
) -> CandidateMaskResult:
    start = time.perf_counter()

    gray = _adaptive_channel(image_bgr)
    height, width = gray.shape[:2]
    if height < 3 or width < 3:
        raise ValueError("image is too small for adaptive thresholding")

    image_polarity = _resolve_image_polarity("gray", gray, cfg.polarity)
    channel_polarity = _channel_polarity("gray", image_polarity)
    block_size = _clamp_block_size(cfg.block_size, height, width)

    # ``THRESH_BINARY_INV`` always selects locally dark deviations.  For a
    # light-on-dark image the channel is inverted first so particles still
    # become the dark deviations.
    work = gray if channel_polarity == "dark_on_light" else (255 - gray)
    mask = cv2.adaptiveThreshold(
        work,
        255,
        adaptive_method,
        cv2.THRESH_BINARY_INV,
        block_size,
        float(c_value),
    )
    mask = (mask > 0).astype(np.uint8) * 255

    params = {
        "channel": "gray",
        "channel_polarity": channel_polarity,
        "block_size": int(block_size),
        "c_value": float(c_value),
        "background_guard_applied": False,
    }
    if cfg.use_background_guard:
        mask, guard_params = _apply_background_guard(mask, gray, cfg, block_size)
        params.update(guard_params)

    params["foreground_fraction"] = round(_foreground_fraction(mask), 6)

    return CandidateMaskResult(
        method_name=method_name,
        family="adaptive",
        mask=mask,
        params=params,
        threshold_value=None,
        polarity=image_polarity,
        processing_time_ms=_elapsed_ms(start),
        notes=(
            "Adaptive mean threshold"
            if method_name == "adaptive_mean"
            else "Adaptive gaussian threshold"
        ),
    )


def segment_adaptive_mean(
    image_bgr: np.ndarray,
    cfg: AdaptiveThresholdConfig,
) -> CandidateMaskResult:
    """Adaptive mean threshold (``ADAPTIVE_THRESH_MEAN_C``)."""

    return _segment_adaptive(
        image_bgr,
        cfg,
        method_name="adaptive_mean",
        adaptive_method=cv2.ADAPTIVE_THRESH_MEAN_C,
        c_value=cfg.c_mean,
    )


def segment_adaptive_gaussian(
    image_bgr: np.ndarray,
    cfg: AdaptiveThresholdConfig,
) -> CandidateMaskResult:
    """Adaptive gaussian threshold (``ADAPTIVE_THRESH_GAUSSIAN_C``)."""

    return _segment_adaptive(
        image_bgr,
        cfg,
        method_name="adaptive_gaussian",
        adaptive_method=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        c_value=cfg.c_gaussian,
    )


def run_adaptive_segmentation(
    image_bgr: np.ndarray,
    cfg: AdaptiveThresholdConfig,
) -> List[CandidateMaskResult]:
    """Run every enabled adaptive method in a stable order."""

    results: List[CandidateMaskResult] = []
    if cfg.enable_mean:
        results.append(segment_adaptive_mean(image_bgr, cfg))
    if cfg.enable_gaussian:
        results.append(segment_adaptive_gaussian(image_bgr, cfg))
    return results


__all__ = [
    "run_adaptive_segmentation",
    "segment_adaptive_gaussian",
    "segment_adaptive_mean",
]
