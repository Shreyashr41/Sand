"""Global thresholding candidate segmenters for SandVision Module 3.

Every returned mask is a ``uint8`` array with values restricted to ``{0, 255}``
where ``255`` denotes a foreground (particle) candidate pixel.  Polarity is
reported in terms of the *original* BGR image:

* ``dark_on_light`` -- particles are darker than the surrounding background.
* ``light_on_dark`` -- particles are brighter than the surrounding background.

The ``l_inv_or_dark`` channel inverts the CIELAB ``L*`` channel so dark grains
become bright.  A small set of polarity helpers translates between channel-level
and image-level polarity so callers always see image-space semantics.
"""

from __future__ import annotations

import time
from typing import List

import cv2
import numpy as np

from .config import GlobalThresholdConfig
from .models import CandidateMaskResult

SUPPORTED_CHANNELS = ("gray", "lab_l", "hsv_v", "min_bgr", "l_inv_or_dark")
SUPPORTED_POLARITIES = ("auto", "dark_on_light", "light_on_dark")

_EPS = 1e-6


# ---------------------------------------------------------------------------
# Input / channel helpers
# ---------------------------------------------------------------------------
def _ensure_u8(array: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 copy of ``array`` without changing geometry."""

    arr = np.asarray(array)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))


def _as_bgr_u8(image_bgr: np.ndarray) -> np.ndarray:
    """Validate and normalise an input image to an ``(H, W, 3)`` uint8 BGR image."""

    arr = np.asarray(image_bgr)
    if arr.size == 0:
        raise ValueError("image_bgr is empty")
    if arr.ndim == 2:
        return cv2.cvtColor(_ensure_u8(arr), cv2.COLOR_GRAY2BGR)
    if arr.ndim != 3:
        raise ValueError(f"image_bgr must be 2D or 3D, got shape {arr.shape!r}")
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] != 3:
        raise ValueError(f"image_bgr must have 3 or 4 channels, got {arr.shape[2]}")
    return _ensure_u8(arr)


def extract_threshold_channel(
    image_bgr: np.ndarray,
    channel: str = "l_inv_or_dark",
) -> np.ndarray:
    """Extract a single-channel ``uint8`` image suitable for thresholding.

    Supported channels:

    ``gray``
        Standard luminance.
    ``lab_l``
        Raw CIELAB ``L*`` channel (0-255 uint8 encoding).
    ``hsv_v``
        HSV value channel.
    ``min_bgr``
        Per-pixel minimum across B/G/R, which strongly favours dark grains.
    ``l_inv_or_dark``
        Inverted CIELAB ``L*`` (``255 - L``); darker grains become bright and
        therefore survive a normal "foreground is bright" threshold.
    """

    if channel not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"Unsupported threshold channel {channel!r}; "
            f"expected one of {SUPPORTED_CHANNELS}"
        )

    bgr = _as_bgr_u8(image_bgr)

    if channel == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if channel == "lab_l":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].copy()
    if channel == "hsv_v":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2].copy()
    if channel == "min_bgr":
        return np.min(bgr, axis=2).astype(np.uint8)

    lab_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    return (255 - lab_l).astype(np.uint8)


# ---------------------------------------------------------------------------
# Polarity helpers
# ---------------------------------------------------------------------------
def _flip_polarity(polarity: str) -> str:
    return "light_on_dark" if polarity == "dark_on_light" else "dark_on_light"


def _sample_for_stats(array: np.ndarray, *, step: int = 4, min_dim: int = 256) -> np.ndarray:
    """Return a strided view for fast, deterministic quantile estimation on large images."""

    arr = np.asarray(array)
    if arr.ndim >= 2 and min(arr.shape[:2]) >= min_dim:
        return arr[::step, ::step]
    if arr.ndim == 1 and arr.size >= min_dim * min_dim:
        return arr[:: step * step]
    return arr


def detect_polarity(channel_u8: np.ndarray) -> str:
    """Infer polarity from a single-channel image using robust tail statistics.

    A bright background with dark particles produces a long *lower* tail
    (``dark_on_light``).  A dark background with bright particles produces a
    long *upper* tail (``light_on_dark``).  Median-vs-percentile tails are used
    as the primary signal, with sample skewness and median position as robust
    tie-breakers for heavily unbalanced or low-contrast images.
    """

    channel = np.asarray(channel_u8)
    if channel.ndim != 2:
        raise ValueError(f"channel_u8 must be 2D, got shape {channel.shape!r}")

    sampled = _sample_for_stats(channel)
    values = sampled.astype(np.float32).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return "dark_on_light"

    median = float(np.median(values))
    p1, p5, p95, p99 = np.percentile(values, [1.0, 5.0, 95.0, 99.0])

    # p5/p95 are the primary robust tails; p1/p99 provide extra evidence when
    # the foreground occupies less than ~5 % of the image.
    low_tail = max(median - float(p5), 0.5 * (median - float(p1)), 0.0)
    high_tail = max(float(p95) - median, 0.5 * (float(p99) - median), 0.0)

    spread = max(float(p95) - float(p5), 1.0)
    margin = 0.08 * spread

    if low_tail > high_tail + margin:
        return "dark_on_light"
    if high_tail > low_tail + margin:
        return "light_on_dark"

    # Tails are close: fall back to the third standardised moment.
    mean = float(values.mean())
    std = float(values.std())
    if std > _EPS:
        skew = float(np.mean(((values - mean) / std) ** 3))
        if skew < -0.15:
            return "dark_on_light"
        if skew > 0.15:
            return "light_on_dark"

    # Final fallback: a bright median implies a light background and therefore
    # dark particles (and vice versa).
    return "dark_on_light" if median >= 127.5 else "light_on_dark"


def _channel_polarity(channel_name: str, image_polarity: str) -> str:
    """Convert image-space polarity into polarity of the selected channel."""

    if channel_name == "l_inv_or_dark":
        return _flip_polarity(image_polarity)
    return image_polarity


def _image_polarity_from_channel(channel_name: str, channel_polarity: str) -> str:
    if channel_name == "l_inv_or_dark":
        return _flip_polarity(channel_polarity)
    return channel_polarity


def _resolve_image_polarity(
    channel_name: str,
    channel: np.ndarray,
    requested: str,
) -> str:
    """Resolve configured polarity ('auto' allowed) into image-space polarity."""

    if requested in ("dark_on_light", "light_on_dark"):
        return requested
    detected = detect_polarity(channel)
    return _image_polarity_from_channel(channel_name, detected)


def _robust_sigma(values: np.ndarray) -> float:
    """MAD-based robust standard deviation with a std fallback for flat data."""

    sampled = _sample_for_stats(values)
    vals = np.asarray(sampled, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0
    median = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= _EPS:
        sigma = float(np.std(vals))
    return max(float(sigma), 0.0)


def _elapsed_ms(start: float) -> float:
    return max((time.perf_counter() - start) * 1000.0, 1e-4)


def _binary_mask(
    channel: np.ndarray,
    threshold: float,
    channel_polarity: str,
) -> np.ndarray:
    """Create an exact ``{0, 255}`` uint8 mask from a threshold rule."""

    if channel_polarity == "dark_on_light":
        foreground = channel <= threshold
    else:
        foreground = channel > threshold
    return (foreground.astype(np.uint8)) * 255


def _foreground_fraction(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / float(mask.size) if mask.size else 0.0


# ---------------------------------------------------------------------------
# Global threshold segmenters
# ---------------------------------------------------------------------------
def segment_otsu(
    image_bgr: np.ndarray,
    cfg: GlobalThresholdConfig,
) -> CandidateMaskResult:
    """Otsu thresholding on the configured channel."""

    start = time.perf_counter()
    channel = extract_threshold_channel(image_bgr, cfg.color_channel)
    image_polarity = _resolve_image_polarity(
        cfg.color_channel, channel, cfg.polarity
    )
    channel_polarity = _channel_polarity(cfg.color_channel, image_polarity)

    if int(channel.min()) == int(channel.max()):
        # Constant channel: Otsu is undefined; return an empty candidate.
        threshold = float(np.median(channel))
        mask = np.zeros(channel.shape, dtype=np.uint8)
    else:
        threshold, _ = cv2.threshold(
            channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        threshold = float(threshold)
        mask = _binary_mask(channel, threshold, channel_polarity)

    return CandidateMaskResult(
        method_name="otsu",
        family="global",
        mask=mask,
        params={
            "channel": cfg.color_channel,
            "channel_polarity": channel_polarity,
            "foreground_fraction": round(_foreground_fraction(mask), 6),
        },
        threshold_value=threshold,
        polarity=image_polarity,
        processing_time_ms=_elapsed_ms(start),
        notes="Otsu global threshold",
    )


def segment_fixed(
    image_bgr: np.ndarray,
    cfg: GlobalThresholdConfig,
) -> CandidateMaskResult:
    """Fixed global threshold on the configured channel."""

    start = time.perf_counter()
    channel = extract_threshold_channel(image_bgr, cfg.color_channel)
    image_polarity = _resolve_image_polarity(
        cfg.color_channel, channel, cfg.polarity
    )
    channel_polarity = _channel_polarity(cfg.color_channel, image_polarity)
    threshold = float(cfg.fixed_threshold)
    mask = _binary_mask(channel, threshold, channel_polarity)

    return CandidateMaskResult(
        method_name="fixed",
        family="global",
        mask=mask,
        params={
            "channel": cfg.color_channel,
            "channel_polarity": channel_polarity,
            "foreground_fraction": round(_foreground_fraction(mask), 6),
        },
        threshold_value=threshold,
        polarity=image_polarity,
        processing_time_ms=_elapsed_ms(start),
        notes="Fixed global threshold",
    )


def segment_auto_threshold(
    image_bgr: np.ndarray,
    cfg: GlobalThresholdConfig,
) -> CandidateMaskResult:
    """Background-median plus robust-deviation automatic threshold."""

    start = time.perf_counter()
    channel = extract_threshold_channel(image_bgr, cfg.color_channel)
    image_polarity = _resolve_image_polarity(
        cfg.color_channel, channel, cfg.polarity
    )
    channel_polarity = _channel_polarity(cfg.color_channel, image_polarity)

    values = channel.astype(np.float32)
    background_median = float(np.median(_sample_for_stats(values)))
    sigma = _robust_sigma(values)
    drop = max(float(cfg.auto_sigma_k) * sigma, float(cfg.auto_min_drop))
    if drop <= _EPS:
        drop = max(float(cfg.auto_min_drop), 1.0)

    if channel_polarity == "dark_on_light":
        threshold = background_median - drop
    else:
        threshold = background_median + drop

    mask = _binary_mask(channel, threshold, channel_polarity)

    return CandidateMaskResult(
        method_name="auto_threshold",
        family="global",
        mask=mask,
        params={
            "channel": cfg.color_channel,
            "channel_polarity": channel_polarity,
            "background_median": round(background_median, 4),
            "mad_sigma": round(sigma, 4),
            "drop": round(float(drop), 4),
            "auto_sigma_k": float(cfg.auto_sigma_k),
            "auto_min_drop": float(cfg.auto_min_drop),
            "foreground_fraction": round(_foreground_fraction(mask), 6),
        },
        threshold_value=float(threshold),
        polarity=image_polarity,
        processing_time_ms=_elapsed_ms(start),
        notes="Background median +/- robust deviation threshold",
    )


def run_global_thresholding(
    image_bgr: np.ndarray,
    cfg: GlobalThresholdConfig,
) -> List[CandidateMaskResult]:
    """Run every enabled global threshold method in a stable order."""

    results: List[CandidateMaskResult] = []
    if cfg.enable_otsu:
        results.append(segment_otsu(image_bgr, cfg))
    if cfg.enable_fixed:
        results.append(segment_fixed(image_bgr, cfg))
    if cfg.enable_auto:
        results.append(segment_auto_threshold(image_bgr, cfg))
    return results


__all__ = [
    "SUPPORTED_CHANNELS",
    "SUPPORTED_POLARITIES",
    "detect_polarity",
    "extract_threshold_channel",
    "run_global_thresholding",
    "segment_auto_threshold",
    "segment_fixed",
    "segment_otsu",
]
