"""Colour-based candidate segmentation and sample colour statistics.

The colour segmenter deliberately avoids hard-coded sand colours.  It estimates
the dominant background reference directly from each image, then combines three
independent cues:

* weighted CIELAB ``DeltaE`` distance from the background reference,
* HSV saturation excess plus directional value drop/rise, and
* Euclidean RGB distance from the background reference.

Optional explicit channel ranges (RGB / HSV / CIELAB) can be supplied to
override the automatic cues for unusual sample sets.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .config import ColorSegmentationConfig
from .models import CandidateMaskResult
from .thresholding import (
    _as_bgr_u8,
    _elapsed_ms,
    _foreground_fraction,
    _robust_sigma,
    _sample_for_stats,
    detect_polarity,
)


# ---------------------------------------------------------------------------
# Colour-space helpers
def _convert_views(image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return RGB (uint8), HSV (uint8) and true-scale CIELAB float views."""

    bgr = _as_bgr_u8(image_bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = np.empty_like(lab_u8, dtype=np.float32)
    lab[:, :, 0] = lab_u8[:, :, 0] * (100.0 / 255.0)
    lab[:, :, 1] = lab_u8[:, :, 1] - 128.0
    lab[:, :, 2] = lab_u8[:, :, 2] - 128.0
    return rgb, hsv, lab


def _weighted_delta_e(
    lab: np.ndarray,
    bg_lab: Tuple[float, float, float],
    chroma_weight: float,
) -> np.ndarray:
    """Weighted CIELAB distance from the background reference."""

    l0, a0, b0 = bg_lab
    dl = lab[:, :, 0] - l0
    da = lab[:, :, 1] - a0
    db = lab[:, :, 2] - b0
    weight = max(float(chroma_weight), 0.0)
    return np.sqrt(dl * dl + weight * da * da + weight * db * db)


def _channel_stats(values: np.ndarray) -> Dict[str, float]:
    sampled = _sample_for_stats(values)
    arr = np.asarray(sampled, dtype=np.float64).ravel()
    if arr.size == 0:
        return {
            "median": 0.0,
            "p10": 0.0,
            "p90": 0.0,
            "spread": 0.0,
            "mean": 0.0,
            "std": 0.0,
        }
    p10, p50, p90 = np.percentile(arr, [10.0, 50.0, 90.0])
    return {
        "median": round(float(p50), 4),
        "p10": round(float(p10), 4),
        "p90": round(float(p90), 4),
        "spread": round(float(p90) - float(p10), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
    }


def _multi_stats(array: np.ndarray) -> Dict[str, List[float]]:
    arr = _sample_for_stats(np.asarray(array))
    channels = arr.shape[2] if arr.ndim == 3 else 1
    per_channel = [
        _channel_stats(arr[:, :, index] if arr.ndim == 3 else arr)
        for index in range(channels)
    ]
    return {
        "median": [item["median"] for item in per_channel],
        "p10": [item["p10"] for item in per_channel],
        "p90": [item["p90"] for item in per_channel],
        "spread": [item["spread"] for item in per_channel],
        "mean": [item["mean"] for item in per_channel],
        "std": [item["std"] for item in per_channel],
    }


def _round_list(values: np.ndarray) -> List[float]:
    return [round(float(v), 4) for v in np.asarray(values).ravel()]


# ---------------------------------------------------------------------------
# Sample colour statistics
# ---------------------------------------------------------------------------
def analyze_sample_colors(image_bgr: np.ndarray) -> Dict[str, Any]:
    """Compute robust background and sample colour statistics.

    The returned mapping is JSON-friendly and never assumes a particular sand
    hue.  It reports medians and p10/p90 tails across RGB, HSV and CIELAB plus
    saturation and ``b*`` warmth spreads, a robust background reference, and
    statistics for the most colour-distant (sample-like) pixels.
    """

    rgb, hsv, lab = _convert_views(image_bgr)
    height, width = rgb.shape[:2]

    bgr = _as_bgr_u8(image_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    rgb_s = _sample_for_stats(rgb)
    hsv_s = _sample_for_stats(hsv)
    lab_s = _sample_for_stats(lab)
    bg_rgb = np.array([np.median(rgb_s[:, :, i]) for i in range(3)], dtype=np.float64)
    bg_hsv = np.array([np.median(hsv_s[:, :, i]) for i in range(3)], dtype=np.float64)
    bg_lab = np.array([np.median(lab_s[:, :, i]) for i in range(3)], dtype=np.float64)

    delta_e_s = _weighted_delta_e(lab_s, tuple(bg_lab), 1.0)
    chroma_s = np.sqrt(lab_s[:, :, 1] ** 2 + lab_s[:, :, 2] ** 2)

    # Sample-like pixels: the most colour-distant fraction of the image.  This
    # is a heuristic summary, not a segmentation decision.
    sample_cutoff = max(8.0, float(np.percentile(delta_e_s, 70.0)))
    sample_mask = delta_e_s >= sample_cutoff
    if not np.any(sample_mask):
        sample_mask = delta_e_s >= float(np.percentile(delta_e_s, 99.0))
    sample_fraction = float(np.count_nonzero(sample_mask)) / float(max(1, sample_mask.size))
    if np.any(sample_mask):
        sample_rgb_stats = _multi_stats(
            rgb_s[sample_mask].reshape(-1, 1, 3)
        )
        sample_hsv_stats = _multi_stats(
            hsv_s[sample_mask].reshape(-1, 1, 3)
        )
        sample_lab_stats = _multi_stats(
            lab_s[sample_mask].reshape(-1, 1, 3)
        )
    else:  # pragma: no cover - only possible on degenerate images
        sample_rgb_stats = _multi_stats(rgb_s.reshape(-1, 1, 3))
        sample_hsv_stats = _multi_stats(hsv_s.reshape(-1, 1, 3))
        sample_lab_stats = _multi_stats(lab_s.reshape(-1, 1, 3))

    rgb_stats = _multi_stats(rgb_s)
    hsv_stats = _multi_stats(hsv_s)
    lab_stats = _multi_stats(lab_s)

    hsv_stats["hue_spread"] = hsv_stats["spread"][0]
    hsv_stats["saturation_spread"] = hsv_stats["spread"][1]
    hsv_stats["value_spread"] = hsv_stats["spread"][2]

    chroma_p10, chroma_p50, chroma_p90 = np.percentile(chroma_s, [10.0, 50.0, 90.0])
    delta_e_p90 = float(np.percentile(delta_e_s, 90.0))

    lab_stats["l_spread"] = lab_stats["spread"][0]
    lab_stats["a_spread"] = lab_stats["spread"][1]
    lab_stats["b_warmth_spread"] = lab_stats["spread"][2]
    lab_stats["chroma_median"] = round(float(chroma_p50), 4)
    lab_stats["chroma_p90"] = round(float(chroma_p90), 4)
    lab_stats["chroma_spread"] = round(float(chroma_p90 - chroma_p10), 4)
    lab_stats["delta_e_p90"] = round(delta_e_p90, 4)

    background = {
        "rgb_median": _round_list(bg_rgb),
        "rgb_p10": rgb_stats["p10"],
        "rgb_p90": rgb_stats["p90"],
        "hsv_median": _round_list(bg_hsv),
        "hsv_p10": hsv_stats["p10"],
        "hsv_p90": hsv_stats["p90"],
        "lab_median": _round_list(bg_lab),
        "lab_p10": lab_stats["p10"],
        "lab_p90": lab_stats["p90"],
        "gray_median": round(float(np.median(_sample_for_stats(gray))), 4),
        "gray_mad_sigma": round(_robust_sigma(gray), 4),
        "delta_e_p90": round(delta_e_p90, 4),
    }

    sample = {
        "pixel_fraction": round(sample_fraction, 6),
        "rgb_median": sample_rgb_stats["median"],
        "rgb_p10": sample_rgb_stats["p10"],
        "rgb_p90": sample_rgb_stats["p90"],
        "hsv_median": sample_hsv_stats["median"],
        "hsv_p10": sample_hsv_stats["p10"],
        "hsv_p90": sample_hsv_stats["p90"],
        "lab_median": sample_lab_stats["median"],
        "lab_p10": sample_lab_stats["p10"],
        "lab_p90": sample_lab_stats["p90"],
        "saturation_spread": sample_hsv_stats["spread"][1],
        "b_warmth_spread": sample_lab_stats["spread"][2],
        "lab_chroma_median": round(
            float(np.median(chroma_s[sample_mask])) if np.any(sample_mask) else 0.0,
            4,
        ),
        "delta_e_p90": round(delta_e_p90, 4),
    }

    return {
        "image_shape": [int(height), int(width)],
        "polarity": detect_polarity(gray),
        "rgb": rgb_stats,
        "hsv": hsv_stats,
        "lab": lab_stats,
        "rgb_median": rgb_stats["median"],
        "rgb_p10": rgb_stats["p10"],
        "rgb_p90": rgb_stats["p90"],
        "hsv_median": hsv_stats["median"],
        "hsv_p10": hsv_stats["p10"],
        "hsv_p90": hsv_stats["p90"],
        "lab_median": lab_stats["median"],
        "lab_p10": lab_stats["p10"],
        "lab_p90": lab_stats["p90"],
        "hue_spread": hsv_stats["hue_spread"],
        "saturation_spread": hsv_stats["saturation_spread"],
        "saturation_p10": hsv_stats["p10"][1],
        "saturation_p90": hsv_stats["p90"][1],
        "value_spread": hsv_stats["value_spread"],
        "b_warmth_spread": lab_stats["b_warmth_spread"],
        "lab_b_warmth_spread": lab_stats["b_warmth_spread"],
        "b_warmth_p10": lab_stats["p10"][2],
        "b_warmth_p90": lab_stats["p90"][2],
        "background": background,
        "sample": sample,
    }


# ---------------------------------------------------------------------------
# Colour segmentation
# ---------------------------------------------------------------------------
def _apply_optional_range(
    values: np.ndarray,
    value_range: Tuple[float, float],
) -> np.ndarray:
    low, high = float(value_range[0]), float(value_range[1])
    return (values >= low) & (values <= high)


def _build_range_mask(
    rgb: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    cfg: ColorSegmentationConfig,
) -> Tuple[np.ndarray, Dict[str, List[float]]]:
    """Build the explicit channel-range mask and record applied ranges."""

    applied: Dict[str, List[float]] = {}
    mask = np.ones(rgb.shape[:2], dtype=bool)

    if cfg.rgb_range is not None:
        # One common intensity range applied to all three RGB channels.
        low, high = cfg.rgb_range
        channel_mask = np.ones(rgb.shape[:2], dtype=bool)
        for index in range(3):
            channel_mask &= _apply_optional_range(
                rgb[:, :, index].astype(np.float32), (low, high)
            )
        mask &= channel_mask
        applied["rgb_range"] = [float(low), float(high)]

    if cfg.hsv_hue_range is not None:
        low, high = cfg.hsv_hue_range
        mask &= _apply_optional_range(hsv[:, :, 0].astype(np.float32), (low, high))
        applied["hsv_hue_range"] = [float(low), float(high)]

    if cfg.hsv_sat_range is not None:
        low, high = cfg.hsv_sat_range
        mask &= _apply_optional_range(hsv[:, :, 1].astype(np.float32), (low, high))
        applied["hsv_sat_range"] = [float(low), float(high)]

    if cfg.hsv_val_range is not None:
        low, high = cfg.hsv_val_range
        mask &= _apply_optional_range(hsv[:, :, 2].astype(np.float32), (low, high))
        applied["hsv_val_range"] = [float(low), float(high)]

    if cfg.lab_l_range is not None:
        low, high = cfg.lab_l_range
        mask &= _apply_optional_range(lab[:, :, 0], (low, high))
        applied["lab_l_range"] = [float(low), float(high)]

    if cfg.lab_a_range is not None:
        low, high = cfg.lab_a_range
        mask &= _apply_optional_range(lab[:, :, 1], (low, high))
        applied["lab_a_range"] = [float(low), float(high)]

    if cfg.lab_b_range is not None:
        low, high = cfg.lab_b_range
        mask &= _apply_optional_range(lab[:, :, 2], (low, high))
        applied["lab_b_range"] = [float(low), float(high)]

    return mask, applied


def segment_color_based(
    image_bgr: np.ndarray,
    cfg: ColorSegmentationConfig,
) -> CandidateMaskResult:
    """Colour-based particle candidate mask."""

    start = time.perf_counter()

    rgb, hsv, lab = _convert_views(image_bgr)
    bgr = _as_bgr_u8(image_bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    rgb_s = _sample_for_stats(rgb)
    hsv_s = _sample_for_stats(hsv)
    lab_s = _sample_for_stats(lab)
    bgr_s = _sample_for_stats(bgr)

    bg_rgb = np.array([np.median(rgb_s[:, :, i]) for i in range(3)], dtype=np.float64)
    bg_hsv = np.array([np.median(hsv_s[:, :, i]) for i in range(3)], dtype=np.float64)
    bg_lab = np.array([np.median(lab_s[:, :, i]) for i in range(3)], dtype=np.float64)

    delta_e = _weighted_delta_e(lab, tuple(bg_lab), cfg.lab_chroma_weight)

    rgb_float = rgb.astype(np.float32)
    rgb_distance = np.sqrt(
        (rgb_float[:, :, 0] - float(bg_rgb[0])) ** 2
        + (rgb_float[:, :, 1] - float(bg_rgb[1])) ** 2
        + (rgb_float[:, :, 2] - float(bg_rgb[2])) ** 2
    )

    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)
    saturation_excess = saturation - float(bg_hsv[1])

    polarity = (
        cfg.polarity
        if cfg.polarity in ("dark_on_light", "light_on_dark")
        else detect_polarity(gray)
    )
    if polarity == "dark_on_light":
        value_change = float(bg_hsv[2]) - value
    else:
        value_change = value - float(bg_hsv[2])

    dynamic_mask = (
        (delta_e >= float(cfg.lab_delta_e_threshold))
        | (saturation_excess >= float(cfg.hsv_sat_excess_min))
        | (value_change >= float(cfg.hsv_val_drop_min))
        | (rgb_distance >= float(cfg.rgb_dist_threshold))
    )

    range_mask, applied_ranges = _build_range_mask(rgb, hsv, lab, cfg)
    explicit_override = bool(applied_ranges)
    range_fraction = (
        float(np.count_nonzero(range_mask)) / float(max(1, range_mask.size))
        if explicit_override
        else 0.0
    )
    mask_bool = dynamic_mask
    if explicit_override and range_fraction < 0.995:
        # Explicit ranges take precedence over the automatic colour cues.  A
        # range that covers essentially the whole image is treated as
        # non-informative so a misconfigured full span cannot select everything.
        mask_bool = range_mask

    mask = (mask_bool.astype(np.uint8)) * 255

    # BGR is also retained for background reference reporting.
    bg_bgr = np.array([np.median(bgr_s[:, :, i]) for i in range(3)], dtype=np.float64)

    de_med, de_p90 = np.percentile(_sample_for_stats(delta_e), [50.0, 90.0])
    params: Dict[str, Any] = {
        "bg_bgr": _round_list(bg_bgr),
        "bg_rgb": _round_list(bg_rgb),
        "bg_hsv": _round_list(bg_hsv),
        "bg_lab": _round_list(bg_lab),
        "polarity": polarity,
        "lab_delta_e_threshold": float(cfg.lab_delta_e_threshold),
        "lab_chroma_weight": float(cfg.lab_chroma_weight),
        "hsv_sat_excess_min": float(cfg.hsv_sat_excess_min),
        "hsv_val_drop_min": float(cfg.hsv_val_drop_min),
        "rgb_dist_threshold": float(cfg.rgb_dist_threshold),
        "delta_e_median": round(float(de_med), 4),
        "delta_e_p90": round(float(de_p90), 4),
        "rgb_dist_p90": round(float(np.percentile(_sample_for_stats(rgb_distance), 90.0)), 4),
        "sat_excess_p90": round(float(np.percentile(_sample_for_stats(saturation_excess), 90.0)), 4),
        "value_change_p90": round(float(np.percentile(_sample_for_stats(value_change), 90.0)), 4),
        "explicit_range_override": explicit_override,
        "explicit_range_fraction": round(range_fraction, 6),
        "explicit_ranges_applied": applied_ranges,
        "foreground_fraction": round(_foreground_fraction(mask), 6),
    }

    return CandidateMaskResult(
        method_name="color",
        family="color",
        mask=mask,
        params=params,
        threshold_value=float(cfg.lab_delta_e_threshold),
        polarity=polarity,
        processing_time_ms=_elapsed_ms(start),
        notes="Background-relative CIELAB / HSV / RGB colour candidate",
    )


__all__ = [
    "analyze_sample_colors",
    "segment_color_based",
]
