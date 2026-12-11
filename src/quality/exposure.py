"""Exposure and contrast measurement (Module 1.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .blur import to_gray


@dataclass
class ExposureMetrics:
    """Brightness, spread and clipping measurements plus exposure verdicts."""

    mean_brightness: float
    contrast_std: float
    underexposed_fraction: float
    overexposed_fraction: float
    near_white_fraction: float
    is_underexposed: bool
    is_overexposed: bool
    is_low_contrast: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "mean_brightness": round(float(self.mean_brightness), 4),
            "contrast_std": round(float(self.contrast_std), 4),
            "underexposed_fraction": round(float(self.underexposed_fraction), 4),
            "overexposed_fraction": round(float(self.overexposed_fraction), 4),
            "near_white_fraction": round(float(self.near_white_fraction), 4),
            "is_underexposed": bool(self.is_underexposed),
            "is_overexposed": bool(self.is_overexposed),
            "is_low_contrast": bool(self.is_low_contrast),
        }


def _near_white_fraction(image: np.ndarray) -> float:
    """Match the near-white definition used by ``quality_control``.

    Colour crops use ``min(B, G, R) > 210`` with a channel spread below 20 so
    warm sand tints are not counted as paper.  Grayscale crops use a simple
    ``> 210`` test.
    """

    if image.ndim == 3 and image.shape[2] >= 3:
        blue, green, red = image[:, :, 0], image[:, :, 1], image[:, :, 2]
        minimum = np.minimum(np.minimum(blue, green), red)
        maximum = np.maximum(np.maximum(blue, green), red)
        near_white = (minimum > 210) & (
            (maximum.astype(np.int16) - minimum.astype(np.int16)) < 20
        )
        return float(near_white.mean())

    gray = to_gray(image)
    return float((gray > 210).mean())


def _default_metrics() -> ExposureMetrics:
    return ExposureMetrics(
        mean_brightness=0.0,
        contrast_std=0.0,
        underexposed_fraction=0.0,
        overexposed_fraction=0.0,
        near_white_fraction=0.0,
        is_underexposed=True,
        is_overexposed=False,
        is_low_contrast=True,
    )


def assess_exposure(
    image: np.ndarray,
    *,
    min_brightness: float = 40.0,
    max_brightness: float = 235.0,
    min_contrast_std: float = 8.0,
    underexposed_threshold: int = 35,
    max_underexposed_fraction: float = 0.50,
    overexposed_threshold: int = 245,
    max_overexposed_fraction: float = 0.50,
) -> ExposureMetrics:
    """Measure brightness/clipping and flag under-, over-exposure and flatness.

    ``image`` may be BGR or grayscale.  A crop is underexposed when its mean
    brightness drops below ``min_brightness`` or too many pixels fall below
    ``underexposed_threshold``.  Overexposure mirrors that rule above
    ``max_brightness`` / ``overexposed_threshold``.  Low contrast is a gray
    standard deviation below ``min_contrast_std``.
    """

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return _default_metrics()

    try:
        gray = to_gray(image)
        mean_brightness = float(gray.mean())
        contrast_std = float(gray.std())
        underexposed_fraction = float((gray < int(underexposed_threshold)).mean())
        overexposed_fraction = float((gray > int(overexposed_threshold)).mean())
        near_white_fraction = _near_white_fraction(image)
    except (ValueError, TypeError):  # pragma: no cover - defensive
        return _default_metrics()

    is_underexposed = bool(
        mean_brightness < float(min_brightness)
        or underexposed_fraction > float(max_underexposed_fraction)
    )
    is_overexposed = bool(
        mean_brightness > float(max_brightness)
        or overexposed_fraction > float(max_overexposed_fraction)
    )
    is_low_contrast = bool(contrast_std < float(min_contrast_std))

    return ExposureMetrics(
        mean_brightness=mean_brightness,
        contrast_std=contrast_std,
        underexposed_fraction=underexposed_fraction,
        overexposed_fraction=overexposed_fraction,
        near_white_fraction=near_white_fraction,
        is_underexposed=is_underexposed,
        is_overexposed=is_overexposed,
        is_low_contrast=is_low_contrast,
    )


__all__ = ["ExposureMetrics", "assess_exposure"]
