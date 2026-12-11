"""Blur / sharpness measurement (Module 1.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel ``uint8`` view for BGR or grayscale input."""

    if image.ndim == 2:
        return image
    if image.ndim == 3:
        if image.shape[2] == 1:
            return image[:, :, 0]
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape!r}")


@dataclass
class BlurMetrics:
    """Laplacian and gradient sharpness measurements plus a blur verdict."""

    laplacian_variance: float
    gradient_sharpness: float
    is_blurry: bool
    threshold: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "laplacian_variance": round(float(self.laplacian_variance), 4),
            "gradient_sharpness": round(float(self.gradient_sharpness), 4),
            "is_blurry": bool(self.is_blurry),
            "threshold": round(float(self.threshold), 4),
        }


def _default_metrics(threshold: float) -> BlurMetrics:
    return BlurMetrics(
        laplacian_variance=0.0,
        gradient_sharpness=0.0,
        is_blurry=True,
        threshold=float(threshold),
    )


def assess_blur(
    image: np.ndarray,
    *,
    min_laplacian_variance: float = 8.0,
) -> BlurMetrics:
    """Measure sharpness with the variance of the Laplacian.

    ``image`` may be BGR or grayscale.  ``is_blurry`` is ``True`` when the
    Laplacian variance falls below ``min_laplacian_variance``.
    """

    threshold = float(min_laplacian_variance)
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return _default_metrics(threshold)

    try:
        gray = to_gray(image)
        laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_sharpness = float(np.hypot(grad_x, grad_y).mean())
    except cv2.error:  # pragma: no cover - defensive for degenerate images
        return _default_metrics(threshold)

    return BlurMetrics(
        laplacian_variance=laplacian_variance,
        gradient_sharpness=gradient_sharpness,
        is_blurry=laplacian_variance < threshold,
        threshold=threshold,
    )


__all__ = ["BlurMetrics", "assess_blur", "to_gray"]
