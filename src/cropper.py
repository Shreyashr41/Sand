"""Crop the detected 7x9 grid region."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .config import Settings, load_settings
from .geometry import expand_quad_margin, perspective_crop
from .models import DetectionResult


def crop_from_detection(
    image: np.ndarray,
    detection: DetectionResult,
    cfg: Optional[Settings] = None,
) -> Optional[np.ndarray]:
    """Apply the safe margin and perspective-warp the detected quad."""

    cfg = cfg or load_settings()
    if image is None or detection is None or not detection.success:
        return None
    if detection.quad is None:
        return None

    quad = expand_quad_margin(
        detection.quad,
        float(cfg.safe_margin_fraction),
        image.shape[:2],
    )
    return perspective_crop(image, quad)


__all__ = ["crop_from_detection"]
