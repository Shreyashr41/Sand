"""Quality control on the cropped 7x9 sand region."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .config import Settings, load_settings
from .models import DetectionResult, QualityMetrics


def _empty_metrics(reasons: list[str], has_sand: bool = False) -> QualityMetrics:
    return QualityMetrics(
        width=0,
        height=0,
        aspect_ratio=0.0,
        sand_fraction=0.0,
        near_white_fraction=0.0,
        sharpness=0.0,
        brightness=0.0,
        has_sand=has_sand,
        is_acceptable=False,
        reasons=list(reasons),
    )


def evaluate_quality(
    crop: Optional[np.ndarray],
    detection: DetectionResult,
    cfg: Optional[Settings] = None,
) -> QualityMetrics:
    """Measure the crop and decide whether it can be auto-accepted."""

    cfg = cfg or load_settings()

    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        reasons = ["crop_failed"]
        if not detection.success or detection.quad is None:
            reasons.insert(0, "detection_failed")
        elif float(detection.confidence) < float(cfg.auto_accept_confidence):
            reasons.insert(0, "low_confidence")
        return _empty_metrics(reasons)

    height, width = int(crop.shape[0]), int(crop.shape[1])
    if height < 2 or width < 2:
        return _empty_metrics(["crop_too_small"])

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    sand_fraction = float(((saturation > 28) & (value > 70)).mean())

    blue, green, red = cv2.split(crop)
    minimum = np.minimum(np.minimum(blue, green), red)
    maximum = np.maximum(np.maximum(blue, green), red)
    near_white = (minimum > 210) & ((maximum.astype(np.int16) - minimum.astype(np.int16)) < 20)
    near_white_fraction = float(near_white.mean())

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    # Stored for reporting only; QC compares an orientation-independent ratio so
    # a landscape crop of the same portrait 7x9 grid is not rejected.
    aspect_ratio = float(height / max(1.0, float(width)))
    normalized_aspect = float(max(height, width) / max(1.0, float(min(height, width))))

    reasons: list[str] = []
    has_sand = True

    if not detection.success or detection.quad is None:
        reasons.append("detection_failed")
    elif float(detection.confidence) < float(cfg.auto_accept_confidence):
        reasons.append("low_confidence")

    if not (
        float(cfg.qc_min_aspect_ratio)
        <= normalized_aspect
        <= float(cfg.qc_max_aspect_ratio)
    ):
        reasons.append("aspect_ratio_out_of_range")

    if sand_fraction < float(cfg.min_sand_fraction):
        has_sand = False
        reasons.append("no_sand_detected")

    if near_white_fraction > float(cfg.max_near_white_fraction):
        reasons.append("too_much_near_white")

    return QualityMetrics(
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        sand_fraction=sand_fraction,
        near_white_fraction=near_white_fraction,
        sharpness=sharpness,
        brightness=brightness,
        has_sand=has_sand,
        is_acceptable=not reasons,
        reasons=reasons,
    )


__all__ = ["evaluate_quality"]
