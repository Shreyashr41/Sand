"""Quality control on the cropped 7x9 sand region.

This module is a thin compatibility layer over :mod:`src.quality`.  All metric
and gate logic lives in :func:`src.quality.image_quality.assess_image_quality`
so there is exactly one implementation.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .config import Settings
from .models import DetectionResult, QualityMetrics
from .quality.image_quality import ImageQualityReport, assess_image_quality


def evaluate_quality(
    crop: Optional[np.ndarray],
    detection: Optional[DetectionResult],
    cfg: Optional[Settings] = None,
) -> QualityMetrics:
    """Measure the crop and decide whether it can be auto-accepted."""

    return assess_image_quality(crop, detection, cfg).to_quality_metrics()


def evaluate_quality_detailed(
    crop: Optional[np.ndarray],
    detection: Optional[DetectionResult] = None,
    cfg: Optional[Settings] = None,
    **kwargs: Any,
) -> ImageQualityReport:
    """Return the full Module 1.5 report instead of legacy metrics."""

    return assess_image_quality(crop, detection, cfg, **kwargs)


__all__ = ["evaluate_quality", "evaluate_quality_detailed"]
