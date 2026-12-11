"""Boundary detection facade.

The 7x9 grid boundary is defined exclusively by the four blue corner marks.
When those marks cannot be located the detector must never invent a quad; the
result is deliberately failed/low-confidence so the frame is routed to review.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .config import Settings, load_settings
from .crosshair_detector import detect_crosshair_quad
from .models import DetectionResult

MAX_FAILED_CONFIDENCE = 0.45


def detect_boundary(image: np.ndarray, cfg: Optional[Settings] = None) -> DetectionResult:
    """Return the detected 7x9 grid quad or a low-confidence failure."""

    cfg = cfg or load_settings()
    result = detect_crosshair_quad(image, cfg)

    if not result.success or result.quad is None:
        return DetectionResult(
            success=False,
            method="crosshair_quad",
            quad=None,
            confidence=min(MAX_FAILED_CONFIDENCE, max(0.0, float(result.confidence))),
            aspect_ratio=0.0,
            area_fraction=0.0,
            notes=f"crosshair_detection_failed: {result.notes}",
            peaks=result.peaks,
        )

    return result


__all__ = ["detect_boundary"]
