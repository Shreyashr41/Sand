"""Crop the detected 7x9 grid region."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .config import Settings, load_settings
from .geometry import (
    QuadValidationResult,
    expand_quad_margin,
    order_quad_points,
    perspective_crop_with_homography,
    validate_quad_geometry,
)
from .models import DetectionResult


@dataclass
class CropOutput:
    """Rich result of perspective crop generation (Module 1.2/1.3)."""

    cropped_image: Optional[np.ndarray] = None
    homography: Optional[np.ndarray] = None
    detected_corners: Optional[np.ndarray] = None
    expanded_corners: Optional[np.ndarray] = None
    quad_validation: Optional[QuadValidationResult] = None
    perspective_valid: bool = False
    cropping_complete: bool = False
    margin_clipped: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "cropped_image": (
                None if self.cropped_image is None else list(self.cropped_image.shape)
            ),
            "homography": (
                None if self.homography is None else self.homography.tolist()
            ),
            "detected_corners": (
                None
                if self.detected_corners is None
                else self.detected_corners.tolist()
            ),
            "expanded_corners": (
                None
                if self.expanded_corners is None
                else self.expanded_corners.tolist()
            ),
            "quad_validation": (
                None
                if self.quad_validation is None
                else self.quad_validation.as_dict()
            ),
            "perspective_valid": bool(self.perspective_valid),
            "cropping_complete": bool(self.cropping_complete),
            "margin_clipped": bool(self.margin_clipped),
        }


def _margin_was_clipped(
    quad: np.ndarray,
    margin_fraction: float,
    img_shape: tuple[int, int],
) -> bool:
    """Return ``True`` when the pre-clip margin expansion fell outside the image."""

    if margin_fraction <= 0.0:
        return False

    height, width = int(img_shape[0]), int(img_shape[1])
    factor = 1.0 + 2.0 * float(margin_fraction)
    centroid = quad.mean(axis=0)
    unclipped = centroid + (quad - centroid) * factor
    eps = 1e-6
    return bool(
        np.any(unclipped[:, 0] < -eps)
        or np.any(unclipped[:, 0] > float(width - 1) + eps)
        or np.any(unclipped[:, 1] < -eps)
        or np.any(unclipped[:, 1] > float(height - 1) + eps)
    )


def crop_with_metadata(
    image: np.ndarray,
    detection: DetectionResult,
    cfg: Optional[Settings] = None,
) -> CropOutput:
    """Expand the detected quad, perform one perspective warp and keep metadata."""

    cfg = cfg or load_settings()
    output = CropOutput()

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return output
    if detection is None or not detection.success or detection.quad is None:
        return output
    if image.ndim < 2:
        return output

    try:
        detected = order_quad_points(detection.quad)
    except (TypeError, ValueError):
        return output
    if not np.all(np.isfinite(detected)):
        return output

    output.detected_corners = detected
    shape = (int(image.shape[0]), int(image.shape[1]))

    try:
        output.quad_validation = validate_quad_geometry(detected, shape, cfg)
    except Exception:  # pragma: no cover - validation must never abort cropping
        output.quad_validation = None

    margin = max(0.0, float(cfg.safe_margin_fraction))
    output.margin_clipped = _margin_was_clipped(detected, margin, shape)
    expanded = expand_quad_margin(detected, margin, shape)
    output.expanded_corners = expanded

    warped, matrix, info = perspective_crop_with_homography(image, expanded)
    output.cropped_image = warped
    output.homography = matrix
    if warped is None or matrix is None:
        return output

    output.cropping_complete = True
    cond = info.get("homography_cond")
    max_cond = float(getattr(cfg.geometry, "max_homography_cond", 1000000.0))
    stable = (
        cond is not None
        and bool(np.isfinite(float(cond)))
        and float(cond) <= max_cond
    )
    geometry_ok = (
        output.quad_validation is None or bool(output.quad_validation.is_valid)
    )
    output.perspective_valid = bool(stable and geometry_ok)
    return output


def crop_from_detection(
    image: np.ndarray,
    detection: DetectionResult,
    cfg: Optional[Settings] = None,
) -> Optional[np.ndarray]:
    """Apply the safe margin and perspective-warp the detected quad."""

    return crop_with_metadata(image, detection, cfg).cropped_image


__all__ = ["CropOutput", "crop_from_detection", "crop_with_metadata"]
