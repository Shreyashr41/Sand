"""Unified image-quality report for a cropped 7x9 sand region (Module 1.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from ..config import Settings, load_settings
from ..models import DetectionResult, QualityMetrics
from .blur import BlurMetrics, assess_blur, to_gray
from .exposure import ExposureMetrics, assess_exposure


def _as_bgr(image: np.ndarray) -> np.ndarray:
    """Return a three-channel BGR view so HSV/sand logic is consistent."""

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _sand_fraction(image: np.ndarray) -> float:
    hsv = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    return float(((saturation > 28) & (value > 70)).mean())


@dataclass
class ImageQualityReport:
    """Every Module 1.5 measurement plus a single accept/review verdict."""

    # Geometry / dimensions.
    width: int
    height: int
    aspect_ratio: float
    normalized_aspect_ratio: float
    dimensions_valid: bool

    # Sand coverage.
    sand_fraction: float
    near_white_fraction: float
    has_sand: bool

    # Sharpness.
    sharpness: float
    laplacian_variance: float
    gradient_sharpness: float
    is_blurry: bool

    # Exposure / contrast.
    brightness: float
    contrast_std: float
    underexposed_fraction: float
    overexposed_fraction: float
    is_underexposed: bool
    is_overexposed: bool
    is_low_contrast: bool

    # Detection / pipeline flags.
    marker_confidence: float
    marker_confidence_valid: bool
    perspective_valid: bool
    cropping_complete: bool

    # Verdict.
    is_acceptable: bool
    status: str
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "normalized_aspect_ratio": round(float(self.normalized_aspect_ratio), 4),
            "dimensions_valid": bool(self.dimensions_valid),
            "sand_fraction": round(float(self.sand_fraction), 4),
            "near_white_fraction": round(float(self.near_white_fraction), 4),
            "has_sand": bool(self.has_sand),
            "sharpness": round(float(self.sharpness), 2),
            "laplacian_variance": round(float(self.laplacian_variance), 4),
            "gradient_sharpness": round(float(self.gradient_sharpness), 4),
            "is_blurry": bool(self.is_blurry),
            "brightness": round(float(self.brightness), 2),
            "contrast_std": round(float(self.contrast_std), 4),
            "underexposed_fraction": round(float(self.underexposed_fraction), 4),
            "overexposed_fraction": round(float(self.overexposed_fraction), 4),
            "is_underexposed": bool(self.is_underexposed),
            "is_overexposed": bool(self.is_overexposed),
            "is_low_contrast": bool(self.is_low_contrast),
            "marker_confidence": round(float(self.marker_confidence), 4),
            "marker_confidence_valid": bool(self.marker_confidence_valid),
            "perspective_valid": bool(self.perspective_valid),
            "cropping_complete": bool(self.cropping_complete),
            "is_acceptable": bool(self.is_acceptable),
            "status": self.status,
            "reasons": list(self.reasons),
        }

    def to_quality_metrics(self) -> QualityMetrics:
        """Project onto the legacy :class:`QualityMetrics` contract."""

        return QualityMetrics(
            width=int(self.width),
            height=int(self.height),
            aspect_ratio=float(self.aspect_ratio),
            sand_fraction=float(self.sand_fraction),
            near_white_fraction=float(self.near_white_fraction),
            sharpness=float(self.sharpness),
            brightness=float(self.brightness),
            has_sand=bool(self.has_sand),
            is_acceptable=bool(self.is_acceptable),
            reasons=list(self.reasons),
        )


def _zero_blur(threshold: float) -> BlurMetrics:
    return BlurMetrics(
        laplacian_variance=0.0,
        gradient_sharpness=0.0,
        is_blurry=True,
        threshold=float(threshold),
    )


def _zero_exposure() -> ExposureMetrics:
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


def assess_image_quality(
    crop: Optional[np.ndarray],
    detection: Optional[DetectionResult] = None,
    cfg: Optional[Settings] = None,
    *,
    crop_output: Any = None,
    perspective_valid: Optional[bool] = None,
    cropping_complete: Optional[bool] = None,
) -> ImageQualityReport:
    """Measure a crop and decide whether it can be auto-accepted.

    ``cfg`` defaults to :func:`load_settings`, which reads
    ``config/settings.yaml`` and therefore enables every Module 1.5 gate.  A
    directly constructed :class:`Settings` keeps the gates disabled for
    backward compatibility with the Phase 1 flat-crop tests.

    ``perspective_valid`` / ``cropping_complete`` are read from ``crop_output``
    (a :class:`~src.cropper.CropOutput`) unless explicitly supplied.
    """

    cfg = cfg or load_settings()

    if crop_output is not None:
        if perspective_valid is None:
            perspective_valid = getattr(crop_output, "perspective_valid", None)
        if cropping_complete is None:
            cropping_complete = getattr(crop_output, "cropping_complete", None)

    valid_crop = (
        crop is not None and isinstance(crop, np.ndarray) and crop.size > 0
    )
    height = int(crop.shape[0]) if valid_crop else 0
    width = int(crop.shape[1]) if valid_crop else 0
    too_small = bool(valid_crop and (height < 2 or width < 2))
    has_pixels = bool(valid_crop and not too_small)

    reasons: list[str] = []
    has_sand = False

    # -- detection ---------------------------------------------------------
    detection_failed = bool(
        detection is not None
        and (not detection.success or detection.quad is None)
    )
    low_confidence = bool(
        detection is not None
        and not detection_failed
        and float(detection.confidence) < float(cfg.auto_accept_confidence)
    )

    if detection_failed:
        reasons.append("detection_failed")
    elif low_confidence:
        reasons.append("low_confidence")

    # -- crop availability -------------------------------------------------
    if not valid_crop:
        reasons.append("crop_failed")
    elif too_small:
        reasons.append("crop_too_small")

    # -- measurements ------------------------------------------------------
    quality = cfg.quality
    if has_pixels:
        blur = assess_blur(
            crop, min_laplacian_variance=quality.min_laplacian_variance
        )
        exposure = assess_exposure(
            crop,
            min_brightness=quality.min_brightness,
            max_brightness=quality.max_brightness,
            min_contrast_std=quality.min_contrast_std,
            underexposed_threshold=quality.underexposed_threshold,
            max_underexposed_fraction=quality.max_underexposed_fraction,
            overexposed_threshold=quality.overexposed_threshold,
            max_overexposed_fraction=quality.max_overexposed_fraction,
        )
        sand_fraction = _sand_fraction(crop)
        near_white_fraction = exposure.near_white_fraction
        aspect_ratio = float(height / max(1.0, float(width)))
        normalized_aspect_ratio = float(
            max(height, width) / max(1.0, float(min(height, width)))
        )
    else:
        blur = _zero_blur(quality.min_laplacian_variance)
        exposure = _zero_exposure()
        sand_fraction = 0.0
        near_white_fraction = 0.0
        aspect_ratio = 0.0
        normalized_aspect_ratio = 0.0

    # -- geometry / pipeline gates ----------------------------------------
    if has_pixels:
        if perspective_valid is False:
            reasons.append("invalid_perspective")
        if cropping_complete is False:
            reasons.append("incomplete_crop")

        if not (
            float(cfg.qc_min_aspect_ratio)
            <= normalized_aspect_ratio
            <= float(cfg.qc_max_aspect_ratio)
        ):
            reasons.append("aspect_ratio_out_of_range")

        if sand_fraction < float(cfg.min_sand_fraction):
            has_sand = False
            reasons.append("no_sand_detected")
        else:
            has_sand = True

        if near_white_fraction > float(cfg.max_near_white_fraction):
            reasons.append("too_much_near_white")

        # -- quality gates (Module 1.5) -----------------------------------
        if bool(quality.blur_detection) and blur.is_blurry:
            reasons.append("blurry_image")
        if bool(quality.exposure_detection):
            if exposure.is_underexposed:
                reasons.append("underexposed")
            if exposure.is_overexposed:
                reasons.append("overexposed")
        if bool(quality.contrast_detection) and exposure.is_low_contrast:
            reasons.append("low_contrast")

    is_acceptable = bool(has_pixels and not reasons)
    status = "accepted" if is_acceptable else "review"

    if detection is not None:
        marker_confidence = float(detection.confidence)
        marker_confidence_valid = bool(
            detection.success
            and detection.quad is not None
            and marker_confidence >= float(cfg.auto_accept_confidence)
        )
    else:
        marker_confidence = 0.0
        marker_confidence_valid = False

    return ImageQualityReport(
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        normalized_aspect_ratio=normalized_aspect_ratio,
        dimensions_valid=has_pixels,
        sand_fraction=sand_fraction,
        near_white_fraction=near_white_fraction,
        has_sand=has_sand,
        sharpness=blur.laplacian_variance,
        laplacian_variance=blur.laplacian_variance,
        gradient_sharpness=blur.gradient_sharpness,
        is_blurry=blur.is_blurry,
        brightness=exposure.mean_brightness,
        contrast_std=exposure.contrast_std,
        underexposed_fraction=exposure.underexposed_fraction,
        overexposed_fraction=exposure.overexposed_fraction,
        is_underexposed=exposure.is_underexposed,
        is_overexposed=exposure.is_overexposed,
        is_low_contrast=exposure.is_low_contrast,
        marker_confidence=marker_confidence,
        marker_confidence_valid=marker_confidence_valid,
        perspective_valid=(
            has_pixels if perspective_valid is None else bool(perspective_valid)
        ),
        cropping_complete=(
            has_pixels if cropping_complete is None else bool(cropping_complete)
        ),
        is_acceptable=is_acceptable,
        status=status,
        reasons=reasons,
    )


__all__ = ["ImageQualityReport", "assess_image_quality"]
