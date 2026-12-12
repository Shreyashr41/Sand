"""Typed dataclasses shared across SandVision Module 2 (src/enhancement)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class EnhancedInputRecord:
    """Validated Module 1 crop joined with Module 0/1 metadata and calibration."""

    image_id: str
    category_name: str
    category_id: int
    size_microns: Optional[int]
    filename: str
    source_path: Path
    width: int = 0
    height: int = 0
    calibration_present: bool = False
    calibration_status: str = "missing"
    pixels_per_inch: float = 0.0
    microns_per_pixel: float = 0.0
    low_resolution_warning: bool = False
    orientation: str = "portrait"
    detected_corners: Dict[str, List[float]] = field(default_factory=dict)
    homography_matrix: Optional[List[List[float]]] = None
    valid: bool = True
    error: Optional[str] = None
    image: Optional[np.ndarray] = field(default=None, repr=False)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "category_name": self.category_name,
            "category_id": int(self.category_id),
            "size_microns": self.size_microns,
            "filename": self.filename,
            "source_path": str(self.source_path),
            "width": int(self.width),
            "height": int(self.height),
            "calibration_present": bool(self.calibration_present),
            "calibration_status": self.calibration_status,
            "pixels_per_inch": round(float(self.pixels_per_inch), 4),
            "microns_per_pixel": round(float(self.microns_per_pixel), 4),
            "low_resolution_warning": bool(self.low_resolution_warning),
            "orientation": self.orientation,
            "valid": bool(self.valid),
            "error": self.error,
        }


@dataclass
class IlluminationResult:
    """Output from Module 2.2 illumination normalization."""

    method: str
    image: np.ndarray = field(repr=False)
    background_map: Optional[np.ndarray] = field(default=None, repr=False)
    params: Dict[str, Any] = field(default_factory=dict)
    background_uniformity_before: float = 0.0
    background_uniformity_after: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "params": dict(self.params),
            "background_uniformity_before": round(float(self.background_uniformity_before), 4),
            "background_uniformity_after": round(float(self.background_uniformity_after), 4),
        }


@dataclass
class DenoiseResult:
    """Output from Module 2.3 denoising."""

    method: str
    image: np.ndarray = field(repr=False)
    params: Dict[str, Any] = field(default_factory=dict)
    noise_level_before: float = 0.0
    noise_level_after: float = 0.0
    edge_retention: float = 1.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "params": dict(self.params),
            "noise_level_before": round(float(self.noise_level_before), 4),
            "noise_level_after": round(float(self.noise_level_after), 4),
            "edge_retention": round(float(self.edge_retention), 4),
        }


@dataclass
class ContrastResult:
    """Output from Module 2.4 contrast enhancement."""

    method: str
    image_bgr: np.ndarray = field(repr=False)
    image_gray: Optional[np.ndarray] = field(default=None, repr=False)
    params: Dict[str, Any] = field(default_factory=dict)
    contrast_std_before: float = 0.0
    contrast_std_after: float = 0.0
    clipped_fraction: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "params": dict(self.params),
            "contrast_std_before": round(float(self.contrast_std_before), 4),
            "contrast_std_after": round(float(self.contrast_std_after), 4),
            "clipped_fraction": round(float(self.clipped_fraction), 6),
        }


@dataclass
class GridDetectionResult:
    """Output from Module 2.5 multi-approach grid line detector."""

    horizontal_mask: np.ndarray = field(repr=False)
    vertical_mask: np.ndarray = field(repr=False)
    combined_mask: np.ndarray = field(repr=False)
    confidence_map: np.ndarray = field(repr=False)
    particle_protection_mask: np.ndarray = field(repr=False)
    horizontal_positions: List[float] = field(default_factory=list)
    vertical_positions: List[float] = field(default_factory=list)
    horizontal_confidences: List[float] = field(default_factory=list)
    vertical_confidences: List[float] = field(default_factory=list)
    overall_confidence: float = 0.0
    coverage_fraction: float = 0.0
    approach_scores: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "horizontal_line_count": len(self.horizontal_positions),
            "vertical_line_count": len(self.vertical_positions),
            "horizontal_positions": [round(float(x), 2) for x in self.horizontal_positions],
            "vertical_positions": [round(float(x), 2) for x in self.vertical_positions],
            "horizontal_confidences": [round(float(x), 4) for x in self.horizontal_confidences],
            "vertical_confidences": [round(float(x), 4) for x in self.vertical_confidences],
            "overall_confidence": round(float(self.overall_confidence), 4),
            "coverage_fraction": round(float(self.coverage_fraction), 6),
            "approach_scores": dict(self.approach_scores),
            "notes": self.notes,
        }


@dataclass
class GridSuppressionResult:
    """Output from Module 2.6 grid suppression."""

    method: str
    suppressed_image: np.ndarray = field(repr=False)
    minimal_enhanced_image: np.ndarray = field(repr=False)
    effective_mask: np.ndarray = field(repr=False)
    params: Dict[str, Any] = field(default_factory=dict)
    modified_fraction: float = 0.0
    protected_fraction: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "params": dict(self.params),
            "modified_fraction": round(float(self.modified_fraction), 6),
            "protected_fraction": round(float(self.protected_fraction), 6),
        }


@dataclass
class NormalizedImageBundle:
    """All seven standardized Module 2.7 image representations."""

    image_id: str
    category_name: str
    filename: str
    original_crop: np.ndarray = field(repr=False)
    illumination_corrected: np.ndarray = field(repr=False)
    denoised: np.ndarray = field(repr=False)
    contrast_enhanced: np.ndarray = field(repr=False)
    grid_mask: np.ndarray = field(repr=False)
    grid_suppressed: np.ndarray = field(repr=False)
    segmentation_ready: np.ndarray = field(repr=False)
    contrast_gray: Optional[np.ndarray] = field(default=None, repr=False)
    dimensions_match: bool = True

    def as_dict(self) -> Dict[str, Any]:
        h, w = self.original_crop.shape[:2]
        return {
            "image_id": self.image_id,
            "category_name": self.category_name,
            "filename": self.filename,
            "width": int(w),
            "height": int(h),
            "dimensions_match": bool(self.dimensions_match),
        }


@dataclass
class EnhancementQualityMetrics:
    """Module 2.8 quantitative grid-suppression, detail-preservation, and integrity metrics."""

    # Grid suppression metrics.
    estimated_grid_coverage: float = 0.0
    grid_line_residual_intensity: float = 0.0
    horizontal_line_residual: float = 0.0
    vertical_line_residual: float = 0.0
    grid_mask_confidence: float = 0.0
    percent_image_modified: float = 0.0

    # Detail preservation metrics.
    edge_preservation_score: float = 0.0
    gradient_magnitude_retention: float = 0.0
    local_contrast_retention: float = 0.0
    laplacian_variance_retention: float = 0.0
    non_grid_ssim: float = 0.0

    # Integrity metrics.
    dimensions_retained: bool = True
    no_empty_regions: bool = True
    no_nan_inf: bool = True
    valid_encoding: bool = True
    calibration_preserved: bool = True
    no_corruption: bool = True

    # Combined verdict.
    status: str = "accepted"  # accepted | review | rejected
    is_acceptable: bool = True
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "estimated_grid_coverage": round(float(self.estimated_grid_coverage), 6),
            "grid_line_residual_intensity": round(float(self.grid_line_residual_intensity), 4),
            "horizontal_line_residual": round(float(self.horizontal_line_residual), 4),
            "vertical_line_residual": round(float(self.vertical_line_residual), 4),
            "grid_mask_confidence": round(float(self.grid_mask_confidence), 4),
            "percent_image_modified": round(float(self.percent_image_modified), 4),
            "edge_preservation_score": round(float(self.edge_preservation_score), 4),
            "gradient_magnitude_retention": round(float(self.gradient_magnitude_retention), 4),
            "local_contrast_retention": round(float(self.local_contrast_retention), 4),
            "laplacian_variance_retention": round(float(self.laplacian_variance_retention), 4),
            "non_grid_ssim": round(float(self.non_grid_ssim), 4),
            "dimensions_retained": bool(self.dimensions_retained),
            "no_empty_regions": bool(self.no_empty_regions),
            "no_nan_inf": bool(self.no_nan_inf),
            "valid_encoding": bool(self.valid_encoding),
            "calibration_preserved": bool(self.calibration_preserved),
            "no_corruption": bool(self.no_corruption),
            "status": self.status,
            "is_acceptable": bool(self.is_acceptable),
            "reasons": list(self.reasons),
        }


@dataclass
class EnhancementRecord:
    """Manifest/summary record for one image processed by Module 2."""

    image_id: str
    category: str
    category_id: int
    size_microns: Optional[int]
    filename: str
    source_path: str
    output_path: str = ""
    minimal_enhanced_path: str = ""
    grid_mask_path: str = ""
    comparison_path: str = ""
    debug_grid_path: str = ""
    debug_suppression_path: str = ""
    status: str = "accepted"  # accepted | review | rejected | error
    width: int = 0
    height: int = 0
    pixels_per_inch: float = 0.0
    microns_per_pixel: float = 0.0
    calibration_status: str = ""
    low_resolution_warning: bool = False
    illumination_method: str = ""
    denoising_method: str = ""
    contrast_method: str = ""
    suppression_method: str = ""
    grid_confidence: float = 0.0
    grid_coverage: float = 0.0
    grid_residual_intensity: float = 0.0
    horizontal_residual: float = 0.0
    vertical_residual: float = 0.0
    percent_image_modified: float = 0.0
    edge_preservation_score: float = 0.0
    gradient_retention: float = 0.0
    local_contrast_retention: float = 0.0
    laplacian_retention: float = 0.0
    non_grid_ssim: float = 0.0
    dimensions_retained: bool = True
    reasons: List[str] = field(default_factory=list)
    notes: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "category": self.category,
            "category_id": int(self.category_id),
            "size_microns": self.size_microns,
            "filename": self.filename,
            "source_path": self.source_path,
            "output_path": self.output_path,
            "minimal_enhanced_path": self.minimal_enhanced_path,
            "grid_mask_path": self.grid_mask_path,
            "comparison_path": self.comparison_path,
            "debug_grid_path": self.debug_grid_path,
            "debug_suppression_path": self.debug_suppression_path,
            "status": self.status,
            "width": int(self.width),
            "height": int(self.height),
            "pixels_per_inch": round(float(self.pixels_per_inch), 4),
            "microns_per_pixel": round(float(self.microns_per_pixel), 4),
            "calibration_status": self.calibration_status,
            "low_resolution_warning": bool(self.low_resolution_warning),
            "illumination_method": self.illumination_method,
            "denoising_method": self.denoising_method,
            "contrast_method": self.contrast_method,
            "suppression_method": self.suppression_method,
            "grid_confidence": round(float(self.grid_confidence), 4),
            "grid_coverage": round(float(self.grid_coverage), 6),
            "grid_residual_intensity": round(float(self.grid_residual_intensity), 4),
            "horizontal_residual": round(float(self.horizontal_residual), 4),
            "vertical_residual": round(float(self.vertical_residual), 4),
            "percent_image_modified": round(float(self.percent_image_modified), 4),
            "edge_preservation_score": round(float(self.edge_preservation_score), 4),
            "gradient_retention": round(float(self.gradient_retention), 4),
            "local_contrast_retention": round(float(self.local_contrast_retention), 4),
            "laplacian_retention": round(float(self.laplacian_retention), 4),
            "non_grid_ssim": round(float(self.non_grid_ssim), 4),
            "dimensions_retained": bool(self.dimensions_retained),
            "reasons": list(self.reasons),
            "notes": self.notes,
        }


@dataclass
class EnhancementBatchSummary:
    """Aggregate summary of a Module 2 run."""

    stage: str = "all"
    dry_run: bool = False
    total: int = 0
    accepted: int = 0
    review: int = 0
    rejected: int = 0
    errors: int = 0
    categories: Dict[str, Dict[str, int]] = field(default_factory=dict)
    records: List[EnhancementRecord] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "dry_run": bool(self.dry_run),
            "total": int(self.total),
            "accepted": int(self.accepted),
            "review": int(self.review),
            "rejected": int(self.rejected),
            "errors": int(self.errors),
            "categories": {
                k: dict(v) for k, v in sorted(self.categories.items())
            },
            "records": [r.as_dict() for r in self.records],
        }


__all__ = [
    "ContrastResult",
    "DenoiseResult",
    "EnhancedInputRecord",
    "EnhancementBatchSummary",
    "EnhancementQualityMetrics",
    "EnhancementRecord",
    "GridDetectionResult",
    "GridSuppressionResult",
    "IlluminationResult",
    "NormalizedImageBundle",
]
