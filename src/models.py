"""Dataclasses shared across the sand-grid pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class CrosshairPeak:
    """A single plus-shaped response peak found by the crosshair detector."""

    x: float
    y: float
    response: float
    gray: float
    blue_diff: float
    radius: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "response": round(float(self.response), 2),
            "gray": round(float(self.gray), 2),
            "blue_diff": round(float(self.blue_diff), 2),
            "radius": int(self.radius),
        }


@dataclass
class DetectionResult:
    """Result of locating the 7x9 grid's four blue corner marks."""

    success: bool
    method: str
    quad: Optional[np.ndarray] = None
    confidence: float = 0.0
    aspect_ratio: float = 0.0
    area_fraction: float = 0.0
    notes: str = ""
    peaks: List[CrosshairPeak] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.quad is not None:
            self.quad = np.asarray(self.quad, dtype=np.float32).reshape(4, 2)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "success": bool(self.success),
            "method": self.method,
            "quad": self.quad.tolist() if self.quad is not None else None,
            "confidence": round(float(self.confidence), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "area_fraction": round(float(self.area_fraction), 4),
            "notes": self.notes,
            "peaks": [peak.as_dict() for peak in self.peaks],
        }


@dataclass
class QualityMetrics:
    """Measurements made on a cropped 7x9 region plus a QC verdict."""

    width: int
    height: int
    aspect_ratio: float
    sand_fraction: float
    near_white_fraction: float
    sharpness: float
    brightness: float
    has_sand: bool = True
    is_acceptable: bool = False
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "sand_fraction": round(float(self.sand_fraction), 4),
            "near_white_fraction": round(float(self.near_white_fraction), 4),
            "sharpness": round(float(self.sharpness), 2),
            "brightness": round(float(self.brightness), 2),
            "has_sand": bool(self.has_sand),
            "is_acceptable": bool(self.is_acceptable),
            "reasons": list(self.reasons),
        }


@dataclass
class ProcessingRecord:
    """One input image's journey through the pipeline."""

    category: str
    filename: str
    source_path: str
    status: str  # "processed" | "review" | "error"
    destination_path: str = ""
    debug_path: str = ""
    detection_method: str = ""
    detection_success: bool = False
    confidence: float = 0.0
    aspect_ratio: float = 0.0
    area_fraction: float = 0.0
    sand_fraction: float = 0.0
    near_white_fraction: float = 0.0
    sharpness: float = 0.0
    brightness: float = 0.0
    width: int = 0
    height: int = 0
    reasons: List[str] = field(default_factory=list)
    notes: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "filename": self.filename,
            "source_path": self.source_path,
            "status": self.status,
            "destination_path": self.destination_path,
            "debug_path": self.debug_path,
            "detection_method": self.detection_method,
            "detection_success": bool(self.detection_success),
            "confidence": round(float(self.confidence), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "area_fraction": round(float(self.area_fraction), 4),
            "sand_fraction": round(float(self.sand_fraction), 4),
            "near_white_fraction": round(float(self.near_white_fraction), 4),
            "sharpness": round(float(self.sharpness), 2),
            "brightness": round(float(self.brightness), 2),
            "width": int(self.width),
            "height": int(self.height),
            "reasons": list(self.reasons),
            "notes": self.notes,
        }


@dataclass
class BatchSummary:
    """Aggregate counts and every record produced by a batch run."""

    total: int = 0
    processed: int = 0
    review: int = 0
    errors: int = 0
    categories: Dict[str, Dict[str, int]] = field(default_factory=dict)
    records: List[ProcessingRecord] = field(default_factory=list)
    dry_run: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "dry_run": bool(self.dry_run),
            "total": int(self.total),
            "processed": int(self.processed),
            "review": int(self.review),
            "errors": int(self.errors),
            "categories": {
                name: dict(counts) for name, counts in sorted(self.categories.items())
            },
            "records": [record.as_dict() for record in self.records],
        }


__all__ = [
    "BatchSummary",
    "CrosshairPeak",
    "DetectionResult",
    "ProcessingRecord",
    "QualityMetrics",
]
