"""Physical 7x9 grid calibration (Module 1.4).

The physical reference sheet is a 7x9 grid of 1-inch x 1-inch cells
(177.8 mm x 228.6 mm).  Once the sheet corners have been perspective-corrected
we know that the rectified grid spans 7 inches across and 9 inches down (or the
other way around after a 90-degree camera rotation), which is enough to convert
pixels to millimetres / microns.

The key detail is that the *unexpanded* detected corners are projected through
the warp homography.  Using the expanded (safe-margin padded) quad would inflate
the measured grid and bias the pixels-per-inch estimate.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .config import Settings, load_settings
from .geometry import order_quad_points

MM_PER_INCH = 25.4
MICRONS_PER_MM = 1000.0
MICRONS_PER_INCH = MM_PER_INCH * MICRONS_PER_MM  # 25400.0

#: Smallest particle class in the SandVision dataset (53 microns).
SMALLEST_PARTICLE_MICRONS = 53.0

_CORNER_NAMES = ("TL", "TR", "BR", "BL")


def undistort_with_intrinsics(
    image: np.ndarray,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, bool]:
    """Optionally remove lens distortion using camera intrinsics.

    This is an extension hook for a future intrinsics-calibrated camera.  When
    either ``camera_matrix`` or ``dist_coeffs`` is missing the input image is
    returned unchanged with ``False``; otherwise ``cv2.undistort`` is applied
    and ``True`` is returned.
    """

    if not isinstance(image, np.ndarray) or image.size == 0:
        return image, False
    if camera_matrix is None or dist_coeffs is None:
        return image, False

    try:
        matrix = np.asarray(camera_matrix, dtype=np.float64)
        distortion = np.asarray(dist_coeffs, dtype=np.float64)
    except (TypeError, ValueError):
        return image, False
    if matrix.shape != (3, 3) or distortion.size == 0:
        return image, False
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(distortion)):
        return image, False

    try:
        undistorted = cv2.undistort(image, matrix, distortion)
    except cv2.error:  # pragma: no cover - defensive guard
        return image, False
    if undistorted is None or undistorted.size == 0:
        return image, False
    return undistorted, True


def _grid_payload(cfg: Settings) -> dict[str, Any]:
    grid = getattr(cfg, "grid", None)
    return {
        "columns": int(getattr(grid, "columns", 7)),
        "rows": int(getattr(grid, "rows", 9)),
        "cell_width_mm": round(float(getattr(grid, "cell_width_mm", MM_PER_INCH)), 6),
        "cell_height_mm": round(float(getattr(grid, "cell_height_mm", MM_PER_INCH)), 6),
        "physical_width_mm": round(
            float(getattr(grid, "physical_width_mm", 7.0 * MM_PER_INCH)), 6
        ),
        "physical_height_mm": round(
            float(getattr(grid, "physical_height_mm", 9.0 * MM_PER_INCH)), 6
        ),
    }


def _empty_calibration(
    *,
    target_microns: float = SMALLEST_PARTICLE_MICRONS,
    warnings: Optional[Sequence[str]] = None,
    undistortion_applied: bool = False,
    orientation: str = "unknown",
) -> dict[str, Any]:
    return {
        "pixels_per_inch": 0.0,
        "pixels_per_inch_x": 0.0,
        "pixels_per_inch_y": 0.0,
        "pixels_per_mm_x": 0.0,
        "pixels_per_mm_y": 0.0,
        "microns_per_pixel": 0.0,
        "microns_per_pixel_x": 0.0,
        "microns_per_pixel_y": 0.0,
        "nonuniform_scaling_fraction": 0.0,
        "calibration_status": "failed",
        "calibration_confidence": 0.0,
        "low_resolution_warning": False,
        "pixels_per_smallest_particle": 0.0,
        "smallest_particle_microns": round(float(target_microns), 6),
        "warnings": list(warnings or []),
        "intrinsic_undistortion_applied": bool(undistortion_applied),
        "orientation": orientation,
    }


def _round_or_none(value: Any, digits: int = 6) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _round_number(value: Any, digits: int = 6) -> float:
    """Round to ``digits`` but map non-finite values to ``0.0``."""

    rounded = _round_or_none(value, digits)
    return 0.0 if rounded is None else rounded


def _corners_payload(corners: np.ndarray) -> dict[str, Any]:
    return {
        name: [round(float(corners[index, 0]), 4), round(float(corners[index, 1]), 4)]
        for index, name in enumerate(_CORNER_NAMES)
    }


def _homography_payload(
    matrix: Optional[np.ndarray], cond: Optional[float]
) -> dict[str, Any]:
    if matrix is None:
        return {"matrix": None, "cond": None}
    return {
        "matrix": [
            [round(float(value), 8) for value in row] for row in matrix.tolist()
        ],
        "cond": _round_or_none(cond),
    }


@dataclass
class CalibrationResult:
    """One image's physical calibration record (Section 4 JSON schema)."""

    image_id: Optional[str] = None
    category_name: Optional[str] = None
    size_microns: Optional[float] = None
    grid: dict[str, Any] = field(default_factory=dict)
    detected_corners: dict[str, Any] = field(default_factory=dict)
    homography: dict[str, Any] = field(default_factory=dict)
    output_dimensions: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    quality: Optional[dict[str, Any]] = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "image_id": self.image_id,
            "category_name": self.category_name,
            "size_microns": (
                None if self.size_microns is None else float(self.size_microns)
            ),
            "grid": dict(self.grid),
            "detected_corners": dict(self.detected_corners),
            "homography": dict(self.homography),
            "output_dimensions": dict(self.output_dimensions),
            "calibration": dict(self.calibration),
        }
        if self.quality is not None:
            payload["quality"] = dict(self.quality)
        return payload


def _as_quality_dict(quality: Any) -> Optional[dict[str, Any]]:
    if quality is None:
        return None
    if isinstance(quality, Mapping):
        return dict(quality)
    as_dict = getattr(quality, "as_dict", None)
    if callable(as_dict):
        result = as_dict()
        return dict(result) if isinstance(result, Mapping) else None
    return None


def calibrate_from_crop(
    crop: Any = None,
    homography: Optional[np.ndarray] = None,
    detected_corners: Optional[np.ndarray] = None,
    cfg: Optional[Settings] = None,
    *,
    image_id: Optional[str] = None,
    category_name: Optional[str] = None,
    size_microns: Optional[float] = None,
    quality: Any = None,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
) -> CalibrationResult:
    """Calibrate a rectified crop using the physical 7x9 reference grid.

    ``crop`` may be the warped image or a :class:`src.cropper.CropOutput`; when a
    crop output is supplied, ``homography`` / ``detected_corners`` default to the
    values stored on it.  ``detected_corners`` must be the *unexpanded*
    ``[TL, TR, BR, BL]`` corners so safe-margin padding cannot bias the scale.
    """

    cfg = cfg or load_settings()
    calibration_cfg = getattr(cfg, "calibration", cfg)
    grid_cfg = getattr(cfg, "grid", None)
    columns = int(getattr(grid_cfg, "columns", 7))
    rows = int(getattr(grid_cfg, "rows", 9))

    # Accept a CropOutput as the first positional argument for convenience.
    if crop is not None and not isinstance(crop, np.ndarray) and hasattr(
        crop, "cropped_image"
    ):
        crop_output = crop
        if homography is None:
            homography = getattr(crop_output, "homography", None)
        if detected_corners is None:
            detected_corners = getattr(crop_output, "detected_corners", None)
        if quality is None:
            quality = getattr(crop_output, "quality", None)
        crop = getattr(crop_output, "cropped_image", None)

    crop_array = crop if isinstance(crop, np.ndarray) and crop.size > 0 else None
    quality_dict = _as_quality_dict(quality)

    output_width = int(crop_array.shape[1]) if crop_array is not None else 0
    output_height = int(crop_array.shape[0]) if crop_array is not None else 0

    undistortion_applied = False
    if crop_array is not None:
        crop_array, undistortion_applied = undistort_with_intrinsics(
            crop_array, camera_matrix, dist_coeffs
        )
        if crop_array is not None and crop_array.size > 0:
            output_width = int(crop_array.shape[1])
            output_height = int(crop_array.shape[0])

    try:
        size_value = None if size_microns is None else float(size_microns)
    except (TypeError, ValueError):
        size_value = None
    target_microns = (
        size_value
        if size_value is not None and size_value < SMALLEST_PARTICLE_MICRONS
        else SMALLEST_PARTICLE_MICRONS
    )

    base_kwargs = {
        "image_id": image_id,
        "category_name": category_name,
        "size_microns": size_value,
        "grid": _grid_payload(cfg),
        "output_dimensions": {"width": output_width, "height": output_height},
        "quality": quality_dict,
    }

    # -- Input validation -------------------------------------------------
    if homography is None:
        return CalibrationResult(
            homography=_homography_payload(None, None),
            detected_corners={},
            calibration=_empty_calibration(
                target_microns=target_microns,
                warnings=["invalid_homography"],
                undistortion_applied=undistortion_applied,
            ),
            **base_kwargs,
        )

    try:
        matrix = np.asarray(homography, dtype=np.float64)
    except (TypeError, ValueError):
        matrix = None
    if matrix is None or matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return CalibrationResult(
            homography=_homography_payload(None, None),
            detected_corners={},
            calibration=_empty_calibration(
                target_microns=target_microns,
                warnings=["invalid_homography"],
                undistortion_applied=undistortion_applied,
            ),
            **base_kwargs,
        )

    try:
        raw_corners = np.asarray(detected_corners, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        raw_corners = None
    if raw_corners is None or raw_corners.shape != (4, 2) or not np.all(
        np.isfinite(raw_corners)
    ):
        return CalibrationResult(
            detected_corners={},
            homography=_homography_payload(matrix, _safe_cond(matrix)),
            calibration=_empty_calibration(
                target_microns=target_microns,
                warnings=["invalid_detected_corners"],
                undistortion_applied=undistortion_applied,
            ),
            **base_kwargs,
        )

    ordered = order_quad_points(raw_corners)
    detected_payload = _corners_payload(ordered)

    projected = cv2.perspectiveTransform(
        ordered.reshape(1, 4, 2).astype(np.float64), matrix
    )
    if projected is None:
        projected_corners = None
    else:
        projected_corners = np.asarray(projected, dtype=np.float64).reshape(4, 2)

    homography_payload = _homography_payload(matrix, _safe_cond(matrix))
    if projected_corners is None or not np.all(np.isfinite(projected_corners)):
        return CalibrationResult(
            detected_corners=detected_payload,
            homography=homography_payload,
            calibration=_empty_calibration(
                target_microns=target_microns,
                warnings=["invalid_projected_corners"],
                undistortion_applied=undistortion_applied,
            ),
            **base_kwargs,
        )

    tl, tr, br, bl = projected_corners
    grid_px_w = 0.5 * (
        float(np.linalg.norm(tr - tl)) + float(np.linalg.norm(br - bl))
    )
    grid_px_h = 0.5 * (
        float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr))
    )
    physically_finite = bool(np.isfinite(grid_px_w) and np.isfinite(grid_px_h))

    if grid_px_h >= grid_px_w:
        orientation = "portrait"
        inches_x = float(columns)
        inches_y = float(rows)
    else:
        orientation = "landscape"
        inches_x = float(rows)
        inches_y = float(columns)

    ppi_x = grid_px_w / inches_x if inches_x > 0.0 else 0.0
    ppi_y = grid_px_h / inches_y if inches_y > 0.0 else 0.0
    ppi = 0.5 * (ppi_x + ppi_y)

    min_ppi = float(getattr(calibration_cfg, "min_valid_ppi", 10.0))
    max_ppi = float(getattr(calibration_cfg, "max_valid_ppi", 20000.0))
    ppi_in_range = bool(
        physically_finite
        and np.isfinite(ppi_x)
        and np.isfinite(ppi_y)
        and np.isfinite(ppi)
        and ppi_x > 0.0
        and ppi_y > 0.0
        and min_ppi <= ppi_x <= max_ppi
        and min_ppi <= ppi_y <= max_ppi
    )

    ppmm_x = ppi_x / MM_PER_INCH
    ppmm_y = ppi_y / MM_PER_INCH
    mpp_x = MICRONS_PER_INCH / ppi_x if ppi_x > 0.0 else 0.0
    mpp_y = MICRONS_PER_INCH / ppi_y if ppi_y > 0.0 else 0.0
    mpp = MICRONS_PER_INCH / ppi if ppi > 0.0 else 0.0

    nonuniform = 0.0
    if ppi > 0.0 and np.isfinite(ppi_x) and np.isfinite(ppi_y):
        nonuniform = abs(ppi_x - ppi_y) / max(ppi_x, ppi_y, 1e-9)

    warnings: list[str] = []
    if not ppi_in_range:
        warnings.append("ppi_out_of_range")

    max_nonuniform = float(
        getattr(calibration_cfg, "max_nonuniform_scaling_fraction", 0.08)
    )
    if nonuniform > max_nonuniform:
        warnings.append("nonuniform_scaling_warning")

    warn_low_res = bool(
        getattr(calibration_cfg, "warn_on_low_resolution", True)
    )
    min_pixels = float(
        getattr(
            calibration_cfg, "min_recommended_pixels_per_smallest_particle", 2.0
        )
    )
    pixels_per_smallest = (
        float(target_microns) / mpp if mpp > 0.0 and np.isfinite(mpp) else 0.0
    )
    low_resolution_warning = False
    if warn_low_res and pixels_per_smallest > 0.0 and pixels_per_smallest < min_pixels:
        low_resolution_warning = True
        if abs(target_microns - SMALLEST_PARTICLE_MICRONS) < 1e-9:
            suffix = "2px" if abs(min_pixels - 2.0) < 1e-9 else f"{min_pixels:g}px"
            warnings.append(
                f"low_spatial_resolution_53um_below_nyquist_{suffix}"
            )
        else:
            warnings.append(
                "low_spatial_resolution_"
                f"{target_microns:g}um_below_nyquist_{min_pixels:g}px"
            )

    if not ppi_in_range:
        calibration_status = "failed"
        calibration_confidence = 0.0
    elif warnings:
        calibration_status = "warning"
        calibration_confidence = max(0.4, 1.0 - 0.15 * len(warnings))
    else:
        calibration_status = "ok"
        calibration_confidence = 1.0

    calibration_payload: dict[str, Any] = {
        "pixels_per_inch": _round_number(ppi),
        "pixels_per_inch_x": _round_number(ppi_x),
        "pixels_per_inch_y": _round_number(ppi_y),
        "pixels_per_mm_x": _round_number(ppmm_x),
        "pixels_per_mm_y": _round_number(ppmm_y),
        "microns_per_pixel": _round_number(mpp),
        "microns_per_pixel_x": _round_number(mpp_x),
        "microns_per_pixel_y": _round_number(mpp_y),
        "nonuniform_scaling_fraction": _round_number(nonuniform),
        "calibration_status": calibration_status,
        "calibration_confidence": _round_number(calibration_confidence),
        "low_resolution_warning": bool(low_resolution_warning),
        "pixels_per_smallest_particle": _round_number(pixels_per_smallest),
        "smallest_particle_microns": _round_number(target_microns),
        "warnings": warnings,
        "intrinsic_undistortion_applied": bool(undistortion_applied),
        "orientation": orientation,
    }

    return CalibrationResult(
        detected_corners=detected_payload,
        homography=homography_payload,
        calibration=calibration_payload,
        **base_kwargs,
    )


def _safe_cond(matrix: np.ndarray) -> Optional[float]:
    try:
        cond = float(np.linalg.cond(matrix))
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return None
    if not np.isfinite(cond):
        return None
    return cond


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------
def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, Real):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _as_record_dict(record: Any) -> dict[str, Any]:
    if isinstance(record, CalibrationResult):
        return record.as_dict()
    as_dict = getattr(record, "as_dict", None)
    if callable(as_dict):
        result = as_dict()
        return dict(result) if isinstance(result, Mapping) else {}
    if isinstance(record, Mapping):
        return dict(record)
    return {}


def _summary_stats(values: Sequence[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(array.mean()), 6),
        "min": round(float(array.min()), 6),
        "max": round(float(array.max()), 6),
    }


def write_calibration_json(
    records: Any,
    output_path: str | Path,
    *,
    aggregate: bool = True,
) -> Path:
    """Atomically write calibration records (and optional summary) as UTF-8 JSON."""

    if isinstance(records, (CalibrationResult, Mapping)):
        raw_records = [records]
    else:
        raw_records = list(records or [])

    images = [_json_safe(_as_record_dict(record)) for record in raw_records]

    payload: dict[str, Any] = {}
    if aggregate:
        calibrated_count = 0
        warning_count = 0
        failed_count = 0
        ppi_values: list[float] = []
        mpp_values: list[float] = []

        for item in images:
            calibration = item.get("calibration") or {}
            status = str(calibration.get("calibration_status", "failed"))
            if status == "failed":
                failed_count += 1
            else:
                calibrated_count += 1
                if status == "warning":
                    warning_count += 1

            if status != "failed":
                for key, bucket in (
                    ("pixels_per_inch", ppi_values),
                    ("microns_per_pixel", mpp_values),
                ):
                    value = calibration.get(key)
                    if isinstance(value, Real) and np.isfinite(float(value)) and float(value) > 0.0:
                        bucket.append(float(value))

        ppi_stats = _summary_stats(ppi_values)
        mpp_stats = _summary_stats(mpp_values)
        summary = {
            "total_images": len(images),
            "calibrated_count": int(calibrated_count),
            "warning_count": int(warning_count),
            "failed_count": int(failed_count),
            "mean_pixels_per_inch": ppi_stats["mean"],
            "min_pixels_per_inch": ppi_stats["min"],
            "max_pixels_per_inch": ppi_stats["max"],
            "mean_microns_per_pixel": mpp_stats["mean"],
            "min_microns_per_pixel": mpp_stats["min"],
            "max_microns_per_pixel": mpp_stats["max"],
        }
        # Summary statistics are exposed both at the top level (easy scanning)
        # and under ``summary`` (consistent nested access for consumers).
        payload.update(summary)
        payload["summary"] = summary

    payload["images"] = images

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix or '.json'}")
    try:
        temp.write_text(
            json.dumps(
                _json_safe(payload),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temp, path)
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:  # pragma: no cover - best-effort cleanup
            pass
    return path


__all__ = [
    "CalibrationResult",
    "MICRONS_PER_INCH",
    "MICRONS_PER_MM",
    "MM_PER_INCH",
    "SMALLEST_PARTICLE_MICRONS",
    "calibrate_from_crop",
    "undistort_with_intrinsics",
    "write_calibration_json",
]
