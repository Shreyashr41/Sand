"""Batch processing, output management, structured debug and reports (Module 1)."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .acquisition import DirectoryImageSource, ImageFrame, load_module0_lookup
from .boundary_detector import detect_boundary
from .calibration import (
    CalibrationResult,
    calibrate_from_crop,
    undistort_with_intrinsics,
    write_calibration_json,
)
from .config import Settings
from .cropper import CropOutput, crop_with_metadata
from .geometry import order_quad_points
from .image_loader import discover_categories
from .models import BatchSummary, DetectionResult, ProcessingRecord, QualityMetrics
from .quality import ImageQualityReport, assess_image_quality

CSV_FIELDS = [
    "category",
    "filename",
    "status",
    "detection_method",
    "detection_success",
    "confidence",
    "aspect_ratio",
    "area_fraction",
    "sand_fraction",
    "near_white_fraction",
    "sharpness",
    "brightness",
    "width",
    "height",
    "reasons",
    "notes",
    "source_path",
    "destination_path",
    "debug_path",
]

PREPROCESSING_MANIFEST_FIELDS = [
    "image_id",
    "category",
    "category_id",
    "size_microns",
    "filename",
    "source_path",
    "destination_path",
    "status",
    "camera_model",
    "capture_timestamp",
    "image_width",
    "image_height",
    "camera_height",
    "camera_lens",
    "exposure_time",
    "iso",
    "capture_session_id",
    "detection_method",
    "detection_success",
    "confidence",
    "perspective_valid",
    "cropping_complete",
    "homography_cond",
    "pixels_per_inch",
    "pixels_per_inch_x",
    "pixels_per_inch_y",
    "microns_per_pixel",
    "calibration_status",
    "calibration_confidence",
    "low_resolution_warning",
    "width",
    "height",
    "aspect_ratio",
    "sand_fraction",
    "near_white_fraction",
    "laplacian_variance",
    "gradient_sharpness",
    "contrast_std",
    "brightness",
    "underexposed_fraction",
    "overexposed_fraction",
    "reasons",
    "notes",
    "debug_path",
    "marker_debug_path",
    "perspective_debug_path",
    "quality_debug_path",
]


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def _remove_if_exists(path: Path) -> None:
    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def _atomic_write_image(path: Path, image: np.ndarray, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".jpg"
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{suffix}")
    params: list[int] = []
    if suffix in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    try:
        ok = cv2.imwrite(str(temp), image, params)
        if not ok:
            raise IOError(f"cv2.imwrite failed for {temp}")
        os.replace(temp, path)
    finally:
        _remove_if_exists(temp)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp{destination.suffix}"
    )
    try:
        shutil.copy2(source, temp)
        os.replace(temp, destination)
    finally:
        _remove_if_exists(temp)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        _remove_if_exists(temp)


def _atomic_write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.csv")
    try:
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})
        os.replace(temp, path)
    finally:
        _remove_if_exists(temp)


# ---------------------------------------------------------------------------
# Debug overlays
# ---------------------------------------------------------------------------
def _resize_for_debug(image: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = min(1.0, float(max_width) / float(max(1, max(height, width))))
    if scale < 1.0:
        canvas = cv2.resize(
            canvas,
            (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )
    return canvas, scale


def _draw_banner(canvas: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    if not lines:
        return canvas
    font_scale = max(0.45, canvas.shape[1] / 1500.0)
    line_height = int(round(24 * max(0.7, font_scale)))
    padding = int(round(8 * max(0.7, font_scale)))
    block_height = padding + line_height * len(lines) + padding
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], block_height), (20, 20, 20), -1)
    for row, text in enumerate(lines):
        y = padding + line_height * (row + 1) - 4
        cv2.putText(
            canvas,
            text,
            (padding, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (245, 245, 245),
            max(1, int(round(font_scale * 1.4))),
            cv2.LINE_AA,
        )
    return canvas


def make_debug_overlay(
    image: np.ndarray,
    detection: DetectionResult,
    quality: Optional[QualityMetrics],
    status: str,
    reasons: Sequence[str],
    notes: str = "",
    max_width: int = 1400,
) -> np.ndarray:
    """Render the detected corners/quad and QC metrics onto a copy of ``image``."""

    canvas, scale = _resize_for_debug(image, max_width)
    accepted = status == "processed"
    quad_color = (60, 220, 60) if accepted else (40, 40, 230)
    corner_color = (230, 140, 40)

    if detection is not None and detection.quad is not None:
        points = np.asarray(detection.quad, dtype=np.float32) * scale
        poly = np.round(points).astype(np.int32).reshape(-1, 1, 2)
        thickness = max(2, int(round(canvas.shape[1] / 700.0)))
        cv2.polylines(canvas, [poly], True, quad_color, thickness, cv2.LINE_AA)
        for index, point in enumerate(points):
            center = (int(round(point[0])), int(round(point[1])))
            cv2.circle(canvas, center, thickness * 5, corner_color, -1, cv2.LINE_AA)
            cv2.circle(
                canvas,
                center,
                thickness * 5,
                (255, 255, 255),
                max(1, thickness // 2),
            )
            cv2.putText(
                canvas,
                f"C{index + 1}",
                (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * max(1.0, canvas.shape[1] / 900.0),
                (255, 255, 255),
                max(1, thickness // 2),
                cv2.LINE_AA,
            )

    lines: List[str] = [f"status: {status}"]
    if detection is not None:
        lines.append(
            f"method={detection.method} success={detection.success} "
            f"conf={detection.confidence:.3f}"
        )
        lines.append(
            f"aspect={detection.aspect_ratio:.3f} area_frac={detection.area_fraction:.3f}"
        )
    if quality is not None:
        lines.append(
            f"sand={quality.sand_fraction:.3f} near_white={quality.near_white_fraction:.3f}"
        )
        lines.append(
            f"sharpness={quality.sharpness:.1f} brightness={quality.brightness:.1f} "
            f"size={quality.width}x{quality.height}"
        )
    if reasons:
        lines.append("reasons: " + ", ".join(reasons))
    if notes:
        lines.append(f"notes: {notes}")

    return _draw_banner(canvas, lines)


def make_marker_detection_overlay(
    image: np.ndarray,
    detection: DetectionResult,
    *,
    max_width: int = 1400,
) -> np.ndarray:
    """Render corner marker coordinates, peak responses and detected quad."""

    canvas, scale = _resize_for_debug(image, max_width)
    thickness = max(2, int(round(canvas.shape[1] / 700.0)))
    quad_color = (60, 220, 60) if detection.success else (40, 40, 230)
    corner_labels = ("TL", "TR", "BR", "BL")

    if detection.quad is not None:
        ordered = order_quad_points(detection.quad) * scale
        poly = np.round(ordered).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [poly], True, quad_color, thickness, cv2.LINE_AA)
        for index, point in enumerate(ordered):
            center = (int(round(point[0])), int(round(point[1])))
            cv2.circle(canvas, center, thickness * 5, (230, 140, 40), -1, cv2.LINE_AA)
            cv2.circle(canvas, center, thickness * 5, (255, 255, 255), 1, cv2.LINE_AA)
            label = corner_labels[index]
            cv2.putText(
                canvas,
                f"{label} ({int(round(point[0] / scale))},{int(round(point[1] / scale))})",
                (center[0] + 10, max(24, center[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48 * max(1.0, canvas.shape[1] / 900.0),
                (255, 255, 255),
                max(1, thickness // 2),
                cv2.LINE_AA,
            )

    for index, peak in enumerate(detection.peaks):
        px = int(round(float(peak.x) * scale))
        py = int(round(float(peak.y) * scale))
        cv2.drawMarker(
            canvas,
            (px, py),
            (0, 220, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=max(12, thickness * 6),
            thickness=max(1, thickness // 2),
        )
        cv2.putText(
            canvas,
            f"P{index + 1}:r={peak.response:.0f},b={peak.blue_diff:.0f}",
            (px + 10, min(canvas.shape[0] - 8, py + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * max(1.0, canvas.shape[1] / 950.0),
            (0, 235, 255),
            1,
            cv2.LINE_AA,
        )

    lines = [
        f"marker_detection: success={detection.success} method={detection.method} conf={detection.confidence:.3f}",
        f"peaks={len(detection.peaks)} aspect={detection.aspect_ratio:.4f} area_frac={detection.area_fraction:.4f}",
    ]
    if detection.notes:
        lines.append(f"notes: {detection.notes}")
    return _draw_banner(canvas, lines)


def make_perspective_overlay(
    image: np.ndarray,
    detection: DetectionResult,
    crop_output: CropOutput,
    calibration_result: Optional[CalibrationResult] = None,
    *,
    max_width: int = 1400,
) -> np.ndarray:
    """Render warped crop with projected unexpanded 7x9 grid bounds (or failure view)."""

    if crop_output.cropped_image is not None and crop_output.homography is not None:
        canvas, scale = _resize_for_debug(crop_output.cropped_image, max_width)
        thickness = max(2, int(round(canvas.shape[1] / 700.0)))
        if crop_output.detected_corners is not None:
            projected = cv2.perspectiveTransform(
                crop_output.detected_corners.reshape(1, 4, 2).astype(np.float64),
                crop_output.homography,
            )
            if projected is not None:
                pts = projected.reshape(4, 2) * scale
                poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
                color = (60, 220, 60) if crop_output.perspective_valid else (40, 140, 240)
                cv2.polylines(canvas, [poly], True, color, thickness, cv2.LINE_AA)
                for name, pt in zip(("TL", "TR", "BR", "BL"), pts):
                    cx, cy = int(round(pt[0])), int(round(pt[1]))
                    cv2.circle(canvas, (cx, cy), thickness * 4, (255, 200, 0), -1, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        name,
                        (max(8, cx + 6), max(24, cy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48 * max(1.0, canvas.shape[1] / 900.0),
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

        cond = (
            crop_output.quad_validation.homography_cond
            if crop_output.quad_validation is not None
            else None
        )
        cal_data = calibration_result.calibration if calibration_result is not None else {}
        ppi = float(cal_data.get("pixels_per_inch", 0.0) or 0.0)
        mpp = float(cal_data.get("microns_per_pixel", 0.0) or 0.0)
        orient = cal_data.get("orientation", "unknown")
        lines = [
            f"perspective: valid={crop_output.perspective_valid} complete={crop_output.cropping_complete} clipped={crop_output.margin_clipped}",
            f"crop={crop_output.cropped_image.shape[1]}x{crop_output.cropped_image.shape[0]} orient={orient} cond={cond:.1f}"
            if cond is not None
            else f"crop={crop_output.cropped_image.shape[1]}x{crop_output.cropped_image.shape[0]} orient={orient}",
            f"calibration: ppi={ppi:.2f} um/px={mpp:.2f} status={cal_data.get('calibration_status', 'n/a')}",
        ]
        if cal_data.get("warnings"):
            lines.append("warnings: " + ", ".join(cal_data["warnings"]))
        return _draw_banner(canvas, lines)

    canvas, _ = _resize_for_debug(image, max_width)
    q_reasons = (
        crop_output.quad_validation.reasons
        if crop_output.quad_validation is not None
        else []
    )
    lines = [
        f"perspective: FAILED detection_success={detection.success} perspective_valid={crop_output.perspective_valid}",
        "reasons: " + (", ".join(q_reasons) if q_reasons else detection.notes or "crop_failed"),
    ]
    return _draw_banner(canvas, lines)


def make_quality_overlay(
    image: np.ndarray,
    crop_output: CropOutput,
    report: ImageQualityReport,
    *,
    max_width: int = 1400,
) -> np.ndarray:
    """Render Module 1.5 quality assessment telemetry onto crop (or source fallback)."""

    base = crop_output.cropped_image if crop_output.cropped_image is not None else image
    canvas, _ = _resize_for_debug(base, max_width)
    lines = [
        f"quality: status={report.status} acceptable={report.is_acceptable} size={report.width}x{report.height}",
        f"lap_var={report.laplacian_variance:.2f} grad={report.gradient_sharpness:.2f} blurry={report.is_blurry}",
        f"brightness={report.brightness:.2f} contrast_std={report.contrast_std:.2f} under={report.underexposed_fraction:.3f} over={report.overexposed_fraction:.3f}",
        f"sand_frac={report.sand_fraction:.4f} near_white={report.near_white_fraction:.4f} marker_conf={report.marker_confidence:.3f} persp={report.perspective_valid}",
    ]
    if report.reasons:
        lines.append("reasons: " + ", ".join(report.reasons))
    return _draw_banner(canvas, lines)


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
def _output_paths(settings: Settings, category: str, filename: str) -> Dict[str, Path]:
    suffix = Path(filename).suffix.lower()
    debug_name = Path(filename).stem + ".jpg"
    return {
        "processed": settings.processed_path / category / filename,
        "review": settings.review_path / category / filename,
        "debug": settings.debug_path / category / debug_name,
        "debug_marker": settings.debug_path / "marker_detection" / category / debug_name,
        "debug_perspective": settings.debug_path / "perspective" / category / debug_name,
        "debug_quality": settings.debug_path / "quality" / category / debug_name,
        "suffix": suffix,
    }


# ---------------------------------------------------------------------------
# Reports & manifests
# ---------------------------------------------------------------------------
def _write_reports(
    summary: BatchSummary,
    settings: Settings,
    calibration_records: Sequence[CalibrationResult],
) -> None:
    reports_dir = settings.reports_path
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = reports_dir / "summary.json"
    _atomic_write_text(
        summary_path,
        json.dumps(summary.as_dict(), indent=2, ensure_ascii=False) + "\n",
    )

    csv_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    for record in summary.records:
        row = record.as_dict()
        row["reasons"] = ";".join(record.reasons)
        csv_rows.append(row)
        manifest_rows.append(row)

    _atomic_write_csv(reports_dir / "results.csv", CSV_FIELDS, csv_rows)
    _atomic_write_csv(
        settings.manifests_path / "preprocessing_manifest.csv",
        PREPROCESSING_MANIFEST_FIELDS,
        manifest_rows,
    )

    if settings.output.save_calibration_metadata and settings.calibration.enabled:
        write_calibration_json(
            calibration_records,
            settings.calibration_path / "calibration.json",
            aggregate=True,
        )


# ---------------------------------------------------------------------------
# Batch processing & modular stage runners
# ---------------------------------------------------------------------------
def _combine_reasons(
    quality: QualityMetrics, detection: DetectionResult
) -> List[str]:
    reasons = list(quality.reasons)
    if not detection.success and "detection_failed" not in reasons:
        reasons.append("detection_failed")
    if detection.quad is None and "crop_failed" not in reasons:
        reasons.append("crop_failed")
    seen: set[str] = set()
    unique: List[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            unique.append(reason)
    return unique


def _resolve_categories(
    settings: Settings, requested: Optional[Sequence[str]]
) -> List[str]:
    if requested:
        wanted: List[str] = []
        for value in requested:
            for part in str(value).split(","):
                name = part.strip()
                if name and name not in wanted:
                    wanted.append(name)
        available = discover_categories(settings.raw_images_path, wanted)
        return [name for name in wanted if name in available]

    return discover_categories(settings.raw_images_path, settings.categories)


def _build_image_source(
    settings: Settings,
    selected_categories: Sequence[str],
    limit: Optional[int],
) -> DirectoryImageSource:
    lookup = load_module0_lookup(
        dataset_config_path=settings.dataset_config_file_path,
        manifests_dir=settings.manifests_path,
        base_dir=settings.base_dir,
    )
    return DirectoryImageSource(
        settings.raw_images_path,
        categories=selected_categories,
        limit=limit,
        supported_formats=settings.acquisition.supported_formats,
        exif_transpose=settings.acquisition.exif_transpose,
        dataset_config_path=settings.dataset_config_file_path,
        manifests_dir=settings.manifests_path,
        module0_lookup=lookup,
        base_dir=settings.base_dir,
    )


def _apply_acquisition_fields(record: ProcessingRecord, frame: ImageFrame) -> None:
    meta = frame.metadata
    record.image_id = meta.image_id
    record.category_id = int(meta.category_id)
    record.size_microns = meta.size_microns
    record.camera_model = meta.camera_model
    record.capture_timestamp = meta.capture_timestamp
    record.image_width = int(meta.image_width)
    record.image_height = int(meta.image_height)
    record.camera_height = meta.camera_height
    record.camera_lens = meta.camera_lens
    record.exposure_time = meta.exposure_time
    record.iso = meta.iso
    record.capture_session_id = meta.capture_session_id


def process_batch(
    settings: Settings,
    *,
    dry_run: bool = False,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    save_debug_all: bool = False,
) -> BatchSummary:
    """Run the full Module 1 pipeline over ``Raw Images`` and return the summary."""

    summary = BatchSummary(dry_run=dry_run)
    selected_categories = _resolve_categories(settings, categories)
    for name in selected_categories:
        summary.categories[name] = {
            "total": 0,
            "processed": 0,
            "review": 0,
            "errors": 0,
        }

    if not dry_run:
        for directory in (
            settings.processed_path,
            settings.review_path,
            settings.reports_path,
            settings.debug_path,
            settings.manifests_path,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        if settings.output.save_calibration_metadata and settings.calibration.enabled:
            settings.calibration_path.mkdir(parents=True, exist_ok=True)

    source = _build_image_source(settings, selected_categories, limit)
    calibration_records: List[CalibrationResult] = []
    structured_debug = bool(
        settings.output.save_structured_debug or save_debug_all
    )

    for frame in source.iter_frames():
        category = frame.category_name
        source_path = frame.source_path or Path(frame.metadata.original_filename)
        filename = source_path.name
        paths = _output_paths(settings, category, filename)
        counts = summary.categories[category]
        counts["total"] += 1
        summary.total += 1

        record = ProcessingRecord(
            category=category,
            filename=filename,
            source_path=str(source_path),
            status="review",
        )
        _apply_acquisition_fields(record, frame)

        if not dry_run:
            # Idempotent reruns: drop any previous result for this frame first.
            _remove_if_exists(paths["processed"])
            _remove_if_exists(paths["review"])
            _remove_if_exists(paths["debug"])
            _remove_if_exists(paths["debug_marker"])
            _remove_if_exists(paths["debug_perspective"])
            _remove_if_exists(paths["debug_quality"])

        try:
            if not frame.valid or frame.image is None:
                record.status = "error"
                record.reasons = [frame.error or "invalid_image"]
                record.notes = "image could not be decoded"
                summary.errors += 1
                counts["errors"] += 1
                summary.records.append(record)
                if settings.calibration.enabled:
                    calibration_records.append(
                        calibrate_from_crop(
                            None,
                            None,
                            None,
                            settings,
                            image_id=record.image_id,
                            category_name=category,
                            size_microns=record.size_microns,
                        )
                    )
                continue

            image, _undistorted = undistort_with_intrinsics(frame.image)

            detection = detect_boundary(image, settings)
            record.detection_method = detection.method
            record.detection_success = bool(detection.success)
            record.confidence = float(detection.confidence)
            record.aspect_ratio = float(detection.aspect_ratio)
            record.area_fraction = float(detection.area_fraction)
            record.notes = detection.notes

            crop_output = (
                crop_with_metadata(image, detection, settings)
                if detection.success
                else CropOutput()
            )
            crop = crop_output.cropped_image
            record.perspective_valid = bool(crop_output.perspective_valid)
            record.cropping_complete = bool(crop_output.cropping_complete)
            if crop_output.quad_validation is not None:
                record.homography_cond = crop_output.quad_validation.homography_cond

            quality_report = assess_image_quality(
                crop, detection, settings, crop_output=crop_output
            )
            quality = quality_report.to_quality_metrics()
            reasons = _combine_reasons(quality, detection)

            cal_result: Optional[CalibrationResult] = None
            if settings.calibration.enabled:
                cal_result = calibrate_from_crop(
                    crop_output,
                    cfg=settings,
                    image_id=record.image_id,
                    category_name=category,
                    size_microns=record.size_microns,
                    quality=quality_report,
                )
                calibration_records.append(cal_result)
                cal = cal_result.calibration
                record.pixels_per_inch = float(cal.get("pixels_per_inch", 0.0) or 0.0)
                record.pixels_per_inch_x = float(cal.get("pixels_per_inch_x", 0.0) or 0.0)
                record.pixels_per_inch_y = float(cal.get("pixels_per_inch_y", 0.0) or 0.0)
                record.microns_per_pixel = float(cal.get("microns_per_pixel", 0.0) or 0.0)
                record.calibration_status = str(cal.get("calibration_status", ""))
                record.calibration_confidence = float(
                    cal.get("calibration_confidence", 0.0) or 0.0
                )
                record.low_resolution_warning = bool(
                    cal.get("low_resolution_warning", False)
                )

            accepted = bool(
                detection.success and crop is not None and quality_report.is_acceptable
            )
            record.status = "processed" if accepted else "review"
            record.sand_fraction = float(quality_report.sand_fraction)
            record.near_white_fraction = float(quality_report.near_white_fraction)
            record.sharpness = float(quality_report.sharpness)
            record.laplacian_variance = float(quality_report.laplacian_variance)
            record.gradient_sharpness = float(quality_report.gradient_sharpness)
            record.brightness = float(quality_report.brightness)
            record.contrast_std = float(quality_report.contrast_std)
            record.underexposed_fraction = float(quality_report.underexposed_fraction)
            record.overexposed_fraction = float(quality_report.overexposed_fraction)
            record.width = (
                int(quality_report.width)
                if quality_report.width
                else int(image.shape[1])
            )
            record.height = (
                int(quality_report.height)
                if quality_report.height
                else int(image.shape[0])
            )
            record.reasons = reasons

            write_debug = bool(save_debug_all or record.status == "review")
            if not dry_run:
                if accepted and crop is not None:
                    _atomic_write_image(
                        paths["processed"], crop, int(settings.jpeg_quality)
                    )
                    record.destination_path = str(paths["processed"])
                else:
                    _atomic_copy(source_path, paths["review"])
                    record.destination_path = str(paths["review"])

                if write_debug:
                    overlay = make_debug_overlay(
                        image,
                        detection,
                        quality,
                        record.status,
                        reasons,
                        detection.notes,
                    )
                    _atomic_write_image(
                        paths["debug"], overlay, int(settings.jpeg_quality)
                    )
                    record.debug_path = str(paths["debug"])

                if structured_debug:
                    marker_img = make_marker_detection_overlay(image, detection)
                    _atomic_write_image(
                        paths["debug_marker"],
                        marker_img,
                        int(settings.jpeg_quality),
                    )
                    record.marker_debug_path = str(paths["debug_marker"])

                    persp_img = make_perspective_overlay(
                        image, detection, crop_output, cal_result
                    )
                    _atomic_write_image(
                        paths["debug_perspective"],
                        persp_img,
                        int(settings.jpeg_quality),
                    )
                    record.perspective_debug_path = str(paths["debug_perspective"])

                    qual_img = make_quality_overlay(
                        image, crop_output, quality_report
                    )
                    _atomic_write_image(
                        paths["debug_quality"],
                        qual_img,
                        int(settings.jpeg_quality),
                    )
                    record.quality_debug_path = str(paths["debug_quality"])

            if record.status == "processed":
                summary.processed += 1
                counts["processed"] += 1
            else:
                summary.review += 1
                counts["review"] += 1

        except Exception as exc:  # pragma: no cover - defensive batch guard
            record.status = "error"
            record.reasons = [f"{type(exc).__name__}: {exc}"]
            record.notes = "unhandled processing error"
            summary.errors += 1
            counts["errors"] += 1

        summary.records.append(record)

    if not dry_run:
        _write_reports(summary, settings, calibration_records)

    return summary


def run_stage(
    settings: Settings,
    module_name: str,
    *,
    dry_run: bool = False,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    save_debug_all: bool = False,
) -> Dict[str, Any]:
    """Execute one Module 1 stage (``acquisition|geometry|calibration|quality|all``)."""

    stage = str(module_name or "all").strip().lower()
    if stage == "all":
        summary = process_batch(
            settings,
            dry_run=dry_run,
            categories=categories,
            limit=limit,
            save_debug_all=save_debug_all,
        )
        return {"module": "all", "summary": summary}

    selected_categories = _resolve_categories(settings, categories)
    source = _build_image_source(settings, selected_categories, limit)
    structured_debug = bool(
        settings.output.save_structured_debug or save_debug_all
    )

    total = 0
    valid_frames = 0
    exif_with_model = 0
    detected = 0
    perspective_valid_count = 0
    calibrated_count = 0
    low_res_warnings = 0
    quality_accepted = 0
    quality_review = 0
    ppi_values: List[float] = []
    mpp_values: List[float] = []
    calibration_records: List[CalibrationResult] = []

    for frame in source.iter_frames():
        total += 1
        meta = frame.metadata
        if meta.camera_model:
            exif_with_model += 1
        if not frame.valid or frame.image is None:
            continue
        valid_frames += 1

        if stage == "acquisition":
            continue

        image, _ = undistort_with_intrinsics(frame.image)
        detection = detect_boundary(image, settings)
        if detection.success:
            detected += 1
        crop_output = (
            crop_with_metadata(image, detection, settings)
            if detection.success
            else CropOutput()
        )
        if crop_output.perspective_valid:
            perspective_valid_count += 1

        paths = _output_paths(
            settings,
            frame.category_name,
            (frame.source_path.name if frame.source_path else meta.original_filename),
        )

        if stage == "geometry":
            if not dry_run and structured_debug:
                _atomic_write_image(
                    paths["debug_marker"],
                    make_marker_detection_overlay(image, detection),
                    int(settings.jpeg_quality),
                )
                _atomic_write_image(
                    paths["debug_perspective"],
                    make_perspective_overlay(image, detection, crop_output, None),
                    int(settings.jpeg_quality),
                )
            continue

        if stage == "calibration":
            cal_res = calibrate_from_crop(
                crop_output,
                cfg=settings,
                image_id=meta.image_id,
                category_name=frame.category_name,
                size_microns=meta.size_microns,
            )
            calibration_records.append(cal_res)
            cal = cal_res.calibration
            if cal.get("calibration_status") != "failed":
                calibrated_count += 1
                ppi_values.append(float(cal.get("pixels_per_inch", 0.0)))
                mpp_values.append(float(cal.get("microns_per_pixel", 0.0)))
            if cal.get("low_resolution_warning"):
                low_res_warnings += 1
            continue

        if stage == "quality":
            report = assess_image_quality(
                crop_output.cropped_image,
                detection,
                settings,
                crop_output=crop_output,
            )
            if report.is_acceptable:
                quality_accepted += 1
            else:
                quality_review += 1
            if not dry_run and structured_debug:
                _atomic_write_image(
                    paths["debug_quality"],
                    make_quality_overlay(image, crop_output, report),
                    int(settings.jpeg_quality),
                )

    if (
        stage == "calibration"
        and not dry_run
        and settings.output.save_calibration_metadata
        and settings.calibration.enabled
    ):
        write_calibration_json(
            calibration_records,
            settings.calibration_path / "calibration.json",
            aggregate=True,
        )

    return {
        "module": stage,
        "dry_run": bool(dry_run),
        "total": total,
        "valid_frames": valid_frames,
        "exif_with_model": exif_with_model,
        "detected": detected,
        "perspective_valid": perspective_valid_count,
        "calibrated": calibrated_count,
        "low_resolution_warnings": low_res_warnings,
        "mean_pixels_per_inch": float(np.mean(ppi_values)) if ppi_values else 0.0,
        "mean_microns_per_pixel": float(np.mean(mpp_values)) if mpp_values else 0.0,
        "quality_accepted": quality_accepted,
        "quality_review": quality_review,
    }


def print_summary(summary: BatchSummary) -> None:
    """Print clear per-category and overall counts."""

    prefix = "DRY RUN - " if summary.dry_run else ""
    for category in sorted(summary.categories):
        counts = summary.categories[category]
        print(
            f"{prefix}{category:>8}: total={counts['total']:>4} "
            f"processed={counts['processed']:>4} "
            f"review={counts['review']:>4} "
            f"errors={counts['errors']:>4}"
        )
    print(
        f"{prefix}OVERALL: total={summary.total:>4} processed={summary.processed:>4} "
        f"review={summary.review:>4} errors={summary.errors:>4}"
    )


def print_stage_summary(result: Dict[str, Any]) -> None:
    """Print summary for a `--module` invocation."""

    module_name = str(result.get("module", "all"))
    if module_name == "all" and "summary" in result:
        print_summary(result["summary"])
        return

    prefix = "DRY RUN - " if result.get("dry_run") else ""
    if module_name == "acquisition":
        print(
            f"{prefix}MODULE acquisition: total={result['total']} "
            f"valid={result['valid_frames']} exif_camera_model={result['exif_with_model']}"
        )
    elif module_name == "geometry":
        print(
            f"{prefix}MODULE geometry: total={result['total']} "
            f"detected={result['detected']} perspective_valid={result['perspective_valid']}"
        )
    elif module_name == "calibration":
        print(
            f"{prefix}MODULE calibration: total={result['total']} "
            f"calibrated={result['calibrated']} low_res_warnings={result['low_resolution_warnings']} "
            f"mean_ppi={result['mean_pixels_per_inch']:.2f} mean_um_px={result['mean_microns_per_pixel']:.2f}"
        )
    elif module_name == "quality":
        print(
            f"{prefix}MODULE quality: total={result['total']} "
            f"accepted={result['quality_accepted']} review={result['quality_review']}"
        )


__all__ = [
    "CSV_FIELDS",
    "PREPROCESSING_MANIFEST_FIELDS",
    "make_debug_overlay",
    "make_marker_detection_overlay",
    "make_perspective_overlay",
    "make_quality_overlay",
    "print_stage_summary",
    "print_summary",
    "process_batch",
    "run_stage",
]
