"""Batch processing, output management and report generation."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .boundary_detector import detect_boundary
from .config import Settings
from .cropper import crop_from_detection
from .image_loader import discover_categories, discover_images, load_image
from .image_validator import ensure_bgr, validate_image
from .models import BatchSummary, DetectionResult, ProcessingRecord, QualityMetrics
from .quality_control import evaluate_quality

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
    temp = destination.with_name(f".{destination.stem}.{os.getpid()}.tmp{destination.suffix}")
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


# ---------------------------------------------------------------------------
# Debug overlays
# ---------------------------------------------------------------------------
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

    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = min(1.0, float(max_width) / float(max(1, max(height, width))))
    if scale < 1.0:
        canvas = cv2.resize(
            canvas,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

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
            cv2.circle(canvas, center, thickness * 5, (255, 255, 255), max(1, thickness // 2))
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
        "suffix": suffix,
    }


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def _write_reports(summary: BatchSummary, settings: Settings) -> None:
    reports_dir = settings.reports_path
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = reports_dir / "summary.json"
    _atomic_write_text(
        summary_path,
        json.dumps(summary.as_dict(), indent=2, ensure_ascii=False) + "\n",
    )

    csv_path = reports_dir / "results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temp = csv_path.with_name(f".{csv_path.stem}.{os.getpid()}.tmp.csv")
    try:
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for record in summary.records:
                row = record.as_dict()
                row["reasons"] = ";".join(record.reasons)
                writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
        os.replace(temp, csv_path)
    finally:
        _remove_if_exists(temp)


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------
def _combine_reasons(quality: QualityMetrics, detection: DetectionResult) -> List[str]:
    reasons = list(quality.reasons)
    if not detection.success and "detection_failed" not in reasons:
        reasons.append("detection_failed")
    if detection.quad is None and "crop_failed" not in reasons:
        reasons.append("crop_failed")
    # Keep order stable while removing duplicates.
    seen: set[str] = set()
    unique: List[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            unique.append(reason)
    return unique


def _resolve_categories(settings: Settings, requested: Optional[Sequence[str]]) -> List[str]:
    if requested:
        wanted: List[str] = []
        for value in requested:
            for part in str(value).split(","):
                name = part.strip()
                if name and name not in wanted:
                    wanted.append(name)
        available = discover_categories(settings.raw_images_path, wanted)
        # Preserve requested order for those that exist.
        return [name for name in wanted if name in available]

    return discover_categories(settings.raw_images_path, settings.categories)


def process_batch(
    settings: Settings,
    *,
    dry_run: bool = False,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    save_debug_all: bool = False,
) -> BatchSummary:
    """Run the full pipeline over ``Raw Images`` and return the summary."""

    summary = BatchSummary(dry_run=dry_run)
    selected_categories = _resolve_categories(settings, categories)
    for name in selected_categories:
        summary.categories[name] = {"total": 0, "processed": 0, "review": 0, "errors": 0}

    if not dry_run:
        for directory in (
            settings.processed_path,
            settings.review_path,
            settings.reports_path,
            settings.debug_path,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    discovered = discover_images(settings.raw_images_path, selected_categories)
    if limit is not None and limit >= 0:
        per_category: Dict[str, int] = {}
        limited = []
        for category, path in discovered:
            count = per_category.get(category, 0)
            if count >= int(limit):
                continue
            per_category[category] = count + 1
            limited.append((category, path))
        discovered = limited

    for category, source_path in discovered:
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

        if not dry_run:
            # Idempotent reruns: drop any previous result for this frame first.
            _remove_if_exists(paths["processed"])
            _remove_if_exists(paths["review"])
            _remove_if_exists(paths["debug"])

        try:
            image = load_image(source_path)
            valid, validation_reason = validate_image(image)
            if not valid or image is None:
                record.status = "error"
                record.reasons = [validation_reason or "invalid_image"]
                record.notes = "image could not be decoded"
                summary.errors += 1
                counts["errors"] += 1
                summary.records.append(record)
                continue

            image = ensure_bgr(image)
            if image is None:
                record.status = "error"
                record.reasons = ["unsupported_image_format"]
                summary.errors += 1
                counts["errors"] += 1
                summary.records.append(record)
                continue

            detection = detect_boundary(image, settings)
            record.detection_method = detection.method
            record.detection_success = bool(detection.success)
            record.confidence = float(detection.confidence)
            record.aspect_ratio = float(detection.aspect_ratio)
            record.area_fraction = float(detection.area_fraction)
            record.notes = detection.notes

            crop = crop_from_detection(image, detection, settings) if detection.success else None
            quality = evaluate_quality(crop, detection, settings)
            reasons = _combine_reasons(quality, detection)

            accepted = bool(detection.success and crop is not None and quality.is_acceptable)
            record.status = "processed" if accepted else "review"
            record.sand_fraction = float(quality.sand_fraction)
            record.near_white_fraction = float(quality.near_white_fraction)
            record.sharpness = float(quality.sharpness)
            record.brightness = float(quality.brightness)
            record.width = int(quality.width) if quality.width else int(image.shape[1])
            record.height = int(quality.height) if quality.height else int(image.shape[0])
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
        _write_reports(summary, settings)

    return summary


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


__all__ = ["make_debug_overlay", "print_summary", "process_batch"]
