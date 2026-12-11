"""Validation for SandVision dataset metadata (Module 0).

This module flags dataset quality issues without modifying or deleting any source
files. Validation is intentionally conservative: suspicious or malformed inputs
are marked for review.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import DatasetConfig
from .metadata import ImageMetadata
from .scanner import ScanResult

logger = logging.getLogger(__name__)

_EXTENSION_TO_FORMATS: dict[str, set[str]] = {
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".png": {"PNG"},
    ".webp": {"WEBP"},
}


@dataclass
class ValidationReport:
    """Structured dataset validation report."""

    dataset_name: str
    dataset_version: str
    raw_images_dir: str
    total_images: int = 0
    valid_images: int = 0
    invalid_images: int = 0
    dataset_validation_status: str = "unknown"
    categories_found: list[str] = field(default_factory=list)
    missing_categories: list[str] = field(default_factory=list)
    unknown_folders: list[str] = field(default_factory=list)
    ignored_excluded_dirs: list[str] = field(default_factory=list)
    issue_counts: dict[str, int] = field(default_factory=dict)
    warning_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    flagged_records: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _increment(counter: dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def _add_issue(meta: ImageMetadata, issue: str) -> None:
    if issue not in meta.validation_issues:
        meta.validation_issues.append(issue)


def _add_warning(meta: ImageMetadata, warning: str) -> None:
    if warning not in meta.metadata_warnings:
        meta.metadata_warnings.append(warning)


def _format_matches_extension(extension: str, detected_format: str | None) -> bool:
    if detected_format is None:
        # Can't confirm mismatch; don't flag as mismatch solely on missing format.
        return True
    allowed = _EXTENSION_TO_FORMATS.get(extension.lower())
    if not allowed:
        return False
    return detected_format.upper() in allowed


def validate_dataset(
    scan_result: ScanResult,
    metadata_list: list[ImageMetadata],
    cfg: DatasetConfig,
    duplicate_map: dict[str, list[str]] | None = None,
) -> ValidationReport:
    """Validate extracted metadata and return a structured report.

    Args:
        scan_result: Scan result for folder-level context.
        metadata_list: Extracted metadata records to validate.
        cfg: Dataset configuration.
        duplicate_map: Optional map of ``image_id -> [duplicate_image_ids...]``.
            Duplicates are flagged for review; no files are deleted or modified.
    """
    duplicate_map = duplicate_map or {}
    valid_category_ids = {c.id for c in cfg.categories}
    valid_category_names = {c.name for c in cfg.categories}
    supported_extensions = {ext.lower() for ext in cfg.supported_extensions}

    report = ValidationReport(
        dataset_name=cfg.project_name,
        dataset_version=cfg.dataset_version,
        raw_images_dir=str(scan_result.raw_images_dir),
        categories_found=list(scan_result.categories_found),
        missing_categories=list(scan_result.missing_categories),
        unknown_folders=list(scan_result.unknown_folders),
        ignored_excluded_dirs=list(scan_result.ignored_excluded_dirs),
        category_counts=dict(scan_result.category_counts),
    )

    issue_counts: dict[str, int] = {}
    warning_counts: dict[str, int] = {}
    flagged_records: list[dict[str, Any]] = []

    for meta in metadata_list:
        # Start from a clean validation decision for this run.
        # Keep existing metadata_warnings (e.g. missing EXIF from extraction).
        meta.validation_issues = []

        # 1. Corrupted image / decode failure.
        if not meta.decode_ok:
            _add_issue(meta, "corrupted_image")

        # 2. Unreadable file (hash/stat failed).
        if meta.sha256 is None:
            _add_issue(meta, "unreadable_file")
        if meta.file_size_bytes is None:
            _add_issue(meta, "unreadable_file")

        # 3. Empty image.
        if meta.file_size_bytes == 0:
            _add_issue(meta, "empty_image")
        if meta.width is not None and meta.width <= 0:
            _add_issue(meta, "empty_image")
        if meta.height is not None and meta.height <= 0:
            _add_issue(meta, "empty_image")
        # If decode succeeded but dimensions missing, treat as invalid/empty.
        if meta.decode_ok and (meta.width is None or meta.height is None):
            _add_issue(meta, "empty_image")

        # 4. Unsupported format.
        ext = (meta.file_extension or "").lower()
        if ext not in supported_extensions:
            _add_issue(meta, "unsupported_format")
        if meta.decode_ok and ext in supported_extensions:
            if not _format_matches_extension(ext, meta.detected_format):
                _add_issue(meta, "unsupported_format")

        # 5. Unexpected dimensions/channels.
        width = meta.width
        height = meta.height
        channels = meta.channels
        if width is not None and height is not None:
            if width < cfg.validation.min_width or width > cfg.validation.max_width:
                _add_issue(meta, "unexpected_dimensions")
            if height < cfg.validation.min_height or height > cfg.validation.max_height:
                _add_issue(meta, "unexpected_dimensions")
            if height > 0:
                aspect = width / height
                if (
                    aspect < cfg.validation.min_aspect_ratio
                    or aspect > cfg.validation.max_aspect_ratio
                ):
                    _add_issue(meta, "unexpected_dimensions")
        elif meta.decode_ok:
            # No dimensions available from a decoded image is suspicious.
            _add_issue(meta, "unexpected_dimensions")

        if channels is not None:
            if channels not in cfg.validation.allowed_channels:
                _add_issue(meta, "unexpected_channels")
        elif meta.decode_ok:
            # Decoded image should expose channel/band count.
            _add_issue(meta, "unexpected_channels")

        # 6. Incorrect category mapping.
        if meta.category_id not in valid_category_ids:
            _add_issue(meta, "incorrect_category_mapping")
        if meta.category_name not in valid_category_names:
            _add_issue(meta, "incorrect_category_mapping")
        else:
            expected = cfg.category_by_name.get(meta.category_name)
            if expected is not None and expected.id != meta.category_id:
                _add_issue(meta, "incorrect_category_mapping")

        # 7. Missing metadata (warning-only for optional EXIF; do not invalidate).
        if meta.capture_date is None:
            _add_warning(meta, "missing_exif_metadata")
            _add_warning(meta, "missing_capture_date")
        if meta.camera_model is None:
            _add_warning(meta, "missing_exif_metadata")
            _add_warning(meta, "missing_camera_model")
        # Capture session is not present in current source data; track as warning.
        if meta.capture_session_id is None:
            _add_warning(meta, "missing_capture_session_id")

        # 8. Duplicate files (flag only; never delete).
        duplicates = duplicate_map.get(meta.image_id)
        if duplicates:
            # Ignore self-reference if present.
            other = [d for d in duplicates if d != meta.image_id]
            if other:
                _add_warning(meta, "duplicate_file")
                meta.validation_status_note = ",".join(other) if False else None  # no-op guard
                # Store duplicate refs as a warning detail in report record only.

        # 9. Suspiciously small file.
        size = meta.file_size_bytes
        if size is not None and 0 < size < cfg.validation.min_file_size_bytes:
            _add_issue(meta, "suspiciously_small_file")

        # Final status.
        meta.validation_status = "invalid" if meta.validation_issues else "valid"

        for issue in meta.validation_issues:
            _increment(issue_counts, issue)
        # Count warning types once per record for report clarity.
        for warning in set(meta.metadata_warnings):
            _increment(warning_counts, warning)

        if meta.validation_issues or any(
            w in set(meta.metadata_warnings)
            for w in ("duplicate_file", "missing_exif_metadata", "missing_capture_session_id")
        ):
            flagged_records.append(
                {
                    "image_id": meta.image_id,
                    "original_path": meta.original_path,
                    "category_name": meta.category_name,
                    "validation_status": meta.validation_status,
                    "issues": list(meta.validation_issues),
                    "warnings": list(meta.metadata_warnings),
                    "duplicate_of": [d for d in (duplicate_map.get(meta.image_id) or []) if d != meta.image_id],
                    "error_message": meta.error_message,
                }
            )

    report.total_images = len(metadata_list)
    report.invalid_images = sum(1 for m in metadata_list if m.validation_status == "invalid")
    report.valid_images = report.total_images - report.invalid_images
    report.issue_counts = dict(sorted(issue_counts.items()))
    report.warning_counts = dict(sorted(warning_counts.items()))
    report.flagged_records = flagged_records

    # Dataset-level status. Missing categories / unknown folders are important but
    # do not imply source-image corruption; they are surfaced in the report.
    has_blocking_issues = report.invalid_images > 0
    has_folder_anomalies = bool(report.missing_categories or report.unknown_folders)
    if has_blocking_issues:
        report.dataset_validation_status = "invalid"
    elif has_folder_anomalies:
        report.dataset_validation_status = "valid_with_warnings"
    else:
        report.dataset_validation_status = "valid"

    logger.info(
        "Validation complete: %d/%d valid, %d invalid, status=%s",
        report.valid_images,
        report.total_images,
        report.invalid_images,
        report.dataset_validation_status,
    )
    return report


def write_validation_report(report: ValidationReport, path: Path) -> Path:
    """Write a validation report as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report.as_dict(), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


__all__ = ["ValidationReport", "validate_dataset", "write_validation_report"]
