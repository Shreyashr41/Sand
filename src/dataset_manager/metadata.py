"""Metadata extraction for SandVision dataset management (Module 0).

This module reads file and image metadata for scanned files. It never modifies
source images and never fabricates unavailable metadata such as capture sessions.
"""

from __future__ import annotations

import csv
import hashlib
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, UnidentifiedImageError

from .config import DatasetConfig
from .scanner import ScanResult, ScannedFile

logger = logging.getLogger(__name__)

_EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
# DateTimeOriginal/Digitized live in Exif IFD in Pillow's tag mapping too, but keep
# common names for robustness when reading the top-level exif mapping.
_CAPTURE_DATE_KEYS = ("DateTimeOriginal", "DateTimeDigitized", "DateTime")


@dataclass
class ImageMetadata:
    """Metadata record for one dataset image (or unsupported file)."""

    image_id: str
    filename: str
    file_extension: str
    original_path: str
    absolute_path: str
    category_id: int
    category_name: str
    size_microns: int
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    file_size_bytes: int | None = None
    sha256: str | None = None
    capture_date: str | None = None
    camera_model: str | None = None
    # Always None unless an explicit session tag exists in source metadata.
    # This project must never invent session IDs.
    capture_session_id: str | None = None
    processing_status: str = "unprocessed"
    validation_status: str = "unknown"
    decode_ok: bool = False
    detected_format: str | None = None
    error_message: str | None = None
    metadata_warnings: list[str] = field(default_factory=list)
    validation_issues: list[str] = field(default_factory=list)
    # Assigned by the splitter ("train" | "validation" | "test" | "excluded").
    # Remains None until dataset splitting runs.
    split: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON/CSV-friendly dictionary."""
        return asdict(self)


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_processing_status_map(report_path: Path) -> dict[tuple[str, str], str]:
    """Load Phase 1 processing statuses keyed by (category, filename).

    Phase 1's current report (``outputs/reports/results.csv``) contains
    ``category``, ``filename`` and ``status`` columns. Older/legacy fixtures may
    instead use an ``image`` column, which is accepted as a fallback. Missing or
    malformed reports are treated as no status data.
    """
    status_map: dict[tuple[str, str], str] = {}
    if not report_path.exists():
        return status_map

    try:
        with report_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if not isinstance(row, dict):
                    continue
                category = (row.get("category") or "").strip()
                image = (row.get("filename") or row.get("image") or "").strip()
                status = (row.get("status") or "").strip()
                if category and image and status:
                    status_map[(category, image)] = status
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        logger.warning("Could not read preprocessing report %s: %s", report_path, exc)
        return {}

    return status_map


def _normalize_exif_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            value = str(value)
    text = str(value).strip()
    # EXIF often contains null-padded strings.
    text = text.replace("\x00", "").strip()
    return text or None


def _extract_exif_fields(image: Image.Image) -> dict[str, Any]:
    """Extract a flat EXIF mapping with human-readable tag names when possible."""
    result: dict[str, Any] = {}
    try:
        exif = image.getexif()
    except Exception:
        return result
    if not exif:
        return result

    # Base IFD
    for tag_id, value in exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
        result[tag_name] = value

    # Exif sub-IFD (contains DateTimeOriginal/DateTimeDigitized)
    try:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception:
        exif_ifd = None
    if exif_ifd:
        for tag_id, value in exif_ifd.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            result.setdefault(tag_name, value)

    return result


def _extract_capture_date(exif: dict[str, Any]) -> str | None:
    for key in _CAPTURE_DATE_KEYS:
        value = _normalize_exif_text(exif.get(key))
        if value:
            return value
    return None


def _extract_camera_model(exif: dict[str, Any]) -> str | None:
    make = _normalize_exif_text(exif.get("Make"))
    model = _normalize_exif_text(exif.get("Model"))
    if model and make:
        # Avoid "Apple Apple iPhone ..." style duplication.
        if model.lower().startswith(make.lower()):
            return model
        return f"{make} {model}".strip()
    return model or make


def _extract_capture_session_id(_exif: dict[str, Any]) -> str | None:
    """Return explicit capture session id if present.

    SandVision's current dataset has no explicit session tag. We intentionally do
    not infer or fabricate session IDs from timestamps/filenames.
    """
    return None


def extract_image_metadata(
    scanned: ScannedFile,
    cfg: DatasetConfig,
    processing_status_map: dict[tuple[str, str], str] | None = None,
) -> ImageMetadata:
    """Extract metadata for a scanned file.

    The function is defensive: unreadable/corrupt files return a metadata record
    with ``decode_ok=False`` and an error message instead of raising.
    """
    if processing_status_map is None:
        processing_status_map = load_processing_status_map(cfg.preprocessing_report_path)

    metadata = ImageMetadata(
        image_id=scanned.image_id,
        filename=scanned.filename,
        file_extension=scanned.file_extension,
        original_path=scanned.original_path,
        absolute_path=str(scanned.absolute_path),
        category_id=scanned.category_id,
        category_name=scanned.category_name,
        size_microns=scanned.size_microns,
        capture_session_id=None,
        processing_status=processing_status_map.get(
            (scanned.category_name, scanned.filename), "unprocessed"
        ),
    )

    path = scanned.absolute_path

    # File-level metadata.
    try:
        stat = path.stat()
        metadata.file_size_bytes = int(stat.st_size)
    except OSError as exc:
        metadata.error_message = f"stat_failed: {exc}"
        metadata.metadata_warnings.append("unreadable_file")
        metadata.decode_ok = False
        return metadata

    try:
        metadata.sha256 = _sha256_file(path)
    except OSError as exc:
        metadata.error_message = f"sha256_failed: {exc}"
        metadata.metadata_warnings.append("unreadable_file")
        metadata.decode_ok = False
        return metadata

    # Decode/image metadata.
    try:
        # verify() checks file structure; reopen to access pixels/size/bands reliably.
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            img.load()
            metadata.width = int(img.width)
            metadata.height = int(img.height)
            try:
                bands = img.getbands()
                metadata.channels = len(bands) if bands else None
            except Exception:
                metadata.channels = None
            metadata.detected_format = (img.format or None)
            if metadata.detected_format:
                metadata.detected_format = str(metadata.detected_format).upper()

            exif = _extract_exif_fields(img)
            metadata.capture_date = _extract_capture_date(exif)
            metadata.camera_model = _extract_camera_model(exif)
            metadata.capture_session_id = _extract_capture_session_id(exif)

        metadata.decode_ok = True
        if metadata.capture_date is None:
            metadata.metadata_warnings.append("missing_capture_date")
        if metadata.camera_model is None:
            metadata.metadata_warnings.append("missing_camera_model")
        # capture_session_id is expected to be absent for this dataset.
        if metadata.capture_session_id is None:
            metadata.metadata_warnings.append("missing_capture_session_id")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        metadata.decode_ok = False
        metadata.error_message = f"decode_failed: {type(exc).__name__}: {exc}"
        logger.warning("Failed to decode image %s: %s", scanned.original_path, exc)
    except Exception as exc:  # pragma: no cover - defensive guard
        metadata.decode_ok = False
        metadata.error_message = f"decode_failed: {type(exc).__name__}: {exc}"
        logger.warning("Unexpected decode error for %s: %s", scanned.original_path, exc)

    # Ensure we never fabricate a session id.
    if metadata.capture_session_id is not None and not str(metadata.capture_session_id).strip():
        metadata.capture_session_id = None

    return metadata


def extract_batch_metadata(
    scan_result: ScanResult,
    cfg: DatasetConfig,
    *,
    include_unsupported: bool = True,
) -> list[ImageMetadata]:
    """Extract metadata for all scanned files in a deterministic order."""
    processing_status_map = load_processing_status_map(cfg.preprocessing_report_path)
    records: list[ImageMetadata] = []

    for scanned in scan_result.files:
        records.append(extract_image_metadata(scanned, cfg, processing_status_map))

    if include_unsupported:
        for scanned in scan_result.unsupported_files:
            records.append(extract_image_metadata(scanned, cfg, processing_status_map))

    return records


__all__ = [
    "ImageMetadata",
    "extract_batch_metadata",
    "extract_image_metadata",
    "load_processing_status_map",
]
