"""Read-only Module 2.1 image loading, calibration lookup, and atomic output helpers."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.acquisition.camera_metadata import load_module0_lookup
from src.image_loader import discover_categories, discover_images, load_image

from .config import EnhancementSettings
from .models import EnhancedInputRecord


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        num = float(value)
        return num if np.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes"}


def _load_calibration_index(cal_path: Path) -> Dict[str, Dict[str, Any]]:
    """Index Module 1 calibration.json records by ``image_id``."""

    if not cal_path.is_file():
        return {}
    try:
        payload = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    images = payload.get("images") or []
    index: Dict[str, Dict[str, Any]] = {}
    for item in images:
        if not isinstance(item, dict):
            continue
        image_id = str(item.get("image_id") or "").strip()
        if image_id:
            index[image_id] = item
    return index


def _load_preprocessing_index(manifest_path: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    """Index Module 1 preprocessing_manifest.csv rows by ``(category, filename)``."""

    if not manifest_path.is_file():
        return {}
    index: Dict[Tuple[str, str], Dict[str, str]] = {}
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cat = str(row.get("category") or "").strip()
                fn = str(row.get("filename") or "").strip()
                if cat and fn:
                    index[(cat, fn)] = dict(row)
    except Exception:
        return {}
    return index


def resolve_selected_categories(
    settings: EnhancementSettings,
    requested: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return configured categories existing under ``dataset/processed/``."""

    if requested:
        wanted: List[str] = []
        for val in requested:
            for part in str(val).split(","):
                name = part.strip()
                if name and name not in wanted:
                    wanted.append(name)
        available = set(discover_categories(settings.processed_path, wanted))
        return [name for name in wanted if name in available]
    return discover_categories(settings.processed_path, settings.categories)


def discover_processed_inputs(
    settings: EnhancementSettings,
    *,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    image_name: Optional[str] = None,
) -> List[EnhancedInputRecord]:
    """Discover and validate accepted Module 1 crops in ``dataset/processed/``."""

    selected_cats = resolve_selected_categories(settings, categories)
    discovered = discover_images(
        settings.processed_path,
        selected_cats,
        extensions=settings.input.supported_formats,
    )

    if image_name:
        target = Path(image_name).name.lower()
        discovered = [(cat, path) for cat, path in discovered if path.name.lower() == target]

    if limit is not None and limit >= 0:
        per_cat_counts: Dict[str, int] = {}
        limited: List[Tuple[str, Path]] = []
        for cat, path in discovered:
            cnt = per_cat_counts.get(cat, 0)
            if cnt < limit:
                limited.append((cat, path))
                per_cat_counts[cat] = cnt + 1
        discovered = limited

    cal_index = _load_calibration_index(settings.calibration_json_path)
    m1_index = _load_preprocessing_index(settings.preprocessing_manifest_path)
    m0_lookup = load_module0_lookup(
        dataset_config_path=settings.dataset_config_file_path,
        base_dir=settings.base_dir,
    )

    records: List[EnhancedInputRecord] = []
    for category, path in discovered:
        m1_row = m1_index.get((category, path.name))
        # Cross-check Module 0 category spec read-only.
        raw_equiv = Path(settings.base_dir) / "Raw Images" / category / path.name
        m0_rec = m0_lookup.resolve_image_record(raw_equiv, category_name=category)

        image_id = (
            str(m1_row.get("image_id") or "").strip()
            if m1_row
            else str(m0_rec.get("image_id") or "")
        )
        category_id = (
            _safe_int(m1_row.get("category_id"), -1)
            if m1_row
            else int(m0_rec.get("category_id", -1))
        )
        if category_id is None:
            category_id = -1
        size_microns = (
            _safe_int(m1_row.get("size_microns"))
            if m1_row
            else _safe_int(m0_rec.get("size_microns"))
        )

        cal_entry = cal_index.get(image_id)
        cal_dict = cal_entry.get("calibration", {}) if cal_entry else {}
        cal_status = str(
            cal_dict.get("calibration_status")
            or (m1_row.get("calibration_status") if m1_row else "")
            or "missing"
        )
        ppi = _safe_float(
            cal_dict.get("pixels_per_inch"),
            _safe_float(m1_row.get("pixels_per_inch") if m1_row else 0.0),
        )
        mpp = _safe_float(
            cal_dict.get("microns_per_pixel"),
            _safe_float(m1_row.get("microns_per_pixel") if m1_row else 0.0),
        )
        low_res = bool(
            cal_dict.get("low_resolution_warning")
            if cal_entry
            else _safe_bool(m1_row.get("low_resolution_warning") if m1_row else False)
        )
        orientation = str(cal_dict.get("orientation") or "portrait")
        cal_present = bool(cal_entry is not None and ppi > 0.0 and cal_status != "failed")
        if not cal_present and m1_row and ppi > 0.0 and cal_status not in {"", "failed", "missing"}:
            cal_present = True

        homography_matrix = (
            (cal_entry.get("homography") or {}).get("matrix")
            if cal_entry
            else None
        )
        detected_corners = (
            dict(cal_entry.get("detected_corners") or {})
            if cal_entry
            else {}
        )

        rec = EnhancedInputRecord(
            image_id=image_id,
            category_name=category,
            category_id=int(category_id),
            size_microns=size_microns,
            filename=path.name,
            source_path=path,
            calibration_present=cal_present,
            calibration_status=cal_status,
            pixels_per_inch=ppi,
            microns_per_pixel=mpp,
            low_resolution_warning=low_res,
            orientation=orientation,
            detected_corners=detected_corners,
            homography_matrix=homography_matrix,
        )

        if m1_row and str(m1_row.get("status") or "").strip().lower() not in {"processed", ""}:
            rec.valid = False
            rec.error = f"not_module1_accepted:{m1_row.get('status')}"
        elif settings.input.require_calibration and not cal_present:
            rec.valid = False
            rec.error = "missing_or_invalid_calibration"
        elif (
            cal_status == "warning"
            and not settings.input.allow_warning_calibration
        ):
            rec.valid = False
            rec.error = "warning_calibration_disallowed"

        records.append(rec)

    return records


def load_input_record(
    record: EnhancedInputRecord,
    settings: Optional[EnhancementSettings] = None,
) -> EnhancedInputRecord:
    """Safely load image pixels onto ``record`` without modifying dimensions."""

    img = load_image(record.source_path)
    if img is None or img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
        record.valid = False
        record.error = record.error or "unreadable_image"
        record.image = None
        return record

    h, w = img.shape[:2]
    record.width = int(w)
    record.height = int(h)
    if h < 16 or w < 16:
        record.valid = False
        record.error = record.error or "image_too_small"
    record.image = img
    return record


def iter_enhanced_inputs(
    settings: EnhancementSettings,
    *,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    image_name: Optional[str] = None,
) -> Iterator[EnhancedInputRecord]:
    """Stream validated and loaded Module 2 input records."""

    for rec in discover_processed_inputs(
        settings, categories=categories, limit=limit, image_name=image_name
    ):
        yield load_input_record(rec, settings)


def _remove_if_exists(path: Path) -> None:
    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def atomic_write_image(path: Path, image: np.ndarray, jpeg_quality: int = 95) -> Path:
    """Atomically write an image (BGR or single-channel mask) via temp file + os.replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{suffix}")
    params: list[int] = []
    if suffix in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
    try:
        ok = cv2.imwrite(str(temp), image, params)
        if not ok:
            raise IOError(f"cv2.imwrite failed for {temp}")
        os.replace(temp, path)
    finally:
        _remove_if_exists(temp)
    return path


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix or '.txt'}")
    try:
        temp.write_text(text, encoding="utf-8")
        os.replace(temp, path)
    finally:
        _remove_if_exists(temp)
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    return atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> Path:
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
    return path


__all__ = [
    "atomic_write_csv",
    "atomic_write_image",
    "atomic_write_json",
    "atomic_write_text",
    "discover_processed_inputs",
    "iter_enhanced_inputs",
    "load_input_record",
    "resolve_selected_categories",
]
