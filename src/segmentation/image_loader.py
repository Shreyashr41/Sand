"""Read-only Module 3 input loader (Module 2 accepted outputs + Module 0/1 metadata)."""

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

from .config import SegmentationSettings
from .models import SegmentationInputRecord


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


def _resolve_repo_relative(raw: str | Path, base_dir: str | Path) -> Optional[Path]:
    text = str(raw or "").strip()
    if not text:
        return None
    candidate = Path(text)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        joined = Path(base_dir) / candidate
        if joined.is_file():
            return joined
    return candidate


def _load_calibration_index(cal_path: Path) -> Dict[str, Dict[str, Any]]:
    if not cal_path.is_file():
        return {}
    try:
        payload = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    index: Dict[str, Dict[str, Any]] = {}
    for item in payload.get("images") or []:
        if isinstance(item, dict):
            image_id = str(item.get("image_id") or "").strip()
            if image_id:
                index[image_id] = item
    return index


def _load_csv_index(manifest_path: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    if not manifest_path.is_file():
        return {}
    index: Dict[Tuple[str, str], Dict[str, str]] = {}
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                cat = str(row.get("category") or "").strip()
                fn = str(row.get("filename") or "").strip()
                if cat and fn:
                    index[(cat, fn)] = dict(row)
    except Exception:
        return {}
    return index


def resolve_selected_categories(
    settings: SegmentationSettings,
    requested: Optional[Sequence[str]] = None,
) -> List[str]:
    if requested:
        wanted: List[str] = []
        for val in requested:
            for part in str(val).split(","):
                name = part.strip()
                if name and name not in wanted:
                    wanted.append(name)
        available = set(discover_categories(settings.enhanced_path, wanted))
        return [name for name in wanted if name in available]
    return discover_categories(settings.enhanced_path, settings.categories)


def discover_accepted_module2_inputs(
    settings: SegmentationSettings,
    *,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    image_name: Optional[str] = None,
) -> List[SegmentationInputRecord]:
    """Discover accepted Module 2 outputs and join Module 0/1/2 metadata read-only."""

    selected_cats = resolve_selected_categories(settings, categories)
    m2_manifest_path = settings.enhancement_manifest_path
    m2_index = _load_csv_index(m2_manifest_path)
    m1_index = _load_csv_index(settings.preprocessing_manifest_path)
    cal_index = _load_calibration_index(settings.calibration_json_path)

    m0_lookup = None
    m0_missing_warning = False
    if settings.dataset_config_file_path.is_file():
        try:
            m0_lookup = load_module0_lookup(
                dataset_config_path=settings.dataset_config_file_path,
                base_dir=settings.base_dir,
            )
        except Exception:
            m0_missing_warning = True
    else:
        m0_missing_warning = True

    accepted_statuses = set(settings.input.accepted_statuses or ["accepted"])

    candidate_entries: List[Tuple[str, Path, Optional[Dict[str, str]]]] = []
    if m2_index:
        cat_order = {cat: idx for idx, cat in enumerate(selected_cats)}
        selected_set = set(selected_cats)
        for (cat, fn), row in m2_index.items():
            if cat not in selected_set:
                continue
            row_status = str(row.get("status") or "").strip().lower()
            if row_status not in accepted_statuses:
                continue
            out_path = _resolve_repo_relative(row.get("output_path") or "", settings.base_dir)
            fallback_path = settings.enhanced_path / cat / fn
            chosen_path = out_path if (out_path and out_path.is_file()) else fallback_path
            candidate_entries.append((cat, chosen_path, row))
        candidate_entries.sort(key=lambda item: (cat_order.get(item[0], 999), item[1].name))
    else:
        discovered = discover_images(
            settings.enhanced_path,
            selected_cats,
            extensions=settings.input.supported_formats,
        )
        for cat, path in discovered:
            candidate_entries.append((cat, path, None))

    if image_name:
        target = Path(image_name).name.lower()
        candidate_entries = [
            item for item in candidate_entries if item[1].name.lower() == target
        ]

    if limit is not None and limit >= 0:
        per_cat: Dict[str, int] = {}
        limited: List[Tuple[str, Path, Optional[Dict[str, str]]]] = []
        for cat, path, row in candidate_entries:
            cnt = per_cat.get(cat, 0)
            if cnt < limit:
                limited.append((cat, path, row))
                per_cat[cat] = cnt + 1
        candidate_entries = limited

    records: List[SegmentationInputRecord] = []
    for cat, enh_path, m2_row in candidate_entries:
        warnings: List[str] = []
        history: List[str] = ["module2_enhanced"]

        if m2_row is None:
            warnings.append("missing_module2_manifest_entry")
        if not m1_index:
            warnings.append("missing_module1_preprocessing_manifest")
        if not cal_index:
            warnings.append("missing_module1_calibration_json")
        if m0_missing_warning:
            warnings.append("missing_module0_lookup")

        fn = enh_path.name
        m1_row = m1_index.get((cat, fn))
        m0_rec: Dict[str, Any] = {}
        if m0_lookup is not None:
            raw_equiv = Path(settings.base_dir) / "Raw Images" / cat / fn
            m0_rec = m0_lookup.resolve_image_record(raw_equiv, category_name=cat)

        image_id = (
            str(m2_row.get("image_id") or "").strip()
            if m2_row
            else ""
        ) or (
            str(m1_row.get("image_id") or "").strip() if m1_row else ""
        ) or str(m0_rec.get("image_id") or "")
        if not image_id:
            image_id = f"untracked_{cat.replace(' ', '_')}_{Path(fn).stem}"
            warnings.append("missing_image_id")

        category_id = _safe_int(
            (m2_row.get("category_id") if m2_row else None)
            or (m1_row.get("category_id") if m1_row else None)
            or m0_rec.get("category_id"),
            default=-1,
        )
        if category_id is None:
            category_id = -1

        size_microns = _safe_int(
            (m2_row.get("size_microns") if m2_row else None)
            or (m1_row.get("size_microns") if m1_row else None)
            or m0_rec.get("size_microns"),
            default=None,
        )

        # Resolve optional Module 1 crop, Module 2 minimal enhanced, and Module 2 grid mask.
        crop_path: Optional[Path] = None
        if m2_row and m2_row.get("source_path"):
            p = _resolve_repo_relative(m2_row["source_path"], settings.base_dir)
            if p and p.is_file():
                crop_path = p
        if crop_path is None:
            fallback_crop = settings.processed_path / cat / fn
            if fallback_crop.is_file():
                crop_path = fallback_crop
            else:
                warnings.append("missing_module1_crop_reference")

        minimal_path: Optional[Path] = None
        if settings.input.use_minimal_enhanced_if_available:
            if m2_row and m2_row.get("minimal_enhanced_path"):
                p = _resolve_repo_relative(m2_row["minimal_enhanced_path"], settings.base_dir)
                if p and p.is_file():
                    minimal_path = p
            if minimal_path is None:
                stem = Path(fn).stem
                for ext in (".jpg", ".png", ".jpeg"):
                    cand = settings.minimal_enhanced_path / cat / f"{stem}{ext}"
                    if cand.is_file():
                        minimal_path = cand
                        break
            if minimal_path is None:
                warnings.append("missing_minimal_enhanced_image")

        grid_mask_path: Optional[Path] = None
        if settings.input.use_grid_mask_if_available:
            if m2_row and m2_row.get("grid_mask_path"):
                p = _resolve_repo_relative(m2_row["grid_mask_path"], settings.base_dir)
                if p and p.is_file():
                    grid_mask_path = p
            if grid_mask_path is None:
                cand = settings.grid_masks_path / cat / f"{Path(fn).stem}_grid_mask.png"
                if cand.is_file():
                    grid_mask_path = cand
            if grid_mask_path is None:
                warnings.append("missing_module2_grid_mask")

        # Resolve calibration metadata.
        cal_entry = cal_index.get(image_id)
        cal_dict = cal_entry.get("calibration", {}) if cal_entry else {}
        ppi = _safe_float(
            (m2_row.get("pixels_per_inch") if m2_row else None)
            or cal_dict.get("pixels_per_inch")
            or (m1_row.get("pixels_per_inch") if m1_row else None),
            0.0,
        )
        mpp = _safe_float(
            (m2_row.get("microns_per_pixel") if m2_row else None)
            or cal_dict.get("microns_per_pixel")
            or (m1_row.get("microns_per_pixel") if m1_row else None),
            0.0,
        )
        cal_status = str(
            (m2_row.get("calibration_status") if m2_row else "")
            or cal_dict.get("calibration_status")
            or (m1_row.get("calibration_status") if m1_row else "")
            or "missing"
        )
        low_res = bool(
            _safe_bool(m2_row.get("low_resolution_warning"))
            if m2_row and m2_row.get("low_resolution_warning") not in (None, "")
            else cal_dict.get(
                "low_resolution_warning",
                _safe_bool(m1_row.get("low_resolution_warning") if m1_row else False),
            )
        )
        cal_present = bool(ppi > 0.0 and mpp > 0.0 and cal_status not in {"missing", "failed"})
        if not cal_present:
            warnings.append("missing_calibration_metadata")
        elif cal_status == "warning" or low_res:
            history.append("module1_calibration_warning")

        if m2_row:
            history.append(
                "m2("
                + ",".join(
                    filter(
                        None,
                        [
                            m2_row.get("illumination_method", ""),
                            m2_row.get("denoising_method", ""),
                            m2_row.get("contrast_method", ""),
                            m2_row.get("suppression_method", ""),
                        ],
                    )
                )
                + ")"
            )

        rec = SegmentationInputRecord(
            image_id=image_id,
            category_name=cat,
            category_id=int(category_id),
            size_microns=size_microns,
            filename=fn,
            enhanced_path=enh_path,
            original_crop_path=crop_path,
            minimal_enhanced_path=minimal_path,
            grid_mask_path=grid_mask_path,
            pixels_per_inch=ppi,
            microns_per_pixel=mpp,
            calibration_present=cal_present,
            calibration_status=cal_status,
            low_resolution_warning=low_res,
            module2_status=str(m2_row.get("status") if m2_row else "accepted"),
            module2_grid_confidence=_safe_float(
                m2_row.get("grid_confidence") if m2_row else 0.0, 0.0
            ),
            module2_edge_preservation=_safe_float(
                m2_row.get("edge_preservation_score") if m2_row else 0.0, 0.0
            ),
            processing_history=history,
            warnings=sorted(set(warnings)),
        )

        if not enh_path.is_file():
            rec.valid = False
            rec.error = "missing_enhanced_image_file"
        elif settings.input.require_calibration and not cal_present:
            rec.valid = False
            rec.error = "missing_calibration_metadata"

        records.append(rec)

    return records


def load_segmentation_input(
    record: SegmentationInputRecord,
    *,
    load_optional_images: bool = True,
) -> SegmentationInputRecord:
    """Load required Module 2 enhanced image and optional auxiliary images read-only."""

    # Live inference can provide a frame directly in memory. Batch/offline
    # callers continue to load their accepted Module 2 artifact from disk.
    img = record.enhanced_image
    if img is None:
        img = load_image(record.enhanced_path)
    if img is None or img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
        record.valid = False
        record.error = record.error or "unreadable_enhanced_image"
        record.enhanced_image = None
        return record

    h, w = img.shape[:2]
    record.width = int(w)
    record.height = int(h)
    record.enhanced_image = img
    if h < 16 or w < 16:
        record.valid = False
        record.error = record.error or "image_too_small"
        return record

    if load_optional_images:
        if record.minimal_enhanced_path is not None and record.minimal_enhanced_path.is_file():
            min_img = load_image(record.minimal_enhanced_path)
            if min_img is not None and min_img.shape[:2] == (h, w):
                record.minimal_enhanced_image = min_img
            else:
                record.warnings = sorted(set(record.warnings + ["minimal_enhanced_dimension_mismatch"]))

        if record.grid_mask_path is not None and record.grid_mask_path.is_file():
            gm = cv2.imread(str(record.grid_mask_path), cv2.IMREAD_GRAYSCALE)
            if gm is not None and gm.shape[:2] == (h, w):
                record.grid_mask = (gm > 0).astype(np.uint8) * 255
            else:
                record.warnings = sorted(set(record.warnings + ["grid_mask_dimension_mismatch"]))

    return record


def iter_segmentation_inputs(
    settings: SegmentationSettings,
    *,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    image_name: Optional[str] = None,
) -> Iterator[SegmentationInputRecord]:
    for rec in discover_accepted_module2_inputs(
        settings, categories=categories, limit=limit, image_name=image_name
    ):
        yield load_segmentation_input(rec)


def _remove_if_exists(path: Path) -> None:
    try:
        if path.is_file() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def atomic_write_image(path: Path, image: np.ndarray, jpeg_quality: int = 95) -> Path:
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
    "discover_accepted_module2_inputs",
    "iter_segmentation_inputs",
    "load_segmentation_input",
    "resolve_selected_categories",
]
