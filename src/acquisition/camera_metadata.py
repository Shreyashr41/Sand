"""Camera/image acquisition metadata extraction for SandVision Module 1.

This module is READ-ONLY with respect to dataset assets. It extracts EXIF
metadata where available and resolves stable Module 0 identifiers from
``dataset/manifests/images.csv`` / ``config/dataset.yaml`` without modifying
those files.

Important constraints:
- ``camera_height`` is ``None`` unless explicitly provided by the caller.
  GPS altitude is never used as camera height.
- ``capture_session_id`` is ``None`` unless explicitly provided or present in
  Module 0 manifests. This module never fabricates a session id.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

from PIL import ExifTags, Image

from src.dataset_manager.config import (
    CategorySpec,
    DatasetConfig,
    load_dataset_config,
)

EXIF_TAGS = {int(code): str(name) for code, name in ExifTags.TAGS.items()}

# Default categories mirror config/dataset.yaml and Module 0 defaults.
DEFAULT_CATEGORY_SPECS: tuple[CategorySpec, ...] = (
    CategorySpec(id=0, name="53 M", size_microns=53),
    CategorySpec(id=1, name="75 M", size_microns=75),
    CategorySpec(id=2, name="106 M", size_microns=106),
    CategorySpec(id=3, name="150 M", size_microns=150),
    CategorySpec(id=4, name="212 M", size_microns=212),
    CategorySpec(id=5, name="425 M", size_microns=425),
    CategorySpec(id=6, name="600 M", size_microns=600),
    CategorySpec(id=7, name="850 M", size_microns=850),
    CategorySpec(id=8, name="1700 M", size_microns=1700),
)


@dataclass
class AcquisitionMetadata:
    """Metadata captured/derived for one acquired image frame."""

    image_id: str
    category_id: int
    original_filename: str
    camera_model: Optional[str]
    capture_timestamp: Optional[str]
    image_width: int
    image_height: int
    camera_height: Optional[float]
    camera_lens: Optional[str]
    exposure_time: Optional[float]
    iso: Optional[int]
    capture_session_id: Optional[str]
    category_name: str = ""
    size_microns: Optional[int] = None
    source_path: str = ""
    file_extension: str = ""
    file_size_bytes: Optional[int] = None
    detected_format: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "category_id": int(self.category_id),
            "category_name": self.category_name,
            "size_microns": self.size_microns,
            "original_filename": self.original_filename,
            "source_path": self.source_path,
            "file_extension": self.file_extension,
            "detected_format": self.detected_format,
            "file_size_bytes": self.file_size_bytes,
            "camera_model": self.camera_model,
            "capture_timestamp": self.capture_timestamp,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "camera_height": self.camera_height,
            "camera_lens": self.camera_lens,
            "exposure_time": self.exposure_time,
            "iso": self.iso,
            "capture_session_id": self.capture_session_id,
        }


def _clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            value = str(value)
    text = str(value).strip().replace("\x00", "").strip()
    return text or None


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            denom = float(value[1])
            return None if denom == 0 else float(value[0]) / denom
        except Exception:
            return None
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            denom = float(value.denominator)
            return None if denom == 0 else float(value.numerator) / denom
    except Exception:
        pass
    try:
        return float(str(value).strip())
    except Exception:
        return None


def _to_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return int(value)
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            return _to_int(value[0])
        if len(value) == 2:
            as_float = _to_float(value)
            return int(round(as_float)) if as_float is not None else None
        return None
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            as_float = _to_float(value)
            return int(round(as_float)) if as_float is not None else None
    except Exception:
        pass
    text = _clean_text(value)
    if text is None:
        return None
    try:
        return int(text)
    except Exception:
        try:
            return int(round(float(text)))
        except Exception:
            return None


def _normalize_exif_datetime(value: Any) -> Optional[str]:
    text = _clean_text(value)
    if text is None:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y:%m:%d %H:%M:%S")
        except Exception:
            continue
    return text


def _safe_stat_size(path: Path) -> Optional[int]:
    try:
        return int(path.stat().st_size)
    except Exception:
        return None


def _posix_rel(path: Path, base_dir: Path) -> str:
    try:
        rel = path.resolve().relative_to(base_dir.resolve())
    except Exception:
        rel = Path(path.name)
    return rel.as_posix()


def compute_module0_image_id(category_id: int, relative_path: str) -> str:
    """Deterministic fallback image ID matching Module 0's scheme."""

    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:10]
    return f"sv_{int(category_id):02d}_{digest}"


def _parse_category_specs_from_config(
    config: DatasetConfig,
) -> tuple[dict[str, CategorySpec], dict[int, CategorySpec]]:
    return {s.name: s for s in config.categories}, {int(s.id): s for s in config.categories}


def _default_category_maps() -> tuple[dict[str, CategorySpec], dict[int, CategorySpec]]:
    return {s.name: s for s in DEFAULT_CATEGORY_SPECS}, {int(s.id): s for s in DEFAULT_CATEGORY_SPECS}


class Module0Lookup:
    """Read-only resolver for Module 0 category IDs and manifest image IDs."""

    def __init__(
        self,
        *,
        base_dir: Path,
        category_by_name: Mapping[str, CategorySpec],
        category_by_id: Mapping[int, CategorySpec],
        manifest_by_path: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.category_by_name = dict(category_by_name)
        self.category_by_id = dict(category_by_id)
        self.manifest_by_path = dict(manifest_by_path or {})

    def category_spec(
        self,
        *,
        category_name: str = "",
        category_id: Optional[int] = None,
        source_path: Path | None = None,
    ) -> CategorySpec:
        name = str(category_name or "").strip()
        if not name and source_path is not None:
            try:
                name = source_path.parent.name
            except Exception:
                name = ""
        if name and name in self.category_by_name:
            return self.category_by_name[name]
        if category_id is not None:
            cid = int(category_id)
            if cid in self.category_by_id:
                return self.category_by_id[cid]
            return CategorySpec(id=cid, name=name, size_microns=-1)
        return CategorySpec(id=-1, name=name, size_microns=-1)

    def resolve_image_record(
        self,
        source_path: Path,
        *,
        category_name: str = "",
        category_id: Optional[int] = None,
    ) -> dict[str, Any]:
        rel = _posix_rel(source_path, self.base_dir)
        manifest_row = self.manifest_by_path.get(rel)
        if manifest_row:
            out = dict(manifest_row)
            out.setdefault("original_path", rel)
            return out
        spec = self.category_spec(category_name=category_name, category_id=category_id, source_path=source_path)
        return {
            "image_id": compute_module0_image_id(spec.id, rel),
            "category_id": int(spec.id),
            "category_name": spec.name,
            "size_microns": spec.size_microns if spec.size_microns >= 0 else None,
            "original_path": rel,
            "capture_session_id": None,
        }


def _read_manifest_index(manifest_path: Path, base_dir: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists() or not manifest_path.is_file():
        return index
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                original = _clean_text(row.get("original_path")) or ""
                if not original:
                    continue
                original_norm = Path(original).as_posix()
                index[original_norm] = {
                    "image_id": _clean_text(row.get("image_id")),
                    "category_id": _to_int(row.get("category_id")) if _to_int(row.get("category_id")) is not None else -1,
                    "category_name": _clean_text(row.get("category_name")) or "",
                    "size_microns": _to_int(row.get("size_microns")),
                    "original_path": original_norm,
                    "capture_session_id": _clean_text(row.get("capture_session_id")),
                }
    except Exception:
        return {}
    return index


def load_module0_lookup(
    dataset_config_path: str | Path | None = None,
    manifests_dir: str | Path | None = None,
    *,
    base_dir: str | Path | None = None,
) -> Module0Lookup:
    """Load read-only Module 0 category/manifest lookup information."""

    cfg_path = Path(dataset_config_path) if dataset_config_path else Path("config/dataset.yaml")
    resolved_base = Path(base_dir).resolve() if base_dir is not None else None

    config: DatasetConfig | None = None
    try:
        config = load_dataset_config(cfg_path, base_dir=resolved_base) if resolved_base is not None else load_dataset_config(cfg_path)
    except Exception:
        config = None

    if config is not None:
        by_name, by_id = _parse_category_specs_from_config(config)
        root = config.base_dir
        manifest_path = Path(manifests_dir) / "images.csv" if manifests_dir is not None else config.manifests_path / "images.csv"
        if not Path(manifest_path).is_absolute():
            manifest_path = root / manifest_path
    else:
        by_name, by_id = _default_category_maps()
        root = resolved_base or Path.cwd().resolve()
        manifest_path = Path(manifests_dir) / "images.csv" if manifests_dir else root / "dataset" / "manifests" / "images.csv"
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path

    return Module0Lookup(
        base_dir=root,
        category_by_name=by_name,
        category_by_id=by_id,
        manifest_by_path=_read_manifest_index(Path(manifest_path), root),
    )


def _read_exif_tags(path: Path) -> dict[str, Any]:
    """Read EXIF tags from an image file. Returns {} on any failure."""
    try:
        with Image.open(path) as img:
            exif_obj = img.getexif()
            if not exif_obj:
                return {}
            tags: dict[str, Any] = {}
            for tag_id, value in exif_obj.items():
                tags[EXIF_TAGS.get(int(tag_id), str(tag_id))] = value
            try:
                exif_ifd = exif_obj.get_ifd(ExifTags.IFD.Exif)
            except Exception:
                exif_ifd = None
            if exif_ifd:
                for tag_id, value in exif_ifd.items():
                    tags.setdefault(EXIF_TAGS.get(int(tag_id), str(tag_id)), value)
            # GPS IFD intentionally ignored (never used for camera_height).
            return tags
    except Exception:
        return {}


def extract_exif_metadata(path: Path) -> dict[str, Any]:
    """Extract normalized EXIF fields needed by Module 1.1."""
    tags = _read_exif_tags(Path(path))
    make = _clean_text(tags.get("Make"))
    model = _clean_text(tags.get("Model"))
    if make and model:
        camera_model = model if model.lower().startswith(make.lower() + " ") else f"{make} {model}".strip()
    else:
        camera_model = model or make

    capture_timestamp = (
        _normalize_exif_datetime(tags.get("DateTimeOriginal"))
        or _normalize_exif_datetime(tags.get("DateTimeDigitized"))
        or _normalize_exif_datetime(tags.get("DateTime"))
    )

    exposure_time = _to_float(tags.get("ExposureTime"))
    iso = _to_int(tags.get("ISOSpeedRatings"))
    if iso is None:
        iso = _to_int(tags.get("PhotographicSensitivity"))
    if iso is None:
        for key in ("ISO", "ISOSpeed", "SensitivityType"):
            iso = _to_int(tags.get(key))
            if iso is not None:
                break

    lens = _clean_text(tags.get("LensModel")) or _clean_text(tags.get("LensMake"))
    return {
        "camera_model": camera_model,
        "capture_timestamp": capture_timestamp,
        "exposure_time": exposure_time,
        "iso": iso,
        "camera_lens": lens,
        "camera_height": None,  # never inferred from GPSAltitude
    }


def _resolve_image_shape(path: Path, image_shape: tuple[int, ...] | None) -> tuple[int, int, Optional[str]]:
    if image_shape is not None and len(image_shape) >= 2:
        # numpy shape is (H, W, C)
        return int(image_shape[1]), int(image_shape[0]), None
    try:
        with Image.open(path) as img:
            width, height = img.size
            fmt = _clean_text(img.format)
            return int(width), int(height), fmt.lower() if fmt else None
    except Exception:
        return 0, 0, None


def extract_acquisition_metadata(
    path: str | Path,
    *,
    category_name: str = "",
    category_id: Optional[int] = None,
    image_id: Optional[str] = None,
    capture_session_id: Optional[str] = None,
    image_shape: tuple[int, ...] | None = None,
    module0_lookup: Module0Lookup | None = None,
    base_dir: str | Path | None = None,
) -> AcquisitionMetadata:
    """Extract :class:`AcquisitionMetadata` for an image path.

    The function reads EXIF when available and resolves image/category IDs via
    Module 0 manifests when a lookup is provided (or can be loaded). It never
    fabricates ``camera_height`` or ``capture_session_id``.
    """
    source = Path(path)
    root = Path(base_dir).resolve() if base_dir is not None else None
    lookup = module0_lookup
    if lookup is None:
        try:
            lookup = load_module0_lookup(base_dir=root)
        except Exception:
            lookup = None

    if lookup is not None:
        record = lookup.resolve_image_record(source, category_name=category_name, category_id=category_id)
    else:
        name = str(category_name or source.parent.name)
        cid = int(category_id) if category_id is not None else -1
        rel = source.name
        if root is not None:
            try:
                rel = source.resolve().relative_to(root).as_posix()
            except Exception:
                rel = source.name
        record = {
            "image_id": compute_module0_image_id(cid, rel),
            "category_id": cid,
            "category_name": name,
            "size_microns": None,
            "original_path": rel,
            "capture_session_id": None,
        }

    exif = extract_exif_metadata(source)
    width, height, detected_format = _resolve_image_shape(source, image_shape)

    resolved_image_id = str(image_id or record.get("image_id") or "")
    resolved_category_id = int(category_id if category_id is not None else (record.get("category_id") if record.get("category_id") is not None else -1))
    resolved_category_name = str(category_name or record.get("category_name") or "")
    resolved_size_int = _to_int(record.get("size_microns"))
    resolved_session = capture_session_id if capture_session_id is not None else _clean_text(record.get("capture_session_id"))

    return AcquisitionMetadata(
        image_id=resolved_image_id,
        category_id=resolved_category_id,
        original_filename=source.name,
        camera_model=exif.get("camera_model"),
        capture_timestamp=exif.get("capture_timestamp"),
        image_width=width,
        image_height=height,
        camera_height=None,  # NEVER fabricate (and never derive from GPSAltitude)
        camera_lens=exif.get("camera_lens"),
        exposure_time=exif.get("exposure_time"),
        iso=exif.get("iso"),
        capture_session_id=resolved_session,
        category_name=resolved_category_name,
        size_microns=resolved_size_int,
        source_path=str(record.get("original_path") or source.as_posix()),
        file_extension=source.suffix.lower(),
        file_size_bytes=_safe_stat_size(source),
        detected_format=detected_format or (source.suffix.lower().lstrip(".") or None),
    )


__all__ = [
    "AcquisitionMetadata",
    "Module0Lookup",
    "compute_module0_image_id",
    "extract_acquisition_metadata",
    "extract_exif_metadata",
    "load_module0_lookup",
]
