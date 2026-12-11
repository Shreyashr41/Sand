"""Filesystem scanner for SandVision dataset management (Module 0).

This module discovers image files under ``Raw Images/`` without modifying any
source data. It only scans recognized category directories and explicitly skips
excluded directories such as ``Mix/`` and ``All photos sand/``.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .config import CategorySpec, DatasetConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScannedFile:
    """A file discovered during dataset scanning."""

    image_id: str
    filename: str
    file_extension: str
    original_path: str
    absolute_path: Path
    category_id: int
    category_name: str
    size_microns: int
    is_supported_extension: bool


@dataclass
class ScanResult:
    """Result of scanning the raw dataset directory."""

    raw_images_dir: Path
    categories_found: list[str] = field(default_factory=list)
    missing_categories: list[str] = field(default_factory=list)
    unknown_folders: list[str] = field(default_factory=list)
    ignored_excluded_dirs: list[str] = field(default_factory=list)
    files: list[ScannedFile] = field(default_factory=list)
    unsupported_files: list[ScannedFile] = field(default_factory=list)
    root_files: list[str] = field(default_factory=list)
    category_counts: dict[str, int] = field(default_factory=dict)


def _is_hidden(path: Path, *, root: Path) -> bool:
    """Return True if any path component relative to root is dot-prefixed."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return any(part.startswith(".") for part in rel.parts)


def _relative_posix(path: Path, root: Path) -> str:
    """Return a deterministic POSIX-style path relative to root when possible."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    return rel.as_posix()


def _make_image_id(category: CategorySpec, original_path: str) -> str:
    digest = hashlib.sha256(original_path.encode("utf-8")).hexdigest()[:10]
    return f"sv_{category.id:02d}_{digest}"


def _record_file(
    path: Path,
    *,
    category: CategorySpec,
    cfg: DatasetConfig,
    supported: set[str],
) -> ScannedFile:
    ext = path.suffix.lower()
    original_path = _relative_posix(path, cfg.base_dir)
    return ScannedFile(
        image_id=_make_image_id(category, original_path),
        filename=path.name,
        file_extension=ext,
        original_path=original_path,
        absolute_path=path,
        category_id=category.id,
        category_name=category.name,
        size_microns=category.size_microns,
        is_supported_extension=ext in supported,
    )


def scan_dataset(cfg: DatasetConfig) -> ScanResult:
    """Scan ``cfg.raw_images_path`` for dataset files.

    The scan is read-only. It only inspects direct subdirectories of the raw
    images directory, ignores excluded directories, and records unknown folders
    without entering them.
    """
    raw_dir = cfg.raw_images_path
    result = ScanResult(raw_images_dir=raw_dir)
    supported = {ext.lower() for ext in cfg.supported_extensions}

    if not raw_dir.exists():
        logger.warning("Raw images directory does not exist: %s", raw_dir)
        result.missing_categories = [c.name for c in cfg.categories]
        for category in cfg.categories:
            result.category_counts[category.name] = 0
        return result

    if not raw_dir.is_dir():
        raise NotADirectoryError(f"Raw images path is not a directory: {raw_dir}")

    direct_children = sorted(raw_dir.iterdir(), key=lambda p: p.name.casefold())
    category_by_name = cfg.category_by_name
    found_categories: set[str] = set()

    # Record stray non-hidden files directly under Raw Images/.
    for child in direct_children:
        if child.is_file():
            if child.name.startswith("."):
                continue
            result.root_files.append(_relative_posix(child, cfg.base_dir))
        # Directories handled below.

    for child in direct_children:
        if not child.is_dir():
            continue
        name = child.name
        if name.startswith("."):
            # Hidden directory at root level - ignore silently (not a dataset folder).
            continue

        fold = name.casefold()
        if fold in cfg.excluded_dir_names:
            result.ignored_excluded_dirs.append(name)
            logger.info("Skipping excluded directory: %s", name)
            continue

        category = category_by_name.get(name)
        if category is None:
            # Unknown folder: record but never scan into dataset.
            result.unknown_folders.append(name)
            logger.warning("Unknown folder in raw images directory (ignored): %s", name)
            continue

        found_categories.add(name)
        cat_supported: list[ScannedFile] = []
        cat_unsupported: list[ScannedFile] = []

        # Recursive discovery inside recognized category folder.
        for path in sorted(child.rglob("*"), key=lambda p: _relative_posix(p, child).casefold()):
            if not path.is_file():
                continue
            if _is_hidden(path, root=child):
                continue
            scanned = _record_file(path, category=category, cfg=cfg, supported=supported)
            if scanned.is_supported_extension:
                cat_supported.append(scanned)
            else:
                cat_unsupported.append(scanned)
                logger.warning(
                    "Unsupported file in category '%s': %s",
                    category.name,
                    scanned.original_path,
                )

        result.files.extend(cat_supported)
        result.unsupported_files.extend(cat_unsupported)
        result.category_counts[name] = len(cat_supported)

        if len(cat_supported) == 0:
            # Empty/missing-for-practical-purposes category (no supported images).
            logger.warning("Configured category has no supported images: %s", name)

    # Categories present but missing/empty.
    for category in cfg.categories:
        if category.name not in found_categories:
            result.missing_categories.append(category.name)
            result.category_counts.setdefault(category.name, 0)
        elif result.category_counts.get(category.name, 0) == 0:
            # Present as folder but no supported images.
            result.missing_categories.append(category.name)

    result.categories_found = [c.name for c in cfg.categories if c.name in found_categories]
    result.missing_categories = sorted(set(result.missing_categories), key=lambda n: n.casefold())

    # Deterministic sort.
    result.files.sort(key=lambda f: (f.category_id, f.original_path.casefold(), f.original_path))
    result.unsupported_files.sort(
        key=lambda f: (f.category_id, f.original_path.casefold(), f.original_path)
    )
    result.root_files.sort(key=lambda p: p.casefold())
    result.unknown_folders.sort(key=lambda n: n.casefold())
    result.ignored_excluded_dirs.sort(key=lambda n: n.casefold())

    logger.info(
        "Scan complete: %d supported files, %d unsupported files, %d unknown folders, %d excluded dirs ignored",
        len(result.files),
        len(result.unsupported_files),
        len(result.unknown_folders),
        len(result.ignored_excluded_dirs),
    )
    return result


__all__ = ["ScannedFile", "ScanResult", "scan_dataset"]
