"""Duplicate detection for SandVision dataset management (Module 0).

This module detects exact (SHA-256) and near-duplicate (pHash) images and
produces a review report. It never deletes, renames, moves, or modifies source
images.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import imagehash
from PIL import Image, ImageOps

from .config import DatasetConfig
from .metadata import ImageMetadata

logger = logging.getLogger(__name__)

REPORT_COLUMNS = [
    "image_id",
    "original_filename",
    "compared_filename",
    "hash_similarity",
    "duplicate_type",
    "review_status",
    "compared_image_id",
    "original_category",
    "compared_category",
    "hamming_distance",
    "original_path",
    "compared_path",
]


@dataclass
class DuplicateRecord:
    """One duplicate/near-duplicate pair flagged for review."""

    image_id: str
    original_filename: str
    compared_filename: str
    hash_similarity: float
    duplicate_type: str  # "exact_sha256" | "near_phash"
    review_status: str  # "review_exact_duplicate" | "review_near_duplicate"
    compared_image_id: str
    original_category: str
    compared_category: str
    hamming_distance: int
    original_path: str
    compared_path: str

    def as_dict(self) -> dict[str, object]:
        """Return a CSV/JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class DuplicateResult:
    """Result of duplicate detection over a metadata list."""

    records: list[DuplicateRecord] = field(default_factory=list)
    exact_pair_count: int = 0
    near_pair_count: int = 0
    exact_group_count: int = 0
    # Maps each flagged image_id to peer image IDs / flags for review.
    duplicate_map: dict[str, list[str]] = field(default_factory=dict)
    # Maps image_id -> hex pHash string for images that were hashed.
    phash_map: dict[str, str] = field(default_factory=dict)
    report_path: Optional[Path] = None


def _add_duplicate_ref(duplicate_map: dict[str, list[str]], image_id: str, peer_id: str) -> None:
    refs = duplicate_map.setdefault(image_id, [])
    if peer_id not in refs:
        refs.append(peer_id)


def _compute_phash(meta: ImageMetadata, *, hash_size: int) -> imagehash.ImageHash | None:
    """Compute perceptual hash for a decodable image.

    Returns None when the image cannot be opened/hashed. Source files are only
    read, never modified.
    """
    if not meta.decode_ok:
        return None
    path = Path(meta.absolute_path)
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            # convert("RGB") normalizes mode for stable hashing.
            img = img.convert("RGB")
            return imagehash.phash(img, hash_size=hash_size)
    except Exception as exc:  # pragma: no cover - defensive; covered by behavior
        logger.warning("Could not compute pHash for %s (%s): %s", meta.image_id, path, exc)
        return None


def detect_duplicates(metadata_list: Sequence[ImageMetadata], cfg: DatasetConfig) -> DuplicateResult:
    """Detect exact and near-duplicate images.

    Detection is read-only and deterministic. Original/duplicate source files are
    never deleted, moved, renamed, or modified.
    """
    # Deterministic ordering.
    items = sorted(metadata_list, key=lambda m: m.image_id)
    result = DuplicateResult()

    # --- Exact duplicates by SHA-256 ---
    sha_groups: dict[str, list[ImageMetadata]] = {}
    for meta in items:
        sha = (meta.sha256 or "").strip()
        if not sha:
            continue
        sha_groups.setdefault(sha, []).append(meta)

    exact_pairs: set[tuple[str, str]] = set()
    for sha, group in sorted(sha_groups.items(), key=lambda kv: (len(kv[1]) * -1, kv[0])):
        if len(group) < 2:
            continue
        # Group is already in deterministic image_id order because items were sorted.
        group_sorted = sorted(group, key=lambda m: m.image_id)
        result.exact_group_count += 1
        for i in range(len(group_sorted)):
            for j in range(i + 1, len(group_sorted)):
                a = group_sorted[i]
                b = group_sorted[j]
                pair = (a.image_id, b.image_id)
                exact_pairs.add(pair)
                rec = DuplicateRecord(
                    image_id=a.image_id,
                    original_filename=a.filename,
                    compared_filename=b.filename,
                    hash_similarity=1.0,
                    duplicate_type="exact_sha256",
                    review_status="review_exact_duplicate",
                    compared_image_id=b.image_id,
                    original_category=a.category_name,
                    compared_category=b.category_name,
                    hamming_distance=0,
                    original_path=a.original_path,
                    compared_path=b.original_path,
                )
                result.records.append(rec)
                result.exact_pair_count += 1
                _add_duplicate_ref(result.duplicate_map, a.image_id, b.image_id)
                _add_duplicate_ref(result.duplicate_map, b.image_id, a.image_id)

    # --- Near-duplicates by perceptual hash (pHash) ---
    phash_size = int(cfg.duplicates.phash_size)
    max_dist = int(cfg.duplicates.max_hamming_distance)
    # max possible hamming distance for pHash is hash_size * hash_size bits.
    denom = float(phash_size * phash_size) if phash_size > 0 else 64.0

    phashes: dict[str, imagehash.ImageHash] = {}
    for meta in items:
        ph = _compute_phash(meta, hash_size=phash_size)
        if ph is None:
            continue
        phashes[meta.image_id] = ph
        # store hex string for traceability/debuggability
        try:
            result.phash_map[meta.image_id] = str(ph)
        except Exception:
            result.phash_map[meta.image_id] = ""

    # Compare distinct pairs (i < j) among images with valid phash.
    hash_items = [(meta, phashes[meta.image_id]) for meta in items if meta.image_id in phashes]
    for i in range(len(hash_items)):
        meta_a, hash_a = hash_items[i]
        for j in range(i + 1, len(hash_items)):
            meta_b, hash_b = hash_items[j]
            pair = (meta_a.image_id, meta_b.image_id)
            if pair in exact_pairs:
                # Exact SHA-256 duplicates are already reported; do not double-report.
                continue
            try:
                hamming = int(hash_a - hash_b)
            except Exception as exc:
                logger.warning(
                    "Could not compare pHash for %s vs %s: %s",
                    meta_a.image_id,
                    meta_b.image_id,
                    exc,
                )
                continue
            if hamming > max_dist:
                continue
            similarity = round(max(0.0, 1.0 - (hamming / denom)), 4)
            rec = DuplicateRecord(
                image_id=meta_a.image_id,
                original_filename=meta_a.filename,
                compared_filename=meta_b.filename,
                hash_similarity=similarity,
                duplicate_type="near_phash",
                review_status="review_near_duplicate",
                compared_image_id=meta_b.image_id,
                original_category=meta_a.category_name,
                compared_category=meta_b.category_name,
                hamming_distance=hamming,
                original_path=meta_a.original_path,
                compared_path=meta_b.original_path,
            )
            result.records.append(rec)
            result.near_pair_count += 1
            _add_duplicate_ref(result.duplicate_map, meta_a.image_id, meta_b.image_id)
            _add_duplicate_ref(result.duplicate_map, meta_b.image_id, meta_a.image_id)

    logger.info(
        "Duplicate detection complete: exact_pairs=%d, near_pairs=%d, exact_groups=%d, flagged_images=%d",
        result.exact_pair_count,
        result.near_pair_count,
        result.exact_group_count,
        len(result.duplicate_map),
    )
    return result


def write_duplicate_report(
    result: DuplicateResult,
    output_path: Path | None = None,
    cfg: DatasetConfig | None = None,
) -> Path:
    """Write duplicate report CSV atomically.

    Always writes the header row, even when there are zero duplicates.
    """
    if output_path is None:
        if cfg is None:
            raise ValueError("Either output_path or cfg must be provided")
        output_path = cfg.duplicates_path / "duplicate_report.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Deterministic row ordering for stable reports.
    rows = sorted(
        (r.as_dict() for r in result.records),
        key=lambda r: (
            str(r.get("duplicate_type", "")),
            str(r.get("image_id", "")),
            str(r.get("compared_image_id", "")),
            str(r.get("original_path", "")),
            str(r.get("compared_path", "")),
        ),
    )

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in REPORT_COLUMNS})

    # Atomic replace on same filesystem.
    tmp_path.replace(output_path)
    result.report_path = output_path
    logger.info("Wrote duplicate report: %s (%d rows)", output_path, len(rows))
    return output_path


__all__ = [
    "DuplicateRecord",
    "DuplicateResult",
    "detect_duplicates",
    "write_duplicate_report",
    "REPORT_COLUMNS",
]
