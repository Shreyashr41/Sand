"""Group-aware train/validation/test splitting for SandVision (Module 0).

Splitting is deterministic and leakage-aware:

* Only images whose ``validation_status`` is ``"valid"`` are eligible for the
  train/validation/test splits. Everything else is marked ``"excluded"``.
* Images that belong to the same explicit capture session, or that are exact /
  near duplicates of one another, are kept inside the same split group. Whole
  groups are then assigned to splits, so duplicate frames never straddle a
  boundary.

The splitter never moves, renames, deletes, or modifies source images. It only
annotates in-memory metadata and writes derived CSV files.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from .config import DatasetConfig
from .duplicate import DuplicateResult
from .metadata import ImageMetadata
from .reporter import IMAGE_MANIFEST_COLUMNS, write_manifest_csv

logger = logging.getLogger(__name__)

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"
EXCLUDED = "excluded"

_SPLIT_NAMES = (TRAIN, VALIDATION, TEST)


@dataclass
class SplitResult:
    """Result of a group-aware dataset split."""

    train_records: list[ImageMetadata] = field(default_factory=list)
    val_records: list[ImageMetadata] = field(default_factory=list)
    test_records: list[ImageMetadata] = field(default_factory=list)
    excluded_records: list[ImageMetadata] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    category_split_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    group_count: int = 0
    session_metadata_available: bool = False
    limitation_note: str = ""
    split_paths: dict[str, Path] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary (paths rendered as strings)."""
        return {
            "split_counts": dict(self.split_counts),
            "category_split_counts": {
                category: dict(counts)
                for category, counts in self.category_split_counts.items()
            },
            "group_count": self.group_count,
            "session_metadata_available": self.session_metadata_available,
            "limitation_note": self.limitation_note,
            "split_paths": {name: str(path) for name, path in self.split_paths.items()},
        }


class _UnionFind:
    """Minimal union-find (disjoint set) keyed by image id."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}

    def add(self, key: str) -> None:
        if key not in self._parent:
            self._parent[key] = key
            self._rank[key] = 0

    def find(self, key: str) -> str:
        self.add(key)
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        # Path compression keeps repeated lookups cheap.
        while self._parent[key] != root:
            self._parent[key], key = root, self._parent[key]
        return root

    def union(self, first: str, second: str) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        if self._rank[root_first] < self._rank[root_second]:
            root_first, root_second = root_second, root_first
        self._parent[root_second] = root_first
        if self._rank[root_first] == self._rank[root_second]:
            self._rank[root_first] += 1


def _duplicate_pairs_by_category(
    valid_records: Sequence[ImageMetadata],
    duplicate_result: Optional[DuplicateResult],
) -> dict[int, list[tuple[str, str]]]:
    """Return duplicate pairs that can be unioned (same category, both valid)."""
    if duplicate_result is None:
        return {}
    by_id = {meta.image_id: meta for meta in valid_records}
    pairs: dict[int, list[tuple[str, str]]] = {}
    for record in duplicate_result.records:
        first = by_id.get(record.image_id)
        second = by_id.get(record.compared_image_id)
        if first is None or second is None:
            continue
        if first.category_id != second.category_id:
            # Cross-category duplicates are not unified into one split group.
            continue
        pairs.setdefault(first.category_id, []).append(
            (first.image_id, second.image_id)
        )
    return pairs


def _build_groups(
    valid_records: Sequence[ImageMetadata],
    duplicate_result: Optional[DuplicateResult],
) -> tuple[dict[int, list[list[ImageMetadata]]], int]:
    """Group valid records per category to prevent split leakage."""
    pairs_by_category = _duplicate_pairs_by_category(valid_records, duplicate_result)
    records_by_category: dict[int, list[ImageMetadata]] = {}
    for meta in valid_records:
        records_by_category.setdefault(meta.category_id, []).append(meta)

    groups_by_category: dict[int, list[list[ImageMetadata]]] = {}
    total_groups = 0

    for category_id in sorted(records_by_category):
        category_records = sorted(
            records_by_category[category_id], key=lambda meta: meta.image_id
        )

        uf = _UnionFind()
        for meta in category_records:
            uf.add(meta.image_id)

        # Explicit capture sessions form hard groups.
        session_anchor: dict[str, str] = {}
        for meta in category_records:
            session_id = (meta.capture_session_id or "").strip()
            if not session_id:
                continue
            anchor = session_anchor.get(session_id)
            if anchor is None:
                session_anchor[session_id] = meta.image_id
            else:
                uf.union(anchor, meta.image_id)

        # Exact (SHA-256) and near (pHash) duplicate pairs form hard groups too.
        for first_id, second_id in pairs_by_category.get(category_id, []):
            uf.union(first_id, second_id)

        buckets: dict[str, list[ImageMetadata]] = {}
        for meta in category_records:
            buckets.setdefault(uf.find(meta.image_id), []).append(meta)

        groups = [
            sorted(bucket, key=lambda meta: meta.image_id)
            for bucket in buckets.values()
        ]
        groups.sort(key=lambda group: min(meta.image_id for meta in group))
        groups_by_category[category_id] = groups
        total_groups += len(groups)

    return groups_by_category, total_groups


def _assign_groups(
    groups: Sequence[Sequence[ImageMetadata]],
    cfg: DatasetConfig,
    category_id: int,
) -> list[tuple[str, list[ImageMetadata]]]:
    """Assign whole groups of one category to splits deterministically."""
    ordered_groups = sorted(
        (list(group) for group in groups),
        key=lambda group: min(meta.image_id for meta in group),
    )
    rng = random.Random(
        int(cfg.splitting.random_seed) * 1000 + int(category_id)
    )
    rng.shuffle(ordered_groups)
    # Stable size-descending sort: the largest groups are considered first so a
    # category's dominant duplicate cluster cannot be starved out of train.
    # Equal-size groups keep their shuffled order, preserving seed sensitivity.
    ordered_groups.sort(key=len, reverse=True)

    ratios = {
        TRAIN: float(cfg.splitting.train_ratio),
        VALIDATION: float(cfg.splitting.val_ratio),
        TEST: float(cfg.splitting.test_ratio),
    }
    non_zero_splits = [name for name in _SPLIT_NAMES if ratios[name] > 0]

    total_items = sum(len(group) for group in ordered_groups)
    targets = {name: total_items * ratios[name] for name in _SPLIT_NAMES}
    assigned = {name: 0 for name in _SPLIT_NAMES}

    queue = list(ordered_groups)
    assignments: list[tuple[str, list[ImageMetadata]]] = []

    # Guarantee representation in every requested split before greedy filling.
    # Seed the split with the highest target ratio (train for 0.70/0.15/0.15)
    # using the largest group, then give the smallest groups to the remaining
    # splits. This keeps a category's biggest duplicate cluster in train while
    # still ensuring validation/test are non-empty.
    if len(queue) >= 3 and non_zero_splits:
        primary_split = max(non_zero_splits, key=lambda split_name: ratios[split_name])
        largest_group = queue.pop(0)
        assignments.append((primary_split, largest_group))
        assigned[primary_split] += len(largest_group)

        for split_name in non_zero_splits:
            if split_name == primary_split:
                continue
            if not queue:
                break
            group = queue.pop()
            assignments.append((split_name, group))
            assigned[split_name] += len(group)

    # Greedily place remaining groups where they reduce the largest deficit.
    for group in queue:
        best_split = non_zero_splits[0] if non_zero_splits else TRAIN
        best_deficit = targets[best_split] - assigned[best_split]
        for split_name in non_zero_splits[1:]:
            deficit = targets[split_name] - assigned[split_name]
            if deficit > best_deficit:
                best_split = split_name
                best_deficit = deficit
        assignments.append((best_split, group))
        assigned[best_split] += len(group)

    return assignments


def split_dataset(
    metadata_list: Sequence[ImageMetadata],
    cfg: DatasetConfig,
    duplicate_result: Optional[DuplicateResult] = None,
) -> SplitResult:
    """Split valid images into train/validation/test without group leakage.

    Args:
        metadata_list: Image metadata records (mutated in place only for the
            ``split`` field).
        cfg: Dataset configuration.
        duplicate_result: Optional duplicate detection result. Exact and near
            duplicate pairs are kept together within a category.

    Returns:
        A :class:`SplitResult` with per-split records, counts, and the explicit
        session-metadata limitation note.
    """
    result = SplitResult()

    valid_records: list[ImageMetadata] = []
    for meta in metadata_list:
        if meta.validation_status == "valid":
            valid_records.append(meta)
        else:
            meta.split = EXCLUDED
            result.excluded_records.append(meta)

    result.session_metadata_available = any(
        (meta.capture_session_id or "").strip() for meta in valid_records
    )
    seed = int(cfg.splitting.random_seed)

    groups_by_category, group_count = _build_groups(valid_records, duplicate_result)
    result.group_count = group_count

    result.category_split_counts = {
        category.name: {name: 0 for name in (TRAIN, VALIDATION, TEST, EXCLUDED)}
        for category in sorted(cfg.categories, key=lambda spec: spec.id)
    }
    for meta in result.excluded_records:
        counts = result.category_split_counts.setdefault(
            meta.category_name,
            {name: 0 for name in (TRAIN, VALIDATION, TEST, EXCLUDED)},
        )
        counts[EXCLUDED] += 1

    records_by_split: dict[str, list[ImageMetadata]] = {
        TRAIN: [],
        VALIDATION: [],
        TEST: [],
    }
    for category_id in sorted(groups_by_category):
        for split_name, group in _assign_groups(
            groups_by_category[category_id], cfg, category_id
        ):
            for meta in group:
                meta.split = split_name
                records_by_split[split_name].append(meta)

    def _sort_key(meta: ImageMetadata) -> tuple[int, str, str]:
        return (meta.category_id, meta.original_path, meta.image_id)

    result.train_records = sorted(records_by_split[TRAIN], key=_sort_key)
    result.val_records = sorted(records_by_split[VALIDATION], key=_sort_key)
    result.test_records = sorted(records_by_split[TEST], key=_sort_key)
    result.excluded_records = sorted(result.excluded_records, key=_sort_key)

    for split_name in (TRAIN, VALIDATION, TEST):
        for meta in records_by_split[split_name]:
            counts = result.category_split_counts.setdefault(
                meta.category_name,
                {name: 0 for name in (TRAIN, VALIDATION, TEST, EXCLUDED)},
            )
            counts[split_name] += 1

    result.split_counts = {
        TRAIN: len(result.train_records),
        VALIDATION: len(result.val_records),
        TEST: len(result.test_records),
        EXCLUDED: len(result.excluded_records),
    }

    if result.session_metadata_available:
        result.limitation_note = (
            "Grouping used capture_session_id values plus exact/near-duplicate "
            f"clusters with deterministic seed {seed}; images sharing a capture "
            "session or duplicate cluster stay within a single split."
        )
    else:
        result.limitation_note = (
            "capture_session_id metadata is unavailable (null) for all valid "
            "images, so grouping only clusters exact/near-duplicates with "
            f"deterministic seed {seed}. This does NOT guarantee independent "
            "physical-sample/session separation across train/validation/test "
            "splits."
        )
        logger.warning(result.limitation_note)

    logger.info(
        "Split complete: train=%d, validation=%d, test=%d, excluded=%d, groups=%d, "
        "session_metadata_available=%s",
        result.split_counts[TRAIN],
        result.split_counts[VALIDATION],
        result.split_counts[TEST],
        result.split_counts[EXCLUDED],
        result.group_count,
        result.session_metadata_available,
    )
    return result


def write_split_csvs(
    split_result: SplitResult,
    cfg: DatasetConfig,
) -> dict[str, Path]:
    """Write train/validation/test CSVs and return their paths.

    Files are written atomically under ``cfg.splits_path``. Original images are
    never moved, renamed, or modified.
    """
    records_by_split = {
        TRAIN: split_result.train_records,
        VALIDATION: split_result.val_records,
        TEST: split_result.test_records,
    }

    paths: dict[str, Path] = {}
    for split_name, records in records_by_split.items():
        ordered = sorted(
            records,
            key=lambda meta: (meta.category_id, meta.original_path, meta.image_id),
        )
        rows = [meta.as_dict() for meta in ordered]
        path = cfg.splits_path / f"{split_name}.csv"
        write_manifest_csv(path, rows, IMAGE_MANIFEST_COLUMNS)
        paths[split_name] = path
        logger.info("Wrote %s split: %s (%d rows)", split_name, path, len(rows))

    split_result.split_paths = paths
    return paths


__all__ = [
    "EXCLUDED",
    "SplitResult",
    "TEST",
    "TRAIN",
    "VALIDATION",
    "split_dataset",
    "write_split_csvs",
]
