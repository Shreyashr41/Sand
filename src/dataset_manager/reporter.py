"""Manifest and report generation for SandVision dataset management (Module 0).

This module writes deterministic, machine-readable manifests and reports
describing the dataset (one row per image plus one row per configured
category). It only reads metadata and writes derived artifacts; original images
are never moved, renamed, deleted, or modified.

Step 6 implemented the manifest helpers. Step 7 adds the aggregate dataset
summary JSON, matplotlib charts, and the human-readable terminal report. The
existing manifest helpers remain unchanged and are reused by the reporting code.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from .config import DatasetConfig
from .metadata import ImageMetadata

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from .duplicate import DuplicateResult
    from .scanner import ScanResult
    from .splitter import SplitResult
    from .validator import ValidationReport

logger = logging.getLogger(__name__)

# Sentinel used when resolution information is unavailable for an image.
UNKNOWN_RESOLUTION = "unknown"

_SPLIT_KEYS = ("train", "validation", "test", "excluded")

# Canonical column order for the per-image manifest. ``metadata.as_dict()`` may
# contain extra fields (absolute paths, warnings, ...), which are ignored.
IMAGE_MANIFEST_COLUMNS = [
    "image_id",
    "filename",
    "category_id",
    "category_name",
    "size_microns",
    "original_path",
    "width",
    "height",
    "channels",
    "file_size_bytes",
    "sha256",
    "capture_session_id",
    "camera_model",
    "capture_date",
    "validation_status",
    "processing_status",
    "split",
]

# Canonical column order for the per-category manifest.
CATEGORY_MANIFEST_COLUMNS = [
    "category_id",
    "category_name",
    "size_microns",
    "image_count",
    "valid_count",
    "invalid_count",
]


def _format_cell(value: Any) -> Any:
    """Return a CSV-safe cell value, rendering ``None`` as an empty string."""
    if value is None:
        return ""
    return value


def write_manifest_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    columns: Sequence[str],
) -> Path:
    """Write rows to ``path`` atomically using ``columns`` as the header order.

    ``None`` values are rendered as empty strings. The file is first written to
    a temporary sibling and then atomically replaced, so a crashed run never
    leaves a partially written manifest behind.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(columns),
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _format_cell(row.get(column)) for column in columns})

    # Atomic replace on the same filesystem.
    tmp_path.replace(path)
    return path


def write_images_manifest(
    metadata_list: Sequence[ImageMetadata],
    cfg: DatasetConfig,
) -> Path:
    """Write the deterministic per-image manifest to ``dataset/manifests/images.csv``.

    Rows are ordered by ``(category_id, original_path, image_id)`` so repeated
    runs produce byte-for-byte identical output. Null metadata values are written
    as empty strings.
    """
    items = sorted(
        metadata_list,
        key=lambda meta: (meta.category_id, meta.original_path, meta.image_id),
    )
    rows = [meta.as_dict() for meta in items]
    output_path = cfg.manifests_path / "images.csv"
    written = write_manifest_csv(output_path, rows, IMAGE_MANIFEST_COLUMNS)
    logger.info("Wrote image manifest: %s (%d rows)", written, len(rows))
    return written


def write_categories_manifest(
    metadata_list: Sequence[ImageMetadata],
    cfg: DatasetConfig,
) -> Path:
    """Write the per-category manifest to ``dataset/manifests/categories.csv``.

    All configured categories are emitted in ``category_id`` order, including
    categories with zero images, so downstream tooling can rely on a stable set
    of rows.
    """
    counts: dict[int, dict[str, int]] = {
        category.id: {"total": 0, "valid": 0} for category in cfg.categories
    }
    for meta in metadata_list:
        entry = counts.get(meta.category_id)
        if entry is None:
            # Unknown category mapping; represented in images.csv only.
            continue
        entry["total"] += 1
        if meta.validation_status == "valid":
            entry["valid"] += 1

    rows: list[dict[str, Any]] = []
    for category in sorted(cfg.categories, key=lambda spec: spec.id):
        entry = counts[category.id]
        total = entry["total"]
        valid = entry["valid"]
        rows.append(
            {
                "category_id": category.id,
                "category_name": category.name,
                "size_microns": category.size_microns,
                "image_count": total,
                "valid_count": valid,
                "invalid_count": total - valid,
            }
        )

    output_path = cfg.manifests_path / "categories.csv"
    written = write_manifest_csv(output_path, rows, CATEGORY_MANIFEST_COLUMNS)
    logger.info("Wrote category manifest: %s (%d rows)", written, len(rows))
    return written


def write_manifests(
    metadata_list: Sequence[ImageMetadata],
    cfg: DatasetConfig,
) -> dict[str, Path]:
    """Write all Module 0 manifests and return their paths keyed by name."""
    return {
        "images": write_images_manifest(metadata_list, cfg),
        "categories": write_categories_manifest(metadata_list, cfg),
    }


# ---------------------------------------------------------------------------
# Dataset summary (M0.8)
# ---------------------------------------------------------------------------


def _category_counts(
    metadata_list: Sequence[ImageMetadata],
    cfg: DatasetConfig,
) -> dict[int, dict[str, int]]:
    """Return ``category_id -> {total, valid, invalid}`` for all categories."""
    counts: dict[int, dict[str, int]] = {
        category.id: {"total": 0, "valid": 0, "invalid": 0}
        for category in cfg.categories
    }
    for meta in metadata_list:
        entry = counts.get(meta.category_id)
        if entry is None:
            continue
        entry["total"] += 1
        if meta.validation_status == "valid":
            entry["valid"] += 1
        else:
            entry["invalid"] += 1
    return counts


def _resolution_distribution(
    metadata_list: Sequence[ImageMetadata],
) -> dict[str, int]:
    """Count images per ``"<width>x<height>"`` bucket, using ``unknown`` for gaps."""
    distribution: dict[str, int] = {}
    for meta in metadata_list:
        if meta.width is not None and meta.height is not None:
            key = f"{int(meta.width)}x{int(meta.height)}"
        else:
            key = UNKNOWN_RESOLUTION
        distribution[key] = distribution.get(key, 0) + 1
    # Deterministic key order ("unknown" sorts after numeric keys).
    return dict(sorted(distribution.items()))


def _split_distribution(
    split_result: "SplitResult | None",
    cfg: DatasetConfig,
) -> dict[str, Any]:
    """Build the overall and per-category split distribution."""
    overall = {key: 0 for key in _SPLIT_KEYS}
    per_category: dict[str, dict[str, int]] = {
        category.name: {key: 0 for key in _SPLIT_KEYS}
        for category in sorted(cfg.categories, key=lambda spec: spec.id)
    }

    if split_result is not None:
        for key in _SPLIT_KEYS:
            overall[key] = int(split_result.split_counts.get(key, 0))
        for name, counts in split_result.category_split_counts.items():
            entry = per_category.setdefault(name, {key: 0 for key in _SPLIT_KEYS})
            for key in _SPLIT_KEYS:
                entry[key] = int(counts.get(key, 0))

    return {"overall": overall, "per_category": per_category}


def _duplicate_summary(duplicate_result: "DuplicateResult | None") -> dict[str, int]:
    """Build the duplicate-count block of the dataset summary."""
    if duplicate_result is None:
        return {
            "exact_pairs": 0,
            "near_pairs": 0,
            "total_pairs": 0,
            "exact_groups": 0,
            "flagged_images": 0,
        }

    exact_pairs = int(duplicate_result.exact_pair_count)
    near_pairs = int(duplicate_result.near_pair_count)
    return {
        "exact_pairs": exact_pairs,
        "near_pairs": near_pairs,
        "total_pairs": exact_pairs + near_pairs,
        "exact_groups": int(duplicate_result.exact_group_count),
        "flagged_images": len(duplicate_result.duplicate_map),
    }


def build_dataset_summary(
    scan_result: "ScanResult | None",
    metadata_list: Sequence[ImageMetadata],
    validation_report: "ValidationReport | None",
    duplicate_result: "DuplicateResult | None",
    split_result: "SplitResult | None",
    cfg: DatasetConfig,
) -> dict[str, Any]:
    """Build the aggregate Module 0 dataset summary (M0.8 schema).

    Args:
        scan_result: Result of the read-only dataset scan.
        metadata_list: Extracted metadata records for the scanned files.
        validation_report: Dataset validation report (may be ``None``).
        duplicate_result: Duplicate detection result (may be ``None``).
        split_result: Train/validation/test split result (may be ``None``).
        cfg: Dataset configuration.

    Returns:
        A JSON-serializable dictionary keyed by the M0.8 summary fields.
    """
    counts = _category_counts(metadata_list, cfg)

    images_per_category: list[dict[str, Any]] = []
    for category in sorted(cfg.categories, key=lambda spec: spec.id):
        entry = counts[category.id]
        images_per_category.append(
            {
                "category_id": category.id,
                "category_name": category.name,
                "size_microns": category.size_microns,
                "total": int(entry["total"]),
                "valid": int(entry["valid"]),
                "invalid": int(entry["invalid"]),
            }
        )

    if validation_report is not None:
        total_images = int(validation_report.total_images)
        total_valid = int(validation_report.valid_images)
        total_invalid = int(validation_report.invalid_images)
        dataset_status = str(validation_report.dataset_validation_status)
        validation_issue_counts = dict(validation_report.issue_counts)
        validation_warning_counts = dict(validation_report.warning_counts)
        missing_categories = list(validation_report.missing_categories)
        unknown_folders = list(validation_report.unknown_folders)
        ignored_excluded_dirs = list(validation_report.ignored_excluded_dirs)
    else:
        total_images = len(metadata_list)
        total_valid = sum(1 for meta in metadata_list if meta.validation_status == "valid")
        total_invalid = total_images - total_valid
        dataset_status = "unknown"
        validation_issue_counts = {}
        validation_warning_counts = {}
        missing_categories = []
        unknown_folders = []
        ignored_excluded_dirs = []

    # Folder-level context is always available from the scan, even when no
    # validation was requested.
    if scan_result is not None:
        if not missing_categories:
            missing_categories = list(scan_result.missing_categories)
        if not unknown_folders:
            unknown_folders = list(scan_result.unknown_folders)
        if not ignored_excluded_dirs:
            ignored_excluded_dirs = list(scan_result.ignored_excluded_dirs)

    if split_result is not None:
        limitation_note = split_result.limitation_note
    else:
        limitation_note = (
            "Dataset splitting has not been run, so no train/validation/test "
            "limitation assessment is available."
        )

    return {
        "project_name": cfg.project_name,
        "dataset_version": cfg.dataset_version,
        "raw_images_dir": str(
            scan_result.raw_images_dir if scan_result is not None else cfg.raw_images_path
        ),
        "grid": {
            "rows": int(cfg.grid.rows),
            "columns": int(cfg.grid.columns),
            "cell_width_inches": float(cfg.grid.cell_width_inches),
            "cell_height_inches": float(cfg.grid.cell_height_inches),
        },
        "total_images": total_images,
        "total_valid_images": total_valid,
        "total_invalid_images": total_invalid,
        "images_per_category": images_per_category,
        "image_resolution_distribution": _resolution_distribution(metadata_list),
        "duplicate_count": _duplicate_summary(duplicate_result),
        "missing_categories": missing_categories,
        "unknown_folders": unknown_folders,
        "ignored_excluded_dirs": ignored_excluded_dirs,
        "split_distribution": _split_distribution(split_result, cfg),
        "dataset_validation_status": dataset_status,
        "validation_issue_counts": validation_issue_counts,
        "validation_warning_counts": validation_warning_counts,
        "splitting_limitation_note": limitation_note,
    }


def write_dataset_summary(summary: dict[str, Any], cfg: DatasetConfig) -> Path:
    """Write ``dataset_summary.json`` atomically and return its path.

    The file is written with two-space indentation and UTF-8 encoding. A
    temporary sibling is written first so a crashed run never leaves a partial
    summary behind.
    """
    output_path = cfg.manifests_path / "dataset_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    tmp_path.replace(output_path)

    logger.info("Wrote dataset summary: %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _get_pyplot() -> Any:
    """Return ``matplotlib.pyplot`` configured with the non-GUI ``Agg`` backend.

    The backend is selected before ``pyplot`` is imported, so no display or GUI
    toolkit is required (important for headless CI and server environments).
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    return plt


def _save_figure(fig: Any, path: Path) -> Path:
    """Save a figure to ``path`` atomically as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        fig.savefig(tmp_path, format="png", dpi=150, bbox_inches="tight")
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)
    tmp_path.replace(path)
    return path


def generate_charts(
    metadata_list: Sequence[ImageMetadata],
    split_result: "SplitResult | None",
    cfg: DatasetConfig,
) -> dict[str, Path]:
    """Generate category and split distribution charts.

    Args:
        metadata_list: Extracted image metadata records.
        split_result: Split result, or ``None`` when splitting was not run.
        cfg: Dataset configuration (used for configured categories and paths).

    Returns:
        Mapping of chart name to the written PNG path. Charts are always
        produced, even for an empty dataset (all-zero bars).
    """
    plt = _get_pyplot()
    charts_dir = cfg.manifests_path / "charts"

    categories = sorted(cfg.categories, key=lambda spec: spec.id)
    labels = [category.name for category in categories]
    counts = _category_counts(metadata_list, cfg)
    valid_counts = [counts[category.id]["valid"] for category in categories]
    invalid_counts = [counts[category.id]["invalid"] for category in categories]

    # --- Category distribution: stacked valid vs invalid bars ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = list(range(len(labels)))
    ax.bar(positions, valid_counts, color="#2e7d32", label="Valid")
    ax.bar(positions, invalid_counts, bottom=valid_counts, color="#c62828", label="Invalid")
    ax.set_title("Images per Category (Valid vs Invalid)")
    ax.set_xlabel("Category")
    ax.set_ylabel("Image count")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels or ["(no categories)"], rotation=45, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    category_path = _save_figure(fig, charts_dir / "category_distribution.png")

    # --- Split distribution: stacked train/validation/test bars ---
    per_category = _split_distribution(split_result, cfg)["per_category"]
    train_counts = [per_category.get(name, {}).get("train", 0) for name in labels]
    val_counts = [per_category.get(name, {}).get("validation", 0) for name in labels]
    test_counts = [per_category.get(name, {}).get("test", 0) for name in labels]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = list(range(len(labels)))
    ax.bar(positions, train_counts, color="#1565c0", label="Train")
    ax.bar(
        positions,
        val_counts,
        bottom=train_counts,
        color="#ef6c00",
        label="Validation",
    )
    bottom_test = [train + val for train, val in zip(train_counts, val_counts)]
    ax.bar(positions, test_counts, bottom=bottom_test, color="#6a1b9a", label="Test")
    ax.set_title("Train / Validation / Test Split per Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Image count")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels or ["(no categories)"], rotation=45, ha="right")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    split_path = _save_figure(fig, charts_dir / "split_distribution.png")

    logger.info("Wrote charts: %s, %s", category_path, split_path)
    return {
        "category_distribution": category_path,
        "split_distribution": split_path,
    }


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------


def _wrap(text: str, *, width: int) -> list[str]:
    """Wrap ``text`` to ``width`` characters, returning at least one line."""
    import textwrap

    return textwrap.wrap(text, width=width) or [""]


def format_terminal_report(summary: dict[str, Any]) -> str:
    """Render a clean, human-readable terminal report for a dataset summary.

    The function never raises on missing/partial keys: it falls back to safe
    defaults so it can also be used to report an incomplete assessment.
    """
    def _value(key: str, default: Any = 0) -> Any:
        value = summary.get(key, default)
        return default if value is None else value

    project_name = str(_value("project_name", "SandVision"))
    dataset_version = str(_value("dataset_version", "unknown"))
    raw_images_dir = str(_value("raw_images_dir", ""))
    grid = summary.get("grid") or {}
    rows = int(grid.get("rows", 0) or 0)
    columns = int(grid.get("columns", 0) or 0)
    status = str(_value("dataset_validation_status", "unknown"))

    lines: list[str] = []
    rule = "=" * 78
    thin_rule = "-" * 78
    lines.append(rule)
    lines.append(f" SandVision Dataset Summary: {project_name} (v{dataset_version})")
    lines.append(rule)
    lines.append(f" Raw images : {raw_images_dir}")
    lines.append(f" Grid       : {rows} rows x {columns} columns")
    lines.append(f" Status     : {status}")
    lines.append(thin_rule)
    lines.append(
        f" {'Category':<14}{'ID':>4}{'Size (um)':>11}"
        f"{'Total':>8}{'Valid':>8}{'Invalid':>9}"
    )
    lines.append(thin_rule)

    categories = summary.get("images_per_category") or []
    for entry in categories:
        name = str(entry.get("category_name", entry.get("category_id", "")))
        lines.append(
            f" {name:<14}{int(entry.get('category_id', 0)):>4}"
            f"{int(entry.get('size_microns', 0)):>11}"
            f"{int(entry.get('total', 0)):>8}"
            f"{int(entry.get('valid', 0)):>8}"
            f"{int(entry.get('invalid', 0)):>9}"
        )
    if not categories:
        lines.append(" (no configured categories)")
    lines.append(thin_rule)
    lines.append(
        f" {'TOTAL':<14}{'':>4}{'':>11}"
        f"{int(_value('total_images')):>8}"
        f"{int(_value('total_valid_images')):>8}"
        f"{int(_value('total_invalid_images')):>9}"
    )

    split = summary.get("split_distribution") or {}
    overall = split.get("overall") or {}
    lines.append("")
    lines.append(" Split distribution")
    total_split = sum(int(overall.get(key, 0) or 0) for key in _SPLIT_KEYS)
    for key in _SPLIT_KEYS:
        count = int(overall.get(key, 0) or 0)
        share = (count / total_split * 100.0) if total_split else 0.0
        lines.append(f"   {key.capitalize():<12}: {count:>6}  ({share:5.1f}%)")

    duplicates = summary.get("duplicate_count") or {}
    lines.append("")
    lines.append(" Duplicate detection (review only; no files are changed)")
    lines.append(f"   Exact pairs   : {int(duplicates.get('exact_pairs', 0) or 0)}")
    lines.append(f"   Near pairs    : {int(duplicates.get('near_pairs', 0) or 0)}")
    lines.append(f"   Total pairs   : {int(duplicates.get('total_pairs', 0) or 0)}")
    lines.append(f"   Exact groups  : {int(duplicates.get('exact_groups', 0) or 0)}")
    lines.append(f"   Flagged images: {int(duplicates.get('flagged_images', 0) or 0)}")

    resolutions = summary.get("image_resolution_distribution") or {}
    lines.append("")
    lines.append(" Image resolution distribution")
    if resolutions:
        for resolution, count in resolutions.items():
            lines.append(f"   {resolution:<16}: {int(count):>6}")
    else:
        lines.append("   (no images)")

    missing = summary.get("missing_categories") or []
    unknown = summary.get("unknown_folders") or []
    ignored = summary.get("ignored_excluded_dirs") or []
    lines.append("")
    lines.append(f" Missing categories    : {', '.join(missing) if missing else 'none'}")
    lines.append(f" Unknown folders       : {', '.join(unknown) if unknown else 'none'}")
    lines.append(
        f" Ignored excluded dirs : {', '.join(ignored) if ignored else 'none'}"
    )

    issues = summary.get("validation_issue_counts") or {}
    warnings = summary.get("validation_warning_counts") or {}
    lines.append("")
    lines.append(" Validation issues")
    if issues:
        for name, count in issues.items():
            lines.append(f"   {name:<28}: {int(count):>6}")
    else:
        lines.append("   none")
    lines.append(" Validation warnings")
    if warnings:
        for name, count in warnings.items():
            lines.append(f"   {name:<28}: {int(count):>6}")
    else:
        lines.append("   none")

    note = str(summary.get("splitting_limitation_note", "") or "")
    lines.append("")
    lines.append(" Splitting limitation note")
    for chunk in _wrap(note or "none", width=74):
        lines.append(f"   {chunk}")
    lines.append(rule)
    return "\n".join(lines)


def generate_report(
    scan_result: "ScanResult | None",
    metadata_list: Sequence[ImageMetadata],
    validation_report: "ValidationReport | None",
    duplicate_result: "DuplicateResult | None",
    split_result: "SplitResult | None",
    cfg: DatasetConfig,
) -> dict[str, Any]:
    """Write all reporting artifacts and print the terminal report.

    This writes:

    * ``dataset/manifests/validation_report.json`` (when a report is provided)
    * ``dataset/manifests/dataset_summary.json``
    * ``dataset/manifests/charts/category_distribution.png``
    * ``dataset/manifests/charts/split_distribution.png``

    Returns:
        A dictionary with the ``summary``, the written artifact ``paths``, and
        the chart ``paths`` keyed by name.
    """
    from .validator import write_validation_report

    summary = build_dataset_summary(
        scan_result,
        metadata_list,
        validation_report,
        duplicate_result,
        split_result,
        cfg,
    )

    paths: dict[str, Path] = {}
    if validation_report is not None:
        paths["validation_report"] = write_validation_report(
            validation_report, cfg.manifests_path / "validation_report.json"
        )
    paths["dataset_summary"] = write_dataset_summary(summary, cfg)
    charts = generate_charts(metadata_list, split_result, cfg)
    paths.update(charts)

    terminal_report = format_terminal_report(summary)
    logger.info("Dataset report:\n%s", terminal_report)
    print(terminal_report)

    return {
        "summary": summary,
        "paths": paths,
        "charts": charts,
        "terminal_report": terminal_report,
    }


__all__ = [
    "CATEGORY_MANIFEST_COLUMNS",
    "IMAGE_MANIFEST_COLUMNS",
    "UNKNOWN_RESOLUTION",
    "build_dataset_summary",
    "format_terminal_report",
    "generate_charts",
    "generate_report",
    "write_categories_manifest",
    "write_dataset_summary",
    "write_images_manifest",
    "write_manifest_csv",
    "write_manifests",
]
