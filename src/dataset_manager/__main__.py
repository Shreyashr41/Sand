"""Command-line interface for SandVision dataset management (Module 0).

Usage::

    py -m src.dataset_manager scan
    py -m src.dataset_manager validate
    py -m src.dataset_manager duplicates
    py -m src.dataset_manager manifest
    py -m src.dataset_manager split
    py -m src.dataset_manager report
    py -m src.dataset_manager all

Every command is read-only with respect to ``Raw Images/``: source images are
never moved, renamed, deleted, or modified. Only derived CSV/JSON/PNG artifacts
under the configured output directories are written.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import DatasetConfig, load_dataset_config
from .duplicate import DuplicateResult, detect_duplicates, write_duplicate_report
from .metadata import ImageMetadata, extract_batch_metadata
from .reporter import generate_report, write_manifests
from .scanner import ScanResult, scan_dataset
from .splitter import SplitResult, split_dataset, write_split_csvs
from .validator import ValidationReport, validate_dataset, write_validation_report

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "config/dataset.yaml"

COMMANDS = ("scan", "validate", "duplicates", "manifest", "split", "report", "all")


# ---------------------------------------------------------------------------
# Logging and small formatting helpers
# ---------------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    """Configure root logging for CLI use (idempotent across repeated calls)."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger().setLevel(level)


def _print_header(title: str) -> None:
    """Print a simple command header."""
    print(f"\n=== {title} ===")


def _print_scan_summary(scan: ScanResult, cfg: DatasetConfig) -> None:
    """Print a compact scan summary."""
    _print_header("Dataset scan")
    print(f"Raw images directory: {scan.raw_images_dir}")
    print(f"Supported files     : {len(scan.files)}")
    print(f"Unsupported files   : {len(scan.unsupported_files)}")
    print(f"Stray root files    : {len(scan.root_files)}")
    print("Per-category counts:")
    for category in sorted(cfg.categories, key=lambda spec: spec.id):
        count = scan.category_counts.get(category.name, 0)
        print(f"  {category.name:<10} (id={category.id}): {count}")
    print(f"Missing categories  : {', '.join(scan.missing_categories) or 'none'}")
    print(f"Unknown folders     : {', '.join(scan.unknown_folders) or 'none'}")
    print(f"Ignored excluded    : {', '.join(scan.ignored_excluded_dirs) or 'none'}")


def _print_validation_summary(report: ValidationReport) -> None:
    """Print a compact validation summary."""
    _print_header("Dataset validation")
    print(f"Total images        : {report.total_images}")
    print(f"Valid images        : {report.valid_images}")
    print(f"Invalid images      : {report.invalid_images}")
    print(f"Dataset status      : {report.dataset_validation_status}")
    print(f"Missing categories  : {', '.join(report.missing_categories) or 'none'}")
    print(f"Unknown folders     : {', '.join(report.unknown_folders) or 'none'}")
    if report.issue_counts:
        print("Issue counts:")
        for name, count in report.issue_counts.items():
            print(f"  {name:<28}: {count}")


def _print_duplicate_summary(result: DuplicateResult) -> None:
    """Print a compact duplicate-detection summary."""
    _print_header("Duplicate detection")
    print(f"Exact pairs    : {result.exact_pair_count}")
    print(f"Near pairs     : {result.near_pair_count}")
    print(f"Exact groups   : {result.exact_group_count}")
    print(f"Flagged images : {len(result.duplicate_map)}")
    print("No source files are deleted or modified; duplicates are for review only.")


def _print_split_summary(result: SplitResult) -> None:
    """Print a compact split summary."""
    _print_header("Dataset split")
    for name in ("train", "validation", "test", "excluded"):
        print(f"{name.capitalize():<12}: {result.split_counts.get(name, 0)}")
    print(f"Groups         : {result.group_count}")
    print(f"Limitation     : {result.limitation_note}")


# ---------------------------------------------------------------------------
# Shared pipeline stages
# ---------------------------------------------------------------------------


def _scan(cfg: DatasetConfig) -> ScanResult:
    """Scan the dataset and log a summary."""
    scan = scan_dataset(cfg)
    _print_scan_summary(scan, cfg)
    return scan


def _metadata(scan: ScanResult, cfg: DatasetConfig) -> list[ImageMetadata]:
    """Extract metadata for all scanned files."""
    metadata = extract_batch_metadata(scan, cfg)
    logger.info("Extracted metadata for %d records", len(metadata))
    return metadata


def _validate(
    scan: ScanResult,
    metadata: list[ImageMetadata],
    cfg: DatasetConfig,
    duplicate_map: dict[str, list[str]] | None = None,
) -> ValidationReport:
    """Validate metadata and print a summary."""
    report = validate_dataset(scan, metadata, cfg, duplicate_map=duplicate_map)
    _print_validation_summary(report)
    return report


def _duplicates(metadata: list[ImageMetadata], cfg: DatasetConfig) -> DuplicateResult:
    """Detect exact/near duplicates and print a summary."""
    result = detect_duplicates(metadata, cfg)
    _print_duplicate_summary(result)
    return result


def _write_validation(cfg: DatasetConfig, report: ValidationReport) -> Path:
    """Write the validation report JSON and log its path."""
    path = write_validation_report(report, cfg.manifests_path / "validation_report.json")
    logger.info("Wrote validation report: %s", path)
    return path


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def _run_scan(cfg: DatasetConfig) -> int:
    """Run the ``scan`` command."""
    _scan(cfg)
    return 0


def _run_validate(cfg: DatasetConfig) -> int:
    """Run the ``validate`` command: scan -> metadata -> validate."""
    scan = _scan(cfg)
    metadata = _metadata(scan, cfg)
    report = _validate(scan, metadata, cfg)
    _write_validation(cfg, report)
    return 0


def _run_duplicates(cfg: DatasetConfig) -> int:
    """Run the ``duplicates`` command: scan -> metadata -> detect duplicates."""
    scan = _scan(cfg)
    metadata = _metadata(scan, cfg)
    result = _duplicates(metadata, cfg)
    path = write_duplicate_report(result, cfg=cfg)
    logger.info("Wrote duplicate report: %s", path)
    print(f"Duplicate report: {path}")
    return 0


def _run_manifest(cfg: DatasetConfig) -> int:
    """Run the ``manifest`` command: scan -> metadata -> validate -> manifests."""
    scan = _scan(cfg)
    metadata = _metadata(scan, cfg)
    report = _validate(scan, metadata, cfg)
    _write_validation(cfg, report)
    paths = write_manifests(metadata, cfg)
    print(f"Images manifest     : {paths['images']}")
    print(f"Categories manifest : {paths['categories']}")
    return 0


def _run_split(cfg: DatasetConfig) -> int:
    """Run the ``split`` command: scan -> metadata -> validate -> duplicates -> split."""
    scan = _scan(cfg)
    metadata = _metadata(scan, cfg)
    _validate(scan, metadata, cfg)
    duplicates = _duplicates(metadata, cfg)
    split = split_dataset(metadata, cfg, duplicate_result=duplicates)
    _print_split_summary(split)
    paths = write_split_csvs(split, cfg)
    manifests = write_manifests(metadata, cfg)
    for name, path in paths.items():
        print(f"{name.capitalize():<12}: {path}")
    print(f"Images manifest     : {manifests['images']}")
    print(f"Categories manifest : {manifests['categories']}")
    return 0


def _run_report(cfg: DatasetConfig) -> int:
    """Run the ``report`` command: full assessment plus reporting artifacts."""
    scan = _scan(cfg)
    metadata = _metadata(scan, cfg)
    duplicates = _duplicates(metadata, cfg)
    report = _validate(scan, metadata, cfg, duplicate_map=duplicates.duplicate_map)
    split = split_dataset(metadata, cfg, duplicate_result=duplicates)
    _print_split_summary(split)
    generate_report(scan, metadata, report, duplicates, split, cfg)
    return 0


def _run_all(cfg: DatasetConfig) -> int:
    """Run the full Module 0 pipeline end to end.

    Order: scan -> metadata -> duplicates -> validate(duplicate_map) -> split ->
    duplicate report -> split CSVs -> manifests -> report.
    """
    scan = _scan(cfg)
    metadata = _metadata(scan, cfg)
    duplicates = _duplicates(metadata, cfg)
    report = _validate(scan, metadata, cfg, duplicate_map=duplicates.duplicate_map)
    split = split_dataset(metadata, cfg, duplicate_result=duplicates)
    _print_split_summary(split)

    duplicate_path = write_duplicate_report(duplicates, cfg=cfg)
    split_paths = write_split_csvs(split, cfg)
    manifests = write_manifests(metadata, cfg)
    result = generate_report(scan, metadata, report, duplicates, split, cfg)

    print("\nArtifacts written:")
    print(f"  Duplicate report : {duplicate_path}")
    for name, path in split_paths.items():
        print(f"  {name.capitalize() + ' split':<17}: {path}")
    print(f"  Images manifest  : {manifests['images']}")
    print(f"  Categories       : {manifests['categories']}")
    for name, path in result["paths"].items():
        print(f"  {name:<17}: {path}")
    return 0


_HANDLERS: dict[str, Any] = {
    "scan": _run_scan,
    "validate": _run_validate,
    "duplicates": _run_duplicates,
    "manifest": _run_manifest,
    "split": _run_split,
    "report": _run_report,
    "all": _run_all,
}


# ---------------------------------------------------------------------------
# argparse entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="py -m src.dataset_manager",
        description=(
            "SandVision Module 0 dataset management: scan, validate, detect "
            "duplicates, build manifests, split, and report. Source images under "
            "'Raw Images/' are never modified."
        ),
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"Path to the dataset YAML config (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose (debug) logging.",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="Pipeline command to run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the dataset-management CLI.

    Args:
        argv: Argument list without the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(bool(args.verbose))

    config_path = Path(args.config)
    logger.debug("Loading dataset config: %s", config_path)
    cfg = load_dataset_config(config_path)

    handler = _HANDLERS[args.command]
    return int(handler(cfg))


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main(sys.argv[1:]))
