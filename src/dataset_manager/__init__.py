"""Dataset manager package for SandVision Module 0.

This package owns dataset-related configuration, scanning, metadata extraction,
validation, duplicate detection, deterministic splitting, manifests, aggregate
reporting, and the dataset-management CLI.
"""

from __future__ import annotations

from .config import (
    CategorySpec,
    DatasetConfig,
    DuplicateConfig,
    GridConfig,
    OutputConfig,
    SplitConfig,
    ValidationConfig,
    load_dataset_config,
)
from .duplicate import (
    DuplicateRecord,
    DuplicateResult,
    detect_duplicates,
    write_duplicate_report,
)
from .metadata import (
    ImageMetadata,
    extract_batch_metadata,
    extract_image_metadata,
    load_processing_status_map,
)
from .reporter import (
    CATEGORY_MANIFEST_COLUMNS,
    IMAGE_MANIFEST_COLUMNS,
    build_dataset_summary,
    format_terminal_report,
    generate_charts,
    generate_report,
    write_categories_manifest,
    write_dataset_summary,
    write_images_manifest,
    write_manifest_csv,
    write_manifests,
)
from .scanner import ScannedFile, ScanResult, scan_dataset
from .splitter import SplitResult, split_dataset, write_split_csvs
from .validator import ValidationReport, validate_dataset, write_validation_report

__all__ = [
    "CATEGORY_MANIFEST_COLUMNS",
    "CategorySpec",
    "DatasetConfig",
    "DuplicateConfig",
    "DuplicateRecord",
    "DuplicateResult",
    "GridConfig",
    "IMAGE_MANIFEST_COLUMNS",
    "ImageMetadata",
    "OutputConfig",
    "ScannedFile",
    "ScanResult",
    "SplitConfig",
    "SplitResult",
    "ValidationConfig",
    "ValidationReport",
    "build_dataset_summary",
    "detect_duplicates",
    "extract_batch_metadata",
    "extract_image_metadata",
    "format_terminal_report",
    "generate_charts",
    "generate_report",
    "load_dataset_config",
    "load_processing_status_map",
    "scan_dataset",
    "split_dataset",
    "validate_dataset",
    "write_categories_manifest",
    "write_dataset_summary",
    "write_duplicate_report",
    "write_images_manifest",
    "write_manifest_csv",
    "write_manifests",
    "write_split_csvs",
    "write_validation_report",
]
