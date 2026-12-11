"""Configuration loading for SandVision dataset management (Module 0).

This module reads ``config/dataset.yaml`` into typed dataclasses. It is
intentionally separate from :mod:`src.config` (Phase 1 pipeline settings) so
existing preprocessing code remains stable while dataset-management features
grow.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


def _coerce_str_list(value: Any, *, field_name: str) -> list[str]:
    """Coerce a YAML value to a list of strings."""

    if value is None:
        return []
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, Iterable):
        items = list(value)
    else:
        raise TypeError(f"'{field_name}' must be a list of strings, got {type(value)!r}")
    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"'{field_name}' items must be strings, got {type(item)!r}")
        result.append(item)
    return result


def _normalize_extensions(values: Iterable[str]) -> list[str]:
    """Normalize extensions to lowercase values with a leading dot."""

    normalized: list[str] = []
    for raw in values:
        ext = raw.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        normalized.append(ext)
    return normalized


def _resolve_base_dir(config_path: Path, base_dir: str | Path | None) -> Path:
    """Resolve the base directory used for relative dataset paths."""

    if base_dir is not None:
        return Path(base_dir).resolve()
    resolved = config_path.resolve()
    if resolved.parent.name == "config":
        return resolved.parent.parent
    return resolved.parent


def _expect_mapping(value: Any, *, field_name: str) -> Mapping[str, Any]:
    """Ensure a YAML node is a mapping."""

    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"'{field_name}' must be a mapping, got {type(value)!r}")
    return value


@dataclass(frozen=True)
class CategorySpec:
    """Specification for one sand-size class."""

    id: int
    name: str
    size_microns: int

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "CategorySpec":
        """Build a category from a YAML mapping."""

        required = {"id", "name", "size_microns"}
        missing = required - set(data)
        if missing:
            raise ValueError(f"Category is missing required keys: {sorted(missing)}")
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            size_microns=int(data["size_microns"]),
        )


@dataclass(frozen=True)
class GridConfig:
    """Physical/reference grid layout used during capture."""

    rows: int = 9
    columns: int = 7
    cell_width_inches: float = 1.0
    cell_height_inches: float = 1.0


@dataclass(frozen=True)
class OutputConfig:
    """Output locations for manifests, splits, and derived artifacts."""

    processed_dir: str = "dataset/processed"
    review_dir: str = "dataset/review"
    manifests_dir: str = "dataset/manifests"
    splits_dir: str = "dataset/splits"
    duplicates_dir: str = "dataset/duplicates"
    preprocessing_report: str = "outputs/reports/results.csv"


@dataclass(frozen=True)
class ValidationConfig:
    """Dataset-level validation constraints for Module 0."""

    min_width: int = 256
    min_height: int = 256
    max_width: int = 12000
    max_height: int = 12000
    min_aspect_ratio: float = 0.4
    max_aspect_ratio: float = 2.5
    allowed_channels: list[int] = field(default_factory=lambda: [1, 3, 4])
    min_file_size_bytes: int = 10240


@dataclass(frozen=True)
class DuplicateConfig:
    """Configuration for perceptual-hash duplicate detection."""

    phash_size: int = 16
    max_hamming_distance: int = 8


@dataclass(frozen=True)
class SplitConfig:
    """Train/validation/test split ratios."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    def validate(self) -> None:
        """Validate ratio bounds and sum."""

        for name in ("train_ratio", "val_ratio", "test_ratio"):
            value = float(getattr(self, name))
            if value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "Split ratios must sum to 1.0 "
                f"(got train={self.train_ratio}, val={self.val_ratio}, "
                f"test={self.test_ratio}, sum={total})"
            )


@dataclass(frozen=True)
class DatasetConfig:
    """Typed view of ``config/dataset.yaml``."""

    project_name: str
    dataset_version: str
    raw_images_dir: str
    excluded_dirs: list[str]
    categories: list[CategorySpec]
    supported_extensions: list[str]
    grid: GridConfig
    outputs: OutputConfig
    validation: ValidationConfig
    duplicates: DuplicateConfig
    splitting: SplitConfig
    base_dir: Path = field(compare=False, repr=False)
    config_path: Path = field(compare=False, repr=False)

    def _resolve(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.base_dir / path

    def path_for(self, attribute: str) -> Path:
        """Resolve a top-level directory attribute against ``base_dir``."""

        return self._resolve(getattr(self, attribute))

    @property
    def raw_images_path(self) -> Path:
        """Absolute path to raw class folders."""

        return self.path_for("raw_images_dir")

    @property
    def processed_path(self) -> Path:
        """Absolute path for processed dataset artifacts."""

        return self._resolve(self.outputs.processed_dir)

    @property
    def review_path(self) -> Path:
        """Absolute path for manual-review artifacts."""

        return self._resolve(self.outputs.review_dir)

    @property
    def manifests_path(self) -> Path:
        """Absolute path for manifest CSV outputs."""

        return self._resolve(self.outputs.manifests_dir)

    @property
    def splits_path(self) -> Path:
        """Absolute path for split CSV outputs."""

        return self._resolve(self.outputs.splits_dir)

    @property
    def duplicates_path(self) -> Path:
        """Absolute path for duplicate reports."""

        return self._resolve(self.outputs.duplicates_dir)

    @property
    def preprocessing_report_path(self) -> Path:
        """Absolute path to the Phase 1 preprocessing report CSV."""

        return self._resolve(self.outputs.preprocessing_report)

    @property
    def excluded_dir_names(self) -> set[str]:
        """Casefolded excluded directory names for safe comparisons."""

        return {name.casefold() for name in self.excluded_dirs}

    @property
    def category_by_id(self) -> dict[int, CategorySpec]:
        """Category specs keyed by numeric id."""

        return {category.id: category for category in self.categories}

    @property
    def category_by_name(self) -> dict[str, CategorySpec]:
        """Category specs keyed by class name."""

        return {category.name: category for category in self.categories}

    def validate(self) -> None:
        """Validate semantic constraints for the dataset config."""

        if not self.project_name.strip():
            raise ValueError("project_name must not be empty")
        if not self.dataset_version.strip():
            raise ValueError("dataset_version must not be empty")

        ids = [category.id for category in self.categories]
        names = [category.name for category in self.categories]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Category IDs must be unique, got {ids}")
        if len(names) != len(set(names)):
            raise ValueError(f"Category names must be unique, got {names}")

        excluded = self.excluded_dir_names
        overlaps = [name for name in names if name.casefold() in excluded]
        if overlaps:
            raise ValueError(
                "Excluded directories must not overlap category names: "
                f"{sorted(overlaps)}"
            )

        if not self.supported_extensions:
            raise ValueError("supported_extensions must not be empty")
        bad_exts = [ext for ext in self.supported_extensions if not ext.startswith(".")]
        if bad_exts:
            raise ValueError(f"Extensions must start with '.': {bad_exts}")

        if self.grid.rows <= 0 or self.grid.columns <= 0:
            raise ValueError("Grid rows and columns must be positive")
        if self.validation.min_width <= 0 or self.validation.min_height <= 0:
            raise ValueError("Validation min dimensions must be positive")
        if self.validation.max_width < self.validation.min_width:
            raise ValueError("max_width must be >= min_width")
        if self.validation.max_height < self.validation.min_height:
            raise ValueError("max_height must be >= min_height")
        if self.validation.min_aspect_ratio <= 0 or self.validation.max_aspect_ratio <= 0:
            raise ValueError("Aspect ratio bounds must be positive")
        if self.validation.max_aspect_ratio < self.validation.min_aspect_ratio:
            raise ValueError("max_aspect_ratio must be >= min_aspect_ratio")
        if not self.validation.allowed_channels:
            raise ValueError("allowed_channels must not be empty")
        if self.duplicates.phash_size <= 0:
            raise ValueError("phash_size must be positive")
        if self.duplicates.max_hamming_distance < 0:
            raise ValueError("max_hamming_distance must be non-negative")
        self.splitting.validate()


def _build_dataclass(cls: type[Any], data: Mapping[str, Any]) -> Any:
    """Instantiate a dataclass from a mapping, ignoring unknown keys."""

    valid = {field_info.name for field_info in fields(cls)}
    kwargs = {key: value for key, value in data.items() if key in valid}
    return cls(**kwargs)


def load_dataset_config(
    config_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> DatasetConfig:
    """Load and validate ``DatasetConfig`` from YAML.

    Args:
        config_path: Path to the dataset YAML file. Defaults to
            ``<repo_root>/config/dataset.yaml``.
        base_dir: Base directory for resolving relative paths. When omitted,
            this is derived from ``config_path`` (its parent if the file lives in
            a ``config`` directory, otherwise the file's parent).

    Returns:
        A validated :class:`DatasetConfig`.

    Raises:
        FileNotFoundError: If the config file does not exist.
        TypeError: If the YAML structure is not of the expected shape.
        ValueError: If semantic validation fails.
    """

    if config_path is None:
        path = Path(__file__).resolve().parent.parent.parent / "config" / "dataset.yaml"
    else:
        path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise TypeError(f"Config file {path} must contain a mapping at the top level.")

    categories_raw = data.get("categories", [])
    if not isinstance(categories_raw, list):
        raise TypeError("'categories' must be a list")
    categories = [
        CategorySpec.from_mapping(_expect_mapping(item, field_name="category"))
        for item in categories_raw
    ]

    grid = _build_dataclass(GridConfig, _expect_mapping(data.get("grid"), field_name="grid"))
    outputs = _build_dataclass(
        OutputConfig, _expect_mapping(data.get("outputs"), field_name="outputs")
    )

    validation_data = dict(
        _expect_mapping(data.get("validation"), field_name="validation")
    )
    if "allowed_channels" in validation_data:
        validation_data["allowed_channels"] = [
            int(item) for item in validation_data["allowed_channels"]
        ]
    validation = _build_dataclass(ValidationConfig, validation_data)

    duplicates = _build_dataclass(
        DuplicateConfig, _expect_mapping(data.get("duplicates"), field_name="duplicates")
    )
    splitting = _build_dataclass(
        SplitConfig, _expect_mapping(data.get("splitting"), field_name="splitting")
    )

    supported_extensions = _normalize_extensions(
        _coerce_str_list(data.get("supported_extensions", []), field_name="supported_extensions")
    )
    excluded_dirs = _coerce_str_list(data.get("excluded_dirs", []), field_name="excluded_dirs")

    config = DatasetConfig(
        project_name=str(data.get("project_name", "SandVision")),
        dataset_version=str(data.get("dataset_version", "0.0.0")),
        raw_images_dir=str(data.get("raw_images_dir", "Raw Images")),
        excluded_dirs=excluded_dirs,
        categories=categories,
        supported_extensions=supported_extensions,
        grid=grid,
        outputs=outputs,
        validation=validation,
        duplicates=duplicates,
        splitting=splitting,
        base_dir=_resolve_base_dir(path, base_dir),
        config_path=path.resolve(),
    )
    config.validate()
    return config


__all__ = [
    "CategorySpec",
    "DatasetConfig",
    "DuplicateConfig",
    "GridConfig",
    "OutputConfig",
    "SplitConfig",
    "ValidationConfig",
    "load_dataset_config",
]
