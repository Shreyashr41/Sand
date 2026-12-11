"""Configuration loading for the sand-grid pipeline.

The YAML file is intentionally flat so that every value maps directly onto a
:class:`Settings` attribute.  Defaults in the dataclass mirror
``config/settings.yaml`` so the pipeline remains usable even when no config file
is supplied.

Module 1 extends this with typed nested config sections (acquisition, grid,
geometry, calibration, quality, output) while preserving all legacy flat keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

DEFAULT_CATEGORIES: tuple[str, ...] = (
    "53 M",
    "75 M",
    "106 M",
    "150 M",
    "212 M",
    "425 M",
    "600 M",
    "850 M",
    "1700 M",
)


def _coerce_list(value: Any, *, cast: type) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if not isinstance(value, Iterable):
        raise TypeError(f"Expected a list, got {type(value)!r}")
    return [cast(item) for item in value]


def _build_dc(cls: type[Any], data: Any) -> Any:
    """Build a dataclass from a mapping, ignoring unknown keys."""

    if not isinstance(data, Mapping):
        return cls()
    valid = {f.name for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in valid:
            continue
        kwargs[key] = value
    return cls(**kwargs)


@dataclass
class AcquisitionConfig:
    """Image acquisition / reader options (Module 1.1)."""

    supported_formats: list[str] = field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"]
    )
    exif_transpose: bool = False


@dataclass
class GridPhysicalConfig:
    """Physical 7x9 reference grid dimensions (Module 1)."""

    columns: int = 7
    rows: int = 9
    cell_width_mm: float = 25.4
    cell_height_mm: float = 25.4
    physical_width_mm: float = 177.8
    physical_height_mm: float = 228.6


@dataclass
class GeometryConfig:
    """Geometric correction / homography validation options (Module 1.2)."""

    perspective_correction: bool = True
    subpixel_refinement: bool = True
    preserve_aspect_ratio: bool = True
    reference_aspect_ratio: float = 0.7778
    min_edge_length_px: float = 20.0
    max_opposite_edge_ratio: float = 1.65
    max_homography_cond: float = 1000000.0


@dataclass
class CalibrationConfig:
    """Scale calibration options (Module 1.3)."""

    enabled: bool = True
    warn_on_low_resolution: bool = True
    min_recommended_pixels_per_smallest_particle: float = 2.0
    max_nonuniform_scaling_fraction: float = 0.08
    min_valid_ppi: float = 10.0
    max_valid_ppi: float = 20000.0


@dataclass
class QualityConfig:
    """Image quality gate options (Module 1.5)."""

    # Gates stay disabled for a bare ``Settings()`` so Phase 1's
    # ``SandFractionThresholdTests`` (flat two-tone synthetic crop) remains
    # backward compatible.  ``config/settings.yaml`` explicitly enables all
    # three gates, so ``load_settings()`` / ``assess_image_quality(cfg=None)``
    # apply the full Module 1.5 validation.
    blur_detection: bool = False
    exposure_detection: bool = False
    contrast_detection: bool = False
    min_laplacian_variance: float = 8.0
    min_brightness: float = 40.0
    max_brightness: float = 235.0
    min_contrast_std: float = 8.0
    underexposed_threshold: int = 35
    max_underexposed_fraction: float = 0.50
    overexposed_threshold: int = 245
    max_overexposed_fraction: float = 0.50


@dataclass
class OutputOptionsConfig:
    """Module 1 output/debug/manifest options."""

    save_debug_images: bool = True
    save_structured_debug: bool = False
    save_calibration_metadata: bool = True
    preserve_originals: bool = True
    calibration_dir: str = "dataset/calibration"
    manifests_dir: str = "dataset/manifests"


@dataclass
class Settings:
    """Flat, fully-typed view of ``config/settings.yaml``."""

    # Paths (relative to ``base_dir`` unless already absolute).
    raw_images_dir: str = "Raw Images"
    processed_dir: str = "dataset/processed"
    review_dir: str = "dataset/review"
    reports_dir: str = "outputs/reports"
    debug_dir: str = "outputs/debug"
    categories: list[str] = field(default_factory=lambda: list(DEFAULT_CATEGORIES))

    # 7x9 crosshair-quad detection.
    min_area_fraction: float = 0.02
    max_area_fraction: float = 0.98

    crosshair_max_dim: int = 1024
    crosshair_radii_px: list[int] = field(default_factory=lambda: [11, 7, 5, 16, 24])
    crosshair_highres_max_dim: int = 2048
    crosshair_highres_radii_px: list[int] = field(default_factory=lambda: [8, 6, 5])
    crosshair_nms_radius_px: int = 55
    crosshair_max_peaks: int = 16

    crosshair_min_norm_response: float = 60.0
    crosshair_max_ink_gray: float = 95.0
    crosshair_min_blue_diff: float = 8.0

    crosshair_max_aspect_ratio: float = 2.0
    crosshair_min_angle_deg: float = 72.0
    crosshair_max_angle_deg: float = 108.0

    crosshair_margin_fraction: float = 0.0
    safe_margin_fraction: float = 0.015

    # Quality control.
    auto_accept_confidence: float = 0.55
    min_sand_fraction: float = 0.035
    max_near_white_fraction: float = 0.85
    qc_min_aspect_ratio: float = 1.05
    qc_max_aspect_ratio: float = 1.55

    # Encoding.
    jpeg_quality: int = 95

    # Module 1 nested config sections (backward-compatible additions).
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    grid: GridPhysicalConfig = field(default_factory=GridPhysicalConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    output: OutputOptionsConfig = field(default_factory=OutputOptionsConfig)
    dataset_config_path: str = "config/dataset.yaml"

    # Directory the relative paths are resolved against.  Not read from YAML.
    base_dir: str = field(default=".", compare=False, repr=False)

    # -- helpers ---------------------------------------------------------
    def path_for(self, attribute: str) -> Path:
        """Resolve one of the directory attributes against ``base_dir``."""

        value = Path(getattr(self, attribute))
        if value.is_absolute():
            return value
        return Path(self.base_dir) / value

    @property
    def raw_images_path(self) -> Path:
        return self.path_for("raw_images_dir")

    @property
    def processed_path(self) -> Path:
        return self.path_for("processed_dir")

    @property
    def review_path(self) -> Path:
        return self.path_for("review_dir")

    @property
    def reports_path(self) -> Path:
        return self.path_for("reports_dir")

    @property
    def debug_path(self) -> Path:
        return self.path_for("debug_dir")

    @property
    def calibration_path(self) -> Path:
        return self.path_for_output(self.output.calibration_dir)

    @property
    def manifests_path(self) -> Path:
        return self.path_for_output(self.output.manifests_dir)

    @property
    def dataset_config_file_path(self) -> Path:
        return self.path_for("dataset_config_path")

    def path_for_output(self, value: str | Path) -> Path:
        """Resolve an output path relative to ``base_dir`` unless absolute."""

        path = Path(value)
        if path.is_absolute():
            return path
        return Path(self.base_dir) / path

    def with_overrides(self, **overrides: Any) -> "Settings":
        """Return a copy with selected fields replaced."""

        valid = {f.name for f in fields(self)}
        unknown = set(overrides) - valid
        if unknown:
            raise TypeError(f"Unknown setting(s): {', '.join(sorted(unknown))}")
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.update(overrides)
        return Settings(**values)

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "Settings":
        """Load settings from a YAML file."""

        return load_settings(config_path)

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> "Settings":
        """Load settings, using ``config/settings.yaml`` by default."""

        return load_settings(config_path)


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load ``Settings`` from YAML, falling back to dataclass defaults.

    Relative paths are resolved against the project root (the parent directory
    of the config file) rather than the current working directory.
    """

    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
        config_path = default_path if default_path.exists() else None

    if config_path is None:
        return Settings(base_dir=str(Path.cwd()))

    path = Path(config_path)
    if not path.exists():
        return Settings(base_dir=str(Path.cwd()))

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config file {path} must contain a mapping at the top level.")

    valid = {f.name for f in fields(Settings)}
    kwargs = {key: value for key, value in data.items() if key in valid}

    if "categories" in kwargs:
        kwargs["categories"] = _coerce_list(kwargs["categories"], cast=str)
    for key in ("crosshair_radii_px", "crosshair_highres_radii_px"):
        if key in kwargs:
            kwargs[key] = _coerce_list(kwargs[key], cast=int)

    # Parse nested Module 1 sections (dicts) into typed dataclasses.
    if "acquisition" in kwargs:
        kwargs["acquisition"] = _build_dc(AcquisitionConfig, kwargs["acquisition"])
    if "grid" in kwargs:
        kwargs["grid"] = _build_dc(GridPhysicalConfig, kwargs["grid"])
    if "geometry" in kwargs:
        kwargs["geometry"] = _build_dc(GeometryConfig, kwargs["geometry"])
    if "calibration" in kwargs:
        kwargs["calibration"] = _build_dc(CalibrationConfig, kwargs["calibration"])
    if "quality" in kwargs:
        kwargs["quality"] = _build_dc(QualityConfig, kwargs["quality"])
    if "output" in kwargs:
        kwargs["output"] = _build_dc(OutputOptionsConfig, kwargs["output"])

    base_dir = path.resolve().parent.parent
    return Settings(base_dir=str(base_dir), **kwargs)


__all__ = [
    "AcquisitionConfig",
    "CalibrationConfig",
    "DEFAULT_CATEGORIES",
    "GeometryConfig",
    "GridPhysicalConfig",
    "OutputOptionsConfig",
    "QualityConfig",
    "Settings",
    "load_settings",
]
