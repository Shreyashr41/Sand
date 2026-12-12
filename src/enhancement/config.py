"""Configuration loader for SandVision Module 2 (config/enhancement.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from src.config import DEFAULT_CATEGORIES


def _coerce_list(value: Any, *, cast: type) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if not isinstance(value, Iterable):
        raise TypeError(f"Expected a list, got {type(value)!r}")
    return [cast(item) for item in value]


def _coerce_tuple2_int(value: Any, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        return default
    items = list(value)
    if len(items) != 2:
        raise ValueError(f"Expected 2 integers, got {value!r}")
    return int(items[0]), int(items[1])


def _coerce_tuple2_float(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if value is None:
        return default
    items = list(value)
    if len(items) != 2:
        raise ValueError(f"Expected 2 floats, got {value!r}")
    return float(items[0]), float(items[1])


def _build_dc(cls: type[Any], data: Any) -> Any:
    if not isinstance(data, Mapping):
        return cls()
    valid = {f.name for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key in valid:
            kwargs[key] = value
    return cls(**kwargs)


@dataclass
class EnhancementPathsConfig:
    processed_dir: str = "dataset/processed"
    calibration_json: str = "dataset/calibration/calibration.json"
    preprocessing_manifest: str = "dataset/manifests/preprocessing_manifest.csv"
    dataset_config_path: str = "config/dataset.yaml"
    enhanced_dir: str = "dataset/enhanced"
    grid_masks_dir: str = "dataset/enhanced/grid_masks"
    intermediate_dir: str = "dataset/enhanced/intermediate"
    comparison_dir: str = "dataset/enhanced/comparison"
    manifests_dir: str = "dataset/enhanced/manifests"
    reports_dir: str = "outputs/reports/module2"
    debug_dir: str = "outputs/debug/module2"


@dataclass
class InputValidationConfig:
    supported_formats: list[str] = field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"]
    )
    require_calibration: bool = True
    allow_warning_calibration: bool = True
    preserve_dimensions: bool = True

    def __post_init__(self) -> None:
        self.supported_formats = _coerce_list(self.supported_formats, cast=str)


@dataclass
class IlluminationConfig:
    method: str = "gaussian"
    gaussian_sigma: float = 95.0
    morph_kernel_size: int = 101
    target_background_level: float = 195.0
    dark_exclusion_percentile: float = 35.0
    clahe_clip_limit: float = 1.4
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    enable_clahe_post: bool = False
    save_comparison_variants: bool = False

    def __post_init__(self) -> None:
        self.clahe_tile_grid_size = _coerce_tuple2_int(self.clahe_tile_grid_size, (8, 8))


@dataclass
class DenoisingConfig:
    method: str = "bilateral"
    median_ksize: int = 3
    gaussian_ksize: int = 3
    gaussian_sigma: float = 0.65
    bilateral_d: int = 5
    bilateral_sigma_color: float = 18.0
    bilateral_sigma_space: float = 18.0
    nlm_h: float = 4.0
    nlm_h_color: float = 4.0
    nlm_template_window: int = 7
    nlm_search_window: int = 15


@dataclass
class ContrastConfig:
    method: str = "clahe"
    clahe_clip_limit: float = 1.35
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    gamma: float = 1.0
    lab_l_weight: float = 0.65
    preserve_color: bool = True
    produce_grayscale: bool = True
    clip_percentiles: tuple[float, float] = (0.2, 99.8)

    def __post_init__(self) -> None:
        self.clahe_tile_grid_size = _coerce_tuple2_int(self.clahe_tile_grid_size, (8, 8))
        self.clip_percentiles = _coerce_tuple2_float(self.clip_percentiles, (0.2, 99.8))


@dataclass
class GridDetectionConfig:
    use_geometry_prior: bool = True
    use_directional_morphology: bool = True
    use_hough: bool = True
    use_projection: bool = True
    expected_columns: int = 7
    expected_rows: int = 9
    safe_margin_fraction: float = 0.015
    morph_kernel_length_px: int = 161
    morph_kernel_thickness_px: int = 3
    blackhat_threshold: float = 14.0
    hough_threshold: int = 120
    hough_min_line_fraction: float = 0.16
    hough_max_line_gap_px: int = 35
    max_angle_deviation_deg: float = 2.5
    projection_search_window_px: int = 26
    min_line_support_fraction: float = 0.18
    line_half_width_px: int = 4
    max_line_half_width_px: int = 6
    mask_dilate_px: int = 1
    particle_protection_sat_diff: float = 20.0
    particle_protection_min_dark_drop: float = 18.0
    particle_blob_min_width_px: int = 16


@dataclass
class GridSuppressionConfig:
    method: str = "soft_suppression"
    inpaint_method: str = "telea"
    inpaint_radius: int = 2
    soft_strength: float = 0.90
    local_bg_band_px: int = 8
    directional_smooth_len: int = 31
    protect_particles: bool = True
    particle_edge_grad_threshold: float = 26.0
    preserve_minimal_enhanced: bool = True


@dataclass
class NormalizationConfig:
    save_original_copy: bool = False
    save_intermediate_stages: bool = True
    save_grid_masks: bool = True
    save_debug_visuals: bool = True
    save_comparisons: bool = True
    max_category_sheet_samples: int = 6


@dataclass
class EnhancementQualityConfig:
    min_edge_preservation: float = 0.72
    min_gradient_retention: float = 0.70
    min_contrast_retention: float = 0.65
    min_laplacian_retention: float = 0.55
    min_grid_confidence: float = 0.35
    max_modified_fraction: float = 0.12
    min_non_grid_ssim: float = 0.80
    flag_low_confidence_for_review: bool = True


@dataclass
class EncodingConfig:
    jpeg_quality: int = 95
    mask_format: str = ".png"
    intermediate_format: str = ".jpg"


@dataclass
class BatchConfig:
    resume_skip_existing: bool = False
    checkpoint_every: int = 20


@dataclass
class EnhancementSettings:
    """Top-level configuration container for SandVision Module 2."""

    categories: list[str] = field(default_factory=lambda: list(DEFAULT_CATEGORIES))
    paths: EnhancementPathsConfig = field(default_factory=EnhancementPathsConfig)
    input: InputValidationConfig = field(default_factory=InputValidationConfig)
    illumination: IlluminationConfig = field(default_factory=IlluminationConfig)
    denoising: DenoisingConfig = field(default_factory=DenoisingConfig)
    contrast: ContrastConfig = field(default_factory=ContrastConfig)
    grid_detection: GridDetectionConfig = field(default_factory=GridDetectionConfig)
    grid_suppression: GridSuppressionConfig = field(default_factory=GridSuppressionConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    quality: EnhancementQualityConfig = field(default_factory=EnhancementQualityConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    base_dir: str = field(default=".", compare=False, repr=False)

    def resolve_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return Path(self.base_dir) / path

    @property
    def processed_path(self) -> Path:
        return self.resolve_path(self.paths.processed_dir)

    @property
    def calibration_json_path(self) -> Path:
        return self.resolve_path(self.paths.calibration_json)

    @property
    def preprocessing_manifest_path(self) -> Path:
        return self.resolve_path(self.paths.preprocessing_manifest)

    @property
    def dataset_config_file_path(self) -> Path:
        return self.resolve_path(self.paths.dataset_config_path)

    @property
    def enhanced_path(self) -> Path:
        return self.resolve_path(self.paths.enhanced_dir)

    @property
    def grid_masks_path(self) -> Path:
        return self.resolve_path(self.paths.grid_masks_dir)

    @property
    def intermediate_path(self) -> Path:
        return self.resolve_path(self.paths.intermediate_dir)

    @property
    def comparison_path(self) -> Path:
        return self.resolve_path(self.paths.comparison_dir)

    @property
    def manifests_path(self) -> Path:
        return self.resolve_path(self.paths.manifests_dir)

    @property
    def reports_path(self) -> Path:
        return self.resolve_path(self.paths.reports_dir)

    @property
    def debug_path(self) -> Path:
        return self.resolve_path(self.paths.debug_dir)

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> "EnhancementSettings":
        return load_enhancement_settings(config_path)


def load_enhancement_settings(
    config_path: str | Path | None = None,
) -> EnhancementSettings:
    """Load Module 2 settings from ``config/enhancement.yaml`` or defaults."""

    if config_path is None:
        default_path = (
            Path(__file__).resolve().parent.parent.parent / "config" / "enhancement.yaml"
        )
        config_path = default_path if default_path.exists() else None

    if config_path is None:
        return EnhancementSettings(base_dir=str(Path.cwd()))

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Enhancement config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise TypeError(f"Config file {path} must contain a mapping at the top level.")

    kwargs: dict[str, Any] = {}
    if "categories" in data:
        kwargs["categories"] = _coerce_list(data["categories"], cast=str)

    section_map = (
        ("paths", EnhancementPathsConfig),
        ("input", InputValidationConfig),
        ("illumination", IlluminationConfig),
        ("denoising", DenoisingConfig),
        ("contrast", ContrastConfig),
        ("grid_detection", GridDetectionConfig),
        ("grid_suppression", GridSuppressionConfig),
        ("normalization", NormalizationConfig),
        ("quality", EnhancementQualityConfig),
        ("encoding", EncodingConfig),
        ("batch", BatchConfig),
    )
    for key, dc_cls in section_map:
        if key in data:
            kwargs[key] = _build_dc(dc_cls, data[key])

    base_dir = path.resolve().parent.parent
    return EnhancementSettings(base_dir=str(base_dir), **kwargs)


__all__ = [
    "BatchConfig",
    "ContrastConfig",
    "DenoisingConfig",
    "EncodingConfig",
    "EnhancementPathsConfig",
    "EnhancementQualityConfig",
    "EnhancementSettings",
    "GridDetectionConfig",
    "GridSuppressionConfig",
    "IlluminationConfig",
    "InputValidationConfig",
    "NormalizationConfig",
    "load_enhancement_settings",
]
