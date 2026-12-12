"""Configuration loader for SandVision Module 3 (config/segmentation.yaml)."""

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


def _coerce_optional_range(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    items = list(value)
    if len(items) != 2:
        raise ValueError(f"Expected a 2-element range, got {value!r}")
    lo, hi = float(items[0]), float(items[1])
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def _build_dc(cls: type[Any], data: Any) -> Any:
    if not isinstance(data, Mapping):
        return cls()
    valid = {f.name for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key in valid:
            kwargs[key] = value
    return cls(**kwargs)


DEFAULT_CATEGORY_MIN_AREA: dict[str, int] = {
    "53 M": 1,
    "75 M": 2,
    "106 M": 2,
    "150 M": 3,
    "212 M": 4,
    "425 M": 8,
    "600 M": 12,
    "850 M": 16,
    "1700 M": 25,
}


@dataclass
class SegmentationPathsConfig:
    enhancement_manifest: str = "dataset/enhanced/manifests/enhancement_manifest.csv"
    enhanced_dir: str = "dataset/enhanced"
    minimal_enhanced_dir: str = "dataset/enhanced/intermediate/minimal_enhanced"
    grid_masks_dir: str = "dataset/enhanced/grid_masks"
    processed_dir: str = "dataset/processed"
    calibration_json: str = "dataset/calibration/calibration.json"
    preprocessing_manifest: str = "dataset/manifests/preprocessing_manifest.csv"
    dataset_config_path: str = "config/dataset.yaml"

    segmented_dir: str = "dataset/segmented"
    masks_dir: str = "dataset/segmented/masks"
    refined_masks_dir: str = "dataset/segmented/refined_masks"
    overlays_dir: str = "dataset/segmented/overlays"
    background_dir: str = "dataset/segmented/background"
    candidates_dir: str = "dataset/segmented/candidates"
    comparisons_dir: str = "dataset/segmented/comparisons"
    manifests_dir: str = "dataset/segmented/manifests"
    reports_dir: str = "outputs/reports/module3"
    debug_dir: str = "outputs/debug/module3"


@dataclass
class SegmentationInputConfig:
    accepted_statuses: list[str] = field(default_factory=lambda: ["accepted"])
    supported_formats: list[str] = field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"]
    )
    require_calibration: bool = False
    preserve_dimensions: bool = True
    use_minimal_enhanced_if_available: bool = True
    use_grid_mask_if_available: bool = True

    def __post_init__(self) -> None:
        self.accepted_statuses = [
            s.lower() for s in _coerce_list(self.accepted_statuses, cast=str)
        ]
        self.supported_formats = _coerce_list(self.supported_formats, cast=str)


@dataclass
class GlobalThresholdConfig:
    enable_otsu: bool = True
    enable_fixed: bool = True
    enable_auto: bool = True
    fixed_threshold: int = 168
    auto_sigma_k: float = 3.4
    auto_min_drop: float = 16.0
    color_channel: str = "l_inv_or_dark"
    polarity: str = "auto"


@dataclass
class AdaptiveThresholdConfig:
    enable_mean: bool = False
    enable_gaussian: bool = True
    block_size: int = 101
    c_mean: float = 11.0
    c_gaussian: float = 12.0
    polarity: str = "auto"
    background_guard_sigma: float = 3.0
    use_background_guard: bool = True

    def __post_init__(self) -> None:
        self.block_size = max(3, int(self.block_size))
        if self.block_size % 2 == 0:
            self.block_size += 1


@dataclass
class ColorSegmentationConfig:
    enable_color: bool = True
    lab_delta_e_threshold: float = 25.0
    lab_chroma_weight: float = 1.5
    hsv_sat_excess_min: float = 24.0
    hsv_val_drop_min: float = 26.0
    rgb_dist_threshold: float = 38.0
    rgb_range: tuple[float, float] | None = None
    hsv_hue_range: tuple[float, float] | None = None
    hsv_sat_range: tuple[float, float] | None = None
    hsv_val_range: tuple[float, float] | None = None
    lab_l_range: tuple[float, float] | None = None
    lab_a_range: tuple[float, float] | None = None
    lab_b_range: tuple[float, float] | None = None
    polarity: str = "auto"

    def __post_init__(self) -> None:
        self.rgb_range = _coerce_optional_range(self.rgb_range)
        self.hsv_hue_range = _coerce_optional_range(self.hsv_hue_range)
        self.hsv_sat_range = _coerce_optional_range(self.hsv_sat_range)
        self.hsv_val_range = _coerce_optional_range(self.hsv_val_range)
        self.lab_l_range = _coerce_optional_range(self.lab_l_range)
        self.lab_a_range = _coerce_optional_range(self.lab_a_range)
        self.lab_b_range = _coerce_optional_range(self.lab_b_range)


@dataclass
class IlluminationAwareConfig:
    enable_illumination_aware: bool = True
    bg_downscale_factor: float = 0.25
    bg_kernel_size: int = 121
    mad_sigma_k: float = 4.5
    min_intensity_diff: float = 24.0
    chroma_delta_e_threshold: float = 24.0
    chroma_weight: float = 1.35
    use_minimal_enhanced_cross_check: bool = True
    polarity: str = "auto"


@dataclass
class MorphologyConfig:
    open_ksize: int = 0
    close_ksize: int = 3
    erode_ksize: int = 0
    dilate_ksize: int = 0
    fill_holes: bool = True
    max_hole_area_px: int = 2500
    use_category_aware_min_area: bool = True
    default_min_component_area_px: int = 2
    category_min_component_area: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_CATEGORY_MIN_AREA)
    )

    def __post_init__(self) -> None:
        cleaned: dict[str, int] = dict(DEFAULT_CATEGORY_MIN_AREA)
        if isinstance(self.category_min_component_area, Mapping):
            for k, v in self.category_min_component_area.items():
                cleaned[str(k)] = max(1, int(v))
        self.category_min_component_area = cleaned

    def min_area_for_category(self, category: str) -> int:
        if not self.use_category_aware_min_area:
            return max(1, int(self.default_min_component_area_px))
        return max(
            1,
            int(
                self.category_min_component_area.get(
                    category, self.default_min_component_area_px
                )
            ),
        )


@dataclass
class GridAwarenessConfig:
    enabled: bool = True
    connect_distance_px: int = 3
    particle_chroma_delta_e: float = 20.0
    particle_sat_excess: float = 18.0
    grid_residue_max_area_px: int = 36
    suppress_isolated_grid_residue: bool = True
    exclude_corner_fiducials: bool = True
    corner_margin_fraction: float = 0.035
    corner_blue_excess_min: float = 6.0
    record_uncertainty_mask: bool = True
    damage_warning_overlap_ratio: float = 0.45


@dataclass
class SelectionConfig:
    enabled_methods: list[str] = field(
        default_factory=lambda: ["otsu", "adaptive_gaussian", "color", "illumination_aware"]
    )
    strategy: str = "balanced_score"
    priority_order: list[str] = field(
        default_factory=lambda: [
            "illumination_aware",
            "color",
            "otsu",
            "adaptive_gaussian",
            "auto_threshold",
            "adaptive_mean",
            "fixed",
        ]
    )
    weight_fg_plausibility: float = 0.20
    weight_bg_cleanliness: float = 0.25
    weight_boundary_alignment: float = 0.25
    weight_noise_penalty: float = 0.15
    weight_consensus: float = 0.15
    save_all_candidates: bool = True

    def __post_init__(self) -> None:
        self.enabled_methods = _coerce_list(self.enabled_methods, cast=str)
        self.priority_order = _coerce_list(self.priority_order, cast=str)


@dataclass
class SegmentationQualityConfig:
    min_foreground_fraction: float = 0.0015
    max_foreground_fraction: float = 0.65
    max_background_noise_fraction: float = 0.08
    min_boundary_edge_score: float = 0.12
    max_noise_speckle_fraction: float = 0.85
    max_hole_ratio: float = 0.45
    min_quality_score: float = 0.35
    allow_empty_mask: bool = False


@dataclass
class SegmentationOutputsConfig:
    mask_format: str = ".png"
    overlay_alpha: float = 0.42
    save_raw_masks: bool = True
    save_refined_masks: bool = True
    save_overlays: bool = True
    save_background_vis: bool = True
    save_candidates: bool = True
    save_comparisons: bool = True
    save_debug: bool = False
    max_debug_preview_width: int = 1400
    max_category_sheet_samples: int = 6
    overwrite_existing: bool = False


@dataclass
class SegmentationBatchConfig:
    checkpoint_every: int = 20
    resume_skip_existing: bool = False


@dataclass
class SegmentationSettings:
    """Top-level configuration container for SandVision Module 3."""

    categories: list[str] = field(default_factory=lambda: list(DEFAULT_CATEGORIES))
    paths: SegmentationPathsConfig = field(default_factory=SegmentationPathsConfig)
    input: SegmentationInputConfig = field(default_factory=SegmentationInputConfig)
    thresholding: GlobalThresholdConfig = field(default_factory=GlobalThresholdConfig)
    adaptive: AdaptiveThresholdConfig = field(default_factory=AdaptiveThresholdConfig)
    color: ColorSegmentationConfig = field(default_factory=ColorSegmentationConfig)
    illumination_aware: IlluminationAwareConfig = field(
        default_factory=IlluminationAwareConfig
    )
    morphology: MorphologyConfig = field(default_factory=MorphologyConfig)
    grid_awareness: GridAwarenessConfig = field(default_factory=GridAwarenessConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    quality: SegmentationQualityConfig = field(default_factory=SegmentationQualityConfig)
    outputs: SegmentationOutputsConfig = field(default_factory=SegmentationOutputsConfig)
    batch: SegmentationBatchConfig = field(default_factory=SegmentationBatchConfig)
    base_dir: str = field(default=".", compare=False, repr=False)

    def resolve_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return Path(self.base_dir) / path

    @property
    def enhancement_manifest_path(self) -> Path:
        return self.resolve_path(self.paths.enhancement_manifest)

    @property
    def enhanced_path(self) -> Path:
        return self.resolve_path(self.paths.enhanced_dir)

    @property
    def minimal_enhanced_path(self) -> Path:
        return self.resolve_path(self.paths.minimal_enhanced_dir)

    @property
    def grid_masks_path(self) -> Path:
        return self.resolve_path(self.paths.grid_masks_dir)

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
    def segmented_path(self) -> Path:
        return self.resolve_path(self.paths.segmented_dir)

    @property
    def masks_path(self) -> Path:
        return self.resolve_path(self.paths.masks_dir)

    @property
    def refined_masks_path(self) -> Path:
        return self.resolve_path(self.paths.refined_masks_dir)

    @property
    def overlays_path(self) -> Path:
        return self.resolve_path(self.paths.overlays_dir)

    @property
    def background_path(self) -> Path:
        return self.resolve_path(self.paths.background_dir)

    @property
    def candidates_path(self) -> Path:
        return self.resolve_path(self.paths.candidates_dir)

    @property
    def comparisons_path(self) -> Path:
        return self.resolve_path(self.paths.comparisons_dir)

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
    def load(cls, config_path: str | Path | None = None) -> "SegmentationSettings":
        return load_segmentation_settings(config_path)


def load_segmentation_settings(
    config_path: str | Path | None = None,
) -> SegmentationSettings:
    """Load Module 3 settings from ``config/segmentation.yaml`` or defaults."""

    if config_path is None:
        default_path = (
            Path(__file__).resolve().parent.parent.parent / "config" / "segmentation.yaml"
        )
        config_path = default_path if default_path.exists() else None

    if config_path is None:
        return SegmentationSettings(base_dir=str(Path.cwd()))

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Segmentation config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise TypeError(f"Config file {path} must contain a mapping at the top level.")

    kwargs: dict[str, Any] = {}
    if "categories" in data:
        kwargs["categories"] = _coerce_list(data["categories"], cast=str)

    section_map = (
        ("paths", SegmentationPathsConfig),
        ("input", SegmentationInputConfig),
        ("thresholding", GlobalThresholdConfig),
        ("adaptive", AdaptiveThresholdConfig),
        ("color", ColorSegmentationConfig),
        ("illumination_aware", IlluminationAwareConfig),
        ("morphology", MorphologyConfig),
        ("grid_awareness", GridAwarenessConfig),
        ("selection", SelectionConfig),
        ("quality", SegmentationQualityConfig),
        ("outputs", SegmentationOutputsConfig),
        ("batch", SegmentationBatchConfig),
    )
    for key, dc_cls in section_map:
        if key in data:
            kwargs[key] = _build_dc(dc_cls, data[key])

    base_dir = path.resolve().parent.parent
    return SegmentationSettings(base_dir=str(base_dir), **kwargs)


__all__ = [
    "AdaptiveThresholdConfig",
    "ColorSegmentationConfig",
    "DEFAULT_CATEGORY_MIN_AREA",
    "GlobalThresholdConfig",
    "GridAwarenessConfig",
    "IlluminationAwareConfig",
    "MorphologyConfig",
    "SegmentationBatchConfig",
    "SegmentationInputConfig",
    "SegmentationOutputsConfig",
    "SegmentationPathsConfig",
    "SegmentationQualityConfig",
    "SegmentationSettings",
    "SelectionConfig",
    "load_segmentation_settings",
]
