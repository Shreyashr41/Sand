"""SandVision Module 2: Image Enhancement, Background Normalization & Grid Suppression."""

from .config import (
    BatchConfig,
    ContrastConfig,
    DenoisingConfig,
    EncodingConfig,
    EnhancementPathsConfig,
    EnhancementQualityConfig,
    EnhancementSettings,
    GridDetectionConfig,
    GridSuppressionConfig,
    IlluminationConfig,
    InputValidationConfig,
    NormalizationConfig,
    load_enhancement_settings,
)
from .contrast import enhance_contrast
from .denoising import compare_denoising_methods, denoise_image
from .grid_detection import detect_grid, render_grid_debug_overlay
from .grid_suppression import (
    compare_suppression_methods,
    render_suppression_debug_overlay,
    suppress_grid,
)
from .illumination import compare_illumination_methods, normalize_illumination
from .image_io import (
    discover_processed_inputs,
    iter_enhanced_inputs,
    load_input_record,
    resolve_selected_categories,
)
from .metrics import (
    compute_detail_preservation_metrics,
    compute_grid_suppression_metrics,
)
from .models import (
    ContrastResult,
    DenoiseResult,
    EnhancedInputRecord,
    EnhancementBatchSummary,
    EnhancementQualityMetrics,
    EnhancementRecord,
    GridDetectionResult,
    GridSuppressionResult,
    IlluminationResult,
    NormalizedImageBundle,
)
from .normalization import build_normalized_bundle
from .pipeline import (
    STAGE_CHOICES,
    print_enhancement_summary,
    process_single_image,
    run_enhancement_batch,
)
from .quality import evaluate_enhancement_quality
from .visualization import (
    render_category_comparison_sheet,
    render_per_image_comparison_sheet,
)

__all__ = [
    "BatchConfig",
    "ContrastConfig",
    "ContrastResult",
    "DenoiseResult",
    "DenoisingConfig",
    "EncodingConfig",
    "EnhancedInputRecord",
    "EnhancementBatchSummary",
    "EnhancementPathsConfig",
    "EnhancementQualityConfig",
    "EnhancementQualityMetrics",
    "EnhancementRecord",
    "EnhancementSettings",
    "GridDetectionConfig",
    "GridDetectionResult",
    "GridSuppressionConfig",
    "GridSuppressionResult",
    "IlluminationConfig",
    "IlluminationResult",
    "InputValidationConfig",
    "NormalizationConfig",
    "NormalizedImageBundle",
    "STAGE_CHOICES",
    "build_normalized_bundle",
    "compare_denoising_methods",
    "compare_illumination_methods",
    "compare_suppression_methods",
    "compute_detail_preservation_metrics",
    "compute_grid_suppression_metrics",
    "denoise_image",
    "detect_grid",
    "discover_processed_inputs",
    "enhance_contrast",
    "evaluate_enhancement_quality",
    "iter_enhanced_inputs",
    "load_enhancement_settings",
    "load_input_record",
    "normalize_illumination",
    "print_enhancement_summary",
    "process_single_image",
    "render_category_comparison_sheet",
    "render_grid_debug_overlay",
    "render_per_image_comparison_sheet",
    "render_suppression_debug_overlay",
    "resolve_selected_categories",
    "run_enhancement_batch",
    "suppress_grid",
]
