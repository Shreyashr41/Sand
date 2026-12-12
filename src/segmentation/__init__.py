"""SandVision Module 3 — Particle and Background Segmentation."""

from .adaptive_segmentation import (
    run_adaptive_segmentation,
    segment_adaptive_gaussian,
    segment_adaptive_mean,
)
from .background_analysis import (
    analyze_background_residual,
    estimate_local_background,
    segment_illumination_aware,
)
from .color_analysis import analyze_sample_colors, segment_color_based
from .config import (
    AdaptiveThresholdConfig,
    ColorSegmentationConfig,
    GlobalThresholdConfig,
    GridAwarenessConfig,
    IlluminationAwareConfig,
    MorphologyConfig,
    SegmentationBatchConfig,
    SegmentationInputConfig,
    SegmentationOutputsConfig,
    SegmentationPathsConfig,
    SegmentationQualityConfig,
    SegmentationSettings,
    SelectionConfig,
    load_segmentation_settings,
)
from .image_loader import (
    discover_accepted_module2_inputs,
    iter_segmentation_inputs,
    load_segmentation_input,
    resolve_selected_categories,
)
from .mask_refinement import refine_segmentation_mask
from .metrics import (
    compute_mask_iou,
    compute_proxy_metrics,
    evaluate_against_ground_truth,
)
from .models import (
    BackgroundEstimate,
    BaseSegmenter,
    CandidateEvaluation,
    CandidateMaskResult,
    GroundTruthEvaluationResult,
    MaskRefinementResult,
    SegmentationBatchSummary,
    SegmentationInputRecord,
    SegmentationProxyMetrics,
    SegmentationRecord,
    SegmentationSelectionResult,
    SegmenterRegistry,
)
from .morphology import (
    apply_morphology,
    fill_small_holes,
    remove_small_components,
)
from .pipeline import (
    run_segmentation_batch,
    segment_single_image,
)
from .quality import evaluate_and_select_candidates
from .thresholding import (
    detect_polarity,
    extract_threshold_channel,
    run_global_thresholding,
    segment_auto_threshold,
    segment_fixed,
    segment_otsu,
)

__all__ = [
    "AdaptiveThresholdConfig",
    "BackgroundEstimate",
    "BaseSegmenter",
    "CandidateEvaluation",
    "CandidateMaskResult",
    "ColorSegmentationConfig",
    "GlobalThresholdConfig",
    "GridAwarenessConfig",
    "GroundTruthEvaluationResult",
    "IlluminationAwareConfig",
    "MaskRefinementResult",
    "MorphologyConfig",
    "SegmentationBatchConfig",
    "SegmentationBatchSummary",
    "SegmentationInputConfig",
    "SegmentationInputRecord",
    "SegmentationOutputsConfig",
    "SegmentationPathsConfig",
    "SegmentationProxyMetrics",
    "SegmentationQualityConfig",
    "SegmentationRecord",
    "SegmentationSelectionResult",
    "SegmentationSettings",
    "SegmenterRegistry",
    "SelectionConfig",
    "analyze_background_residual",
    "analyze_sample_colors",
    "apply_morphology",
    "compute_mask_iou",
    "compute_proxy_metrics",
    "detect_polarity",
    "discover_accepted_module2_inputs",
    "estimate_local_background",
    "evaluate_against_ground_truth",
    "evaluate_and_select_candidates",
    "extract_threshold_channel",
    "fill_small_holes",
    "iter_segmentation_inputs",
    "load_segmentation_input",
    "load_segmentation_settings",
    "refine_segmentation_mask",
    "remove_small_components",
    "resolve_selected_categories",
    "run_adaptive_segmentation",
    "run_global_thresholding",
    "run_segmentation_batch",
    "segment_adaptive_gaussian",
    "segment_adaptive_mean",
    "segment_auto_threshold",
    "segment_color_based",
    "segment_fixed",
    "segment_illumination_aware",
    "segment_otsu",
    "segment_single_image",
]
