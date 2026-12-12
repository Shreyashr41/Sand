"""SandVision Module 2 — Checkpointed batch pipeline for enhancement & grid suppression."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import EnhancementSettings, load_enhancement_settings
from .contrast import enhance_contrast
from .denoising import denoise_image
from .grid_detection import detect_grid, render_grid_debug_overlay
from .grid_suppression import render_suppression_debug_overlay, suppress_grid
from .illumination import normalize_illumination
from .image_io import (
    atomic_write_csv,
    atomic_write_image,
    atomic_write_json,
    discover_processed_inputs,
    load_input_record,
)
from .models import (
    EnhancedInputRecord,
    EnhancementBatchSummary,
    EnhancementQualityMetrics,
    EnhancementRecord,
    GridDetectionResult,
    NormalizedImageBundle,
)
from .normalization import build_normalized_bundle
from .quality import evaluate_enhancement_quality
from .visualization import (
    assemble_category_comparison_sheet,
    render_category_sample_row,
    render_category_sample_row_from_images,
    render_per_image_comparison_sheet,
)
from src.image_loader import load_image

STAGE_CHOICES: Tuple[str, ...] = (
    "all",
    "illumination",
    "denoising",
    "contrast",
    "grid-detection",
    "grid-suppression",
    "quality",
)

MANIFEST_FIELDNAMES: Tuple[str, ...] = (
    "image_id",
    "category",
    "category_id",
    "size_microns",
    "filename",
    "source_path",
    "output_path",
    "minimal_enhanced_path",
    "grid_mask_path",
    "comparison_path",
    "debug_grid_path",
    "debug_suppression_path",
    "status",
    "width",
    "height",
    "pixels_per_inch",
    "microns_per_pixel",
    "calibration_status",
    "low_resolution_warning",
    "illumination_method",
    "denoising_method",
    "contrast_method",
    "suppression_method",
    "grid_confidence",
    "grid_coverage",
    "grid_residual_intensity",
    "horizontal_residual",
    "vertical_residual",
    "percent_image_modified",
    "edge_preservation_score",
    "gradient_retention",
    "local_contrast_retention",
    "laplacian_retention",
    "non_grid_ssim",
    "dimensions_retained",
    "reasons",
    "notes",
)

QUALITY_REPORT_FIELDNAMES: Tuple[str, ...] = (
    "image_id",
    "category",
    "filename",
    "status",
    "is_acceptable",
    "estimated_grid_coverage",
    "grid_line_residual_intensity",
    "horizontal_line_residual",
    "vertical_line_residual",
    "grid_mask_confidence",
    "percent_image_modified",
    "edge_preservation_score",
    "gradient_magnitude_retention",
    "local_contrast_retention",
    "laplacian_variance_retention",
    "non_grid_ssim",
    "dimensions_retained",
    "no_empty_regions",
    "no_nan_inf",
    "valid_encoding",
    "calibration_preserved",
    "no_corruption",
    "reasons",
)

GRID_REPORT_FIELDNAMES: Tuple[str, ...] = (
    "image_id",
    "category",
    "filename",
    "width",
    "height",
    "horizontal_lines",
    "vertical_lines",
    "overall_confidence",
    "coverage_fraction",
    "h_segments_hough",
    "v_segments_hough",
    "protected_fraction",
    "modified_fraction",
    "notes",
)


def _cat_slug(category: str) -> str:
    return category.replace(" ", "_")


def _output_paths(
    record: EnhancedInputRecord,
    settings: EnhancementSettings,
) -> Dict[str, Path]:
    stem = Path(record.filename).stem
    cat = record.category_name
    inter_ext = settings.encoding.intermediate_format
    mask_ext = settings.encoding.mask_format
    if not inter_ext.startswith("."):
        inter_ext = f".{inter_ext}"
    if not mask_ext.startswith("."):
        mask_ext = f".{mask_ext}"

    return {
        "final": settings.enhanced_path / cat / record.filename,
        "minimal_enhanced": settings.intermediate_path / "minimal_enhanced" / cat / f"{stem}{inter_ext}",
        "illumination": settings.intermediate_path / "illumination" / cat / f"{stem}{inter_ext}",
        "denoised": settings.intermediate_path / "denoised" / cat / f"{stem}{inter_ext}",
        "contrast": settings.intermediate_path / "contrast" / cat / f"{stem}{inter_ext}",
        "contrast_gray": settings.intermediate_path / "contrast_gray" / cat / f"{stem}{inter_ext}",
        "grid_mask": settings.grid_masks_path / cat / f"{stem}_grid_mask{mask_ext}",
        "grid_h": settings.grid_masks_path / cat / f"{stem}_grid_h{mask_ext}",
        "grid_v": settings.grid_masks_path / cat / f"{stem}_grid_v{mask_ext}",
        "comparison": settings.comparison_path / cat / f"{stem}_comparison.png",
        "debug_grid": settings.debug_path / "grid_detection" / cat / f"{stem}_grid_overlay.png",
        "debug_mask": settings.debug_path / "grid_masks" / cat / f"{stem}_masks.png",
        "debug_suppression": settings.debug_path / "suppression" / cat / f"{stem}_suppression_diff.png",
    }


def _record_to_csv_row(rec: EnhancementRecord) -> Dict[str, Any]:
    d = rec.as_dict()
    d["reasons"] = "; ".join(rec.reasons)
    return d


def _load_existing_manifest(manifest_path: Path) -> Dict[Tuple[str, str], EnhancementRecord]:
    if not manifest_path.is_file():
        return {}
    existing: Dict[Tuple[str, str], EnhancementRecord] = {}
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                cat = str(row.get("category") or "").strip()
                fn = str(row.get("filename") or "").strip()
                if not (cat and fn):
                    continue
                reasons = [r.strip() for r in str(row.get("reasons") or "").split(";") if r.strip()]
                existing[(cat, fn)] = EnhancementRecord(
                    image_id=str(row.get("image_id") or ""),
                    category=cat,
                    category_id=int(float(row.get("category_id") or -1)),
                    size_microns=int(float(row["size_microns"])) if row.get("size_microns") else None,
                    filename=fn,
                    source_path=str(row.get("source_path") or ""),
                    output_path=str(row.get("output_path") or ""),
                    minimal_enhanced_path=str(row.get("minimal_enhanced_path") or ""),
                    grid_mask_path=str(row.get("grid_mask_path") or ""),
                    comparison_path=str(row.get("comparison_path") or ""),
                    debug_grid_path=str(row.get("debug_grid_path") or ""),
                    debug_suppression_path=str(row.get("debug_suppression_path") or ""),
                    status=str(row.get("status") or "accepted"),
                    width=int(float(row.get("width") or 0)),
                    height=int(float(row.get("height") or 0)),
                    pixels_per_inch=float(row.get("pixels_per_inch") or 0.0),
                    microns_per_pixel=float(row.get("microns_per_pixel") or 0.0),
                    calibration_status=str(row.get("calibration_status") or ""),
                    low_resolution_warning=str(row.get("low_resolution_warning") or "").lower() == "true",
                    illumination_method=str(row.get("illumination_method") or ""),
                    denoising_method=str(row.get("denoising_method") or ""),
                    contrast_method=str(row.get("contrast_method") or ""),
                    suppression_method=str(row.get("suppression_method") or ""),
                    grid_confidence=float(row.get("grid_confidence") or 0.0),
                    grid_coverage=float(row.get("grid_coverage") or 0.0),
                    grid_residual_intensity=float(row.get("grid_residual_intensity") or 0.0),
                    horizontal_residual=float(row.get("horizontal_residual") or 0.0),
                    vertical_residual=float(row.get("vertical_residual") or 0.0),
                    percent_image_modified=float(row.get("percent_image_modified") or 0.0),
                    edge_preservation_score=float(row.get("edge_preservation_score") or 0.0),
                    gradient_retention=float(row.get("gradient_retention") or 0.0),
                    local_contrast_retention=float(row.get("local_contrast_retention") or 0.0),
                    laplacian_retention=float(row.get("laplacian_retention") or 0.0),
                    non_grid_ssim=float(row.get("non_grid_ssim") or 0.0),
                    dimensions_retained=str(row.get("dimensions_retained") or "true").lower() == "true",
                    reasons=reasons,
                    notes=str(row.get("notes") or ""),
                )
    except Exception:
        return {}
    return existing


def _load_existing_csv_map(csv_path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]:
    if not csv_path.is_file():
        return {}
    rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                cat = str(row.get("category") or "").strip()
                fn = str(row.get("filename") or "").strip()
                if cat and fn:
                    rows[(cat, fn)] = dict(row)
    except Exception:
        return {}
    return rows


def _fallback_quality_row(rec: EnhancementRecord) -> Dict[str, Any]:
    return {
        "image_id": rec.image_id,
        "category": rec.category,
        "filename": rec.filename,
        "status": rec.status,
        "is_acceptable": rec.status != "rejected",
        "estimated_grid_coverage": rec.grid_coverage,
        "grid_line_residual_intensity": rec.grid_residual_intensity,
        "horizontal_line_residual": rec.horizontal_residual,
        "vertical_line_residual": rec.vertical_residual,
        "grid_mask_confidence": rec.grid_confidence,
        "percent_image_modified": rec.percent_image_modified,
        "edge_preservation_score": rec.edge_preservation_score,
        "gradient_magnitude_retention": rec.gradient_retention,
        "local_contrast_retention": rec.local_contrast_retention,
        "laplacian_variance_retention": rec.laplacian_retention,
        "non_grid_ssim": rec.non_grid_ssim,
        "dimensions_retained": rec.dimensions_retained,
        "no_empty_regions": True,
        "no_nan_inf": True,
        "valid_encoding": True,
        "calibration_preserved": rec.pixels_per_inch > 0.0 and rec.microns_per_pixel > 0.0,
        "no_corruption": True,
        "reasons": "; ".join(rec.reasons),
    }


def _build_resumed_sample_row(
    rec: EnhancementRecord,
    inp: EnhancedInputRecord,
    g_row: Optional[Dict[str, Any]],
) -> Optional[np.ndarray]:
    orig_path = Path(rec.source_path) if rec.source_path else inp.source_path
    final_path = Path(rec.output_path) if rec.output_path else None
    if final_path is None or not final_path.is_file() or not orig_path.is_file():
        return None
    orig = load_image(orig_path)
    seg_ready = load_image(final_path)
    if orig is None or seg_ready is None:
        return None
    min_img = load_image(Path(rec.minimal_enhanced_path)) if rec.minimal_enhanced_path and Path(rec.minimal_enhanced_path).is_file() else None
    ov_img = load_image(Path(rec.debug_grid_path)) if rec.debug_grid_path and Path(rec.debug_grid_path).is_file() else None
    h_lines = int(float(g_row["horizontal_lines"])) if g_row and g_row.get("horizontal_lines") else None
    v_lines = int(float(g_row["vertical_lines"])) if g_row and g_row.get("vertical_lines") else None
    return render_category_sample_row_from_images(
        rec.filename,
        orig,
        min_img,
        ov_img,
        seg_ready,
        grid_confidence=rec.grid_confidence,
        h_lines=h_lines,
        v_lines=v_lines,
        edge_preservation_score=rec.edge_preservation_score,
        status=rec.status,
    )


def process_single_image(
    input_record: EnhancedInputRecord,
    settings: EnhancementSettings,
    *,
    stage: str = "all",
    dry_run: bool = False,
) -> Tuple[
    EnhancementRecord,
    Optional[NormalizedImageBundle],
    Optional[GridDetectionResult],
    Optional[EnhancementQualityMetrics],
    Optional[Dict[str, Any]],
]:
    """Execute Module 2 stages on one validated Module 1 input record."""

    loaded = load_input_record(input_record, settings) if input_record.image is None else input_record
    paths = _output_paths(loaded, settings)

    if not loaded.valid or loaded.image is None:
        err_rec = EnhancementRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_path=str(loaded.source_path),
            status="error",
            width=loaded.width,
            height=loaded.height,
            pixels_per_inch=loaded.pixels_per_inch,
            microns_per_pixel=loaded.microns_per_pixel,
            calibration_status=loaded.calibration_status,
            low_resolution_warning=loaded.low_resolution_warning,
            dimensions_retained=False,
            reasons=[loaded.error or "invalid_input"],
        )
        return err_rec, None, None, None, None

    orig_bgr = loaded.image

    # Stage 2.2: Illumination normalization
    illum_res = normalize_illumination(orig_bgr, settings.illumination)
    if stage == "illumination":
        if not dry_run:
            atomic_write_image(paths["illumination"], illum_res.image)
        rec = EnhancementRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_path=str(loaded.source_path),
            output_path="" if dry_run else str(paths["illumination"]),
            status="accepted",
            width=loaded.width,
            height=loaded.height,
            pixels_per_inch=loaded.pixels_per_inch,
            microns_per_pixel=loaded.microns_per_pixel,
            calibration_status=loaded.calibration_status,
            low_resolution_warning=loaded.low_resolution_warning,
            illumination_method=illum_res.method,
            notes="stage=illumination",
        )
        return rec, None, None, None, None

    # Stage 2.3: Conservative denoising
    denoise_res = denoise_image(illum_res.image, settings.denoising)
    if stage == "denoising":
        if not dry_run:
            atomic_write_image(paths["denoised"], denoise_res.image)
        rec = EnhancementRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_path=str(loaded.source_path),
            output_path="" if dry_run else str(paths["denoised"]),
            status="accepted",
            width=loaded.width,
            height=loaded.height,
            pixels_per_inch=loaded.pixels_per_inch,
            microns_per_pixel=loaded.microns_per_pixel,
            calibration_status=loaded.calibration_status,
            low_resolution_warning=loaded.low_resolution_warning,
            illumination_method=illum_res.method,
            denoising_method=denoise_res.method,
            notes="stage=denoising",
        )
        return rec, None, None, None, None

    # Stage 2.4: Contrast enhancement
    contrast_res = enhance_contrast(denoise_res.image, settings.contrast)
    if stage == "contrast":
        if not dry_run:
            atomic_write_image(paths["contrast"], contrast_res.image_bgr)
            if contrast_res.image_gray is not None:
                atomic_write_image(paths["contrast_gray"], contrast_res.image_gray)
        rec = EnhancementRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_path=str(loaded.source_path),
            output_path="" if dry_run else str(paths["contrast"]),
            status="accepted",
            width=loaded.width,
            height=loaded.height,
            pixels_per_inch=loaded.pixels_per_inch,
            microns_per_pixel=loaded.microns_per_pixel,
            calibration_status=loaded.calibration_status,
            low_resolution_warning=loaded.low_resolution_warning,
            illumination_method=illum_res.method,
            denoising_method=denoise_res.method,
            contrast_method=contrast_res.method,
            notes="stage=contrast",
        )
        return rec, None, None, None, None

    # Stage 2.5: Grid detection
    grid_res = detect_grid(contrast_res.image_bgr, settings.grid_detection, record=loaded)
    if stage == "grid-detection":
        if not dry_run:
            if settings.normalization.save_grid_masks:
                atomic_write_image(paths["grid_mask"], grid_res.combined_mask)
            if settings.normalization.save_debug_visuals:
                overlay = render_grid_debug_overlay(contrast_res.image_bgr, grid_res)
                atomic_write_image(paths["debug_grid"], overlay)
        rec = EnhancementRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_path=str(loaded.source_path),
            grid_mask_path="" if dry_run else str(paths["grid_mask"]),
            debug_grid_path="" if dry_run else str(paths["debug_grid"]),
            status="review" if grid_res.overall_confidence < settings.quality.min_grid_confidence else "accepted",
            width=loaded.width,
            height=loaded.height,
            pixels_per_inch=loaded.pixels_per_inch,
            microns_per_pixel=loaded.microns_per_pixel,
            calibration_status=loaded.calibration_status,
            low_resolution_warning=loaded.low_resolution_warning,
            illumination_method=illum_res.method,
            denoising_method=denoise_res.method,
            contrast_method=contrast_res.method,
            grid_confidence=grid_res.overall_confidence,
            grid_coverage=grid_res.coverage_fraction,
            notes=grid_res.notes or "stage=grid-detection",
        )
        return rec, None, grid_res, None, None

    # Stage 2.6: Grid suppression
    supp_res = suppress_grid(contrast_res.image_bgr, grid_res, settings.grid_suppression)

    # Stage 2.7: Standardized bundle
    bundle = build_normalized_bundle(
        loaded,
        orig_bgr,
        illum_res,
        denoise_res,
        contrast_res,
        grid_res,
        supp_res,
        settings=settings,
    )

    # Stage 2.8: Quality assessment
    q_metrics = evaluate_enhancement_quality(
        loaded,
        bundle,
        grid_res,
        supp_res,
        settings.quality,
        reference_bgr=contrast_res.image_bgr,
    )

    if not dry_run:
        jpeg_q = int(settings.encoding.jpeg_quality)
        atomic_write_image(paths["final"], bundle.segmentation_ready, jpeg_quality=jpeg_q)
        if settings.grid_suppression.preserve_minimal_enhanced:
            atomic_write_image(paths["minimal_enhanced"], supp_res.minimal_enhanced_image, jpeg_quality=jpeg_q)
        if settings.normalization.save_intermediate_stages:
            atomic_write_image(paths["illumination"], bundle.illumination_corrected, jpeg_quality=jpeg_q)
            atomic_write_image(paths["denoised"], bundle.denoised, jpeg_quality=jpeg_q)
            atomic_write_image(paths["contrast"], bundle.contrast_enhanced, jpeg_quality=jpeg_q)
            if bundle.contrast_gray is not None:
                atomic_write_image(paths["contrast_gray"], bundle.contrast_gray, jpeg_quality=jpeg_q)
        if settings.normalization.save_grid_masks:
            atomic_write_image(paths["grid_mask"], bundle.grid_mask)
            atomic_write_image(paths["grid_h"], grid_res.horizontal_mask)
            atomic_write_image(paths["grid_v"], grid_res.vertical_mask)
        overlay: Optional[np.ndarray] = None
        if settings.normalization.save_debug_visuals or settings.normalization.save_comparisons:
            overlay = render_grid_debug_overlay(bundle.contrast_enhanced, grid_res)
            if overlay.shape[1] > 1400:
                sc = 1400.0 / float(overlay.shape[1])
                overlay = cv2.resize(
                    overlay,
                    (1400, max(1, int(round(overlay.shape[0] * sc)))),
                    interpolation=cv2.INTER_AREA,
                )
        if settings.normalization.save_debug_visuals and overlay is not None:
            atomic_write_image(paths["debug_grid"], overlay)
            mask_pair = np.hstack([grid_res.combined_mask, grid_res.particle_protection_mask])
            if mask_pair.shape[1] > 1600:
                sc = 1600.0 / float(mask_pair.shape[1])
                mask_pair = cv2.resize(mask_pair, (1600, max(1, int(round(mask_pair.shape[0] * sc)))), interpolation=cv2.INTER_NEAREST)
            atomic_write_image(paths["debug_mask"], mask_pair)
            supp_diff = render_suppression_debug_overlay(
                bundle.contrast_enhanced, bundle.grid_suppressed, supp_res
            )
            atomic_write_image(paths["debug_suppression"], supp_diff)
        if settings.normalization.save_comparisons:
            comp_img = render_per_image_comparison_sheet(
                loaded, bundle, grid_res, q_metrics, grid_overlay=overlay
            )
            atomic_write_image(paths["comparison"], comp_img)

    rec = EnhancementRecord(
        image_id=loaded.image_id,
        category=loaded.category_name,
        category_id=loaded.category_id,
        size_microns=loaded.size_microns,
        filename=loaded.filename,
        source_path=str(loaded.source_path),
        output_path="" if dry_run else str(paths["final"]),
        minimal_enhanced_path="" if dry_run else str(paths["minimal_enhanced"]),
        grid_mask_path="" if dry_run else str(paths["grid_mask"]),
        comparison_path="" if dry_run else str(paths["comparison"]),
        debug_grid_path="" if dry_run else str(paths["debug_grid"]),
        debug_suppression_path="" if dry_run else str(paths["debug_suppression"]),
        status=q_metrics.status,
        width=loaded.width,
        height=loaded.height,
        pixels_per_inch=loaded.pixels_per_inch,
        microns_per_pixel=loaded.microns_per_pixel,
        calibration_status=loaded.calibration_status,
        low_resolution_warning=loaded.low_resolution_warning,
        illumination_method=illum_res.method,
        denoising_method=denoise_res.method,
        contrast_method=contrast_res.method,
        suppression_method=supp_res.method,
        grid_confidence=q_metrics.grid_mask_confidence,
        grid_coverage=q_metrics.estimated_grid_coverage,
        grid_residual_intensity=q_metrics.grid_line_residual_intensity,
        horizontal_residual=q_metrics.horizontal_line_residual,
        vertical_residual=q_metrics.vertical_line_residual,
        percent_image_modified=q_metrics.percent_image_modified,
        edge_preservation_score=q_metrics.edge_preservation_score,
        gradient_retention=q_metrics.gradient_magnitude_retention,
        local_contrast_retention=q_metrics.local_contrast_retention,
        laplacian_retention=q_metrics.laplacian_variance_retention,
        non_grid_ssim=q_metrics.non_grid_ssim,
        dimensions_retained=q_metrics.dimensions_retained,
        reasons=list(q_metrics.reasons),
        notes=grid_res.notes,
    )

    extra = {
        "hough_h_segments": int(grid_res.approach_scores.get("hough", {}).get("h_segments", 0)),
        "hough_v_segments": int(grid_res.approach_scores.get("hough", {}).get("v_segments", 0)),
        "protected_fraction": float(supp_res.protected_fraction),
        "modified_fraction": float(supp_res.modified_fraction),
        "h_lines": len(grid_res.horizontal_positions),
        "v_lines": len(grid_res.vertical_positions),
        "quality_metrics": q_metrics.as_dict(),
        "grid_overlay": None if dry_run else overlay,
    }
    return rec, bundle, grid_res, q_metrics, extra


def _write_reports(
    settings: EnhancementSettings,
    summary: EnhancementBatchSummary,
    quality_rows: Sequence[Dict[str, Any]],
    grid_rows: Sequence[Dict[str, Any]],
) -> None:
    manifest_rows = [_record_to_csv_row(r) for r in summary.records]
    atomic_write_csv(
        settings.manifests_path / "enhancement_manifest.csv",
        MANIFEST_FIELDNAMES,
        manifest_rows,
    )
    atomic_write_json(settings.reports_path / "summary.json", summary.as_dict())
    if quality_rows:
        atomic_write_csv(
            settings.reports_path / "quality_report.csv",
            QUALITY_REPORT_FIELDNAMES,
            quality_rows,
        )
    if grid_rows:
        atomic_write_csv(
            settings.reports_path / "grid_detection_report.csv",
            GRID_REPORT_FIELDNAMES,
            grid_rows,
        )

    cat_summary: Dict[str, Dict[str, Any]] = {}
    for cat in settings.categories:
        cat_recs = [r for r in summary.records if r.category == cat]
        if not cat_recs:
            continue
        cat_summary[cat] = {
            "total": len(cat_recs),
            "accepted": sum(1 for r in cat_recs if r.status == "accepted"),
            "review": sum(1 for r in cat_recs if r.status == "review"),
            "rejected": sum(1 for r in cat_recs if r.status == "rejected"),
            "errors": sum(1 for r in cat_recs if r.status == "error"),
            "mean_microns_per_pixel": round(
                float(np.mean([r.microns_per_pixel for r in cat_recs])), 4
            ),
            "mean_grid_confidence": round(
                float(np.mean([r.grid_confidence for r in cat_recs])), 4
            ),
            "mean_edge_preservation": round(
                float(np.mean([r.edge_preservation_score for r in cat_recs])), 4
            ),
            "mean_non_grid_ssim": round(
                float(np.mean([r.non_grid_ssim for r in cat_recs])), 4
            ),
            "mean_modified_fraction": round(
                float(np.mean([r.percent_image_modified for r in cat_recs])), 4
            ),
        }
    atomic_write_json(
        settings.reports_path / "category_summary.json",
        {
            "stage": summary.stage,
            "total": summary.total,
            "categories": cat_summary,
            "calibration_note": (
                "Scale calibration (~68.83 um/px median; 63.44-145.90 um/px across crops) is "
                "preserved from Module 1. Image enhancement cannot synthetically recover optical "
                "sub-pixel detail below ~1 px (~69 um) for 53 um fine grains."
            ),
        },
    )


def run_enhancement_batch(
    settings: Optional[EnhancementSettings] = None,
    *,
    stage: str = "all",
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    image_name: Optional[str] = None,
    dry_run: bool = False,
    resume: Optional[bool] = None,
    workers: int = 4,
) -> EnhancementBatchSummary:
    """Run Module 2 across discovered Module 1 crops with checkpointing & reports."""

    cfg = settings or load_enhancement_settings()
    if stage not in STAGE_CHOICES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {STAGE_CHOICES}")

    use_resume = cfg.batch.resume_skip_existing if resume is None else bool(resume)
    existing_map = (
        _load_existing_manifest(cfg.manifests_path / "enhancement_manifest.csv")
        if use_resume and not dry_run
        else {}
    )
    existing_quality_map = (
        _load_existing_csv_map(cfg.reports_path / "quality_report.csv")
        if use_resume and not dry_run
        else {}
    )
    existing_grid_map = (
        _load_existing_csv_map(cfg.reports_path / "grid_detection_report.csv")
        if use_resume and not dry_run
        else {}
    )

    inputs = discover_processed_inputs(
        cfg,
        categories=categories,
        limit=limit,
        image_name=image_name,
    )

    summary = EnhancementBatchSummary(stage=stage, dry_run=dry_run)
    quality_rows: List[Dict[str, Any]] = []
    grid_rows: List[Dict[str, Any]] = []

    by_cat_indices: Dict[str, List[int]] = {}
    for idx, inp in enumerate(inputs):
        by_cat_indices.setdefault(inp.category_name, []).append(idx)
    sheet_pick_indices: set[int] = set()
    max_samples = max(1, int(cfg.normalization.max_category_sheet_samples))
    for idxs in by_cat_indices.values():
        if len(idxs) <= max_samples:
            sheet_pick_indices.update(idxs)
        else:
            picks = np.linspace(0, len(idxs) - 1, max_samples, dtype=int)
            for p in picks:
                sheet_pick_indices.add(idxs[int(p)])

    cat_sheet_rows: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    checkpoint_n = max(1, int(cfg.batch.checkpoint_every))

    def _tally_record(rec: EnhancementRecord) -> None:
        summary.records.append(rec)
        summary.total += 1
        cat_bucket = summary.categories.setdefault(
            rec.category, {"total": 0, "accepted": 0, "review": 0, "rejected": 0, "errors": 0}
        )
        cat_bucket["total"] += 1
        if rec.status == "accepted":
            summary.accepted += 1
            cat_bucket["accepted"] += 1
        elif rec.status == "review":
            summary.review += 1
            cat_bucket["review"] += 1
        elif rec.status == "rejected":
            summary.rejected += 1
            cat_bucket["rejected"] += 1
        else:
            summary.errors += 1
            cat_bucket["errors"] += 1

    def _worker(idx_inp: Tuple[int, EnhancedInputRecord]) -> Tuple[
        int,
        EnhancementRecord,
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
        Optional[np.ndarray],
    ]:
        idx, inp = idx_inp
        rec, bundle, grid_res, q_metrics, extra = process_single_image(
            inp,
            cfg,
            stage=stage,
            dry_run=dry_run,
        )
        q_row: Optional[Dict[str, Any]] = None
        if q_metrics is not None:
            q_row = q_metrics.as_dict()
            q_row["image_id"] = rec.image_id
            q_row["category"] = rec.category
            q_row["filename"] = rec.filename
            q_row["reasons"] = "; ".join(q_metrics.reasons)

        g_row: Optional[Dict[str, Any]] = None
        if grid_res is not None:
            g_row = {
                "image_id": rec.image_id,
                "category": rec.category,
                "filename": rec.filename,
                "width": rec.width,
                "height": rec.height,
                "horizontal_lines": len(grid_res.horizontal_positions),
                "vertical_lines": len(grid_res.vertical_positions),
                "overall_confidence": round(float(grid_res.overall_confidence), 4),
                "coverage_fraction": round(float(grid_res.coverage_fraction), 6),
                "h_segments_hough": int(extra["hough_h_segments"]) if extra else 0,
                "v_segments_hough": int(extra["hough_v_segments"]) if extra else 0,
                "protected_fraction": round(float(extra["protected_fraction"]), 4) if extra else 0.0,
                "modified_fraction": round(float(extra["modified_fraction"]), 4) if extra else 0.0,
                "notes": grid_res.notes,
            }

        row_thumb: Optional[np.ndarray] = None
        if (
            idx in sheet_pick_indices
            and cfg.normalization.save_comparisons
            and bundle is not None
            and grid_res is not None
            and q_metrics is not None
        ):
            row_thumb = render_category_sample_row(
                inp,
                bundle,
                grid_res,
                q_metrics,
                grid_overlay=extra.get("grid_overlay") if extra else None,
            )

        # Drop large intermediate image arrays immediately.
        if extra is not None:
            extra.pop("grid_overlay", None)
        inp.image = None
        return idx, rec, q_row, g_row, row_thumb

    pending: List[Tuple[int, EnhancedInputRecord]] = []
    resumed_results: Dict[int, EnhancementRecord] = {}
    resumed_inputs: Dict[int, EnhancedInputRecord] = {}
    for idx, inp in enumerate(inputs):
        key = (inp.category_name, inp.filename)
        out_paths = _output_paths(inp, cfg)
        if (
            use_resume
            and stage in {"all", "quality"}
            and key in existing_map
            and out_paths["final"].is_file()
        ):
            resumed_results[idx] = existing_map[key]
            resumed_inputs[idx] = inp
        else:
            pending.append((idx, inp))

    ordered_results: Dict[
        int,
        Tuple[
            EnhancementRecord,
            Optional[Dict[str, Any]],
            Optional[Dict[str, Any]],
            Optional[np.ndarray],
        ],
    ] = {}
    for idx, rec in resumed_results.items():
        key = (rec.category, rec.filename)
        q_row = existing_quality_map.get(key) or _fallback_quality_row(rec)
        g_row = existing_grid_map.get(key)
        row_thumb: Optional[np.ndarray] = None
        if idx in sheet_pick_indices and cfg.normalization.save_comparisons:
            row_thumb = _build_resumed_sample_row(rec, resumed_inputs[idx], g_row)
        ordered_results[idx] = (rec, q_row, g_row, row_thumb)

    n_workers = max(1, min(int(workers), max(1, len(pending))))
    completed_count = len(resumed_results)
    if n_workers == 1:
        for item in pending:
            idx, rec, q_row, g_row, row_thumb = _worker(item)
            ordered_results[idx] = (rec, q_row, g_row, row_thumb)
            completed_count += 1
            if not dry_run and completed_count % checkpoint_n == 0:
                _flush_partial(
                    cfg, stage, dry_run, ordered_results, checkpoint_only=True
                )
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker, item) for item in pending]
            for fut in as_completed(futs):
                idx, rec, q_row, g_row, row_thumb = fut.result()
                ordered_results[idx] = (rec, q_row, g_row, row_thumb)
                completed_count += 1
                if not dry_run and completed_count % checkpoint_n == 0:
                    _flush_partial(
                        cfg, stage, dry_run, ordered_results, checkpoint_only=True
                    )

    for idx in sorted(ordered_results.keys()):
        rec, q_row, g_row, row_thumb = ordered_results[idx]
        _tally_record(rec)
        if q_row is not None:
            quality_rows.append(q_row)
        if g_row is not None:
            grid_rows.append(g_row)
        if row_thumb is not None:
            cat_sheet_rows.setdefault(rec.category, []).append((idx, row_thumb))

    if not dry_run:
        _write_reports(cfg, summary, quality_rows, grid_rows)
        if cfg.normalization.save_comparisons and stage in {"all", "quality"}:
            for cat, indexed_rows in cat_sheet_rows.items():
                rows_sorted = [r for _, r in sorted(indexed_rows, key=lambda pair: pair[0])]
                sheet = assemble_category_comparison_sheet(cat, rows_sorted)
                atomic_write_image(
                    cfg.debug_path / "comparisons" / f"category_{_cat_slug(cat)}_comparison.png",
                    sheet,
                )

    return summary


def _flush_partial(
    cfg: EnhancementSettings,
    stage: str,
    dry_run: bool,
    ordered_results: Dict[
        int,
        Tuple[
            EnhancementRecord,
            Optional[Dict[str, Any]],
            Optional[Dict[str, Any]],
            Optional[np.ndarray],
        ],
    ],
    *,
    checkpoint_only: bool = True,
) -> None:
    part_summary = EnhancementBatchSummary(stage=stage, dry_run=dry_run)
    q_rows: List[Dict[str, Any]] = []
    g_rows: List[Dict[str, Any]] = []
    for idx in sorted(ordered_results.keys()):
        rec, q_row, g_row, _ = ordered_results[idx]
        part_summary.records.append(rec)
        part_summary.total += 1
        cat_bucket = part_summary.categories.setdefault(
            rec.category, {"total": 0, "accepted": 0, "review": 0, "rejected": 0, "errors": 0}
        )
        cat_bucket["total"] += 1
        if rec.status == "accepted":
            part_summary.accepted += 1
            cat_bucket["accepted"] += 1
        elif rec.status == "review":
            part_summary.review += 1
            cat_bucket["review"] += 1
        elif rec.status == "rejected":
            part_summary.rejected += 1
            cat_bucket["rejected"] += 1
        else:
            part_summary.errors += 1
            cat_bucket["errors"] += 1
        if q_row is not None:
            q_rows.append(q_row)
        if g_row is not None:
            g_rows.append(g_row)
    _write_reports(cfg, part_summary, q_rows, g_rows)
    if checkpoint_only:
        print(
            f"[checkpoint] processed={part_summary.total} accepted={part_summary.accepted} "
            f"review={part_summary.review} rejected={part_summary.rejected} errors={part_summary.errors}",
            flush=True,
        )


def print_enhancement_summary(summary: EnhancementBatchSummary) -> None:
    print(
        f"Module 2 ({summary.stage}, dry_run={summary.dry_run}): "
        f"total={summary.total} accepted={summary.accepted} "
        f"review={summary.review} rejected={summary.rejected} errors={summary.errors}"
    )
    for cat, counts in sorted(summary.categories.items()):
        print(
            f"  {cat:8s} total={counts['total']:3d} accepted={counts['accepted']:3d} "
            f"review={counts['review']:3d} rejected={counts['rejected']:3d} errors={counts['errors']:3d}"
        )


__all__ = [
    "GRID_REPORT_FIELDNAMES",
    "MANIFEST_FIELDNAMES",
    "QUALITY_REPORT_FIELDNAMES",
    "STAGE_CHOICES",
    "print_enhancement_summary",
    "process_single_image",
    "run_enhancement_batch",
]
