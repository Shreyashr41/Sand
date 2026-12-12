"""SandVision Module 3 — Checkpointed segmentation pipeline and reporting."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.image_loader import load_image

from .adaptive_segmentation import segment_adaptive_gaussian, segment_adaptive_mean
from .background_analysis import estimate_local_background, segment_illumination_aware
from .color_analysis import analyze_sample_colors, segment_color_based
from .config import SegmentationSettings, load_segmentation_settings
from .image_loader import (
    atomic_write_csv,
    atomic_write_image,
    atomic_write_json,
    discover_accepted_module2_inputs,
    load_segmentation_input,
)
from .mask_refinement import refine_segmentation_mask
from .metrics import compute_proxy_metrics, evaluate_against_ground_truth
from .models import (
    CandidateMaskResult,
    SegmentationBatchSummary,
    SegmentationInputRecord,
    SegmentationRecord,
    SegmenterRegistry,
)
from .quality import evaluate_and_select_candidates
from .thresholding import (
    segment_auto_threshold,
    segment_fixed,
    segment_otsu,
)
from .visualization import (
    assemble_category_comparison_sheet,
    render_background_visualization,
    render_candidate_comparison,
    render_category_sample_row,
    render_foreground_overlay,
    render_per_image_comparison_sheet,
)

ALL_CANDIDATE_METHODS: Tuple[str, ...] = (
    "otsu",
    "fixed",
    "auto_threshold",
    "adaptive_mean",
    "adaptive_gaussian",
    "color",
    "illumination_aware",
)

MANIFEST_FIELDNAMES: Tuple[str, ...] = (
    "image_id",
    "category",
    "category_id",
    "size_microns",
    "filename",
    "source_enhanced_path",
    "source_crop_path",
    "minimal_enhanced_path",
    "grid_mask_path",
    "output_mask_path",
    "raw_mask_path",
    "refined_mask_path",
    "overlay_path",
    "background_vis_path",
    "candidate_vis_path",
    "comparison_path",
    "debug_path",
    "status",
    "selected_method",
    "selected_method_params",
    "width",
    "height",
    "dimensions_preserved",
    "pixels_per_inch",
    "microns_per_pixel",
    "calibration_status",
    "low_resolution_warning",
    "foreground_percentage",
    "background_percentage",
    "connected_component_count",
    "component_area_min",
    "component_area_median",
    "component_area_p95",
    "component_area_max",
    "boundary_to_area_ratio",
    "mask_density",
    "hole_count",
    "noise_estimate",
    "background_contamination",
    "boundary_edge_alignment",
    "grid_region_overlap",
    "grid_preserved_fraction",
    "grid_uncertain_fraction",
    "grid_damage_warning",
    "method_disagreement",
    "composite_proxy_score",
    "invalid_pixel_count",
    "processing_time_ms",
    "min_component_area_px",
    "removed_small_components",
    "filled_holes_count",
    "ground_truth_available",
    "iou",
    "dice",
    "precision",
    "recall",
    "metric_kind",
    "processing_history",
    "warnings",
    "reasons",
)

REVIEW_FIELDNAMES: Tuple[str, ...] = (
    "image_id",
    "category",
    "filename",
    "status",
    "source_enhanced_path",
    "candidate_vis_path",
    "debug_path",
    "reasons",
    "warnings",
)


def _cat_slug(category: str) -> str:
    return category.replace(" ", "_")


def expand_requested_methods(
    methods: Optional[Sequence[str]],
    settings: SegmentationSettings,
) -> List[str]:
    """Expand CLI/API method aliases (`otsu`, `adaptive`, `color`, `all`, etc.)."""

    if not methods:
        return list(settings.selection.enabled_methods)

    expanded: List[str] = []
    for item in methods:
        for raw in str(item).split(","):
            token = raw.strip().lower()
            if not token:
                continue
            if token == "all":
                for m in settings.selection.enabled_methods:
                    if m not in expanded:
                        expanded.append(m)
            elif token == "global":
                for m in ("otsu", "fixed", "auto_threshold"):
                    if m not in expanded:
                        expanded.append(m)
            elif token == "adaptive":
                for m in ("adaptive_mean", "adaptive_gaussian"):
                    if m not in expanded:
                        expanded.append(m)
            elif token == "auto":
                if "auto_threshold" not in expanded:
                    expanded.append("auto_threshold")
            else:
                if token not in expanded:
                    expanded.append(token)
    return expanded or list(settings.selection.enabled_methods)


def _output_paths(
    record: SegmentationInputRecord,
    settings: SegmentationSettings,
) -> Dict[str, Path]:
    stem = Path(record.filename).stem
    cat = record.category_name
    ext = settings.outputs.mask_format
    if not ext.startswith("."):
        ext = f".{ext}"

    return {
        "final_mask": settings.segmented_path / cat / f"{stem}{ext}",
        "raw_mask": settings.masks_path / cat / f"{stem}_raw_mask{ext}",
        "refined_mask": settings.refined_masks_path / cat / f"{stem}_refined_mask{ext}",
        "overlay": settings.overlays_path / cat / f"{stem}_overlay.png",
        "background": settings.background_path / cat / f"{stem}_background.png",
        "candidates": settings.candidates_path / cat / f"{stem}_candidates.png",
        "comparison": settings.comparisons_path / cat / f"{stem}_comparison.png",
        "debug_thresholding": settings.debug_path / "thresholding" / cat / f"{stem}_thresholding.png",
        "debug_morphology": settings.debug_path / "morphology" / cat / f"{stem}_morphology.png",
        "debug_color": settings.debug_path / "color_analysis" / cat / f"{stem}_color.json",
        "debug_failure": settings.debug_path / "failures" / cat / f"{stem}_failure.png",
    }


def _record_to_csv_row(rec: SegmentationRecord) -> Dict[str, Any]:
    d = rec.as_dict()
    d["processing_history"] = "; ".join(rec.processing_history)
    d["warnings"] = "; ".join(rec.warnings)
    d["reasons"] = "; ".join(rec.reasons)
    return d


def _load_existing_manifest(manifest_path: Path) -> Dict[Tuple[str, str], SegmentationRecord]:
    if not manifest_path.is_file():
        return {}
    existing: Dict[Tuple[str, str], SegmentationRecord] = {}
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                cat = str(row.get("category") or "").strip()
                fn = str(row.get("filename") or "").strip()
                if not (cat and fn):
                    continue
                existing[(cat, fn)] = SegmentationRecord(
                    image_id=str(row.get("image_id") or ""),
                    category=cat,
                    category_id=int(float(row.get("category_id") or -1)),
                    size_microns=int(float(row["size_microns"])) if row.get("size_microns") else None,
                    filename=fn,
                    source_enhanced_path=str(row.get("source_enhanced_path") or ""),
                    source_crop_path=str(row.get("source_crop_path") or ""),
                    minimal_enhanced_path=str(row.get("minimal_enhanced_path") or ""),
                    grid_mask_path=str(row.get("grid_mask_path") or ""),
                    output_mask_path=str(row.get("output_mask_path") or ""),
                    raw_mask_path=str(row.get("raw_mask_path") or ""),
                    refined_mask_path=str(row.get("refined_mask_path") or ""),
                    overlay_path=str(row.get("overlay_path") or ""),
                    background_vis_path=str(row.get("background_vis_path") or ""),
                    candidate_vis_path=str(row.get("candidate_vis_path") or ""),
                    comparison_path=str(row.get("comparison_path") or ""),
                    debug_path=str(row.get("debug_path") or ""),
                    status=str(row.get("status") or "accepted"),
                    selected_method=str(row.get("selected_method") or ""),
                    selected_method_params=str(row.get("selected_method_params") or ""),
                    width=int(float(row.get("width") or 0)),
                    height=int(float(row.get("height") or 0)),
                    dimensions_preserved=str(row.get("dimensions_preserved") or "true").lower() == "true",
                    pixels_per_inch=float(row.get("pixels_per_inch") or 0.0),
                    microns_per_pixel=float(row.get("microns_per_pixel") or 0.0),
                    calibration_status=str(row.get("calibration_status") or ""),
                    low_resolution_warning=str(row.get("low_resolution_warning") or "").lower() == "true",
                    foreground_percentage=float(row.get("foreground_percentage") or 0.0),
                    background_percentage=float(row.get("background_percentage") or 100.0),
                    connected_component_count=int(float(row.get("connected_component_count") or 0)),
                    component_area_min=int(float(row.get("component_area_min") or 0)),
                    component_area_median=float(row.get("component_area_median") or 0.0),
                    component_area_p95=float(row.get("component_area_p95") or 0.0),
                    component_area_max=int(float(row.get("component_area_max") or 0)),
                    boundary_to_area_ratio=float(row.get("boundary_to_area_ratio") or 0.0),
                    mask_density=float(row.get("mask_density") or 0.0),
                    hole_count=int(float(row.get("hole_count") or 0)),
                    noise_estimate=float(row.get("noise_estimate") or 0.0),
                    background_contamination=float(row.get("background_contamination") or 0.0),
                    boundary_edge_alignment=float(row.get("boundary_edge_alignment") or 0.0),
                    grid_region_overlap=float(row.get("grid_region_overlap") or 0.0),
                    grid_preserved_fraction=float(row.get("grid_preserved_fraction") or 0.0),
                    grid_uncertain_fraction=float(row.get("grid_uncertain_fraction") or 0.0),
                    grid_damage_warning=str(row.get("grid_damage_warning") or "").lower() == "true",
                    method_disagreement=float(row.get("method_disagreement") or 0.0),
                    composite_proxy_score=float(row.get("composite_proxy_score") or 0.0),
                    invalid_pixel_count=int(float(row.get("invalid_pixel_count") or 0)),
                    processing_time_ms=float(row.get("processing_time_ms") or 0.0),
                    min_component_area_px=int(float(row.get("min_component_area_px") or 1)),
                    removed_small_components=int(float(row.get("removed_small_components") or 0)),
                    filled_holes_count=int(float(row.get("filled_holes_count") or 0)),
                    ground_truth_available=str(row.get("ground_truth_available") or "").lower() == "true",
                    metric_kind=str(row.get("metric_kind") or "proxy_no_ground_truth"),
                    processing_history=[p.strip() for p in str(row.get("processing_history") or "").split(";") if p.strip()],
                    warnings=[w.strip() for w in str(row.get("warnings") or "").split(";") if w.strip()],
                    reasons=[r.strip() for r in str(row.get("reasons") or "").split(";") if r.strip()],
                )
    except Exception:
        return {}
    return existing


def _run_candidate_methods(
    image_bgr: np.ndarray,
    record: SegmentationInputRecord,
    methods: Sequence[str],
    settings: SegmentationSettings,
    bg_estimate: Any,
    registry: Optional[SegmenterRegistry] = None,
) -> List[CandidateMaskResult]:
    candidates: List[CandidateMaskResult] = []
    for method in methods:
        if method == "otsu":
            candidates.append(segment_otsu(image_bgr, settings.thresholding))
        elif method == "fixed":
            candidates.append(segment_fixed(image_bgr, settings.thresholding))
        elif method == "auto_threshold":
            candidates.append(segment_auto_threshold(image_bgr, settings.thresholding))
        elif method == "adaptive_mean":
            candidates.append(segment_adaptive_mean(image_bgr, settings.adaptive))
        elif method == "adaptive_gaussian":
            candidates.append(segment_adaptive_gaussian(image_bgr, settings.adaptive))
        elif method == "color":
            candidates.append(segment_color_based(image_bgr, settings.color))
        elif method == "illumination_aware":
            cand, _ = segment_illumination_aware(
                image_bgr,
                settings.illumination_aware,
                minimal_enhanced_bgr=record.minimal_enhanced_image,
                grid_mask=record.grid_mask,
                background_estimate=bg_estimate,
            )
            candidates.append(cand)
        elif registry is not None and registry.get(method) is not None:
            plugin = registry.get(method)
            assert plugin is not None
            candidates.append(
                plugin.segment(
                    image_bgr,
                    record=record,
                    background_estimate=bg_estimate,
                )
            )
        else:
            record.warnings = sorted(set(record.warnings + [f"unknown_method:{method}"]))
    return candidates


def segment_single_image(
    record: SegmentationInputRecord,
    settings: SegmentationSettings,
    *,
    methods: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    save_debug: bool = False,
    registry: Optional[SegmenterRegistry] = None,
    ground_truth_mask: Optional[np.ndarray] = None,
) -> Tuple[SegmentationRecord, Optional[np.ndarray], Dict[str, Any]]:
    """Run all Module 3 segmentation, selection, refinement, and output steps on one image."""

    loaded = load_segmentation_input(record)
    if not loaded.valid or loaded.enhanced_image is None:
        rec = SegmentationRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_enhanced_path=str(loaded.enhanced_path),
            source_crop_path=str(loaded.original_crop_path or ""),
            status="error",
            processing_history=list(loaded.processing_history),
            warnings=list(loaded.warnings),
            reasons=[loaded.error or "invalid_input"],
        )
        return rec, None, {}

    img = loaded.enhanced_image
    h, w = img.shape[:2]
    paths = _output_paths(loaded, settings)
    active_methods = expand_requested_methods(methods, settings)

    # 1) Background estimation (used for illumination-aware candidate + cleanliness metrics).
    bg_est = estimate_local_background(
        img, settings.illumination_aware, grid_mask=loaded.grid_mask
    )

    # 2) Run configured candidate methods.
    candidates = _run_candidate_methods(
        img, loaded, active_methods, settings, bg_est, registry=registry
    )
    cand_map = {c.method_name: c for c in candidates}

    # 3) Evaluate candidates and select best balanced candidate (or flag manual review).
    selection = evaluate_and_select_candidates(
        img,
        candidates,
        category=loaded.category_name,
        bg_estimate=bg_est,
        grid_mask=loaded.grid_mask,
        sel_cfg=settings.selection,
        q_cfg=settings.quality,
    )

    total_time_ms = sum(c.processing_time_ms for c in candidates)
    debug_written_path = ""

    if selection.status != "accepted" or selection.selected_method is None:
        # Manual review: preserve candidates & failure visual; DO NOT write misleading final mask.
        cand_vis = render_candidate_comparison(img, candidates, selection, refinement=None)
        if not dry_run:
            if settings.outputs.save_candidates:
                atomic_write_image(paths["candidates"], cand_vis)
                for cand in candidates:
                    c_path = settings.candidates_path / loaded.category_name / f"{Path(loaded.filename).stem}_{cand.method_name}.png"
                    atomic_write_image(c_path, cand.mask)
            atomic_write_image(paths["debug_failure"], cand_vis)
            debug_written_path = str(paths["debug_failure"])

        rec = SegmentationRecord(
            image_id=loaded.image_id,
            category=loaded.category_name,
            category_id=loaded.category_id,
            size_microns=loaded.size_microns,
            filename=loaded.filename,
            source_enhanced_path=str(loaded.enhanced_path),
            source_crop_path=str(loaded.original_crop_path or ""),
            minimal_enhanced_path=str(loaded.minimal_enhanced_path or ""),
            grid_mask_path=str(loaded.grid_mask_path or ""),
            candidate_vis_path="" if dry_run else str(paths["candidates"]),
            debug_path=debug_written_path,
            status="review",
            selected_method="",
            width=w,
            height=h,
            dimensions_preserved=True,
            pixels_per_inch=loaded.pixels_per_inch,
            microns_per_pixel=loaded.microns_per_pixel,
            calibration_status=loaded.calibration_status,
            low_resolution_warning=loaded.low_resolution_warning,
            processing_time_ms=total_time_ms,
            processing_history=loaded.processing_history + ["module3_review"],
            warnings=list(loaded.warnings),
            reasons=list(selection.review_reasons),
        )
        return rec, None, {"selection": selection.as_dict(), "sample_row": None}

    selected_cand = cand_map[selection.selected_method]
    raw_mask = selected_cand.mask

    # 4) Grid-aware + category-aware morphological mask refinement.
    refinement = refine_segmentation_mask(
        img,
        raw_mask,
        category=loaded.category_name,
        grid_mask=loaded.grid_mask,
        morphology_cfg=settings.morphology,
        grid_cfg=settings.grid_awareness,
        bg_estimate=bg_est,
    )
    refined_mask = refinement.refined_mask
    dims_ok = bool(refined_mask.shape[:2] == (h, w) and raw_mask.shape[:2] == (h, w))

    # 5) Compute final reference-free proxy metrics on the refined mask (+ GT if supplied).
    other_masks = {k: c.mask for k, c in cand_map.items() if k != selection.selected_method}
    final_metrics = compute_proxy_metrics(
        img,
        refined_mask,
        bg_estimate=bg_est,
        grid_mask=loaded.grid_mask,
        other_masks=other_masks,
        processing_time_ms=total_time_ms,
    )
    if selection.selected_evaluation is not None:
        final_metrics.composite_proxy_score = selection.selected_evaluation.selection_score

    gt_eval = evaluate_against_ground_truth(refined_mask, ground_truth_mask)

    warnings = list(loaded.warnings)
    if refinement.grid_damage_warning:
        warnings.append("grid_interaction_damage_warning")
    if not dims_ok:
        warnings.append("dimension_mismatch")

    # 6) Save outputs atomically (unless dry_run).
    if not dry_run:
        atomic_write_image(paths["final_mask"], refined_mask)
        if settings.outputs.save_raw_masks:
            atomic_write_image(paths["raw_mask"], raw_mask)
        if settings.outputs.save_refined_masks:
            atomic_write_image(paths["refined_mask"], refined_mask)
        if settings.outputs.save_overlays:
            overlay = render_foreground_overlay(
                img,
                refined_mask,
                alpha=settings.outputs.overlay_alpha,
                uncertain_grid_mask=refinement.uncertain_grid_mask,
            )
            atomic_write_image(paths["overlay"], overlay)
            del overlay
        if settings.outputs.save_background_vis:
            bg_vis = render_background_visualization(img, refined_mask, bg_est)
            atomic_write_image(paths["background"], bg_vis)
            del bg_vis
        if settings.outputs.save_candidates:
            cand_vis = render_candidate_comparison(
                img, candidates, selection, refinement=refinement
            )
            atomic_write_image(paths["candidates"], cand_vis)
            del cand_vis
        if settings.outputs.save_comparisons:
            comp = render_per_image_comparison_sheet(
                loaded, img, raw_mask, refinement, selection, bg_estimate=bg_est
            )
            atomic_write_image(paths["comparison"], comp)
            del comp
        if save_debug or settings.outputs.save_debug:
            t_vis = render_candidate_comparison(img, candidates, selection, refinement=None)
            atomic_write_image(paths["debug_thresholding"], t_vis)
            del t_vis
            m_pair = np.hstack([raw_mask, refined_mask])
            if m_pair.shape[1] > settings.outputs.max_debug_preview_width:
                sc = float(settings.outputs.max_debug_preview_width) / float(m_pair.shape[1])
                m_pair = cv2.resize(
                    m_pair,
                    (settings.outputs.max_debug_preview_width, max(1, int(round(m_pair.shape[0] * sc)))),
                    interpolation=cv2.INTER_NEAREST,
                )
            atomic_write_image(paths["debug_morphology"], m_pair)
            del m_pair
            atomic_write_json(paths["debug_color"], analyze_sample_colors(img))
            debug_written_path = str(paths["debug_thresholding"])
    del other_masks, candidates, cand_map

    sample_row = None
    if not dry_run:
        sample_row = render_category_sample_row(
            img,
            refined_mask,
            loaded.filename,
            selection.selected_method,
            final_metrics.foreground_percentage,
        )

    rec = SegmentationRecord(
        image_id=loaded.image_id,
        category=loaded.category_name,
        category_id=loaded.category_id,
        size_microns=loaded.size_microns,
        filename=loaded.filename,
        source_enhanced_path=str(loaded.enhanced_path),
        source_crop_path=str(loaded.original_crop_path or ""),
        minimal_enhanced_path=str(loaded.minimal_enhanced_path or ""),
        grid_mask_path=str(loaded.grid_mask_path or ""),
        output_mask_path="" if dry_run else str(paths["final_mask"]),
        raw_mask_path="" if (dry_run or not settings.outputs.save_raw_masks) else str(paths["raw_mask"]),
        refined_mask_path="" if (dry_run or not settings.outputs.save_refined_masks) else str(paths["refined_mask"]),
        overlay_path="" if (dry_run or not settings.outputs.save_overlays) else str(paths["overlay"]),
        background_vis_path="" if (dry_run or not settings.outputs.save_background_vis) else str(paths["background"]),
        candidate_vis_path="" if (dry_run or not settings.outputs.save_candidates) else str(paths["candidates"]),
        comparison_path="" if (dry_run or not settings.outputs.save_comparisons) else str(paths["comparison"]),
        debug_path=debug_written_path,
        status="accepted" if dims_ok else "review",
        selected_method=selection.selected_method,
        selected_method_params=json.dumps(selected_cand.params, sort_keys=True),
        width=w,
        height=h,
        dimensions_preserved=dims_ok,
        pixels_per_inch=loaded.pixels_per_inch,
        microns_per_pixel=loaded.microns_per_pixel,
        calibration_status=loaded.calibration_status,
        low_resolution_warning=loaded.low_resolution_warning,
        foreground_percentage=final_metrics.foreground_percentage,
        background_percentage=final_metrics.background_percentage,
        connected_component_count=final_metrics.connected_component_count,
        component_area_min=final_metrics.component_area_min,
        component_area_median=final_metrics.component_area_median,
        component_area_p95=final_metrics.component_area_p95,
        component_area_max=final_metrics.component_area_max,
        boundary_to_area_ratio=final_metrics.boundary_to_area_ratio,
        mask_density=final_metrics.mask_density,
        hole_count=final_metrics.hole_count,
        noise_estimate=final_metrics.noise_estimate,
        background_contamination=final_metrics.background_contamination,
        boundary_edge_alignment=final_metrics.boundary_edge_alignment,
        grid_region_overlap=refinement.grid_overlap_fraction,
        grid_preserved_fraction=refinement.grid_preserved_fraction,
        grid_uncertain_fraction=refinement.grid_uncertain_fraction,
        grid_damage_warning=refinement.grid_damage_warning,
        method_disagreement=final_metrics.method_disagreement,
        composite_proxy_score=final_metrics.composite_proxy_score,
        invalid_pixel_count=final_metrics.invalid_pixel_count,
        processing_time_ms=final_metrics.processing_time_ms,
        min_component_area_px=refinement.min_component_area_px,
        removed_small_components=refinement.removed_small_components,
        filled_holes_count=refinement.filled_holes_count,
        ground_truth_available=gt_eval.ground_truth_available,
        iou=gt_eval.iou,
        dice=gt_eval.dice,
        precision=gt_eval.precision,
        recall=gt_eval.recall,
        metric_kind=final_metrics.metric_kind,
        processing_history=loaded.processing_history + [f"module3:{selection.selected_method}"],
        warnings=sorted(set(warnings)),
        reasons=[],
    )
    return rec, refined_mask, {"selection": selection.as_dict(), "sample_row": sample_row}


def _build_resumed_sample_row(
    rec: SegmentationRecord,
    settings: SegmentationSettings,
) -> Optional[np.ndarray]:
    enh_p = Path(rec.source_enhanced_path)
    mask_p = Path(rec.output_mask_path)
    if not (enh_p.is_file() and mask_p.is_file()):
        return None
    img = load_image(enh_p)
    mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None or img.shape[:2] != mask.shape[:2]:
        return None
    return render_category_sample_row(
        img,
        mask,
        rec.filename,
        rec.selected_method or "resumed",
        rec.foreground_percentage,
    )


def _write_reports(
    settings: SegmentationSettings,
    summary: SegmentationBatchSummary,
    method_evaluations: Sequence[Dict[str, Any]],
) -> None:
    manifest_rows = [_record_to_csv_row(r) for r in summary.records]
    atomic_write_csv(
        settings.manifests_path / "segmentation_manifest.csv",
        MANIFEST_FIELDNAMES,
        manifest_rows,
    )
    atomic_write_csv(
        settings.reports_path / "segmentation_report.csv",
        MANIFEST_FIELDNAMES,
        manifest_rows,
    )
    atomic_write_json(settings.reports_path / "summary.json", summary.as_dict())

    review_rows = [
        {
            "image_id": r.image_id,
            "category": r.category,
            "filename": r.filename,
            "status": r.status,
            "source_enhanced_path": r.source_enhanced_path,
            "candidate_vis_path": r.candidate_vis_path,
            "debug_path": r.debug_path,
            "reasons": "; ".join(r.reasons),
            "warnings": "; ".join(r.warnings),
        }
        for r in summary.records
        if r.status != "accepted"
    ]
    atomic_write_csv(
        settings.reports_path / "review_queue.csv",
        REVIEW_FIELDNAMES,
        review_rows,
    )

    cat_summary: Dict[str, Dict[str, Any]] = {}
    for cat in settings.categories:
        cat_recs = [r for r in summary.records if r.category == cat]
        if not cat_recs:
            continue
        acc_recs = [r for r in cat_recs if r.status == "accepted"]
        cat_summary[cat] = {
            "total": len(cat_recs),
            "accepted": len(acc_recs),
            "review": sum(1 for r in cat_recs if r.status == "review"),
            "errors": sum(1 for r in cat_recs if r.status == "error"),
            "min_component_area_px": int(
                settings.morphology.min_area_for_category(cat)
            ),
            "mean_foreground_percentage": round(
                float(np.mean([r.foreground_percentage for r in acc_recs])) if acc_recs else 0.0,
                4,
            ),
            "mean_connected_components": round(
                float(np.mean([r.connected_component_count for r in acc_recs])) if acc_recs else 0.0,
                2,
            ),
            "mean_composite_proxy_score": round(
                float(np.mean([r.composite_proxy_score for r in acc_recs])) if acc_recs else 0.0,
                4,
            ),
            "mean_grid_overlap": round(
                float(np.mean([r.grid_region_overlap for r in acc_recs])) if acc_recs else 0.0,
                4,
            ),
            "methods_selected": {
                m: sum(1 for r in acc_recs if r.selected_method == m)
                for m in sorted({r.selected_method for r in acc_recs if r.selected_method})
            },
        }
    atomic_write_json(
        settings.reports_path / "category_summary.json",
        {
            "total": summary.total,
            "metric_kind": "proxy_no_ground_truth",
            "note": (
                "All metrics are reference-free proxy metrics. Ground-truth accuracy "
                "(IoU/Dice/Precision/Recall) is unmeasured until Module 5 annotations."
            ),
            "categories": cat_summary,
        },
    )

    # Aggregate method comparison statistics across images evaluated in this run.
    per_method: Dict[str, Dict[str, Any]] = {}
    for entry in method_evaluations:
        sel = entry.get("selection") or {}
        for ev in sel.get("evaluations") or []:
            mname = ev["method_name"]
            bucket = per_method.setdefault(
                mname,
                {
                    "evaluated_count": 0,
                    "passed_count": 0,
                    "selected_count": 0,
                    "scores": [],
                    "fg_pcts": [],
                    "bg_contams": [],
                    "edge_aligns": [],
                    "times_ms": [],
                },
            )
            bucket["evaluated_count"] += 1
            if ev.get("passed_quality"):
                bucket["passed_count"] += 1
            if sel.get("selected_method") == mname:
                bucket["selected_count"] += 1
            m = ev.get("metrics") or {}
            bucket["scores"].append(float(ev.get("selection_score", 0.0)))
            bucket["fg_pcts"].append(float(m.get("foreground_percentage", 0.0)))
            bucket["bg_contams"].append(float(m.get("background_contamination", 0.0)))
            bucket["edge_aligns"].append(float(m.get("boundary_edge_alignment", 0.0)))
            bucket["times_ms"].append(float(m.get("processing_time_ms", 0.0)))

    method_comp_out: Dict[str, Dict[str, Any]] = {}
    for mname, b in sorted(per_method.items()):
        method_comp_out[mname] = {
            "evaluated_count": b["evaluated_count"],
            "passed_count": b["passed_count"],
            "selected_count": b["selected_count"],
            "mean_proxy_score": round(float(np.mean(b["scores"])) if b["scores"] else 0.0, 4),
            "mean_foreground_percentage": round(float(np.mean(b["fg_pcts"])) if b["fg_pcts"] else 0.0, 4),
            "mean_background_contamination": round(float(np.mean(b["bg_contams"])) if b["bg_contams"] else 0.0, 6),
            "mean_boundary_edge_alignment": round(float(np.mean(b["edge_aligns"])) if b["edge_aligns"] else 0.0, 4),
            "mean_processing_time_ms": round(float(np.mean(b["times_ms"])) if b["times_ms"] else 0.0, 3),
        }
    atomic_write_json(
        settings.reports_path / "method_comparison.json",
        {
            "metric_kind": "proxy_no_ground_truth",
            "methods": method_comp_out,
        },
    )


def run_segmentation_batch(
    settings: Optional[SegmentationSettings] = None,
    *,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    image_name: Optional[str] = None,
    methods: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    save_debug: bool = False,
    force: bool = False,
    resume: Optional[bool] = None,
    workers: int = 4,
    registry: Optional[SegmenterRegistry] = None,
) -> SegmentationBatchSummary:
    """Discover accepted Module 2 inputs and execute Module 3 segmentation batch."""

    settings = settings or load_segmentation_settings()
    inputs = discover_accepted_module2_inputs(
        settings,
        categories=categories,
        limit=limit,
        image_name=image_name,
    )

    if resume is None:
        do_resume = bool(settings.batch.resume_skip_existing) and (not force)
    else:
        do_resume = bool(resume) and (not force)

    # Safe output policy: when neither --force nor --resume is set, avoid clobbering
    # existing final outputs unless outputs.overwrite_existing is True.
    allow_overwrite = bool(force or settings.outputs.overwrite_existing)

    manifest_path = settings.manifests_path / "segmentation_manifest.csv"
    existing_map = _load_existing_manifest(manifest_path) if (do_resume or not allow_overwrite) else {}

    records_by_idx: Dict[int, SegmentationRecord] = {}
    method_evals_by_idx: Dict[int, Dict[str, Any]] = {}
    sample_rows: Dict[str, List[np.ndarray]] = {}
    pending_items: List[Tuple[int, SegmentationInputRecord]] = []

    for idx, inp in enumerate(inputs):
        key = (inp.category_name, inp.filename)
        paths = _output_paths(inp, settings)
        existing_rec = existing_map.get(key)
        has_existing_final = paths["final_mask"].is_file()

        if (
            not dry_run
            and not allow_overwrite
            and has_existing_final
            and existing_rec is not None
            and existing_rec.status == "accepted"
        ):
            records_by_idx[idx] = existing_rec
            if len(sample_rows.get(inp.category_name, [])) < settings.outputs.max_category_sheet_samples:
                resumed_row = _build_resumed_sample_row(existing_rec, settings)
                if resumed_row is not None:
                    sample_rows.setdefault(inp.category_name, []).append(resumed_row)
            continue

        if (
            not dry_run
            and do_resume
            and existing_rec is not None
            and ((has_existing_final and existing_rec.status == "accepted") or existing_rec.status == "review")
        ):
            records_by_idx[idx] = existing_rec
            if existing_rec.status == "accepted" and len(sample_rows.get(inp.category_name, [])) < settings.outputs.max_category_sheet_samples:
                resumed_row = _build_resumed_sample_row(existing_rec, settings)
                if resumed_row is not None:
                    sample_rows.setdefault(inp.category_name, []).append(resumed_row)
            continue

        pending_items.append((idx, inp))

    checkpoint_every = max(1, int(settings.batch.checkpoint_every))
    completed_since_ckpt = 0

    def _build_current_summary() -> Tuple[SegmentationBatchSummary, List[Dict[str, Any]]]:
        ordered_recs = [records_by_idx[i] for i in sorted(records_by_idx.keys())]
        ordered_evals = [method_evals_by_idx[i] for i in sorted(method_evals_by_idx.keys())]
        cat_counts: Dict[str, Dict[str, int]] = {}
        meth_counts: Dict[str, int] = {}
        for r in ordered_recs:
            c = cat_counts.setdefault(
                r.category, {"total": 0, "accepted": 0, "review": 0, "errors": 0}
            )
            c["total"] += 1
            if r.status == "accepted":
                c["accepted"] += 1
                if r.selected_method:
                    meth_counts[r.selected_method] = meth_counts.get(r.selected_method, 0) + 1
            elif r.status == "review":
                c["review"] += 1
            else:
                c["errors"] += 1
        return (
            SegmentationBatchSummary(
                dry_run=dry_run,
                total=len(ordered_recs),
                accepted=sum(1 for r in ordered_recs if r.status == "accepted"),
                review=sum(1 for r in ordered_recs if r.status == "review"),
                errors=sum(1 for r in ordered_recs if r.status == "error"),
                methods_used=meth_counts,
                categories=cat_counts,
                records=ordered_recs,
            ),
            ordered_evals,
        )

    def _run_one(item: Tuple[int, SegmentationInputRecord]) -> Tuple[int, SegmentationRecord, Dict[str, Any]]:
        import gc

        idx, inp = item
        try:
            rec, _, extra = segment_single_image(
                inp,
                settings,
                methods=methods,
                dry_run=dry_run,
                save_debug=save_debug,
                registry=registry,
            )
            gc.collect()
            return idx, rec, extra
        except Exception as exc:
            gc.collect()
            err_rec = SegmentationRecord(
                image_id=inp.image_id,
                category=inp.category_name,
                category_id=inp.category_id,
                size_microns=inp.size_microns,
                filename=inp.filename,
                source_enhanced_path=str(inp.enhanced_path),
                status="error",
                warnings=list(inp.warnings),
                reasons=[f"exception:{type(exc).__name__}:{exc}"],
            )
            return idx, err_rec, {}

    if pending_items:
        max_workers = max(1, int(workers))
        if max_workers == 1 or len(pending_items) == 1:
            for item in pending_items:
                idx, rec, extra = _run_one(item)
                records_by_idx[idx] = rec
                if extra:
                    row_img = extra.pop("sample_row", None)
                    method_evals_by_idx[idx] = extra
                    if row_img is not None and len(sample_rows.get(rec.category, [])) < settings.outputs.max_category_sheet_samples:
                        sample_rows.setdefault(rec.category, []).append(row_img)
                completed_since_ckpt += 1
                if not dry_run and completed_since_ckpt >= checkpoint_every:
                    cur_sum, cur_evals = _build_current_summary()
                    _write_reports(settings, cur_sum, cur_evals)
                    completed_since_ckpt = 0
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_run_one, item): item[0] for item in pending_items}
                for fut in as_completed(futures):
                    idx, rec, extra = fut.result()
                    records_by_idx[idx] = rec
                    if extra:
                        row_img = extra.pop("sample_row", None)
                        method_evals_by_idx[idx] = extra
                        if row_img is not None and len(sample_rows.get(rec.category, [])) < settings.outputs.max_category_sheet_samples:
                            sample_rows.setdefault(rec.category, []).append(row_img)
                    completed_since_ckpt += 1
                    if not dry_run and completed_since_ckpt >= checkpoint_every:
                        cur_sum, cur_evals = _build_current_summary()
                        _write_reports(settings, cur_sum, cur_evals)
                        completed_since_ckpt = 0

    final_summary, final_evals = _build_current_summary()
    if not dry_run:
        _write_reports(settings, final_summary, final_evals)
        if settings.outputs.save_comparisons:
            for cat, rows in sample_rows.items():
                if not rows:
                    continue
                sheet = assemble_category_comparison_sheet(cat, rows)
                sheet_path = (
                    settings.comparisons_path
                    / f"category_{_cat_slug(cat)}_comparison.png"
                )
                atomic_write_image(sheet_path, sheet)

    return final_summary


def print_segmentation_summary(summary: SegmentationBatchSummary) -> None:
    print(
        f"Module 3 Segmentation | dry_run={summary.dry_run} | "
        f"total={summary.total} accepted={summary.accepted} "
        f"review={summary.review} errors={summary.errors}"
    )
    if summary.methods_used:
        print(f"  Methods selected: {summary.methods_used}")
    for cat, counts in sorted(summary.categories.items()):
        print(
            f"  {cat:8s}: total={counts['total']:3d} "
            f"accepted={counts['accepted']:3d} review={counts['review']:2d} errors={counts['errors']:2d}"
        )


__all__ = [
    "ALL_CANDIDATE_METHODS",
    "MANIFEST_FIELDNAMES",
    "expand_requested_methods",
    "print_segmentation_summary",
    "run_segmentation_batch",
    "segment_single_image",
]
