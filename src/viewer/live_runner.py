"""Sandboxed live Modules 1 -> 2 -> 3 runner for the SandVision Web Viewer."""

from __future__ import annotations

import base64
import gc
import io
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.batch_processor import make_marker_detection_overlay
from src.boundary_detector import detect_boundary
from src.calibration import calibrate_from_crop
from src.config import DEFAULT_CATEGORIES, load_settings
from src.cropper import CropOutput, crop_with_metadata
from src.enhancement.config import load_enhancement_settings
from src.enhancement.models import EnhancedInputRecord
from src.enhancement.pipeline import process_single_image
from src.image_loader import load_image
from src.quality.image_quality import assess_image_quality
from src.segmentation.config import load_segmentation_settings
from src.segmentation.models import SegmentationInputRecord
from src.segmentation.pipeline import segment_single_image
from src.segmentation.visualization import render_foreground_overlay

_CATEGORY_SIZES: Dict[str, int] = {
    "53 M": 53,
    "75 M": 75,
    "106 M": 106,
    "150 M": 150,
    "212 M": 212,
    "425 M": 425,
    "600 M": 600,
    "850 M": 850,
    "1700 M": 1700,
}


def _decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            rgb = np.asarray(pil_img, dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _save_preview(
    path: Path,
    image: np.ndarray,
    *,
    max_width: int = 1280,
    nearest: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    out = image
    if w > max_width:
        scale = float(max_width) / float(w)
        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
        out = cv2.resize(
            image,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=interp,
        )
    if path.suffix.lower() in (".jpg", ".jpeg"):
        cv2.imwrite(str(path), out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    else:
        cv2.imwrite(str(path), out)


def run_live_pipeline(
    repo_root: Path,
    *,
    sample_key: Optional[str] = None,
    image_b64: Optional[str] = None,
    filename: str = "uploaded_sample.jpg",
    category: str = "1700 M",
    methods: Optional[Sequence[str]] = None,
    bypass_m1: bool = False,
) -> Dict[str, Any]:
    """Execute Modules 1 -> 2 -> 3 on a single image safely inside outputs/web_runs/."""

    root = repo_root.resolve()
    cat = category if category in DEFAULT_CATEGORIES else "1700 M"
    cat_id = DEFAULT_CATEGORIES.index(cat)
    size_um = _CATEGORY_SIZES.get(cat)

    raw_bgr: Optional[np.ndarray] = None
    display_name = Path(filename or "uploaded_sample.jpg").name

    if sample_key:
        parts = sample_key.split("/", 1)
        if len(parts) != 2 or parts[0] not in DEFAULT_CATEGORIES:
            raise ValueError(f"Invalid sample_key: {sample_key}")
        s_cat, s_fn = parts
        if "/" in s_fn or "\\" in s_fn or ".." in s_fn:
            raise ValueError("Invalid sample filename")
        src_path = (root / "Raw Images" / s_cat / s_fn).resolve()
        raw_root = (root / "Raw Images").resolve()
        if not (src_path.is_relative_to(raw_root) and src_path.is_file()):
            raise FileNotFoundError(f"Sample not found: {sample_key}")
        cat = s_cat
        cat_id = DEFAULT_CATEGORIES.index(cat)
        size_um = _CATEGORY_SIZES.get(cat)
        display_name = s_fn
        raw_bgr = load_image(src_path)
        if raw_bgr is None:
            raise ValueError("Failed to load sample image")
    elif image_b64:
        payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        raw_bytes = base64.b64decode(payload)
        raw_bgr = _decode_image_bytes(raw_bytes)
        if raw_bgr is None:
            raise ValueError("Could not decode uploaded image bytes")
    else:
        raise ValueError("Provide either sample_key or image_b64")

    run_id = f"run_{uuid.uuid4().hex[:12]}"
    run_dir = (root / "outputs" / "web_runs" / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    _save_preview(run_dir / "input.jpg", raw_bgr)
    stages: Dict[str, Optional[str]] = {
        "input": f"/api/image?kind=web_run&run_id={run_id}&stage=input",
        "m1_marker": None,
        "m1_crop": None,
        "m2_enhanced": None,
        "m2_grid_mask": None,
        "m3_mask": None,
        "m3_overlay": None,
        "m3_candidates": None,
    }

    t_total_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Module 1: Grid Detection, Single-Warp Cropping, Calibration & QC
    # ------------------------------------------------------------------
    m1_cfg = load_settings(root / "config" / "settings.yaml")
    t1_start = time.perf_counter()

    crop_bgr: Optional[np.ndarray] = None
    m1_info: Dict[str, Any] = {}

    if bypass_m1:
        crop_bgr = raw_bgr
        h_c, w_c = crop_bgr.shape[:2]
        m1_info = {
            "status": "bypassed_pre_cropped",
            "width": w_c,
            "height": h_c,
            "pixels_per_inch": 0.0,
            "microns_per_pixel": 0.0,
            "calibration_status": "missing",
            "low_resolution_warning": False,
            "confidence": 0.0,
            "homography_cond": 0.0,
            "sand_fraction": 0.0,
            "reasons": ["module1_bypassed_for_pre_cropped_input"],
        }
        _save_preview(run_dir / "m1_crop.jpg", crop_bgr)
        stages["m1_crop"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m1_crop"
    else:
        detection = detect_boundary(raw_bgr, m1_cfg)
        marker_vis = make_marker_detection_overlay(raw_bgr, detection, max_width=1200)
        _save_preview(run_dir / "m1_marker.jpg", marker_vis)
        stages["m1_marker"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m1_marker"
        del marker_vis

        crop_output = (
            crop_with_metadata(raw_bgr, detection, m1_cfg)
            if detection.success
            else CropOutput()
        )
        crop_bgr = crop_output.cropped_image
        q_report = assess_image_quality(
            crop_bgr, detection, m1_cfg, crop_output=crop_output
        )
        cal_res = calibrate_from_crop(
            crop_output,
            cfg=m1_cfg,
            image_id=run_id,
            category_name=cat,
            size_microns=size_um,
            quality=q_report,
        )
        cal = cal_res.calibration
        accepted_m1 = bool(detection.success and crop_bgr is not None and q_report.is_acceptable)
        m1_info = {
            "status": "processed" if accepted_m1 else "review",
            "detection_method": detection.method,
            "detection_success": bool(detection.success),
            "confidence": round(float(detection.confidence), 4),
            "perspective_valid": bool(crop_output.perspective_valid),
            "homography_cond": round(
                float(crop_output.quad_validation.homography_cond), 2
            )
            if crop_output.quad_validation is not None
            else 0.0,
            "width": int(crop_bgr.shape[1]) if crop_bgr is not None else 0,
            "height": int(crop_bgr.shape[0]) if crop_bgr is not None else 0,
            "pixels_per_inch": round(float(cal.get("pixels_per_inch") or 0.0), 3),
            "microns_per_pixel": round(float(cal.get("microns_per_pixel") or 0.0), 3),
            "calibration_status": str(cal.get("calibration_status") or ""),
            "low_resolution_warning": bool(cal.get("low_resolution_warning", False)),
            "sand_fraction": round(float(q_report.sand_fraction), 4),
            "laplacian_variance": round(float(q_report.laplacian_variance), 2),
            "reasons": list(q_report.reasons),
        }
        if crop_bgr is not None:
            _save_preview(run_dir / "m1_crop.jpg", crop_bgr)
            stages["m1_crop"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m1_crop"

    m1_info["elapsed_ms"] = round((time.perf_counter() - t1_start) * 1000.0, 1)

    if crop_bgr is None:
        del raw_bgr
        gc.collect()
        return {
            "run_id": run_id,
            "filename": display_name,
            "category": cat,
            "status": "stopped_at_module1_review",
            "total_elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 1),
            "stages": stages,
            "module1": m1_info,
            "module2": None,
            "module3": None,
        }

    # ------------------------------------------------------------------
    # Module 2: Illumination, Denoising, Contrast, Grid Detection & Suppression
    # ------------------------------------------------------------------
    m2_cfg = load_enhancement_settings(root / "config" / "enhancement.yaml")
    t2_start = time.perf_counter()

    m2_inp = EnhancedInputRecord(
        image_id=run_id,
        category_name=cat,
        category_id=cat_id,
        size_microns=size_um,
        filename=display_name,
        source_path=run_dir / "m1_crop.jpg",
        width=int(crop_bgr.shape[1]),
        height=int(crop_bgr.shape[0]),
        calibration_present=float(m1_info.get("pixels_per_inch") or 0.0) > 0.0,
        calibration_status=str(m1_info.get("calibration_status") or "missing"),
        pixels_per_inch=float(m1_info.get("pixels_per_inch") or 0.0),
        microns_per_pixel=float(m1_info.get("microns_per_pixel") or 0.0),
        low_resolution_warning=bool(m1_info.get("low_resolution_warning", False)),
        valid=True,
        image=crop_bgr,
    )
    m2_rec, bundle, grid_res, m2_qm, _ = process_single_image(
        m2_inp, m2_cfg, stage="all", dry_run=True
    )
    if bundle is None:
        del raw_bgr, crop_bgr
        gc.collect()
        raise RuntimeError("Module 2 failed to build normalized bundle")

    m2_enhanced_path = run_dir / "m2_enhanced.jpg"
    m2_minimal_path = run_dir / "m2_minimal.jpg"
    m2_grid_path = run_dir / "m2_grid_mask.png"

    # Keep exact full-resolution outputs for Module 3 accuracy, and resize only if huge
    cv2.imwrite(str(m2_enhanced_path), bundle.segmentation_ready, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if bundle.contrast_enhanced is not None:
        cv2.imwrite(str(m2_minimal_path), bundle.contrast_enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(m2_grid_path), bundle.grid_mask)
    stages["m2_enhanced"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m2_enhanced"
    stages["m2_grid_mask"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m2_grid_mask"

    m2_info = {
        "status": m2_rec.status,
        "illumination_method": m2_rec.illumination_method,
        "denoising_method": m2_rec.denoising_method,
        "contrast_method": m2_rec.contrast_method,
        "suppression_method": m2_rec.suppression_method,
        "grid_confidence": round(float(m2_rec.grid_confidence), 4),
        "horizontal_lines": len(grid_res.horizontal_positions) if grid_res else 0,
        "vertical_lines": len(grid_res.vertical_positions) if grid_res else 0,
        "grid_coverage": round(float(m2_rec.grid_coverage), 4),
        "edge_preservation_score": round(float(m2_rec.edge_preservation_score), 4),
        "non_grid_ssim": round(float(m2_rec.non_grid_ssim), 4),
        "elapsed_ms": round((time.perf_counter() - t2_start) * 1000.0, 1),
    }

    # ------------------------------------------------------------------
    # Module 3: Particle & Background Segmentation
    # ------------------------------------------------------------------
    m3_cfg = load_segmentation_settings(root / "config" / "segmentation.yaml")
    t3_start = time.perf_counter()

    m3_inp = SegmentationInputRecord(
        image_id=run_id,
        category_name=cat,
        category_id=cat_id,
        size_microns=size_um,
        filename=display_name,
        enhanced_path=m2_enhanced_path,
        original_crop_path=run_dir / "m1_crop.jpg",
        minimal_enhanced_path=m2_minimal_path if m2_minimal_path.is_file() else None,
        grid_mask_path=m2_grid_path,
        calibration_present=m2_inp.calibration_present,
        calibration_status=m2_inp.calibration_status,
        pixels_per_inch=m2_inp.pixels_per_inch,
        microns_per_pixel=m2_inp.microns_per_pixel,
        low_resolution_warning=m2_inp.low_resolution_warning,
        width=int(bundle.segmentation_ready.shape[1]),
        height=int(bundle.segmentation_ready.shape[0]),
        processing_history=["module2_enhanced"],
    )

    m3_rec, refined_mask, extra = segment_single_image(
        m3_inp,
        m3_cfg,
        methods=list(methods) if methods else None,
        dry_run=True,
    )

    if refined_mask is not None:
        _save_preview(run_dir / "m3_mask.png", refined_mask, max_width=1400, nearest=True)
        stages["m3_mask"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m3_mask"
        ov = render_foreground_overlay(
            bundle.segmentation_ready,
            refined_mask,
            alpha=m3_cfg.outputs.overlay_alpha,
        )
        _save_preview(run_dir / "m3_overlay.jpg", ov, max_width=1400)
        stages["m3_overlay"] = f"/api/image?kind=web_run&run_id={run_id}&stage=m3_overlay"
        del ov

    m3_info = {
        "status": m3_rec.status,
        "selected_method": m3_rec.selected_method,
        "foreground_percentage": round(float(m3_rec.foreground_percentage), 4),
        "connected_component_count": int(m3_rec.connected_component_count),
        "composite_proxy_score": round(float(m3_rec.composite_proxy_score), 4),
        "background_contamination": round(float(m3_rec.background_contamination), 6),
        "boundary_edge_alignment": round(float(m3_rec.boundary_edge_alignment), 4),
        "grid_region_overlap": round(float(m3_rec.grid_region_overlap), 4),
        "grid_damage_warning": bool(m3_rec.grid_damage_warning),
        "min_component_area_px": int(m3_rec.min_component_area_px),
        "invalid_pixel_count": int(m3_rec.invalid_pixel_count),
        "dimensions_preserved": bool(m3_rec.dimensions_preserved),
        "ground_truth_available": False,
        "metric_kind": m3_rec.metric_kind,
        "reasons": list(m3_rec.reasons),
        "candidate_evaluations": [
            {
                "method_name": ev.get("method_name"),
                "passed_quality": ev.get("passed_quality"),
                "selection_score": round(float(ev.get("selection_score", 0.0)), 4),
                "foreground_percentage": round(float((ev.get("metrics") or {}).get("foreground_percentage", 0.0)), 4),
            }
            for ev in ((extra.get("selection") or {}).get("evaluations") or [])
        ],
        "elapsed_ms": round((time.perf_counter() - t3_start) * 1000.0, 1),
    }

    # Remove intermediate full-res scratch enhanced copies not needed for display
    for p in (m2_minimal_path,):
        try:
            if p.is_file():
                p.unlink()
        except Exception:
            pass

    del raw_bgr, crop_bgr, bundle, grid_res, m2_qm, refined_mask
    gc.collect()

    return {
        "run_id": run_id,
        "filename": display_name,
        "category": cat,
        "status": "completed",
        "total_elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 1),
        "stages": stages,
        "module1": m1_info,
        "module2": m2_info,
        "module3": m3_info,
    }
