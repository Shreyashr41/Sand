"""Low-latency frame processing using the existing SandVision M2/M3 algorithms.

This is a conveyor-camera inference path, not a replacement for the offline
7x9 calibration/dataset pipelines. The conveyor scene must be calibrated
separately; this stage currently returns segmentation masks, not individual
particle instances or a validated sieve-equivalent PSD.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from src.enhancement.config import EnhancementSettings, load_enhancement_settings
from src.enhancement.illumination import normalize_illumination
from src.enhancement.denoising import denoise_image
from src.enhancement.contrast import enhance_contrast
from src.segmentation.config import SegmentationSettings, load_segmentation_settings
from src.segmentation.models import SegmentationInputRecord
from src.segmentation.pipeline import segment_single_image


@dataclass
class LiveFrameResult:
    frame_index: int
    elapsed_ms: float
    fps: float
    enhanced: np.ndarray
    mask: Optional[np.ndarray]
    overlay: np.ndarray
    status: str
    selected_method: Optional[str]
    foreground_percentage: float
    component_count: int
    warnings: list[str]


class LivePipeline:
    """Reusable M2/M3 processor configured for a no-grid conveyor scene."""

    def __init__(
        self,
        repo_root: str | Path = ".",
        *,
        enhancement_settings: Optional[EnhancementSettings] = None,
        segmentation_settings: Optional[SegmentationSettings] = None,
        methods: Optional[list[str]] = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.m2 = enhancement_settings or load_enhancement_settings(
            self.repo_root / "config" / "enhancement.yaml"
        )
        self.m3 = segmentation_settings or load_segmentation_settings(
            self.repo_root / "config" / "segmentation.yaml"
        )
        self.methods = methods
        # Conveyor frames have no paper-grid fiducials or grid rulings.
        self.m3.grid_awareness.enabled = False
        # Category is not known at inference time; use a conservative generic
        # pixel-area floor rather than pretending the sieve class is known.
        self.m3.morphology.use_category_aware_min_area = False
        self.m3.morphology.default_min_component_area_px = max(
            1, int(self.m3.morphology.default_min_component_area_px)
        )
        # Live inference must not write per-frame batch artifacts.
        self.m3.outputs.save_raw_masks = False
        self.m3.outputs.save_refined_masks = False
        self.m3.outputs.save_overlays = False
        self.m3.outputs.save_background_vis = False
        self.m3.outputs.save_candidates = False
        self.m3.outputs.save_comparisons = False
        self.m3.outputs.save_debug = False

    def process(self, frame_bgr: np.ndarray, frame_index: int = 0) -> LiveFrameResult:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
            raise ValueError("Expected a BGR camera frame with 3 channels")
        if frame_bgr.size == 0 or frame_bgr.shape[2] != 3:
            raise ValueError("Camera frame is empty or has an invalid channel count")

        started = time.perf_counter()
        original = np.ascontiguousarray(frame_bgr)

        # Reuse the existing Module 2 enhancement operators. Grid detection and
        # grid suppression are deliberately omitted for the conveyor scene.
        illum = normalize_illumination(original, self.m2.illumination)
        denoised = denoise_image(illum.image, self.m2.denoising)
        contrast = enhance_contrast(denoised.image, self.m2.contrast)
        enhanced = contrast.image_bgr

        h, w = enhanced.shape[:2]
        record = SegmentationInputRecord(
            image_id=f"live-{frame_index}",
            category_name="live",
            category_id=-1,
            size_microns=None,
            filename=f"camera_frame_{frame_index:08d}.png",
            enhanced_path=Path("live://in-memory-frame"),
            original_crop_path=None,
            minimal_enhanced_path=None,
            grid_mask_path=None,
            width=w,
            height=h,
            calibration_present=False,
            calibration_status="not_configured",
            low_resolution_warning=True,
            processing_history=[
                "live_camera_frame",
                f"illumination:{illum.method}",
                f"denoising:{denoised.method}",
                f"contrast:{contrast.method}",
                "grid_detection_skipped_no_conveyor_grid",
            ],
            enhanced_image=enhanced,
            original_crop_image=original,
        )

        seg_record, mask, _ = segment_single_image(
            record,
            self.m3,
            methods=self.methods,
            dry_run=True,
            save_debug=False,
        )

        overlay = make_overlay(original, mask)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0
        warnings = list(seg_record.warnings) + list(seg_record.reasons)
        warnings.append("physical_scale_not_configured")
        return LiveFrameResult(
            frame_index=int(frame_index),
            elapsed_ms=round(elapsed_ms, 2),
            fps=round(fps, 2),
            enhanced=enhanced,
            mask=mask,
            overlay=overlay,
            status=seg_record.status,
            selected_method=seg_record.selected_method or None,
            foreground_percentage=float(seg_record.foreground_percentage),
            component_count=int(seg_record.connected_component_count),
            warnings=warnings,
        )


def make_overlay(frame_bgr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Render a safe visual overlay; keep the binary mask as a separate output."""
    base = frame_bgr.copy()
    if mask is None or mask.shape[:2] != base.shape[:2]:
        return base
    tint = np.zeros_like(base)
    tint[:, :, 1] = 220
    selected = mask > 0
    base[selected] = cv2.addWeighted(
        base[selected].reshape(-1, 1, 3), 0.55,
        tint[selected].reshape(-1, 1, 3), 0.45, 0.0
    ).reshape(-1, 3)
    return base


def process_camera_frame(
    frame_bgr: np.ndarray,
    *,
    pipeline: Optional[LivePipeline] = None,
    frame_index: int = 0,
) -> LiveFrameResult:
    """Convenience API for one frame from OpenCV, a USB camera, or a stream."""
    active = pipeline or LivePipeline()
    return active.process(frame_bgr, frame_index=frame_index)
