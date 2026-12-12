"""SandVision Module 2.7 — Standardized 7-representation image bundle builder."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .config import EnhancementSettings
from .models import (
    ContrastResult,
    DenoiseResult,
    EnhancedInputRecord,
    GridDetectionResult,
    GridSuppressionResult,
    IlluminationResult,
    NormalizedImageBundle,
)


def _to_bgr_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = cv2.cvtColor(np.clip(arr[:, :, 0], 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _to_mask_u8(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return ((arr > 0).astype(np.uint8) * 255)


def build_normalized_bundle(
    record: EnhancedInputRecord,
    original_crop: np.ndarray,
    illumination_result: IlluminationResult,
    denoise_result: DenoiseResult,
    contrast_result: ContrastResult,
    grid_result: GridDetectionResult,
    suppression_result: GridSuppressionResult,
    settings: Optional[EnhancementSettings] = None,
) -> NormalizedImageBundle:
    """Assemble all seven Module 2.7 standardized representations and verify shapes."""

    orig = _to_bgr_u8(original_crop)
    illum = _to_bgr_u8(illumination_result.image)
    den = _to_bgr_u8(denoise_result.image)
    contrast = _to_bgr_u8(contrast_result.image_bgr)
    gmask = _to_mask_u8(grid_result.combined_mask)
    gsupp = _to_bgr_u8(suppression_result.suppressed_image)
    seg_ready = gsupp.copy()

    h, w = orig.shape[:2]
    expected_hw = (h, w)
    all_arrays = (orig, illum, den, contrast, gmask, gsupp, seg_ready)
    dims_match = all(
        arr.ndim in (2, 3) and arr.shape[:2] == expected_hw and arr.size > 0
        for arr in all_arrays
    )
    if contrast_result.image_gray is not None:
        dims_match = dims_match and (contrast_result.image_gray.shape[:2] == expected_hw)

    if settings is not None and settings.input.preserve_dimensions and not dims_match:
        # Keep dimensions_match=False so quality evaluation rejects dimension drift.
        pass

    return NormalizedImageBundle(
        image_id=record.image_id,
        category_name=record.category_name,
        filename=record.filename,
        original_crop=orig,
        illumination_corrected=illum,
        denoised=den,
        contrast_enhanced=contrast,
        grid_mask=gmask,
        grid_suppressed=gsupp,
        segmentation_ready=seg_ready,
        contrast_gray=contrast_result.image_gray,
        dimensions_match=dims_match,
    )


__all__ = ["build_normalized_bundle"]
