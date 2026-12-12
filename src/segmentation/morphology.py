"""Module 3.E — Conservative morphological refinement & category-aware filtering."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .config import MorphologyConfig


def _ellipse_kernel(ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def fill_small_holes(
    binary_mask: np.ndarray,
    *,
    max_hole_area_px: int = 2500,
) -> Tuple[np.ndarray, int]:
    """Fill enclosed background holes up to ``max_hole_area_px`` inside foreground blobs."""

    fg = (binary_mask > 0).astype(np.uint8)
    h, w = fg.shape[:2]
    if not np.any(fg):
        return np.zeros((h, w), dtype=np.uint8), 0

    inv = (1 - fg).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if num_labels <= 1:
        return (fg * 255).astype(np.uint8), 0

    # Any background label touching the image border is exterior background, not a hole.
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    areas = stats[:, cv2.CC_STAT_AREA]
    fill_labels = [
        lbl
        for lbl in range(1, num_labels)
        if lbl not in border_labels and int(areas[lbl]) <= int(max_hole_area_px)
    ]
    if not fill_labels:
        return (fg * 255).astype(np.uint8), 0

    out = fg.copy()
    fill_lookup = np.zeros(num_labels, dtype=bool)
    for lbl in fill_labels:
        fill_lookup[lbl] = True
    out[fill_lookup[labels]] = 1
    return (out * 255).astype(np.uint8), len(fill_labels)


def remove_small_components(
    binary_mask: np.ndarray,
    *,
    min_area_px: int = 1,
) -> Tuple[np.ndarray, int]:
    """Remove connected components smaller than ``min_area_px`` (8-connected)."""

    fg = (binary_mask > 0).astype(np.uint8)
    if int(min_area_px) <= 1 or not np.any(fg):
        return (fg * 255).astype(np.uint8), 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels <= 1:
        return (fg * 255).astype(np.uint8), 0

    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = areas[1:] >= int(min_area_px)
    removed = int(np.count_nonzero(~keep[1:]))
    cleaned = np.where(keep[labels], np.uint8(255), np.uint8(0))
    return cleaned, removed


def apply_morphology(
    binary_mask: np.ndarray,
    cfg: MorphologyConfig,
    *,
    category: str = "",
) -> Tuple[np.ndarray, dict]:
    """Apply conservative configured morphology operations + hole filling + component filter."""

    work = np.where(binary_mask > 0, np.uint8(255), np.uint8(0))

    if int(cfg.open_ksize) >= 2:
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, _ellipse_kernel(cfg.open_ksize))
    if int(cfg.close_ksize) >= 2:
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, _ellipse_kernel(cfg.close_ksize))
    if int(cfg.erode_ksize) >= 2:
        work = cv2.erode(work, _ellipse_kernel(cfg.erode_ksize), iterations=1)
    if int(cfg.dilate_ksize) >= 2:
        work = cv2.dilate(work, _ellipse_kernel(cfg.dilate_ksize), iterations=1)

    filled_holes = 0
    if cfg.fill_holes:
        work, filled_holes = fill_small_holes(
            work, max_hole_area_px=int(cfg.max_hole_area_px)
        )

    min_area = cfg.min_area_for_category(category)
    work, removed = remove_small_components(work, min_area_px=min_area)

    return work, {
        "min_component_area_px": int(min_area),
        "removed_small_components": int(removed),
        "filled_holes_count": int(filled_holes),
    }


__all__ = [
    "apply_morphology",
    "fill_small_holes",
    "remove_small_components",
]
