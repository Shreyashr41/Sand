"""Module 3.F — Grid-aware mask refinement, crossing preservation, and fiducial filtering."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import GridAwarenessConfig, MorphologyConfig
from .models import BackgroundEstimate, MaskRefinementResult
from .morphology import apply_morphology


def _detect_corner_blue_fiducials(
    image_bgr: np.ndarray,
    fg_mask: np.ndarray,
    cfg: GridAwarenessConfig,
) -> np.ndarray:
    """Identify blue '+' fiducial markers strictly inside outer corner margins."""

    h, w = fg_mask.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    if not cfg.exclude_corner_fiducials:
        return out

    mx = max(8, int(round(w * float(cfg.corner_margin_fraction))))
    my = max(8, int(round(h * float(cfg.corner_margin_fraction))))

    corner_boxes = (
        (0, my, 0, mx),
        (0, my, max(0, w - mx), w),
        (max(0, h - my), h, max(0, w - mx), w),
        (max(0, h - my), h, 0, mx),
    )
    blue_thresh = float(cfg.corner_blue_excess_min)
    for y0, y1, x0, x1 in corner_boxes:
        sub_fg = (fg_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
        if not np.any(sub_fg):
            continue
        sub_bgr = image_bgr[y0:y1, x0:x1].astype(np.float32)
        b_ch = sub_bgr[:, :, 0]
        g_ch = sub_bgr[:, :, 1]
        r_ch = sub_bgr[:, :, 2]
        is_blue_px = (b_ch - r_ch >= blue_thresh) & (b_ch >= g_ch + 2.0)

        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(sub_fg, connectivity=8)
        for lbl in range(1, num_lbl):
            comp = labels == lbl
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area == 0 or area > mx * my * 0.7:
                continue
            blue_ratio = float(np.count_nonzero(comp & is_blue_px)) / float(area)
            if blue_ratio >= 0.25:
                out[y0:y1, x0:x1][comp] = 255
    return out


def _apply_grid_awareness(
    image_bgr: np.ndarray,
    fg_mask: np.ndarray,
    grid_mask: np.ndarray,
    cfg: GridAwarenessConfig,
    bg_estimate: Optional[BackgroundEstimate] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Suppress isolated neutral grid residue while preserving crossing sand grains."""

    h, w = fg_mask.shape[:2]
    fg = fg_mask > 0
    gm = grid_mask > 0
    # Module 2's grid mask leaves 1-3 px anti-aliased grid halos right outside its
    # boundary; include this narrow margin so edge fringes neither survive nor
    # seed geodesic leakage back along the grid lines.
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    gm_zone = cv2.dilate(gm.astype(np.uint8), k_halo, iterations=1) > 0

    fg_in_grid = fg & gm_zone
    raw_in_grid_count = int(np.count_nonzero(fg_in_grid))
    if not np.any(fg_in_grid):
        empty_u8 = np.zeros((h, w), dtype=np.uint8)
        return fg_mask.copy(), empty_u8, empty_u8, {
            "grid_preserved_fraction": 1.0,
            "grid_uncertain_fraction": 0.0,
            "grid_damage_warning": False,
        }

    non_grid_fg = fg & (~gm_zone)
    # 1) Bounded local geodesic bridge seeded ONLY from confirmed multi-pixel
    # particles outside the grid zone (3x3 cross erosion rejects 1 px fringes).
    dist_px = max(1, int(cfg.connect_distance_px))
    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    k_step = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    confirmed_outside = cv2.erode(non_grid_fg.astype(np.uint8), k_cross, iterations=1)
    if not np.any(confirmed_outside) and np.any(non_grid_fg):
        confirmed_outside = non_grid_fg.astype(np.uint8)
    geodesic = confirmed_outside
    max_steps = max(5, min(12, dist_px * 3 + 2))
    fg_u8 = fg.astype(np.uint8)
    for _ in range(max_steps):
        geodesic = cv2.dilate(geodesic, k_step, iterations=1) & fg_u8
    near_outside_fg = (geodesic > 0) & fg_in_grid

    # 2) Particle chroma check inside grid region (protects warm/colored grains on lines).
    # Darkening a neutral warm-paper grid pixel inflates HSV S/V even with zero hue
    # shift, so require at least mild Lab chroma shift (chroma_dist >= 5.0) before
    # trusting HSV saturation excess inside the grid zone.
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    if bg_estimate is not None:
        a_bg, b_bg = bg_estimate.bg_median_lab[1], bg_estimate.bg_median_lab[2]
        s_bg = bg_estimate.bg_median_hsv[1]
    else:
        step = max(1, min(h, w) // 256)
        bg_sample = ((~fg) & (~gm_zone))[::step, ::step]
        if int(np.count_nonzero(bg_sample)) < 32:
            bg_sample = (~gm_zone)[::step, ::step]
        a_bg = float(np.median(lab[::step, ::step, 1][bg_sample])) if np.any(bg_sample) else 128.0
        b_bg = float(np.median(lab[::step, ::step, 2][bg_sample])) if np.any(bg_sample) else 128.0
        s_bg = float(np.median(hsv[::step, ::step, 1][bg_sample])) if np.any(bg_sample) else 18.0

    chroma_dist = np.sqrt((lab[:, :, 1] - a_bg) ** 2 + (lab[:, :, 2] - b_bg) ** 2)
    sat_excess = hsv[:, :, 1] - s_bg
    strong_particle_color = (chroma_dist >= float(cfg.particle_chroma_delta_e)) | (
        (sat_excess >= float(cfg.particle_sat_excess)) & (chroma_dist >= 5.0)
    )

    preserve_in_grid = fg_in_grid & (near_outside_fg | strong_particle_color)

    if cfg.suppress_isolated_grid_residue:
        refined_bool = non_grid_fg | preserve_in_grid
    else:
        refined_bool = fg.copy()

    suppressed_in_grid = fg_in_grid & (~refined_bool)
    # Uncertain grid zone: grid pixels touching or containing preserved particles,
    # or suppressed pixels immediately bordering a confirmed outside particle.
    near_refined_outside = cv2.dilate(non_grid_fg.astype(np.uint8), k_step, iterations=1) > 0
    cut_adjacent_count = int(np.count_nonzero(suppressed_in_grid & near_refined_outside))
    uncertain_bool = gm & (preserve_in_grid | (suppressed_in_grid & near_refined_outside))

    preserved_count = int(np.count_nonzero(preserve_in_grid & gm))
    raw_gm_count = int(np.count_nonzero(fg & gm))
    preserved_frac = float(preserved_count) / float(max(1, raw_gm_count)) if raw_gm_count > 0 else 1.0
    gm_count = int(np.count_nonzero(gm))
    uncertain_frac = float(np.count_nonzero(uncertain_bool)) / float(max(1, gm_count))

    # Warn only if particles sit overwhelmingly on grid lines OR crossing grains
    # were severed adjacent to confirmed outside particles.
    total_fg = int(np.count_nonzero(refined_bool))
    fg_grid_overlap_ratio = float(preserved_count) / float(max(1, total_fg))
    damage_warning = bool(
        fg_grid_overlap_ratio > float(cfg.damage_warning_overlap_ratio)
        or (cut_adjacent_count > max(64, int(0.35 * max(1, preserved_count))) and uncertain_frac > 0.05)
    )

    refined_u8 = np.where(refined_bool, np.uint8(255), np.uint8(0))
    uncertain_u8 = np.where(uncertain_bool, np.uint8(255), np.uint8(0))
    preserved_u8 = np.where(preserve_in_grid, np.uint8(255), np.uint8(0))

    return refined_u8, uncertain_u8, preserved_u8, {
        "grid_preserved_fraction": preserved_frac,
        "grid_uncertain_fraction": uncertain_frac,
        "grid_damage_warning": damage_warning,
    }


def refine_segmentation_mask(
    image_bgr: np.ndarray,
    raw_mask: np.ndarray,
    *,
    category: str = "",
    grid_mask: Optional[np.ndarray] = None,
    morphology_cfg: Optional[MorphologyConfig] = None,
    grid_cfg: Optional[GridAwarenessConfig] = None,
    bg_estimate: Optional[BackgroundEstimate] = None,
) -> MaskRefinementResult:
    """Refine a candidate mask using fiducial exclusion, grid awareness, and morphology."""

    morphology_cfg = morphology_cfg or MorphologyConfig()
    grid_cfg = grid_cfg or GridAwarenessConfig()

    work = np.where(raw_mask > 0, np.uint8(255), np.uint8(0))
    notes: list[str] = []

    # 1) Exclude outer-corner blue '+' calibration fiducials if present.
    fid_mask = _detect_corner_blue_fiducials(image_bgr, work, grid_cfg)
    fid_pixels = int(np.count_nonzero(fid_mask))
    if fid_pixels > 0:
        work[fid_mask > 0] = 0
        notes.append(f"excluded_corner_fiducials_px={fid_pixels}")

    # 2) Grid-aware suppression of isolated neutral dots while preserving crossing particles.
    uncertain_u8: Optional[np.ndarray] = None
    preserved_u8: Optional[np.ndarray] = None
    grid_preserved_frac = 1.0
    grid_uncertain_frac = 0.0
    grid_damage_warning = False

    has_grid = (
        grid_cfg.enabled
        and grid_mask is not None
        and grid_mask.shape[:2] == work.shape[:2]
    )
    if has_grid and grid_mask is not None:
        work, uncertain_u8, preserved_u8, g_stats = _apply_grid_awareness(
            image_bgr, work, grid_mask, grid_cfg, bg_estimate=bg_estimate
        )
        grid_preserved_frac = float(g_stats["grid_preserved_fraction"])
        grid_uncertain_frac = float(g_stats["grid_uncertain_fraction"])
        grid_damage_warning = bool(g_stats["grid_damage_warning"])
        if grid_damage_warning:
            notes.append("grid_interaction_damage_warning")
    else:
        notes.append("no_grid_mask_available")

    # 3) Conservative morphology + hole fill + category-aware small-component filter.
    refined, morph_stats = apply_morphology(work, morphology_cfg, category=category)

    total_fg = int(np.count_nonzero(refined))
    if has_grid and grid_mask is not None and total_fg > 0:
        grid_overlap_fraction = float(
            np.count_nonzero((refined > 0) & (grid_mask > 0))
        ) / float(total_fg)
    else:
        grid_overlap_fraction = 0.0

    return MaskRefinementResult(
        raw_mask=np.where(raw_mask > 0, np.uint8(255), np.uint8(0)),
        refined_mask=refined,
        uncertain_grid_mask=uncertain_u8 if grid_cfg.record_uncertainty_mask else None,
        preserved_grid_particles_mask=preserved_u8,
        excluded_fiducials_mask=fid_mask if fid_pixels > 0 else None,
        min_component_area_px=int(morph_stats["min_component_area_px"]),
        removed_small_components=int(morph_stats["removed_small_components"]),
        filled_holes_count=int(morph_stats["filled_holes_count"]),
        grid_overlap_fraction=grid_overlap_fraction,
        grid_preserved_fraction=grid_preserved_frac,
        grid_uncertain_fraction=grid_uncertain_frac,
        grid_damage_warning=grid_damage_warning,
        fiducials_excluded_pixels=fid_pixels,
        notes="; ".join(notes),
    )


__all__ = ["refine_segmentation_mask"]
