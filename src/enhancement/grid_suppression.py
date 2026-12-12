"""SandVision Module 2.6 — Grid line suppression with particle-crossing protection."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .config import GridSuppressionConfig
from .models import GridDetectionResult, GridSuppressionResult


_VALID_METHODS = {
    "soft_suppression",
    "local_background",
    "inpaint_telea",
    "inpaint_ns",
    "directional_filter",
}


def _ensure_uint8_image(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image for grid suppression is empty.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape for grid suppression: {image.shape!r}")
    return np.clip(image, 0, 255).astype(np.uint8)


def _compute_effective_mask(
    image: np.ndarray,
    grid_result: GridDetectionResult,
    cfg: GridSuppressionConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Refine combined grid mask by excluding particle crossings and broad grains."""

    raw_mask = grid_result.combined_mask > 0
    if not np.any(raw_mask):
        empty = np.zeros(image.shape[:2], dtype=np.uint8)
        return empty, empty

    effective = raw_mask.copy()
    if not cfg.protect_particles:
        return effective.astype(np.uint8) * 255, np.zeros(image.shape[:2], dtype=np.uint8)

    # 1. Broad / chromatic / bright particles identified by grid_detection.
    if grid_result.particle_protection_mask is not None and grid_result.particle_protection_mask.shape == raw_mask.shape:
        effective &= grid_result.particle_protection_mask == 0

    # 2. Cross-line particle gradient check along non-intersection segments.
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3
        else image
    ).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 4.0

    h_mask = grid_result.horizontal_mask > 0
    v_mask = grid_result.vertical_mask > 0
    h_only = h_mask & (~v_mask)
    v_only = v_mask & (~h_mask)

    grad_thresh = float(cfg.particle_edge_grad_threshold)
    crossing = np.zeros(raw_mask.shape, dtype=bool)
    crossing |= h_only & (gx >= grad_thresh)
    crossing |= v_only & (gy >= grad_thresh)

    if np.any(crossing):
        crossing_u8 = cv2.dilate(
            crossing.astype(np.uint8) * 255,
            np.ones((3, 3), dtype=np.uint8),
            iterations=1,
        )
        effective &= crossing_u8 == 0

    protected = raw_mask & (~effective)
    return effective.astype(np.uint8) * 255, protected.astype(np.uint8) * 255


def _estimate_local_background(
    image: np.ndarray,
    raw_mask: np.ndarray,
    protection_mask: Optional[np.ndarray],
    band_px: int,
) -> np.ndarray:
    """Estimate smooth local paper background around grid lines via normalized convolution."""

    img_f = image.astype(np.float32)
    h, w = img_f.shape[:2]
    valid = raw_mask == 0
    if protection_mask is not None and protection_mask.shape == raw_mask.shape:
        valid_no_prot = valid & (protection_mask == 0)
        if np.any(valid_no_prot):
            valid = valid_no_prot

    valid_f = valid.astype(np.float32)
    sigma = max(2.5, float(band_px) * 0.85)

    if min(h, w) >= 512:
        sw, sh = max(32, w // 2), max(32, h // 2)
        sigma_s = max(1.5, sigma * 0.5)
        img_small = cv2.resize(img_f, (sw, sh), interpolation=cv2.INTER_AREA)
        val_small = cv2.resize(valid_f, (sw, sh), interpolation=cv2.INTER_AREA)
        if img_small.ndim == 2:
            num = cv2.GaussianBlur(img_small * val_small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
            den = cv2.GaussianBlur(val_small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
            bg_s = np.where(den > 1e-4, num / np.maximum(den, 1e-4), img_small)
        else:
            num = cv2.GaussianBlur(img_small * val_small[:, :, None], (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
            den = cv2.GaussianBlur(val_small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
            bg_s = np.where(den[:, :, None] > 1e-4, num / np.maximum(den[:, :, None], 1e-4), img_small)
        return cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)

    if img_f.ndim == 2:
        num = cv2.GaussianBlur(img_f * valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
        den = cv2.GaussianBlur(valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bg = np.where(den > 1e-4, num / np.maximum(den, 1e-4), img_f)
        return bg

    num = cv2.GaussianBlur(img_f * valid_f[:, :, None], (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(valid_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = np.where(den[:, :, None] > 1e-4, num / np.maximum(den[:, :, None], 1e-4), img_f)
    return bg


def _directional_interpolate(
    image: np.ndarray,
    grid_result: GridDetectionResult,
    effective_mask: np.ndarray,
    band_px: int,
) -> np.ndarray:
    """Interpolate perpendicular to horizontal/vertical lines cleanly."""

    img_f = image.astype(np.float32)
    valid_f = (
        (grid_result.combined_mask == 0) & (grid_result.particle_protection_mask == 0)
    ).astype(np.float32)
    k_perp = max(5, 2 * int(band_px) + 5)
    if k_perp % 2 == 0:
        k_perp += 1

    # Vertical interpolation for horizontal lines (1 x k_perp).
    k_vert = (3, k_perp)
    # Horizontal interpolation for vertical lines (k_perp x 1).
    k_horiz = (k_perp, 3)

    if img_f.ndim == 2:
        num_v = cv2.boxFilter(img_f * valid_f, -1, k_vert, normalize=False)
        den_v = cv2.boxFilter(valid_f, -1, k_vert, normalize=False)
        interp_v = np.where(den_v > 1e-4, num_v / np.maximum(den_v, 1e-4), img_f)

        num_h = cv2.boxFilter(img_f * valid_f, -1, k_horiz, normalize=False)
        den_h = cv2.boxFilter(valid_f, -1, k_horiz, normalize=False)
        interp_h = np.where(den_h > 1e-4, num_h / np.maximum(den_h, 1e-4), img_f)
    else:
        num_v = cv2.boxFilter(img_f * valid_f[:, :, None], -1, k_vert, normalize=False)
        den_v = cv2.boxFilter(valid_f, -1, k_vert, normalize=False)
        interp_v = np.where(den_v[:, :, None] > 1e-4, num_v / np.maximum(den_v[:, :, None], 1e-4), img_f)

        num_h = cv2.boxFilter(img_f * valid_f[:, :, None], -1, k_horiz, normalize=False)
        den_h = cv2.boxFilter(valid_f, -1, k_horiz, normalize=False)
        interp_h = np.where(den_h[:, :, None] > 1e-4, num_h / np.maximum(den_h[:, :, None], 1e-4), img_f)

    eff = effective_mask > 0
    h_only = eff & (grid_result.horizontal_mask > 0) & (grid_result.vertical_mask == 0)
    v_only = eff & (grid_result.vertical_mask > 0) & (grid_result.horizontal_mask == 0)
    both = eff & (grid_result.horizontal_mask > 0) & (grid_result.vertical_mask > 0)

    out = img_f.copy()
    out[h_only] = interp_v[h_only]
    out[v_only] = interp_h[v_only]
    out[both] = 0.5 * (interp_v[both] + interp_h[both])
    return np.clip(out, 0, 255).astype(np.uint8)


def suppress_grid(
    image: np.ndarray,
    grid_result: GridDetectionResult,
    cfg: GridSuppressionConfig,
    method: Optional[str] = None,
) -> GridSuppressionResult:
    """Suppress detected grid lines while preserving sand particle boundaries."""

    img = _ensure_uint8_image(image)
    chosen = (method or cfg.method or "soft_suppression").strip().lower()
    if chosen not in _VALID_METHODS:
        raise ValueError(
            f"Unknown grid suppression method {chosen!r}; expected one of {sorted(_VALID_METHODS)}"
        )

    minimal_copy = img.copy() if cfg.preserve_minimal_enhanced else img.copy()
    effective_mask, protected_mask = _compute_effective_mask(img, grid_result, cfg)

    total_px = float(max(1, img.shape[0] * img.shape[1]))
    raw_count = float(np.count_nonzero(grid_result.combined_mask))
    eff_count = float(np.count_nonzero(effective_mask))
    prot_count = float(np.count_nonzero(protected_mask))

    if eff_count == 0:
        return GridSuppressionResult(
            method=chosen,
            suppressed_image=img.copy(),
            minimal_enhanced_image=minimal_copy,
            effective_mask=effective_mask,
            params={"soft_strength": cfg.soft_strength, "protect_particles": cfg.protect_particles},
            modified_fraction=0.0,
            protected_fraction=prot_count / max(1.0, raw_count) if raw_count > 0 else 0.0,
        )

    if chosen in {"inpaint_telea", "inpaint_ns"}:
        flag = cv2.INPAINT_TELEA if chosen == "inpaint_telea" else cv2.INPAINT_NS
        if chosen == "inpaint_telea" and cfg.inpaint_method.strip().lower() == "ns":
            flag = cv2.INPAINT_NS
        radius = max(1, int(cfg.inpaint_radius))
        if img.ndim == 2:
            suppressed = cv2.inpaint(img, effective_mask, radius, flag)
        else:
            suppressed = cv2.inpaint(img, effective_mask, radius, flag)
    elif chosen == "directional_filter":
        suppressed = _directional_interpolate(img, grid_result, effective_mask, cfg.local_bg_band_px)
    else:
        local_bg = _estimate_local_background(
            img,
            grid_result.combined_mask,
            grid_result.particle_protection_mask,
            cfg.local_bg_band_px,
        )
        # Full strength inside effective_mask with a 1px feathered outer collar to avoid hard seams.
        eff_f = (effective_mask > 0).astype(np.float32)
        collar = cv2.GaussianBlur(eff_f, (3, 3), sigmaX=0.8, sigmaY=0.8)
        feather = np.where(effective_mask > 0, 1.0, collar)

        img_f = img.astype(np.float32)
        if chosen == "local_background":
            alpha = feather
            if img_f.ndim == 3:
                alpha = alpha[:, :, None]
            out_f = (1.0 - alpha) * img_f + alpha * local_bg
        else:
            # soft_suppression: lift dark grid ink toward local paper background
            # while leaving bright highlights and unprotected particles untouched.
            strength = float(np.clip(cfg.soft_strength, 0.0, 1.0))
            alpha = feather * strength
            if img_f.ndim == 3:
                alpha = alpha[:, :, None]
            deficit = np.maximum(0.0, local_bg - img_f)
            out_f = img_f + alpha * deficit
        suppressed = np.clip(out_f, 0, 255).astype(np.uint8)

    # Track pixels noticeably altered (> 1 gray level).
    diff = np.abs(suppressed.astype(np.int16) - img.astype(np.int16))
    changed = (diff.max(axis=2) > 1) if diff.ndim == 3 else (diff > 1)
    modified_fraction = float(np.count_nonzero(changed)) / total_px
    protected_fraction = prot_count / max(1.0, raw_count) if raw_count > 0 else 0.0

    return GridSuppressionResult(
        method=chosen,
        suppressed_image=suppressed,
        minimal_enhanced_image=minimal_copy,
        effective_mask=effective_mask,
        params={
            "soft_strength": float(cfg.soft_strength),
            "local_bg_band_px": int(cfg.local_bg_band_px),
            "inpaint_radius": int(cfg.inpaint_radius),
            "protect_particles": bool(cfg.protect_particles),
        },
        modified_fraction=modified_fraction,
        protected_fraction=protected_fraction,
    )


def compare_suppression_methods(
    image: np.ndarray,
    grid_result: GridDetectionResult,
    cfg: GridSuppressionConfig,
) -> Dict[str, GridSuppressionResult]:
    """Run all configured Module 2.6 suppression variants for comparison."""

    results: Dict[str, GridSuppressionResult] = {}
    for method in (
        "inpaint_telea",
        "inpaint_ns",
        "directional_filter",
        "local_background",
        "soft_suppression",
    ):
        results[method] = suppress_grid(image, grid_result, cfg, method=method)
    return results


def render_suppression_debug_overlay(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    suppression_result: GridSuppressionResult,
) -> np.ndarray:
    """Create a diagnostic 3-panel strip: before | heatmap of |diff| | after."""

    b = _ensure_uint8_image(before_bgr)
    a = _ensure_uint8_image(after_bgr)
    if b.ndim == 2:
        b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)

    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    diff_vis = np.clip(diff * 3, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(diff_vis, cv2.COLORMAP_INFERNO)

    h, w = b.shape[:2]
    max_w = 900
    if w > max_w:
        scale = float(max_w) / float(w)
        size = (max_w, max(1, int(round(h * scale))))
        b = cv2.resize(b, size, interpolation=cv2.INTER_AREA)
        heatmap = cv2.resize(heatmap, size, interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    return np.hstack([b, heatmap, a])


__all__ = [
    "compare_suppression_methods",
    "render_suppression_debug_overlay",
    "suppress_grid",
]
