"""Distance-invariant multi-scale 7x9 crosshair detector.

The detector looks for the four dark-blue ``+`` marks printed at the corners of
the 7x9 sampling grid.  A plus-shaped matched filter (with negative diagonal
quadrants) is evaluated at several radii and two image resolutions, making the
detection independent of how close the camera was to the sheet.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import Settings, load_settings
from .geometry import (
    expand_quad_margin,
    order_quad_points,
    quad_area_fraction,
    quad_aspect_ratio,
    quad_interior_angles,
)
from .models import CrosshairPeak, DetectionResult

TARGET_ASPECT = 9.0 / 7.0


def _build_cross_kernel(radius: int) -> np.ndarray:
    """Build the normalised plus template used by the matched filter."""

    radius = max(1, int(radius))
    size = 2 * radius + 1
    center = radius

    if radius <= 5:
        trim = 1
        half_thick = 1
        quad_offset = 3
    else:
        trim = 2
        half_thick = max(1, min(6, radius // 8))
        quad_offset = max(4, half_thick + 3)

    kernel = np.zeros((size, size), dtype=np.float32)

    arm_y = slice(max(0, center - half_thick), min(size, center + half_thick + 1))
    arm_x = slice(max(0, center - half_thick), min(size, center + half_thick + 1))
    span_y = slice(max(0, trim), min(size, size - trim))
    span_x = slice(max(0, trim), min(size, size - trim))

    kernel[arm_y, span_x] = 1.0
    kernel[span_y, arm_x] = 1.0

    pos_sum = float(kernel.sum())
    if pos_sum <= 0.0:
        return kernel

    yy, xx = np.mgrid[0:size, 0:size]
    quad_mask = (np.abs(yy - center) >= quad_offset) & (np.abs(xx - center) >= quad_offset)
    kernel[quad_mask] = -1.2

    neg_sum = float(-kernel[quad_mask].sum())
    if neg_sum > 0.0:
        kernel[quad_mask] *= (0.9 * pos_sum) / neg_sum

    return kernel


def _extract_peaks(resp: np.ndarray, max_peaks: int, nms_radius: int) -> List[Tuple[int, int, float]]:
    """Greedily take the strongest peaks with circular non-max suppression."""

    work = np.array(resp, dtype=np.float32, copy=True)
    height, width = work.shape[:2]
    peaks: List[Tuple[int, int, float]] = []
    radius = max(1, int(nms_radius))

    for _ in range(max(1, int(max_peaks))):
        index = int(np.argmax(work))
        y, x = divmod(index, width)
        value = float(work[y, x])
        if not np.isfinite(value) or value <= 0.0:
            break
        peaks.append((x, y, value))
        cv2.circle(work, (x, y), radius, 0.0, -1)

    return peaks


def _score_quad(
    peaks: Sequence[CrosshairPeak],
    quad: np.ndarray,
    aspect_ratio: float,
    cfg: Optional[Settings] = None,
) -> float:
    """Combine response, blueness, squareness and 7x9 aspect into one score."""

    cfg = cfg or Settings()
    min_response = min(peak.response for peak in peaks)
    denom = max(1.0, 2.0 * float(cfg.crosshair_min_norm_response))
    response_score = float(np.clip(min_response / denom, 0.0, 1.0))

    min_blue = min(peak.blue_diff for peak in peaks)
    blue_score = float(np.clip(min_blue / 40.0, 0.0, 1.0))

    angles = quad_interior_angles(quad)
    angle_error = float(np.mean(np.abs(angles - 90.0)))
    angle_score = float(np.clip(1.0 - angle_error / 18.0, 0.0, 1.0))

    aspect_score = float(np.clip(1.0 - abs(aspect_ratio - TARGET_ASPECT) / TARGET_ASPECT, 0.0, 1.0))

    return (
        0.45 * response_score
        + 0.20 * blue_score
        + 0.20 * angle_score
        + 0.15 * aspect_score
    )


def _detect_at_resolution(
    small: np.ndarray,
    scale: float,
    radii: Sequence[int],
    cfg: Settings,
) -> Optional[Dict[str, object]]:
    """Evaluate every radius and return the best valid quad at this scale.

    ``small`` is a BGR image (or a grayscale image) and ``scale`` is the factor
    that maps full-resolution coordinates into ``small`` coordinates.
    """

    if small is None or small.size == 0:
        return None

    if small.ndim == 3:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blue = small[:, :, 0].astype(np.int16) - small[:, :, 2].astype(np.int16)
    else:
        gray = small
        blue = np.zeros_like(small, dtype=np.int16)

    gray = gray.astype(np.float32, copy=False)
    height, width = gray.shape[:2]
    if height < 8 or width < 8:
        return None

    min_response = float(cfg.crosshair_min_norm_response)
    max_ink_gray = float(cfg.crosshair_max_ink_gray)
    min_blue_diff = float(cfg.crosshair_min_blue_diff)
    max_peaks = int(cfg.crosshair_max_peaks)
    max_aspect = float(cfg.crosshair_max_aspect_ratio)
    min_angle = float(cfg.crosshair_min_angle_deg)
    max_angle = float(cfg.crosshair_max_angle_deg)
    min_area = float(cfg.min_area_fraction)
    max_area = float(cfg.max_area_fraction)

    best: Optional[Dict[str, object]] = None
    best_key: Optional[Tuple[float, float]] = None

    for radius in radii:
        radius = int(radius)
        if radius < 1:
            continue

        template = _build_cross_kernel(radius)
        pos_sum = float(np.clip(template, 0.0, None).sum())
        bg_kernel = max(21, int(round(radius * 4.5)) | 1)
        background = cv2.GaussianBlur(gray, (bg_kernel, bg_kernel), 0)
        dark = np.clip(background - gray, 0.0, 255.0)
        response = cv2.filter2D(dark, cv2.CV_32F, template) / max(pos_sum, 1.0)

        nms_radius = max(16, min(int(cfg.crosshair_nms_radius_px), int(round(radius * 4.5))))
        raw_peaks = _extract_peaks(response, max_peaks, nms_radius)

        patch_radius = max(2, min(4, radius // 2))
        valid_peaks: List[CrosshairPeak] = []
        for x, y, value in raw_peaks:
            if value < min_response:
                continue

            y0 = max(0, y - patch_radius)
            y1 = min(height, y + patch_radius + 1)
            x0 = max(0, x - patch_radius)
            x1 = min(width, x + patch_radius + 1)
            if y1 <= y0 or x1 <= x0:
                continue

            patch_gray = gray[y0:y1, x0:x1]
            patch_blue = blue[y0:y1, x0:x1]
            darkest = float(patch_gray.min())
            blue_diff = float(patch_blue.max())

            if darkest > max_ink_gray:
                continue
            if blue_diff < min_blue_diff:
                continue

            valid_peaks.append(
                CrosshairPeak(
                    x=float(x),
                    y=float(y),
                    response=float(value),
                    gray=darkest,
                    blue_diff=blue_diff,
                    radius=radius,
                )
            )

        if len(valid_peaks) < 4:
            continue

        candidates = valid_peaks[:10]
        for combo in itertools.combinations(candidates, 4):
            quad = order_quad_points(np.asarray([[p.x, p.y] for p in combo], dtype=np.float32))

            area_fraction = quad_area_fraction(quad, (height, width))
            if area_fraction < min_area or area_fraction > max_area:
                continue

            aspect_ratio = quad_aspect_ratio(quad)
            if aspect_ratio > max_aspect or aspect_ratio < (1.0 / max_aspect):
                continue

            angles = quad_interior_angles(quad)
            if float(angles.min()) < min_angle or float(angles.max()) > max_angle:
                continue

            score = _score_quad(combo, quad, aspect_ratio, cfg)
            key = (min(p.response for p in combo), float(score))
            if best_key is None or key > best_key:
                best_key = key
                response_score = float(
                    np.clip(key[0] / max(1.0, 2.0 * min_response), 0.0, 1.0)
                )
                confidence = float(np.clip(0.6 * score + 0.4 * response_score, 0.0, 1.0))
                best = {
                    "quad": quad,
                    "combo_peaks": tuple(combo),
                    "confidence": confidence,
                    "score": float(score),
                    "aspect_ratio": float(aspect_ratio),
                    "area_fraction": float(area_fraction),
                    "radius": radius,
                    "bg_kernel": bg_kernel,
                    "peak_count": len(raw_peaks),
                    "valid_peak_count": len(valid_peaks),
                    "min_response": float(key[0]),
                }

    return best


def _map_to_full(point: Sequence[float], scale: float) -> Tuple[float, float]:
    """Map a resized-image pixel centre back to full-resolution coordinates."""

    if scale <= 0.0:
        return float(point[0]), float(point[1])
    if abs(scale - 1.0) < 1e-9:
        return float(point[0]), float(point[1])
    return (float(point[0]) + 0.5) / scale - 0.5, (float(point[1]) + 0.5) / scale - 0.5


def _refine_corner(
    image: np.ndarray,
    point: Sequence[float],
    radius: int,
    scale: float,
    cfg: Settings,
) -> Tuple[float, float]:
    """Refine one corner at full resolution using a darkness/blue centroid."""

    height, width = image.shape[:2]
    cx, cy = float(point[0]), float(point[1])
    # The search window scales with the winning radius and the image scale.
    window = int(round(max(5.0, min(120.0, 2.0 * float(radius) / max(scale, 1e-6)))))
    x0 = max(0, int(math.floor(cx - window)))
    y0 = max(0, int(math.floor(cy - window)))
    x1 = min(width, int(math.ceil(cx + window)) + 1)
    y1 = min(height, int(math.ceil(cy + window)) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return cx, cy

    patch = image[y0:y1, x0:x1]
    if patch.ndim == 3:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blue = patch[:, :, 0].astype(np.int16) - patch[:, :, 2].astype(np.int16)
    else:
        gray = patch.astype(np.float32)
        blue = np.zeros_like(gray, dtype=np.int16)

    bg_kernel = max(21, int(round(radius * 4.5 / max(scale, 1e-6))) | 1)
    if bg_kernel >= min(gray.shape):
        bg_kernel = max(3, (min(gray.shape) - 1) | 1)
    background = cv2.GaussianBlur(gray, (bg_kernel, bg_kernel), 0)
    darkness = np.clip(background - gray, 0.0, 255.0)

    max_darkness = float(darkness.max())
    if max_darkness < 5.0:
        return cx, cy

    ink_mask = darkness >= max(6.0, 0.35 * max_darkness)
    blue_norm = np.clip(blue.astype(np.float32) / 40.0, 0.0, 1.0)
    weights = darkness * (0.4 + 0.6 * blue_norm) * ink_mask.astype(np.float32)

    total = float(weights.sum())
    if total <= 1e-6:
        return cx, cy

    ys, xs = np.mgrid[0:weights.shape[0], 0:weights.shape[1]]
    refined_x = float((weights * xs).sum() / total) + x0
    refined_y = float((weights * ys).sum() / total) + y0

    # If the centroid jumped unrealistically far, trust the peak location.
    if math.hypot(refined_x - cx, refined_y - cy) > 0.75 * window:
        return cx, cy
    return refined_x, refined_y


def detect_crosshair_quad(image: np.ndarray, cfg: Optional[Settings] = None) -> DetectionResult:
    """Detect the four blue corner marks of the 7x9 grid.

    Pass 1 runs at ``crosshair_max_dim``; pass 2 is only attempted when pass 1
    finds nothing, using the higher-resolution radii.
    """

    cfg = cfg or load_settings()
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return DetectionResult(
            success=False,
            method="crosshair_quad",
            quad=None,
            confidence=0.0,
            notes="invalid_image",
        )

    height, width = image.shape[:2]
    max_dim = max(height, width)

    # ---- Pass 1 -------------------------------------------------------
    max_dim_1 = max(1, int(cfg.crosshair_max_dim))
    scale_1 = min(1.0, max_dim_1 / float(max_dim)) if max_dim > 0 else 1.0
    if scale_1 < 1.0:
        small = cv2.resize(
            image,
            (max(1, int(round(width * scale_1))), max(1, int(round(height * scale_1)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image

    best = _detect_at_resolution(small, scale_1, cfg.crosshair_radii_px, cfg)
    pass_used = 1
    scale_used = scale_1

    # ---- Pass 2 (fallback only) --------------------------------------
    if best is None:
        max_dim_2 = max(1, int(cfg.crosshair_highres_max_dim))
        scale_2 = min(1.0, max_dim_2 / float(max_dim)) if max_dim > 0 else 1.0
        if scale_2 < 1.0:
            small_2 = cv2.resize(
                image,
                (max(1, int(round(width * scale_2))), max(1, int(round(height * scale_2)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small_2 = image
        best = _detect_at_resolution(small_2, scale_2, cfg.crosshair_highres_radii_px, cfg)
        pass_used = 2
        scale_used = scale_2

    if best is None:
        return DetectionResult(
            success=False,
            method="crosshair_quad",
            quad=None,
            confidence=0.0,
            notes="no_valid_crosshair_quad",
        )

    quad_small = np.asarray(best["quad"], dtype=np.float32).reshape(4, 2)
    radius = int(best["radius"])

    # ---- Full-resolution refinement ---------------------------------
    refined_points: List[Tuple[float, float]] = []
    for point in quad_small:
        mapped = _map_to_full(point, scale_used)
        refined = _refine_corner(image, mapped, radius, scale_used, cfg)
        refined_points.append(
            (
                float(np.clip(refined[0], 0.0, width - 1.0)),
                float(np.clip(refined[1], 0.0, height - 1.0)),
            )
        )

    quad = order_quad_points(np.asarray(refined_points, dtype=np.float32))
    quad = expand_quad_margin(quad, float(cfg.crosshair_margin_fraction), image.shape[:2])
    aspect_ratio = quad_aspect_ratio(quad)
    area_fraction = quad_area_fraction(quad, (height, width))

    # Associate the winning peaks with the ordered/refined corners.
    full_peaks: List[CrosshairPeak] = []
    combo_peaks = list(best.get("combo_peaks", ()))  # type: ignore[arg-type]
    if len(combo_peaks) == 4:
        remaining = list(combo_peaks)
        for corner, (rx, ry) in zip(quad_small, refined_points):
            nearest = min(
                range(len(remaining)),
                key=lambda index: (remaining[index].x - corner[0]) ** 2
                + (remaining[index].y - corner[1]) ** 2,
            )
            peak = remaining.pop(nearest)
            full_peaks.append(
                CrosshairPeak(
                    x=float(rx),
                    y=float(ry),
                    response=peak.response,
                    gray=peak.gray,
                    blue_diff=peak.blue_diff,
                    radius=peak.radius,
                )
            )

    notes = (
        f"pass={pass_used} radius={radius} bg_kernel={best['bg_kernel']} "
        f"peaks={best['peak_count']} valid_peaks={best['valid_peak_count']} "
        f"min_response={best['min_response']:.2f} score={best['score']:.3f}"
    )

    return DetectionResult(
        success=True,
        method="crosshair_quad",
        quad=quad,
        confidence=float(best["confidence"]),
        aspect_ratio=float(aspect_ratio),
        area_fraction=float(area_fraction),
        notes=notes,
        peaks=full_peaks,
    )


__all__ = ["detect_crosshair_quad"]
