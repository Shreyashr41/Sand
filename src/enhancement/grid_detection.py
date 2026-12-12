"""SandVision Module 2.5 — Multi-approach grid line detection with 7x9 geometry prior."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import GridDetectionConfig
from .models import EnhancedInputRecord, GridDetectionResult


def _odd_at_least(value: int, minimum: int = 3) -> int:
    val = max(int(minimum), int(value))
    return val if val % 2 == 1 else val + 1


def _to_bgr_and_gray(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    if image is None or image.size == 0:
        raise ValueError("Input image for grid detection is empty.")
    if image.ndim == 2:
        gray_u8 = np.clip(image, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
        return bgr, gray_u8, False
    if image.ndim == 3 and image.shape[2] == 3:
        bgr = np.clip(image, 0, 255).astype(np.uint8)
        gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return bgr, gray_u8, True
    raise ValueError(f"Unsupported image shape for grid detection: {image.shape!r}")


def _smooth_background(arr: np.ndarray, sigma_full: float = 90.0) -> np.ndarray:
    """Fast 0.25x downsampled Gaussian background estimate."""

    h, w = arr.shape[:2]
    scale = 0.25 if min(h, w) >= 256 else 0.5
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))
    small = cv2.resize(arr.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    sigma_s = max(2.0, sigma_full * scale)
    blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _compute_particle_protection_mask(
    bgr: np.ndarray,
    gray_f: np.ndarray,
    is_color: bool,
    cfg: GridDetectionConfig,
) -> np.ndarray:
    """Identify coarse blobs, chromatic sand grains, and bright grains to protect."""

    h, w = gray_f.shape[:2]
    bg_gray = _smooth_background(gray_f, sigma_full=max(24.0, min(h, w) * 0.035))
    dark_drop = np.maximum(0.0, bg_gray - gray_f)

    # 1. Broad 2D dark blobs wider than printed grid lines (rejects lines & + crossings).
    blob_k = _odd_at_least(
        min(cfg.particle_blob_min_width_px, max(7, min(h, w) // 10)),
        minimum=7,
    )
    # Ensure blob kernel exceeds max grid line diameter so thin lines vanish.
    min_blob = _odd_at_least(2 * cfg.max_line_half_width_px + 3, minimum=7)
    if min(h, w) >= min_blob * 4:
        blob_k = max(blob_k, min_blob)

    dark_bin = (dark_drop >= float(cfg.particle_protection_min_dark_drop)).astype(np.uint8) * 255
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blob_k, blob_k))
    broad_blobs = cv2.morphologyEx(dark_bin, cv2.MORPH_OPEN, ellipse)
    if np.any(broad_blobs):
        broad_blobs = cv2.dilate(broad_blobs, np.ones((3, 3), dtype=np.uint8), iterations=1)

    # 2. Chromatic sand particles relative to local paper tint in CIE LAB.
    chromatic = np.zeros((h, w), dtype=np.uint8)
    if is_color and cfg.particle_protection_sat_diff > 0:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_a = _smooth_background(lab[:, :, 1], sigma_full=max(24.0, min(h, w) * 0.035))
        bg_b = _smooth_background(lab[:, :, 2], sigma_full=max(24.0, min(h, w) * 0.035))
        delta_ab = np.hypot(lab[:, :, 1] - bg_a, lab[:, :, 2] - bg_b)
        is_chrom = (delta_ab >= float(cfg.particle_protection_sat_diff)) & (
            (dark_drop >= 0.5 * float(cfg.particle_protection_min_dark_drop))
            | (np.abs(gray_f - bg_gray) >= 12.0)
        )
        chromatic[is_chrom] = 255

    # 3. Bright specular/quartz particles significantly brighter than paper.
    bright_grains = np.zeros((h, w), dtype=np.uint8)
    bright_grains[(gray_f - bg_gray) >= 18.0] = 255

    combined = cv2.bitwise_or(broad_blobs, chromatic)
    combined = cv2.bitwise_or(combined, bright_grains)
    return combined


def _masked_projection(
    response: np.ndarray,
    protection_mask: np.ndarray,
    axis: int,
) -> np.ndarray:
    """Compute 1D line projection excluding particle-protected pixels when possible."""

    valid = (protection_mask == 0).astype(np.float32)
    resp_f = response.astype(np.float32) * valid
    dim_other = float(response.shape[axis])
    counts = np.maximum(valid.sum(axis=axis), 0.25 * dim_other)
    proj = resp_f.sum(axis=axis) / counts
    # Light 1D smoothing across perpendicular axis.
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    return np.convolve(proj, kernel, mode="same")


def _hough_support_1d(
    binary_resp: np.ndarray,
    *,
    horizontal: bool,
    cfg: GridDetectionConfig,
) -> Tuple[np.ndarray, int]:
    """Run HoughLinesP and project detected segment support onto the perpendicular axis."""

    h, w = binary_resp.shape[:2]
    axis_len = h if horizontal else w
    span_len = w if horizontal else h
    support = np.zeros(axis_len, dtype=np.float32)
    if not cfg.use_hough or np.count_nonzero(binary_resp) == 0:
        return support, 0

    min_len = max(12, int(round(cfg.hough_min_line_fraction * span_len)))
    thresh = max(20, int(round(cfg.hough_threshold * min(1.0, span_len / 2000.0))))
    max_gap = max(6, int(round(cfg.hough_max_line_gap_px * min(1.0, span_len / 1500.0))))
    lines = cv2.HoughLinesP(
        binary_resp,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=thresh,
        minLineLength=min_len,
        maxLineGap=max_gap,
    )
    if lines is None:
        return support, 0

    count = 0
    max_dev = float(cfg.max_angle_deviation_deg)
    for seg in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [int(v) for v in seg]
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < float(min_len):
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if horizontal:
            dev = abs((angle + 90.0) % 180.0 - 90.0)
            if dev > max_dev:
                continue
            pos = int(round(0.5 * (y1 + y2)))
            lo = max(0, pos - 2)
            hi = min(axis_len, pos + 3)
            support[lo:hi] += abs(dx) / float(max(1, span_len))
            count += 1
        else:
            dev = abs(abs(angle) - 90.0)
            if dev > max_dev:
                continue
            pos = int(round(0.5 * (x1 + x2)))
            lo = max(0, pos - 2)
            hi = min(axis_len, pos + 3)
            support[lo:hi] += abs(dy) / float(max(1, span_len))
            count += 1

    support = np.clip(support, 0.0, 1.5)
    return support, count


def _find_free_peaks(score: np.ndarray, min_dist: int, min_val: float) -> List[int]:
    """Greedy peak picker used when geometry prior is disabled."""

    n = len(score)
    order = np.argsort(score)[::-1]
    peaks: List[int] = []
    for idx in order:
        val = float(score[idx])
        if val < min_val:
            break
        if all(abs(int(idx) - p) >= min_dist for p in peaks):
            peaks.append(int(idx))
    return sorted(peaks)


def _track_and_build_line_mask(
    resp_dir: np.ndarray,
    bh_perp: np.ndarray,
    protection_mask: np.ndarray,
    center_est: float,
    hough_support: np.ndarray,
    *,
    horizontal: bool,
    cfg: GridDetectionConfig,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Track slight line curvature across strips and return (mask, mean_pos, confidence)."""

    h, w = resp_dir.shape[:2]
    axis_len = h if horizontal else w
    span_len = w if horizontal else h

    # Strip-wise peak tracking along the line span.
    n_strips = 8 if span_len >= 320 else 4
    edges = np.linspace(0, span_len, n_strips + 1, dtype=int)
    strip_win = max(6, min(14, cfg.line_half_width_px * 3))
    lo = max(0, int(round(center_est)) - strip_win)
    hi = min(axis_len, int(round(center_est)) + strip_win + 1)
    if hi <= lo:
        return None, float(center_est), 0.0

    xs_fit: List[float] = []
    ys_fit: List[float] = []
    ws_fit: List[float] = []
    min_strip_val = max(3.5, 0.30 * float(cfg.blackhat_threshold))

    for s in range(n_strips):
        a, b = int(edges[s]), int(edges[s + 1])
        if b <= a:
            continue
        if horizontal:
            strip = resp_dir[lo:hi, a:b]
            prot = protection_mask[lo:hi, a:b]
        else:
            strip = resp_dir[a:b, lo:hi]
            prot = protection_mask[a:b, lo:hi]
        valid = (prot == 0).astype(np.float32)
        if horizontal:
            counts = np.maximum(valid.sum(axis=1), 0.2 * float(b - a))
            prof = (strip.astype(np.float32) * valid).sum(axis=1) / counts
        else:
            counts = np.maximum(valid.sum(axis=0), 0.2 * float(b - a))
            prof = (strip.astype(np.float32) * valid).sum(axis=0) / counts

        if prof.size == 0:
            continue
        best_rel = int(np.argmax(prof))
        best_val = float(prof[best_rel])
        if best_val >= min_strip_val:
            xs_fit.append(0.5 * float(a + b - 1))
            ys_fit.append(float(lo + best_rel))
            ws_fit.append(best_val)

    span_coords = np.arange(span_len, dtype=np.float32)
    if len(xs_fit) >= 4:
        deg = 2 if len(xs_fit) >= 5 else 1
        x_arr = np.asarray(xs_fit, dtype=np.float64)
        y_arr = np.asarray(ys_fit, dtype=np.float64)
        w_arr = np.asarray(ws_fit, dtype=np.float64)
        # Mildly regularized polynomial fit bounded near center_est.
        coeffs = np.polyfit(x_arr / max(1.0, float(span_len)), y_arr, deg=deg, w=w_arr)
        curve = np.polyval(coeffs, span_coords / max(1.0, float(span_len)))
        curve = np.clip(curve, center_est - strip_win, center_est + strip_win)
    elif len(xs_fit) >= 1:
        med_y = float(np.average(ys_fit, weights=ws_fit))
        curve = np.full(span_len, med_y, dtype=np.float32)
    else:
        curve = np.full(span_len, float(center_est), dtype=np.float32)

    curve_i = np.clip(np.rint(curve).astype(np.int32), 0, axis_len - 1)
    mean_pos = float(np.mean(curve))

    # Evaluate ink evidence inside the tracked band.
    band_hw = max(2, int(cfg.line_half_width_px))
    ink_thresh = max(4.0, 0.35 * float(cfg.blackhat_threshold))

    # Build band mask efficiently via vectorized indexing.
    band_offsets = np.arange(-band_hw, band_hw + 1, dtype=np.int32)
    line_mask = np.zeros((h, w), dtype=np.uint8)

    if horizontal:
        cols = np.arange(w, dtype=np.int32)
        ys_mat = np.clip(curve_i[None, :] + band_offsets[:, None], 0, h - 1)
        bh_band = bh_perp[ys_mat, cols[None, :]]
        prot_band = protection_mask[ys_mat, cols[None, :]]
        core_band = np.abs(band_offsets)[:, None] <= max(1, band_hw - 1)
        ink_hit = ((bh_band >= ink_thresh) | (core_band & (bh_band >= 0.6 * ink_thresh))) & (
            prot_band == 0
        )
        # Support fraction along the line span (any ink pixel in column).
        col_has_ink = np.any((bh_band >= ink_thresh) & (prot_band == 0), axis=0)
        non_prot_cols = np.any(prot_band == 0, axis=0)
        support_frac = float(np.count_nonzero(col_has_ink)) / float(
            max(1, np.count_nonzero(non_prot_cols))
        )
        mean_strength = float(np.mean(np.max(bh_band, axis=0)[col_has_ink])) if np.any(col_has_ink) else 0.0
        line_mask[ys_mat[ink_hit], np.broadcast_to(cols[None, :], ys_mat.shape)[ink_hit]] = 255
    else:
        rows = np.arange(h, dtype=np.int32)
        xs_mat = np.clip(curve_i[:, None] + band_offsets[None, :], 0, w - 1)
        bh_band = bh_perp[rows[:, None], xs_mat]
        prot_band = protection_mask[rows[:, None], xs_mat]
        core_band = np.abs(band_offsets)[None, :] <= max(1, band_hw - 1)
        ink_hit = ((bh_band >= ink_thresh) | (core_band & (bh_band >= 0.6 * ink_thresh))) & (
            prot_band == 0
        )
        row_has_ink = np.any((bh_band >= ink_thresh) & (prot_band == 0), axis=1)
        non_prot_rows = np.any(prot_band == 0, axis=1)
        support_frac = float(np.count_nonzero(row_has_ink)) / float(
            max(1, np.count_nonzero(non_prot_rows))
        )
        mean_strength = float(np.mean(np.max(bh_band, axis=1)[row_has_ink])) if np.any(row_has_ink) else 0.0
        line_mask[np.broadcast_to(rows[:, None], xs_mat.shape)[ink_hit], xs_mat[ink_hit]] = 255

    # Check Hough overlap around tracked center.
    c_i = int(np.clip(round(mean_pos), 0, axis_len - 1))
    h_lo, h_hi = max(0, c_i - 4), min(axis_len, c_i + 5)
    hough_hit = float(np.max(hough_support[h_lo:h_hi])) if h_hi > h_lo else 0.0

    # Combine support, strength, and Hough confirmation into confidence [0, 1].
    strength_score = min(1.0, mean_strength / max(15.0, 3.0 * float(cfg.blackhat_threshold)))
    support_score = min(1.0, support_frac / max(0.35, float(cfg.min_line_support_fraction) * 2.5))
    hough_score = min(1.0, hough_hit / 0.5)
    conf = float(0.45 * strength_score + 0.40 * support_score + 0.15 * hough_score)

    if support_frac < float(cfg.min_line_support_fraction) or mean_strength < ink_thresh:
        return None, mean_pos, conf

    # Optional directional dilation perpendicular to the line to catch soft ink edges.
    if cfg.mask_dilate_px > 0:
        d_px = int(cfg.mask_dilate_px)
        k_shape = (2 * d_px + 1, 1) if horizontal else (1, 2 * d_px + 1)
        line_mask = cv2.dilate(line_mask, np.ones(k_shape, dtype=np.uint8), iterations=1)
        line_mask[protection_mask > 0] = 0

    return line_mask, mean_pos, float(np.clip(conf, 0.0, 1.0))


def detect_grid(
    image: np.ndarray,
    cfg: GridDetectionConfig,
    *,
    record: Optional[EnhancedInputRecord] = None,
) -> GridDetectionResult:
    """Detect horizontal and vertical grid lines using 4 complementary CV signals."""

    bgr, gray_u8, is_color = _to_bgr_and_gray(image)
    h, w = gray_u8.shape[:2]
    gray_f = gray_u8.astype(np.float32)

    # 1. Particle protection mask (coarse blobs, colored grains, bright grains).
    protection_mask = _compute_particle_protection_mask(bgr, gray_f, is_color, cfg)

    # 2. Directional morphology (Approach A): perpendicular closing black-hat + parallel opening.
    perp_k = _odd_at_least(
        min(2 * cfg.max_line_half_width_px + 7, max(9, min(h, w) // 8)),
        minimum=9,
    )
    thick_k = max(1, int(cfg.morph_kernel_thickness_px))
    if thick_k > 3:
        thick_k = 3
    bh_v = cv2.morphologyEx(
        gray_u8,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (thick_k, perp_k)),
    )
    bh_h = cv2.morphologyEx(
        gray_u8,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (perp_k, thick_k)),
    )

    # Use particle-masked response for projections & Hough so grain clusters don't trigger lines.
    bh_v_clean = bh_v.copy()
    bh_h_clean = bh_h.copy()
    bh_v_clean[protection_mask > 0] = 0
    bh_h_clean[protection_mask > 0] = 0

    open_h = _odd_at_least(min(cfg.morph_kernel_length_px, max(15, min(61, w // 4))), minimum=15)
    open_v = _odd_at_least(min(cfg.morph_kernel_length_px, max(15, min(61, h // 4))), minimum=15)

    if cfg.use_directional_morphology:
        resp_h = cv2.morphologyEx(
            bh_v_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_h, 1))
        )
        resp_v = cv2.morphologyEx(
            bh_h_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, open_v))
        )
    else:
        resp_h = bh_v_clean
        resp_v = bh_h_clean

    # 3. Approach B: HoughLinesP support on directional responses.
    bin_thresh = max(5.0, float(cfg.blackhat_threshold))
    bin_h = (resp_h.astype(np.float32) >= bin_thresh).astype(np.uint8) * 255
    bin_v = (resp_v.astype(np.float32) >= bin_thresh).astype(np.uint8) * 255
    hough_h, hough_h_cnt = _hough_support_1d(bin_h, horizontal=True, cfg=cfg)
    hough_v, hough_v_cnt = _hough_support_1d(bin_v, horizontal=False, cfg=cfg)

    # 4. Approach C: Directional projection profiles.
    if cfg.use_projection:
        proj_h = _masked_projection(resp_h, protection_mask, axis=1)
        proj_v = _masked_projection(resp_v, protection_mask, axis=0)
    else:
        proj_h = resp_h.astype(np.float32).mean(axis=1)
        proj_v = resp_v.astype(np.float32).mean(axis=0)

    # Combined 1D line score for peak selection.
    score_h = proj_h + 15.0 * hough_h
    score_v = proj_v + 15.0 * hough_v

    # 5. Approach D: 7x9 physical geometry prior + search window refinement.
    win_h = max(10, min(int(cfg.projection_search_window_px), max(10, h // 10)))
    win_v = max(10, min(int(cfg.projection_search_window_px), max(10, w // 10)))

    if cfg.use_geometry_prior:
        mh = float(cfg.safe_margin_fraction) * float(h)
        mw = float(cfg.safe_margin_fraction) * float(w)
        y_priors = np.linspace(mh, max(mh + 1.0, float(h - 1) - mh), cfg.expected_rows + 1)
        x_priors = np.linspace(mw, max(mw + 1.0, float(w - 1) - mw), cfg.expected_columns + 1)
        cand_h: List[float] = []
        for yp in y_priors:
            lo = max(0, int(round(yp)) - win_h)
            hi = min(h, int(round(yp)) + win_h + 1)
            if hi > lo:
                peak_y = lo + int(np.argmax(score_h[lo:hi]))
                if not cand_h or abs(peak_y - cand_h[-1]) >= 8:
                    cand_h.append(float(peak_y))
        cand_v: List[float] = []
        for xp in x_priors:
            lo = max(0, int(round(xp)) - win_v)
            hi = min(w, int(round(xp)) + win_v + 1)
            if hi > lo:
                peak_x = lo + int(np.argmax(score_v[lo:hi]))
                if not cand_v or abs(peak_x - cand_v[-1]) >= 8:
                    cand_v.append(float(peak_x))
    else:
        min_peak_score = max(2.0, 0.15 * float(cfg.blackhat_threshold))
        cand_h = [
            float(y)
            for y in _find_free_peaks(
                score_h, min_dist=max(12, h // (cfg.expected_rows + 4)), min_val=min_peak_score
            )
        ]
        cand_v = [
            float(x)
            for x in _find_free_peaks(
                score_v, min_dist=max(12, w // (cfg.expected_columns + 4)), min_val=min_peak_score
            )
        ]

    # 6. Track curves and build masks + confidences.
    h_mask = np.zeros((h, w), dtype=np.uint8)
    v_mask = np.zeros((h, w), dtype=np.uint8)
    conf_map = np.zeros((h, w), dtype=np.float32)

    h_positions: List[float] = []
    h_confs: List[float] = []
    for cy in cand_h:
        l_mask, pos, conf = _track_and_build_line_mask(
            resp_h,
            bh_v,
            protection_mask,
            cy,
            hough_h,
            horizontal=True,
            cfg=cfg,
        )
        if l_mask is not None and conf >= 0.20:
            h_mask = cv2.bitwise_or(h_mask, l_mask)
            conf_map = np.maximum(conf_map, (l_mask > 0).astype(np.float32) * float(conf))
            h_positions.append(pos)
            h_confs.append(conf)

    v_positions: List[float] = []
    v_confs: List[float] = []
    for cx in cand_v:
        l_mask, pos, conf = _track_and_build_line_mask(
            resp_v,
            bh_h,
            protection_mask,
            cx,
            hough_v,
            horizontal=False,
            cfg=cfg,
        )
        if l_mask is not None and conf >= 0.20:
            v_mask = cv2.bitwise_or(v_mask, l_mask)
            conf_map = np.maximum(conf_map, (l_mask > 0).astype(np.float32) * float(conf))
            v_positions.append(pos)
            v_confs.append(conf)

    combined_mask = cv2.bitwise_or(h_mask, v_mask)
    coverage_fraction = float(np.count_nonzero(combined_mask)) / float(max(1, h * w))

    all_confs = h_confs + v_confs
    mean_line_conf = float(np.mean(all_confs)) if all_confs else 0.0
    if cfg.use_geometry_prior:
        expected_total = float(cfg.expected_rows + 1 + cfg.expected_columns + 1)
        completeness = min(1.0, float(len(all_confs)) / max(1.0, expected_total * 0.75))
        overall_conf = float(np.clip(mean_line_conf * (0.45 + 0.55 * completeness), 0.0, 1.0))
    else:
        overall_conf = float(np.clip(mean_line_conf, 0.0, 1.0))

    morph_snr_h = float(np.max(proj_h)) / max(1.0, float(np.median(proj_h) + 1.0)) if proj_h.size else 0.0
    morph_snr_v = float(np.max(proj_v)) / max(1.0, float(np.median(proj_v) + 1.0)) if proj_v.size else 0.0
    approach_scores: Dict[str, Any] = {
        "directional_morphology": {
            "h_peak_snr": round(morph_snr_h, 3),
            "v_peak_snr": round(morph_snr_v, 3),
            "open_len_h": int(open_h),
            "open_len_v": int(open_v),
        },
        "hough": {
            "enabled": bool(cfg.use_hough),
            "h_segments": int(hough_h_cnt),
            "v_segments": int(hough_v_cnt),
        },
        "projection": {
            "enabled": bool(cfg.use_projection),
            "h_candidates": len(cand_h),
            "v_candidates": len(cand_v),
        },
        "geometry_prior": {
            "enabled": bool(cfg.use_geometry_prior),
            "expected_h_lines": int(cfg.expected_rows + 1),
            "expected_v_lines": int(cfg.expected_columns + 1),
            "detected_h_lines": len(h_positions),
            "detected_v_lines": len(v_positions),
        },
    }

    notes_parts: List[str] = []
    if record is not None and record.calibration_status == "warning":
        notes_parts.append("module1_calibration_warning")
    if len(h_positions) == 0 and len(v_positions) == 0:
        notes_parts.append("no_grid_lines_detected")
    elif overall_conf < 0.35:
        notes_parts.append("low_grid_confidence")

    return GridDetectionResult(
        horizontal_mask=h_mask,
        vertical_mask=v_mask,
        combined_mask=combined_mask,
        confidence_map=conf_map,
        particle_protection_mask=protection_mask,
        horizontal_positions=h_positions,
        vertical_positions=v_positions,
        horizontal_confidences=h_confs,
        vertical_confidences=v_confs,
        overall_confidence=overall_conf,
        coverage_fraction=coverage_fraction,
        approach_scores=approach_scores,
        notes=";".join(notes_parts),
    )


def render_grid_debug_overlay(
    image: np.ndarray,
    result: GridDetectionResult,
) -> np.ndarray:
    """Render semi-transparent overlay of horizontal (red), vertical (cyan), and protected (green) pixels."""

    bgr, _, _ = _to_bgr_and_gray(image)
    overlay = bgr.astype(np.float32)

    h_only = (result.horizontal_mask > 0) & (result.vertical_mask == 0)
    v_only = (result.vertical_mask > 0) & (result.horizontal_mask == 0)
    both = (result.horizontal_mask > 0) & (result.vertical_mask > 0)
    prot = result.particle_protection_mask > 0

    if np.any(prot):
        overlay[prot] = 0.65 * overlay[prot] + 0.35 * np.array([40.0, 210.0, 60.0], dtype=np.float32)
    if np.any(h_only):
        overlay[h_only] = 0.35 * overlay[h_only] + 0.65 * np.array([40.0, 50.0, 240.0], dtype=np.float32)
    if np.any(v_only):
        overlay[v_only] = 0.35 * overlay[v_only] + 0.65 * np.array([240.0, 200.0, 40.0], dtype=np.float32)
    if np.any(both):
        overlay[both] = 0.25 * overlay[both] + 0.75 * np.array([240.0, 60.0, 240.0], dtype=np.float32)

    return np.clip(overlay, 0, 255).astype(np.uint8)


__all__ = [
    "detect_grid",
    "render_grid_debug_overlay",
]
