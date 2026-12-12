"""Module 3.7 & 3.10 — Candidate evaluation, balanced selection & manual-review gating."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import SegmentationQualityConfig, SelectionConfig
from .metrics import compute_mask_iou, compute_proxy_metrics
from .models import (
    BackgroundEstimate,
    CandidateEvaluation,
    CandidateMaskResult,
    SegmentationSelectionResult,
)

FINE_CATEGORIES = {"53 M", "75 M", "106 M"}


def _fg_plausibility_score(fg_pct: float, qcfg: SegmentationQualityConfig) -> float:
    fg_frac = fg_pct / 100.0
    if fg_frac < qcfg.min_foreground_fraction:
        return max(0.0, fg_frac / max(qcfg.min_foreground_fraction, 1e-6)) * 0.4
    if fg_frac > qcfg.max_foreground_fraction:
        over = (fg_frac - qcfg.max_foreground_fraction) / max(1.0 - qcfg.max_foreground_fraction, 1e-6)
        return max(0.0, 0.4 * (1.0 - over))
    # Smoothly favor realistic 1%..35% particle coverage without rewarding inflation.
    if fg_pct <= 1.0:
        return 0.70 + 0.30 * fg_pct
    if fg_pct <= 35.0:
        return 1.0
    return max(0.45, 1.0 - (fg_pct - 35.0) / 50.0)


def evaluate_and_select_candidates(
    image_bgr: np.ndarray,
    candidates: List[CandidateMaskResult],
    *,
    category: str = "",
    bg_estimate: Optional[BackgroundEstimate] = None,
    grid_mask: Optional[np.ndarray] = None,
    sel_cfg: Optional[SelectionConfig] = None,
    q_cfg: Optional[SegmentationQualityConfig] = None,
) -> SegmentationSelectionResult:
    """Evaluate all candidate masks with proxy metrics and select the best balanced mask."""

    sel_cfg = sel_cfg or SelectionConfig()
    q_cfg = q_cfg or SegmentationQualityConfig()

    if not candidates:
        return SegmentationSelectionResult(
            selected_method=None,
            status="review",
            review_reasons=["no_candidate_masks_generated"],
        )

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    mask_map: Dict[str, np.ndarray] = {c.method_name: c.mask for c in candidates}
    disagreement_matrix: Dict[str, Dict[str, float]] = {}
    for c_a in candidates:
        row: Dict[str, float] = {}
        for c_b in candidates:
            iou = compute_mask_iou(c_a.mask, c_b.mask)
            row[c_b.method_name] = round(1.0 - iou, 4)
        disagreement_matrix[c_a.method_name] = row

    evaluations: List[CandidateEvaluation] = []
    is_fine_cat = category in FINE_CATEGORIES

    for cand in candidates:
        other_masks = {k: v for k, v in mask_map.items() if k != cand.method_name}
        m = compute_proxy_metrics(
            image_bgr,
            cand.mask,
            bg_estimate=bg_estimate,
            grid_mask=grid_mask,
            grad_mag=grad_mag,
            other_masks=other_masks,
            processing_time_ms=cand.processing_time_ms,
        )

        reasons: List[str] = []
        if cand.mask.shape[:2] != (h, w):
            reasons.append("dimension_mismatch")
        if m.invalid_pixel_count > 0:
            reasons.append(f"invalid_pixel_values:{m.invalid_pixel_count}")

        fg_frac = m.foreground_percentage / 100.0
        if not q_cfg.allow_empty_mask and fg_frac < q_cfg.min_foreground_fraction:
            reasons.append(
                f"insufficient_foreground:{fg_frac:.5f}<{q_cfg.min_foreground_fraction:.5f}"
            )
        if fg_frac > q_cfg.max_foreground_fraction:
            reasons.append(
                f"excessive_foreground:{fg_frac:.4f}>{q_cfg.max_foreground_fraction:.4f}"
            )
        if m.background_contamination > q_cfg.max_background_noise_fraction:
            reasons.append(
                f"background_contamination:{m.background_contamination:.4f}>{q_cfg.max_background_noise_fraction:.4f}"
            )
        if m.connected_component_count > 0 and m.boundary_edge_alignment < q_cfg.min_boundary_edge_score:
            reasons.append(
                f"weak_boundary_alignment:{m.boundary_edge_alignment:.3f}<{q_cfg.min_boundary_edge_score:.3f}"
            )

        noise_limit = q_cfg.max_noise_speckle_fraction if not is_fine_cat else min(0.97, q_cfg.max_noise_speckle_fraction + 0.10)
        if m.connected_component_count > 25 and m.noise_estimate > noise_limit:
            reasons.append(f"excessive_speckle_noise:{m.noise_estimate:.3f}>{noise_limit:.3f}")

        # Balanced composite score (does NOT maximize foreground area blindly).
        s_fg = _fg_plausibility_score(m.foreground_percentage, q_cfg)
        s_bg = max(0.0, 1.0 - (m.background_contamination / max(q_cfg.max_background_noise_fraction, 1e-6)))
        # Penalize candidates that over-label grid lines relative to particles.
        if m.grid_region_overlap > 0.45:
            s_bg *= max(0.4, 1.0 - (m.grid_region_overlap - 0.45))
        s_edge = float(np.clip(m.boundary_edge_alignment, 0.0, 1.0))
        noise_scale = 0.35 if is_fine_cat else 0.75
        s_noise = max(0.0, 1.0 - noise_scale * float(np.clip(m.noise_estimate, 0.0, 1.0)))
        s_cons = max(0.0, 1.0 - float(np.clip(m.method_disagreement, 0.0, 1.0)))

        w_sum = max(
            1e-6,
            sel_cfg.weight_fg_plausibility
            + sel_cfg.weight_bg_cleanliness
            + sel_cfg.weight_boundary_alignment
            + sel_cfg.weight_noise_penalty
            + sel_cfg.weight_consensus,
        )
        score = (
            sel_cfg.weight_fg_plausibility * s_fg
            + sel_cfg.weight_bg_cleanliness * s_bg
            + sel_cfg.weight_boundary_alignment * s_edge
            + sel_cfg.weight_noise_penalty * s_noise
            + sel_cfg.weight_consensus * s_cons
        ) / w_sum

        if m.hole_count > max(10, int(m.connected_component_count * q_cfg.max_hole_ratio)):
            score *= 0.90

        m.composite_proxy_score = float(score)

        if score < q_cfg.min_quality_score:
            reasons.append(f"low_quality_score:{score:.3f}<{q_cfg.min_quality_score:.3f}")

        passed = len(reasons) == 0
        evaluations.append(
            CandidateEvaluation(
                method_name=cand.method_name,
                family=cand.family,
                passed_quality=passed,
                selection_score=float(score),
                metrics=m,
                failure_reasons=reasons,
                params=dict(cand.params),
            )
        )

    passing = [e for e in evaluations if e.passed_quality]
    if not passing:
        review_reasons = sorted(
            {r for e in evaluations for r in e.failure_reasons}
            or {"all_candidates_failed_quality_checks"}
        )
        return SegmentationSelectionResult(
            selected_method=None,
            status="review",
            evaluations=evaluations,
            selected_evaluation=None,
            review_reasons=review_reasons,
            disagreement_matrix=disagreement_matrix,
        )

    strategy = str(sel_cfg.strategy or "balanced_score").lower()
    if strategy == "fixed_priority":
        priority_map = {name: idx for idx, name in enumerate(sel_cfg.priority_order)}
        chosen = min(passing, key=lambda e: (priority_map.get(e.method_name, 999), -e.selection_score))
    elif strategy == "consensus":
        chosen = max(
            passing,
            key=lambda e: (1.0 - e.metrics.method_disagreement, e.selection_score),
        )
    else:
        # balanced_score with tiny tie-breaker on priority order
        priority_map = {name: idx for idx, name in enumerate(sel_cfg.priority_order)}
        chosen = max(
            passing,
            key=lambda e: (round(e.selection_score, 4), -priority_map.get(e.method_name, 999)),
        )

    return SegmentationSelectionResult(
        selected_method=chosen.method_name,
        status="accepted",
        evaluations=evaluations,
        selected_evaluation=chosen,
        review_reasons=[],
        disagreement_matrix=disagreement_matrix,
    )


__all__ = ["evaluate_and_select_candidates"]
