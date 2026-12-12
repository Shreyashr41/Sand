"""Unit tests for Module 3 proxy metrics, selection strategy & review gating."""

from __future__ import annotations

import unittest
import cv2
import numpy as np

from src.segmentation.background_analysis import (
    estimate_local_background,
    segment_illumination_aware,
)
from src.segmentation.config import (
    IlluminationAwareConfig,
    SegmentationQualityConfig,
    SelectionConfig,
)
from src.segmentation.metrics import compute_proxy_metrics, evaluate_against_ground_truth
from src.segmentation.models import CandidateMaskResult
from src.segmentation.quality import evaluate_and_select_candidates


class Module3QualityAndMetricsTests(unittest.TestCase):
    def _synthetic_sand_scene(self) -> tuple[np.ndarray, np.ndarray]:
        h, w = 240, 240
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Uneven smooth illumination gradient
        bg = 180.0 + 18.0 * np.sin(xx / 90.0) + 12.0 * np.cos(yy / 85.0)
        img = np.stack([bg - 2, bg, bg + 2], axis=2).clip(0, 255).astype(np.uint8)
        gt = np.zeros((h, w), dtype=np.uint8)
        for cx, cy, r in [(60, 60, 12), (140, 90, 14), (90, 175, 11), (185, 180, 15)]:
            cv2.circle(img, (cx, cy), r, (65, 115, 170), -1)
            cv2.circle(gt, (cx, cy), r, 255, -1)
        return img, gt

    def test_ground_truth_eval_requires_explicit_gt_mask(self) -> None:
        pred = np.zeros((64, 64), dtype=np.uint8)
        pred[10:20, 10:20] = 255
        no_gt = evaluate_against_ground_truth(pred, None)
        self.assertFalse(no_gt.ground_truth_available)
        self.assertIsNone(no_gt.iou)
        self.assertIsNone(no_gt.dice)

        with_gt = evaluate_against_ground_truth(pred, pred.copy())
        self.assertTrue(with_gt.ground_truth_available)
        self.assertAlmostEqual(with_gt.iou or 0.0, 1.0, places=5)
        self.assertAlmostEqual(with_gt.dice or 0.0, 1.0, places=5)

    def test_illumination_aware_handles_uneven_lighting(self) -> None:
        img, gt = self._synthetic_sand_scene()
        cand, bg = segment_illumination_aware(img, IlluminationAwareConfig())
        self.assertEqual(cand.mask.shape, img.shape[:2])
        self.assertEqual(set(np.unique(cand.mask).tolist()), {0, 255})
        gt_eval = evaluate_against_ground_truth(cand.mask, gt)
        self.assertGreater(gt_eval.iou or 0.0, 0.75)
        m = compute_proxy_metrics(img, cand.mask, bg_estimate=bg)
        self.assertEqual(m.metric_kind, "proxy_no_ground_truth")
        self.assertGreater(m.connected_component_count, 3)

    def test_selection_does_not_blindly_pick_largest_foreground(self) -> None:
        img, gt = self._synthetic_sand_scene()
        bg = estimate_local_background(img)

        good = CandidateMaskResult(method_name="good_method", family="illumination_aware", mask=gt.copy())
        bloated = np.zeros_like(gt)
        bloated[10:230, 10:230] = 255  # 84% foreground -> huge background/fg violation
        bad = CandidateMaskResult(method_name="bloated_method", family="global", mask=bloated)

        sel = evaluate_and_select_candidates(
            img,
            [bad, good],
            category="425 M",
            bg_estimate=bg,
            sel_cfg=SelectionConfig(),
            q_cfg=SegmentationQualityConfig(),
        )
        self.assertEqual(sel.status, "accepted")
        self.assertEqual(sel.selected_method, "good_method")

    def test_all_failed_candidates_trigger_manual_review(self) -> None:
        img, _ = self._synthetic_sand_scene()
        empty = CandidateMaskResult(
            method_name="empty", family="global", mask=np.zeros(img.shape[:2], dtype=np.uint8)
        )
        full = CandidateMaskResult(
            method_name="full", family="global", mask=np.full(img.shape[:2], 255, dtype=np.uint8)
        )
        sel = evaluate_and_select_candidates(
            img,
            [empty, full],
            category="150 M",
            sel_cfg=SelectionConfig(),
            q_cfg=SegmentationQualityConfig(),
        )
        self.assertEqual(sel.status, "review")
        self.assertIsNone(sel.selected_method)
        self.assertGreater(len(sel.review_reasons), 0)


if __name__ == "__main__":
    unittest.main()
