"""Unit tests for Module 3 grid-aware mask refinement and fiducial exclusion."""

from __future__ import annotations

import unittest
import cv2
import numpy as np

from src.segmentation.config import GridAwarenessConfig, MorphologyConfig
from src.segmentation.mask_refinement import refine_segmentation_mask


class Module3MaskRefinementTests(unittest.TestCase):
    def test_grid_crossing_particle_preserved_while_isolated_residue_suppressed(self) -> None:
        h, w = 240, 240
        img = np.full((h, w, 3), 196, dtype=np.uint8)
        grid_mask = np.zeros((h, w), dtype=np.uint8)
        # Horizontal & vertical grid band
        grid_mask[117:123, :] = 255
        grid_mask[:, 117:123] = 255

        # Draw a warm brown grain crossing the horizontal grid line at (x=60..84, y=108..132)
        cv2.circle(img, (72, 120), 12, (60, 115, 165), -1)
        # Draw tiny neutral gray isolated grid dots strictly inside grid at x=180, y=120
        img[119:121, 179:182] = (140, 140, 140)

        raw_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(raw_mask, (72, 120), 12, 255, -1)
        raw_mask[119:121, 179:182] = 255

        res = refine_segmentation_mask(
            img,
            raw_mask,
            category="150 M",
            grid_mask=grid_mask,
            morphology_cfg=MorphologyConfig(open_ksize=0, close_ksize=0, fill_holes=False),
            grid_cfg=GridAwarenessConfig(enabled=True, record_uncertainty_mask=True),
        )

        # Grain crossing the grid MUST be preserved at its center inside grid_mask!
        self.assertEqual(int(res.refined_mask[120, 72]), 255)
        # Isolated tiny neutral residue inside grid MUST be suppressed.
        self.assertEqual(int(res.refined_mask[120, 180]), 0)
        # Uncertainty mask must mark the grid-crossing particle zone.
        self.assertIsNotNone(res.uncertain_grid_mask)
        self.assertGreater(int(np.count_nonzero(res.uncertain_grid_mask)), 0)
        self.assertEqual(set(np.unique(res.refined_mask).tolist()), {0, 255})

    def test_corner_blue_fiducial_excluded_but_corner_sand_preserved(self) -> None:
        h, w = 300, 300
        img = np.full((h, w, 3), 196, dtype=np.uint8)
        raw_mask = np.zeros((h, w), dtype=np.uint8)

        # Blue '+' marker in top-left corner (BGR: high B, low R)
        cv2.line(img, (2, 8), (14, 8), (150, 40, 20), 2)
        cv2.line(img, (8, 2), (8, 14), (150, 40, 20), 2)
        cv2.line(raw_mask, (2, 8), (14, 8), 255, 2)
        cv2.line(raw_mask, (8, 2), (8, 14), 255, 2)

        # Warm brown sand grain in bottom-right corner box
        cv2.circle(img, (290, 290), 5, (55, 110, 170), -1)
        cv2.circle(raw_mask, (290, 290), 5, 255, -1)

        res = refine_segmentation_mask(
            img,
            raw_mask,
            category="425 M",
            grid_mask=None,
            morphology_cfg=MorphologyConfig(open_ksize=0, close_ksize=0, fill_holes=False),
            grid_cfg=GridAwarenessConfig(exclude_corner_fiducials=True),
        )

        self.assertGreater(res.fiducials_excluded_pixels, 0)
        self.assertEqual(int(res.refined_mask[8, 8]), 0)
        self.assertEqual(int(res.refined_mask[290, 290]), 255)

    def test_grid_geodesic_does_not_leak_down_long_thin_grid_trace(self) -> None:
        h, w = 240, 320
        img = np.full((h, w, 3), 196, dtype=np.uint8)
        grid_mask = np.zeros((h, w), dtype=np.uint8)
        grid_mask[116:124, :] = 255

        # Real warm grain crossing the horizontal grid band at x=40..64
        cv2.circle(img, (52, 120), 12, (60, 115, 165), -1)
        # Connected 2-px faint neutral grid-line artifact extending 200 px to the right
        img[119:121, 52:260] = (155, 155, 155)

        raw_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(raw_mask, (52, 120), 12, 255, -1)
        raw_mask[119:121, 52:260] = 255

        res = refine_segmentation_mask(
            img,
            raw_mask,
            category="425 M",
            grid_mask=grid_mask,
            morphology_cfg=MorphologyConfig(open_ksize=0, close_ksize=0, fill_holes=False),
            grid_cfg=GridAwarenessConfig(enabled=True, connect_distance_px=3, corner_blue_excess_min=6.0),
        )

        # Grain core crossing the grid survives, far-away thin grid line does not leak!
        self.assertEqual(int(res.refined_mask[120, 52]), 255)
        self.assertEqual(int(res.refined_mask[120, 220]), 0)

    def test_dark_blue_corner_fiducial_with_moderate_blue_excess_excluded(self) -> None:
        h, w = 400, 400
        img = np.full((h, w, 3), 196, dtype=np.uint8)
        raw_mask = np.zeros((h, w), dtype=np.uint8)

        # Matches measured Module 2 dark-blue corner marker (~BGR [33, 22, 22])
        cv2.line(img, (4, 8), (12, 8), (33, 22, 22), 2)
        cv2.line(img, (8, 4), (8, 12), (33, 22, 22), 2)
        cv2.line(raw_mask, (4, 8), (12, 8), 255, 2)
        cv2.line(raw_mask, (8, 4), (8, 12), 255, 2)

        res = refine_segmentation_mask(
            img,
            raw_mask,
            category="425 M",
            grid_mask=None,
            morphology_cfg=MorphologyConfig(open_ksize=0, close_ksize=0, fill_holes=False),
            grid_cfg=GridAwarenessConfig(exclude_corner_fiducials=True, corner_blue_excess_min=6.0),
        )
        self.assertGreater(res.fiducials_excluded_pixels, 0)
        self.assertEqual(int(res.refined_mask[8, 8]), 0)


if __name__ == "__main__":
    unittest.main()
