"""Unit tests for SandVision Module 3 morphology & category-aware component filtering."""

from __future__ import annotations

import unittest
import numpy as np

from src.segmentation.config import MorphologyConfig
from src.segmentation.morphology import (
    apply_morphology,
    fill_small_holes,
    remove_small_components,
)


class Module3MorphologyTests(unittest.TestCase):
    def test_fill_small_holes_preserves_exterior_background(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:70, 20:70] = 255
        mask[35:45, 35:45] = 0  # interior 10x10=100 px hole
        filled, count = fill_small_holes(mask, max_hole_area_px=500)
        self.assertEqual(count, 1)
        self.assertEqual(int(filled[40, 40]), 255)
        self.assertEqual(int(filled[0, 0]), 0)
        self.assertEqual(set(np.unique(filled).tolist()), {0, 255})

    def test_fill_small_holes_ignores_large_holes(self) -> None:
        mask = np.zeros((120, 120), dtype=np.uint8)
        mask[10:110, 10:110] = 255
        mask[30:90, 30:90] = 0  # 3600 px hole > max_hole_area_px=500
        filled, count = fill_small_holes(mask, max_hole_area_px=500)
        self.assertEqual(count, 0)
        self.assertEqual(int(filled[60, 60]), 0)

    def test_category_aware_filtering_preserves_fine_particles(self) -> None:
        mask = np.zeros((80, 80), dtype=np.uint8)
        # 1-px and 2-px fine specks + one 6x6=36 px coarse grain
        mask[10, 10] = 255
        mask[20, 20:22] = 255
        mask[40:46, 40:46] = 255

        cfg = MorphologyConfig(open_ksize=0, close_ksize=0, fill_holes=False)
        out_53, stats_53 = apply_morphology(mask, cfg, category="53 M")
        out_1700, stats_1700 = apply_morphology(mask, cfg, category="1700 M")

        self.assertEqual(stats_53["min_component_area_px"], 1)
        self.assertEqual(stats_53["removed_small_components"], 0)
        self.assertEqual(int(out_53[10, 10]), 255)
        self.assertEqual(int(out_53[20, 20]), 255)

        self.assertEqual(stats_1700["min_component_area_px"], 25)
        self.assertEqual(stats_1700["removed_small_components"], 2)
        self.assertEqual(int(out_1700[10, 10]), 0)
        self.assertEqual(int(out_1700[43, 43]), 255)

    def test_remove_small_components_exact_threshold(self) -> None:
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[5:7, 5:7] = 255  # 4 px
        mask[20:23, 20:23] = 255  # 9 px
        out, removed = remove_small_components(mask, min_area_px=5)
        self.assertEqual(removed, 1)
        self.assertEqual(int(out[5, 5]), 0)
        self.assertEqual(int(out[21, 21]), 255)


if __name__ == "__main__":
    unittest.main()
