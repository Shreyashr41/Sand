"""Unit tests for Module 3 segmentation configuration loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.segmentation.config import (
    AdaptiveThresholdConfig,
    ColorSegmentationConfig,
    GlobalThresholdConfig,
    MorphologyConfig,
    SegmentationSettings,
    load_segmentation_settings,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


class SegmentationConfigLoadingTests(unittest.TestCase):
    def test_real_module3_config_loads_every_section(self) -> None:
        settings = load_segmentation_settings()

        self.assertIsInstance(settings, SegmentationSettings)
        self.assertIsInstance(settings.thresholding, GlobalThresholdConfig)
        self.assertIsInstance(settings.adaptive, AdaptiveThresholdConfig)
        self.assertIsInstance(settings.color, ColorSegmentationConfig)
        self.assertIsInstance(settings.morphology, MorphologyConfig)

        self.assertEqual(Path(settings.base_dir).resolve(), _REPO_ROOT.resolve())

        self.assertTrue(settings.thresholding.enable_otsu)
        self.assertTrue(settings.thresholding.enable_fixed)
        self.assertTrue(settings.thresholding.enable_auto)
        self.assertEqual(settings.thresholding.fixed_threshold, 168)
        self.assertAlmostEqual(settings.thresholding.auto_sigma_k, 3.4)
        self.assertAlmostEqual(settings.thresholding.auto_min_drop, 16.0)
        self.assertEqual(settings.thresholding.color_channel, "l_inv_or_dark")
        self.assertEqual(settings.thresholding.polarity, "auto")

        self.assertFalse(settings.adaptive.enable_mean)
        self.assertTrue(settings.adaptive.enable_gaussian)
        self.assertEqual(settings.adaptive.block_size, 101)
        self.assertAlmostEqual(settings.adaptive.c_mean, 11.0)
        self.assertAlmostEqual(settings.adaptive.c_gaussian, 12.0)
        self.assertTrue(settings.adaptive.use_background_guard)

        self.assertTrue(settings.color.enable_color)
        self.assertAlmostEqual(settings.color.lab_delta_e_threshold, 25.0)
        self.assertAlmostEqual(settings.color.lab_chroma_weight, 1.5)
        self.assertAlmostEqual(settings.color.hsv_sat_excess_min, 24.0)
        self.assertAlmostEqual(settings.color.hsv_val_drop_min, 26.0)
        self.assertAlmostEqual(settings.color.rgb_dist_threshold, 38.0)
        self.assertIsNone(settings.color.rgb_range)

    def test_dataclass_defaults_match_yaml_defaults(self) -> None:
        settings = SegmentationSettings()

        self.assertEqual(settings.thresholding.fixed_threshold, 168)
        self.assertEqual(settings.thresholding.color_channel, "l_inv_or_dark")
        self.assertEqual(settings.adaptive.block_size, 101)
        self.assertFalse(settings.adaptive.enable_mean)
        self.assertTrue(settings.adaptive.enable_gaussian)
        self.assertAlmostEqual(settings.color.lab_delta_e_threshold, 25.0)

    def test_load_classmethod_matches_function(self) -> None:
        via_class = SegmentationSettings.load()
        via_function = load_segmentation_settings()

        self.assertEqual(via_class.thresholding, via_function.thresholding)
        self.assertEqual(via_class.color, via_function.color)
        self.assertEqual(via_class.base_dir, via_function.base_dir)

    def test_missing_config_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "config" / "does_not_exist.yaml"
            with self.assertRaises(FileNotFoundError):
                load_segmentation_settings(missing)

    def test_category_aware_min_component_area(self) -> None:
        morphology = MorphologyConfig()

        self.assertEqual(morphology.min_area_for_category("53 M"), 1)
        self.assertEqual(morphology.min_area_for_category("75 M"), 2)
        self.assertEqual(morphology.min_area_for_category("212 M"), 4)
        self.assertEqual(morphology.min_area_for_category("1700 M"), 25)
        self.assertEqual(morphology.min_area_for_category("unknown"), 2)

        morphology.use_category_aware_min_area = False
        self.assertEqual(morphology.min_area_for_category("1700 M"), 2)

        morphology.default_min_component_area_px = 7
        self.assertEqual(morphology.min_area_for_category("53 M"), 7)

    def test_category_min_area_overrides_are_sanitised(self) -> None:
        morphology = MorphologyConfig(
            category_min_component_area={"53 M": 0, "75 M": 6}
        )

        self.assertEqual(morphology.category_min_component_area["53 M"], 1)
        self.assertEqual(morphology.category_min_component_area["75 M"], 6)
        # Defaults remain available for categories not explicitly overridden.
        self.assertEqual(morphology.category_min_component_area["1700 M"], 25)

    def test_adaptive_block_size_is_forced_odd(self) -> None:
        self.assertEqual(AdaptiveThresholdConfig(block_size=50).block_size, 51)
        self.assertEqual(AdaptiveThresholdConfig(block_size=51).block_size, 51)
        self.assertEqual(AdaptiveThresholdConfig(block_size=2).block_size, 3)
        self.assertEqual(AdaptiveThresholdConfig(block_size=0).block_size, 3)
        self.assertEqual(AdaptiveThresholdConfig(block_size=7).block_size, 7)

    def test_optional_channel_ranges_are_coerced(self) -> None:
        cfg = ColorSegmentationConfig(
            rgb_range=[30, 10],
            hsv_hue_range=("4", "8"),
            hsv_sat_range=[10, 20],
            hsv_val_range=None,
            lab_l_range=[90, 10],
            lab_a_range=[-5.5, 12.5],
            lab_b_range=[2, 1],
        )

        self.assertEqual(cfg.rgb_range, (10.0, 30.0))
        self.assertEqual(cfg.hsv_hue_range, (4.0, 8.0))
        self.assertEqual(cfg.hsv_sat_range, (10.0, 20.0))
        self.assertIsNone(cfg.hsv_val_range)
        self.assertEqual(cfg.lab_l_range, (10.0, 90.0))
        self.assertEqual(cfg.lab_a_range, (-5.5, 12.5))
        self.assertEqual(cfg.lab_b_range, (1.0, 2.0))

        defaults = ColorSegmentationConfig()
        self.assertIsNone(defaults.rgb_range)
        self.assertIsNone(defaults.lab_l_range)

    def test_invalid_optional_range_length_raises(self) -> None:
        with self.assertRaises(ValueError):
            ColorSegmentationConfig(rgb_range=[1, 2, 3])

    def test_custom_yaml_coerces_values_and_ignores_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "config"
            config_dir.mkdir(parents=True)
            custom = config_dir / "custom.yaml"
            custom.write_text(
                "\n".join(
                    [
                        'categories: ["1 M", "2 M"]',
                        "thresholding:",
                        "  enable_otsu: false",
                        "  fixed_threshold: 99",
                        "  mystery_key: ignored",
                        "adaptive:",
                        "  block_size: 16",
                        "  use_background_guard: false",
                        "color:",
                        "  rgb_range: [30, 10]",
                        "  hsv_hue_range: [120, 60]",
                        "  hsv_sat_range: null",
                        "  unknown_key: ignored",
                        "morphology:",
                        "  category_min_component_area:",
                        '    "1 M": 3',
                    ]
                ),
                encoding="utf-8",
            )

            settings = load_segmentation_settings(custom)

            self.assertEqual(settings.categories, ["1 M", "2 M"])
            self.assertFalse(settings.thresholding.enable_otsu)
            self.assertEqual(settings.thresholding.fixed_threshold, 99)
            self.assertFalse(hasattr(settings.thresholding, "mystery_key"))
            self.assertEqual(settings.adaptive.block_size, 17)
            self.assertFalse(settings.adaptive.use_background_guard)
            self.assertEqual(settings.color.rgb_range, (10.0, 30.0))
            self.assertEqual(settings.color.hsv_hue_range, (60.0, 120.0))
            self.assertIsNone(settings.color.hsv_sat_range)
            self.assertFalse(hasattr(settings.color, "unknown_key"))
            self.assertEqual(
                settings.morphology.min_area_for_category("1 M"), 3
            )
            self.assertEqual(settings.base_dir, str(root.resolve()))


if __name__ == "__main__":
    unittest.main()
