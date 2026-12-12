"""Unit tests for Module 2 config loading and processed-input discovery."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.config import DEFAULT_CATEGORIES
from src.enhancement.config import (
    ContrastConfig,
    DenoisingConfig,
    EnhancementPathsConfig,
    EnhancementSettings,
    InputValidationConfig,
    IlluminationConfig,
    load_enhancement_settings,
)
from src.enhancement.image_io import discover_processed_inputs

_REPO_ROOT = Path(__file__).resolve().parents[1]

_DATASET_YAML = """\
project_name: "SandVision"
dataset_version: "1.0.0"
raw_images_dir: "Raw Images"
excluded_dirs: ["Mix", "All photos sand"]
categories:
  - {id: 0, name: "53 M", size_microns: 53}
  - {id: 1, name: "75 M", size_microns: 75}
supported_extensions: [".jpg", ".jpeg", ".png", ".webp"]
"""

_MANIFEST_FIELDS = [
    "category",
    "filename",
    "image_id",
    "category_id",
    "size_microns",
    "status",
    "calibration_status",
    "pixels_per_inch",
    "microns_per_pixel",
    "low_resolution_warning",
]

_MANIFEST_ROWS = [
    {
        "category": "53 M",
        "filename": "a.jpg",
        "image_id": "img_a",
        "category_id": "0",
        "size_microns": "53",
        "status": "processed",
        "calibration_status": "ok",
        "pixels_per_inch": "370.5",
        "microns_per_pixel": "68.7",
        "low_resolution_warning": "false",
    },
    {
        "category": "53 M",
        "filename": "b.png",
        "image_id": "img_b",
        "category_id": "0",
        "size_microns": "53",
        "status": "review",
        "calibration_status": "ok",
        "pixels_per_inch": "368.0",
        "microns_per_pixel": "69.0",
        "low_resolution_warning": "false",
    },
    {
        "category": "75 M",
        "filename": "c.jpg",
        "image_id": "img_c",
        "category_id": "1",
        "size_microns": "75",
        "status": "processed",
        "calibration_status": "warning",
        "pixels_per_inch": "360.0",
        "microns_per_pixel": "70.5",
        "low_resolution_warning": "true",
    },
    {
        "category": "75 M",
        "filename": "d.jpg",
        "image_id": "img_d",
        "category_id": "1",
        "size_microns": "75",
        "status": "processed",
        "calibration_status": "missing",
        "pixels_per_inch": "",
        "microns_per_pixel": "",
        "low_resolution_warning": "false",
    },
]

_CALIBRATION_IMAGES = [
    {
        "image_id": "img_a",
        "calibration": {
            "calibration_status": "ok",
            "pixels_per_inch": 370.5,
            "microns_per_pixel": 68.7,
            "low_resolution_warning": False,
            "orientation": "portrait",
        },
    },
    {
        "image_id": "img_b",
        "calibration": {
            "calibration_status": "ok",
            "pixels_per_inch": 368.0,
            "microns_per_pixel": 69.0,
            "low_resolution_warning": False,
            "orientation": "portrait",
        },
    },
    {
        "image_id": "img_c",
        "calibration": {
            "calibration_status": "warning",
            "pixels_per_inch": 360.0,
            "microns_per_pixel": 70.5,
            "low_resolution_warning": True,
            "orientation": "portrait",
        },
    },
]


def _write_fixture(root: Path) -> EnhancementSettings:
    """Create a miniature Module 1 output tree under ``root``."""

    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "dataset.yaml").write_text(_DATASET_YAML, encoding="utf-8")

    processed = root / "dataset" / "processed"
    for category, filename in (
        ("53 M", "a.jpg"),
        ("53 M", "b.png"),
        ("75 M", "c.jpg"),
        ("75 M", "d.jpg"),
    ):
        folder = processed / category
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(b"fixture")

    manifests_dir = root / "dataset" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    with (manifests_dir / "preprocessing_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        for row in _MANIFEST_ROWS:
            writer.writerow(row)

    calibration_dir = root / "dataset" / "calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)
    (calibration_dir / "calibration.json").write_text(
        json.dumps({"images": _CALIBRATION_IMAGES}), encoding="utf-8"
    )

    return EnhancementSettings(
        base_dir=str(root),
        categories=["53 M", "75 M"],
        paths=EnhancementPathsConfig(),
        input=InputValidationConfig(
            require_calibration=True, allow_warning_calibration=True
        ),
    )


class EnhancementConfigLoadingTests(unittest.TestCase):
    def test_real_config_loads_every_module2_section(self) -> None:
        settings = load_enhancement_settings()

        self.assertIsInstance(settings, EnhancementSettings)
        self.assertIsInstance(settings.paths, EnhancementPathsConfig)
        self.assertIsInstance(settings.input, InputValidationConfig)
        self.assertIsInstance(settings.illumination, IlluminationConfig)
        self.assertIsInstance(settings.denoising, DenoisingConfig)
        self.assertIsInstance(settings.contrast, ContrastConfig)

        self.assertEqual(tuple(settings.categories), DEFAULT_CATEGORIES)
        self.assertEqual(settings.illumination.method, "gaussian")
        self.assertAlmostEqual(settings.illumination.gaussian_sigma, 95.0)
        self.assertEqual(settings.illumination.morph_kernel_size, 101)
        self.assertEqual(settings.illumination.clahe_tile_grid_size, (8, 8))
        self.assertEqual(settings.denoising.method, "bilateral")
        self.assertEqual(settings.denoising.bilateral_d, 5)
        self.assertEqual(settings.contrast.method, "clahe")
        self.assertTrue(settings.contrast.produce_grayscale)
        self.assertEqual(settings.contrast.clip_percentiles, (0.2, 99.8))
        self.assertEqual(settings.paths.enhanced_dir, "dataset/enhanced")

    def test_real_config_resolves_paths_against_repo_root(self) -> None:
        settings = load_enhancement_settings()

        self.assertEqual(Path(settings.base_dir).resolve(), _REPO_ROOT.resolve())
        self.assertEqual(
            settings.processed_path,
            (_REPO_ROOT / "dataset" / "processed").resolve(),
        )
        self.assertEqual(
            settings.calibration_json_path,
            (_REPO_ROOT / "dataset" / "calibration" / "calibration.json").resolve(),
        )
        absolute = Path(tempfile.gettempdir()) / "somewhere"
        self.assertEqual(settings.resolve_path(absolute), absolute)
        self.assertEqual(
            settings.resolve_path("outputs/reports/module2"),
            Path(settings.base_dir) / "outputs/reports/module2",
        )

    def test_enhancement_settings_load_classmethod(self) -> None:
        via_class = EnhancementSettings.load()
        via_function = load_enhancement_settings()
        self.assertEqual(via_class.illumination, via_function.illumination)
        self.assertEqual(via_class.base_dir, via_function.base_dir)

    def test_dataclass_defaults_match_yaml_defaults(self) -> None:
        settings = EnhancementSettings()
        self.assertEqual(settings.illumination.method, "gaussian")
        self.assertEqual(settings.denoising.method, "bilateral")
        self.assertEqual(settings.contrast.method, "clahe")
        self.assertEqual(settings.illumination.clahe_tile_grid_size, (8, 8))

    def test_missing_config_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "config" / "nope.yaml"
            with self.assertRaises(FileNotFoundError):
                load_enhancement_settings(missing)

    def test_custom_yaml_is_coerced_and_unknown_keys_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "config"
            config_dir.mkdir(parents=True)
            custom = config_dir / "custom.yaml"
            custom.write_text(
                "\n".join(
                    [
                        'categories: ["1 M", "2 M"]',
                        "illumination:",
                        "  method: morphological",
                        "  gaussian_sigma: 12.5",
                        "  clahe_tile_grid_size: [4, 6]",
                        "  unknown_key: ignored",
                        "denoising:",
                        "  method: median",
                        "  median_ksize: 5",
                        "contrast:",
                        "  method: lab",
                        "  produce_grayscale: false",
                        "  clip_percentiles: [1.0, 99.0]",
                        "input:",
                        '  supported_formats: ".jpg,.png"',
                        "paths:",
                        '  processed_dir: "custom/processed"',
                    ]
                ),
                encoding="utf-8",
            )

            settings = load_enhancement_settings(custom)

            self.assertEqual(settings.categories, ["1 M", "2 M"])
            self.assertEqual(settings.illumination.method, "morphological")
            self.assertAlmostEqual(settings.illumination.gaussian_sigma, 12.5)
            self.assertEqual(settings.illumination.clahe_tile_grid_size, (4, 6))
            self.assertFalse(hasattr(settings.illumination, "unknown_key"))
            self.assertEqual(settings.denoising.method, "median")
            self.assertEqual(settings.denoising.median_ksize, 5)
            self.assertEqual(settings.contrast.method, "lab")
            self.assertFalse(settings.contrast.produce_grayscale)
            self.assertEqual(settings.contrast.clip_percentiles, (1.0, 99.0))
            self.assertEqual(settings.input.supported_formats, [".jpg", ".png"])
            self.assertEqual(settings.paths.processed_dir, "custom/processed")
            self.assertEqual(settings.base_dir, str(root.resolve()))

    def test_non_mapping_section_falls_back_to_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "config"
            config_dir.mkdir(parents=True)
            custom = config_dir / "bad.yaml"
            custom.write_text(
                "illumination: [1, 2, 3]\ndenoising: not-a-mapping\n",
                encoding="utf-8",
            )

            settings = load_enhancement_settings(custom)

            self.assertEqual(settings.illumination.method, "gaussian")
            self.assertEqual(settings.denoising.method, "bilateral")


class DiscoverProcessedInputsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.settings = _write_fixture(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_discovers_and_validates_synthetic_crops(self) -> None:
        records = discover_processed_inputs(self.settings)

        self.assertEqual(len(records), 4)
        by_name = {record.filename: record for record in records}
        self.assertEqual(
            [record.filename for record in records],
            ["a.jpg", "b.png", "c.jpg", "d.jpg"],
        )

        good = by_name["a.jpg"]
        self.assertTrue(good.valid, msg=good.error)
        self.assertIsNone(good.error)
        self.assertEqual(good.image_id, "img_a")
        self.assertEqual(good.category_name, "53 M")
        self.assertEqual(good.category_id, 0)
        self.assertEqual(good.size_microns, 53)
        self.assertTrue(good.calibration_present)
        self.assertEqual(good.calibration_status, "ok")
        self.assertAlmostEqual(good.pixels_per_inch, 370.5)
        self.assertAlmostEqual(good.microns_per_pixel, 68.7)

        rejected = by_name["b.png"]
        self.assertFalse(rejected.valid)
        self.assertEqual(rejected.error, "not_module1_accepted:review")

        warning_ok = by_name["c.jpg"]
        self.assertTrue(warning_ok.valid, msg=warning_ok.error)
        self.assertEqual(warning_ok.calibration_status, "warning")
        self.assertTrue(warning_ok.low_resolution_warning)

        missing_cal = by_name["d.jpg"]
        self.assertFalse(missing_cal.valid)
        self.assertEqual(missing_cal.error, "missing_or_invalid_calibration")

    def test_warning_calibration_can_be_disallowed(self) -> None:
        self.settings.input.allow_warning_calibration = False

        records = discover_processed_inputs(self.settings)
        by_name = {record.filename: record for record in records}

        self.assertFalse(by_name["c.jpg"].valid)
        self.assertEqual(by_name["c.jpg"].error, "warning_calibration_disallowed")

    def test_category_filter(self) -> None:
        records = discover_processed_inputs(self.settings, categories=["75 M"])

        self.assertEqual([record.filename for record in records], ["c.jpg", "d.jpg"])
        self.assertTrue(all(record.category_name == "75 M" for record in records))

    def test_limit_is_applied_per_category(self) -> None:
        records = discover_processed_inputs(self.settings, limit=1)

        self.assertEqual([record.filename for record in records], ["a.jpg", "c.jpg"])

    def test_limit_zero_returns_nothing(self) -> None:
        self.assertEqual(discover_processed_inputs(self.settings, limit=0), [])

    def test_image_name_filter_is_case_insensitive(self) -> None:
        records = discover_processed_inputs(self.settings, image_name="D.JPG")

        self.assertEqual([record.filename for record in records], ["d.jpg"])

    def test_missing_processed_directory_returns_empty(self) -> None:
        self.settings.paths.processed_dir = "dataset/does_not_exist"
        self.assertEqual(discover_processed_inputs(self.settings), [])

    def test_manifest_metadata_is_loaded_from_csv(self) -> None:
        records = discover_processed_inputs(self.settings, image_name="c.jpg")

        record = records[0]
        self.assertEqual(record.image_id, "img_c")
        self.assertEqual(record.category_id, 1)
        self.assertEqual(record.size_microns, 75)
        self.assertEqual(record.orientation, "portrait")


if __name__ == "__main__":
    unittest.main()
