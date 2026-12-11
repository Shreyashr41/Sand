"""Tests for SandVision Module 1.1 image acquisition package.

Covers:
- settings.yaml nested config parsing + backward-compatible Settings defaults
- EXIF extraction (including GPSAltitude present but NOT used as camera_height)
- PNG/missing-EXIF graceful handling
- Module 0 manifest association + deterministic fallback IDs
- DirectoryImageSource frame iteration, limit, hidden-file skipping, dimensions
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.acquisition import (
    DirectoryImageSource,
    ImageSource,
    extract_acquisition_metadata,
    extract_exif_metadata,
    load_module0_lookup,
)
from src.config import (
    AcquisitionConfig,
    CalibrationConfig,
    GeometryConfig,
    GridPhysicalConfig,
    OutputOptionsConfig,
    QualityConfig,
    Settings,
    load_settings,
)
from src.image_loader import discover_images, load_image


def _write_jpeg_with_exif(path: Path, *, size=(64, 48), color=(120, 110, 100)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    exif = Image.Exif()
    exif[271] = "OPPO"  # Make
    exif[272] = "OPPO K13 5G"  # Model
    exif[306] = "2026:10:28 14:49:02"  # DateTime
    exif[36867] = "2026:10:28 14:49:02"  # DateTimeOriginal
    exif[36868] = "2026:10:28 14:49:03"  # DateTimeDigitized
    exif[33434] = (1, 120)  # ExposureTime
    exif[34855] = 100  # ISOSpeedRatings
    exif[42036] = "Phone Lens"  # LensModel
    img.save(path, format="JPEG", exif=exif, quality=95)
    # Re-open and inject GPS IFD (GPSAltitude) to prove it is NOT used as camera_height.
    with Image.open(path) as saved:
        exif2 = saved.getexif()
        gps = exif2.get_ifd(0x8825)
        gps[6] = (123, 1)  # GPSAltitude = 123m (must be ignored)
        gps[5] = 0
        saved.save(path, format="JPEG", exif=exif2, quality=95)


def _make_png(path: Path, *, size=(40, 30), color=(10, 20, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="PNG")


class Module1ConfigTests(unittest.TestCase):
    def test_load_settings_reads_nested_module1_sections(self) -> None:
        cfg = load_settings()

        # Legacy flat keys still present.
        self.assertEqual(cfg.raw_images_dir, "Raw Images")
        self.assertEqual(cfg.processed_dir, "dataset/processed")
        self.assertIn("53 M", cfg.categories)
        self.assertEqual(cfg.jpeg_quality, 95)

        # Nested sections parse to typed configs.
        self.assertIsInstance(cfg.acquisition, AcquisitionConfig)
        self.assertIsInstance(cfg.grid, GridPhysicalConfig)
        self.assertIsInstance(cfg.geometry, GeometryConfig)
        self.assertIsInstance(cfg.calibration, CalibrationConfig)
        self.assertIsInstance(cfg.quality, QualityConfig)
        self.assertIsInstance(cfg.output, OutputOptionsConfig)

        self.assertEqual(cfg.acquisition.supported_formats, [".jpg", ".jpeg", ".png", ".webp"])
        self.assertFalse(cfg.acquisition.exif_transpose)

        self.assertEqual(cfg.grid.columns, 7)
        self.assertEqual(cfg.grid.rows, 9)
        self.assertAlmostEqual(cfg.grid.cell_width_mm, 25.4)
        self.assertAlmostEqual(cfg.grid.physical_width_mm, 177.8)
        self.assertAlmostEqual(cfg.grid.physical_height_mm, 228.6)

        self.assertTrue(cfg.geometry.perspective_correction)
        self.assertTrue(cfg.geometry.subpixel_refinement)
        self.assertAlmostEqual(cfg.geometry.reference_aspect_ratio, 0.7778)
        self.assertAlmostEqual(cfg.geometry.max_homography_cond, 1000000.0)

        self.assertTrue(cfg.calibration.enabled)
        self.assertAlmostEqual(cfg.calibration.min_recommended_pixels_per_smallest_particle, 2.0)

        self.assertTrue(cfg.quality.blur_detection)
        self.assertAlmostEqual(cfg.quality.min_laplacian_variance, 8.0)
        self.assertAlmostEqual(cfg.quality.max_overexposed_fraction, 0.50)

        self.assertTrue(cfg.output.save_debug_images)
        self.assertTrue(cfg.output.save_structured_debug)
        self.assertTrue(cfg.output.save_calibration_metadata)
        self.assertTrue(cfg.output.preserve_originals)
        self.assertEqual(cfg.output.calibration_dir, "dataset/calibration")
        self.assertEqual(cfg.output.manifests_dir, "dataset/manifests")

        cal = str(cfg.calibration_path)
        man = str(cfg.manifests_path)
        dcfg = str(cfg.dataset_config_file_path)
        self.assertTrue(cal.endswith("dataset\\calibration") or cal.endswith("dataset/calibration"))
        self.assertTrue(man.endswith("dataset\\manifests") or man.endswith("dataset/manifests"))
        self.assertTrue(dcfg.endswith("config\\dataset.yaml") or dcfg.endswith("config/dataset.yaml"))

    def test_settings_defaults_preserve_backward_compat(self) -> None:
        # Direct Settings() construction (used by existing tests) must remain valid
        # and preserve legacy behavior/defaults.
        cfg = Settings()
        self.assertEqual(cfg.raw_images_dir, "Raw Images")
        self.assertEqual(cfg.categories[0], "53 M")
        self.assertEqual(cfg.crosshair_margin_fraction, 0.0)
        self.assertAlmostEqual(cfg.safe_margin_fraction, 0.015)

        # Nested defaults exist.
        self.assertEqual(cfg.acquisition.supported_formats, [".jpg", ".jpeg", ".png", ".webp"])
        self.assertEqual(cfg.grid.rows, 9)
        # Important: direct Settings() default keeps structured debug off so
        # existing Phase 1 batch tests that inspect debug/ are unchanged.
        self.assertFalse(cfg.output.save_structured_debug)
        # But YAML-loaded config enables it.
        loaded = load_settings()
        self.assertTrue(loaded.output.save_structured_debug)


class ExifExtractionTests(unittest.TestCase):
    def test_extracts_exif_and_never_uses_gps_altitude_for_camera_height(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "53 M" / "sample.jpg"
            _write_jpeg_with_exif(path)

            exif = extract_exif_metadata(path)
            self.assertEqual(exif["camera_model"], "OPPO K13 5G")
            self.assertEqual(exif["capture_timestamp"], "2026:10:28 14:49:02")
            self.assertIsNotNone(exif["exposure_time"])
            self.assertAlmostEqual(float(exif["exposure_time"]), 1 / 120, places=6)
            self.assertEqual(exif["iso"], 100)
            self.assertEqual(exif["camera_lens"], "Phone Lens")
            self.assertIsNone(exif["camera_height"])

            meta = extract_acquisition_metadata(
                path,
                category_name="53 M",
                category_id=0,
                image_shape=(48, 64, 3),
                base_dir=root,
            )
            self.assertEqual(meta.original_filename, "sample.jpg")
            self.assertEqual(meta.category_name, "53 M")
            self.assertEqual(meta.category_id, 0)
            self.assertEqual(meta.image_width, 64)
            self.assertEqual(meta.image_height, 48)
            self.assertEqual(meta.camera_model, "OPPO K13 5G")
            self.assertEqual(meta.capture_timestamp, "2026:10:28 14:49:02")
            self.assertEqual(meta.iso, 100)
            self.assertIsNone(meta.camera_height)  # GPSAltitude must not be used
            self.assertIsNone(meta.capture_session_id)  # never fabricated

    def test_png_missing_exif_returns_none_fields_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "75 M" / "noexif.png"
            _make_png(path, size=(33, 22))

            exif = extract_exif_metadata(path)
            self.assertIsNone(exif["camera_model"])
            self.assertIsNone(exif["capture_timestamp"])
            self.assertIsNone(exif["exposure_time"])
            self.assertIsNone(exif["iso"])
            self.assertIsNone(exif["camera_lens"])
            self.assertIsNone(exif["camera_height"])

            meta = extract_acquisition_metadata(path, category_name="75 M", base_dir=root)
            self.assertEqual(meta.category_id, 1)
            self.assertEqual(meta.category_name, "75 M")
            self.assertEqual(meta.image_width, 33)
            self.assertEqual(meta.image_height, 22)
            self.assertIsNone(meta.camera_model)
            self.assertIsNone(meta.capture_timestamp)
            self.assertIsNone(meta.camera_height)
            self.assertIsNone(meta.capture_session_id)
            self.assertEqual(meta.file_extension, ".png")


class Module0AssociationTests(unittest.TestCase):
    def test_manifest_lookup_reuses_module0_ids_and_fallback_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images" / "53 M"
            raw.mkdir(parents=True)
            known = raw / "known.jpg"
            unknown = raw / "unknown.jpg"
            _make_png(known, size=(20, 10))
            _make_png(unknown, size=(20, 10))

            manifests = root / "dataset" / "manifests"
            manifests.mkdir(parents=True)
            with (manifests / "images.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "image_id",
                        "filename",
                        "category_id",
                        "category_name",
                        "size_microns",
                        "original_path",
                        "capture_session_id",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "image_id": "sv_00_knownid123",
                        "filename": "known.jpg",
                        "category_id": "0",
                        "category_name": "53 M",
                        "size_microns": "53",
                        "original_path": "Raw Images/53 M/known.jpg",
                        "capture_session_id": "",
                    }
                )

            lookup = load_module0_lookup(
                dataset_config_path=root / "config" / "dataset.yaml",  # missing is fine; defaults used
                manifests_dir=manifests,
                base_dir=root,
            )

            meta_known = extract_acquisition_metadata(known, module0_lookup=lookup, base_dir=root)
            self.assertEqual(meta_known.image_id, "sv_00_knownid123")
            self.assertEqual(meta_known.category_id, 0)
            self.assertEqual(meta_known.category_name, "53 M")
            self.assertEqual(meta_known.size_microns, 53)
            self.assertIsNone(meta_known.capture_session_id)

            meta_unknown_1 = extract_acquisition_metadata(unknown, module0_lookup=lookup, base_dir=root)
            meta_unknown_2 = extract_acquisition_metadata(unknown, module0_lookup=lookup, base_dir=root)
            self.assertEqual(meta_unknown_1.image_id, meta_unknown_2.image_id)
            self.assertTrue(meta_unknown_1.image_id.startswith("sv_00_"))
            self.assertEqual(meta_unknown_1.category_id, 0)
            self.assertIsNone(meta_unknown_1.capture_session_id)


class DirectoryImageSourceTests(unittest.TestCase):
    def test_discovers_frames_preserves_dimensions_and_honors_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            cat53 = raw / "53 M"
            cat75 = raw / "75 M"
            cat53.mkdir(parents=True)
            cat75.mkdir(parents=True)

            _make_png(cat53 / "a.png", size=(64, 32), color=(10, 20, 30))
            _make_png(cat53 / ".hidden.png", size=(10, 10), color=(0, 0, 0))
            _make_png(cat75 / "b.png", size=(50, 40), color=(30, 40, 50))
            _make_png(cat75 / "c.png", size=(51, 41), color=(31, 41, 51))

            # discover_images should skip hidden files
            pairs = discover_images(raw, ["53 M", "75 M"], extensions=[".png"])
            names = [(cat, p.name) for cat, p in pairs]
            self.assertEqual(names, [("53 M", "a.png"), ("75 M", "b.png"), ("75 M", "c.png")])

            source = DirectoryImageSource(
                raw,
                categories=["53 M", "75 M"],
                limit=1,
                supported_formats=[".png"],
                dataset_config_path=root / "config" / "dataset.yaml",
                manifests_dir=root / "dataset" / "manifests",
            )
            self.assertIsInstance(source, ImageSource)
            self.assertIn("directory:", source.source_name)

            frames = list(source.iter_frames())
            self.assertEqual([f.category_name for f in frames], ["53 M", "75 M"])
            self.assertEqual([f.source_path.name for f in frames if f.source_path], ["a.png", "b.png"])
            self.assertTrue(all(f.valid for f in frames))
            self.assertTrue(all(isinstance(f.image, np.ndarray) for f in frames))
            self.assertEqual(frames[0].image.shape[:2], (32, 64))  # H,W preserved
            self.assertEqual(frames[1].image.shape[:2], (40, 50))
            # metadata present
            self.assertEqual(frames[0].metadata.category_name, "53 M")
            self.assertEqual(frames[0].metadata.image_width, 64)
            self.assertEqual(frames[0].metadata.image_height, 32)
            self.assertIsNone(frames[0].metadata.camera_height)
            self.assertIsNone(frames[0].metadata.capture_session_id)

    def test_load_image_supports_png_and_webp_via_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            png = root / "img.png"
            webp = root / "img.webp"
            _make_png(png, size=(21, 13), color=(1, 2, 3))
            Image.new("RGB", (22, 14), color=(4, 5, 6)).save(webp, format="WEBP")

            img_png = load_image(png)
            img_webp = load_image(webp)
            self.assertIsNotNone(img_png)
            self.assertIsNotNone(img_webp)
            self.assertEqual(img_png.shape, (13, 21, 3))
            self.assertEqual(img_webp.shape, (14, 22, 3))
            self.assertEqual(str(img_png.dtype), "uint8")
            self.assertEqual(str(img_webp.dtype), "uint8")


if __name__ == "__main__":
    unittest.main()
