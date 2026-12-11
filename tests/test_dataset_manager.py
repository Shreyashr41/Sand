"""Unit tests for SandVision dataset configuration (Module 0)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import tempfile
import textwrap
import unittest
from pathlib import Path

from PIL import Image

from src.dataset_manager import (
    CATEGORY_MANIFEST_COLUMNS,
    IMAGE_MANIFEST_COLUMNS,
    CategorySpec,
    DatasetConfig,
    DuplicateRecord,
    DuplicateResult,
    ImageMetadata,
    build_dataset_summary,
    detect_duplicates,
    extract_batch_metadata,
    extract_image_metadata,
    format_terminal_report,
    generate_charts,
    generate_report,
    load_dataset_config,
    load_processing_status_map,
    scan_dataset,
    split_dataset,
    validate_dataset,
    write_categories_manifest,
    write_dataset_summary,
    write_duplicate_report,
    write_images_manifest,
    write_manifests,
    write_split_csvs,
    write_validation_report,
)
from src.dataset_manager.__main__ import main as cli_main

NINE_CATEGORY_YAML = """  - {id: 0, name: "53 M", size_microns: 53}
  - {id: 1, name: "75 M", size_microns: 75}
  - {id: 2, name: "106 M", size_microns: 106}
  - {id: 3, name: "150 M", size_microns: 150}
  - {id: 4, name: "212 M", size_microns: 212}
  - {id: 5, name: "425 M", size_microns: 425}
  - {id: 6, name: "600 M", size_microns: 600}
  - {id: 7, name: "850 M", size_microns: 850}
  - {id: 8, name: "1700 M", size_microns: 1700}"""


def _write_test_config(root: Path, *, extra_categories: str = "", excluded: str = '["Mix", "All photos sand"]') -> Path:
    config_path = root / "dataset.yaml"
    categories = extra_categories or """  - {id: 0, name: "53 M", size_microns: 53}
  - {id: 1, name: "75 M", size_microns: 75}"""
    content = (
        "project_name: \"SandVision\"\n"
        "dataset_version: \"test\"\n"
        "raw_images_dir: \"Raw Images\"\n"
        f"excluded_dirs: {excluded}\n"
        "categories:\n"
        f"{categories.rstrip()}\n"
        "supported_extensions: [\".jpg\", \".jpeg\", \".png\", \".webp\"]\n"
        "outputs:\n"
        "  processed_dir: \"dataset/processed\"\n"
        "  review_dir: \"dataset/review\"\n"
        "  manifests_dir: \"dataset/manifests\"\n"
        "  splits_dir: \"dataset/splits\"\n"
        "  duplicates_dir: \"dataset/duplicates\"\n"
        "  preprocessing_report: \"outputs/reports/results.csv\"\n"
        "validation:\n"
        "  min_width: 10\n"
        "  min_height: 10\n"
        "  max_width: 1000\n"
        "  max_height: 1000\n"
        "  min_aspect_ratio: 0.4\n"
        "  max_aspect_ratio: 2.5\n"
        "  allowed_channels: [1, 3, 4]\n"
        "  min_file_size_bytes: 100\n"
        "duplicates:\n"
        "  phash_size: 8\n"
        "  max_hamming_distance: 6\n"
        "splitting:\n"
        "  train_ratio: 0.7\n"
        "  val_ratio: 0.15\n"
        "  test_ratio: 0.15\n"
        "  random_seed: 42\n"
    )
    config_path.write_text(content, encoding="utf-8")
    return config_path


def _make_image(path: Path, *, size=(32, 24), color=(120, 100, 80), fmt="JPEG") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    save_kwargs = {}
    if fmt.upper() == "JPEG":
        save_kwargs["quality"] = 95
    img.save(path, format=fmt, **save_kwargs)
    return path


class DatasetConfigTests(unittest.TestCase):
    """Tests for loading and validating config/dataset.yaml."""

    def test_load_default_dataset_config(self) -> None:
        config = load_dataset_config()

        self.assertIsInstance(config, DatasetConfig)
        self.assertEqual(config.project_name, "SandVision")
        self.assertEqual(config.dataset_version, "1.0.0")
        self.assertEqual(config.raw_images_dir, "Raw Images")
        self.assertEqual(config.excluded_dirs, ["Mix", "All photos sand"])
        self.assertEqual(len(config.categories), 9)
        self.assertEqual([c.id for c in config.categories], list(range(9)))
        self.assertEqual(
            [c.name for c in config.categories],
            ["53 M", "75 M", "106 M", "150 M", "212 M", "425 M", "600 M", "850 M", "1700 M"],
        )
        self.assertEqual(
            [c.size_microns for c in config.categories],
            [53, 75, 106, 150, 212, 425, 600, 850, 1700],
        )
        self.assertEqual(config.supported_extensions, [".jpg", ".jpeg", ".png", ".webp"])
        self.assertEqual(config.duplicates.phash_size, 16)
        self.assertEqual(config.duplicates.max_hamming_distance, 8)

    def test_category_mapping_zero_to_eight(self) -> None:
        config = load_dataset_config()
        by_id = config.category_by_id
        by_name = config.category_by_name

        self.assertEqual(set(by_id.keys()), set(range(9)))
        self.assertEqual(by_id[0], CategorySpec(id=0, name="53 M", size_microns=53))
        self.assertEqual(by_id[8], CategorySpec(id=8, name="1700 M", size_microns=1700))
        self.assertEqual(by_name["106 M"].id, 2)
        self.assertEqual(by_name["850 M"].size_microns, 850)

    def test_relative_path_resolution_default_base_dir(self) -> None:
        config = load_dataset_config()
        repo_root = Path(__file__).resolve().parent.parent

        self.assertEqual(config.base_dir, repo_root)
        self.assertEqual(config.raw_images_path, repo_root / "Raw Images")
        self.assertEqual(config.processed_path, repo_root / "dataset" / "processed")
        self.assertEqual(config.review_path, repo_root / "dataset" / "review")
        self.assertEqual(config.manifests_path, repo_root / "dataset" / "manifests")
        self.assertEqual(config.splits_path, repo_root / "dataset" / "splits")
        self.assertEqual(config.duplicates_path, repo_root / "dataset" / "duplicates")
        self.assertEqual(
            config.preprocessing_report_path,
            repo_root / "outputs" / "reports" / "results.csv",
        )
        self.assertEqual(config.excluded_dir_names, {"mix", "all photos sand"})

    def test_load_from_custom_yaml_and_base_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "custom.yaml"
            base_dir = root / "workspace"
            config_path.write_text(
                textwrap.dedent(
                    """
                    project_name: "SandVision"
                    dataset_version: "test"
                    raw_images_dir: "raw"
                    excluded_dirs: ["Mix"]
                    categories:
                      - {id: 0, name: "A", size_microns: 10}
                      - {id: 1, name: "B", size_microns: 20}
                    supported_extensions: ["jpg", ".PNG", "jpeg"]
                    outputs:
                      processed_dir: "out/processed"
                      review_dir: "out/review"
                      manifests_dir: "out/manifests"
                      splits_dir: "out/splits"
                      duplicates_dir: "out/dups"
                      preprocessing_report: "out/report.csv"
                    splitting:
                      train_ratio: 0.6
                      val_ratio: 0.2
                      test_ratio: 0.2
                      random_seed: 7
                    """
                ).strip(),
                encoding="utf-8",
            )

            config = load_dataset_config(config_path=config_path, base_dir=base_dir)

            self.assertEqual(config.base_dir, base_dir.resolve())
            self.assertEqual(config.raw_images_path, base_dir.resolve() / "raw")
            self.assertEqual(config.processed_path, base_dir.resolve() / "out" / "processed")
            self.assertEqual(config.preprocessing_report_path, base_dir.resolve() / "out" / "report.csv")
            self.assertEqual(config.supported_extensions, [".jpg", ".png", ".jpeg"])
            self.assertEqual(config.splitting.random_seed, 7)

    def test_invalid_split_ratio_sum_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "bad_split.yaml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    project_name: "SandVision"
                    dataset_version: "bad"
                    raw_images_dir: "Raw Images"
                    excluded_dirs: []
                    categories:
                      - {id: 0, name: "A", size_microns: 10}
                    supported_extensions: [".jpg"]
                    splitting:
                      train_ratio: 0.8
                      val_ratio: 0.2
                      test_ratio: 0.2
                    """
                ).strip(),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Split ratios must sum to 1.0"):
                load_dataset_config(config_path=config_path)

    def test_duplicate_category_id_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "dup_id.yaml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    project_name: "SandVision"
                    dataset_version: "bad"
                    raw_images_dir: "Raw Images"
                    excluded_dirs: []
                    categories:
                      - {id: 0, name: "A", size_microns: 10}
                      - {id: 0, name: "B", size_microns: 20}
                    supported_extensions: [".jpg"]
                    splitting:
                      train_ratio: 0.7
                      val_ratio: 0.15
                      test_ratio: 0.15
                    """
                ).strip(),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Category IDs must be unique"):
                load_dataset_config(config_path=config_path)

    def test_excluded_dir_overlapping_category_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "overlap.yaml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    project_name: "SandVision"
                    dataset_version: "bad"
                    raw_images_dir: "Raw Images"
                    excluded_dirs: ["A"]
                    categories:
                      - {id: 0, name: "A", size_microns: 10}
                    supported_extensions: [".jpg"]
                    splitting:
                      train_ratio: 0.7
                      val_ratio: 0.15
                      test_ratio: 0.15
                    """
                ).strip(),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "must not overlap category names"):
                load_dataset_config(config_path=config_path)

    def test_missing_config_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dataset_config(config_path="D:/definitely/not/here/dataset.yaml")


class ScannerTests(unittest.TestCase):
    """Tests for read-only dataset scanning."""

    def test_scan_recognizes_categories_and_finds_supported_files_recursively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "img1.jpg")
            _make_image(raw / "53 M" / "nested" / "img2.jpeg")
            _make_image(raw / "75 M" / "img3.png", fmt="PNG")
            _make_image(raw / "75 M" / "img4.webp", fmt="WEBP")
            cfg = load_dataset_config(cfg_path, base_dir=root)

            result = scan_dataset(cfg)

            self.assertEqual(result.categories_found, ["53 M", "75 M"])
            self.assertEqual(result.missing_categories, [])
            self.assertEqual(result.category_counts, {"53 M": 2, "75 M": 2})
            self.assertEqual([f.filename for f in result.files], ["img1.jpg", "img2.jpeg", "img3.png", "img4.webp"])
            self.assertTrue(all(f.is_supported_extension for f in result.files))
            self.assertTrue(all(f.original_path.startswith("Raw Images/") for f in result.files))

    def test_scan_detects_unknown_folders_missing_categories_and_root_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "img1.jpg")
            (raw / "mystery").mkdir(parents=True)
            _make_image(raw / "mystery" / "hidden_in_unknown.jpg")
            (raw / "stray.txt").write_text("note", encoding="utf-8")
            cfg = load_dataset_config(cfg_path, base_dir=root)

            result = scan_dataset(cfg)

            self.assertIn("mystery", result.unknown_folders)
            self.assertIn("75 M", result.missing_categories)
            self.assertEqual(result.category_counts["75 M"], 0)
            self.assertIn("Raw Images/stray.txt", result.root_files)
            # Unknown folder contents must not be scanned as dataset files.
            self.assertTrue(all("mystery" not in f.original_path for f in result.files))

    def test_scan_skips_dotfiles_and_excluded_dirs_without_entering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "img1.jpg")
            _make_image(raw / "53 M" / ".hidden.jpg")
            (raw / "53 M" / ".DS_Store").write_text("meta", encoding="utf-8")

            # Excluded dirs must never be scanned.
            mix = raw / "Mix"
            all_photos = raw / "All photos sand"
            _make_image(mix / "should_not_scan.jpg")
            _make_image(all_photos / "also_should_not_scan.jpg")
            (raw / ".hidden_dir").mkdir()
            _make_image(raw / ".hidden_dir" / "nope.jpg")

            cfg = load_dataset_config(cfg_path, base_dir=root)
            result = scan_dataset(cfg)

            paths = [f.original_path for f in result.files]
            self.assertEqual(paths, ["Raw Images/53 M/img1.jpg"])
            self.assertEqual(sorted(result.ignored_excluded_dirs), ["All photos sand", "Mix"])
            self.assertTrue(all("Mix/" not in p and "All photos sand/" not in p for p in paths))
            self.assertTrue(all(".hidden" not in p for p in paths))

    def test_scan_handles_empty_category_and_unsupported_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            (raw / "53 M").mkdir(parents=True)  # empty
            _make_image(raw / "75 M" / "ok.jpg")
            (raw / "75 M" / "notes.txt").write_text("hello", encoding="utf-8")
            cfg = load_dataset_config(cfg_path, base_dir=root)

            result = scan_dataset(cfg)

            self.assertIn("53 M", result.missing_categories)
            self.assertEqual(result.category_counts["53 M"], 0)
            self.assertEqual(len(result.files), 1)
            self.assertEqual(len(result.unsupported_files), 1)
            self.assertEqual(result.unsupported_files[0].filename, "notes.txt")
            self.assertFalse(result.unsupported_files[0].is_supported_extension)


class MetadataTests(unittest.TestCase):
    """Tests for metadata extraction."""

    def test_extract_metadata_reads_dimensions_channels_hash_and_exif_absence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            img_path = _make_image(raw / "53 M" / "sample.jpg", size=(40, 30), fmt="JPEG")
            cfg = load_dataset_config(cfg_path, base_dir=root)
            scanned = scan_dataset(cfg).files[0]

            meta = extract_image_metadata(scanned, cfg, processing_status_map={})

            self.assertTrue(meta.decode_ok)
            self.assertEqual(meta.width, 40)
            self.assertEqual(meta.height, 30)
            self.assertEqual(meta.channels, 3)
            self.assertIsNotNone(meta.sha256)
            self.assertEqual(len(meta.sha256), 64)
            self.assertEqual(meta.file_size_bytes, img_path.stat().st_size)
            self.assertIsNone(meta.capture_date)
            self.assertIsNone(meta.camera_model)
            self.assertIsNone(meta.capture_session_id)  # never fabricated
            self.assertEqual(meta.processing_status, "unprocessed")
            self.assertIn("missing_capture_session_id", meta.metadata_warnings)

    def test_extract_metadata_uses_processing_status_map_and_keeps_session_null(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            _make_image(raw / "75 M" / "img.jpg", size=(20, 20))
            report_path = root / "outputs" / "reports"
            report_path.mkdir(parents=True)
            (report_path / "results.csv").write_text(
                "category,image,status\n75 M,img.jpg,Accepted\n",
                encoding="utf-8",
            )
            cfg = load_dataset_config(cfg_path, base_dir=root)
            scanned = scan_dataset(cfg).files[0]

            status_map = load_processing_status_map(cfg.preprocessing_report_path)
            self.assertEqual(status_map[("75 M", "img.jpg")], "Accepted")
            meta = extract_image_metadata(scanned, cfg, status_map)
            self.assertEqual(meta.processing_status, "Accepted")
            self.assertIsNone(meta.capture_session_id)

    def test_load_processing_status_map_supports_filename_and_image_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Phase 1's results.csv uses ``category,filename,status``.
            phase1_report = root / "results.csv"
            phase1_report.write_text(
                "category,filename,status\n53 M,a.jpg,Accepted\n75 M,b.jpg,Review\n",
                encoding="utf-8",
            )
            phase1_map = load_processing_status_map(phase1_report)
            self.assertEqual(phase1_map[("53 M", "a.jpg")], "Accepted")
            self.assertEqual(phase1_map[("75 M", "b.jpg")], "Review")

            # Legacy fixtures may use ``category,image,status`` instead.
            legacy_report = root / "legacy_results.csv"
            legacy_report.write_text(
                "category,image,status\n106 M,c.jpg,Accepted\n",
                encoding="utf-8",
            )
            legacy_map = load_processing_status_map(legacy_report)
            self.assertEqual(legacy_map[("106 M", "c.jpg")], "Accepted")

    def test_extract_batch_metadata_includes_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "ok.jpg")
            (raw / "53 M" / "notes.txt").write_text("abc", encoding="utf-8")
            cfg = load_dataset_config(cfg_path, base_dir=root)
            scan = scan_dataset(cfg)

            metas = extract_batch_metadata(scan, cfg, include_unsupported=True)
            names = [m.filename for m in metas]
            self.assertEqual(names, ["ok.jpg", "notes.txt"])


class ValidatorTests(unittest.TestCase):
    """Tests for dataset validation rules."""

    def _make_cfg(self, root: Path) -> DatasetConfig:
        return load_dataset_config(_write_test_config(root), base_dir=root)

    def test_validation_catches_corrupted_zero_unsupported_small_and_bad_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "ok.jpg", size=(256, 256))
            (raw / "53 M" / "corrupt.jpg").write_bytes(b"not a jpeg")
            (raw / "53 M" / "empty.jpg").write_bytes(b"")
            (raw / "53 M" / "notes.txt").write_text("hello", encoding="utf-8")
            # valid but suspiciously small (< min_file_size_bytes) and dimensions too small
            tiny = raw / "53 M" / "tiny.png"
            tiny.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), color=(0, 0, 0)).save(tiny, format="PNG")
            # bad dimensions (too wide relative to aspect ratio / max width not hit but aspect ratio fails)
            _make_image(raw / "75 M" / "wide.jpg", size=(800, 100))

            # Use a min_file_size_bytes that makes the tiny PNG suspicious but not the normal JPEG.
            cfg_path = _write_test_config(root)
            cfg2_path = root / "dataset2.yaml"
            cfg2_path.write_text(
                cfg_path.read_text(encoding="utf-8").replace("min_file_size_bytes: 100", "min_file_size_bytes: 1024"),
                encoding="utf-8",
            )
            cfg = load_dataset_config(cfg2_path, base_dir=root)

            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg, include_unsupported=True)
            report = validate_dataset(scan, metas, cfg)

            by_name = {m.filename: m for m in metas}
            self.assertEqual(by_name["ok.jpg"].validation_status, "valid")
            self.assertIn("corrupted_image", by_name["corrupt.jpg"].validation_issues)
            self.assertIn("empty_image", by_name["empty.jpg"].validation_issues)
            self.assertIn("unsupported_format", by_name["notes.txt"].validation_issues)
            self.assertIn("suspiciously_small_file", by_name["tiny.png"].validation_issues)
            self.assertIn("unexpected_dimensions", by_name["tiny.png"].validation_issues)
            self.assertIn("unexpected_dimensions", by_name["wide.jpg"].validation_issues)

            self.assertGreater(report.invalid_images, 0)
            self.assertEqual(report.total_images, len(metas))

    def test_validation_warns_for_missing_exif_but_does_not_invalidate_clean_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            # PNG without EXIF should be valid if dimensions/channels/size are fine.
            png_path = raw / "53 M" / "clean.png"
            png_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), color=(10, 20, 30)).save(png_path, format="PNG")
            # ensure file is not "suspiciously small" by checking; PNG may be small, so use JPEG too.
            jpg_path = raw / "75 M" / "clean.jpg"
            _make_image(jpg_path, size=(128, 96), fmt="JPEG")

            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            report = validate_dataset(scan, metas, cfg)

            by_name = {m.filename: m for m in metas}
            # JPEG should be comfortably above min size (test config uses min_file_size_bytes=100).
            self.assertGreater(by_name["clean.jpg"].file_size_bytes, cfg.validation.min_file_size_bytes)
            self.assertEqual(by_name["clean.jpg"].validation_status, "valid")
            self.assertIn("missing_exif_metadata", by_name["clean.jpg"].metadata_warnings)
            self.assertNotIn("missing_exif_metadata", by_name["clean.jpg"].validation_issues)
            # PNG may be small depending on encoding; but missing EXIF alone must not invalidate.
            self.assertNotIn("missing_capture_date", by_name["clean.png"].validation_issues)
            self.assertIn("missing_exif_metadata", by_name["clean.png"].metadata_warnings)
            self.assertIsNone(by_name["clean.png"].capture_session_id)
            self.assertIn(report.dataset_validation_status, {"valid", "valid_with_warnings", "invalid"})

    def test_validation_flags_duplicates_without_modifying_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            p1 = _make_image(raw / "53 M" / "a.jpg", size=(64, 64))
            p2 = _make_image(raw / "53 M" / "b.jpg", size=(64, 64))
            before = {
                str(p1): (p1.stat().st_size, p1.stat().st_mtime_ns),
                str(p2): (p2.stat().st_size, p2.stat().st_mtime_ns),
            }

            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            dup_map = {metas[0].image_id: [metas[1].image_id], metas[1].image_id: [metas[0].image_id]}
            report = validate_dataset(scan, metas, cfg, duplicate_map=dup_map)

            self.assertTrue(any("duplicate_file" in m.metadata_warnings for m in metas))
            self.assertTrue(any(r.get("duplicate_of") for r in report.flagged_records))
            # No files deleted or modified.
            self.assertTrue(p1.exists())
            self.assertTrue(p2.exists())
            after = {
                str(p1): (p1.stat().st_size, p1.stat().st_mtime_ns),
                str(p2): (p2.stat().st_size, p2.stat().st_mtime_ns),
            }
            self.assertEqual(before, after)

    def test_write_validation_report_creates_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "ok.jpg", size=(64, 64))
            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            report = validate_dataset(scan, metas, cfg)
            out = root / "out" / "validation_report.json"

            written = write_validation_report(report, out)

            self.assertEqual(written, out)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["total_images"], 1)
            self.assertIn("dataset_validation_status", data)




class DuplicateDetectionTests(unittest.TestCase):
    """Tests for exact and near-duplicate detection."""

    def _make_cfg(self, root: Path) -> DatasetConfig:
        return load_dataset_config(_write_test_config(root), base_dir=root)

    def _snapshot(self, paths: list[Path]) -> dict[str, tuple[int, int, bytes]]:
        snap: dict[str, tuple[int, int, bytes]] = {}
        for p in paths:
            snap[str(p)] = (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
        return snap

    def test_default_phash_size_is_256_bits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root)
            # Use the new 256-bit default explicitly for this synthetic dataset.
            cfg_path.write_text(
                cfg_path.read_text(encoding="utf-8").replace(
                    "phash_size: 8", "phash_size: 16"
                ),
                encoding="utf-8",
            )
            raw = root / "Raw Images"
            _make_image(raw / "53 M" / "a.jpg", size=(48, 48), color=(120, 90, 60))
            _make_image(raw / "75 M" / "b.jpg", size=(48, 48), color=(20, 180, 90))

            cfg = load_dataset_config(cfg_path, base_dir=root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            result = detect_duplicates(metas, cfg)

            self.assertEqual(cfg.duplicates.phash_size, 16)
            self.assertEqual(len(result.phash_map), 2)
            for value in result.phash_map.values():
                # 16x16 bits = 256 bits = 64 hex characters.
                self.assertEqual(len(value), 64)

    def test_detects_exact_sha256_duplicates_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            p1 = _make_image(raw / "53 M" / "orig.jpg", size=(96, 72), color=(120, 110, 100), fmt="JPEG")
            p2 = raw / "75 M" / "copy.jpg"
            p2.parent.mkdir(parents=True, exist_ok=True)
            p2.write_bytes(p1.read_bytes())  # exact byte copy
            # Structurally distinct image (not a uniform color) so pHash won't flag it as near-duplicate.
            p3 = raw / "53 M" / "different.jpg"
            img = Image.new("RGB", (96, 72), color=(255, 255, 255))
            px = img.load()
            for y in range(72):
                for x in range(96):
                    if ((x // 8) + (y // 8)) % 2 == 0:
                        px[x, y] = (10, 20, 180)
                    else:
                        px[x, y] = (220, 180, 30)
            img.save(p3, format="JPEG", quality=95)

            before = self._snapshot([p1, p2, p3])
            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)

            result = detect_duplicates(metas, cfg)
            report_path = write_duplicate_report(result, cfg=cfg)

            self.assertEqual(result.exact_pair_count, 1)
            self.assertEqual(result.exact_group_count, 1)
            self.assertTrue(report_path.exists())
            self.assertEqual(report_path, cfg.duplicates_path / "duplicate_report.csv")

            exact = [r for r in result.records if r.duplicate_type == "exact_sha256"]
            self.assertEqual(len(exact), 1)
            # The exact SHA-256 pair must NOT also be emitted as a near-phash pair.
            exact_pairs = {(r.image_id, r.compared_image_id) for r in exact}
            near_dupes_of_exact = [
                r for r in result.records
                if r.duplicate_type == "near_phash"
                and (r.image_id, r.compared_image_id) in exact_pairs
            ]
            self.assertEqual(near_dupes_of_exact, [])
            rec = exact[0]
            self.assertEqual(rec.review_status, "review_exact_duplicate")
            self.assertEqual(rec.hash_similarity, 1.0)
            self.assertEqual(rec.hamming_distance, 0)
            self.assertNotEqual(rec.image_id, rec.compared_image_id)

            self.assertIn(rec.image_id, result.duplicate_map)
            self.assertIn(rec.compared_image_id, result.duplicate_map)
            self.assertIn(rec.compared_image_id, result.duplicate_map[rec.image_id])

            header = report_path.read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertEqual(
                header,
                [
                    "image_id",
                    "original_filename",
                    "compared_filename",
                    "hash_similarity",
                    "duplicate_type",
                    "review_status",
                    "compared_image_id",
                    "original_category",
                    "compared_category",
                    "hamming_distance",
                    "original_path",
                    "compared_path",
                ],
            )
            with report_path.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            exact_rows = [r for r in rows if r["duplicate_type"] == "exact_sha256"]
            self.assertEqual(len(exact_rows), 1)
            self.assertEqual(exact_rows[0]["review_status"], "review_exact_duplicate")
            self.assertEqual(float(exact_rows[0]["hash_similarity"]), 1.0)
            # Same exact pair must not also appear as a near_phash row.
            near_rows = [r for r in rows if r["duplicate_type"] == "near_phash"]
            exact_pair = {exact_rows[0]["image_id"], exact_rows[0]["compared_image_id"]}
            self.assertFalse(any({r["image_id"], r["compared_image_id"]} == exact_pair for r in near_rows))
            self.assertEqual(before, self._snapshot([p1, p2, p3]))

    def test_detects_near_duplicate_phash_but_not_unrelated_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            base = _make_image(raw / "53 M" / "base.jpg", size=(128, 96), color=(100, 100, 100), fmt="JPEG")

            with Image.open(base) as img:
                px = img.load()
                w, h = img.size
                for y in range(h):
                    for x in range(w):
                        r, g, b = px[x, y]
                        px[x, y] = (min(255, r + 8), min(255, g + 8), min(255, b + 8))
                near_path = raw / "75 M" / "near.jpg"
                near_path.parent.mkdir(parents=True, exist_ok=True)
                img.save(near_path, format="JPEG", quality=70)

            diff = Image.new("RGB", (128, 96), color=(255, 255, 255))
            dpx = diff.load()
            for y in range(0, 96, 4):
                for x in range(0, 128, 4):
                    dpx[x, y] = (0, 0, 0)
            diff_path = raw / "53 M" / "different.jpg"
            diff.save(diff_path, format="JPEG", quality=95)

            before = self._snapshot([base, near_path, diff_path])
            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            result = detect_duplicates(metas, cfg)

            near_records = [r for r in result.records if r.duplicate_type == "near_phash"]
            exact_records = [r for r in result.records if r.duplicate_type == "exact_sha256"]
            self.assertEqual(len(exact_records), 0)
            self.assertGreaterEqual(len(near_records), 1)

            names = {(r.original_filename, r.compared_filename) for r in near_records}
            self.assertTrue(
                any(("base.jpg" in a and "near.jpg" in b) or ("near.jpg" in a and "base.jpg" in b) for a, b in names)
            )
            diff_pairs = [r for r in near_records if "different.jpg" in (r.original_filename, r.compared_filename)]
            self.assertEqual(diff_pairs, [])

            for rec in near_records:
                self.assertEqual(rec.review_status, "review_near_duplicate")
                self.assertLessEqual(rec.hamming_distance, cfg.duplicates.max_hamming_distance)
                self.assertGreaterEqual(rec.hash_similarity, 0.0)
                self.assertLessEqual(rec.hash_similarity, 1.0)

            self.assertEqual(before, self._snapshot([base, near_path, diff_path]))

    def test_zero_duplicates_writes_header_only_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            # Use random/noisy images to ensure pHash does not collide.
            import random as _random
            rng = _random.Random(42)
            a = raw / "53 M" / "a.jpg"
            a.parent.mkdir(parents=True, exist_ok=True)
            img_a = Image.new("RGB", (128, 128))
            px = img_a.load()
            for y in range(128):
                for x in range(128):
                    px[x, y] = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            img_a.save(a, format="JPEG", quality=95)

            b = raw / "75 M" / "b.jpg"
            b.parent.mkdir(parents=True, exist_ok=True)
            img_b = Image.new("RGB", (128, 128))
            px = img_b.load()
            for y in range(128):
                for x in range(128):
                    px[x, y] = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            img_b.save(b, format="JPEG", quality=95)

            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            result = detect_duplicates(metas, cfg)
            out = write_duplicate_report(result, cfg=cfg)

            self.assertEqual(result.exact_pair_count, 0)
            self.assertEqual(result.near_pair_count, 0)
            self.assertEqual(result.records, [])
            content = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                content[0],
                "image_id,original_filename,compared_filename,hash_similarity,duplicate_type,review_status,compared_image_id,original_category,compared_category,hamming_distance,original_path,compared_path",
            )
            self.assertEqual(len(content), 1)

    def test_validate_dataset_with_duplicate_map_surfaces_warnings_without_moving_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "Raw Images"
            p1 = _make_image(raw / "53 M" / "orig.jpg", size=(96, 72), color=(120, 110, 100), fmt="JPEG")
            p2 = raw / "75 M" / "copy.jpg"
            p2.parent.mkdir(parents=True, exist_ok=True)
            p2.write_bytes(p1.read_bytes())
            before = self._snapshot([p1, p2])

            cfg = self._make_cfg(root)
            scan = scan_dataset(cfg)
            metas = extract_batch_metadata(scan, cfg)
            dup_res = detect_duplicates(metas, cfg)
            report = validate_dataset(scan, metas, cfg, duplicate_map=dup_res.duplicate_map)

            flagged = [m for m in metas if "duplicate_file" in m.metadata_warnings]
            self.assertEqual(len(flagged), 2)
            self.assertTrue(all(m.validation_status == "valid" for m in metas))
            self.assertTrue(any(r.get("duplicate_of") for r in report.flagged_records))
            self.assertEqual(before, self._snapshot([p1, p2]))


def _make_meta(
    image_id: str,
    *,
    category_id: int = 0,
    category_name: str = "53 M",
    size_microns: int = 53,
    validation_status: str = "valid",
    capture_session_id: str | None = None,
    original_path: str | None = None,
    filename: str | None = None,
) -> ImageMetadata:
    """Build an ImageMetadata record directly for manifest/split unit tests."""
    relative_path = original_path or f"Raw Images/{category_name}/{image_id}.jpg"
    return ImageMetadata(
        image_id=image_id,
        filename=filename or f"{image_id}.jpg",
        file_extension=".jpg",
        original_path=relative_path,
        absolute_path=f"C:/synthetic/{image_id}.jpg",
        category_id=category_id,
        category_name=category_name,
        size_microns=size_microns,
        width=512,
        height=512,
        channels=3,
        file_size_bytes=2048,
        sha256=f"{image_id:0>64}"[-64:],
        capture_date=None,
        camera_model=None,
        capture_session_id=capture_session_id,
        processing_status="unprocessed",
        validation_status=validation_status,
        decode_ok=True,
    )


class ManifestTests(unittest.TestCase):
    """Tests for deterministic image/category manifest generation."""

    def _make_cfg(self, root: Path) -> DatasetConfig:
        cfg_path = _write_test_config(root, extra_categories=NINE_CATEGORY_YAML)
        return load_dataset_config(cfg_path, base_dir=root)

    def test_images_manifest_has_exact_columns_nulls_and_sorted_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            records = [
                _make_meta(
                    "img_b",
                    category_id=1,
                    category_name="75 M",
                    size_microns=75,
                    original_path="Raw Images/75 M/b.jpg",
                ),
                _make_meta(
                    "img_a",
                    category_id=0,
                    original_path="Raw Images/53 M/a.jpg",
                ),
                _make_meta(
                    "img_c",
                    category_id=0,
                    original_path="Raw Images/53 M/c.jpg",
                    validation_status="invalid",
                ),
            ]

            path = write_images_manifest(records, cfg)

            self.assertEqual(path, cfg.manifests_path / "images.csv")
            self.assertTrue(path.exists())
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, IMAGE_MANIFEST_COLUMNS)
            self.assertEqual(len(IMAGE_MANIFEST_COLUMNS), 17)
            # Deterministic order: category_id, then original_path, then image_id.
            self.assertEqual([row["image_id"] for row in rows], ["img_a", "img_c", "img_b"])

            first = rows[0]
            self.assertEqual(first["category_id"], "0")
            self.assertEqual(first["category_name"], "53 M")
            self.assertEqual(first["validation_status"], "valid")
            # Null metadata must round-trip as clean empty fields.
            for column in (
                "capture_session_id",
                "camera_model",
                "capture_date",
                "split",
            ):
                self.assertEqual(first[column], "")
            self.assertEqual(len(rows[0]), len(IMAGE_MANIFEST_COLUMNS))

    def test_categories_manifest_covers_all_categories_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            records = [
                _make_meta("a", category_id=0, validation_status="valid"),
                _make_meta("b", category_id=0, validation_status="valid"),
                _make_meta("c", category_id=0, validation_status="invalid"),
                _make_meta(
                    "d",
                    category_id=3,
                    category_name="150 M",
                    size_microns=150,
                    validation_status="valid",
                ),
                _make_meta(
                    "e",
                    category_id=3,
                    category_name="150 M",
                    size_microns=150,
                    validation_status="unknown",
                ),
            ]

            path = write_categories_manifest(records, cfg)

            self.assertEqual(path, cfg.manifests_path / "categories.csv")
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, CATEGORY_MANIFEST_COLUMNS)
            self.assertEqual(len(CATEGORY_MANIFEST_COLUMNS), 6)
            self.assertEqual(len(rows), 9)
            self.assertEqual([int(row["category_id"]) for row in rows], list(range(9)))

            first = rows[0]
            self.assertEqual(first["category_name"], "53 M")
            self.assertEqual(int(first["image_count"]), 3)
            self.assertEqual(int(first["valid_count"]), 2)
            self.assertEqual(int(first["invalid_count"]), 1)

            fourth = rows[3]
            self.assertEqual(fourth["category_name"], "150 M")
            self.assertEqual(int(fourth["image_count"]), 2)
            self.assertEqual(int(fourth["valid_count"]), 1)
            self.assertEqual(int(fourth["invalid_count"]), 1)

            # Missing categories still appear with zero counts.
            second = rows[1]
            self.assertEqual(int(second["image_count"]), 0)
            self.assertEqual(int(second["valid_count"]), 0)
            self.assertEqual(int(second["invalid_count"]), 0)

    def test_manifests_are_byte_for_byte_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            records = [
                _make_meta(
                    f"img_{index:02d}",
                    category_id=index % 9,
                    category_name=["53 M", "75 M", "106 M", "150 M", "212 M", "425 M", "600 M", "850 M", "1700 M"][index % 9],
                    size_microns=[53, 75, 106, 150, 212, 425, 600, 850, 1700][index % 9],
                    validation_status="valid" if index % 3 else "invalid",
                )
                for index in range(18)
            ]

            first_paths = write_manifests(records, cfg)
            first_bytes = {
                name: path.read_bytes() for name, path in first_paths.items()
            }
            self.assertEqual(set(first_paths), {"images", "categories"})

            # Re-run with reversed input; sorting must make output identical.
            second_paths = write_manifests(list(reversed(records)), cfg)
            second_bytes = {
                name: path.read_bytes() for name, path in second_paths.items()
            }

            self.assertEqual(first_bytes, second_bytes)


class SplitTests(unittest.TestCase):
    """Tests for deterministic, leakage-aware train/validation/test splitting."""

    def _make_cfg(
        self,
        root: Path,
        *,
        seed: int = 42,
        filename: str = "dataset.yaml",
    ) -> DatasetConfig:
        cfg_path = _write_test_config(root, extra_categories=NINE_CATEGORY_YAML)
        content = cfg_path.read_text(encoding="utf-8").replace(
            "random_seed: 42", f"random_seed: {seed}"
        )
        if filename != "dataset.yaml":
            cfg_path = root / filename
        cfg_path.write_text(content, encoding="utf-8")
        return load_dataset_config(cfg_path, base_dir=root)

    def test_split_reproducible_and_seed_sensitive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg42 = self._make_cfg(root, seed=42)
            records = [
                _make_meta(
                    f"img_{index:02d}",
                    category_id=0,
                    original_path=f"Raw Images/53 M/img_{index:02d}.jpg",
                )
                for index in range(20)
            ]

            first = split_dataset(records, cfg42)
            first_paths = write_split_csvs(first, cfg42)
            first_bytes = {
                name: path.read_bytes() for name, path in first_paths.items()
            }
            first_mapping = {meta.image_id: meta.split for meta in records}

            self.assertEqual(set(first_paths), {"train", "validation", "test"})
            for path in first_paths.values():
                self.assertTrue(path.exists())
                with path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, IMAGE_MANIFEST_COLUMNS)
                    for row in reader:
                        self.assertIn(row["split"], {"train", "validation", "test"})

            # Same seed -> identical assignment and byte-identical CSVs.
            second = split_dataset(records, cfg42)
            second_paths = write_split_csvs(second, cfg42)
            second_bytes = {
                name: path.read_bytes() for name, path in second_paths.items()
            }
            second_mapping = {meta.image_id: meta.split for meta in records}
            self.assertEqual(first_bytes, second_bytes)
            self.assertEqual(first_mapping, second_mapping)

            # A different deterministic seed must change the assignment.
            cfg7 = self._make_cfg(root, seed=7, filename="dataset_seed7.yaml")
            split_dataset(records, cfg7)
            third_mapping = {meta.image_id: meta.split for meta in records}
            self.assertNotEqual(first_mapping, third_mapping)

    def test_invalid_images_excluded_and_absent_from_split_csvs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            valid = [
                _make_meta(
                    f"ok_{index:02d}",
                    category_id=0,
                    original_path=f"Raw Images/53 M/ok_{index:02d}.jpg",
                )
                for index in range(6)
            ]
            invalid = [
                _make_meta("bad_1", category_id=0, validation_status="invalid"),
                _make_meta(
                    "bad_2",
                    category_id=1,
                    category_name="75 M",
                    size_microns=75,
                    validation_status="unknown",
                ),
            ]

            result = split_dataset(valid + invalid, cfg)

            for meta in invalid:
                self.assertEqual(meta.split, "excluded")
            self.assertEqual(result.split_counts["excluded"], 2)
            split_ids = {
                meta.image_id
                for records in (result.train_records, result.val_records, result.test_records)
                for meta in records
            }
            self.assertFalse(split_ids & {"bad_1", "bad_2"})

            paths = write_split_csvs(result, cfg)
            csv_ids: set[str] = set()
            for path in paths.values():
                with path.open("r", encoding="utf-8", newline="") as handle:
                    csv_ids.update(row["image_id"] for row in csv.DictReader(handle))
            self.assertFalse(csv_ids & {"bad_1", "bad_2"})
            self.assertFalse((cfg.splits_path / "excluded.csv").exists())

    def test_category_represented_in_every_split_when_three_plus_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            records = [
                _make_meta(
                    f"c0_{index:02d}",
                    category_id=0,
                    original_path=f"Raw Images/53 M/c0_{index:02d}.jpg",
                )
                for index in range(12)
            ]

            result = split_dataset(records, cfg)

            self.assertEqual({meta.split for meta in records}, {"train", "validation", "test"})
            self.assertEqual(result.split_counts["train"] + result.split_counts["validation"] + result.split_counts["test"], 12)
            counts = result.category_split_counts["53 M"]
            self.assertGreaterEqual(counts["train"], 1)
            self.assertGreaterEqual(counts["validation"], 1)
            self.assertGreaterEqual(counts["test"], 1)

    def test_large_duplicate_cluster_warm_start_goes_to_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (0, 1, 7, 42, 123):
                cfg = self._make_cfg(
                    root, seed=seed, filename=f"dataset_seed{seed}.yaml"
                )
                # One dominant duplicate cluster (12 images) plus 3 singleton
                # groups. Warm-start must keep the cluster in train.
                big_cluster = [
                    _make_meta(
                        f"big_{index:02d}",
                        category_id=0,
                        original_path=f"Raw Images/53 M/big_{index:02d}.jpg",
                        capture_session_id="large-cluster",
                    )
                    for index in range(12)
                ]
                singletons = [
                    _make_meta(
                        f"small_{index:02d}",
                        category_id=0,
                        original_path=f"Raw Images/53 M/small_{index:02d}.jpg",
                    )
                    for index in range(3)
                ]
                records = big_cluster + singletons

                result = split_dataset(records, cfg)

                self.assertEqual(result.group_count, 4)
                self.assertTrue(
                    all(meta.split == "train" for meta in big_cluster),
                    f"seed {seed} starved train of the large cluster",
                )
                counts = result.category_split_counts["53 M"]
                for split_name in ("train", "validation", "test"):
                    self.assertGreaterEqual(counts[split_name], 1)
                self.assertEqual(
                    sum(
                        result.split_counts[name]
                        for name in ("train", "validation", "test")
                    ),
                    15,
                )

    def test_duplicates_and_sessions_never_straddle_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            records = [
                _make_meta(
                    f"img_{index:02d}",
                    category_id=0,
                    original_path=f"Raw Images/53 M/img_{index:02d}.jpg",
                )
                for index in range(20)
            ]
            # Three images from the same capture session.
            for index in (0, 1, 2):
                records[index].capture_session_id = "session-A"

            duplicate_result = DuplicateResult()
            duplicate_result.records = [
                DuplicateRecord(
                    image_id="img_10",
                    original_filename="img_10.jpg",
                    compared_filename="img_11.jpg",
                    hash_similarity=1.0,
                    duplicate_type="exact_sha256",
                    review_status="review_exact_duplicate",
                    compared_image_id="img_11",
                    original_category="53 M",
                    compared_category="53 M",
                    hamming_distance=0,
                    original_path="Raw Images/53 M/img_10.jpg",
                    compared_path="Raw Images/53 M/img_11.jpg",
                ),
                DuplicateRecord(
                    image_id="img_12",
                    original_filename="img_12.jpg",
                    compared_filename="img_13.jpg",
                    hash_similarity=0.98,
                    duplicate_type="near_phash",
                    review_status="review_near_duplicate",
                    compared_image_id="img_13",
                    original_category="53 M",
                    compared_category="53 M",
                    hamming_distance=1,
                    original_path="Raw Images/53 M/img_12.jpg",
                    compared_path="Raw Images/53 M/img_13.jpg",
                ),
            ]

            result = split_dataset(records, cfg, duplicate_result=duplicate_result)

            self.assertTrue(result.session_metadata_available)
            self.assertIn("capture_session_id", result.limitation_note)
            self.assertNotIn("unavailable (null)", result.limitation_note)
            # 20 initial groups minus 2 session merges and 2 duplicate merges.
            self.assertEqual(result.group_count, 16)
            self.assertEqual(len({records[index].split for index in (0, 1, 2)}), 1)
            self.assertEqual(records[10].split, records[11].split)
            self.assertEqual(records[12].split, records[13].split)

    def test_limitation_note_states_session_metadata_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)
            records = [
                _make_meta(
                    f"img_{index:02d}",
                    category_id=0,
                    original_path=f"Raw Images/53 M/img_{index:02d}.jpg",
                )
                for index in range(5)
            ]

            result = split_dataset(records, cfg)

            self.assertFalse(result.session_metadata_available)
            self.assertIn("capture_session_id metadata is unavailable (null)", result.limitation_note)
            self.assertIn("does NOT guarantee", result.limitation_note)
            self.assertIn("42", result.limitation_note)


class ReportingTests(unittest.TestCase):
    """Tests for the M0.8 dataset summary, charts, and report orchestration."""

    M08_KEYS = {
        "project_name",
        "dataset_version",
        "raw_images_dir",
        "grid",
        "total_images",
        "total_valid_images",
        "total_invalid_images",
        "images_per_category",
        "image_resolution_distribution",
        "duplicate_count",
        "missing_categories",
        "unknown_folders",
        "ignored_excluded_dirs",
        "split_distribution",
        "dataset_validation_status",
        "validation_issue_counts",
        "validation_warning_counts",
        "splitting_limitation_note",
    }

    def _build_dataset(self, root: Path) -> DatasetConfig:
        cfg_path = _write_test_config(root, extra_categories=NINE_CATEGORY_YAML)
        raw = root / "Raw Images"
        source = _make_image(raw / "53 M" / "a.jpg", size=(64, 64), color=(120, 90, 60))
        _make_image(raw / "53 M" / "b.jpg", size=(64, 64), color=(60, 120, 90))
        _make_image(raw / "75 M" / "c.jpg", size=(80, 60), color=(30, 60, 200))
        # Exact byte-for-byte duplicate in a different category.
        duplicate = raw / "75 M" / "copy_of_a.jpg"
        duplicate.parent.mkdir(parents=True, exist_ok=True)
        duplicate.write_bytes(source.read_bytes())
        return load_dataset_config(cfg_path, base_dir=root)

    def test_generate_report_writes_summary_charts_and_all_m08_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._build_dataset(root)

            scan = scan_dataset(cfg)
            metadata = extract_batch_metadata(scan, cfg)
            duplicates = detect_duplicates(metadata, cfg)
            report = validate_dataset(
                scan, metadata, cfg, duplicate_map=duplicates.duplicate_map
            )
            split = split_dataset(metadata, cfg, duplicate_result=duplicates)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                result = generate_report(
                    scan, metadata, report, duplicates, split, cfg
                )

            summary = result["summary"]
            self.assertTrue(self.M08_KEYS <= set(summary))

            # Summary JSON is valid, on disk, and matches the returned summary.
            summary_path = cfg.manifests_path / "dataset_summary.json"
            self.assertEqual(result["paths"]["dataset_summary"], summary_path)
            self.assertTrue(summary_path.exists())
            on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk, summary)
            self.assertTrue((cfg.manifests_path / "validation_report.json").exists())

            # Charts exist and are non-empty PNG files.
            charts = result["charts"]
            self.assertEqual(
                set(charts),
                {"category_distribution", "split_distribution"},
            )
            self.assertTrue(charts["category_distribution"].exists())
            self.assertTrue(charts["split_distribution"].exists())
            for path in charts.values():
                self.assertEqual(path.parent, cfg.manifests_path / "charts")
                self.assertGreater(path.stat().st_size, 0)

            # Required summary fields have the expected shapes/values.
            self.assertEqual(summary["project_name"], "SandVision")
            self.assertEqual(summary["dataset_version"], "test")
            self.assertEqual(summary["total_images"], 4)
            self.assertEqual(summary["total_valid_images"], 4)
            self.assertEqual(summary["total_invalid_images"], 0)
            self.assertEqual(len(summary["images_per_category"]), 9)
            for entry in summary["images_per_category"]:
                self.assertTrue(
                    {"category_id", "size_microns", "total", "valid", "invalid"}
                    <= set(entry)
                )
            self.assertEqual(summary["image_resolution_distribution"]["64x64"], 3)
            self.assertEqual(summary["image_resolution_distribution"]["80x60"], 1)

            duplicate_count = summary["duplicate_count"]
            self.assertEqual(
                duplicate_count["total_pairs"],
                duplicate_count["exact_pairs"] + duplicate_count["near_pairs"],
            )
            self.assertGreaterEqual(duplicate_count["exact_pairs"], 1)
            self.assertEqual(duplicate_count["exact_groups"], 1)
            self.assertGreaterEqual(duplicate_count["flagged_images"], 2)

            split_overall = summary["split_distribution"]["overall"]
            self.assertEqual(set(split_overall), {"train", "validation", "test", "excluded"})
            self.assertEqual(sum(split_overall.values()), 4)
            self.assertEqual(len(summary["split_distribution"]["per_category"]), 9)
            self.assertIn("capture_session_id", summary["splitting_limitation_note"])
            self.assertIn("SandVision Dataset Summary", stdout.getvalue())

    def test_format_terminal_report_handles_empty_summary_parts(self) -> None:
        summary = build_dataset_summary(None, [], None, None, None, load_dataset_config())
        text = format_terminal_report(summary)

        self.assertIn("SandVision Dataset Summary", text)
        self.assertIn("TOTAL", text)
        self.assertIn("no images", text)
        self.assertIn("Dataset splitting has not been run", text)

    def test_generate_charts_handles_empty_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_dataset_config(
                _write_test_config(root, extra_categories=NINE_CATEGORY_YAML),
                base_dir=root,
            )

            charts = generate_charts([], None, cfg)

            self.assertEqual(set(charts), {"category_distribution", "split_distribution"})
            for path in charts.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)


class CliTests(unittest.TestCase):
    """Integration tests for ``py -m src.dataset_manager`` on temp datasets."""

    @staticmethod
    def _run_cli(*args: str) -> tuple[int, str]:
        """Run the CLI with stdout captured and library logging suppressed."""
        buffer = io.StringIO()
        previous_disable = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with contextlib.redirect_stdout(buffer):
                code = cli_main(list(args))
        finally:
            logging.disable(previous_disable)
        return code, buffer.getvalue()

    def _make_cli_dataset(self, root: Path) -> Path:
        """Create a temp dataset with a Mix trap folder and return the config path."""
        cfg_path = _write_test_config(root, extra_categories=NINE_CATEGORY_YAML)
        raw = root / "Raw Images"
        _make_image(raw / "53 M" / "a.jpg", size=(64, 64), color=(120, 90, 60))
        _make_image(raw / "53 M" / "b.jpg", size=(64, 64), color=(60, 120, 90))
        _make_image(raw / "75 M" / "c.jpg", size=(80, 60), color=(30, 60, 200))
        # Excluded trap folders must never contribute to any output.
        _make_image(raw / "Mix" / "should_not_scan.jpg", size=(64, 64))
        _make_image(raw / "All photos sand" / "also_should_not_scan.jpg", size=(64, 64))
        # Unknown folder must be reported but never scanned.
        _make_image(raw / "mystery" / "unknown_should_not_scan.jpg", size=(64, 64))
        return cfg_path

    def _read_all_text(self, root: Path) -> str:
        """Return concatenated text of every CSV/JSON artifact under root."""
        chunks: list[str] = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".csv", ".json"}:
                chunks.append(path.read_text(encoding="utf-8"))
        return "\n".join(chunks)

    def test_cli_all_produces_expected_artifacts_and_never_includes_excluded_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = self._make_cli_dataset(root)

            code, output = self._run_cli("--config", str(cfg_path), "all")

            self.assertEqual(code, 0)
            self.assertIn("SandVision Dataset Summary", output)

            manifests = root / "dataset" / "manifests"
            splits = root / "dataset" / "splits"
            duplicates = root / "dataset" / "duplicates"
            expected_files = [
                manifests / "images.csv",
                manifests / "categories.csv",
                manifests / "validation_report.json",
                manifests / "dataset_summary.json",
                manifests / "charts" / "category_distribution.png",
                manifests / "charts" / "split_distribution.png",
                splits / "train.csv",
                splits / "validation.csv",
                splits / "test.csv",
                duplicates / "duplicate_report.csv",
            ]
            for path in expected_files:
                self.assertTrue(path.exists(), f"missing artifact: {path}")
            for png in (manifests / "charts").glob("*.png"):
                self.assertGreater(png.stat().st_size, 0)

            with (manifests / "images.csv").open("r", encoding="utf-8", newline="") as handle:
                image_rows = list(csv.DictReader(handle))
            self.assertEqual(len(image_rows), 3)
            self.assertEqual(
                {row["category_name"] for row in image_rows},
                {"53 M", "75 M"},
            )

            with (manifests / "categories.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                category_rows = list(csv.DictReader(handle))
            self.assertEqual(len(category_rows), 9)

            summary = json.loads(
                (manifests / "dataset_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["total_images"], 3)
            self.assertEqual(summary["total_valid_images"], 3)
            self.assertEqual(summary["missing_categories"], ["106 M", "150 M", "1700 M", "212 M", "425 M", "600 M", "850 M"])
            self.assertIn("Mix", summary["ignored_excluded_dirs"])
            self.assertIn("All photos sand", summary["ignored_excluded_dirs"])
            self.assertIn("mystery", summary["unknown_folders"])

            combined = self._read_all_text(root)
            for forbidden in (
                "Mix/",
                "All photos sand/",
                "should_not_scan",
                "also_should_not_scan",
                "unknown_should_not_scan",
            ):
                self.assertNotIn(forbidden, combined)

            # Original images are untouched and still present.
            self.assertTrue((root / "Raw Images" / "53 M" / "a.jpg").exists())
            self.assertTrue((root / "Raw Images" / "Mix" / "should_not_scan.jpg").exists())

    def test_cli_sequential_subcommands_each_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = self._make_cli_dataset(root)

            for command in ("scan", "validate", "duplicates", "manifest", "split", "report"):
                code, _output = self._run_cli("--config", str(cfg_path), command)
                self.assertEqual(code, 0, f"command failed: {command}")

            manifests = root / "dataset" / "manifests"
            self.assertTrue((manifests / "validation_report.json").exists())
            self.assertTrue((manifests / "images.csv").exists())
            self.assertTrue((manifests / "categories.csv").exists())
            self.assertTrue((manifests / "dataset_summary.json").exists())
            self.assertTrue((manifests / "charts" / "category_distribution.png").exists())
            self.assertTrue((manifests / "charts" / "split_distribution.png").exists())
            self.assertTrue((root / "dataset" / "duplicates" / "duplicate_report.csv").exists())
            for split_name in ("train", "validation", "test"):
                self.assertTrue((root / "dataset" / "splits" / f"{split_name}.csv").exists())

    def test_cli_all_handles_empty_raw_images_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_test_config(root, extra_categories=NINE_CATEGORY_YAML)
            (root / "Raw Images").mkdir(parents=True)

            code, output = self._run_cli("--config", str(cfg_path), "all")

            self.assertEqual(code, 0)
            self.assertIn("SandVision Dataset Summary", output)

            manifests = root / "dataset" / "manifests"
            summary = json.loads(
                (manifests / "dataset_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["total_images"], 0)
            self.assertEqual(summary["total_valid_images"], 0)
            self.assertEqual(summary["total_invalid_images"], 0)
            self.assertCountEqual(
                summary["missing_categories"],
                ["53 M", "75 M", "106 M", "150 M", "212 M", "425 M", "600 M", "850 M", "1700 M"],
            )
            self.assertEqual(
                summary["split_distribution"]["overall"],
                {"train": 0, "validation": 0, "test": 0, "excluded": 0},
            )
            for name in ("category_distribution", "split_distribution"):
                chart = manifests / "charts" / f"{name}.png"
                self.assertTrue(chart.exists())
                self.assertGreater(chart.stat().st_size, 0)
            for split_name in ("train", "validation", "test"):
                split_path = root / "dataset" / "splits" / f"{split_name}.csv"
                self.assertTrue(split_path.exists())
                content = split_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(content), 1)  # header only


if __name__ == "__main__":
    unittest.main()
