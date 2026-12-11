"""End-to-end Module 1 pipeline, manifest, calibration, structured debug, and CLI tests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.batch_processor import (
    PREPROCESSING_MANIFEST_FIELDS,
    process_batch,
    run_stage,
)
from src.config import load_settings
from src.main import build_parser, main
from tests.synthetic_utils import box_for_area, make_sand_grid_image


def _write_test_yaml(root: Path, raw_dir: Path) -> Path:
    cfg_path = root / "config" / "settings.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "raw_images_dir": str(raw_dir),
        "categories": ["106 M"],
        "processed_dir": "dataset/processed",
        "review_dir": "dataset/review",
        "reports_dir": "outputs/reports",
        "debug_dir": "outputs/debug",
        "dataset_config_path": "config/dataset.yaml",
        "acquisition": {
            "supported_formats": [".jpg", ".jpeg", ".png", ".webp"],
            "exif_transpose": False,
        },
        "grid": {
            "columns": 7,
            "rows": 9,
            "cell_width_mm": 25.4,
            "cell_height_mm": 25.4,
            "physical_width_mm": 177.8,
            "physical_height_mm": 228.6,
        },
        "geometry": {
            "perspective_correction": True,
            "subpixel_refinement": True,
            "preserve_aspect_ratio": True,
            "reference_aspect_ratio": 0.7778,
            "min_edge_length_px": 20.0,
            "max_opposite_edge_ratio": 1.65,
            "max_homography_cond": 1000000.0,
        },
        "calibration": {
            "enabled": True,
            "warn_on_low_resolution": True,
            "min_recommended_pixels_per_smallest_particle": 2.0,
            "max_nonuniform_scaling_fraction": 0.08,
            "min_valid_ppi": 10.0,
            "max_valid_ppi": 20000.0,
        },
        "quality": {
            "blur_detection": True,
            "exposure_detection": True,
            "contrast_detection": True,
            "min_laplacian_variance": 8.0,
            "min_brightness": 40.0,
            "max_brightness": 235.0,
            "min_contrast_std": 8.0,
            "underexposed_threshold": 35,
            "max_underexposed_fraction": 0.50,
            "overexposed_threshold": 245,
            "max_overexposed_fraction": 0.50,
        },
        "output": {
            "save_debug_images": True,
            "save_structured_debug": True,
            "save_calibration_metadata": True,
            "preserve_originals": True,
            "calibration_dir": "dataset/calibration",
            "manifests_dir": "dataset/manifests",
        },
    }
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return cfg_path


class Module1PipelineAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.raw = self.root / "Raw Images"
        self.cat_dir = self.raw / "106 M"
        self.cat_dir.mkdir(parents=True)

        box_w, box_h = box_for_area(1000, 1250, 0.5)

        accepted, _ = make_sand_grid_image(1000, 1250, box_w, box_h, seed=61)
        cv2.imwrite(str(self.cat_dir / "accepted.jpg"), accepted)

        occluded, _ = make_sand_grid_image(
            1000,
            1250,
            box_w,
            box_h,
            corner_indices=(0, 1, 2),
            seed=62,
        )
        cv2.imwrite(str(self.cat_dir / "occluded.jpg"), occluded)

        empty, _ = make_sand_grid_image(
            1000,
            1250,
            box_w,
            box_h,
            with_sand=False,
            seed=63,
        )
        cv2.imwrite(str(self.cat_dir / "empty.png"), empty)

        # Write a Module 0 images.csv with an explicit ID for accepted.jpg so
        # we verify Module 0 ID reuse without modifying images.csv.
        manifests_dir = self.root / "dataset" / "manifests"
        manifests_dir.mkdir(parents=True, exist_ok=True)
        self.images_csv = manifests_dir / "images.csv"
        with self.images_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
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
                    "image_id": "sv_02_m0accepted",
                    "filename": "accepted.jpg",
                    "category_id": "2",
                    "category_name": "106 M",
                    "size_microns": "106",
                    "original_path": "Raw Images/106 M/accepted.jpg",
                    "capture_session_id": "",
                }
            )
        self.initial_images_csv_text = self.images_csv.read_text(encoding="utf-8")

        self.cfg_path = _write_test_yaml(self.root, self.raw)
        self.settings = load_settings(self.cfg_path)

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_full_module1_outputs_structured_debug_manifest_and_calibration(self) -> None:
        summary = process_batch(self.settings)
        self.assertEqual(summary.total, 3)
        self.assertEqual(summary.processed, 1)
        self.assertEqual(summary.review, 2)
        self.assertEqual(summary.errors, 0)

        # Module 0 images.csv must remain completely untouched.
        self.assertEqual(
            self.images_csv.read_text(encoding="utf-8"),
            self.initial_images_csv_text,
        )

        # Standard processed/review outputs preserved.
        self.assertTrue((self.root / "dataset" / "processed" / "106 M" / "accepted.jpg").is_file())
        self.assertTrue((self.root / "dataset" / "review" / "106 M" / "occluded.jpg").is_file())
        self.assertTrue((self.root / "dataset" / "review" / "106 M" / "empty.png").is_file())

        # Structured debug visuals written for all 3 frames when save_structured_debug=True.
        for subfolder in ("marker_detection", "perspective", "quality"):
            for stem in ("accepted.jpg", "occluded.jpg", "empty.jpg"):
                path = self.root / "outputs" / "debug" / subfolder / "106 M" / stem
                self.assertTrue(path.is_file(), msg=f"Missing debug image: {path}")

        # Calibration JSON written with expected schema and summary.
        cal_path = self.root / "dataset" / "calibration" / "calibration.json"
        self.assertTrue(cal_path.is_file())
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        self.assertEqual(cal_data["total_images"], 3)
        self.assertEqual(cal_data["calibrated_count"], 2)  # accepted + empty detected grid
        self.assertEqual(cal_data["failed_count"], 1)  # occluded
        by_id = {item["image_id"]: item for item in cal_data["images"]}
        self.assertIn("sv_02_m0accepted", by_id)
        acc_cal = by_id["sv_02_m0accepted"]["calibration"]
        self.assertGreater(acc_cal["pixels_per_inch"], 50.0)
        self.assertGreater(acc_cal["microns_per_pixel"], 0.0)

        # Preprocessing manifest written with Module 0 ID reuse & honest None metadata.
        manifest_path = self.root / "dataset" / "manifests" / "preprocessing_manifest.csv"
        self.assertTrue(manifest_path.is_file())
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, PREPROCESSING_MANIFEST_FIELDS)
            rows = list(reader)
        self.assertEqual(len(rows), 3)
        by_name = {row["filename"]: row for row in rows}
        self.assertEqual(by_name["accepted.jpg"]["image_id"], "sv_02_m0accepted")
        self.assertEqual(by_name["accepted.jpg"]["category_id"], "2")
        self.assertEqual(by_name["accepted.jpg"]["camera_height"], "")
        self.assertEqual(by_name["accepted.jpg"]["capture_session_id"], "")
        self.assertEqual(by_name["accepted.jpg"]["status"], "processed")
        self.assertEqual(by_name["occluded.jpg"]["status"], "review")
        self.assertIn("no_sand_detected", by_name["empty.png"]["reasons"])

    def test_dry_run_with_yaml_writes_no_module1_outputs(self) -> None:
        summary = process_batch(self.settings, dry_run=True, save_debug_all=True)
        self.assertEqual(summary.total, 3)
        self.assertFalse((self.root / "outputs").exists())
        self.assertFalse((self.root / "dataset" / "processed").exists())
        self.assertFalse((self.root / "dataset" / "review").exists())
        self.assertFalse((self.root / "dataset" / "calibration").exists())
        self.assertFalse((self.root / "dataset" / "manifests" / "preprocessing_manifest.csv").exists())

    def test_cli_module_stages_and_parser(self) -> None:
        parser = build_parser()
        parsed = parser.parse_args(["--module", "calibration", "--limit", "1", "--dry-run"])
        self.assertEqual(parsed.module, "calibration")
        self.assertEqual(parsed.limit, 1)
        self.assertTrue(parsed.dry_run)

        for stage_name in ("acquisition", "geometry", "calibration", "quality", "all"):
            rc = main(
                [
                    "--config",
                    str(self.cfg_path),
                    "--module",
                    stage_name,
                    "--limit",
                    "2",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

        # Verify stage runner non-dry-run calibration writes calibration.json cleanly.
        res = run_stage(self.settings, "calibration", limit=1)
        self.assertEqual(res["module"], "calibration")
        self.assertEqual(res["total"], 1)
        self.assertTrue((self.root / "dataset" / "calibration" / "calibration.json").is_file())


if __name__ == "__main__":
    unittest.main()
