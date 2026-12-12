"""Integration tests for SandVision Module 2 pipeline and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.enhancement.__main__ import main as enhancement_cli_main
from src.enhancement.config import EnhancementSettings
from src.enhancement.pipeline import run_enhancement_batch
from tests.test_module2_grid_detection import _make_synthetic_grid_image


def _setup_synthetic_workspace(tmp_path: Path) -> EnhancementSettings:
    processed_dir = tmp_path / "dataset" / "processed"
    cal_dir = tmp_path / "dataset" / "calibration"
    manifest_dir = tmp_path / "dataset" / "manifests"
    cal_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    cal_images = []
    m1_rows = []
    for cat_id, cat, um, fn in [
        (0, "53 M", 53, "IMG_53_001.jpg"),
        (8, "1700 M", 1700, "IMG_1700_001.jpg"),
    ]:
        cat_dir = processed_dir / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        img, _, _ = _make_synthetic_grid_image(height=420, width=320)
        cv2.imwrite(str(cat_dir / fn), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        image_id = f"img_{cat_id}_001"
        cal_images.append(
            {
                "image_id": image_id,
                "calibration": {
                    "calibration_status": "calibrated",
                    "pixels_per_inch": 369.0,
                    "microns_per_pixel": 68.83,
                    "low_resolution_warning": cat == "53 M",
                    "orientation": "portrait",
                },
                "detected_corners": {},
                "homography": {"matrix": None},
            }
        )
        m1_rows.append(
            {
                "image_id": image_id,
                "category": cat,
                "category_id": str(cat_id),
                "size_microns": str(um),
                "filename": fn,
                "status": "processed",
                "pixels_per_inch": "369.0",
                "microns_per_pixel": "68.83",
                "calibration_status": "calibrated",
                "low_resolution_warning": "true" if cat == "53 M" else "false",
            }
        )

    (cal_dir / "calibration.json").write_text(
        json.dumps({"images": cal_images}), encoding="utf-8"
    )
    with (manifest_dir / "preprocessing_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(m1_rows[0].keys()))
        writer.writeheader()
        writer.writerows(m1_rows)

    settings = EnhancementSettings(
        categories=["53 M", "1700 M"],
        base_dir=str(tmp_path),
    )
    settings.grid_detection.morph_kernel_length_px = 55
    settings.grid_detection.line_half_width_px = 3
    settings.grid_detection.max_line_half_width_px = 5
    settings.grid_detection.particle_blob_min_width_px = 13
    settings.batch.checkpoint_every = 1
    return settings


def test_pipeline_dry_run_writes_no_outputs(tmp_path: Path) -> None:
    settings = _setup_synthetic_workspace(tmp_path)
    summary = run_enhancement_batch(settings, stage="all", dry_run=True)
    assert summary.total == 2
    assert summary.errors == 0
    assert not (settings.enhanced_path / "53 M").exists()
    assert not (settings.reports_path / "summary.json").exists()


def test_pipeline_end_to_end_and_resume(tmp_path: Path) -> None:
    settings = _setup_synthetic_workspace(tmp_path)
    summary = run_enhancement_batch(settings, stage="all", dry_run=False)

    assert summary.total == 2
    assert summary.errors == 0
    assert summary.rejected == 0
    assert summary.accepted + summary.review == 2

    # Final outputs & dimension checks.
    for cat, fn in [("53 M", "IMG_53_001.jpg"), ("1700 M", "IMG_1700_001.jpg")]:
        out_path = settings.enhanced_path / cat / fn
        assert out_path.is_file()
        out_img = cv2.imread(str(out_path))
        assert out_img is not None
        assert out_img.shape == (420, 320, 3)

        stem = Path(fn).stem
        assert (settings.grid_masks_path / cat / f"{stem}_grid_mask.png").is_file()
        assert (settings.intermediate_path / "minimal_enhanced" / cat / f"{stem}.jpg").is_file()
        assert (settings.comparison_path / cat / f"{stem}_comparison.png").is_file()
        assert (settings.debug_path / "comparisons" / f"category_{cat.replace(' ', '_')}_comparison.png").is_file()

    # Manifests and reports.
    assert (settings.manifests_path / "enhancement_manifest.csv").is_file()
    assert (settings.reports_path / "summary.json").is_file()
    assert (settings.reports_path / "quality_report.csv").is_file()
    assert (settings.reports_path / "grid_detection_report.csv").is_file()
    assert (settings.reports_path / "category_summary.json").is_file()

    cat_summary = json.loads((settings.reports_path / "category_summary.json").read_text(encoding="utf-8"))
    assert "53 M" in cat_summary["categories"]
    assert cat_summary["categories"]["53 M"]["mean_microns_per_pixel"] == 68.83

    # Resume skips existing cleanly and preserves all CSV reports.
    resumed = run_enhancement_batch(settings, stage="all", dry_run=False, resume=True)
    assert resumed.total == 2
    assert resumed.errors == 0
    with (settings.reports_path / "quality_report.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    with (settings.reports_path / "grid_detection_report.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2


def test_cli_dry_run_category_filter(tmp_path: Path) -> None:
    settings = _setup_synthetic_workspace(tmp_path)
    cfg_path = tmp_path / "enhancement_test.yaml"
    cfg_path.write_text(
        f"""
paths:
  processed_dir: "{(tmp_path / 'dataset' / 'processed').as_posix()}"
  calibration_json: "{(tmp_path / 'dataset' / 'calibration' / 'calibration.json').as_posix()}"
  preprocessing_manifest: "{(tmp_path / 'dataset' / 'manifests' / 'preprocessing_manifest.csv').as_posix()}"
  enhanced_dir: "{(tmp_path / 'dataset' / 'enhanced').as_posix()}"
  grid_masks_dir: "{(tmp_path / 'dataset' / 'enhanced' / 'grid_masks').as_posix()}"
  intermediate_dir: "{(tmp_path / 'dataset' / 'enhanced' / 'intermediate').as_posix()}"
  comparison_dir: "{(tmp_path / 'dataset' / 'enhanced' / 'comparison').as_posix()}"
  manifests_dir: "{(tmp_path / 'dataset' / 'enhanced' / 'manifests').as_posix()}"
  reports_dir: "{(tmp_path / 'outputs' / 'reports' / 'module2').as_posix()}"
  debug_dir: "{(tmp_path / 'outputs' / 'debug' / 'module2').as_posix()}"
categories: ["53 M", "1700 M"]
grid_detection:
  morph_kernel_length_px: 55
  line_half_width_px: 3
  max_line_half_width_px: 5
  particle_blob_min_width_px: 13
""".strip(),
        encoding="utf-8",
    )
    rc = enhancement_cli_main(["--config", str(cfg_path), "--category", "53 M", "--dry-run"])
    assert rc == 0
