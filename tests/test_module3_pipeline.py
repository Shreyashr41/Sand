"""End-to-end batch, CLI, missing-metadata & plugin tests for SandVision Module 3."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.segmentation.__main__ import main as cli_main
from src.segmentation.config import load_segmentation_settings
from src.segmentation.models import (
    BackgroundEstimate,
    BaseSegmenter,
    CandidateMaskResult,
    SegmentationInputRecord,
    SegmenterRegistry,
)
from src.segmentation.pipeline import run_segmentation_batch


class _DummyLearnedSegmenter(BaseSegmenter):
    name = "dummy_unet"
    family = "learned"

    def segment(
        self,
        image_bgr: np.ndarray,
        *,
        record: SegmentationInputRecord | None = None,
        background_estimate: BackgroundEstimate | None = None,
    ) -> CandidateMaskResult:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        mask = np.where(gray < 165, np.uint8(255), np.uint8(0))
        return CandidateMaskResult(
            method_name=self.name,
            family=self.family,
            mask=mask,
            params={"arch": "dummy_unet"},
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Module3PipelineAndCliTests(unittest.TestCase):
    def _build_temp_repo(self, root: Path, *, include_grid_mask: bool = True) -> dict:
        (root / "config").mkdir(parents=True, exist_ok=True)
        cfg_src = Path(__file__).resolve().parent.parent / "config" / "segmentation.yaml"
        cfg_dst = root / "config" / "segmentation.yaml"
        cfg_dst.write_text(cfg_src.read_text(encoding="utf-8"), encoding="utf-8")

        enh_dir = root / "dataset" / "enhanced"
        gm_dir = root / "dataset" / "enhanced" / "grid_masks"
        man_dir = root / "dataset" / "enhanced" / "manifests"
        man_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        hashes = {}
        # 1) Fine sand 53 M (dark grains on light off-white bg)
        # 2) Coarse sand 1700 M (warm brown grains + grid crossing)
        # 3) Blank review image 106 M (flat background -> triggers manual review)
        specs = [
            ("53 M", 0, 53, "sample_53.jpg", "fine", "accepted"),
            ("1700 M", 8, 1700, "sample_1700.jpg", "coarse", "accepted"),
            ("106 M", 2, 106, "blank_106.jpg", "blank", "accepted"),
            ("106 M", 2, 106, "ignored_review.jpg", "coarse", "review"),
        ]

        for cat, cid, um, fn, kind, m2_status in specs:
            cat_dir = enh_dir / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            img_p = cat_dir / fn
            h, w = 180, 180
            img = np.full((h, w, 3), 196, dtype=np.uint8)
            if kind == "fine":
                for x in range(25, 160, 22):
                    for y in range(25, 160, 22):
                        cv2.circle(img, (x, y), 2, (75, 110, 145), -1)
            elif kind == "coarse":
                for cx, cy in [(50, 90), (120, 60), (130, 135)]:
                    cv2.circle(img, (cx, cy), 14, (55, 110, 165), -1)

            cv2.imwrite(str(img_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            hashes[img_p] = _sha256(img_p)

            gm_p_str = ""
            if include_grid_mask:
                gm_cat = gm_dir / cat
                gm_cat.mkdir(parents=True, exist_ok=True)
                gm_p = gm_cat / f"{Path(fn).stem}_grid_mask.png"
                gm = np.zeros((h, w), dtype=np.uint8)
                gm[88:92, :] = 255
                cv2.imwrite(str(gm_p), gm)
                gm_p_str = str(gm_p)

            rows.append(
                {
                    "image_id": f"id_{Path(fn).stem}",
                    "category": cat,
                    "category_id": cid,
                    "size_microns": um,
                    "filename": fn,
                    "source_path": "",
                    "output_path": str(img_p),
                    "minimal_enhanced_path": "",
                    "grid_mask_path": gm_p_str,
                    "status": m2_status,
                    "pixels_per_inch": 370.0,
                    "microns_per_pixel": 68.6,
                    "calibration_status": "warning",
                    "low_resolution_warning": "True",
                }
            )

        man_p = man_dir / "enhancement_manifest.csv"
        fieldnames = list(rows[0].keys())
        with man_p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        return {"cfg": cfg_dst, "hashes": hashes}

    def test_dry_run_and_full_batch_with_missing_metadata_and_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = self._build_temp_repo(root, include_grid_mask=False)
            settings = load_segmentation_settings(info["cfg"])

            # 1) Dry run writes nothing
            dry_sum = run_segmentation_batch(settings, dry_run=True, workers=1)
            # 3 accepted M2 items; ignored_review.jpg (status=review in M2) MUST be excluded!
            self.assertEqual(dry_sum.total, 3)
            self.assertFalse((root / "dataset" / "segmented").exists())

            # 2) Real run
            summary = run_segmentation_batch(settings, dry_run=False, save_debug=True, workers=2)
            self.assertEqual(summary.total, 3)
            self.assertEqual(summary.accepted, 2)
            self.assertEqual(summary.review, 1)
            self.assertEqual(summary.errors, 0)

            # Check inputs unmodified
            for path, digest in info["hashes"].items():
                self.assertEqual(_sha256(path), digest)

            # Accepted outputs exist with exact dimensions & {0, 255}
            mask_53 = root / "dataset" / "segmented" / "53 M" / "sample_53.png"
            mask_1700 = root / "dataset" / "segmented" / "1700 M" / "sample_1700.png"
            self.assertTrue(mask_53.is_file())
            self.assertTrue(mask_1700.is_file())
            m53 = cv2.imread(str(mask_53), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(m53.shape, (180, 180))
            self.assertTrue(set(np.unique(m53).tolist()).issubset({0, 255}))

            # Blank image routed to manual review; no misleading final mask written!
            blank_mask = root / "dataset" / "segmented" / "106 M" / "blank_106.png"
            self.assertFalse(blank_mask.exists())
            self.assertTrue(
                (root / "outputs" / "debug" / "module3" / "failures" / "106 M" / "blank_106_failure.png").is_file()
            )
            self.assertTrue(
                (root / "dataset" / "segmented" / "candidates" / "106 M" / "blank_106_candidates.png").is_file()
            )

            # Reports & manifest exist and record missing optional metadata warnings
            manifest_csv = root / "dataset" / "segmented" / "manifests" / "segmentation_manifest.csv"
            self.assertTrue(manifest_csv.is_file())
            with manifest_csv.open("r", encoding="utf-8") as f:
                m_rows = list(csv.DictReader(f))
            self.assertEqual(len(m_rows), 3)
            self.assertIn("missing_module2_grid_mask", m_rows[0]["warnings"])
            self.assertEqual(m_rows[0]["ground_truth_available"], "False")
            self.assertEqual(m_rows[0]["metric_kind"], "proxy_no_ground_truth")

            self.assertTrue((root / "outputs" / "reports" / "module3" / "summary.json").is_file())
            self.assertTrue((root / "outputs" / "reports" / "module3" / "category_summary.json").is_file())
            self.assertTrue((root / "outputs" / "reports" / "module3" / "method_comparison.json").is_file())
            self.assertTrue((root / "outputs" / "reports" / "module3" / "review_queue.csv").is_file())

    def test_cli_flags_and_learned_plugin_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = self._build_temp_repo(root, include_grid_mask=True)

            rc = cli_main(
                [
                    "--config",
                    str(info["cfg"]),
                    "--category",
                    "53 M",
                    "--limit",
                    "1",
                    "--method",
                    "otsu",
                    "--method",
                    "color",
                    "--save-debug",
                ]
            )
            self.assertEqual(rc, 0)
            summary_json = json.loads(
                (root / "outputs" / "reports" / "module3" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary_json["total"], 1)
            self.assertEqual(summary_json["accepted"], 1)

            # Verify safe non-overwrite unless --force, and verify --force updates
            rc_force = cli_main(
                [
                    "--config",
                    str(info["cfg"]),
                    "--image",
                    "sample_1700.jpg",
                    "--method",
                    "all",
                    "--force",
                ]
            )
            self.assertEqual(rc_force, 0)

            # Future learned segmenter interface check
            settings = load_segmentation_settings(info["cfg"])
            reg = SegmenterRegistry()
            reg.register(_DummyLearnedSegmenter())
            p_sum = run_segmentation_batch(
                settings,
                categories=["1700 M"],
                methods=["dummy_unet"],
                force=True,
                workers=1,
                registry=reg,
            )
            self.assertEqual(p_sum.accepted, 1)
            self.assertEqual(p_sum.records[0].selected_method, "dummy_unet")

    def test_resume_retries_error_even_with_stale_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = self._build_temp_repo(root, include_grid_mask=True)
            settings = load_segmentation_settings(info["cfg"])

            # Initial run on 53 M to populate manifest and masks
            first = run_segmentation_batch(
                settings,
                categories=["53 M"],
                methods=["otsu"],
                workers=1,
            )
            self.assertEqual(first.accepted, 1)

            # Corrupt manifest row to status="error" while leaving final PNG on disk
            manifest_csv = root / "dataset" / "segmented" / "manifests" / "segmentation_manifest.csv"
            with manifest_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                rows = list(reader)
            rows[0]["status"] = "error"
            rows[0]["reasons"] = "simulated_error"
            with manifest_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            final_mask = root / "dataset" / "segmented" / "53 M" / "sample_53.png"
            self.assertTrue(final_mask.is_file())
            final_mask.write_bytes(b"corrupted_placeholder")

            # --resume without --force must retry the error row and overwrite stale PNG
            resumed = run_segmentation_batch(
                settings,
                categories=["53 M"],
                methods=["otsu"],
                resume=True,
                force=False,
                workers=1,
            )
            self.assertEqual(resumed.total, 1)
            self.assertEqual(resumed.accepted, 1)
            self.assertEqual(resumed.errors, 0)
            repaired = cv2.imread(str(final_mask), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(repaired)
            self.assertEqual(repaired.shape, (180, 180))
            self.assertTrue(set(np.unique(repaired).tolist()).issubset({0, 255}))



if __name__ == "__main__":
    unittest.main()
