"""Batch output, routing and idempotency tests on a temporary workspace."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2

from src.batch_processor import process_batch
from src.config import Settings
from tests.synthetic_utils import box_for_area, make_sand_grid_image


class BatchProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.raw = self.root / "raw"
        self.category_dir = self.raw / "Test M"
        self.category_dir.mkdir(parents=True)

        box_w, box_h = box_for_area(1000, 1250, 0.5)

        accepted, _ = make_sand_grid_image(1000, 1250, box_w, box_h, seed=51)
        cv2.imwrite(str(self.category_dir / "accepted.jpg"), accepted)

        occluded, _ = make_sand_grid_image(
            1000,
            1250,
            box_w,
            box_h,
            corner_indices=(0, 1, 2),
            seed=52,
        )
        cv2.imwrite(str(self.category_dir / "occluded.jpg"), occluded)

        empty, _ = make_sand_grid_image(
            1000,
            1250,
            box_w,
            box_h,
            with_sand=False,
            seed=53,
        )
        cv2.imwrite(str(self.category_dir / "empty.png"), empty)

        self.settings = Settings(
            raw_images_dir=str(self.raw),
            processed_dir=str(self.root / "out" / "processed"),
            review_dir=str(self.root / "out" / "review"),
            reports_dir=str(self.root / "out" / "reports"),
            debug_dir=str(self.root / "out" / "debug"),
            categories=["Test M"],
            base_dir=str(self.root),
        )

    def tearDown(self) -> None:
        self._temp.cleanup()

    def _files(self, bucket: str) -> set[str]:
        root = self.root / "out" / bucket
        if not root.exists():
            return set()
        return {path.name for path in root.rglob("*") if path.is_file()}

    def test_routing_reports_and_idempotent_rerun(self) -> None:
        first = process_batch(self.settings)
        self.assertEqual(first.total, 3)
        self.assertEqual(first.processed, 1)
        self.assertEqual(first.review, 2)
        self.assertEqual(first.errors, 0)
        self.assertEqual(first.categories["Test M"]["total"], 3)

        self.assertEqual(self._files("processed"), {"accepted.jpg"})
        self.assertEqual(self._files("review"), {"occluded.jpg", "empty.png"})
        # Debug overlays exist for review frames, but not for a plain accept.
        self.assertEqual(self._files("debug"), {"occluded.jpg", "empty.jpg"})

        summary_path = self.root / "out" / "reports" / "summary.json"
        csv_path = self.root / "out" / "reports" / "results.csv"
        self.assertTrue(summary_path.is_file())
        self.assertTrue(csv_path.is_file())
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(report["processed"], 1)
        self.assertEqual(report["review"], 2)
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        by_name = {row["filename"]: row for row in rows}
        self.assertEqual(by_name["accepted.jpg"]["status"], "processed")
        self.assertEqual(by_name["occluded.jpg"]["status"], "review")
        self.assertIn("no_sand_detected", by_name["empty.png"]["reasons"])

        # A stale copy in the opposite bucket must disappear on the rerun.
        stale = self.root / "out" / "review" / "Test M" / "accepted.jpg"
        shutil.copy2(self.category_dir / "accepted.jpg", stale)
        self.assertTrue(stale.exists())

        second = process_batch(self.settings)
        self.assertEqual(second.total, 3)
        self.assertEqual(second.processed, 1)
        self.assertEqual(second.review, 2)
        self.assertFalse(stale.exists())
        self.assertEqual(self._files("processed"), {"accepted.jpg"})
        self.assertEqual(self._files("review"), {"occluded.jpg", "empty.png"})
        self.assertEqual(self._files("debug"), {"occluded.jpg", "empty.jpg"})

    def test_dry_run_writes_nothing(self) -> None:
        summary = process_batch(self.settings, dry_run=True)
        self.assertEqual(summary.total, 3)
        self.assertTrue(summary.dry_run)
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
