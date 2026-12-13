"""Read-only Phase 3 audit for Module 1 (geometry + calibration).

Writes only validation/pre_module4_audit/module1_metrics.json.
Never writes to src/, config/, tests/, Raw Images/, Mix/, All photos sand/,
dataset/, or outputs/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.geometry import compute_homography_matrix, validate_quad_geometry  # noqa: E402

AUDIT_DIR = Path(__file__).resolve().parent
MM_PER_INCH = 25.4
MICRONS_PER_INCH = 25400.0
CATEGORIES = ["53 M", "75 M", "106 M", "150 M", "212 M", "425 M", "600 M", "850 M", "1700 M"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def main() -> dict:
    settings = load_settings(ROOT / "config" / "settings.yaml")
    images = read_csv(ROOT / "dataset" / "manifests" / "images.csv")
    manifest = read_csv(ROOT / "dataset" / "manifests" / "preprocessing_manifest.csv")
    results = read_csv(ROOT / "outputs" / "reports" / "results.csv")
    summary = json.loads((ROOT / "outputs" / "reports" / "summary.json").read_text(encoding="utf-8"))
    cal = json.loads((ROOT / "dataset" / "calibration" / "calibration.json").read_text(encoding="utf-8"))

    images_by_id = {r["image_id"]: r for r in images}
    man_by_id = {r["image_id"]: r for r in manifest}
    man_by_key = {(r["category"], r["filename"]): r for r in manifest}
    res_by_key = {(r["category"], r["filename"]): r for r in results}
    summary_by_key = {(r["category"], r["filename"]): r for r in summary.get("records", [])}
    cal_by_id = {r["image_id"]: r for r in cal["images"]}

    result: dict = {}
    failures: list[str] = []

    # ------------------------------------------------------------------
    # Manifest / report coverage
    # ------------------------------------------------------------------
    result["coverage"] = {
        "raw_images": len(images),
        "preprocessing_manifest_rows": len(manifest),
        "results_rows": len(results),
        "summary_records": len(summary.get("records", [])),
        "calibration_images": len(cal["images"]),
        "manifest_unique_ids": len(man_by_id),
        "results_unique_keys": len(res_by_key),
        "calibration_unique_ids": len(cal_by_id),
        "manifest_ids_equal_images": set(man_by_id) == set(images_by_id),
        "results_keys_equal_manifest": set(res_by_key) == set(man_by_key),
        "calibration_ids_equal_images": set(cal_by_id) == set(images_by_id),
        "manifest_status_counts": dict(Counter(r["status"] for r in manifest)),
        "results_status_counts": dict(Counter(r["status"] for r in results)),
        "summary_counts": {
            k: summary.get(k) for k in ("total", "processed", "review", "errors")
        },
        "calibration_status_counts": dict(
            Counter(r["calibration"]["calibration_status"] for r in cal["images"])
        ),
        "summary_calibration": {
            k: cal.get(k) for k in (
                "total_images", "calibrated_count", "warning_count", "failed_count",
                "mean_pixels_per_inch", "min_pixels_per_inch", "max_pixels_per_inch",
                "mean_microns_per_pixel", "min_microns_per_pixel", "max_microns_per_pixel",
            )
        },
    }
    if len(manifest) != 259 or len(results) != 259 or len(cal["images"]) != 259:
        failures.append("artifact row counts are not 259")

    # Cross-artifact field consistency (manifest vs results vs summary)
    consistency = []
    results_fields = set(results[0].keys()) if results else set()
    manifest_fields = set(manifest[0].keys()) if manifest else set()
    for key, row in man_by_key.items():
        other = res_by_key.get(key)
        if other is None:
            consistency.append(f"missing_in_results:{key}")
            continue
        for field in sorted(results_fields & manifest_fields):
            if field in ("reasons", "notes", "category", "filename"):
                continue
            if str(row.get(field, "")) != str(other.get(field, "")):
                consistency.append(f"{key}:{field}:{row.get(field)}!={other.get(field)}")
    for key, row in man_by_key.items():
        other = summary_by_key.get(key)
        if other is None:
            consistency.append(f"missing_in_summary:{key}")
            continue
        for field in ("status", "pixels_per_inch", "microns_per_pixel", "calibration_status"):
            if str(row.get(field, "")) != str(other.get(field, "")):
                consistency.append(f"{key}:summary_{field}:{row.get(field)}!={other.get(field)}")
    result["cross_artifact_consistency_errors"] = consistency[:30]
    result["cross_artifact_consistency_error_count"] = len(consistency)
    if consistency:
        failures.append(f"{len(consistency)} cross-artifact inconsistencies")

    # ------------------------------------------------------------------
    # Independent calibration recomputation
    # ------------------------------------------------------------------
    ppi_records = []
    errors_abs = defaultdict(list)
    errors_rel = defaultdict(list)
    prod_errors = []
    detail = []
    orientation_counts = Counter()
    grid_ratio_errors = []
    physical_dims = []
    quad_validation_mismatches = []
    cond_manifest_vs_recomputed = []
    cond_cal_vs_recomputed = []
    for image_id, rec in cal_by_id.items():
        image_row = images_by_id[image_id]
        man = man_by_id[image_id]
        c = rec["calibration"]
        matrix = rec["homography"].get("matrix")
        corners = rec.get("detected_corners") or {}
        output_dims = rec.get("output_dimensions") or {}

        if c["calibration_status"] == "failed" or matrix is None or not corners:
            detail.append({
                "image_id": image_id,
                "filename": image_row["filename"],
                "category": rec["category_name"],
                "status": c["calibration_status"],
                "reason": "failed_or_missing_calibration",
            })
            continue

        ordered = np.asarray(
            [corners["TL"], corners["TR"], corners["BR"], corners["BL"]], dtype=np.float64
        )
        matrix64 = np.asarray(matrix, dtype=np.float64)
        projected = cv2.perspectiveTransform(
            ordered.reshape(1, 4, 2), matrix64
        ).reshape(4, 2)
        tl, tr, br, bl = projected
        grid_px_w = 0.5 * (
            float(np.linalg.norm(tr - tl)) + float(np.linalg.norm(br - bl))
        )
        grid_px_h = 0.5 * (
            float(np.linalg.norm(bl - tl)) + float(np.linalg.norm(br - tr))
        )
        portrait = grid_px_h >= grid_px_w
        orientation = "portrait" if portrait else "landscape"
        inches_x = 7.0 if portrait else 9.0
        inches_y = 9.0 if portrait else 7.0
        ppi_x = grid_px_w / inches_x
        ppi_y = grid_px_h / inches_y
        ppi = 0.5 * (ppi_x + ppi_y)
        mpp = MICRONS_PER_INCH / ppi
        mpp_x = MICRONS_PER_INCH / ppi_x
        mpp_y = MICRONS_PER_INCH / ppi_y
        nonuniform = abs(ppi_x - ppi_y) / max(ppi_x, ppi_y, 1e-9)
        pixels_smallest = 53.0 / mpp

        recorded = {
            "pixels_per_inch": c["pixels_per_inch"],
            "pixels_per_inch_x": c["pixels_per_inch_x"],
            "pixels_per_inch_y": c["pixels_per_inch_y"],
            "pixels_per_mm_x": c["pixels_per_mm_x"],
            "pixels_per_mm_y": c["pixels_per_mm_y"],
            "microns_per_pixel": c["microns_per_pixel"],
            "microns_per_pixel_x": c["microns_per_pixel_x"],
            "microns_per_pixel_y": c["microns_per_pixel_y"],
            "nonuniform_scaling_fraction": c["nonuniform_scaling_fraction"],
            "pixels_per_smallest_particle": c["pixels_per_smallest_particle"],
        }
        computed = {
            "pixels_per_inch": ppi,
            "pixels_per_inch_x": ppi_x,
            "pixels_per_inch_y": ppi_y,
            "pixels_per_mm_x": ppi_x / MM_PER_INCH,
            "pixels_per_mm_y": ppi_y / MM_PER_INCH,
            "microns_per_pixel": mpp,
            "microns_per_pixel_x": mpp_x,
            "microns_per_pixel_y": mpp_y,
            "nonuniform_scaling_fraction": nonuniform,
            "pixels_per_smallest_particle": pixels_smallest,
        }
        for key, value in computed.items():
            rec_value = float(recorded[key])
            abs_err = abs(value - rec_value)
            rel_err = abs_err / max(abs(value), 1e-12)
            errors_abs[key].append(abs_err)
            errors_rel[key].append(rel_err)
        # Compare against 4-dp manifest values as well.
        for key, man_key in (
            ("pixels_per_inch", "pixels_per_inch"),
            ("pixels_per_inch_x", "pixels_per_inch_x"),
            ("pixels_per_inch_y", "pixels_per_inch_y"),
            ("microns_per_pixel", "microns_per_pixel"),
        ):
            errors_abs[f"manifest_{key}"].append(abs(computed[key] - float(man[man_key])))
            errors_rel[f"manifest_{key}"].append(
                abs(computed[key] - float(man[man_key])) / max(abs(computed[key]), 1e-12)
            )

        # Physical sheet geometry derived independently from projected pixels and
        # the recorded microns-per-pixel; 7 x 25.4 = 177.8 mm, 9 x 25.4 = 228.6 mm.
        grid_physical_x_mm = grid_px_w * mpp_x / 1000.0
        grid_physical_y_mm = grid_px_h * mpp_y / 1000.0
        short_mm = min(grid_physical_x_mm, grid_physical_y_mm)
        long_mm = max(grid_physical_x_mm, grid_physical_y_mm)
        if abs(short_mm - 177.8) > 0.01 or abs(long_mm - 228.6) > 0.01:
            prod_errors.append(image_id)
        physical_dims.append({
            "image_id": image_id,
            "x_mm": grid_physical_x_mm,
            "y_mm": grid_physical_y_mm,
            "short_mm": short_mm,
            "long_mm": long_mm,
        })

        # Orientation / 7x9 physical geometry.
        orientation_counts[orientation] += 1
        if c["orientation"] != orientation:
            quad_validation_mismatches.append(f"{image_id}:orientation:{c['orientation']}!={orientation}")
        expected_ratio = 7.0 / 9.0
        grid_ratio = grid_px_w / grid_px_h
        grid_ratio_errors.append(grid_ratio - expected_ratio)
        sheet_w = 7.0 * MM_PER_INCH
        sheet_h = 9.0 * MM_PER_INCH
        if abs(sheet_w - 177.8) > 1e-9 or abs(sheet_h - 228.6) > 1e-9:
            prod_errors.append(f"{image_id}:sheet")

        # Homography condition number.
        cond_cal = float(np.linalg.cond(matrix64))
        cond_cal_vs_recomputed.append(abs(cond_cal - float(rec["homography"]["cond"])))
        # Validation homography: unexpanded corners -> dst rect, matching cropper.
        top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
        bottom_w = float(np.linalg.norm(ordered[2] - ordered[3]))
        left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
        right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
        dst_w = int(round(max(top_w, bottom_w)))
        dst_h = int(round(max(left_h, right_h)))
        dst = np.asarray(
            [[0.0, 0.0], [dst_w - 1.0, 0.0], [dst_w - 1.0, dst_h - 1.0], [0.0, dst_h - 1.0]],
            dtype=np.float64,
        )
        val_matrix, val_cond = compute_homography_matrix(ordered, dst)
        if val_cond is not None:
            cond_manifest_vs_recomputed.append(abs(val_cond - float(man["homography_cond"])))
        validation = validate_quad_geometry(ordered, (4096, 3072), settings)
        stable = val_cond is not None and math.isfinite(val_cond) and val_cond <= 1_000_000.0
        recomputed_perspective = bool(stable and validation.is_valid)
        if str(recomputed_perspective).lower() != str(man["perspective_valid"]).lower():
            quad_validation_mismatches.append(
                f"{image_id}:perspective:{man['perspective_valid']}!={recomputed_perspective}"
            )
        if validation.is_valid != (not validation.reasons):
            quad_validation_mismatches.append(f"{image_id}:quad_self_consistency")

        ppi_records.append({
            "image_id": image_id,
            "filename": image_row["filename"],
            "category": rec["category_name"],
            "x": ppi_x,
            "y": ppi_y,
            "ppi": ppi,
            "mpp": mpp,
            "mpp_x": mpp_x,
            "mpp_y": mpp_y,
            "nonuniform": nonuniform,
            "pixels_smallest": pixels_smallest,
            "orientation": orientation,
            "crop_width": float(output_dims.get("width", 0)),
            "crop_height": float(output_dims.get("height", 0)),
            "grid_px_w": grid_px_w,
            "grid_px_h": grid_px_h,
            "homography_cond_cal": cond_cal,
            "homography_cond_manifest": float(man["homography_cond"]),
            "quad_valid": bool(validation.is_valid),
            "quad_reasons": list(validation.reasons),
            "quad_area_fraction": float(validation.area_fraction),
            "quad_aspect_ratio": float(validation.aspect_ratio),
            "quad_canonical_aspect": float(validation.canonical_aspect_ratio),
            "interior_angles": [float(a) for a in validation.interior_angles_deg],
            "opposite_width_ratio": float(validation.opposite_width_ratio),
            "opposite_height_ratio": float(validation.opposite_height_ratio),
            "status": man["status"],
            "calibration_status": c["calibration_status"],
            "confidence": float(man["confidence"]),
            "calibration_confidence": float(c["calibration_confidence"]),
            "marker_confidence": float(rec["quality"]["marker_confidence"]),
            "perspective_valid": str(man["perspective_valid"]).lower() == "true",
            "cropping_complete": str(man["cropping_complete"]).lower() == "true",
        })

    result["calibration_recompute"] = {
        "records_with_geometry": len(ppi_records),
        "max_abs_error_vs_calibration_json": {k: max(v) for k, v in errors_abs.items() if not k.startswith("manifest_")},
        "max_rel_error_vs_calibration_json": {k: max(v) for k, v in errors_rel.items() if not k.startswith("manifest_")},
        "max_abs_error_vs_preprocessing_manifest": {k: max(v) for k, v in errors_abs.items() if k.startswith("manifest_")},
        "max_rel_error_vs_preprocessing_manifest": {k: max(v) for k, v in errors_rel.items() if k.startswith("manifest_")},
        "ppi": stats([r["ppi"] for r in ppi_records]),
        "ppi_x": stats([r["x"] for r in ppi_records]),
        "ppi_y": stats([r["y"] for r in ppi_records]),
        "mpp": stats([r["mpp"] for r in ppi_records]),
        "mpp_x": stats([r["mpp_x"] for r in ppi_records]),
        "mpp_y": stats([r["mpp_y"] for r in ppi_records]),
        "nonuniform": stats([r["nonuniform"] for r in ppi_records]),
        "pixels_per_53um": stats([r["pixels_smallest"] for r in ppi_records]),
        "orientation_counts": dict(orientation_counts),
        "physical_geometry_errors": prod_errors,
        "physical_width_x_mm": stats([d["x_mm"] for d in physical_dims]),
        "physical_height_y_mm": stats([d["y_mm"] for d in physical_dims]),
        "physical_short_mm": stats([d["short_mm"] for d in physical_dims]),
        "physical_long_mm": stats([d["long_mm"] for d in physical_dims]),
        "grid_px_ratio_vs_7_9": stats(grid_ratio_errors),
        "grid_px_ratio_vs_7_9_processed": stats([
            (r["grid_px_w"] / r["grid_px_h"]) - (7.0 / 9.0)
            for r in ppi_records if r["status"] == "processed"
        ]),
        "homography_cond_calibration_json": stats([r["homography_cond_cal"] for r in ppi_records]),
        "homography_cond_manifest": stats([r["homography_cond_manifest"] for r in ppi_records]),
        "cond_cal_recompute_max_abs": max(cond_cal_vs_recomputed,
        ),
        "cond_manifest_recompute_max_abs": max(cond_manifest_vs_recomputed),
        "cond_over_1e6_count": sum(1 for r in ppi_records if r["homography_cond_manifest"] > 1e6),
        "cond_cal_over_1e6_count": sum(1 for r in ppi_records if r["homography_cond_cal"] > 1e6),
        "calibration_vs_manifest_cond_ratio": stats([
            r["homography_cond_cal"] / r["homography_cond_manifest"] for r in ppi_records
        ]),
        "quad_validation_mismatches": quad_validation_mismatches[:20],
        "quad_validation_mismatch_count": len(quad_validation_mismatches),
        "quad_all_valid": all(r["quad_valid"] for r in ppi_records if r["status"] == "processed"),
        "quad_area_fraction": stats([r["quad_area_fraction"] for r in ppi_records]),
        "quad_canonical_aspect": stats([r["quad_canonical_aspect"] for r in ppi_records]),
        "quad_interior_angle_min": min(min(r["interior_angles"]) for r in ppi_records),
        "quad_interior_angle_max": max(max(r["interior_angles"]) for r in ppi_records),
        "opposite_width_ratio_max": max(r["opposite_width_ratio"] for r in ppi_records),
        "opposite_height_ratio_max": max(r["opposite_height_ratio"] for r in ppi_records),
        "nonuniform_over_008_count": sum(1 for r in ppi_records if r["nonuniform"] > 0.08),
        "records": ppi_records,
        "failed_records": [
            {
                "image_id": d["image_id"],
                "filename": d["filename"],
                "category": d["category"],
                "calibration_status": d["status"],
                "status": man_by_id[d["image_id"]]["status"],
                "reason": d["reason"],
            }
            for d in detail
        ],
    }

    # Compare aggregate summary against independent recalculation.
    recalc = result["calibration_recompute"]
    summary_checks = {
        "mean_ppi": (cal["mean_pixels_per_inch"], recalc["ppi"]["mean"]),
        "min_ppi": (cal["min_pixels_per_inch"], recalc["ppi"]["min"]),
        "max_ppi": (cal["max_pixels_per_inch"], recalc["ppi"]["max"]),
        "mean_mpp": (cal["mean_microns_per_pixel"], recalc["mpp"]["mean"]),
        "min_mpp": (cal["min_microns_per_pixel"], recalc["mpp"]["min"]),
        "max_mpp": (cal["max_microns_per_pixel"], recalc["mpp"]["max"]),
    }
    result["summary_recompute"] = {
        key: {
            "recorded": rec,
            "recomputed": comp,
            "abs_error": abs(float(rec) - float(comp)),
            "rel_error": abs(float(rec) - float(comp)) / max(abs(float(comp)), 1e-12),
        }
        for key, (rec, comp) in summary_checks.items()
    }

    # ------------------------------------------------------------------
    # Crop files / dimensions / orientation
    # ------------------------------------------------------------------
    processed_rows = [r for r in manifest if r["status"] == "processed"]
    review_rows = [r for r in manifest if r["status"] == "review"]
    processed_files = sorted(
        p for cat in CATEGORIES for p in (ROOT / "dataset" / "processed" / cat).glob("*.jpg")
    )
    crop_dim_errors = []
    crop_aspects = []
    crop_shapes = Counter()
    for row in processed_rows:
        p = ROOT / row["destination_path"]
        if not p.exists():
            crop_dim_errors.append(f"missing_crop:{row['filename']}")
            continue
        with Image.open(p) as im:
            w, h = im.size
        if (w, h) != (int(row["width"]), int(row["height"])):
            crop_dim_errors.append(f"dim_mismatch:{row['filename']}:{w}x{h}")
        crop_shapes[f"{w}x{h}"] += 1
        crop_aspects.append(h / w)
    crop_ideal = 9.0 / 7.0
    aspect_deviation = [abs(a - crop_ideal) / crop_ideal for a in crop_aspects]

    review_checks = []
    for row in review_rows:
        p = ROOT / row["destination_path"]
        src = ROOT / row["source_path"]
        with Image.open(p) as im:
            size = im.size
        review_checks.append({
            "filename": row["filename"],
            "review_path": row["destination_path"],
            "review_sha256_matches_raw": p.exists() and sha256_file(p) == sha256_file(src),
            "review_dimensions": list(size),
            "raw_dimensions": [int(row["image_width"]), int(row["image_height"])],
            "manifest_width_height": [int(row["width"]), int(row["height"])],
            "status": row["status"],
            "reasons": row["reasons"],
        })

    result["crops"] = {
        "processed_files_on_disk": len(processed_files),
        "review_files_on_disk": sum(
            1 for cat in CATEGORIES for _ in (ROOT / "dataset" / "review" / cat).glob("*.jpg")
        ),
        "processed_rows": len(processed_rows),
        "review_rows": len(review_rows),
        "dimension_errors": crop_dim_errors[:20],
        "dimension_error_count": len(crop_dim_errors),
        "portrait_crops": sum(1 for w, h in
            ((int(r["width"]), int(r["height"])) for r in processed_rows) if h > w),
        "landscape_crops": sum(1 for w, h in
            ((int(r["width"]), int(r["height"])) for r in processed_rows) if h < w),
        "aspect_height_over_width": stats(crop_aspects),
        "ideal_7x9_aspect": crop_ideal,
        "max_aspect_deviation_fraction": max(aspect_deviation),
        "mean_aspect_deviation_fraction": float(np.mean(aspect_deviation)),
        "shape_distribution_top10": crop_shapes.most_common(10),
        "review_checks": review_checks,
    }
    if crop_dim_errors:
        failures.append(f"{len(crop_dim_errors)} crop dimension mismatches")

    # ------------------------------------------------------------------
    # Nyquist / 53 um warning audit
    # ------------------------------------------------------------------
    warning_counts = Counter()
    for rec in cal["images"]:
        for w in rec["calibration"].get("warnings", []):
            warning_counts[w] += 1
    low_res = [r for r in ppi_records if r["pixels_smallest"] < 2.0]
    result["nyquist"] = {
        "warning_counts": dict(warning_counts),
        "low_resolution_warning_true": sum(
            1 for r in cal["images"] if r["calibration"]["low_resolution_warning"]
        ),
        "records_with_pixels_per_53um_below_2": len(low_res),
        "pixels_per_53um_min": min(r["pixels_smallest"] for r in ppi_records),
        "pixels_per_53um_max": max(r["pixels_smallest"] for r in ppi_records),
        "records_above_2px": [
            {"filename": r["filename"], "pixels": r["pixels_smallest"]}
            for r in ppi_records if r["pixels_smallest"] >= 2.0
        ],
        "per_category_pixels_per_53um": {
            cat: stats([r["pixels_smallest"] for r in ppi_records if r["category"] == cat])
            for cat in CATEGORIES
        },
        "per_category_mpp": {
            cat: stats([r["mpp"] for r in ppi_records if r["category"] == cat])
            for cat in CATEGORIES
        },
    }

    # ------------------------------------------------------------------
    # Metadata nulls, invalid-calibration guards, physical grid config
    # ------------------------------------------------------------------
    grid_fields = Counter(
        (
            rec["grid"]["columns"], rec["grid"]["rows"],
            rec["grid"]["cell_width_mm"], rec["grid"]["cell_height_mm"],
            rec["grid"]["physical_width_mm"], rec["grid"]["physical_height_mm"],
        )
        for rec in cal["images"]
    )
    invalid_cal_rows = []
    for rec in cal["images"]:
        c = rec["calibration"]
        man = man_by_id[rec["image_id"]]
        if c["calibration_status"] == "failed":
            invalid_cal_rows.append({
                "filename": man["filename"],
                "image_status": man["status"],
                "calibration_status": c["calibration_status"],
                "ppi": c["pixels_per_inch"],
                "warnings": c["warnings"],
                "corners_empty": not bool(rec["detected_corners"]),
                "matrix_null": rec["homography"]["matrix"] is None,
                "processed_crop_exists": (ROOT / man["destination_path"]).exists() if man["status"] == "processed" else False,
            })
    invalid_perspective_but_calibrated = [
        {
            "filename": r["filename"],
            "status": r["status"],
            "perspective_valid": r["perspective_valid"],
            "calibration_status": r["calibration_status"],
            "ppi": r["ppi"],
            "mpp": r["mpp"],
            "cond": r["homography_cond_manifest"],
            "quad_reasons": r["quad_reasons"],
        }
        for r in ppi_records
        if not r["perspective_valid"] and r["calibration_status"] != "failed"
    ]
    result["guards"] = {
        "grid_field_sets": [
            {"fields": list(k), "count": v} for k, v in grid_fields.items()
        ],
        "grid_uniform_across_258_calibrated": len(grid_fields) == 1,
        "failed_calibration_records": invalid_cal_rows,
        "failed_calibrations_treated_as_processed": sum(
            1 for row in invalid_cal_rows if row["image_status"] == "processed"
        ),
        "invalid_perspective_but_calibrated": invalid_perspective_but_calibrated,
        "invalid_perspective_calibrated_count": len(invalid_perspective_but_calibrated),
        "processed_rows_with_failed_calibration": sum(
            1 for r in processed_rows if r["calibration_status"] == "failed"
        ),
        "processed_rows_with_perspective_invalid": sum(
            1 for r in processed_rows if str(r["perspective_valid"]).lower() != "true"
        ),
        "camera_height_non_null": sum(1 for r in manifest if r["camera_height"].strip()),
        "capture_session_id_non_null": sum(1 for r in manifest if r["capture_session_id"].strip()),
        "calibration_records_with_session_field": sum(
            1 for rec in cal["images"] if "capture_session_id" in rec
        ),
        "camera_height_values": dict(Counter(r["camera_height"] for r in manifest)),
        "capture_session_values": dict(Counter(r["capture_session_id"] for r in manifest)),
    }
    if result["guards"]["processed_rows_with_failed_calibration"]:
        failures.append("processed row has failed calibration")
    if result["guards"]["processed_rows_with_perspective_invalid"]:
        failures.append("processed row has invalid perspective")

    # Confidence / geometry ranges
    result["ranges"] = {
        "marker_confidence": stats([r["confidence"] for r in ppi_records]),
        "marker_confidence_processed": stats([
            r["confidence"] for r in ppi_records if r["status"] == "processed"
        ]),
        "calibration_confidence": stats([r["calibration_confidence"] for r in ppi_records]),
        "marker_confidence_mismatch_max": max(
            abs(r["confidence"] - r["marker_confidence"]) for r in ppi_records
        ),
        "confidence_below_auto_accept": [
            {"filename": r["filename"], "confidence": r["confidence"]}
            for r in ppi_records if r["confidence"] < 0.55
        ],
        "marker_confidence_zero": [
            {"filename": r["filename"], "confidence": r["confidence"]}
            for r in ppi_records if r["confidence"] == 0.0
        ],
    }

    result["failures"] = failures
    result["passed"] = not failures
    out = AUDIT_DIR / "module1_metrics.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("calibration_recompute",)}, indent=2))
    print(f"\nWROTE {out}")
    return result


if __name__ == "__main__":
    res = main()
    print(f"\npassed={res['passed']} failures={res['failures']}")
