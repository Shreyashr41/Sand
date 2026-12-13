"""Read-only Phase 4 (Module 2), Phase 5 (Module 3), and Phase 6 (Visual) audit runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.enhancement.metrics import compute_detail_preservation_metrics
from src.segmentation.background_analysis import estimate_local_background, segment_illumination_aware
from src.segmentation.adaptive_segmentation import segment_adaptive_gaussian
from src.segmentation.color_analysis import segment_color_based
from src.segmentation.config import load_segmentation_settings
from src.segmentation.metrics import compute_mask_iou, compute_proxy_metrics
from src.segmentation.quality import _fg_plausibility_score
from src.segmentation.thresholding import segment_otsu

OUT_DIR = REPO_ROOT / "validation" / "pre_module4_audit"
VIS_DIR = OUT_DIR / "visual"
VIS_DIR.mkdir(parents=True, exist_ok=True)


def audit_module2() -> Dict[str, Any]:
    proc_dir = REPO_ROOT / "dataset" / "processed"
    enh_dir = REPO_ROOT / "dataset" / "enhanced"
    m2_manifest = enh_dir / "manifests" / "enhancement_manifest.csv"
    m1_manifest = REPO_ROOT / "dataset" / "manifests" / "preprocessing_manifest.csv"
    calib_json = json.loads((REPO_ROOT / "dataset" / "calibration" / "calibration.json").read_text(encoding="utf-8"))

    with m1_manifest.open("r", encoding="utf-8-sig", newline="") as f:
        m1_rows = {(r["category"], r["filename"]): r for r in csv.DictReader(f)}

    with m2_manifest.open("r", encoding="utf-8-sig", newline="") as f:
        m2_rows = list(csv.DictReader(f))

    proc_files = sorted((p.parent.name, p.name) for p in proc_dir.rglob("*") if p.is_file())
    enh_root_files = sorted(
        (p.parent.name, p.name)
        for p in enh_dir.iterdir()
        if p.is_dir() and p.name not in {"intermediate", "grid_masks", "comparison", "manifests"}
        for p in [q for q in p.glob("*") if q.is_file()]
    )

    # Check 1-to-1 mapping and exact dimensions + integrity across ALL 257 records
    dim_mismatches = 0
    mask_dim_mismatches = 0
    decode_failures = 0
    id_mismatches = 0
    calib_mismatches = 0
    grid_line_anomalies = 0
    all_edge_1 = True
    all_grad_1 = True
    all_lap_1 = True

    grid_csv = REPO_ROOT / "outputs" / "reports" / "module2" / "grid_detection_report.csv"
    with grid_csv.open("r", encoding="utf-8-sig", newline="") as f:
        grid_map = {(r["category"], r["filename"]): r for r in csv.DictReader(f)}

    by_cat_real_metrics: Dict[str, List[Dict[str, float]]] = {}
    sample_seen: Dict[str, int] = {}

    for row in m2_rows:
        cat = row["category"]
        fn = row["filename"]
        stem = Path(fn).stem
        p_in = proc_dir / cat / fn
        p_out = enh_dir / cat / fn
        p_gm = enh_dir / "grid_masks" / cat / f"{stem}_grid_mask.png"

        m1r = m1_rows.get((cat, fn))
        if not m1r or row["image_id"] != m1r["image_id"] or row["category"] != m1r["category"]:
            id_mismatches += 1
        if m1r and (
            abs(float(row["pixels_per_inch"]) - float(m1r["pixels_per_inch"])) > 1e-3
            or abs(float(row["microns_per_pixel"]) - float(m1r["microns_per_pixel"])) > 1e-3
        ):
            calib_mismatches += 1

        if abs(float(row["edge_preservation_score"]) - 1.0) > 1e-6:
            all_edge_1 = False
        if abs(float(row["gradient_retention"]) - 1.0) > 1e-6:
            all_grad_1 = False
        if abs(float(row["laplacian_retention"]) - 1.0) > 1e-6:
            all_lap_1 = False

        g_row = grid_map.get((cat, fn))
        if not g_row or int(float(g_row["horizontal_lines"])) != 10 or int(float(g_row["vertical_lines"])) != 8:
            grid_line_anomalies += 1

        im_in = cv2.imread(str(p_in), cv2.IMREAD_COLOR)
        im_out = cv2.imread(str(p_out), cv2.IMREAD_COLOR)
        im_gm = cv2.imread(str(p_gm), cv2.IMREAD_GRAYSCALE)
        if im_in is None or im_out is None or im_gm is None:
            decode_failures += 1
            continue
        if im_in.shape[:2] != im_out.shape[:2] or (int(row["height"]), int(row["width"])) != im_out.shape[:2]:
            dim_mismatches += 1
        if im_gm.shape[:2] != im_out.shape[:2]:
            mask_dim_mismatches += 1

        # Compute real original_crop (M1) vs final segmentation_ready (M2) detail metrics on up to 3 samples/category
        cnt = sample_seen.get(cat, 0)
        if cnt < 3:
            sample_seen[cat] = cnt + 1
            p_con = enh_dir / "intermediate" / "contrast" / cat / f"{stem}.jpg"
            im_con = cv2.imread(str(p_con), cv2.IMREAD_COLOR)
            real_m = compute_detail_preservation_metrics(im_in, im_out, im_gm)
            pipe_m = compute_detail_preservation_metrics(im_con, im_out, im_gm) if im_con is not None else {}
            by_cat_real_metrics.setdefault(cat, []).append(
                {
                    "real_edge": real_m["edge_preservation_score"],
                    "real_grad": real_m["gradient_magnitude_retention"],
                    "real_contrast": real_m["local_contrast_retention"],
                    "real_lap": real_m["laplacian_variance_retention"],
                    "real_ssim": real_m["non_grid_ssim"],
                    "pipe_edge": pipe_m.get("edge_preservation_score", float("nan")),
                    "pipe_grad": pipe_m.get("gradient_magnitude_retention", float("nan")),
                    "pipe_lap": pipe_m.get("laplacian_variance_retention", float("nan")),
                }
            )

    cat_summary = {}
    for cat, lst in by_cat_real_metrics.items():
        cat_summary[cat] = {
            k: round(float(np.mean([d[k] for d in lst])), 4) for k in lst[0].keys()
        }

    return {
        "m2_manifest_rows": len(m2_rows),
        "proc_file_count": len(proc_files),
        "enh_file_count": len(enh_root_files),
        "exact_1to1_match": proc_files == enh_root_files and len(m2_rows) == 257,
        "decode_failures": decode_failures,
        "dim_mismatches": dim_mismatches,
        "mask_dim_mismatches": mask_dim_mismatches,
        "id_mismatches": id_mismatches,
        "calib_mismatches": calib_mismatches,
        "grid_line_anomalies_not_10x8": grid_line_anomalies,
        "reported_all_257_edge_eq_1": all_edge_1,
        "reported_all_257_grad_eq_1": all_grad_1,
        "reported_all_257_lap_eq_1": all_lap_1,
        "real_orig_vs_final_vs_pipeline_sample_means": cat_summary,
    }


def audit_module3_and_visuals() -> Dict[str, Any]:
    seg_dir = REPO_ROOT / "dataset" / "segmented"
    enh_dir = REPO_ROOT / "dataset" / "enhanced"
    proc_dir = REPO_ROOT / "dataset" / "processed"
    m2_manifest = enh_dir / "manifests" / "enhancement_manifest.csv"
    m3_manifest = seg_dir / "manifests" / "segmentation_manifest.csv"
    settings = load_segmentation_settings(REPO_ROOT / "config" / "segmentation.yaml")

    with m2_manifest.open("r", encoding="utf-8-sig", newline="") as f:
        m2_map = {(r["category"], r["filename"]): r for r in csv.DictReader(f)}
    with m3_manifest.open("r", encoding="utf-8-sig", newline="") as f:
        m3_rows = list(csv.DictReader(f))

    final_masks = sorted(
        (p.parent.name, p.stem)
        for p in seg_dir.iterdir()
        if p.is_dir() and p.name not in {"masks", "refined_masks", "overlays", "background", "candidates", "comparisons", "manifests"}
        for p in [q for q in p.glob("*.png") if q.is_file()]
    )
    m2_stems = sorted((cat, Path(fn).stem) for (cat, fn) in m2_map.keys())

    missing_paths = 0
    decode_failures = 0
    dim_mismatches = 0
    bad_dtype = 0
    bad_values = 0
    id_cat_mismatches = 0
    grid_assoc_mismatches = 0

    for row in m3_rows:
        cat = row["category"]
        fn = row["filename"]
        stem = Path(fn).stem
        m2r = m2_map.get((cat, fn))
        if not m2r or row["image_id"] != m2r["image_id"] or row["category"] != m2r["category"]:
            id_cat_mismatches += 1
        if m2r and Path(row["grid_mask_path"]).name != Path(m2r["grid_mask_path"]).name:
            grid_assoc_mismatches += 1

        p_final = Path(row["output_mask_path"])
        p_raw = Path(row["raw_mask_path"])
        p_ref = Path(row["refined_mask_path"])
        p_ov = Path(row["overlay_path"])
        p_bg = Path(row["background_vis_path"])
        p_cand = Path(row["candidate_vis_path"])
        p_comp = Path(row["comparison_path"])
        if not all(p.is_file() for p in (p_final, p_raw, p_ref, p_ov, p_bg, p_cand, p_comp)):
            missing_paths += 1

        mask = cv2.imread(str(p_final), cv2.IMREAD_UNCHANGED)
        enh = cv2.imread(str(enh_dir / cat / fn), cv2.IMREAD_COLOR)
        if mask is None or enh is None:
            decode_failures += 1
            continue
        if mask.dtype != np.uint8:
            bad_dtype += 1
        if mask.ndim != 2 or mask.shape[:2] != enh.shape[:2] or mask.shape[:2] != (int(row["height"]), int(row["width"])):
            dim_mismatches += 1
        uniq = np.unique(mask)
        if not np.all(np.isin(uniq, [0, 255])):
            bad_values += 1

    # Candidate sub-score & selection-bias investigation on representative samples across all 9 categories
    cats = ["53 M", "75 M", "106 M", "150 M", "212 M", "425 M", "600 M", "850 M", "1700 M"]
    visual_targets = {c: (5 if c in {"53 M", "75 M", "106 M"} else 3) for c in cats}
    bias_records: List[Dict[str, Any]] = []

    for cat in cats:
        cat_rows = [r for r in m3_rows if r["category"] == cat]
        n_pick = min(visual_targets[cat], len(cat_rows))
        idxs = np.linspace(0, len(cat_rows) - 1, n_pick).round().astype(int)
        picked = [cat_rows[i] for i in idxs]

        sheet_rows = []
        for idx_i, row in enumerate(picked):
            fn = row["filename"]
            stem = Path(fn).stem
            p_m1 = proc_dir / cat / fn
            p_m2 = enh_dir / cat / fn
            p_gm = enh_dir / "grid_masks" / cat / f"{stem}_grid_mask.png"
            p_min = enh_dir / "intermediate" / "minimal_enhanced" / cat / f"{stem}.jpg"
            p_raw = Path(row["raw_mask_path"])
            p_ref = Path(row["refined_mask_path"])
            p_ov = Path(row["overlay_path"])

            im_m1 = cv2.imread(str(p_m1), cv2.IMREAD_COLOR)
            im_m2 = cv2.imread(str(p_m2), cv2.IMREAD_COLOR)
            im_gm = cv2.imread(str(p_gm), cv2.IMREAD_GRAYSCALE)
            im_min = cv2.imread(str(p_min), cv2.IMREAD_COLOR)
            im_raw = cv2.imread(str(p_raw), cv2.IMREAD_GRAYSCALE)
            im_ref = cv2.imread(str(p_ref), cv2.IMREAD_GRAYSCALE)
            im_ov = cv2.imread(str(p_ov), cv2.IMREAD_COLOR)

            # Build 7-panel visual audit row:
            # 1: M1 crop | 2: M2 minimal_enhanced (pre-suppression) | 3: M2 grid mask | 4: M2 grid-suppressed (seg-ready) | 5: M3 raw | 6: M3 refined | 7: M3 overlay
            def to_thumb(arr, tw=240, th=300, label=""):
                if arr is None:
                    out = np.zeros((th, tw, 3), dtype=np.uint8)
                else:
                    bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else arr
                    out = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.rectangle(out, (0, 0), (tw, 24), (20, 24, 32), -1)
                cv2.putText(out, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
                return out

            panels = [
                to_thumb(im_m1, label=f"1.M1 {stem[-6:]}"),
                to_thumb(im_min, label="2.M2 MinEnh"),
                to_thumb(im_gm, label="3.M2 GridMask"),
                to_thumb(im_m2, label="4.M2 Suppressed"),
                to_thumb(im_raw, label=f"5.M3 Raw:{row['selected_method'][:6]}"),
                to_thumb(im_ref, label=f"6.M3 Ref FG:{float(row['foreground_percentage']):.1f}%"),
                to_thumb(im_ov, label=f"7.Overlay S:{float(row['composite_proxy_score']):.3f}"),
            ]
            sheet_rows.append(np.hstack(panels))

            # Evaluate sub-scores on the first 2 samples per category for the bias audit
            if idx_i < 2 and im_m2 is not None:
                bg_est = estimate_local_background(im_m2, settings.illumination_aware, grid_mask=im_gm)
                cands = [
                    segment_otsu(im_m2, settings.thresholding),
                    segment_adaptive_gaussian(im_m2, settings.adaptive),
                    segment_color_based(im_m2, settings.color),
                    segment_illumination_aware(
                        im_m2,
                        settings.illumination_aware,
                        minimal_enhanced_bgr=im_min,
                        grid_mask=im_gm,
                        background_estimate=bg_est,
                    )[0],
                ]
                gray = cv2.cvtColor(im_m2, cv2.COLOR_BGR2GRAY)
                grad_mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
                mmap = {c.method_name: c.mask for c in cands}
                is_fine = cat in {"53 M", "75 M", "106 M"}
                noise_scale = 0.35 if is_fine else 0.75
                per_method = {}
                for c in cands:
                    others = {k: v for k, v in mmap.items() if k != c.method_name}
                    pm = compute_proxy_metrics(im_m2, c.mask, bg_estimate=bg_est, grid_mask=im_gm, grad_mag=grad_mag, other_masks=others)
                    s_fg = _fg_plausibility_score(pm.foreground_percentage, settings.quality)
                    s_bg = max(0.0, 1.0 - (pm.background_contamination / max(settings.quality.max_background_noise_fraction, 1e-6)))
                    if pm.grid_region_overlap > 0.45:
                        s_bg *= max(0.4, 1.0 - (pm.grid_region_overlap - 0.45))
                    s_edge = float(np.clip(pm.boundary_edge_alignment, 0.0, 1.0))
                    s_noise = max(0.0, 1.0 - noise_scale * float(np.clip(pm.noise_estimate, 0.0, 1.0)))
                    s_cons = max(0.0, 1.0 - float(np.clip(pm.method_disagreement, 0.0, 1.0)))
                    score = (0.20 * s_fg + 0.25 * s_bg + 0.25 * s_edge + 0.15 * s_noise + 0.15 * s_cons)
                    per_method[c.method_name] = {
                        "fg_pct": round(pm.foreground_percentage, 3),
                        "cc_count": pm.connected_component_count,
                        "bg_contam": round(pm.background_contamination, 4),
                        "edge_align": round(s_edge, 4),
                        "noise_est": round(pm.noise_estimate, 4),
                        "s_fg": round(s_fg, 4),
                        "s_bg": round(s_bg, 4),
                        "s_edge": round(s_edge, 4),
                        "s_noise": round(s_noise, 4),
                        "s_cons": round(s_cons, 4),
                        "score": round(score, 4),
                    }
                bias_records.append(
                    {
                        "category": cat,
                        "filename": fn,
                        "selected_in_manifest": row["selected_method"],
                        "candidates": per_method,
                    }
                )

        if sheet_rows:
            sheet_path = VIS_DIR / f"audit_{cat.replace(' ', '_')}.png"
            cv2.imwrite(str(sheet_path), np.vstack(sheet_rows))

    # Also build a zoomed-in 1:1 crop sheet for 53 M, 75 M, 106 M, 425 M, 1700 M showing fine/grid details
    zoom_rows = []
    for cat in ("53 M", "75 M", "106 M", "425 M", "1700 M"):
        row = [r for r in m3_rows if r["category"] == cat][0]
        fn = row["filename"]
        stem = Path(fn).stem
        im_m1 = cv2.imread(str(proc_dir / cat / fn), cv2.IMREAD_COLOR)
        im_m2 = cv2.imread(str(enh_dir / cat / fn), cv2.IMREAD_COLOR)
        im_ref = cv2.imread(str(Path(row["refined_mask_path"])), cv2.IMREAD_GRAYSCALE)
        im_ov = cv2.imread(str(Path(row["overlay_path"])), cv2.IMREAD_COLOR)
        h, w = im_m2.shape[:2]
        cy, cx = h // 2, w // 2
        y0, y1 = max(0, cy - 160), min(h, cy + 160)
        x0, x1 = max(0, cx - 160), min(w, cx + 160)
        def crop_lbl(arr, txt):
            c = arr[y0:y1, x0:x1]
            if c.ndim == 2:
                c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
            c = cv2.resize(c, (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(c, (0, 0), (320, 24), (15, 18, 25), -1)
            cv2.putText(c, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 220, 120), 1, cv2.LINE_AA)
            return c
        zoom_rows.append(np.hstack([
            crop_lbl(im_m1, f"{cat} M1 Crop (1:1 320px)"),
            crop_lbl(im_m2, f"{cat} M2 Suppressed"),
            crop_lbl(im_ref, f"{cat} M3 Final Mask ({row['selected_method']})"),
            crop_lbl(im_ov, f"{cat} M3 Overlay"),
        ]))
    cv2.imwrite(str(VIS_DIR / "audit_zoom_1to1_samples.png"), np.vstack(zoom_rows))

    # Aggregate candidate means by method across bias_records
    method_names = ["otsu", "adaptive_gaussian", "color", "illumination_aware"]
    agg_bias = {}
    for m in method_names:
        agg_bias[m] = {
            k: round(float(np.mean([r["candidates"][m][k] for r in bias_records])), 4)
            for k in ["fg_pct", "bg_contam", "edge_align", "noise_est", "s_fg", "s_bg", "s_noise", "s_cons", "score"]
        }

    return {
        "m3_manifest_rows": len(m3_rows),
        "exact_1to1_match_vs_m2": final_masks == m2_stems and len(m3_rows) == 257,
        "missing_deliverable_paths": missing_paths,
        "decode_failures": decode_failures,
        "dim_mismatches": dim_mismatches,
        "bad_dtype_not_uint8": bad_dtype,
        "bad_pixel_values_not_0_255": bad_values,
        "id_cat_mismatches": id_cat_mismatches,
        "grid_assoc_mismatches": grid_assoc_mismatches,
        "visual_sheets_generated": sorted(p.name for p in VIS_DIR.glob("*.png")),
        "bias_sample_aggregate": agg_bias,
        "bias_records": bias_records,
    }


def main():
    m2_res = audit_module2()
    m3_res = audit_module3_and_visuals()
    out = {"module2": m2_res, "module3": m3_res}
    (OUT_DIR / "m2_m3_audit_data.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("M2_AUDIT:", json.dumps({k: v for k, v in m2_res.items() if k != "real_orig_vs_final_vs_pipeline_sample_means"}, indent=2))
    print("M2_REAL_VS_PIPE:", json.dumps(m2_res["real_orig_vs_final_vs_pipeline_sample_means"], indent=2))
    print("M3_AUDIT:", json.dumps({k: v for k, v in m3_res.items() if k != "bias_records"}, indent=2))


if __name__ == "__main__":
    main()
