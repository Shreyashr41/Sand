# SandVision — Project Context & Architectural State (`CONTEXT.md`)

**Snapshot Date:** `2026-12-12T15:49+05:30`  
**Repository:** `D:\Projects\Sand Incubin` (`https://github.com/Shreyashr41/Sand`)  
**Completed Modules:** **Module 0** (Dataset Management, Validation & Configuration) + **Module 1** (Image Acquisition, Geometric Preprocessing & Camera Calibration) + **Module 2** (Image Enhancement, Background Normalization & Grid Suppression) + **Module 3** (Particle & Background Segmentation) + **SandVision Lab Viewer (`src/viewer/`)**  
**Test Suite Status:** **260 / 260 PASS** (`py -m pytest -q`) and **245 / 245 OK** (`py -m unittest discover -s tests -q`)

---

## 1. Non-Negotiable Data Safety & Scope Constraints

1. **Source Data Read-Only:** `Raw Images/` (`259` `.jpg` images across 9 categories), `dataset/processed/` (`257` accepted Module 1 crops), and `dataset/enhanced/` (`257` accepted Module 2 outputs) MUST never be modified, renamed, moved, or deleted by downstream stages. Pre/post verification confirmed `0` changes across `Raw Images/` (`259`), `Mix/` (`21`), `All photos sand/` (`382`), `dataset/processed/` (`257`), and `dataset/enhanced/` (`257`).
2. **Strict Folder Exclusions:** `Mix/` and `All photos sand/` are completely excluded from scanning, validation, duplicate detection, splits, manifests, calibration, preprocessing, enhancement, and segmentation outputs.
3. **No Fabricated Metadata:** `camera_height` and `capture_session_id` are absent from EXIF and MUST remain `None` / `null` / `""` (never populated from `GPSAltitude` or guessed).
4. **Honest Resolution Claims:** Current capture scale (`63.44 – 145.90 µm/px`, mean `68.83 µm/px`) resolves a `53 µm` particle at `< 2 px`. Neither Module 2 enhancement nor Module 3 segmentation can synthetically recover optical sub-pixel detail `< 1 px`.
5. **Honest Evaluation & Module Boundary:** All Module 3 quality scores use `metric_kind="proxy_no_ground_truth"` (`ground_truth_available=False`, `iou/dice/precision/recall=null`). Ground-truth segmentation accuracy requires manual pixel annotations in Module 5. Touching-particle instance separation (watershed/distance transform), per-grain sizing, PSD estimation, and classification belong to Module 4+.

---

## 2. Dataset Inventory & Module 0 Summary

- **Config:** `config/dataset.yaml` (`project_name: SandVision`, `dataset_version: 1.0.0`, `raw_images_dir: Raw Images`, `excluded_dirs: [Mix, All photos sand]`).
- **Grid Physical Reference:** `9 rows × 7 columns` of `1.0 in × 1.0 in` cells (`25.4 mm × 25.4 mm` per cell → `177.8 mm × 228.6 mm`).
- **Source Resolution:** All `259` images are `3072×4096` `.jpg`, captured by `OPPO K13 5G` (`OPPO K13 5G back camera 27mm f/1.8`, `ExposureTime=0.01s`, `ISO 160–250`).

| Category ID | Folder | Nominal Size (µm) | Total | Valid | Train | Val | Test | M1 Processed | M2 Accepted | M3 Accepted |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `53 M` | 53 | 24 | 24 | 14 | 1 | 9 | 24 | 24 | 24 |
| 1 | `75 M` | 75 | 34 | 34 | 24 | 5 | 5 | 34 | 34 | 34 |
| 2 | `106 M` | 106 | 45 | 45 | 31 | 7 | 7 | 43 | 43 | 43 |
| 3 | `150 M` | 150 | 36 | 36 | 25 | 6 | 5 | 36 | 36 | 36 |
| 4 | `212 M` | 212 | 33 | 33 | 23 | 5 | 5 | 33 | 33 | 33 |
| 5 | `425 M` | 425 | 11 | 11 | 8 | 2 | 1 | 11 | 11 | 11 |
| 6 | `600 M` | 600 | 30 | 30 | 21 | 5 | 4 | 30 | 30 | 30 |
| 7 | `850 M` | 850 | 30 | 30 | 21 | 5 | 4 | 30 | 30 | 30 |
| 8 | `1700 M` | 1700 | 16 | 16 | 11 | 3 | 2 | 16 | 16 | 16 |
| **Total** | — | — | **259** | **259** | **178** | **39** | **42** | **257** | **257** | **257** |

- **Module 0 Duplicate Detection (review-only, never auto-deleted):**
  - Exact SHA-256 pairs: `0` (`0` groups).
  - Near-duplicate pHash (`phash_size: 16`, 256-bit, `max_hamming_distance: 8`): `288` pairs, `140` flagged images.
- **Module 0 Splitting (`seed: 42`, target `0.70 / 0.15 / 0.15`):**
  - Overall: `train=178`, `validation=39`, `test=42`, `excluded=0` across `163` duplicate-clustered groups (`session_metadata_available=False`).
  - **Known Splitting Limitation:** Because `capture_session_id` is `null` across all 259 images, grouping clusters exact/near-duplicates only and does **not** guarantee independent physical-sample separation across splits.

---

## 3. Module 1 Architecture & Results (`Raw Images/`, n = 259)

- **Pipeline Modules (`src/`):** `acquisition/` (M1.1 EXIF + Module 0 linking), `crosshair_detector.py` / `boundary_detector.py`, `geometry.py` (M1.2 float64 homography + quad validation), `cropper.py` (M1.3 single-warp cropping with `safe_margin_fraction=0.015`), `calibration.py` (M1.4 unexpanded-corner `7×9` scale calibration + `undistort_with_intrinsics` hook), `quality/` & `quality_control.py` (M1.5 blur/exposure/contrast/sand gates), `batch_processor.py` & `main.py` (M1.6).
- **Batch Outcome:** `259` total → **`257` processed**, **`2` review** (both in `106 M`: `IMG20261028151631.jpg` empty sheet, `IMG20261028152241.jpg` finger occlusion), **`0` errors**.
- **Physical Calibration (`258/259` calibrated):** `mean_pixels_per_inch=370.4172` (`174.09–400.40`), `mean_microns_per_pixel=68.8317` (`63.44–145.90`); `warning_count=258` (`low_spatial_resolution_53um_below_nyquist_2px`).

---

## 4. Module 2 Architecture & Results (`dataset/processed/`, n = 257)

- **Pipeline Package (`src/enhancement/`, `config/enhancement.yaml`):**
  - Built jointly via **OpenCode (`opencode/deepseek-v4.1-flash-free`)** (`illumination.py`, `denoising.py`, `contrast.py` + 64 tests) and **Antigravity (`gemini-4-hydrogen`)** (`config.py`, `models.py`, `image_io.py`, `grid_detection.py`, `grid_suppression.py`, `normalization.py`, `metrics.py`, `quality.py`, `visualization.py`, `pipeline.py`, `__main__.py`, `__init__.py` + 15 tests).
  - **Defaults:** `gaussian` dark-excluded illumination normalization, `bilateral` denoising (`d=5, sigma=18`), LAB `L`-weighted `clahe` contrast, `7×9` geometry-prior grid detection + `particle_protection_sat_diff=20.0`, `soft_suppression` (`soft_strength=0.90`, `1 px` feathered collar).
- **Measured Results (`257/257` accepted, `0` review, `0` rejected, `0` errors):**
  - `horizontal_lines=10`, `vertical_lines=8` on `257/257` crops (`grid_confidence` mean `0.9998`, `0.9917–1.0000`).
  - `grid_coverage` mean `5.79%`, `percent_image_modified` mean `5.50%`, `grid_line_residual_intensity` mean `0.1388`.
  - `edge_preservation_score=1.0000`, `gradient_magnitude_retention=1.0000`, `laplacian_variance_retention=1.0000`, `local_contrast_retention` mean `0.9147`, `non_grid_ssim` mean `0.9995`.

---

## 5. Module 3 Architecture & Results (`dataset/enhanced/`, n = 257)

### Pipeline Package (`src/segmentation/`, `config/segmentation.yaml`)
- Built jointly via **OpenCode (`opencode/deepseek-v4.1-flash-free`)** (`thresholding.py`, `adaptive_segmentation.py`, `color_analysis.py` + `47` unit tests in `test_module3_{config,thresholding,adaptive,color_analysis}.py`) and **Antigravity (`gemini-4-hydrogen`)** (`config.py`, `models.py`, `image_loader.py`, `background_analysis.py`, `morphology.py`, `mask_refinement.py`, `metrics.py`, `quality.py`, `visualization.py`, `pipeline.py`, `__main__.py`, `__init__.py` + `15` tests in `test_module3_{morphology,mask_refinement,quality,pipeline}.py`).
- **Candidate Methods & Plugin Interface:**
  - `otsu` (plus configurable `fixed` & `auto_threshold` via `thresholding.py` with `l_inv_or_dark` / `gray` / `lab_l` / `hsv_v` / `min_bgr` channel support and robust polarity inference).
  - `adaptive_gaussian` (plus optional `adaptive_mean` via `adaptive_segmentation.py` with `block_size=101`, `c_gaussian=12.0`, and `3.0 sigma` MAD background speckle guard).
  - `color` (`color_analysis.py`: background-relative CIE LAB $\Delta E$ with `lab_chroma_weight=1.5`, HSV saturation excess / value drop, RGB distance, plus optional explicit channel ranges).
  - `illumination_aware` (`background_analysis.py`: `0.25x` downscaled `121×121` local background + MAD noise floor + chroma deviation + optional `minimal_enhanced` cross-check).
  - Extensible `BaseSegmenter` & `SegmenterRegistry` plugin interface ready for future learned UNet/Mask R-CNN/SAM models.
- **Refinement & Selection (`morphology.py`, `mask_refinement.py`, `quality.py`, `metrics.py`):**
  - Category-aware minimum component area thresholds calibrated to `~68.8 µm/px`: `53 M: 1`, `75 M: 2`, `106 M: 2`, `150 M: 3`, `212 M: 4`, `425 M: 8`, `600 M: 12`, `850 M: 16`, `1700 M: 25` px, `close_ksize=3`, and bounded hole filling (`max_hole_area_px=2500`).
  - **Grid-Aware Mask Refinement (`mask_refinement.py`):** Expands Module 2 `grid_mask` by a `7×7` (`3 px` halo) `gm_zone`; preserves crossing sand grains via `cv2.erode(non_grid_fg, cross_3x3)`-seeded geodesic dilation + chromatic/saturation cues (with HSV saturation gated by `chroma_dist >= 5.0` inside `gm_zone` to reject darkened neutral paper halos); removes isolated grid residue `<= 36 px`; suppresses the 4 corner blue `+` calibration fiducials (`corner_margin_fraction=0.035`); records uncertain grid pixels (`grid_uncertain_fraction`) and suppresses `grid_damage_warning` when isolated neutral grid residue is removed.
  - **Reference-Free Selection & Quality Gates:** `balanced_score` selection weighting foreground plausibility (`0.20`), background cleanliness (`0.25`), boundary Sobel gradient alignment (`0.25`), speckle/noise penalty (`0.15`), and inter-method consensus (`0.15`). Failed candidates route cleanly to `review_queue.csv` and `outputs/debug/module3/failures/` without writing misleading final masks.
  - **Memory & Resume Hardening:** Deterministic `[::4, ::4]` quantile/median sampling for full-frame statistics; immediate buffer cleanup + `gc.collect()` in `_run_one`; `--resume` retries any `status == "error"` manifest row even if a stale mask file exists on disk.

### Measured Module 3 Results (`dataset/enhanced/`, n = 257)
- **Batch Outcome:** `257` total → **`257` accepted**, **`0` review**, **`0` errors** (`review_queue.csv` empty).
- **Exact Binary Output Audit (`257/257`):** All `257` final masks match Module 2 `(H, W)` dimensions (`dimensions_preserved=True`), have `dtype=uint8`, `invalid_pixel_count=0` (values strictly `{0, 255}`), and all 7 per-image visual/mask deliverables + `9` category comparison sheets exist.
- **Aggregate Proxy Metrics (`n = 257`, `metric_kind="proxy_no_ground_truth"`):**
  - `foreground_percentage` mean: **`9.6708%`** | `connected_component_count` mean: **`6783.84`**
  - `composite_proxy_score` mean: **`0.8999`** (range `0.8184 – 0.9418`)
  - `background_contamination` mean: **`0.017296`** | `boundary_edge_alignment` mean: **`0.9214`** | `noise_estimate` mean: **`0.0199`**
  - `grid_region_overlap` mean: **`0.0597`** (`grid_damage_warnings = 0`)
- **Methods Selected (`257/257`):** `illumination_aware`: **`135`**, `color`: **`83`**, `adaptive_gaussian`: **`25`**, `otsu`: **`14`** (all 4 evaluated methods passed quality gates on `257/257` images; `illumination_aware` mean proxy score `0.8873`, `color` `0.8840`, `adaptive_gaussian` `0.8666`, `otsu` `0.8638`).
- **Per-Category Summary (`outputs/reports/module3/category_summary.json`):**
  - `53 M` (`24/24`, min area `1 px`): mean FG `12.93%`, mean proxy `0.8786`, mean grid overlap `0.0662` (`color:16, adaptive_gaussian:8`)
  - `75 M` (`34/34`, min area `2 px`): mean FG `15.17%`, mean proxy `0.8654`, mean grid overlap `0.0793` (`color:33, adaptive_gaussian:1`)
  - `106 M` (`43/43`, min area `2 px`): mean FG `13.76%`, mean proxy `0.8781`, mean grid overlap `0.0804` (`color:30, adaptive_gaussian:11, otsu:2`)
  - `150 M` (`36/36`, min area `3 px`): mean FG `12.40%`, mean proxy `0.8805`, mean grid overlap `0.0786` (`illumination_aware:17, otsu:10, adaptive_gaussian:5, color:4`)
  - `212 M` (`33/33`, min area `4 px`): mean FG `5.26%`, mean proxy `0.9209`, mean grid overlap `0.0600` (`illumination_aware:31, otsu:2`)
  - `425 M` (`11/11`, min area `8 px`): mean FG `7.86%`, mean proxy `0.9344`, mean grid overlap `0.0403` (`illumination_aware:11`)
  - `600 M` (`30/30`, min area `12 px`): mean FG `5.24%`, mean proxy `0.9360`, mean grid overlap `0.0286` (`illumination_aware:30`)
  - `850 M` (`30/30`, min area `16 px`): mean FG `4.98%`, mean proxy `0.9279`, mean grid overlap `0.0375` (`illumination_aware:30`)
  - `1700 M` (`16/16`, min area `25 px`): mean FG `3.42%`, mean proxy `0.9203`, mean grid overlap `0.0229` (`illumination_aware:16`)

---

## 6. Complete Artifact & Test Inventory

- **Documentation & Memory Files (root):** `README.md`, `CONTEXT.md`, `session.md`, `log.md`.
- **Module 0 Artifacts:** `dataset/manifests/{images.csv,categories.csv,dataset_summary.json,validation_report.json,charts/}`, `dataset/splits/{train,validation,test}.csv`, `dataset/duplicates/duplicate_report.csv`.
- **Module 1 Artifacts:** `dataset/processed/`, `dataset/review/106 M/`, `dataset/calibration/calibration.json`, `dataset/manifests/preprocessing_manifest.csv`, `outputs/reports/{summary.json,results.csv}`, `outputs/debug/{marker_detection,perspective,quality}/`.
- **Module 2 Artifacts:** `dataset/enhanced/`, `dataset/enhanced/intermediate/{minimal_enhanced,illumination,denoised,contrast,contrast_gray}/`, `dataset/enhanced/grid_masks/`, `dataset/enhanced/comparison/`, `dataset/enhanced/manifests/enhancement_manifest.csv`, `outputs/reports/module2/{summary.json,category_summary.json,quality_report.csv,grid_detection_report.csv}`, `outputs/debug/module2/`.
- **Module 3 Artifacts (`dataset/segmented/` & `outputs/reports/module3/`):**
  - `dataset/segmented/<category>/<stem>.png` (`257` final `uint8` `{0, 255}` masks)
  - `dataset/segmented/{masks,refined_masks,overlays,background,candidates,comparisons}/<category>/` (`257` each + `9` `comparisons/category_*_comparison.png` sheets)
  - `dataset/segmented/manifests/segmentation_manifest.csv` (`257` rows)
  - `outputs/reports/module3/{summary.json,category_summary.json,method_comparison.json,review_queue.csv}`
- **Lab Viewer (`src/viewer/`):** `__init__.py`, `__main__.py`, `data.py`, `live_runner.py`, `server.py`, `templates.py`; sandboxed live runs write only to `outputs/web_runs/<run_id>/`.
- **Tests (`260` pytest total / `245` unittest-discoverable):**
  - Module 0 + 1 (`116` tests): `test_crosshair_detector.py` (24), `test_dataset_manager.py` (40), `test_module1_acquisition.py` (7), `test_module1_geometry_calibration.py` (20), `test_module1_quality.py` (22), `test_module1_pipeline_cli.py` (3).
  - Module 2 (`79` tests): `test_module2_config.py` (15), `test_module2_illumination.py` (15), `test_module2_denoising.py` (16), `test_module2_contrast.py` (18), `test_module2_grid_detection.py` (3), `test_module2_grid_suppression.py` (6), `test_module2_quality.py` (3), `test_module2_pipeline.py` (3).
  - Module 3 (`62` tests): `test_module3_config.py` (10), `test_module3_thresholding.py` (17), `test_module3_adaptive.py` (9), `test_module3_color_analysis.py` (11), `test_module3_morphology.py` (4), `test_module3_mask_refinement.py` (4), `test_module3_quality.py` (4), `test_module3_pipeline.py` (3).
  - Lab Viewer (`3` tests): `test_viewer.py` (3).

---

## 7. Quick Verification & Next-Module Entry Commands

```powershell
# Launch interactive SandVision Lab Viewer
py -m src.viewer --host 127.0.0.1 --port 8765

# Verify test suites
py -m pytest -q
py -m unittest discover -s tests -q

# Re-verify Module 0 integrity (read-only on Raw Images/)
py -m src.dataset_manager validate

# Run Module 1, Module 2, or Module 3
py -m src.main
py -m src.enhancement --resume --workers 2
py -m src.segmentation --resume --workers 2
```

### Readiness for Module 4+
- All `257` binary masks (`dataset/segmented/<category>/*.png`), paired with physical calibration (`microns_per_pixel`, `pixels_per_inch`), morphological component statistics, and splits (`dataset/splits/*.csv`), are ready for downstream Module 4 particle separation/sizing/PSD feature extraction.
- Keep in mind: (1) touching particles remain merged inside single connected components until watershed/instance separation in Module 4; (2) `53 µm` resolution is sub-Nyquist (`< 1 px` per grain); (3) all Module 3 quality scores are proxy metrics without ground-truth IoU/Dice until Module 5 annotations.

