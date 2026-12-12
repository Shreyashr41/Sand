# SandVision — Project Context & Architectural State (`CONTEXT.md`)

**Snapshot Date:** `2026-12-12T13:55+05:30`  
**Repository:** `D:\Projects\Sand Incubin` (`https://github.com/Shreyashr41/Sand`)  
**Completed Modules:** **Module 0** (Dataset Management, Validation & Configuration) + **Module 1** (Image Acquisition, Geometric Preprocessing & Camera Calibration) + **Module 2** (Image Enhancement, Background Normalization & Grid Suppression)  
**Test Suite Status:** **195 / 195 PASS** (`py -m pytest -q`) and **180 / 180 OK** (`py -m unittest discover -s tests -q`)

---

## 1. Non-Negotiable Data Safety & Scope Constraints

1. **Source Data Read-Only:** `Raw Images/` (`259` `.jpg` images across 9 categories) and `dataset/processed/` (`257` accepted Module 1 crops) MUST never be modified, renamed, moved, or deleted by downstream stages. Pre/post verification confirmed `0` changes across `Raw Images/` (`259`), `Mix/` (`21`), `All photos sand/` (`382`), and `dataset/processed/` (`257`).
2. **Strict Folder Exclusions:** `Mix/` and `All photos sand/` are completely excluded from scanning, validation, duplicate detection, splits, manifests, calibration, preprocessing, and enhancement outputs.
3. **No Fabricated Metadata:** `camera_height` and `capture_session_id` are absent from EXIF and MUST remain `None` / `null` / `""` (never populated from `GPSAltitude` or guessed).
4. **Honest Resolution Claims:** Current capture scale (`63.44 – 145.90 µm/px`, mean `68.83 µm/px`) resolves a `53 µm` particle at `< 2 px`. Module 2 enhancement cannot synthetically recover optical sub-pixel detail `< 1 px`.
5. **Module Boundary:** Only Module 0, Module 1, and Module 2 are implemented. Particle segmentation masks, grain counting, size distributions (PSD), and classification/training belong to Module 3+.

---

## 2. Dataset Inventory & Module 0 Summary

- **Config:** `config/dataset.yaml` (`project_name: SandVision`, `dataset_version: 1.0.0`, `raw_images_dir: Raw Images`, `excluded_dirs: [Mix, All photos sand]`).
- **Grid Physical Reference:** `9 rows × 7 columns` of `1.0 in × 1.0 in` cells (`25.4 mm × 25.4 mm` per cell → `177.8 mm × 228.6 mm`).
- **Source Resolution:** All `259` images are `3072×4096` `.jpg`, captured by `OPPO K13 5G` (`OPPO K13 5G back camera 27mm f/1.8`, `ExposureTime=0.01s`, `ISO 160–250`).

| Category ID | Folder | Nominal Size (µm) | Total | Valid | Train | Val | Test | M1 Processed | M1 Review |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `53 M` | 53 | 24 | 24 | 14 | 1 | 9 | 24 | 0 |
| 1 | `75 M` | 75 | 34 | 34 | 24 | 5 | 5 | 34 | 0 |
| 2 | `106 M` | 106 | 45 | 45 | 31 | 7 | 7 | 43 | 2 |
| 3 | `150 M` | 150 | 36 | 36 | 25 | 6 | 5 | 36 | 0 |
| 4 | `212 M` | 212 | 33 | 33 | 23 | 5 | 5 | 33 | 0 |
| 5 | `425 M` | 425 | 11 | 11 | 8 | 2 | 1 | 11 | 0 |
| 6 | `600 M` | 600 | 30 | 30 | 21 | 5 | 4 | 30 | 0 |
| 7 | `850 M` | 850 | 30 | 30 | 21 | 5 | 4 | 30 | 0 |
| 8 | `1700 M` | 1700 | 16 | 16 | 11 | 3 | 2 | 16 | 0 |
| **Total** | — | — | **259** | **259** | **178** | **39** | **42** | **257** | **2** |

- **Module 0 Duplicate Detection (review-only, never auto-deleted):**
  - Exact SHA-256 pairs: `0` (`0` groups).
  - Near-duplicate pHash (`phash_size: 16`, 256-bit, `max_hamming_distance: 8`): `288` pairs, `140` flagged images.
- **Module 0 Splitting (`seed: 42`, target `0.70 / 0.15 / 0.15`):**
  - Overall: `train=178`, `validation=39`, `test=42`, `excluded=0` across `163` duplicate-clustered groups (`session_metadata_available=False`).
  - **Known Splitting Limitation:** Because `capture_session_id` is `null` across all 259 images, grouping clusters exact/near-duplicates only and does **not** guarantee independent physical-sample separation across splits.

---

## 3. Module 1 Architecture & Key Design Decisions

### Pipeline Modules (`src/`)
- **M1.1 Acquisition (`src/acquisition/`):**
  - `image_reader.py`: `ImageFrame`, `ImageSource` ABC, `DirectoryImageSource` (`raw_images_dir` + `base_dir` support, `.jpg/.jpeg/.png/.webp` via `src/image_loader.py` with OpenCV + Pillow fallback).
  - `camera_metadata.py`: `AcquisitionMetadata`, `Module0Lookup` (read-only lookup of `dataset/manifests/images.csv` & `config/dataset.yaml` preserving `image_id`, `category_id`, `size_microns`), `extract_exif_metadata` (`ISOSpeedRatings` / `0x8827` / `PhotographicSensitivity` support; `GPSAltitude` ignored for `camera_height`), `extract_acquisition_metadata`.
- **M1.2 & M1.3 Geometry & Single-Warp Cropping:**
  - `src/crosshair_detector.py` & `src/boundary_detector.py`: two-pass multi-scale detection of the four blue `+` corner marks (`crosshair_max_dim=1024`, fallback `2048`).
  - `src/geometry.py`: orientation-independent `validate_quad_geometry` (`QuadValidationResult`, `is_quad_convex`, min edge `20.0 px`, max opposite-edge ratio `1.65`, area bounds, angle `[72°, 108°]`, `max_homography_cond=1e6`), `compute_homography_matrix` (runs `cv2.getPerspectiveTransform` with `float32` for OpenCV 5.1 compatibility, casts result to `float64`), `perspective_crop_with_homography` (single warp).
  - `src/cropper.py`: `CropOutput` and `crop_with_metadata` tracking **unexpanded** `detected_corners`, `safe_margin_fraction` (`0.015`) `expanded_corners`, `homography`, `quad_validation`, `perspective_valid`, `cropping_complete`, and `margin_clipped`. Legacy `crop_from_detection` delegates here cleanly.
- **M1.4 Physical Calibration (`src/calibration.py`):**
  - Projects the **unexpanded** `detected_corners` `[TL, TR, BR, BL]` through `H` so `safe_margin_fraction` padding never inflates physical scale estimates.
  - Orientation-aware span calculation: `portrait` (`7 in × 9 in`) if `grid_px_h >= grid_px_w`, else `landscape` (`9 in × 7 in`).
  - Equations: $\text{PPI}_x = \frac{\text{grid\_px\_w}}{\text{inches}_x}$, $\text{PPI}_y = \frac{\text{grid\_px\_h}}{\text{inches}_y}$, $\text{PPI} = \frac{1}{2}(\text{PPI}_x + \text{PPI}_y)$, $\mu\text{m/px} = \frac{25400}{\text{PPI}}$.
  - Includes `undistort_with_intrinsics(image, camera_matrix, dist_coeffs)` extension hook (returns `(image, False)` until checkerboard calibration parameters are supplied).
  - Emits `low_spatial_resolution_53um_below_nyquist_2px` when `53.0 / mpp < 2.0` (`warn_on_low_resolution=True`).
  - Writes atomic UTF-8 JSON (`dataset/calibration/calibration.json`) with top-level + nested `summary` and per-image `images[]`.
- **M1.5 Quality Assessment (`src/quality/` & `src/quality_control.py`):**
  - `blur.py`: `assess_blur` (`laplacian_variance`, `gradient_sharpness`, `is_blurry`).
  - `exposure.py`: `assess_exposure` (`brightness`, `contrast_std`, `underexposed_fraction`, `overexposed_fraction`, exposure/contrast flags).
  - `image_quality.py` & `quality_control.py`: `assess_image_quality` & `ImageQualityReport` unify blur, exposure, contrast, aspect ratio (`1.05..1.55`), `min_sand_fraction` (`0.035`), and `max_near_white_fraction` (`0.85`).
  - **Backward-Compatibility Pattern:** Bare `Settings()` defaults `OutputOptionsConfig.save_structured_debug=False` and `QualityConfig` gate booleans (`blur_detection`, `exposure_detection`, `contrast_detection`) to `False` so legacy synthetic unit tests (which construct flat two-tone crops with `Settings()`) pass unchanged, while `config/settings.yaml` enables all gates (`true`) and `assess_image_quality(cfg=None)` loads `config/settings.yaml`.
- **M1.6 Orchestration & CLI (`src/batch_processor.py`, `src/main.py`, `src/models.py`):**
  - `ProcessingRecord` extended with all Module 1 fields (`image_id`, EXIF, homography/calibration, blur/exposure/contrast, structured debug paths).
  - `run_stage` & `--module {all,acquisition,geometry,calibration,quality}`, `--dry-run`, `--category`, `--limit`, `--save-debug-all`.
  - Produces `dataset/processed/`, `dataset/review/`, `dataset/calibration/calibration.json`, `dataset/manifests/preprocessing_manifest.csv` (`47` columns), `outputs/reports/{summary.json,results.csv}`, and `outputs/debug/{marker_detection,perspective,quality}/`.

---

## 4. Measured Module 1 Dataset Results (`Raw Images/`, n = 259)

- **Batch Outcome:** `259` total → **`257` processed**, **`2` review**, **`0` errors**.
- **Two Review Cases (both in `106 M`):**
  1. `106 M/IMG20261028151631.jpg`: empty `7×9` grid sheet; top two marks missed onto grid intersections (`1677×1208`, `sand_fraction=0.022`) → flagged `invalid_perspective, no_sand_detected`.
  2. `106 M/IMG20261028152241.jpg`: finger occluding top-left blue `+` mark (`peaks=0`) → flagged `detection_failed, crop_failed`.
- **Physical Calibration (`258/259` calibrated, `1` failed):**
  - `mean_pixels_per_inch`: **`370.4172`** (`min: 174.0863`, `max: 400.4013`)
  - `mean_microns_per_pixel`: **`68.8317`** (`min: 63.4364`, `max: 145.9047`)
  - `warning_count`: **`258`** (all calibrated images trigger `low_spatial_resolution_53um_below_nyquist_2px`).
- **Empirical Quality Ranges (`257` accepted crops):**
  - `laplacian_variance`: `19.08 – 199.44` (configured min `8.0`)
  - `contrast_std`: `22.84 – 30.23` (configured min `8.0`)
  - `brightness`: `161.45 – 190.16` (configured `40.0 – 235.0`)
  - `underexposed_fraction`: `<= 0.0064` (max `0.50`)
  - `overexposed_fraction`: `0.0` (max `0.50`)

---

## 5. Artifact & File Inventory

- **Documentation & Memory Files (root):**
  - `README.md` — full user & technical documentation for Module 0 + Module 1.
  - `CONTEXT.md` — this architecture/context handoff file.
  - `session.md` — active session state & decisions.
  - `log.md` — append-only chronological execution log.
- **Module 0 Derived Artifacts:**
  - `dataset/manifests/images.csv`, `categories.csv`, `dataset_summary.json`, `validation_report.json`
  - `dataset/manifests/charts/category_distribution.png`, `split_distribution.png`
  - `dataset/splits/train.csv`, `validation.csv`, `test.csv`
  - `dataset/duplicates/duplicate_report.csv`
- **Module 1 Derived Artifacts:**
  - `dataset/processed/<category>/<filename>` (`257` crops)
  - `dataset/review/<category>/<filename>` (`2` originals in `106 M`)
  - `dataset/calibration/calibration.json` (`259` records + aggregate summary)
  - `dataset/manifests/preprocessing_manifest.csv` (`259` rows × `47` columns)
  - `outputs/reports/summary.json`, `outputs/reports/results.csv`
  - `outputs/debug/{marker_detection,perspective,quality}/<category>/<filename>`
- **Module 2 Package & Config (`config/enhancement.yaml`, `src/enhancement/`):**
  - Built jointly via **OpenCode (`opencode/deepseek-v4.1-flash-free`)** (`illumination.py`, `denoising.py`, `contrast.py` + 64 tests) and **Antigravity (`gemini-4-hydrogen`)** (`config.py`, `models.py`, `image_io.py`, `grid_detection.py`, `grid_suppression.py`, `normalization.py`, `metrics.py`, `quality.py`, `visualization.py`, `pipeline.py`, `__main__.py`, `__init__.py` + 15 tests).
  - **Key Tuned Decisions:** `safe_margin_fraction=0.015` geometry-prior alignment (keeps all `10` H + `8` V grid rulings within `[-9, +11] px` across crops), perpendicular `cv2.dilate` orientation, `soft_strength=0.90` + 1 px collar feathering, `particle_protection_sat_diff=20.0`, 0.25x/0.5x background convolution speedups, `.jpg` (`Q=95`) intermediates, and lossless `--resume`.
- **Module 2 Derived Artifacts (`257/257` accepted, `0` review, `0` rejected, `0` errors):**
  - `dataset/enhanced/<category>/<filename>` (`257` segmentation-ready images, exact `(H, W)` preserved)
  - `dataset/enhanced/intermediate/{minimal_enhanced,illumination,denoised,contrast,contrast_gray}/`
  - `dataset/enhanced/grid_masks/<category>/*_{grid_mask,grid_h,grid_v}.png`
  - `dataset/enhanced/comparison/<category>/*_comparison.png` (2×4 sheets)
  - `dataset/enhanced/manifests/enhancement_manifest.csv` (`257` rows × `37` columns)
  - `outputs/reports/module2/{summary.json,category_summary.json,quality_report.csv,grid_detection_report.csv}`
  - `outputs/debug/module2/{comparisons/category_*_comparison.png,grid_detection/,grid_masks/,suppression/}`
- **Measured Module 2 Results (`dataset/processed/`, n = 257):**
  - `horizontal_lines=10`, `vertical_lines=8` on `257/257` crops; `grid_confidence`: mean `0.9998` (`0.9917–1.0000`).
  - `grid_coverage`: mean `5.79%` (`5.23%–6.84%`); `percent_image_modified`: mean `5.50%` (`5.12%–6.51%`); `grid_line_residual_intensity`: mean `0.1388` (`0.0782–0.1963`).
  - `edge_preservation_score=1.0000`, `gradient_magnitude_retention=1.0000`, `laplacian_variance_retention=1.0000`, `local_contrast_retention` mean `0.9147` (`0.8452–0.9624`), `non_grid_ssim` mean `0.9995` (`0.9991–0.9998`).
  - `dimensions_retained=True`, `calibration_preserved=True`, `no_corruption=True` across `257/257` crops.
- **Tests (`195` pytest total / `180` unittest-discoverable):**
  - Module 0 + 1 (`116` tests): `test_crosshair_detector.py` (24), `test_dataset_manager.py` (40), `test_module1_acquisition.py` (7), `test_module1_geometry_calibration.py` (20), `test_module1_quality.py` (22), `test_module1_pipeline_cli.py` (3).
  - Module 2 (`79` tests): `test_module2_config.py` (15), `test_module2_illumination.py` (15), `test_module2_denoising.py` (16), `test_module2_contrast.py` (18), `test_module2_grid_detection.py` (3), `test_module2_grid_suppression.py` (6), `test_module2_quality.py` (3), `test_module2_pipeline.py` (3).

---

## 6. Quick Verification & Next-Module Entry Commands

```powershell
# Verify test suites
py -m pytest -q
py -m unittest discover -s tests -q

# Re-verify Module 0 integrity (read-only on Raw Images/)
py -m src.dataset_manager validate

# Run Module 1 or Module 2
py -m src.main
py -m src.enhancement --resume --workers 4
```

### Readiness for Module 3+
- All `257` enhanced outputs (`dataset/enhanced/<category>/<filename>`) and pre-suppression minimal-enhanced copies (`dataset/enhanced/intermediate/minimal_enhanced/`) have paired per-image scale (`pixels_per_inch`, `microns_per_pixel`), grid masks (`dataset/enhanced/grid_masks/`), quality metrics (`enhancement_manifest.csv`, `quality_report.csv`), and Module 0 splits (`dataset/splits/*.csv`).
- Before designing Module 3 segmentation / feature extraction / classification, account for:
  1. Coarse `~68.83 µm/px` spatial sampling relative to the finest sieves (`53 µm`, `75 µm`, `106 µm`) — enhancement did not and cannot add sub-pixel resolution `< 1 px`.
  2. Split independence limitation (`capture_session_id=None`) when evaluating generalization.
  3. Residual faint dotted grid-intersection stubs (`residual ~0.139`) outside protected particles; `grid_mask` is saved per image for downstream masking if desired.
