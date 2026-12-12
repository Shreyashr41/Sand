# SandVision / Sand Incubin — Dataset Management, Module 1 Calibration & Module 2 Enhancement

This repository implements the foundational non-destructive data, geometric calibration, and image-enhancement pipelines for **SandVision**:

- **Module 0 — Dataset Management, Validation & Configuration** (`src/dataset_manager/`): scans `Raw Images/`, validates the dataset, detects duplicates for review, builds manifests/reports/charts, and creates reproducible group-aware train/validation/test splits.
- **Module 1 — Image Acquisition, Geometric Preprocessing & Camera Calibration** (`src/` + `config/settings.yaml`): extracts EXIF metadata and links Module 0 `image_id`s, detects the four blue `+` corner marks on the physical `7×9` (1 in × 1 in cell) grid, validates quad geometry, performs single-warp perspective correction, calibrates pixel-to-millimetre/micron scale (`PPI` and `µm/px`), evaluates blur/exposure/contrast/sand-presence quality gates, and writes standardized outputs, calibration JSON, manifest CSV, and structured debug overlays.
- **Module 2 — Image Enhancement, Background Normalization & Grid Suppression** (`src/enhancement/` + `config/enhancement.yaml`): transforms the `257` accepted Module 1 crops into illumination-normalized, conservatively denoised, contrast-enhanced, and grid-suppressed segmentation-ready outputs while protecting sand particles crossing grid rulings and preserving physical scale calibration and exact pixel dimensions.

## Data safety (strict)

- Original photos in `Raw Images/` are treated as **read-only**. No code modifies, deletes, renames, or moves files in `Raw Images/`.
- `Mix/` and `All photos sand/` are **completely excluded and untouched**. They are never scanned, copied, modified, or referenced by Module 0, Module 1, or Module 2 outputs.
- Module 0 writes only derived artifacts under `dataset/manifests/`, `dataset/splits/`, and `dataset/duplicates/`.
- Module 1 writes only derived crops, manifests, calibration metadata, and reports under `dataset/processed/`, `dataset/review/`, `dataset/calibration/`, `dataset/manifests/`, and `outputs/`.
- Module 2 reads `dataset/processed/`, `dataset/calibration/calibration.json`, and `dataset/manifests/preprocessing_manifest.csv` strictly **read-only**, and writes only derived artifacts under `dataset/enhanced/`, `outputs/reports/module2/`, and `outputs/debug/module2/`.
- Duplicate detection is **review-only**: duplicates are reported in CSV/manifests but never auto-deleted or auto-merged.
- Absent camera metadata (`camera_height`, `capture_session_id`) is preserved as `None`/`null` and never fabricated.

## Repository structure

```text
.
├── Raw Images/                  # Source dataset (READ-ONLY). Category folders like "53 M", "75 M", ...
├── Mix/                         # EXCLUDED / UNTOUCHED (not used)
├── All photos sand/             # EXCLUDED / UNTOUCHED (not used)
├── config/
│   ├── dataset.yaml             # Module 0 dataset config (categories, outputs, validation, splitting, duplicates)
│   ├── settings.yaml            # Module 1 acquisition, 7x9 geometry, calibration, quality, and output config
│   └── enhancement.yaml         # Module 2 illumination, denoising, contrast, grid detection/suppression, and QC config
├── src/
│   ├── __init__.py
│   ├── main.py                  # Module 1 CLI entry point (--module {all,acquisition,geometry,calibration,quality})
│   ├── batch_processor.py       # Module 1 batch orchestration, manifests, calibration JSON, debug overlays
│   ├── config.py                # Module 1 typed settings loader (Settings + sub-configs)
│   ├── models.py                # Module 1 shared dataclasses (ProcessingRecord, DetectionResult, ...)
│   ├── image_loader.py          # Safe image discovery & loading (OpenCV + Pillow fallback, .webp support)
│   ├── acquisition/             # Module 1.1: Image acquisition, EXIF metadata, Module 0 ID linking
│   │   ├── __init__.py
│   │   ├── camera_metadata.py   # EXIF parsing & read-only Module 0 manifest/category association
│   │   └── image_reader.py      # ImageFrame, ImageSource interface, DirectoryImageSource
│   ├── crosshair_detector.py    # Multi-scale 7x9 blue "+" crosshair detector
│   ├── boundary_detector.py     # Grid boundary detection facade
│   ├── geometry.py              # Module 1.2: Quad validation, float64 homography, single-warp perspective crop
│   ├── cropper.py               # Module 1.3: CropOutput & single-warp 7x9 cropping with metadata
│   ├── calibration.py           # Module 1.4: Physical 7x9 calibration (PPI, µm/px, intrinsics hook, calibration.json)
│   ├── image_validator.py       # Decoded-image validation helpers
│   ├── quality/                 # Module 1.5: Modular image quality gates
│   │   ├── __init__.py
│   │   ├── blur.py              # Laplacian variance & gradient sharpness metrics
│   │   ├── exposure.py          # Brightness, contrast std, under/overexposed fractions
│   │   └── image_quality.py     # Unified ImageQualityReport & assess_image_quality gate
│   ├── quality_control.py       # Backward-compatible QC facade delegating to src/quality/
│   ├── enhancement/             # Module 2 package (M2.1–M2.9)
│   │   ├── __init__.py          # Public exports
│   │   ├── __main__.py          # Module 2 CLI (python -m src.enhancement)
│   │   ├── config.py            # EnhancementSettings & sub-configs synced with config/enhancement.yaml
│   │   ├── models.py            # Module 2 typed dataclasses (NormalizedImageBundle, EnhancementRecord, ...)
│   │   ├── image_io.py          # Read-only M1/M0 crop discovery & atomic CSV/JSON/image writes
│   │   ├── illumination.py      # M2.2: Dark-excluded flat-field illumination normalization
│   │   ├── denoising.py         # M2.3: Edge-preserving denoising (bilateral, gaussian, median, nlm, none)
│   │   ├── contrast.py          # M2.4: Luminance-aware LAB contrast enhancement
│   │   ├── grid_detection.py    # M2.5: 1D morphology + Hough + projection + 7x9 prior + particle protection
│   │   ├── grid_suppression.py  # M2.6: Soft grid suppression with cross-line gradient & grain protection
│   │   ├── normalization.py     # M2.7: 7-representation NormalizedImageBundle builder
│   │   ├── metrics.py           # M2.8: Grid residual & non-grid detail/SSIM preservation metrics
│   │   ├── quality.py           # M2.8: Accepted / review / rejected integrity gates
│   │   ├── visualization.py     # Per-image 2x4 sheets & category comparison sheets
│   │   └── pipeline.py          # Parallel checkpointed batch runner & lossless --resume
│   └── dataset_manager/         # Module 0 package
│       ├── __init__.py          # Public package exports
│       ├── __main__.py          # Module 0 CLI (scan/validate/duplicates/manifest/split/report/all)
│       ├── config.py            # Config loading + validation
│       ├── scanner.py           # Raw Images scanner (excludes Mix/All photos sand)
│       ├── metadata.py          # Image metadata extraction
│       ├── validator.py         # Dataset validation checks
│       ├── duplicate.py         # SHA-256 exact + perceptual-hash near-duplicate detection
│       ├── splitter.py          # Reproducible group-aware train/val/test splitting
│       └── reporter.py          # Manifest CSV/JSON writing, summary report + charts
├── dataset/
│   ├── manifests/               # Module 0 manifests/charts + Module 1 preprocessing_manifest.csv
│   ├── splits/                  # Module 0 outputs: train.csv, validation.csv, test.csv
│   ├── duplicates/              # Module 0 outputs: duplicate_report.csv
│   ├── calibration/             # Module 1 outputs: calibration.json
│   ├── processed/               # Module 1 accepted 7x9 rectified crops (257 crops, READ-ONLY to M2)
│   ├── review/                  # Module 1 flagged originals/cases (2 in 106 M)
│   └── enhanced/                # Module 2 segmentation-ready outputs, grid_masks/, intermediate/, comparison/, manifests/
├── outputs/
│   ├── reports/                 # Module 1 reports + module2/ (summary.json, category_summary.json, CSVs)
│   └── debug/                   # Module 1 marker/perspective/quality + module2/ (comparisons/, grid_detection/, grid_masks/, suppression/)
├── tests/                       # 195 automated pytest tests (Module 0 + Module 1 + Module 2)
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.13+ (developed/tested on this workstation with Python 3.15 via the `py` launcher).
- Python packages: see `requirements.txt` (`opencv-python`, `numpy`, `PyYAML`, `Pillow`, `pandas`, `matplotlib`, `ImageHash`, `pytest`).

## Installation

```powershell
py -m pip install -r requirements.txt
```

## Configuration

### Module 0 — `config/dataset.yaml`

Controls the dataset-management pipeline:

- `project_name` / `dataset_version` — project identifier and dataset version.
- `raw_images_dir` — source directory (must point to `Raw Images`).
- `excluded_dirs` — directories never scanned (must include `Mix` and `All photos sand`).
- `categories[]` — per-class entries with `id`, `name`, and `size_microns` (IDs `0`–`8`).
- `supported_extensions` — accepted image file extensions (e.g. `.jpg`, `.jpeg`, `.png`, `.webp`).
- `grid` — expected capture grid (`rows`, `columns`, `cell_width_inches`, `cell_height_inches`).
- `outputs.*` — derived artifact locations: `processed_dir`, `review_dir`, `manifests_dir`, `splits_dir`, `duplicates_dir`, `preprocessing_report`.
- `validation.*` — min/max dimensions, aspect-ratio bounds, allowed channels, minimum file size.
- `duplicates.*` — exact-hash + perceptual-hash settings (`phash_size`, `max_hamming_distance`).
- `splitting.*` — `train_ratio`, `val_ratio`, `test_ratio`, `random_seed`.

### Module 1 — `config/settings.yaml`

Controls acquisition, geometry, physical calibration, quality gates, and structured outputs:

- `dataset_config_path` — points to `config/dataset.yaml` for read-only Module 0 manifest/category association.
- `acquisition.*` — supported image extensions (`.jpg`, `.jpeg`, `.png`, `.webp`) and `exif_transpose` flag.
- `grid.*` — physical `7×9` grid dimensions (`columns: 7`, `rows: 9`, `cell_width_mm: 25.4`, `cell_height_mm: 25.4`, `physical_width_mm: 177.8`, `physical_height_mm: 228.6`).
- `geometry.*` — `perspective_correction`, `subpixel_refinement`, `preserve_aspect_ratio`, `reference_aspect_ratio` (`0.7778`), `min_edge_length_px`, `max_opposite_edge_ratio`, `max_homography_cond`.
- `calibration.*` — `enabled`, `warn_on_low_resolution`, `min_recommended_pixels_per_smallest_particle` (`2.0`), `max_nonuniform_scaling_fraction` (`0.08`), `min_valid_ppi`, `max_valid_ppi`.
- `quality.*` — modular gate toggles (`blur_detection`, `exposure_detection`, `contrast_detection`) and data-driven thresholds (`min_laplacian_variance: 8.0`, `min_brightness: 40.0`, `max_brightness: 235.0`, `min_contrast_std: 8.0`, under/over-exposure thresholds and max fractions), alongside `min_sand_fraction: 0.035`, `max_near_white_fraction: 0.85`, and `qc_min_aspect_ratio`/`qc_max_aspect_ratio`.
- `output.*` — `save_debug_images`, `save_structured_debug`, `save_calibration_metadata`, `preserve_originals`, `calibration_dir`, `manifests_dir`.

### Module 2 — `config/enhancement.yaml`

Controls enhancement, grid detection/suppression, standardized bundles, quality gates, encoding, and checkpointed batching:

- `paths.*` — read-only Module 1/0 inputs (`processed_dir`, `calibration_json`, `preprocessing_manifest`, `dataset_config_path`) and Module 2 outputs (`enhanced_dir`, `grid_masks_dir`, `intermediate_dir`, `comparison_dir`, `manifests_dir`, `reports_dir`, `debug_dir`).
- `input.*` — `supported_formats`, `require_calibration: true`, `allow_warning_calibration: true`, `preserve_dimensions: true`.
- `illumination.*` — `method: "gaussian"`, `gaussian_sigma: 95.0`, `target_background_level: 195.0`, `dark_exclusion_percentile: 35.0` (with `morphological`, `clahe_l`, `none` options).
- `denoising.*` — `method: "bilateral"`, `bilateral_d: 5`, `bilateral_sigma_color: 18.0`, `bilateral_sigma_space: 18.0` (with `gaussian`, `median`, `nlm`, `none` options).
- `contrast.*` — `method: "clahe"`, `clahe_clip_limit: 1.35`, `clahe_tile_grid_size: [8, 8]`, `lab_l_weight: 0.65`, `preserve_color: true`, `produce_grayscale: true`.
- `grid_detection.*` — `expected_columns: 7`, `expected_rows: 9`, `safe_margin_fraction: 0.015`, `morph_kernel_length_px: 161`, `blackhat_threshold: 14.0`, `hough_threshold: 120`, `projection_search_window_px: 26`, `line_half_width_px: 4`, `mask_dilate_px: 1`, `particle_protection_sat_diff: 20.0`, `particle_protection_min_dark_drop: 18.0`, `particle_blob_min_width_px: 16`.
- `grid_suppression.*` — `method: "soft_suppression"`, `soft_strength: 0.90`, `local_bg_band_px: 8`, `protect_particles: true`, `particle_edge_grad_threshold: 26.0`, `preserve_minimal_enhanced: true`.
- `quality.*` — `min_edge_preservation: 0.72`, `min_gradient_retention: 0.70`, `min_contrast_retention: 0.65`, `min_laplacian_retention: 0.55`, `min_grid_confidence: 0.35`, `max_modified_fraction: 0.12`, `min_non_grid_ssim: 0.80`.
- `encoding.*` & `batch.*` — `jpeg_quality: 95`, `mask_format: ".png"`, `intermediate_format: ".jpg"`, `checkpoint_every: 20`, `resume_skip_existing: false`.

## Module 0 CLI usage

Run from the repository root. The scan is restricted to configured `Raw Images` categories and always excludes `Mix/` and `All photos sand/`.

```powershell
# Full Module 0 pipeline (scan -> metadata/duplicates -> validate -> split -> manifests/report)
py -m src.dataset_manager all

# Individual steps
py -m src.dataset_manager scan
py -m src.dataset_manager validate
py -m src.dataset_manager duplicates
py -m src.dataset_manager manifest
py -m src.dataset_manager split
py -m src.dataset_manager report

# Optional: use a different config
py -m src.dataset_manager all --config config/dataset.yaml
```

### Module 0 outputs / manifest explanation

- `dataset/manifests/images.csv` — one row per supported image with metadata (relative path, category/id/size, dimensions, file size, timestamps, hashes, duplicate/review flags, split assignment, validation status/issues).
- `dataset/manifests/categories.csv` — per-category counts (total/valid/invalid) and configured class metadata.
- `dataset/manifests/dataset_summary.json` — machine-readable dataset summary (totals, per-category counts, resolution distribution, duplicate counts, split distribution, validation status, warnings/limitation notes).
- `dataset/manifests/validation_report.json` — full validation report including per-image issues/warnings and dataset status.
- `dataset/manifests/charts/category_distribution.png` — category count chart.
- `dataset/manifests/charts/split_distribution.png` — train/validation/test distribution chart.
- `dataset/duplicates/duplicate_report.csv` — duplicate pairs/groups for manual review (no files changed).
- `dataset/splits/train.csv`, `dataset/splits/validation.csv`, `dataset/splits/test.csv` — reproducible split assignments.

### Current dataset snapshot (`Raw Images/`, seed 42, 256-bit pHash)

- **259 images** across 9 categories (24 / 34 / 45 / 36 / 33 / 11 / 30 / 30 / 16), all valid; 0 invalid, 0 missing categories.
- **Duplicates:** 0 exact SHA-256 pairs; 288 near-duplicate pairs (140 flagged images) reported for review only — no source files changed.
- **Split:** train 178 / validation 39 / test 42 (0 excluded) over 163 leakage-aware groups.
- **Limitation:** `capture_session_id` is unavailable (null) for all images, so grouping clusters only exact/near-duplicates and does **not** guarantee independent physical-sample/session separation across splits.

## Module 0 methodology

### Validation (non-destructive)

The validator checks:

1. Folder/category name matches configured dataset classes.
2. File extension is supported.
3. Image can be opened/decoded.
4. Image is not corrupted / unreadable.
5. Width/height metadata is present and above minimum.
6. File size is above minimum (not empty/trivially small).
7. Duplicate review flags are attached (from duplicate detection).
8. No missing expected categories; unknown folders under `Raw Images/` are reported.
9. Dataset-level status/issue counts are summarized; suspicious/unreadable cases are flagged for review (not deleted).

Validation never modifies source images. Suspicious images are recorded in manifests/reports for manual review.

### Duplicate detection (review-only)

- **Exact duplicates:** SHA-256 content hash.
- **Near duplicates:** perceptual hash (pHash) with configurable Hamming-distance threshold.
- Duplicates are grouped/reported for review in `dataset/duplicates/duplicate_report.csv` and reflected in manifest fields.
- **No source file is ever deleted, moved, renamed, or auto-merged by duplicate detection.**

### Dataset splitting (reproducible, group-aware)

- Reproducible split with configured seed (default 42) and target ratios (default 70/15/15).
- Stratified by class where possible.
- Group-aware: exact/near-duplicate groups are kept in the same split to reduce leakage.
- Invalid images are excluded from train/validation/test and counted as `excluded`.

**Limitation (explicit):** when `capture_session_id` metadata is unavailable (null for current images), grouping falls back to duplicate clusters plus deterministic per-image grouping. This reduces duplicate leakage but does **not** guarantee independent physical-sample/session separation across splits.

## Module 1 — Image Acquisition, Geometric Preprocessing & Camera Calibration

Module 1 reads only `Raw Images/` (optionally cross-referencing Module 0 manifests read-only) and writes derived crops, calibration data, manifests, reports, and structured debug visuals without modifying source images.

### Architecture (M1.1–M1.6)

1. **M1.1 — Image Acquisition (`src/acquisition/`):**
   - `ImageSource` & `DirectoryImageSource` (`src/acquisition/image_reader.py`) yield `ImageFrame` objects across configured categories (`53 M`–`1700 M`), using `image_loader.py` (OpenCV + Pillow decode fallback for `.jpg`/`.jpeg`/`.png`/`.webp`).
   - `extract_acquisition_metadata` (`src/acquisition/camera_metadata.py`) extracts EXIF metadata (`camera_model`, `camera_lens`, `capture_timestamp`, `exposure_time`, `iso`, `image_width`, `image_height`) and associates Module 0 `image_id`, `category_id`, and `size_microns` via read-only lookup of `dataset/manifests/images.csv` and `config/dataset.yaml`. Missing physical metadata (`camera_height`, `capture_session_id`) remains `None`.
2. **M1.2 & M1.3 — Quad Geometry Validation & Single-Warp Cropping (`src/geometry.py`, `src/cropper.py`):**
   - `crosshair_detector.py` / `boundary_detector.py` locate the four blue `+` corner marks of the `7×9` grid.
   - `validate_quad_geometry` checks vertex finiteness, strict convexity (`is_quad_convex`), minimum edge length, opposite-edge ratio, area bounds, interior angles, and homography condition number $\kappa(H)$ (`max_homography_cond`).
   - `perspective_crop_with_homography` & `crop_with_metadata` compute a `float64` homography `H` (`compute_homography_matrix`), expand by `safe_margin_fraction` (`0.015`) only for crop framing so the `+` corner marks stay visible, and execute a **single perspective warp** (`cv2.warpPerspective`).
3. **M1.4 — Physical `7×9` Grid Calibration (`src/calibration.py`):**
   - Projects the **unexpanded** `detected_corners` `[TL, TR, BR, BL]` through the warp homography `H` (`cv2.perspectiveTransform`), so `safe_margin_fraction` crop padding never inflates or biases the physical scale estimate.
   - Computes rectified grid spans `grid_px_w` and `grid_px_h` and detects orientation (`portrait`: $7\text{ in} \times 9\text{ in}$, `landscape`: $9\text{ in} \times 7\text{ in}$; $1\text{ in} = 25.4\text{ mm}$, physical sheet $177.8\text{ mm} \times 228.6\text{ mm}$):
     - $\text{PPI}_x = \frac{\text{grid\_px\_w}}{\text{inches}_x}$, $\text{PPI}_y = \frac{\text{grid\_px\_h}}{\text{inches}_y}$, $\text{PPI} = \frac{1}{2}(\text{PPI}_x + \text{PPI}_y)$
     - $\text{pixels/mm}_x = \frac{\text{PPI}_x}{25.4}$, $\text{pixels/mm}_y = \frac{\text{PPI}_y}{25.4}$
     - $\mu\text{m/px} = \frac{25400}{\text{PPI}}$ (and per-axis $\frac{25400}{\text{PPI}_x}, \frac{25400}{\text{PPI}_y}$)
     - $\text{nonuniform\_scaling\_fraction} = \frac{|\text{PPI}_x - \text{PPI}_y|}{\max(\text{PPI}_x, \text{PPI}_y)}$
     - $\text{pixels\_per\_smallest\_particle} = \frac{53.0\ \mu\text{m}}{\mu\text{m/px}}$
   - Provides `undistort_with_intrinsics` as a clean extension hook when camera intrinsics (`camera_matrix`, `dist_coeffs`) become available.
4. **M1.5 — Modular Quality Control (`src/quality/` & `src/quality_control.py`):**
   - `blur.py`: Laplacian variance (`laplacian_variance`) and Sobel gradient sharpness (`gradient_sharpness`).
   - `exposure.py`: mean brightness, `contrast_std`, `underexposed_fraction` (`< 35`), and `overexposed_fraction` (`> 245`).
   - `image_quality.py` & `quality_control.py`: combine blur/exposure/contrast gates with grid aspect-ratio, `sand_fraction`, and `near_white_fraction` checks into `ImageQualityReport` / `QualityReport`.
5. **M1.6 — Standardized Outputs, Manifests & Debug Visuals (`src/batch_processor.py`, `src/main.py`):**
   - Persists accepted crops (`dataset/processed/<category>/<filename>`), review originals (`dataset/review/<category>/<filename>`), `dataset/calibration/calibration.json`, `dataset/manifests/preprocessing_manifest.csv` (`47` columns), `outputs/reports/{summary.json,results.csv}`, and structured debug overlays under `outputs/debug/{marker_detection,perspective,quality}/`.

### Module 1 CLI usage

```powershell
# Full Module 1 pipeline across all configured Raw Images categories
py -m src.main

# Run a specific Module 1 stage only
py -m src.main --module acquisition
py -m src.main --module geometry
py -m src.main --module calibration
py -m src.main --module quality

# Dry-run preview (no files written)
py -m src.main --dry-run --limit 10

# Filter categories and write structured debug overlays for all images
py -m src.main --category "106 M" --save-debug-all
py -m src.main --config config/settings.yaml --category "53 M,75 M"
```

### Module 1 outputs

- `dataset/processed/<category>/<filename>` — accepted perspective-corrected `7×9` crops (original filename preserved).
- `dataset/review/<category>/<filename>` — source images routed for manual review (`detection_failed`, `no_sand_detected`, quality/perspective failure).
- `dataset/calibration/calibration.json` — aggregate calibration statistics (`summary`) plus per-image grid dimensions, `detected_corners`, `homography.matrix` / `cond`, `PPI`, `µm/px`, warnings, and quality metadata.
- `dataset/manifests/preprocessing_manifest.csv` — 47-column per-image manifest linking Module 0 `image_id` / `category_id` / `size_microns`, EXIF metadata, geometry/homography status, calibration metrics, quality metrics, and debug paths.
- `outputs/reports/summary.json` & `outputs/reports/results.csv` — full Module 1 batch run reports.
- `outputs/debug/marker_detection/<category>/<filename>` — detected crosshair peaks, quad overlay, confidence, and pass/radius diagnostics.
- `outputs/debug/perspective/<category>/<filename>` — rectified crop with projected unexpanded `7×9` grid boundary overlay and `PPI` / `µm/px` / `cond(H)` annotations.
- `outputs/debug/quality/<category>/<filename>` — quality-gate metrics banner (`lap_var`, `grad`, `brightness`, `contrast_std`, `sand_frac`, reasons).

### Current Module 1 dataset snapshot (`Raw Images/`, n = 259)

- **Processing outcome:** `259` total → **`257` processed**, **`2` review** (`0` errors). All 8 non-`106 M` classes achieved `100%` accepted crops; `106 M` had `43` processed and `2` flagged for review (`IMG20261028151631.jpg` empty sheet `no_sand_detected` + `invalid_perspective`; `IMG20261028152241.jpg` finger occluding top-left `+` mark → `detection_failed;crop_failed`).
- **EXIF metadata:** `OPPO K13 5G` (`3072×4096`, `OPPO K13 5G back camera 27mm f/1.8`, `exposure_time=0.01s`, `ISO 160–250`); `camera_height` and `capture_session_id` remain `null` (not present in EXIF).
- **Physical calibration:** `258/259` calibrated (`1` failed on `IMG20261028152241.jpg`):
  - `pixels_per_inch`: mean **`370.42 PPI`** (range `174.09 – 400.40 PPI`)
  - `microns_per_pixel`: mean **`68.83 µm/px`** (range `63.44 – 145.90 µm/px`)
- **Measured quality distributions (`257` accepted crops):** `laplacian_variance` `19.08 – 199.44`, `contrast_std` `22.84 – 30.23`, `brightness` `161.45 – 190.16`, `underexposed_fraction` `<= 0.0064`, `overexposed_fraction` `0.0`.

### Honest spatial-resolution & scope limitations

- **Sub-Nyquist `53 µm` sampling warning (`low_spatial_resolution_53um_below_nyquist_2px`):** At `63.44 – 145.90 µm/px`, a `53 µm` particle spans roughly `0.36 – 0.84 px` (below the recommended `2.0 px` Nyquist criterion). All `258` calibrated images therefore carry `calibration_status: "warning"` and `low_resolution_warning: true`. Do **not** claim single-grain micron-level resolution for fine sand fractions under current smartphone camera distance/optics without higher-magnification capture and experimental validation.
- **No camera intrinsics yet:** Lens radial/tangential distortion parameters (`camera_matrix`, `dist_coeffs`) were not measured on this dataset; `intrinsic_undistortion_applied` is `false` until checkerboard calibration parameters are supplied to `undistort_with_intrinsics`.
- **Module scope boundary:** Module 1 stops at geometrically rectified, calibrated crops and quality metadata.

## Module 2 — Image Enhancement, Background Normalization & Grid Suppression

Module 2 reads only `dataset/processed/` (`257` accepted Module 1 crops), `dataset/calibration/calibration.json`, and `dataset/manifests/preprocessing_manifest.csv` (strictly read-only) and produces standardized enhancement representations, grid masks, quantitative preservation metrics, and visual comparisons without modifying pixel dimensions or physical scale metadata.

### Architecture (M2.1–M2.9)

1. **M2.1 — Input Discovery & Calibration Linking (`src/enhancement/image_io.py`, `src/enhancement/models.py`):**
   - `discover_processed_inputs` links every `dataset/processed/<category>/<filename>` crop to Module 0 `image_id`/`category_id`/`size_microns` and Module 1 `pixels_per_inch`, `microns_per_pixel`, `orientation`, `detected_corners`, and `homography_matrix`, validating accepted status without altering source crops.
2. **M2.2 — Illumination Normalization (`src/enhancement/illumination.py`):**
   - `normalize_illumination` / `compare_illumination_methods` (`gaussian` default, `morphological`, `clahe_l`, `none`). Estimates uneven corner shading and vignetting via dark-excluded normalized Gaussian convolution (`0.25×` downsampled background field for images `>= 512 px`) so sand grains are excluded from the paper background estimate, then applies bounded flat-field luminance gain with soft highlight shoulder compression.
3. **M2.3 — Conservative Denoising (`src/enhancement/denoising.py`):**
   - `denoise_image` / `compare_denoising_methods` (`bilateral` default with `d=5, sigma_color=18, sigma_space=18`, plus `gaussian`, `median`, `nlm`, `none`). Suppresses sensor grain while preserving 1–3 px fine-sand edges (`53 M`, `75 M`, `106 M`).
4. **M2.4 — Luminance-Aware Contrast Enhancement (`src/enhancement/contrast.py`):**
   - `enhance_contrast` (`clahe` default on CIE LAB `L`-channel blended with `lab_l_weight=0.65`, plus `adaptive_hist`, `gamma`, `lab`, `none`). Preserves sand hue/chroma relationships and optionally exports grayscale alongside BGR.
5. **M2.5 — Multi-Approach `7×9` Grid Detection & Particle Protection (`src/enhancement/grid_detection.py`):**
   - `detect_grid` combines 1D perpendicular black-hat closing + directional morphological opening, `HoughLinesP` line segment support, masked 1D projection profiles, the `7×9` geometry prior anchored with `safe_margin_fraction=0.015` (locking `10` horizontal and `8` vertical rulings across crop margins), and 8-strip quadratic curve tracking.
   - Simultaneously builds `particle_protection_mask` from 2D elliptical morphological blobs (rejecting thin rulings), CIE LAB chromatic deviation (`delta_ab >= 20.0`), and bright quartz highlights so sand particles sitting on grid lines are excluded from suppression.
6. **M2.6 — Grid Line Suppression (`src/enhancement/grid_suppression.py`):**
   - `suppress_grid` / `compare_suppression_methods` (`soft_suppression` default with `soft_strength=0.90`, `local_background`, `inpaint_telea`, `inpaint_ns`, `directional_filter`). Uses perpendicular directional dilation, cross-line Sobel gradient protection (`particle_edge_grad_threshold=26.0`), and a `0.5×` normalized local paper background convolution with a 1 px feathered transition collar while preserving `minimal_enhanced_image` (pre-suppression).
7. **M2.7 — Standardized Bundle (`src/enhancement/normalization.py`):**
   - `build_normalized_bundle` assembles all 7 representations (`original_crop`, `illumination_corrected`, `denoised`, `contrast_enhanced`, `grid_mask`, `grid_suppressed`, `segmentation_ready`) and enforces exact `(H, W)` dimension retention.
8. **M2.8 — Quantitative Metrics & Quality Gates (`src/enhancement/metrics.py`, `src/enhancement/quality.py`):**
   - Computes `estimated_grid_coverage`, `grid_line_residual_intensity`, horizontal/vertical residuals, `grid_mask_confidence`, `percent_image_modified`, plus strictly non-grid `edge_preservation_score`, `gradient_magnitude_retention`, `local_contrast_retention`, `laplacian_variance_retention`, and windowed `non_grid_ssim` (`evaluate_enhancement_quality` → `accepted` / `review` / `rejected`).
9. **M2.9 — Visualization, Parallel Checkpointing & CLI (`src/enhancement/visualization.py`, `src/enhancement/pipeline.py`, `src/enhancement/__main__.py`):**
   - Parallel `ThreadPoolExecutor` execution (`--workers`), atomic checkpointing every `20` images, lossless `--resume` (retaining manifest, quality/grid CSV rows, and category comparison sheets), 8-panel 2×4 per-image comparison sheets, and 6-sample category comparison sheets.

### Module 2 CLI usage

```powershell
# Full Module 2 pipeline across all 257 accepted Module 1 crops
py -m src.enhancement --workers 4

# Resume an interrupted batch cleanly (preserves reports & category sheets)
py -m src.enhancement --resume --workers 4

# Run an individual stage or subset
py -m src.enhancement --stage illumination --category "53 M" --limit 5
py -m src.enhancement --stage grid-detection --category "106 M,1700 M"
py -m src.enhancement --image IMG20261028144902.jpg --dry-run
```

### Module 2 outputs

- `dataset/enhanced/<category>/<filename>` — final segmentation-ready images (`257` crops, exact Module 1 dimensions preserved).
- `dataset/enhanced/intermediate/{minimal_enhanced,illumination,denoised,contrast,contrast_gray}/<category>/` — per-stage intermediates (`minimal_enhanced` preserved before grid suppression).
- `dataset/enhanced/grid_masks/<category>/` — `_grid_mask.png`, `_grid_h.png`, `_grid_v.png`.
- `dataset/enhanced/comparison/<category>/*_comparison.png` — 2×4 7-stage + calibration/quality metrics comparison sheets.
- `dataset/enhanced/manifests/enhancement_manifest.csv` — 257-row per-image manifest linking Module 0/1 IDs, calibration, methods, and metrics.
- `outputs/reports/module2/` — `summary.json`, `category_summary.json`, `quality_report.csv`, `grid_detection_report.csv`.
- `outputs/debug/module2/` — `comparisons/category_*_comparison.png` (9 category sheets), `grid_detection/`, `grid_masks/`, `suppression/`.

### Current Module 2 dataset snapshot (`dataset/processed/`, n = 257)

- **Batch outcome:** `257` total → **`257` accepted**, **`0` review**, **`0` rejected**, **`0` errors** across all 9 categories (`53 M`: 24, `75 M`: 34, `106 M`: 43, `150 M`: 36, `212 M`: 33, `425 M`: 11, `600 M`: 30, `850 M`: 30, `1700 M`: 16).
- **Grid lock & suppression (`257/257`):**
  - `horizontal_lines` = **`10`** and `vertical_lines` = **`8`** on `257/257` crops (`100%` full `7×9` grid lock).
  - `grid_confidence`: mean **`0.9998`** (range `0.9917 – 1.0000`).
  - `grid_coverage`: mean **`5.79%`** (range `5.23% – 6.84%`); `percent_image_modified`: mean **`5.50%`** (range `5.12% – 6.51%`).
  - `grid_line_residual_intensity`: mean **`0.1388`** (range `0.0782 – 0.1963`).
- **Detail preservation (`257/257`):**
  - `edge_preservation_score`: **`1.0000`** (`min 1.0000, max 1.0000`)
  - `gradient_magnitude_retention`: **`1.0000`** (`min 1.0000, max 1.0000`)
  - `laplacian_variance_retention`: **`1.0000`** (`min 1.0000, max 1.0000`)
  - `local_contrast_retention`: mean **`0.9147`** (range `0.8452 – 0.9624`)
  - `non_grid_ssim`: mean **`0.9995`** (range `0.9991 – 0.9998`)
  - `dimensions_retained`: **`True`**, `calibration_preserved`: **`True`**, `no_corruption`: **`True`** on `257/257` crops.

### Optical & module boundary notes

- **No synthetic super-resolution:** Module 2 preserves Module 1 physical scale calibration (`~68.83 µm/px` mean, `63.44 – 145.90 µm/px`). Image enhancement and grid suppression cannot synthetically recover optical sub-pixel detail below `~1 px` for `53 µm` particles.
- **Module 3+ boundary:** Module 2 stops at clean, background-normalized, grid-suppressed images and quality reports. Particle segmentation masks, grain counting, PSD curves, and classification belong to Module 3+.

## Testing

Run from the repository root:

```powershell
# Pytest (preferred — runs all 195 tests including parametrized Module 2 cases)
py -m pytest -v

# Standard-library unittest runner (runs 180 unittest-compatible tests)
py -m unittest discover -s tests -v
```

The automated tests use synthetic fixtures/temp paths and do not require modifying `Raw Images/` or `dataset/processed/`.

## Source directories & exclusion statement

- **Used by pipelines:** `Raw Images/` only (read-only).
- **Excluded and untouched:** `Mix/` and `All photos sand/` are completely excluded from scanning, validation, manifests, duplicate detection, splitting, and preprocessing outputs. No code in this repository modifies them.
