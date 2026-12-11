# SandVision / Sand Incubin — Dataset Management & Module 1 Geometric Preprocessing

This repository implements the foundational non-destructive data and vision pipelines for **SandVision**:

- **Module 0 — Dataset Management, Validation & Configuration** (`src/dataset_manager/`): scans `Raw Images/`, validates the dataset, detects duplicates for review, builds manifests/reports/charts, and creates reproducible group-aware train/validation/test splits.
- **Module 1 — Image Acquisition, Geometric Preprocessing & Camera Calibration** (`src/` + `config/settings.yaml`): extracts EXIF metadata and links Module 0 `image_id`s, detects the four blue `+` corner marks on the physical `7×9` (1 in × 1 in cell) grid, validates quad geometry, performs single-warp perspective correction, calibrates pixel-to-millimetre/micron scale (`PPI` and `µm/px`), evaluates blur/exposure/contrast/sand-presence quality gates, and writes standardized outputs, calibration JSON, manifest CSV, and structured debug overlays.

## Data safety (strict)

- Original photos in `Raw Images/` are treated as **read-only**. No code modifies, deletes, renames, or moves files in `Raw Images/`.
- `Mix/` and `All photos sand/` are **completely excluded and untouched**. They are never scanned, copied, modified, or referenced by Module 0 or Module 1 outputs.
- Module 0 writes only derived artifacts under `dataset/manifests/`, `dataset/splits/`, and `dataset/duplicates/`.
- Module 1 writes only derived crops, manifests, calibration metadata, and reports under `dataset/processed/`, `dataset/review/`, `dataset/calibration/`, `dataset/manifests/`, and `outputs/`.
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
│   └── settings.yaml            # Module 1 acquisition, 7x9 geometry, calibration, quality, and output config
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
│   ├── processed/               # Module 1 accepted 7x9 rectified crops (derived)
│   └── review/                  # Module 1 flagged originals/cases (derived)
├── outputs/
│   ├── reports/                 # Module 1 run reports (summary.json, results.csv)
│   └── debug/                   # Structured debug visuals: marker_detection/, perspective/, quality/
├── tests/                       # 116 automated tests (Module 0 + Module 1 acquisition/geometry/calibration/quality/CLI)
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
- **Module scope boundary:** Module 1 stops at geometrically rectified, calibrated crops and quality metadata. Particle segmentation, grain measurement, grid-line removal, and classification belong to subsequent modules.

## Testing

Run from the repository root:

```powershell
# Pytest (preferred)
py -m pytest -v

# Standard-library unittest runner (also supported)
py -m unittest discover -s tests -v
```

The automated tests use synthetic fixtures/temp paths and do not require modifying `Raw Images/`.

## Source directories & exclusion statement

- **Used by pipelines:** `Raw Images/` only (read-only).
- **Excluded and untouched:** `Mix/` and `All photos sand/` are completely excluded from scanning, validation, manifests, duplicate detection, splitting, and preprocessing outputs. No code in this repository modifies them.
