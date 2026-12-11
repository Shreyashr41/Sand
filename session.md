# Session State

## Goal and Scope
- Project: `D:\Projects\Sand Incubin` — SandVision industrial computer vision foundation.
- Active Task: **Module 1 — Image Acquisition, Geometric Preprocessing & Camera Calibration**.
- Module 0 Status: **COMPLETE & PRESERVED** (must NOT alter Module 0 functionality or break Module 0 tests).
- Input scope: **only `Raw Images/`** (259 `.jpg` across `53 M`..`1700 M`, class IDs `0..8`).
- **Strict Data Safety & Restrictions**:
  - Never modify, delete, rename, or move originals in `Raw Images/`. Never scan/touch `Mix/` or `All photos sand/`.
  - No particle detection/segmentation/classification/training or grid-line removal (Module 2+).
  - Never fabricate camera metadata (`camera_height`, `capture_session_id` stay `None`). Never claim micron-level resolution without experimental validation.

## Current Plan and Step
- **M1 Step 1 (Audit Pipeline & Real-Data Metrics)**: **COMPLETED**.
  - 257 processed: sharpness `18.6..186.53` (p5 `28.42`, median `43.11`), brightness `161.45..190.15`, sand_fraction `0.0578..0.2004`, near_white `0.0..0.106`, aspect_ratio (H/W) `1.2629..1.3093`, crop width `2349..2913`, height `2986..3682`.
  - 2 review (`106 M`): `IMG20261028151631.jpg` (`no_sand_detected`, degenerate `1677x1208`, `sand_fraction=0.022`) and `IMG20261028152241.jpg` (`detection_failed;crop_failed`).
  - EXIF in `Raw Images/`: `Make='OPPO'`, `Model='OPPO K13 5G'`, `LensModel='OPPO K13 5G back camera 27mm f/1.8'`, `ExposureTime=0.01`, `ISOSpeedRatings=160..200`, `DateTimeOriginal`, `DigitalZoomRatio=1.0..1.148`. Absent (`None`): `FocalPlane*Resolution`, `SubjectDistance`, `LensMake`, `camera_height`, `capture_session_id`.
  - Baseline `py -m pytest -q`: **64/64 PASS**.
- **M1 Step 2 (Config Extension & M1.1 Acquisition Package)**: **COMPLETED**.
  - Updated `config/settings.yaml` (added `dataset_config_path`, `acquisition`, `grid`, `geometry`, `calibration`, `quality`, `output`), `src/config.py` (typed dataclasses + backward-compat `OutputOptionsConfig.save_structured_debug=False` default), `src/image_loader.py` (`.webp` + Pillow decode fallback).
  - Created `src/acquisition/` (`__init__.py`, `camera_metadata.py`, `image_reader.py`) with `AcquisitionMetadata`, `Module0Lookup`, `extract_exif_metadata`, `extract_acquisition_metadata`, `ImageFrame`, `ImageSource`, `DirectoryImageSource`.
  - Verified `tests/test_module1_acquisition.py`: **71/71 PASS** (`py -m pytest -v` and `py -m unittest discover -s tests -v`).
- **M1 Step 3 (M1.2–M1.4 Geometry Validation, Single-Warp Crop & Physical Grid Calibration)**: **COMPLETED**.
  - `src/geometry.py`: `QuadValidationResult`, `is_quad_convex`, `compute_homography_matrix`, `validate_quad_geometry` (optionally consumes an explicit `H`), `perspective_crop_with_homography` (float64 `H`); `perspective_crop` now delegates and output sizing is byte-identical to before.
  - `src/cropper.py`: `CropOutput` + `crop_with_metadata` (detected/expanded corners, `H`, quad validation, `perspective_valid`, `cropping_complete`, `margin_clipped`); `crop_from_detection` delegates so existing crops are unchanged.
  - `src/calibration.py`: physical 25.4 mm constants, `undistort_with_intrinsics` hook, `CalibrationResult.as_dict()`, orientation-aware `calibrate_from_crop` (projects *unexpanded* detected corners through `H` so the safe margin cannot bias PPI), nonuniform-scale and `53um_below_nyquist_2px` warnings, atomic UTF-8 `write_calibration_json` (summary + `images`).
  - Real-data smoke: `53 M/IMG20261028144902.jpg` -> 324.1 PPI, 78.37 um/px, `low_spatial_resolution_53um_below_nyquist_2px`, status `warning` (expected for ~78 um/px).
  - Verified: `py -m pytest -q` (91 passed), `py -m unittest discover -s tests -q` (91 OK, exit 0); no `Raw Images/`, `Mix/`, `All photos sand/`, or `src/dataset_manager/` changes.
- **M1 Step 4 (M1.5 Quality Assessment Package & `quality_control.py` Integration)**: **COMPLETED**.
  - Updated `src/config.py` (`QualityConfig` defaults `blur_detection=False, exposure_detection=False, contrast_detection=False` for Phase 1 `Settings()` compatibility; `config/settings.yaml` keeps all three `true`).
  - Created `src/quality/` (`__init__.py`, `blur.py`, `exposure.py`, `image_quality.py`), refactored `src/quality_control.py` to delegate cleanly to `assess_image_quality`, updated `src/__init__.py`.
  - Added `tests/test_module1_quality.py` (22 tests). Verified: `py -m pytest -v` (**113 passed**), `py -m unittest discover -s tests -q` (**113 OK**, exit 0).
- **M1 Step 5 (M1.6 Standardized Output, Structured Debug & `--module` CLI)**: **COMPLETED**.
  - Updated `src/acquisition/image_reader.py` (`base_dir` support), `src/models.py` (`ProcessingRecord` Module 1 fields), `src/batch_processor.py` (`DirectoryImageSource`, `crop_with_metadata`, `calibrate_from_crop`, `assess_image_quality`, `dataset/calibration/calibration.json`, `dataset/manifests/preprocessing_manifest.csv`, structured debug overlays under `outputs/debug/{marker_detection,perspective,quality}/`, `run_stage`), `src/main.py` (`--module {all,acquisition,geometry,calibration,quality}`).
  - Added `tests/test_module1_pipeline_cli.py` (3 end-to-end/CLI tests). Verified: `py -m pytest -v` (**116 passed**).
- **M1 Step 6 (Full Real-Dataset Run & Module 0 Verification)**: **COMPLETED**.
  - Ran `py -m src.main` across all 259 `Raw Images/` photos (exit 0): `259 total`, `257 processed`, `2 review` (`106 M/IMG20261028151631.jpg` empty sheet `invalid_perspective;no_sand_detected`; `106 M/IMG20261028152241.jpg` occluded corner `detection_failed;crop_failed`), `0 errors`.
  - Verified SHA-256 baseline match across `Raw Images/` (259), `Mix/` (21), and `All photos sand/` (382), `calibration.json` (`258 calibrated`, `mean_ppi=370.4172`, `mean_um_px=68.8317`, `warning_count=258` due to `53um_below_nyquist_2px`), `preprocessing_manifest.csv` (`259` rows, `47` cols), structured debug visuals, and `py -m src.dataset_manager validate` (`259/259 valid`, exit 0).
- **M1 Step 7 (`README.md` Update & Final Regression)**: **COMPLETED**.
  - Updated `README.md` with full Module 1 architecture (`M1.1–M1.6`), homography & `25400 / PPI` calibration math, `--module` CLI, output schemas, real-dataset metrics, and honest `53 µm` sub-Nyquist resolution limitations.
  - Verified `py -m pytest -q` (116 passed), `py -m unittest discover -s tests -q` (116 OK), and clean `git status --short` (no scratch files).

## Decisions Made (with Reason)
- **Data-driven quality thresholds**: Set `min_laplacian_variance: 8.0`, `min_brightness: 40.0`, `max_brightness: 235.0`, `min_contrast_std: 8.0`. Empirical sweep across all 257 processed crops: `contrast_std` min `22.84`, `lap_var` min `19.08`, `brightness` `161.45..190.16`, `underexposed_fraction` max `0.0064`, `overexposed_fraction` `0.0`.
- **`QualityConfig` gate defaults (`Settings()` vs `config/settings.yaml`)**: `SandFractionThresholdTests._crop_with_sand_fraction(0.0578)` constructs a flat two-tone tensor (`contrast_std=7.93`, `lap_var=1.93`) with `Settings()` directly. Following the exact `OutputOptionsConfig.save_structured_debug=False` pattern, `QualityConfig` defaults `blur_detection/exposure_detection/contrast_detection=False` in `Settings()`, while `config/settings.yaml` sets all three to `true` and `assess_image_quality(cfg=None)` loads `config/settings.yaml`.
- **Use `ISOSpeedRatings` / `0x8827` / `PhotographicSensitivity` aliases** in EXIF reader; treat `GPSAltitude` as geodetic elevation (never `camera_height`).
- **Preserve `53 M`..`1700 M` directory names** in `dataset/processed/` and `dataset/review/` per Module 0 alignment.

## Open Questions and Blockers
- None. Module 1 is **COMPLETE**; ready for Module 2 when requested by the user.

## Next Action
- All project `.md` state files ([README.md](README.md), [CONTEXT.md](CONTEXT.md), [session.md](session.md), [log.md](log.md)) are saved and synchronized through Module 1 completion; await user instructions for Module 2+.
