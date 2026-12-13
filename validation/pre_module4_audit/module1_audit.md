# Phase 3 — Module 1 Acquisition, Geometry & Calibration Audit

**Audit Timestamp:** 2026-12-13  
**Module Scope:** [`src/acquisition/`](file:///D:/Projects/Sand%20Incubin/src/acquisition/__init__.py), [`src/crosshair_detector.py`](file:///D:/Projects/Sand%20Incubin/src/crosshair_detector.py), [`src/geometry.py`](file:///D:/Projects/Sand%20Incubin/src/geometry.py), [`src/cropper.py`](file:///D:/Projects/Sand%20Incubin/src/cropper.py), [`src/calibration.py`](file:///D:/Projects/Sand%20Incubin/src/calibration.py), [`src/quality_control.py`](file:///D:/Projects/Sand%20Incubin/src/quality_control.py), [`config/settings.yaml`](file:///D:/Projects/Sand%20Incubin/config/settings.yaml)  
**Verification Sources:** [`module1_audit.py`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module1_audit.py) -> [`module1_metrics.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module1_metrics.json), [`calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json), [`preprocessing_manifest.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/preprocessing_manifest.csv), visual inspection of `dataset/review/` debug overlays  
**Module 1 Readiness Status:** **`PASS WITH LIMITATIONS`**

---

## 1. Executive Summary

Module 1 successfully processes all **259** raw images without runtime errors (`257 processed`, `2 review`), cleanly routing the two genuinely invalid `106 M` captures (`IMG20261028151631.jpg` blank sheet; `IMG20261028152241.jpg` missing top two `+` markers) into [`dataset/review/`](file:///D:/Projects/Sand%20Incubin/dataset/review) and preventing invalid crops from entering downstream modules (`0` silent failures). Independent recomputation from `detected_corners` and `homography.matrix` across all `258` calibrated records matches [`calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json) and [`preprocessing_manifest.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/preprocessing_manifest.csv) to within floating-point rounding (`max |ΔPPI| <= 0.010`, `max |Δµm/px| <= 0.0017`).

Two high-impact issues must be noted before Module 4:
1. **Sub-Nyquist Optical Resolution (Critical):** Over the **257 accepted crops**, physical scale spans **`63.44–78.42 µm/px`** (median `68.40 µm/px`, mean `68.53 µm/px`). Consequently, `53 µm` grains measure only **`0.68–0.84 px`** (`0.77 px` median), `75 µm` = `1.10 px`, and `106 µm` = `1.55 px` — all strictly below the `2.0 px` Nyquist threshold (`low_resolution_warning = True` on `258/258`).
2. **Summary Aggregation Bug (High):** [`calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json#L3-L11) includes the **rejected** blank sheet `IMG20261028151631.jpg` (`status="review"`, `homography_cond=3.03M > 1M`, `mpp=145.90 µm/px`) in global summary statistics, inflating reported `calibrated_count=258` and `max_microns_per_pixel=145.90` instead of the true accepted maximum `78.42 µm/px`.

---

## 2. Quantitative Verification Tables

### 2.1 Processing Coverage & Cross-Artifact Consistency (`N = 259`)

| Artifact / Folder | Expected | Observed | Cross-Artifact Mismatches | Status |
|---|---:|---:|---:|---|
| [`preprocessing_manifest.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/preprocessing_manifest.csv) | 259 (`257 processed`, `2 review`) | 259 (`257 processed`, `2 review`) | `0` | **PASS** |
| [`outputs/reports/summary.json`](file:///D:/Projects/Sand%20Incubin/outputs/reports/summary.json) & [`results.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/results.csv) | 259 (`0` errors) | 259 (`0` errors) | `0` | **PASS** |
| [`dataset/processed/`](file:///D:/Projects/Sand%20Incubin/dataset/processed) crops | 257 | 257 (all `portrait`) | `0` dim/ID errors | **PASS** |
| [`dataset/review/`](file:///D:/Projects/Sand%20Incubin/dataset/review) rejected files | 2 (`106 M`) | 2 (`SHA-256` exact vs raw) | `0` | **PASS** |

### 2.2 Independent Homography & Scale Recomputation

Recomputing `PPI_x, PPI_y, PPI, µm/px`, and `nonuniform_scaling_fraction` directly from `detected_corners` and `homography.matrix` across `258` calibrated records (`257` accepted + `1` warning review):

| Metric | Recorded Range (`258` JSON) | Accepted-Only Range (`257` Crops) | Max Abs Error vs Recomputed | Max Rel Error |
|---|---:|---:|---:|---:|
| **Pixels per Inch (`PPI`)** | `174.09 – 400.40` (mean `370.42`) | **`323.88 – 400.40`** (med `371.37`, mean `371.18`) | `0.0099 PPI` | `2.48 × 10⁻⁵` |
| **Microns per Pixel (`µm/px`)** | `63.44 – 145.90` (mean `68.83`) | **`63.44 – 78.42`** (med `68.40`, mean `68.53`) | `0.0017 µm/px` | `2.48 × 10⁻⁵` |
| **Nonuniform Scaling Fraction** | `0.0014 – 0.0741` | **`0.0014 – 0.0181`** (med `0.0114`) | `1.41 × 10⁻⁵` | `5.31 × 10⁻³` |
| **Pixels per `53 µm`** | `0.363 – 0.835 px` | **`0.676 – 0.835 px`** (med `0.775 px`) | `2.03 × 10⁻⁵ px` | `2.43 × 10⁻⁵` |
| **Crop Aspect Ratio (`H/W`)** | `0.720` (`1` rev) / `1.263–1.309` | **`1.2626 – 1.3093`** (ideal `9/7 = 1.2857`) | Max dev `1.83%` | — |

- **Physical Grid Geometry:** All `258` calibrated records enforce `7 × 9` cells, `25.4 × 25.4 mm` cell size, and `177.8 × 228.6 mm` physical sheet span.
- **Marker Detection Confidence:** `0.6691 – 0.8337` (mean `0.7545`, `0` records below auto-accept).
- **Quad Geometry Validation:** `257/257` accepted crops pass quad interior angles (`86.28°–94.08°`), opposite edge ratios (`max 1.098 × 1.057`), and area fraction (`0.629–0.773`).
- **Missing Metadata Integrity:** `camera_height = None` (`259/259`), `capture_session_id = ""` (`259/259`), `intrinsic_undistortion_applied = False` (`259/259`).

### 2.3 Visual Verification of Rejected `dataset/review/` Cases (`2 / 259`)

| Filename | Status / Reasons | Visual Debug Inspection Finding (`outputs/debug/106 M/`) |
|---|---|---|
| `106 M/IMG20261028151631.jpg` | `review` (`invalid_perspective;no_sand_detected`) | Blank empty `7 × 9` grid sheet with zero sand grains; badly warped `landscape` quad (`area_frac=0.1442`, `aspect=0.7202`, `cond=3,027,208.76 > 1e6`, `mpp=145.90`). Properly rejected. |
| `106 M/IMG20261028152241.jpg` | `review` (`detection_failed;crop_failed`) | Tightly zoomed `106 M` sand pour where top two blue `+` fiducial markers lie outside the camera FOV; calibration marked `failed` (`ppi=0.0`). Properly rejected. |

---

## 3. Audit Findings

| Finding ID | Severity | File / Artifact | Evidence | Why It Matters | Recommended Correction | Required Before M4? |
|---|---|---|---|---|---|---|
| **F-M1-01** | **Critical** | [`dataset/calibration/calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json), [`src/calibration.py`](file:///D:/Projects/Sand%20Incubin/src/calibration.py) | `258/258` calibrated records trigger `low_spatial_resolution_53um_below_nyquist_2px`. On `257` accepted crops, `53 µm = 0.68–0.84 px` (`0.77 px` med), `75 µm = 1.10 px`, `106 µm = 1.55 px` (`< 2.0 px` Nyquist). | Single `53 µm` grains are physically sub-pixel and **cannot be individually resolved or measured**; `75 M` & `106 M` suffer severe integer-pixel quantization bias. | Module 4 must gate/flag `< 2 px` size bins (`53–106 µm`) with explicit scientific caveats rather than reporting raw blob areas as single-grain diameters. | **Yes** |
| **F-M1-02** | **High** | [`dataset/calibration/calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json#L2-L23), [`src/batch_processor.py`](file:///D:/Projects/Sand%20Incubin/src/batch_processor.py) | `calibration.json` aggregates (`calibrated_count=258`, `max_mpp=145.90 µm/px`, `min_ppi=174.09`) include rejected blank sheet `IMG20261028151631.jpg` (`status="review"`, `cond=3.03M > 1M`). | Downstream scripts reading summary `mean/max` calibration fields receive distorted bounds caused by an explicitly rejected frame. | Filter `calibration.json` global summary aggregations strictly over `status == "processed"` (`N = 257`). | **Yes** |
| **F-M1-03** | **High** | [`src/calibration.py`](file:///D:/Projects/Sand%20Incubin/src/calibration.py#L40-L75) | `intrinsic_undistortion_applied = False` across `259/259` records for OPPO K13 5G `27mm f/1.8` smartphone camera. | Uncorrected wide-angle radial lens distortion induces ~`1–3 px` interior grid bow and spatially non-uniform µm/px scaling away from the 4 corners. | Perform checkerboard calibration for OPPO K13 5G (`camera_matrix`, `dist_coeffs`) and populate the undistortion hook; meanwhile budget `±1–2%` radial scale uncertainty. | **No** |
| **F-M1-04** | **Medium** | [`dataset/calibration/calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json), [`dataset/manifests/preprocessing_manifest.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/preprocessing_manifest.csv) | `homography.condition_number` in JSON (`29,652–269,580` accepted) differs from `homography_cond` in manifest (`51,515–3,123,750`, ratio `0.575–0.969`). | Inconsistent matrix condition-number reporting across artifacts can trigger mismatched perspective-validity thresholds. | Unify condition-number computation on the exact same post-warp `H` matrix before serialization. | **No** |
| **F-M1-05** | **Medium** | [`src/acquisition/camera_metadata.py`](file:///D:/Projects/Sand%20Incubin/src/acquisition/camera_metadata.py#L9-L13) | `camera_height = None` on `259/259` frames; scale relies strictly on co-planar 4-corner paper homography. | Appropriate for flat laboratory grid sheets, but provides no height-parallax correction (`1.7 mm` grains) and cannot transfer directly to markerless conveyor belts. | Retain `None` honestly; add fixed rig working-distance + optical calibration for belt deployment. | **No** |
| **F-M1-06** | **Low** | [`dataset/review/`](file:///D:/Projects/Sand%20Incubin/dataset/review) | `106 M/IMG20261028151631.jpg` (empty sheet) and `106 M/IMG20261028152241.jpg` (missing markers) cleanly isolated in `review`. | Confirms safety gates prevent corrupted frames from reaching Module 2/3. | None required; keep both files quarantined. | **No** |

---

## 4. Module 1 Readiness Verdict

**Status:** **`PASS WITH LIMITATIONS`**

Module 1 geometric warping, homography scale math, and invalid-frame quarantine work cleanly across all `259` inputs (`max_err <= 0.01 PPI`, `0` silent calibration failures among the `257` accepted crops). Before Module 4 feature extraction, `F-M1-01` (sub-Nyquist `53–106 µm` scope gating) and `F-M1-02` (excluding `IMG20261028151631.jpg` from accepted scale aggregates) must be enforced.
