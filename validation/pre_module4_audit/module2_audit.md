# Phase 4 — Module 2 Image Enhancement, Background Normalization & Grid Suppression Audit

**Audit Timestamp:** 2026-12-13  
**Module Scope:** [`src/enhancement/`](file:///D:/Projects/Sand%20Incubin/src/enhancement/__init__.py), [`config/enhancement.yaml`](file:///D:/Projects/Sand%20Incubin/config/enhancement.yaml), `dataset/enhanced/`, [`outputs/reports/module2/quality_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module2/quality_report.csv)  
**Verification Sources:** [`run_m2_m3_visual_audit.py`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/run_m2_m3_visual_audit.py) -> [`m2_m3_audit_data.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/m2_m3_audit_data.json), [`synth_m2_grid_test.py`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/synth_m2_grid_test.py) -> [`synth_m2_results.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/synth_m2_results.json), visual sheets `validation/pre_module4_audit/visual/`  
**Module 2 Readiness Status:** **`NEEDS CORRECTION`**

---

## 1. Executive Summary

Module 2 maintains exact **1:1** pipeline continuity across all **257** accepted Module 1 crops (`0` missing files, `0` decode failures, `0` dimension/ID/calibration mismatches), reliably detects all **10 horizontal × 8 vertical** grid lines (`100%` of images, `grid_mask_confidence` `0.9917–1.0000`), suppresses ~`82.8%` of synthetic grid contrast, and saves both full `segmentation_ready` and `minimal_enhanced` outputs.

However, the audit uncovered **two functional defects that require correction**:
1. **Tautological QA Evaluation Metric Bug (`F-M2-01`, Critical):** [`src/enhancement/pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L480-L487) passes `reference_bgr=contrast_res.image_bgr` (post-illumination, post-denoise, post-CLAHE, pre-grid-suppression) instead of the true `original_crop` to `evaluate_enhancement_quality()`. As a result, all **257/257** rows in [`quality_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module2/quality_report.csv) falsely report `edge_preservation_score = 1.0000`, `gradient_magnitude_retention = 1.0000`, and `laplacian_variance_retention = 1.0000`. True `original_crop` vs `segmentation_ready` comparisons show `edge = 0.978–0.986`, `grad = 1.18–1.52`, `lap = 1.24–2.00`, and `non_grid_ssim = 0.926–0.977`.
2. **Neutral Crossing-Grain Contrast Loss (`F-M2-02`, High):** In our synthetic particle-preservation experiment ([`synth_m2_results.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/synth_m2_results.json)), chromatic grains crossing grid lines received `1.0` protection and `99.34%` contrast retention, **whereas neutral/low-chroma grains crossing grid lines received `0.0` protection coverage, `41.39%` suppression overlap, and lost `56.7%` of their on-grid contrast (`0.4329` retention)** due to [`grid_suppression.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/grid_suppression.py#L60-L68) skipping intersections (`h_mask & v_mask`) and enforcing a high `grad_thresh=26.0` (Sobel/4).

---

## 2. Quantitative Verification Tables

### 2.1 Structural Consistency & Grid Detection (`N = 257`)

| Check | Result (`N = 257`) | Status |
|---|---|---|
| Exact 1:1 M1 → M2 crop parity | `257 / 257` (`0` missing, `0` extra, `0` decode failures) | **PASS** |
| Dimension, `image_id`, calibration preservation | `0` mismatches | **PASS** |
| Detected grid lines (`expected 10 H × 8 V`) | `257 / 257` exact `10 H × 8 V` (`0` anomalies) | **PASS** |
| `grid_mask_confidence` | `0.9917 – 1.0000` (med `1.0000`) | **PASS** |
| `estimated_grid_coverage` | `5.23% – 6.84%` (med `5.79%`) | **PASS** |
| `percent_image_modified` | `5.12% – 6.51%` (med `5.46%`) | **PASS** |
| `grid_line_residual_intensity` | `0.0782 – 0.1963` (med `0.1412`; H med `0.1327`, V med `0.1474`) | **WARN** |
| `status == "accepted"` / `is_acceptable == True` | `257 / 257` | **PASS** |

### 2.2 Tautological QA Bug Proof (`quality_report.csv` vs True `original_crop -> segmentation_ready`)

In [`pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L486), passing `contrast_res.image_bgr` evaluates only Step 2.6 (`suppress_grid`) in isolation, causing non-grid pixels to match almost identically (`non_grid_ssim = 0.9991–0.9998`, `edge = 1.0000`, `grad = 1.0000`, `lap = 1.0000` on `257/257`). Sampling all 9 categories against true `original_crop`:

| Category | Reported `edge` (Bug) | True `orig→final` `edge` | Reported `grad` (Bug) | True `orig→final` `grad` | True `contrast` Retention | True `laplacian` Retention | True `non_grid_ssim` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `53 M` | `1.0000` | `0.9844` | `1.0000` | `1.4391` | `1.4027` | `2.0000` | `0.9437` |
| `75 M` | `1.0000` | `0.9849` | `1.0000` | `1.5182` | `1.5108` | `2.0000` | `0.9270` |
| `106 M` | `1.0000` | `0.9851` | `1.0000` | `1.4947` | `1.4875` | `2.0000` | `0.9256` |
| `150 M` | `1.0000` | `0.9831` | `1.0000` | `1.4345` | `1.4357` | `1.9639` | `0.9418` |
| `212 M` | `1.0000` | `0.9817` | `1.0000` | `1.3278` | `1.2444` | `1.6669` | `0.9645` |
| `425 M` | `1.0000` | `0.9855` | `1.0000` | `1.3284` | `1.2327` | `1.6949` | `0.9679` |
| `600 M` | `1.0000` | `0.9814` | `1.0000` | `1.2314` | `1.1410` | `1.3068` | `0.9750` |
| `850 M` | `1.0000` | `0.9811` | `1.0000` | `1.1758` | `1.1450` | `1.2410` | `0.9768` |
| `1700 M` | `1.0000` | `0.9779` | `1.0000` | `1.2606` | `1.1631` | `1.2861` | `0.9683` |

*(Note: Values > 1.0 reflect CLAHE clip limit `1.35` amplifying background/grain micro-gradients; bilateral filter `d=5` removes minor sensor noise while slightly softening fine `edge` retention to `0.978–0.986`.)*

#### Critical Metric Audit Verification ([`metrics.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/metrics.py), [`pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L480-L487))

| Audit Question | Verified Code Behavior & Evidence |
|---|---|
| **Do metrics compare the correct input and output?** | **No.** `pipeline.py:486` passes `reference_bgr=contrast_res.image_bgr` (post-illumination, post-denoise, post-CLAHE) rather than `orig_bgr`. Stages 2.2–2.5 are completely omitted from `quality_report.csv`. |
| **Are grid pixels & particle pixels excluded appropriately?** | **Partially flawed.** `metrics.py:145-146` excludes `grid_mask` dilated by `5×5` (`non_grid = ~grid_dil`), which drops all particles sitting on or crossing grid lines from detail retention while `compute_grid_suppression_metrics` (`metrics.py:30`) excludes `particle_protection_mask == 0`—which misses neutral crossing particles (`F-M2-02`). |
| **Is the metric accidentally comparing an image with itself?** | **Effectively yes on non-grid regions.** `suppress_grid` only alters masked grid pixels, so `contrast_res.image_bgr` and `segmentation_ready` are pixel-identical across `~94%` (`non_grid`) of the frame—forcing `edge=1.0000`, `grad=1.0000`, `lap=1.0000` (`257/257`). |
| **Is the metric insensitive to particle detail loss?** | **Yes.** Neither bilateral/CLAHE distortion nor grid-crossing particle erosion can trigger QA failure because non-grid pixels did not change in Step 2.6 and on-grid pixels are excluded from `non_grid`. Only the `(15, 15)` `boxFilter` in `local_contrast_retention` (`metrics.py:173-176`) bleeds across the 2 px collar (`0.845–0.962`). |
| **Is resizing or interpolation hiding differences?** | **Yes in `_non_grid_ssim`.** `metrics.py:92-96` downsamples `ref_g` and `enh_g` by `0.5×` (`cv2.INTER_AREA`) whenever `min(h, w) >= 1024` (all `257` crops are `> 2500 px`), smoothing sub-2 px grain texture before SSIM, while `Sobel`/`Laplacian` run at `1:1`. |
| **Are reported values physically & mathematically meaningful?** | **No.** Reporting `1.0000` retention across all `257` images is a tautological artifact of evaluating Step 2.6 over unchanged non-grid pixels and gives a false sense of zero enhancement distortion. |

### 2.3 Synthetic Grid & Crossing-Particle Experiment (`synth_m2_results.json`)

Running full M2 (`gaussian` illumination + `bilateral` + `clahe` + `soft_suppression`) on a controlled synthetic `7 × 9` sheet (`1400×1800`) containing isolated `1–2 px` specks, medium grains, chromatic amber grains crossing lines, and neutral low-chroma quartz grains crossing lines/intersections:

| Synthetic Particle Group | Pixels | Overall Contrast Retained | On-Grid Contrast Retained | Protection Coverage | Suppression Mask Overlap | Assessment |
|---|---:|---:|---:|---:|---:|---|
| `medium_away_from_grid` | 1357 | `1.0000` | N/A | `85.48%` | `0.00%` | Preserved |
| `small_1_2px_away` | 167 | `1.0000` | N/A | `64.67%` | `0.00%` | Preserved (small grain drop ratio `1.082×`) |
| `chromatic_crossing_grid` | 1117 | `0.9982` | **`0.9934`** | `100.00%` | `0.00%` | Protected cleanly by chroma cue |
| `neutral_low_chroma_crossing_grid` | 244 | **`0.6062`** | **`0.4329`** | **`0.00%`** | **`41.39%`** | **Severe `56.7%` on-grid contrast loss** |

- **Grid Deficit Attenuation:** `81.43 → 14.01` (`82.8%` attenuation); `10 H / 8 V` lines detected (`conf = 1.0`).

---

## 3. Audit Findings

| Finding ID | Severity | File / Artifact | Evidence | Why It Matters | Recommended Correction | Required Before M4? |
|---|---|---|---|---|---|---|
| **F-M2-01** | **Critical** | [`src/enhancement/pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L480-L487), [`outputs/reports/module2/quality_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module2/quality_report.csv) | `evaluate_enhancement_quality` receives `reference_bgr=contrast_res.image_bgr`, forcing `edge=1.0000`, `grad=1.0000`, `lap=1.0000` on `257/257` images. | Disables Module 2's quality-gate checks (`min_edge_preservation=0.72`, `min_gradient_retention=0.70`, `min_non_grid_ssim=0.80`) against bilateral over-smoothing or CLAHE noise amplification. | Evaluate both full-pipeline (`reference_bgr=orig_bgr`) and grid-suppression-only (`contrast_res.image_bgr`) metrics separately. | **Yes** |
| **F-M2-02** | **High** | [`src/enhancement/grid_suppression.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/grid_suppression.py#L60-L68) | Neutral crossing grains lose `56.7%` on-grid contrast (`0.4329` retained, `0.0` protection) because `h_mask & v_mask` intersections are skipped and `grad_thresh=26.0` (Sobel/4) misses low-chroma edges. | Neutral quartz/feldspar grains resting over printed lines or intersections get partially faded/severed prior to segmentation. | Enable continuous non-grid particle bridge/geodesic protection in `suppress_grid` and lower gradient threshold near intersections. | **Yes** |
| **F-M2-03** | **Medium** | [`src/enhancement/grid_detection.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/grid_detection.py#L412-L413) | `y_priors` hardcodes `expected_rows + 1` (`10`) and `x_priors` hardcodes `expected_columns + 1` (`8`), ignoring crop orientation. | Currently `257/257` crops are portrait so it passes; any landscape capture or rotated belt frame would mismatch grid priors (`8×10` vs `10×8`). | Swap `(rows, cols)` priors dynamically when `w > h`. | **No** |
| **F-M2-04** | **Medium** | [`outputs/reports/module2/quality_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module2/quality_report.csv), [`visual/`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_53_M.png) | `grid_line_residual_intensity` = `0.0782–0.1963` (med `0.1412`; ~`14%` trace remains after `soft_strength=0.90`). | Visual sheets confirm faint residual grid traces trigger `color` raw mask false-positive segments in `53 M–150 M` (requiring heavy M3 cleanup). | Tune `local_bg` / `soft_strength` balance cleanly with crossing protection so grid residue is attenuated without harming grains. | **No** |

---

## 4. Module 2 Readiness Verdict

**Status:** **`NEEDS CORRECTION`**

Although image generation and `10 × 8` grid detection are consistent across all `257` images, the tautological QA reference bug (`F-M2-01`) invalidates all reported Module 2 quality-retention metrics, and neutral crossing-grain contrast attenuation (`F-M2-02`) weakens translucent quartz grains over lines before segmentation. Both should be corrected and validated before treating Module 2 QA outputs as reliable upstream guarantees.
