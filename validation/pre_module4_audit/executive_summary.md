# SandVision Pre-Module-4 Validation & Quality Audit — Executive Summary

**Date:** 2026-12-13  
**Repository:** `D:\Projects\Sand Incubin` (`https://github.com/Shreyashr41/Sand`)  
**Audit Posture:** Strictly **read-only** across all source code, configs, tests, raw imagery, and pipeline artifacts. All audit outputs reside exclusively inside [`validation/pre_module4_audit/`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit).

---

## 1. Overall Audit Conclusion

Modules 0–3 form a cleanly engineered, deterministically repeatable software pipeline whose **260 pytest tests** (and **245 unittest tests**) pass with **0 failures** ([`test_results.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/test_results.json)). Pipeline artifacts maintain strict 1:1 provenance across **259** raw images → **257** calibrated Module 1 crops (`2` invalid `106 M` frames safely quarantined in `dataset/review/`) → **257** Module 2 enhanced outputs → **257** Module 3 binary `{0, 255}` masks.

**However, SandVision is NOT yet ready for unconstrained Module 4 quantitative particle-size metrology.** Modules 0 and 1 achieve **`PASS WITH LIMITATIONS`**, whereas Modules 2 and 3 receive **`NEEDS CORRECTION`** due to unvalidated pixel segmentation accuracy (`0/257` ground truth), massive touching-grain blobs (`50k–162k px`), a tautological Module 2 QA reference bug, neutral crossing-grain contrast attenuation, fine-sand proxy selection bias, and sub-pixel optical limits on `53–106 µm` sands.

---

## 2. Key Audit Highlights by Phase

- **Software & Test Suite ([`test_results.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/test_results.json)):** `py -m pytest -q`: **260 passed, 0 failed, 0 skipped** (`79.5s`); `unittest`: **245 OK, 0 failed**. All 5 package imports (`src.dataset_manager`, `src.main`, `src.enhancement`, `src.segmentation`, `src.viewer`) and CLI `--help` hooks exit `0`.
- **Module 0 — Dataset Management ([`module0_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module0_audit.md)) — `PASS WITH LIMITATIONS`:**
  - `259/259` raw files (`3072×4096`, `OPPO K13 5G`) verified 1:1 with `images.csv`; `0` deleted duplicates (`288` near-pHash pairs preserved); `0` excluded-folder leaks from `Mix/` (`21`) or unused `All photos sand/` (`123`).
  - **Key Limits:** `capture_session_id` is empty (`259/259`), `85` pairs `<= 60s` apart cross `train/val/test` (`178/39/42`), and `53 M` has only `1` validation sample (`4.2%`).
- **Module 1 — Geometry & Calibration ([`module1_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module1_audit.md)) — `PASS WITH LIMITATIONS`:**
  - Independent homography corner recomputation matches `calibration.json` to `<= 0.01 PPI` and `<= 0.0017 µm/px`. Both invalid `106 M` frames (`IMG20261028151631.jpg` blank sheet; `IMG20261028152241.jpg` clipped top markers) were cleanly isolated.
  - **Key Limits:** Strictly over the `257` accepted crops, pixel scale is **`63.44–78.42 µm/px`** (median `68.40 µm/px`), placing `53 µm` (`0.77 px`), `75 µm` (`1.10 px`), and `106 µm` (`1.55 px`) strictly below the `2.0 px` Nyquist limit. Furthermore, [`calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json) summary aggregates mistakenly include the rejected blank sheet (`145.90 µm/px`, `cond=3.03M`).
- **Module 2 — Enhancement & Grid Suppression ([`module2_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module2_audit.md)) — `NEEDS CORRECTION`:**
  - `257/257` crops detect exact `10 H × 8 V` lines (`grid_mask_confidence` `0.9917–1.0000`).
  - **Key Bugs:** [`pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L486) compares `segmentation_ready` against `contrast_res.image_bgr` instead of `original_crop`, forcing `edge=1.0000`, `grad=1.0000`, `lap=1.0000` across `257/257` rows (masking real transforms: `edge=0.978–0.986`, `ssim=0.926–0.977`). Meanwhile, [`grid_suppression.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/grid_suppression.py#L60-L68) causes **56.7% on-grid contrast loss** (`0.4329` retention) on neutral low-chroma grains crossing grid lines/intersections.
- **Module 3 — Segmentation, Visual Audit & GT Pilot ([`module3_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module3_audit.md)) — `NEEDS CORRECTION`:**
  - `257/257` exact `{0, 255}` `uint8` masks; coarse classes (`425–1700 M`) segment cleanly under `illumination_aware`.
  - **Key Defects:** `0/257` ground-truth IoU/Dice; `53 M–150 M` touching clumps up to `162,477 px`; `s_bg` selection asymmetry picks noisy `color` (`79/101` in `53–106 M`); [`background_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/background_analysis.py#L142-L149) leaves OpenCV `L` unscaled (`0..255`, `2.55×`); **`47/257` masks** retain `>=500 px` in `3.5%` corners (`5` retain strong blue `+` fiducial blobs up to `4,598 px`); and `grid_damage_warning` has a `0/257` dead-zone even at `7.3%` median grid preservation (`1700 M`).
- **Scientific & Industrial Limits ([`scientific_limitations.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/scientific_limitations.md)):** Sub-pixel `53–106 µm` unmeasurability, 2D projected area vs 3D sieve bias, uncalibrated `27mm f/1.8` lens distortion, and `~4.3 s/frame` static-sheet assumptions block live conveyor deployment without hardware & optical redesign.

---

## 3. Audit Deliverables Index

| Deliverable | Path | Purpose |
|---|---|---|
| Executive Summary | [`executive_summary.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/executive_summary.md) | Top-level synthesis & gating decision |
| Readiness Report | [`readiness_report.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/readiness_report.md) | Module verdicts, 6-axis readiness matrix & 9 M4 gates |
| Findings Register | [`findings.csv`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/findings.csv) | 22 structured findings (`F-M0-*`..`F-SCI-01`) |
| Test Results | [`test_results.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/test_results.json) | `pytest` (`260/260`), `unittest` (`245/245`), CLI & import checks |
| Module 0 Audit | [`module0_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module0_audit.md) | Dataset inventory, excluded dirs, duplicates & splits |
| Module 1 Audit | [`module1_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module1_audit.md) | Geometry, homography recomputation & scale range |
| Module 2 Audit | [`module2_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module2_audit.md) | Enhancement, QA bug & synthetic crossing-grain test |
| Module 3 Audit & GT Pilot | [`module3_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module3_audit.md) | Mask stats, visual findings (`10` PNGs) & `18`-image GT pilot |
| Scientific Limitations | [`scientific_limitations.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/scientific_limitations.md) | Optical Nyquist, 2D/3D sieve physics & conveyor-belt gaps |
| Visual Audit Sheets | [`visual/`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual) | 9 category 7-panel sheets + 1:1 zoom contact sheet |
