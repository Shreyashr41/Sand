# SandVision Pre-Module-4 Readiness Report

**Audit Date:** 2026-12-13  
**Scope:** Full read-only verification of SandVision Modules 0–3 (`N = 259` raw / `257` accepted images; zero code or data mutations)  
**Supporting Artifacts:** [`test_results.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/test_results.json), [`module0_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module0_audit.md), [`module1_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module1_audit.md), [`module2_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module2_audit.md), [`module3_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module3_audit.md), [`scientific_limitations.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/scientific_limitations.md), [`findings.csv`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/findings.csv), [`visual/`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual)

---

## 1. Per-Module Readiness Matrix

| Module | Automated Unit Tests | Artifact / Pipeline Integrity | Key Blocking Findings | Readiness Verdict |
|---|---|---|---|---|
| **Module 0 — Dataset Management** | Included in `260 passed` | `259/259` exact raw match; `0` deleted duplicates; `Mix/` & `All photos sand/` strictly isolated | `capture_session_id` null (`259/259`), `85` cross-split `<=60s` pairs, `53 M` val imbalance (`1` image) | **`PASS WITH LIMITATIONS`** |
| **Module 1 — Geometry & Calibration** | Included in `260 passed` | `257 processed`, `2` invalid `106 M` routed to `review`; homography math exact (`<=0.01 PPI`) | Sub-Nyquist `53–106 µm` (`0.77–1.55 px`), rejected sheet in `calibration.json` max (`145.90 µm/px`), no intrinsics | **`PASS WITH LIMITATIONS`** |
| **Module 2 — Enhancement & Grid Suppression** | Included in `260 passed` | `257/257` 1:1 parity, exact `10×8` grid lines detected, `82.8%` synthetic attenuation | `F-M2-01` tautological `1.0000` QA metric bug (`pipeline.py:486`); `F-M2-02` `-56.7%` contrast loss on neutral crossing grains | **`NEEDS CORRECTION`** |
| **Module 3 — Particle & BG Segmentation** | Included in `260 passed` | `257/257` valid `{0,255}` uint8 masks (`0` errors) | `F-M3-01` `0/257` pixel GT (`IoU/Dice=null`); `F-M3-02` `50k–162k px` merged blobs; `F-M3-03/04/05` selection bias, LAB scale, corner fiducials | **`NEEDS CORRECTION`** |

---

## 2. Six-Axis Final Readiness Decision

| Readiness Axis | Rating | Concise Justification |
|---|---|---|
| **1. Software Readiness** | **GO WITH FIXES** | All `260` pytest & `245` unittest checks pass (`0` failures, `0` skipped); CLI modules and error gates execute cleanly, **but** specific bugs (`pipeline.py:486` QA reference, `calibration.json` summary filter, `background_analysis.py` LAB scaling, `mask_refinement.py` fiducial leak, `quality.py` `s_bg` bias) must be patched cleanly. |
| **2. Dataset Integrity** | **PASS WITH LIMITATIONS** | `259/259` raw files, `0` excluded-folder leaks (`Mix/`, `All photos sand/`), `0` split-crossing duplicate clusters, and `2` invalid `106 M` captures properly quarantined in `review/`. Limited by missing `capture_session_id` (`85` `<=60s` cross-split pairs) and `53 M` 1-image validation fold — safe for deterministic CV, **not** ready for supervised ML splitting. |
| **3. Image-Processing Quality (M2)** | **NEEDS CORRECTION** | `10 H × 8 V` grid localization is `100%` accurate (`257/257`), yet true `original -> final` quality retention was masked by a tautological QA reference (`F-M2-01`) and neutral grains crossing grid lines lose `56.7%` on-grid contrast (`F-M2-02`) while ~`14%` residual grid intensity persists. |
| **4. Segmentation Correctness (M3)** | **NEEDS CORRECTION** | Mask encoding (`uint8 {0,255}`) is spotless and coarse classes (`425–1700 M`) look visually clean under `illumination_aware`, **but** `0/257` pixel ground truth (`F-M3-01`), severe touching-blob fusion up to `162,477 px` (`F-M3-02`), fine-sand `color` over-selection (`79/101` in `53–106 M`), and `5` strong blue corner fiducial leaks (`F-M3-05`) prevent trusting raw binary connected components. |
| **5. Physical Measurement Readiness (M4 Metrology)** | **NO-GO FOR FINE (`53–106 µm`) / CONDITIONAL FOR COARSE (`>= 212 µm`)** | On the `257` accepted crops (`63.44–78.42 µm/px`, med `68.40 µm/px`), `53 µm` (`0.77 px`), `75 µm` (`1.10 px`), and `106 µm` (`1.55 px`) fall strictly below the `2.0 px` Nyquist limit — single grains in these classes are **physically unresolvable** at current lens magnification. `>= 212 µm` (`3.1–24.9 px`) is optically measurable **only after** watershed clump splitting (`F-M3-02`), corner cleanup (`F-M3-05`), and Phase 7 GT verification (`F-M3-01`). |
| **6. Live-Camera & Conveyor Belt Readiness** | **NO-GO (LAB PROTOTYPE ONLY)** | Current pipeline processes static overhead smartphone photos (`~4.3 s/frame`, `~0.23 FPS`) dependent on printed `7 × 9` sheets with 4 corner blue `+` markers; lacks fixed working-distance calibration, lens distortion correction, strobe illumination, and belt motion-blur modeling (`SCI-10`). |

---

## 3. Mandatory Gate Checklist Before Module 4 Execution

The following **9 blockers** (`Required Before M4 = Yes` in [`findings.csv`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/findings.csv)) must be resolved in order before Module 4 produces quantitative particle-size distributions:

1. **Fix `F-M1-02`:** Filter [`calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json) global summary aggregates strictly over accepted records (`N = 257`, `63.44–78.42 µm/px`), excluding rejected blank sheet `IMG20261028151631.jpg`.
2. **Fix `F-M2-01`:** Update [`pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L480-L487) to pass `orig_bgr` for full-pipeline QA metrics (separating suppression-only metrics).
3. **Fix `F-M2-02`:** Protect neutral low-chroma grains crossing grid lines and intersections inside [`grid_suppression.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/grid_suppression.py#L60-L68).
4. **Fix `F-M3-04`:** Standardize `0..100` CIELAB `L*` normalization inside [`background_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/background_analysis.py#L142-L149).
5. **Fix `F-M3-03`:** Remove `s_bg` selection inflation / noise penalty imbalance in [`quality.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/quality.py#L118-L142) and suppress residual grid pickup in `color`.
6. **Fix `F-M3-05`:** Eliminate corner blue `+` fiducial leaks (`47/257` corner hits, `5` strong blue leaks) inside [`mask_refinement.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/mask_refinement.py#L15-L55).
7. **Execute `F-M3-01` (Phase 7 GT Pilot):** Manually annotate the 18 stratified images (`36` patches) defined in [`module3_audit.md`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module3_audit.md#L113-L137) to quantify true IoU, Dice, Precision, Recall, and BG FP rates.
8. **Address `F-M3-02` in M4 Design:** Incorporate touching-particle instance splitting (distance-transform watershed / solidity & concavity gating) so `50k–162k px` fused mats are never reported as single giant particles.
9. **Enforce `F-M1-01` Scope Gate in M4:** Explicitly flag/isolate sub-Nyquist classes (`53 M`, `75 M`, `106 M`, marginal `150 M`) in all Module 4 feature tables and PSD reports rather than reporting single-grain size estimates below optical resolution.
