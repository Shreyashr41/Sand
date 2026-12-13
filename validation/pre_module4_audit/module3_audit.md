# Phases 5, 6 & 7 — Module 3 Particle & Background Segmentation Audit

**Audit Timestamp:** 2026-12-13  
**Module Scope:** [`src/segmentation/`](file:///D:/Projects/Sand%20Incubin/src/segmentation/__init__.py), [`config/segmentation.yaml`](file:///D:/Projects/Sand%20Incubin/config/segmentation.yaml), `dataset/segmented/`, [`outputs/reports/module3/segmentation_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module3/segmentation_report.csv)  
**Verification Sources:** [`m2_m3_audit_data.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/m2_m3_audit_data.json), `task-2056` corner/report audit, visual inspection of all **10** sheets under [`validation/pre_module4_audit/visual/`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual)  
**Module 3 Readiness Status:** **`NEEDS CORRECTION`**

---

## 1. Executive Summary

Module 3 generates deterministic binary masks (`uint8`, strictly `{0, 255}`, `0` invalid pixels, `0` dimension/ID mismatches) across all **257** Module 2 outputs (`257/257 accepted`, `0 review`, `0 errors`). Visually, coarse categories (`425 M`, `600 M`, `850 M`, `1700 M`) show strong foreground/background separation under `illumination_aware`.

However, **five critical/high findings block direct quantitative particle sizing in Module 4 without upstream correction or downstream filtering**:
1. **Zero Ground-Truth Validation (`F-M3-01`, Critical):** `ground_truth_available = False` (`257/257`). `IoU`, `Dice`, `Precision`, and `Recall` are all `null`. Reported `composite_proxy_score` (`0.818–0.942`) measures only internal consistency and heuristic cleanliness — **never segmentation accuracy**.
2. **Massive Merged/Touching Particle Blobs (`F-M3-02`, Critical):** Masks are semantic FG/BG only. Combining `close_ksize=3`, `fill_holes` (`<= 2500 px`), and `category_min_component_area=1` (`53 M`) produces single connected components up to **`53,962 px`** (`53 M`), **`162,152 px`** (`75 M`), **`153,723 px`** (`106 M`), **`162,477 px`** (`150 M`), and **`55,640 px`** (`850 M`).
3. **Proxy-Score Selection Bias (`F-M3-03`, High):** `quality.py`'s `s_bg` (`25%` weight) rewards moving dark paper shading/noise into FG, picking `color` on **`79/101` (`78.2%`)** of `53–106 M` frames despite `color` exhibiting the highest speckle noise (`0.2825`), lowest edge alignment (`0.9296`), and heavy residual grid pickup.
4. **CIELAB `L*` Scale Mismatch (`F-M3-04`, High):** [`background_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/background_analysis.py#L142-L149) leaves OpenCV `L` in `0..255` instead of scaling `L*` to `0..100` (unlike [`color_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/color_analysis.py#L45)), inflating `ΔL*` by `2.55×` relative to `a*, b*`.
5. **Corner Blue `+` Fiducial Leakage (`F-M3-05`, High):** **`47 / 257` (`18.3%`)** masks contain `>= 500 px` foreground inside `3.5%` corner margin boxes, including **5 images (`75 M`, `850 M`)** retaining `162–441` strong blue fiducial pixels (`4,000+ px` corner blobs) because merged shadows pull `blue_ratio < 0.25`.

---

## 2. Phase 5 — Quantitative Verification Tables

### 2.1 Structural Integrity & Method Selection (`N = 257`)

| Check | Result (`N = 257`) | Status |
|---|---|---|
| M2 → M3 exact 1:1 pairing & deliverable files | `257 / 257` (`0` missing, `0` decode failures) | **PASS** |
| Exact `uint8` binary encoding (`{0, 255}` only) | `257 / 257` (`invalid_pixel_count = 0`) | **PASS** |
| Dimensions & calibration metadata preserved | `257 / 257` (`0` mismatches) | **PASS** |
| Method selection counts | `illumination_aware: 135`, `color: 83`, `adaptive_gaussian: 25`, `otsu: 14` | **INFO** |
| `grid_damage_warning == True` | **`0 / 257`** (dead-zone bug, see `F-M3-06`) | **FAIL** |
| `ground_truth_available == True` | **`0 / 257`** (`metric_kind = "proxy_no_ground_truth"`) | **WARN** |
| Runtime latency (`processing_time_ms`) | `1,942 – 10,369 ms` (med **`4,317 ms`**, ~`0.23 FPS`) | **INFO** |

### 2.2 Per-Category Segmentation Statistics ([`segmentation_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module3/segmentation_report.csv))

| Category | `n` | Selected Methods | FG % (`min..med..max`) | CC Count (med) | `component_area_max` (`med / max` px) | Proxy Score (`med`) | `grid_preserved` (`med / min`) | `removed_small` (med) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `53 M` | 24 | `color`:16, `adapt_gauss`:8 | `11.38..13.39..14.68` | `13,604` | `47,859 / 53,962` | `0.874` | `0.288 / 0.221` | `0` |
| `75 M` | 34 | `color`:33, `adapt_gauss`:1 | `12.21..15.18..17.31` | `14,236` | `45,408 / 162,152` | `0.865` | `0.334 / 0.267` | `1,025` |
| `106 M` | 43 | `color`:30, `adapt_gauss`:11, `otsu`:2 | `10.76..13.66..17.46` | `14,174` | `21,005 / 153,723` | `0.874` | `0.327 / 0.241` | `796` |
| `150 M` | 36 | `illumi`:17, `otsu`:10, `adapt_gauss`:5, `color`:4 | `11.04..12.14..15.20` | `5,292` | `13,614 / 162,477` | `0.885` | `0.381 / 0.288` | `534` |
| `212 M` | 33 | `illumi`:31, `otsu`:2 | `3.73..5.56..6.12` | `1,977` | `4,399 / 8,405` | `0.928` | `0.185 / 0.110` | `572` |
| `425 M` | 11 | `illumi`:11 | `7.58..7.82..8.23` | `1,420` | `6,949 / 13,927` | `0.935` | `0.206 / 0.180` | `655` |
| `600 M` | 30 | `illumi`:30 | `4.82..5.31..5.53` | `860` | `6,922 / 21,078` | `0.936` | `0.123 / 0.100` | `855` |
| `850 M` | 30 | `illumi`:30 | `4.47..4.97..5.54` | `751` | `8,416 / 55,640` | `0.928` | `0.126 / 0.082` | `744` |
| `1700 M` | 16 | `illumi`:16 | `3.28..3.42..3.58` | `473` | `17,970 / 25,394` | `0.920` | `0.073 / 0.057` | `2,158` |

### 2.3 Proxy-Score Selection Asymmetry (18-Image Controlled Benchmark, `m2_m3_audit_data.json`)

| Candidate Method | Mean FG % | Mean `bg_contam` | Mean `edge_align` | Mean `noise_est` | `s_fg` | `s_bg` | `s_noise` | `s_cons` | Composite `score` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `otsu` | `8.74%` | `0.0263` | **`0.9436`** | **`0.0732`** | `1.000` | `0.6707` | `0.9552` | `0.7627` | `0.8613` |
| `adaptive_gaussian` | `10.39%` | `0.0161` | `0.9364` | `0.2080` | `1.000` | `0.7984` | `0.8554` | `0.7915` | `0.8807` |
| `illumination_aware` | `10.07%` | `0.0166` | `0.9378` | `0.1498` | `1.000` | `0.7922` | `0.8980` | **`0.8375`** | `0.8928` |
| `color` | **`11.81%`** | **`0.0091`** | **`0.9296`** | **`0.2825`** | `1.000` | **`0.8862`** | `0.8135` | `0.7933` | **`0.8949`** |

Because `s_fg` stays `1.0` across `1%..35%` FG coverage and `s_bg` (`weight=0.25`) drops linearly as residual dark paper pixels remain labeled BG, `color` wins the highest composite score even while adding nearly `2×` speckle noise (`0.2825` vs `0.1498`) and lowering edge alignment (`0.9296` vs `0.9378`).

---

## 3. Phase 6 — Visual Inspection Summary Across All 9 Categories + 1:1 Zoom

All **10** multi-panel visual audit sheets under [`validation/pre_module4_audit/visual/`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual) (`Original M1 Crop`, `M2 Segmentation Ready`, `M2 Minimal Enhanced`, `M3 Grid Mask Overlay`, `Selected Raw Mask`, `Refined Final Mask`, `Green Particle Overlay`) were directly inspected:

| Category Sheet | Visual Observations | Key Defects Seen |
|---|---|---|
| [`audit_53_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_53_M.png) | Dense carpet of sub-pixel silt; same physical sand pour visible across consecutive shots (`144920` vs `144945`). `color` raw masks trace strong `7 × 9` grid lines. | Continuous merged mats (`48k–54k px`), heavy grid-residue reliance on `_apply_grid_awareness`, corner shadows. |
| [`audit_75_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_75_M.png) | Dense fine grain clusters; `color` selected `33/34` times. Strong `BR/TR/TL` blue `+` corner marker spikes visible in masks (`145553`, `145633`, `145845`, `150540`). | Corner fiducial leaks (`162–441` blue px inside `4204–4598 px` corner blobs), grid intersection speckles, up to `162k px` merged clusters. |
| [`audit_106_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_106_M.png) | Mix of `color` (`30`) and `adaptive_gaussian` (`11`). Strong `7 × 9` grid trace in `color` raw masks largely cleaned in final mask. | Persistent top-corner border/fiducial pixels (`479–4385 px` in `TR/TL`) and large multi-grain bridges (`153k px` max). |
| [`audit_150_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_150_M.png) | `otsu` (`10`) vs `illumi` (`17`). In `IMG20261028153502.jpg` (`otsu`), a dark paper-shading illumination gradient along the right edge turns into a large false-positive foreground band. | Illumination-edge band false positive (`otsu`), touching clumps (`162,477 px` max). |
| [`audit_212_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_212_M.png) | Discrete grains visible (`~3.1 px` dia); `illumination_aware` (`31/33`) produces sharp foreground overlays with clean paper separation. | `TR` corner border/shadow streaks (`634–1315 px` across 23 frames) and small clumps (`<= 8405 px`). |
| [`audit_425_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_425_M.png) & [`audit_zoom_1to1_samples.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_zoom_1to1_samples.png) | Clean grain outline fidelity (`6.2 px` dia). 1:1 zoom reveals (a) touching quartz grains fused into multi-grain chains, and (b) bright specular reflections inside pale grains leaving unfilled notched holes. | Touching-grain merging (`13,927 px` max) and un-filled bright specular grain centers. |
| [`audit_600_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_600_M.png) | Clean `illumination_aware` (`30/30`) separation; distinct sand aggregates; corner `+` fiducials properly excluded. | Minimal artifacts; isolated cluster touching (`21k px` max). |
| [`audit_850_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_850_M.png) | Sharp individual coarse grains (`12.4 px` dia); `28/30` clean margins, **but `IMG20261028155244.jpg` and `IMG20261028155631.jpg` retain full `BL` blue `+` fiducial blobs** (`3,944–4,062 px`, `215–219` blue px). | `BL` fiducial retention (`2` frames) and occasional `55k px` touching clump. |
| [`audit_1700_M.png`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/visual/audit_1700_M.png) | Large pebbles (`25 px` dia) cleanly outlined (`16/16 illumination_aware`), blue corner fiducials excluded (`TR/BR/TL=0`), **but faint paper smudge/dust clouds (`155902`, `155956` upper-center) generate tiny speckle FPs**, and `grid_preserved_fraction` drops to `5.7–10.1%` without triggering `grid_damage_warning`. | Paper smudge dust speckles, aggressive on-grid erosion (`92.7%` median grid suppression) with silent warning. |

---

## 4. Audit Findings

| Finding ID | Severity | File / Artifact | Evidence | Why It Matters | Recommended Correction | Required Before M4? |
|---|---|---|---|---|---|---|
| **F-M3-01** | **Critical** | [`outputs/reports/module3/segmentation_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module3/segmentation_report.csv) | `ground_truth_available=False` on `257/257` rows (`iou=null`, `dice=null`, `precision=null`, `recall=null`). | Proxy metrics (`0.818–0.942`) cannot distinguish over-segmentation (`color` grid/shadow inflation) from true particle recall. | Execute the **Phase 7 Ground-Truth Pilot** (18 stratified images below) to establish empirical IoU/Dice/F1 bounds before trusting M4 sizing. | **Yes** |
| **F-M3-02** | **Critical** | [`config/segmentation.yaml`](file:///D:/Projects/Sand%20Incubin/config/segmentation.yaml#L92-L111), [`src/segmentation/morphology.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/morphology.py) | `component_area_max` reaches `53,962 px` (`53 M`), `162,152 px` (`75 M`), `162,477 px` (`150 M`), `55,640 px` (`850 M`) due to `close_ksize=3`, hole fill (`<=2500 px`), and no watershed splitting. | Feeding raw connected components directly into Module 4 area/diameter estimation mistakes fused mats for massive particles and skews PSD curves upward. | Implement touching-particle splitting (distance-transform watershed / concavity separation) and clump flagging inside Module 4 (or an instance step). | **Yes** |
| **F-M3-03** | **High** | [`src/segmentation/quality.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/quality.py#L118-L142) | `s_fg=1.0` up to `35%` FG + `s_bg` (`25%` wt) picks `color` on `79/101` (`53–106 M`) frames despite highest `noise_est` (`0.2825`) and lowest `edge_align` (`0.9296`). | Systematically biases fine classes toward over-segmented masks carrying heavy grid residue and shadow fringes. | Re-weight selection against grid overlap/noise inflation or constrain `color` thresholds & `s_bg` scoring asymmetry. | **Yes** |
| **F-M3-04** | **High** | [`src/segmentation/background_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/background_analysis.py#L142-L149) | Leaves OpenCV `L` in `0..255` (`2.55×` true `L*`) and computes `d_l = bg_f - lab[:,:,0]` mixing grayscale `bg_f` with `L`. | Over-weights luminance drops by `2.55×` vs `a*, b*` chroma deviations relative to [`color_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/color_analysis.py#L45) (`L * 100/255`). | Scale `L*` to `0..100` (`* 100.0/255.0`) and `a*, b*` via `- 128.0` consistently, and retune `chroma_delta_e_threshold`. | **Yes** |
| **F-M3-05** | **High** | [`src/segmentation/mask_refinement.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/mask_refinement.py#L15-L55) | `47/257 (18.3%)` masks retain `>= 500 px` in `3.5%` corner boxes; `5/257` retain `162–441` strong blue fiducial pixels (`75 M/145845`, `850 M/155244`) where merged dark pixels drop `blue_ratio < 0.25`. | Unremoved corner calibration crosshairs add spurious `~4,000 px` "coarse" particles (`~4.4 mm` equiv. dia!) into fine-sand distributions. | Zero out pixels within morphological neighborhood of detected blue pixels or use M1's exact `detected_corners` inverse-warped ROI mask directly. | **Yes** |
| **F-M3-06** | **Medium** | [`src/segmentation/mask_refinement.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/mask_refinement.py#L151-L154) | `grid_damage_warning` is `False` on `257/257`, even in `1700 M` where `grid_preserved_fraction` falls to `0.057–0.101` (`90–94%` suppressed), because `uncertain_frac <= 0.0255 < 0.05`. | High-loss grid clipping of coarse grains goes completely unreported in QA flags. | Trigger `grid_damage_warning` when `grid_preserved_fraction < 0.25` and `cut_adjacent_count > threshold` without gating on global `uncertain_frac > 0.05`. | **No** |
| **F-M3-07** | **Medium** | Visual sheets (`150 M`, `425 M`, `1700 M`) | `otsu` edge shadow band (`150 M/153502`), paper dust smudge speckles (`1700 M/155902`), notched bright specular grain centers (`425 M`). | Causes minor over-estimation of count (`1700 M` dust) and slight circularity/area underestimate on specular quartz. | Add border-vignette guard in `otsu`/selection, specular fill heuristic, and foreground dust filtering. | **No** |

---

## 5. Phase 7 — Ground-Truth Pilot Validation Protocol (Ready-to-Execute Spec)

**Current GT Status:** **`0 / 257` annotated** (`ground_truth_available = False`). Manual pixel labeling was strictly outside this read-only audit, so **no IoU/Dice metrics exist yet**.

### 5.1 Stratified 18-Image Pilot Set (2 per Category: Median-Score + Lowest/Alt-Method)

Annotate two `512 × 512 px` representative crops per image (`1` grain-dense interior crop + `1` grid-line-crossing crop = `36` patches total across `18` images, ~`9.4 Mpx` total) aligned directly to `dataset/processed/<cat>/<filename>` (native `3072×...` warp geometry):

| Category | Image 1 (Median Proxy Score) | Image 2 (Lowest Score / Alt Method) | Primary Annotation Focus |
|---|---|---|---|
| `53 M` | `IMG20261028144935.jpg` (`adaptive_gaussian`, `q=0.874`) | `IMG20261028144945.jpg` (`color`, `q=0.864`) | Mat vs background separation; residual grid trace |
| `75 M` | `IMG20261028145754.jpg` (`color`, `q=0.865`) | `IMG20261028145606.jpg` (`color`, `q=0.850`, `amax=152k`) | Shadow/corner fiducial FP rate; clump boundary |
| `106 M` | `IMG20261028152245_01.jpg` (`color`, `q=0.874`) | `IMG20261028150727.jpg` (`color`, `q=0.853`) | Residual grid pickup & fine-cluster separation |
| `150 M` | `IMG20261028153534.jpg` (`illumination_aware`, `q=0.887`) | `IMG20261028153423.jpg` (`otsu`, `q=0.818`) | `otsu` edge shadow bias vs `illumi` recall |
| `212 M` | `IMG20261028154036_01.jpg` (`illumination_aware`, `q=0.928`) | `IMG20261028154005.jpg` (`otsu`, `q=0.847`) | Individual grain boundary precision (`3.1 px`) |
| `425 M` | `IMG20261028154418.jpg` (`illumination_aware`, `q=0.935`) | `IMG20261028154404.jpg` (`illumination_aware`, `q=0.930`) | Touching-grain neck splits & specular centers |
| `600 M` | `IMG20261028155125.jpg` (`illumination_aware`, `q=0.937`) | `IMG20261028155050.jpg` (`illumination_aware`, `q=0.927`) | Grid-crossing grain completeness |
| `850 M` | `IMG20261028155354.jpg` (`illumination_aware`, `q=0.929`) | `IMG20261028155536.jpg` (`illumination_aware`, `q=0.906`) | Crossing-grain recall & corner exclusion |
| `1700 M` | `IMG20261028155956.jpg` (`illumination_aware`, `q=0.921`) | `IMG20261028155903.jpg` (`illumination_aware`, `q=0.913`) | Smudge dust FPs & grid-line grain preservation |

### 5.2 Ground-Truth Acceptance Criteria Before Full Module 4 Benchmarking
1. **Pixel Metrics (`>= 212 M`):** Overall IoU `>= 0.78`, Dice `>= 0.87`, Background False-Positive Rate `<= 1.5%`, Grid-Zone Recall `>= 0.75`.
2. **Instance / Count Parity (`>= 425 M`):** Post-watershed instance count error within `±15%` of manual grain counts per patch.
3. **Sub-Nyquist Reporting (`53 M–106 M`):** Use pixel GT solely to quantify **bulk sand-coverage area & background FP rate**, not single-grain diameter precision.

---

## 6. Module 3 Readiness Verdict

**Status:** **`NEEDS CORRECTION`**

Module 3 executes deterministically (`257/257` valid `{0, 255}` masks), **but cannot pass directly into unconstrained Module 4 particle-size metrology** until: (a) proxy selection bias (`F-M3-03`) and LAB scaling (`F-M3-04`) are fixed, (b) corner fiducials are reliably excluded (`F-M3-05`), (c) touching/merged clusters (`F-M3-02`) are separated via watershed/instance logic in Module 4, and (d) the Phase 7 pixel ground-truth pilot (`F-M3-01`) quantifies true IoU/Dice/F1.
