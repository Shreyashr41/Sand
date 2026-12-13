# Phase 8 — Scientific, Physical Measurement & Live-Camera Readiness Limitations

**Audit Scope:** SandVision Pre-Module-4 Audit (`53 M` – `1700 M` across Modules 0–3, `N = 259` raw / `257` accepted images)  
**Hardware / Acquisition Context:** OPPO K13 5G (`3072 × 4096` px, `27mm f/1.8`), 7 × 9 physical grid (`25.4 mm` cells, `177.8 × 228.6 mm`)

---

## 1. Summary Table of Scientific & Measurement Limitations

| ID | Limitation Domain | Severity | Measurable Impact in Current Dataset | Required Before Module 4? |
|---|---|---|---|---|
| **SCI-01** | Optical spatial resolution & Nyquist limit (`53–150 µm` classes) | **Critical** | `53 µm` = `0.68–0.84 px` (med `0.77 px`); `75 µm` = `1.10 px`; `106 µm` = `1.55 px` (`< 2 px` Nyquist). `257/257` crops carry `low_resolution_warning=True` | **Yes** (scope/disclaimer & bin gating) |
| **SCI-02** | Reference-free proxy metrics ≠ segmentation accuracy | **Critical** | `0/257` images have `ground_truth_available=True`; `IoU/Dice/Precision/Recall` are `null`. `color` selection shows upward `s_bg` score bias | **Yes** (pilot pixel GT required) |
| **SCI-03** | Particle contact, touching clumps & overlapping grains | **High** | `53 M–150 M` median `component_area_max` = `13,614–47,859 px` (`max = 162,477 px`) due to touching grains + `close_ksize=3` + hole fill (`≤2500 px`) | **Yes** (watershed / clump handling in M4) |
| **SCI-04** | Absent camera intrinsics & radial/tangential lens distortion | **High** | `intrinsic_undistortion_applied=False` (`259/259`); no checkerboard intrinsics (`camera_matrix`, `dist_coeffs`) for `27mm f/1.8` phone optics | **No** (document uncertainty budget; calibrate for production) |
| **SCI-05** | Missing physical capture-session IDs & temporal split leakage risk | **High** | `capture_session_id=""` (`259/259`); all `259` frames captured in `73 min` on `2026-10-28`; `85` pairs `≤60 s` apart (incl. `0 s` bursts) cross train/val/test | **No** (critical before ML training; acceptable for deterministic CV rules) |
| **SCI-06** | Planar homography limits, non-zero height parallax & out-of-plane error | **Medium** | Calibration uses 4 outer corner markers only (`nonuniform_scaling_fraction` `0.14%–1.81%` on accepted); no dense internal grid-intersection homography fit | **No** (bounded on flat sheets, fails on thick beds/belt) |
| **SCI-07** | Camera height unknown (`camera_height=None`) & scale-drift exposure | **Medium** | `259/259` lack physical working-distance metadata; scale depends entirely on grid sheet being co-planar with particles | **No** (must fix for belt camera without printed grid) |
| **SCI-08** | Lighting, shadows, specular quartz & background-color sensitivity | **Medium** | Translucent quartz near paper luminance relies on `ΔE`/chroma; bilateral blur (`d=5`) + dark shadows cause over-merging (`106 M–150 M` `color` blobs) | **No** (document & validate against GT) |
| **SCI-09** | 2D projected equivalent diameter vs. 3D ASTM/ISO sieve aperture | **Medium** | Sieve retention measures minimum/intermediate cross-section ($b$-axis), while overhead 2D imaging observes random projected $(a \times b)$ / resting orientation | **Yes** (empirical shape-factor calibration in M4/M5) |
| **SCI-10** | Live-camera & industrial conveyor belt readiness gap | **High** | [`live_runner.py`](file:///D:/Projects/Sand%20Incubin/src/viewer/live_runner.py) runs synchronous single-frame M1→M2→M3 at ~`3–6 s/frame` (`~0.2 FPS`), requires 4 printed blue `+` marks, lacks motion-blur/shutter/belt-speed models | **No** (required before industrial deployment, not offline M4 math) |
| **SCI-11** | Module 2 tautological detail-preservation reporting & neutral grain loss | **Medium** | [`pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L480-L487) compares `contrast_enhanced` vs `segmentation_ready`, forcing `1.0000` on `257/257`; synthetic test shows `56.7%` contrast loss on neutral grains crossing grid lines | **Yes** (fix evaluation baseline before relying on M2 QA gates) |

---

## 2. Detailed Technical Analysis (All 11 Audit Axes)

### 2.1 Sub-Pixel Optical Resolution Limits (`53 µm`, `75 µm`, `106 µm`, `150 µm`) — **Critical**
Across the **257 accepted crops** (`status == "processed"` in [`preprocessing_manifest.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/preprocessing_manifest.csv)), physical pixel scale ranges from **`63.44 µm/px` to `78.42 µm/px`** (median **`68.40 µm/px`**, mean **`68.53 µm/px`**).

| Nominal Sieve Size | Expected Grain Diameter (`min..max` px at `78.42..63.44 µm/px`) | Median Diameter (px) | Equiv. Disk Area at `68.40 µm/px` | Nyquist (`≥ 2.0 px`) Status | Physical Measurement Validity |
|---:|---:|---:|---:|---|---|
| **53 µm** | `0.68 – 0.84 px` | `0.77 px` | `0.47 px²` | **FAIL (Sub-pixel)** | **Unmeasurable individually.** `1 px` equals `68.4 µm` (`+29%` diameter bias); quantized to integer pixels or merged clumps. |
| **75 µm** | `0.96 – 1.18 px` | `1.10 px` | `0.94 px²` | **FAIL (< 2 px)** | Single grains occupy ~1 pixel; area quantization error exceeds `±50–100%`. |
| **106 µm** | `1.35 – 1.67 px` | `1.55 px` | `1.89 px²` | **FAIL (< 2 px)** | Below Nyquist sampling; edge localization and shape descriptors (circularity, aspect ratio) are pixel-aliased. |
| **150 µm** | `1.91 – 2.36 px` | `2.19 px` | `3.78 px²` | **BORDERLINE (~2 px)** | Marginal at `78.4 µm/px`; shape descriptors unreliable (`3–4 px²`), coarse area estimates feasible with bias. |
| **212 µm** | `2.70 – 3.34 px` | `3.10 px` | `7.55 px²` | **PASS** | Area quantization still ~`±20–30%` per isolated grain; morphological smoothing sensitive. |
| **425 µm** | `5.42 – 6.70 px` | `6.21 px` | `30.33 px²` | **PASS** | Reliable size estimation; moderate perimeter/shape accuracy. |
| **600 µm** | `7.65 – 9.46 px` | `8.77 px` | `60.44 px²` | **PASS** | Reliable size and basic shape descriptors. |
| **850 µm** | `10.84 – 13.40 px` | `12.43 px` | `121.30 px²` | **PASS** | High-confidence grain geometry. |
| **1700 µm** | `21.68 – 26.80 px` | `24.86 px` | `485.21 px²` | **PASS** | High-confidence grain area, diameter, and shape descriptors. |

**Scientific Conclusion:** `53 µm` particles **cannot be individually measured** at current camera working distance (`~68.4 µm/px`). Any Module 4 output for `53 M` (and `75 M` / `106 M`) will predominantly measure pixel-quantized specks, multi-grain touching clusters, or background artifacts rather than true single-particle PSD unless higher-magnification macro optics (`≤ 10–15 µm/px`) are used.

---

### 2.2 Calibration Coverage, Scale Stability & Missing `camera_height` — **Medium**
- [`camera_metadata.py`](file:///D:/Projects/Sand%20Incubin/src/acquisition/camera_metadata.py#L9-L13) leaves `camera_height = None` across all `259/259` images (correctly refusing to treat GPS altitude as height).
- In [`calibration.json`](file:///D:/Projects/Sand%20Incubin/dataset/calibration/calibration.json), `calibrated_count = 258` mistakenly includes the **rejected** blank sheet `106 M/IMG20261028151631.jpg` (`review`, `homography_cond = 3,027,208.76 > 1e6`, `mpp = 145.90 µm/px`, `nonuniform_scaling_fraction = 0.0741`). This inflates reported dataset `max_microns_per_pixel` to `145.90 µm/px` when accepted crops only span `63.44–78.42 µm/px`.
- Calibration relies on a single global `7 × 9` printed sheet scale; there is no metric verification at interior grid intersections or thickness-corrected focal plane offset.

---

### 2.3 Lens Distortion & Missing Camera Intrinsics — **High**
- [`undistort_with_intrinsics()`](file:///D:/Projects/Sand%20Incubin/src/calibration.py#L40-L75) is an unpopulated extension hook: `intrinsic_undistortion_applied = False` across **`259/259`** records.
- The OPPO K13 5G `27mm f/1.8` wide-angle smartphone lens exhibits non-zero radial distortion toward image edges. Because corner fiducials span large fractions of the `3072 × 4096` sensor (`~14–90%`), perspective homography aligns only the 4 outer corners (`TL, TR, BR, BL`) while barrel/pincushion bow curves interior grid lines (`1–3 px` bowing observed near perimeter) and introduces spatially varying µm/px error across cells.

---

### 2.4 Perspective Projection & Planar Homography Assumptions — **Medium**
- Homography maps 4 co-planar fiducial points on the paper plane to a `7:9` target rectangle (`nonuniform_scaling_fraction = 0.0014 – 0.0181` on accepted crops, `cond = 29,652 – 269,580`).
- Two physical failure modes remain unmodeled:
  1. **3D Grain Height Parallax:** Tall grains (`1700 µm` = `1.7 mm` height above paper) imaged off-nadir exhibit radial parallax displacement relative to the paper plane.
  2. **Paper Curl / Sheet Non-Planarity:** Any curvature in the printed grid sheet invalidates global projective linearity between the 4 corner markers.

---

### 2.5 Illumination, Specular Reflections, Shadows & Grain Contrast — **Medium**
- Module 2 corrects smooth illumination gradients (`gaussian_sigma=95.0`) and enhances local contrast (`CLAHE clip_limit=1.35`), followed by bilateral denoising (`d=5`).
- In [`run_m2_m3_visual_audit.py`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/run_m2_m3_visual_audit.py) and `segmentation_report.csv`:
  - Translucent/pale quartz grains have low grayscale contrast against the `~195` gray paper sheet; Module 3 compensates via `CIELAB` `ΔE` (`color` and `illumination_aware`).
  - However, `color` takes a logical OR across weighted `ΔE`, HSV saturation/value, and RGB distance, causing dark shadows or warm paper shading in `53 M – 150 M` to over-label large multi-centimeter regions (`component_area_max` up to `162,477 px`).
  - Meanwhile, [`background_analysis.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/background_analysis.py#L142-L149) leaves OpenCV `L*` unscaled (`0..255` instead of `0..100`), amplifying `ΔL*` by `2.55×` relative to `a*, b*` chroma deviations.

---

### 2.6 Particle Overlap, Contact & Morphological Merging — **High**
- Module 3 produces **semantic binary masks** (`{0, 255}` foreground vs background), **not instance-separated grains**.
- In [`config/segmentation.yaml`](file:///D:/Projects/Sand%20Incubin/config/segmentation.yaml#L92-L111), `close_ksize: 3` + `fill_holes: true` (`max_hole_area_px: 2500`) + `category_min_component_area["53 M"] = 1` connects densely scattered grains separated by `≤ 2 px`.
- Quantitative evidence from [`segmentation_report.csv`](file:///D:/Projects/Sand%20Incubin/outputs/reports/module3/segmentation_report.csv):
  - `53 M`: median `component_area_max = 47,859 px` (`max = 53,962 px`), despite single `53 µm` grain theoretical area `< 1 px²`.
  - `75 M` / `106 M` / `150 M`: `component_area_max` reaches `162,152 px` / `153,723 px` / `162,477 px` (~`7.6 cm²` single connected component!).
  - Even `850 M` reaches `component_area_max = 55,640 px` (`~460×` a single `850 µm` grain).
- **Consequence for Module 4:** Direct connected-component area/diameter measurement without touching-particle separation (distance-transform watershed, concavity splitting, or cluster rejection) will severely overestimate coarse particle fractions and bias PSD curves rightward.

---

### 2.7 2D Projected Area vs. 3D Sieve Size Equivalence — **Medium**
- Ground-truth labels (`53 M` .. `1700 M`) correspond to **square-mesh sieve apertures**, which physically sort particles predominantly by their **intermediate triaxial dimension** ($d_I$, passing diagonally through aperture $s$ when $d_I \lesssim \sqrt{2} s$ depending on flatness).
- Overhead 2D microscopy/photography measures the **stable resting projection** $(d_L \times d_I)$, where particles rest with their shortest axis vertical and expose their largest cross-sectional area ($A_{2D} \approx \frac{\pi}{4} d_L d_I$).
- Consequently, raw 2D equivalent circular diameter $d_{eq} = \sqrt{4 A / \pi}$ systematically exceeds nominal sieve opening $s$ for elongated/angular sand grains, and volume-weighted PSD ($V \propto d^3$) requires empirical shape-factor calibration rather than equating $d_{eq} \equiv s$.

---

### 2.8 Missing `capture_session_id` & Temporal Split Leakage Risk — **High**
- Verified in [`dataset_summary.json`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/dataset_summary.json#L169-L171) and `module0_metrics.json`:
  - `capture_session_id` is blank/null for **`259/259`** images.
  - All `259` raw photos were captured in a **single 73-minute window on `2026-10-28` (`14:49:02` – `16:02:17`)** on the same camera (`OPPO K13 5G`).
  - While deterministic pHash clustering (`hamming ≤ 8`) keeps all `288` within-category near-duplicate pairs in the same split (`0` duplicate-pair leakage), **85 image pairs** captured within `≤ 60 s` (including `0 s` burst pairs such as `IMG20261028152223.jpg` in `train` vs `IMG20261028152223_01.jpg` in `test`) cross train/validation/test splits whenever camera shake pushes Hamming distance above `8`.
  - Additionally, greedy cluster packing gives `53 M` an imbalanced split (`train=14, validation=1 [4.2%], test=9 [37.5%]`), and `10` cross-category near-pHash pairs exist in `duplicate_report.csv`.
- **Impact:** Deterministic CV algorithms (Modules 1–3) do not train on splits so current metrics are unaffected, **but any supervised ML model (Module 5/6) trained on current `splits/*.csv` faces severe physical-tray and session leakage unless independent physical-session metadata are collected.**

---

### 2.9 Unvalidated Reference-Free Metrics & Proxy Selection Asymmetry — **Critical**
- In Module 2 (`quality_report.csv`), `edge_preservation_score = 1.0000`, `gradient_magnitude_retention = 1.0000`, and `laplacian_variance_retention = 1.0000` on **`257/257`** images solely because [`pipeline.py`](file:///D:/Projects/Sand%20Incubin/src/enhancement/pipeline.py#L480-L487) passes `contrast_enhanced` (not `original_crop`) as `reference_bgr`. True `original_crop` vs `segmentation_ready` retention differs substantially because bilateral filtering + CLAHE alter local gradients and contrast.
- In Module 3 (`segmentation_report.csv`), `ground_truth_available = False` (`257/257`), `metric_kind = "proxy_no_ground_truth"`. Proxy scores (`0.818–0.942`) measure heuristic cleanliness/agreement only—not pixel accuracy (IoU/Dice/F1)—and `s_bg` (25% weight) systematically rewards `color`'s broader masks (`12.46%` FG) by moving ambiguous dark pixels out of the background pool.
- Moreover, `grid_damage_warning` never triggers (`0/257`) even when `grid_preserved_fraction` drops to `7.4%` (`1700 M`) because of the `uncertain_frac > 0.05` conjunction guard in [`mask_refinement.py`](file:///D:/Projects/Sand%20Incubin/src/segmentation/mask_refinement.py#L151-L154).

---

### 2.10 Live-Camera & Industrial Conveyor Belt Readiness Gap — **High**
Inspection of [`live_runner.py`](file:///D:/Projects/Sand%20Incubin/src/viewer/live_runner.py) and pipeline timing manifests confirms the system is an **offline laboratory prototype**, not ready for industrial conveyor deployment:
1. **Latency / Throughput:** Single-frame M1→M2→M3 execution takes ~`3–6 s` (`0.16–0.33 FPS`) at `~7 MP`; real-time belt inspection typically requires `15–60 FPS` (`16–66 ms/frame`).
2. **Hard Dependency on Printed `7 × 9` Sheet + Blue Crosshairs:** Moving belts lack stationary 4-corner `+` markers; calling `bypass_m1=True` sets `pixels_per_inch = 0.0` and `microns_per_pixel = 0.0`, disabling metric sizing.
3. **Motion Blur & Rolling Shutter:** No exposure-time / belt-speed motion-blur model (`Δx = v_belt × t_exp`), no global-shutter enforcement, no LED strobe synchronization, and no frame-to-frame particle tracking / de-duplication across overlapping FOV frames.
4. **Dust, Vibration & Belt Texture:** Conveyor rubber/steel/PVC surfaces exhibit scratches, specular glare, and vibration jitter absent from clean white `7 × 9` paper sheets.

---

### 2.11 Downstream Risk Summary for Module 4 (Feature Extraction & Size Estimation)
Before Module 4 relies on Module 3 masks for quantitative granulometry:
1. **Explicitly gate or flag sub-Nyquist classes (`53 M`, `75 M`, `106 M`)** rather than treating `1 px` blobs as true sieve diameters.
2. **Implement touching-particle separation / cluster filtering** so `50,000–160,000 px` merged foreground components do not masquerade as centimeter-scale boulders.
3. **Execute the Phase 7 manual pixel ground-truth pilot** so real IoU/Dice/Precision/Recall bounds replace uncalibrated proxy scores.
