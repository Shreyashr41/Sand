# Phase 2 — Module 0 Dataset Management Audit

**Audit Timestamp:** 2026-12-13  
**Module Scope:** [`src/dataset_manager/`](file:///D:/Projects/Sand%20Incubin/src/dataset_manager/__init__.py), [`config/dataset.yaml`](file:///D:/Projects/Sand%20Incubin/config/dataset.yaml), `dataset/manifests/`, `dataset/duplicates/`, `dataset/splits/`  
**Verification Sources:** Read-only verification script [`module0_audit.py`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module0_audit.py) -> [`module0_metrics.json`](file:///D:/Projects/Sand%20Incubin/validation/pre_module4_audit/module0_metrics.json)  
**Module 0 Readiness Status:** **`PASS WITH LIMITATIONS`**

---

## 1. Executive Summary

Module 0 (`dataset_manager`) accurately inventories all **259** raw images in [`Raw Images/`](file:///D:/Projects/Sand%20Incubin/Raw%20Images) across all 9 sieve-derived categories (`53 M`–`1700 M`), assigns unique and deterministically reproducible `image_id`s, preserves all exact and near-duplicate files without destructive deletion, strictly excludes [`Mix/`](file:///D:/Projects/Sand%20Incubin/Mix) (`21` files) and the unused photos in [`All photos sand/`](file:///D:/Projects/Sand%20Incubin/All%20photos%20sand) (`382` total raw camera files = `259` assigned + `123` unused), and partitions the dataset into non-overlapping `train/validation/test` splits (`178 / 39 / 42`) with **0** duplicate clusters crossing split boundaries.

However, **`capture_session_id` is blank/null for all 259 images (`259/259`)**, all 259 photos were captured on a single date (`2026-10-28`) over a 73-minute window (`14:49:02`–`16:02:17`), and **85 temporally adjacent pairs (`<= 60 s`, including `0 s` burst pairs)** cross split boundaries. Current splits therefore prevent pHash-duplicate leakage (`hamming <= 8`), **but do NOT guarantee independent physical capture-session or tray-pour separation**. Additionally, large near-duplicate cluster packing leaves `53 M` severely imbalanced (`1` validation image vs `9` test images).

---

## 2. Quantitative Verification Tables

### 2.1 Raw Inventory & Category Alignment (`N = 259`)

| Category | Nominal Sieve (µm) | `Raw Images/` Count | `images.csv` Count | `categories.csv` Count | Valid Resolution (`3072×4096`, 3-ch) |
|---|---:|---:|---:|---:|---:|
| `53 M` | 53 | 24 | 24 | 24 | 24 |
| `75 M` | 75 | 34 | 34 | 34 | 34 |
| `106 M` | 106 | 45 | 45 | 45 | 45 |
| `150 M` | 150 | 36 | 36 | 36 | 36 |
| `212 M` | 212 | 33 | 33 | 33 | 33 |
| `425 M` | 425 | 11 | 11 | 11 | 11 |
| `600 M` | 600 | 30 | 30 | 30 | 30 |
| `850 M` | 850 | 30 | 30 | 30 | 30 |
| `1700 M` | 1700 | 16 | 16 | 16 | 16 |
| **Total** | — | **259** | **259** | **259** | **259** |

- **Manifest Integrity:** `missing_from_manifest = 0`, `extra_in_manifest = 0`, `row_errors = 0`, `root_stray_files = 0`, `nested_files = 0`.
- **ID Stability:** `259/259` `image_id` values are unique and match deterministic SHA-256 recomputation (`image_ids_stable_recomputed = true`).
- **Camera Consistency:** `259/259` report `OPPO K13 5G`, `3072×4096`, 3 RGB channels.

### 2.2 Excluded Folder Verification (`Mix/` & `All photos sand/`)

| Folder | Disk File Count | SHA-256 Overlap w/ `Raw Images/` | Exact Path / Artifact Leaks in Manifests, Splits, M1–M3 | Status |
|---|---:|---:|---:|---|
| [`Mix/`](file:///D:/Projects/Sand%20Incubin/Mix) | 21 | 0 | 0 (`0` exact paths, `0` SHA-256 matches) | **PASS** |
| [`All photos sand/`](file:///D:/Projects/Sand%20Incubin/All%20photos%20sand) | 382 | 259 (`123` unused) | 0 (`0` exact paths across 23 artifact CSV/JSON files) | **PASS** |

*Verification note:* `All photos sand/` is the superset camera dump (`259` photos copied into `Raw Images/` + `123` unused shots); zero `All photos sand/` file paths or unused SHA-256 hashes enter [`images.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/images.csv), [`duplicate_report.csv`](file:///D:/Projects/Sand%20Incubin/dataset/duplicates/duplicate_report.csv), splits, or downstream Modules 1–3.

### 2.3 Duplicate Preservation & Hash Integrity

| Check | Value / Result | Verified? |
|---|---:|---|
| Exact SHA-256 duplicate pairs | `0` | Yes |
| Near-pHash pairs (`hamming <= 8`) | `288` (`140` flagged images, `119` unflagged) | Yes |
| Hamming distance distribution (288 pairs) | `0`: 12, `2`: 45, `4`: 103, `6`: 72, `8`: 56 (sim `0.9688–1.0000`) | Yes |
| Duplicate pairs recomputed independently | `288 / 288` exact pair-set match; `0` integrity errors | Yes |
| Connected components across `288` pairs | `42` components (sizes: `2`:27, `3`:5, `4`:3, `5`:3, `9`:2, `12`:1, `14`:1) | Yes |
| Cross-category near-pHash pairs (`75 M` vs `106 M`) | `10` pairs (`hamming 4–8`, `0` crossing splits) | Yes |
| Files deleted or merged | `0` (`259` raw files retained intact) | Yes |

### 2.4 Train / Validation / Test Split Audit

| Category | Total | Train | Validation | Test | Excluded | Val % | Test % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `53 M` | 24 | 14 | **1** | **9** | 0 | **4.2%** | **37.5%** |
| `75 M` | 34 | 24 | 5 | 5 | 0 | 14.7% | 14.7% |
| `106 M` | 45 | 31 | 7 | 7 | 0 | 15.6% | 15.6% |
| `150 M` | 36 | 25 | 6 | 5 | 0 | 16.7% | 13.9% |
| `212 M` | 33 | 23 | 5 | 5 | 0 | 15.2% | 15.2% |
| `425 M` | 11 | 8 | 2 | 1 | 0 | 18.2% | 9.1% |
| `600 M` | 30 | 21 | 5 | 4 | 0 | 16.7% | 13.3% |
| `850 M` | 30 | 21 | 5 | 4 | 0 | 16.7% | 13.3% |
| `1700 M` | 16 | 11 | 3 | 2 | 0 | 18.8% | 12.5% |
| **Total** | **259** | **178** | **39** | **42** | **0** | **15.1%** | **16.2%** |

- **Deterministic Reproducibility:** Exact 0-row diff against `splitter.py` (`seed = 42`, `163` groups).
- **Duplicate Cluster Split Leakage:** `0 / 43` within-category duplicate components cross splits (`duplicate_components_crossing_splits = 0`).
- **Session Metadata & Temporal Leakage Risk:**
  - `capture_session_id`: **`""` (blank/null) across `259/259` images** (`images.csv`, `splits`, `dataset_summary.json`, `preprocessing_manifest.csv`).
  - **Capture Timeline:** All `259` photos were taken on `2026-10-28` (`14:49:02`–`16:02:17`, 73 minutes total).
  - **Cross-Split Temporal Proximity:** **`85` pairs within `<= 60 s`** cross splits (including `0 s` burst pairs such as `106 M/IMG20261028152223.jpg` in `train` vs `IMG20261028152223_01.jpg` in `test`, and `150 M/IMG20261028153400.jpg` in `validation` vs `_01.jpg` in `test`).

---

## 3. Audit Findings

| Finding ID | Severity | File / Artifact | Evidence | Why It Matters | Recommended Correction | Required Before M4? |
|---|---|---|---|---|---|---|
| **F-M0-01** | **High** | [`dataset/manifests/dataset_summary.json`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/dataset_summary.json#L169-L171), [`dataset/splits/`](file:///D:/Projects/Sand%20Incubin/dataset/splits/train.csv) | `capture_session_id` is empty on `259/259` images; `85` pairs `<= 60 s` apart (including `0 s` bursts) cross train/val/test splits. | Deterministic CV rules (M1–M4) do not train on splits, so current feature extraction is unaffected, **but future supervised ML/PSD calibration models trained on current splits risk severe tray/pour leakage.** | Assign explicit physical-pour `capture_session_id` (grouping timestamp bursts & visual tray identity) and re-split by session before any ML training. | **No** |
| **F-M0-02** | **Medium** | [`dataset/splits/validation.csv`](file:///D:/Projects/Sand%20Incubin/dataset/splits/validation.csv), [`src/dataset_manager/splitter.py`](file:///D:/Projects/Sand%20Incubin/src/dataset_manager/splitter.py) | `53 M` splits `14 / 1 / 9` (`4.2%` val, `37.5%` test) due to greedy assignment of large pHash components (largest size = `14`). | A single-image validation fold cannot evaluate hyperparameter tuning or variance for `53 M`. | Add bin-packing / cluster-size-balanced split optimization once session groups are annotated. | **No** |
| **F-M0-03** | **Medium** | [`dataset/duplicates/duplicate_report.csv`](file:///D:/Projects/Sand%20Incubin/dataset/duplicates/duplicate_report.csv) | `10` cross-category near-pHash pairs between `75 M` and `106 M` (`hamming 4–8`, similarity `0.9688–0.9844`, `0` crossing splits). | Near-identical background framing across pours triggers cross-class pHash hits, confirming tray background dominates low-frequency pHash structure. | Supplement perceptual hash with foreground-masked or ORB descriptor checks when grouping captures. | **No** |
| **F-M0-04** | **Informational** | [`dataset/manifests/images.csv`](file:///D:/Projects/Sand%20Incubin/dataset/manifests/images.csv) | `259/259` raw files intact; `0` deletions; `Mix/` (`21`) & unused `All photos sand/` (`123`) completely excluded. | Confirms clean provenance and strict data-safety adherence across Module 0 outputs. | None required; maintain exclusion checks in CI. | **No** |

---

## 4. Module 0 Readiness Verdict

**Status:** **`PASS WITH LIMITATIONS`**

Module 0 passes all dataset inventory, hash reproducibility, excluded-folder isolation, and non-destructive duplicate preservation checks (`259/259`). Its limitations (`F-M0-01`, `F-M0-02`, `F-M0-03`) strictly impact supervised train/validation/test independence and split balance, not deterministic single-image feature extraction in Module 4, provided Module 4 does not fit learned parameters across current splits without session grouping.
