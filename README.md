# SandVision / Sand Incubin — Dataset Management & 7x9 Grid Preprocessing

This repository contains two completed, non-destructive pipelines for the SandVision dataset:

- **Module 0 — Dataset Management, Validation & Configuration** (`src/dataset_manager/`): scans `Raw Images/`, validates the dataset, detects duplicates for review, builds manifests/reports/charts, and creates reproducible group-aware train/validation/test splits.
- **Phase 1 — 7x9 Grid Crop Preprocessing** (`src/` + `config/settings.yaml`): detects the four blue `+` corner marks on the 7x9 sand sampling grid, perspective-warps the grid into a clean crop, runs QC, and sorts outputs into `dataset/processed/` or `dataset/review/`.

## Data safety (strict)

- Original photos in `Raw Images/` are treated as **read-only**. The code never modifies, deletes, renames, or moves files in `Raw Images/`.
- `Mix/` and `All photos sand/` are **completely excluded and untouched**. They are never scanned, copied, modified, or referenced by Module 0 outputs.
- Module 0 writes only derived artifacts under `dataset/manifests/`, `dataset/splits/`, and `dataset/duplicates/`.
- Phase 1 writes only derived crops/reports under `dataset/processed/`, `dataset/review/`, and `outputs/`.
- Duplicate detection is **review-only**: duplicates are reported in CSV/manifests but never auto-deleted or auto-merged.

## Repository structure

```text
.
├── Raw Images/                  # Source dataset (READ-ONLY). Category folders like "53 M", "75 M", ...
├── Mix/                         # EXCLUDED / UNTOUCHED (not used)
├── All photos sand/             # EXCLUDED / UNTOUCHED (not used)
├── config/
│   ├── dataset.yaml             # Module 0 dataset config (categories, outputs, validation, splitting, duplicates)
│   └── settings.yaml            # Phase 1 7x9 crop/preprocessing config
├── src/
│   ├── main.py                  # Phase 1 CLI entry point (7x9 crop pipeline)
│   ├── batch_processor.py       # Phase 1 batch processing, output management, run reports
│   ├── image_loader.py          # Phase 1 image discovery and safe loading
│   ├── crosshair_detector.py    # Phase 1 multi-scale 7x9 crosshair detection
│   ├── boundary_detector.py     # Phase 1 grid boundary detection facade
│   ├── geometry.py              # Phase 1 quad geometry primitives
│   ├── cropper.py               # Phase 1 7x9 perspective-warp crop
│   ├── image_validator.py       # Phase 1 decoded-image validation helpers
│   ├── quality_control.py       # Phase 1 QC on cropped sand regions
│   ├── config.py                # Phase 1 settings loader
│   ├── models.py                # Phase 1 shared dataclasses
│   ├── __init__.py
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
│   ├── manifests/               # Module 0 outputs: images.csv, categories.csv, dataset_summary.json, validation_report.json, charts/
│   ├── splits/                  # Module 0 outputs: train.csv, validation.csv, test.csv
│   ├── duplicates/              # Module 0 outputs: duplicate_report.csv
│   ├── processed/               # Phase 1 accepted 7x9 crops (derived)
│   └── review/                  # Phase 1 flagged originals/cases (derived)
├── outputs/                     # Phase 1 reports/debug artifacts
├── tests/                       # unittest/pytest-compatible test suite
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
- `supported_extensions` — accepted image file extensions (e.g. `.jpg`, `.png`).
- `grid` — expected capture grid (`rows`, `columns`, `cell_width_inches`, `cell_height_inches`).
- `outputs.*` — derived artifact locations: `processed_dir`, `review_dir`, `manifests_dir`, `splits_dir`, `duplicates_dir`, `preprocessing_report`.
- `validation.*` — min/max dimensions, aspect-ratio bounds, allowed channels, minimum file size.
- `duplicates.*` — exact-hash + perceptual-hash settings (`phash_size`, `max_hamming_distance`).
- `splitting.*` — `train_ratio`, `val_ratio`, `test_ratio`, `random_seed`.

### Phase 1 — `config/settings.yaml`

Controls the 7x9 grid detection/cropping pipeline (input/output dirs, detection thresholds, crop size, QC thresholds, debug/report options).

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

## Phase 1 CLI usage (existing 7x9 cropping pipeline)

Phase 1 reads only `Raw Images/` and writes derived outputs to `dataset/processed/`, `dataset/review/`, and `outputs/`.

```powershell
# Full run over every configured category
py -m src.main

# Preview without writing any files
py -m src.main --dry-run --limit 10

# One category, with a debug overlay for every image
py -m src.main --category "106 M" --save-debug-all

# Custom config
py -m src.main --config config/settings.yaml --category "53 M,75 M"
```

Phase 1 outputs:

- `dataset/processed/<category>/<filename>` — accepted 7x9 crops (original filename preserved)
- `dataset/review/<category>/<filename>` — originals flagged by detection/QC for manual review
- `outputs/reports/summary.json` and `outputs/reports/results.csv` — run reports
- `outputs/debug/<category>/<name>.jpg` — optional debug overlays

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
