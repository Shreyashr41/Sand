# Session State

## Goal and Scope
- Project: `D:\Projects\Sand Incubin` — SandVision industrial computer vision foundation.
- Active Task: **Module 3 — Particle & Background Segmentation** (**COMPLETED**).
- Module 0, Module 1 & Module 2 Status: **COMPLETE & PRESERVED** (`Raw Images/` `259`, `dataset/processed/` `257`, `dataset/enhanced/` `257` untouched).
- Input scope: **`dataset/enhanced/`** (`257` accepted Module 2 enhanced images across `53 M`..`1700 M`, class IDs `0..8`) joined read-only with `dataset/enhanced/manifests/enhancement_manifest.csv`, `minimal_enhanced`, and `grid_masks`.
- **Strict Data Safety & Restrictions**:
  - Never modify, delete, rename, or move originals in `Raw Images/` (`259`), `dataset/processed/` (`257`), or `dataset/enhanced/` (`257`). Never scan/touch `Mix/` (`21`) or `All photos sand/` (`382`).
  - Binary masks must use exact `uint8` `{0, 255}` with preserved `(H, W)` dimensions.
  - Report only reference-free proxy metrics (`metric_kind="proxy_no_ground_truth"`); explicitly note `IoU/Dice/Precision/Recall` require Module 5 annotations.

## Current Plan and Step
- **M1 Steps 1–7 (Module 0 + Module 1)**: **COMPLETED** (`116/116` tests, `257` processed + `2` review in `106 M`).
- **M2 Steps 1–5 (Module 2)**: **COMPLETED** (`195/195` tests, `257/257` accepted).
- **M3 Step 1 (Config & Candidate Segmentation Methods via OpenCode `opencode/deepseek-v4.1-flash-free`)**: **COMPLETED**.
  - Created `src/segmentation/thresholding.py`, `src/segmentation/adaptive_segmentation.py`, `src/segmentation/color_analysis.py`, and `47` unit tests in `tests/test_module3_{config,thresholding,adaptive,color_analysis}.py`.
- **M3 Step 2 (Config, Background Analysis, Morphology, Grid-Aware Refinement, Quality, Metrics, Visualization, CLI & Pipeline via Antigravity `gemini-4-hydrogen`)**: **COMPLETED**.
  - Created `config/segmentation.yaml` and `src/segmentation/{__init__,__main__,config,models,image_loader,background_analysis,morphology,mask_refinement,metrics,quality,visualization,pipeline}.py` plus `14` tests in `tests/test_module3_{morphology,mask_refinement,quality,pipeline}.py`.
- **M3 Step 3 (Speed Optimization, Grid-Mask Refinement Fixes, Memory & Resume Hardening)**: **COMPLETED**.
  - Added deterministic `[::4, ::4]` quantile/median sampling (`_sample_for_stats`) across thresholding, adaptive background guard, color analysis, illumination-aware analysis, and proxy metrics.
  - Fixed `src/segmentation/mask_refinement.py`: `k_step` bug, `7×7` (`3 px` halo) `gm_zone` expansion, `cv2.erode(non_grid_fg, cross_3x3)` geodesic seeding (removing `dist_map >= 3.5`), HSV saturation gated by `chroma_dist >= 5.0` inside `gm_zone`, and suppressed false `grid_damage_warning` when isolated neutral residue is removed.
  - Added buffer deletion + `gc.collect()` in `src/segmentation/pipeline.py` and fixed `--resume` / `allow_overwrite=False` to require `existing_rec.status == "accepted"` so `status == "error"` manifest rows always retry even when stale PNG files exist.
- **M3 Step 4 (Full 257-Image Batch Execution, Exact Report Merge, Visual QC, Final Regression & Docs)**: **COMPLETED**.
  - Completed `257 / 257` accepted Module 2 images across 4 resumed chunks (`160 + 70 + 8 + 19 = 257`): **`257` accepted, `0` review, `0` errors**.
  - Merged the 4 chunk `method_comparison` snapshots into exact `257`-image `outputs/reports/module3/method_comparison.json`.
  - Audited all `257` final masks (`missing=0`, `dim_mismatch=0`, `bad_dtype=0`, `bad_vals=0`, `9` category comparison sheets) and visually inspected `category_{53,75,212,425,850,1700}_M_comparison.png`.
  - Added `test_resume_retries_error_even_with_stale_mask` to `tests/test_module3_pipeline.py` and verified `py -m pytest -q` (**257 passed**), `py -m unittest discover -s tests -q` (**242 OK**), and `py -m src.dataset_manager validate` (**259/259 valid**).
- **Lab Viewer (`src/viewer/`)**: **COMPLETED (LOCAL SERVER STOPPED)**.
  - Created dependency-free stdlib HTTP web viewer (`__init__.py`, `__main__.py`, `data.py`, `live_runner.py`, `server.py`, `templates.py`) + `tests/test_viewer.py` (3 tests).
  - Supports read-only browsing of all 259 raw / 257 processed / 257 enhanced / 257 segmented items, category sheets, review cases, and sandboxed live M1 → M2 → M3 runs in `outputs/web_runs/<run_id>/`.
  - Verified live at `http://127.0.0.1:8765` in T3 preview browser (`0` console errors, `0` failed requests; user test run saved under `outputs/web_runs/run_00ce161dcd6c`), then stopped cleanly (`PID 22972` terminated, port `8765` free, preview tab closed).
  - Full regression verified: `py -m pytest -q` (**260 passed**) and `py -m unittest discover -s tests -q` (**245 OK**).

## Decisions Made (with Reason)
- **Balanced Proxy Selection (`illumination_aware`: 135, `color`: 83, `adaptive_gaussian`: 25, `otsu`: 14)**: Fine sand (`53 M`, `75 M`, `106 M`) prefers colour & adaptive Gaussian cues for dense low-contrast mineral speckles, while medium/coarse sand (`212 M`–`1700 M`) cleanly selects `illumination_aware` (`0.920–0.936` composite score).
- **7×7 `gm_zone` + Eroded Geodesic Grid Protection**: Prevents anti-aliased grid halos from leaking along rulings while preserving real sand particles crossing grid lines.
- **Category-Aware Min Area (`1` px at `53 M` .. `25` px at `1700 M`)**: Aligned to `~68.83 µm/px` physical calibration so fine particles are not wiped out while coarse-class sensor noise is suppressed.
- **Strict Proxy Metric Labeling**: Every manifest row and JSON report explicitly sets `metric_kind="proxy_no_ground_truth"`, `ground_truth_available=False`, and `iou/dice/precision/recall=null` until Module 5 annotations.
- **Zero-Dependency Local Viewer (`ThreadingHTTPServer`)**: Built with Python stdlib only so no third-party web framework install is required while enforcing strict allowlisted path resolution (excluding `Mix/` and `All photos sand/`) and sandboxed live runs under `outputs/web_runs/`.

## Open Questions and Blockers
- None. Modules 0–3 and SandVision Lab Viewer are **COMPLETE**; local server is stopped and can be relaunched anytime via `py -m src.viewer --host 127.0.0.1 --port 8765`.

## Next Action
- Ready for Module 4 (particle separation / morphological feature extraction / PSD) whenever requested.
