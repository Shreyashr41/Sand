"""Read-only dataset & report indexer + safe artifact resolver for SandVision Viewer."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import DEFAULT_CATEGORIES

_SAFE_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_SAFE_STAGE_NAMES = {
    "input",
    "m1_marker",
    "m1_crop",
    "m2_enhanced",
    "m2_grid_mask",
    "m3_mask",
    "m3_overlay",
    "m3_candidates",
}


def _read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_csv_if_exists(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    except Exception:
        return []


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val in (None, "", "None", "null"):
        return default
    try:
        return float(val)
    except Exception:
        return default


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val in (None, "", "None", "null"):
        return default
    try:
        return int(float(val))
    except Exception:
        return default


class ViewerDataIndex:
    """In-memory read-only view across Modules 0, 1, 2, and 3 artifacts."""

    def __init__(self, repo_root: Optional[Path] = None) -> None:
        self.root = (repo_root or Path(__file__).resolve().parent.parent.parent).resolve()
        self.categories: List[str] = list(DEFAULT_CATEGORIES)
        self.summary_payload: Dict[str, Any] = {}
        self.items: List[Dict[str, Any]] = []
        self.items_by_key: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        m0_sum = _read_json_if_exists(self.root / "dataset" / "manifests" / "dataset_summary.json")
        m1_sum = _read_json_if_exists(self.root / "outputs" / "reports" / "summary.json")
        m1_cal = _read_json_if_exists(self.root / "dataset" / "calibration" / "calibration.json")
        m2_sum = _read_json_if_exists(self.root / "outputs" / "reports" / "module2" / "summary.json")
        m2_cat = _read_json_if_exists(self.root / "outputs" / "reports" / "module2" / "category_summary.json")
        m3_sum = _read_json_if_exists(self.root / "outputs" / "reports" / "module3" / "summary.json")
        m3_cat = _read_json_if_exists(self.root / "outputs" / "reports" / "module3" / "category_summary.json")
        m3_meth = _read_json_if_exists(self.root / "outputs" / "reports" / "module3" / "method_comparison.json")

        m0_rows = _read_csv_if_exists(self.root / "dataset" / "manifests" / "images.csv")
        m1_rows = _read_csv_if_exists(self.root / "dataset" / "manifests" / "preprocessing_manifest.csv")
        m2_rows = _read_csv_if_exists(self.root / "dataset" / "enhanced" / "manifests" / "enhancement_manifest.csv")
        m3_rows = _read_csv_if_exists(self.root / "dataset" / "segmented" / "manifests" / "segmentation_manifest.csv")

        m0_map = {(r.get("category", ""), r.get("filename", "")): r for r in m0_rows}
        m1_map = {(r.get("category", ""), r.get("filename", "")): r for r in m1_rows}
        m2_map = {(r.get("category", ""), r.get("filename", "")): r for r in m2_rows}
        m3_map = {(r.get("category", ""), r.get("filename", "")): r for r in m3_rows}

        all_keys: List[tuple[str, str]] = []
        seen = set()
        for src_rows in (m0_rows, m1_rows, m2_rows, m3_rows):
            for r in src_rows:
                k = (str(r.get("category") or ""), str(r.get("filename") or ""))
                if k[0] and k[1] and k not in seen:
                    seen.add(k)
                    all_keys.append(k)

        cat_rank = {c: i for i, c in enumerate(self.categories)}
        all_keys.sort(key=lambda k: (cat_rank.get(k[0], 999), k[1]))

        items: List[Dict[str, Any]] = []
        by_key: Dict[str, Dict[str, Any]] = {}

        for cat, fn in all_keys:
            r0 = m0_map.get((cat, fn), {})
            r1 = m1_map.get((cat, fn), {})
            r2 = m2_map.get((cat, fn), {})
            r3 = m3_map.get((cat, fn), {})
            stem = Path(fn).stem

            m1_status = r1.get("status") or ("processed" if r2 else "unknown")
            m2_status = r2.get("status") or ""
            m3_status = r3.get("status") or ""

            artifacts = {
                "raw": self._rel_url("raw", cat, fn)
                if (self.root / "Raw Images" / cat / fn).is_file()
                else None,
                "processed": self._rel_url("processed", cat, fn)
                if (self.root / "dataset" / "processed" / cat / fn).is_file()
                else None,
                "m1_review": self._rel_url("m1_review", cat, fn)
                if (self.root / "dataset" / "review" / cat / fn).is_file()
                else None,
                "m1_debug_marker": self._rel_url("m1_debug_marker", cat, fn)
                if (self.root / "outputs" / "debug" / "marker_detection" / cat / fn).is_file()
                else None,
                "m1_debug_perspective": self._rel_url("m1_debug_perspective", cat, fn)
                if (self.root / "outputs" / "debug" / "perspective" / cat / fn).is_file()
                else None,
                "m1_debug_quality": self._rel_url("m1_debug_quality", cat, fn)
                if (self.root / "outputs" / "debug" / "quality" / cat / fn).is_file()
                else None,
                "enhanced": self._rel_url("enhanced", cat, fn)
                if (self.root / "dataset" / "enhanced" / cat / fn).is_file()
                else None,
                "minimal_enhanced": self._rel_url("minimal_enhanced", cat, fn)
                if (self.root / "dataset" / "enhanced" / "intermediate" / "minimal_enhanced" / cat / fn).is_file()
                else None,
                "grid_mask": self._rel_url("grid_mask", cat, f"{stem}_grid_mask.png")
                if (self.root / "dataset" / "enhanced" / "grid_masks" / cat / f"{stem}_grid_mask.png").is_file()
                else None,
                "m2_comparison": self._rel_url("m2_comparison", cat, f"{stem}_comparison.png")
                if (self.root / "dataset" / "enhanced" / "comparison" / cat / f"{stem}_comparison.png").is_file()
                else None,
                "m3_mask": self._rel_url("m3_mask", cat, f"{stem}.png")
                if (self.root / "dataset" / "segmented" / cat / f"{stem}.png").is_file()
                else None,
                "m3_raw_mask": self._rel_url("m3_raw_mask", cat, f"{stem}_raw_mask.png")
                if (self.root / "dataset" / "segmented" / "masks" / cat / f"{stem}_raw_mask.png").is_file()
                else None,
                "m3_overlay": self._rel_url("m3_overlay", cat, f"{stem}_overlay.png")
                if (self.root / "dataset" / "segmented" / "overlays" / cat / f"{stem}_overlay.png").is_file()
                else None,
                "m3_background": self._rel_url("m3_background", cat, f"{stem}_background.png")
                if (self.root / "dataset" / "segmented" / "background" / cat / f"{stem}_background.png").is_file()
                else None,
                "m3_candidates": self._rel_url("m3_candidates", cat, f"{stem}_candidates.png")
                if (self.root / "dataset" / "segmented" / "candidates" / cat / f"{stem}_candidates.png").is_file()
                else None,
                "m3_comparison": self._rel_url("m3_comparison", cat, f"{stem}_comparison.png")
                if (self.root / "dataset" / "segmented" / "comparisons" / cat / f"{stem}_comparison.png").is_file()
                else None,
            }

            item = {
                "key": f"{cat}/{fn}",
                "image_id": r3.get("image_id") or r2.get("image_id") or r1.get("image_id") or r0.get("image_id") or "",
                "category": cat,
                "category_id": _safe_int(r3.get("category_id") or r1.get("category_id") or r0.get("category_id")),
                "size_microns": _safe_int(r3.get("size_microns") or r1.get("size_microns") or r0.get("size_microns")),
                "filename": fn,
                "split": r0.get("split") or "",
                "m1_status": m1_status,
                "m2_status": m2_status,
                "m3_status": m3_status,
                "width": _safe_int(r3.get("width") or r2.get("width") or r1.get("output_width") or r0.get("width")),
                "height": _safe_int(r3.get("height") or r2.get("height") or r1.get("output_height") or r0.get("height")),
                "pixels_per_inch": _safe_float(r3.get("pixels_per_inch") or r2.get("pixels_per_inch") or r1.get("pixels_per_inch")),
                "microns_per_pixel": _safe_float(r3.get("microns_per_pixel") or r2.get("microns_per_pixel") or r1.get("microns_per_pixel")),
                "calibration_status": r3.get("calibration_status") or r1.get("calibration_status") or "",
                "low_resolution_warning": str(r3.get("low_resolution_warning") or r1.get("low_resolution_warning") or "").lower() == "true",
                "m1_reasons": r1.get("reasons") or "",
                "m2_grid_confidence": _safe_float(r2.get("grid_confidence")),
                "m2_edge_preservation": _safe_float(r2.get("edge_preservation_score")),
                "m2_non_grid_ssim": _safe_float(r2.get("non_grid_ssim")),
                "m3_selected_method": r3.get("selected_method") or "",
                "m3_foreground_pct": _safe_float(r3.get("foreground_percentage")),
                "m3_components": _safe_int(r3.get("connected_component_count")),
                "m3_proxy_score": _safe_float(r3.get("composite_proxy_score")),
                "m3_grid_overlap": _safe_float(r3.get("grid_region_overlap")),
                "m3_bg_contam": _safe_float(r3.get("background_contamination")),
                "m3_edge_align": _safe_float(r3.get("boundary_edge_alignment")),
                "m3_time_ms": _safe_float(r3.get("processing_time_ms")),
                "metric_kind": r3.get("metric_kind") or "proxy_no_ground_truth",
                "artifacts": artifacts,
            }
            items.append(item)
            by_key[item["key"]] = item

        self.items = items
        self.items_by_key = by_key

        category_sheets = []
        for cat in self.categories:
            slug = cat.replace(" ", "_")
            m3_sheet_name = f"category_{slug}_comparison.png"
            m2_sheet_name = f"category_{slug}_comparison.png"
            category_sheets.append(
                {
                    "category": cat,
                    "m3_sheet": f"/api/image?kind=m3_category_sheet&filename={m3_sheet_name}"
                    if (self.root / "dataset" / "segmented" / "comparisons" / m3_sheet_name).is_file()
                    else None,
                    "m2_sheet": f"/api/image?kind=m2_category_sheet&filename={m2_sheet_name}"
                    if (self.root / "outputs" / "debug" / "module2" / "comparisons" / m2_sheet_name).is_file()
                    else None,
                }
            )

        charts = []
        charts_dir = self.root / "dataset" / "manifests" / "charts"
        for cname in ("category_distribution.png", "split_distribution.png"):
            if (charts_dir / cname).is_file():
                charts.append({"name": cname, "url": f"/api/image?kind=m0_chart&filename={cname}"})

        m3_recs = m3_sum.get("records") or []
        m3_overall = {
            "total": m3_sum.get("total", len(m3_recs)),
            "accepted": m3_sum.get("accepted", 0),
            "review": m3_sum.get("review", 0),
            "errors": m3_sum.get("errors", 0),
            "methods_used": m3_sum.get("methods_used", {}),
            "mean_foreground_pct": round(
                sum(float(r.get("foreground_percentage", 0.0)) for r in m3_recs) / len(m3_recs), 4
            ) if m3_recs else 0.0,
            "mean_proxy_score": round(
                sum(float(r.get("composite_proxy_score", 0.0)) for r in m3_recs) / len(m3_recs), 4
            ) if m3_recs else 0.0,
            "mean_grid_overlap": round(
                sum(float(r.get("grid_region_overlap", 0.0)) for r in m3_recs) / len(m3_recs), 4
            ) if m3_recs else 0.0,
            "metric_disclaimer": m3_sum.get(
                "metric_disclaimer",
                "All Module 3 quality scores are reference-free proxy metrics; ground-truth IoU/Dice/Precision/Recall require manual annotations (Module 5).",
            ),
        }

        self.summary_payload = {
            "categories": self.categories,
            "counts": {
                "raw_total": m0_sum.get("total_images", len(m0_rows)),
                "m1_processed": m1_sum.get("processed", 0),
                "m1_review": m1_sum.get("review", 0),
                "m2_accepted": m2_sum.get("accepted", 0),
                "m3_accepted": m3_overall["accepted"],
                "m3_review": m3_overall["review"],
            },
            "calibration_summary": m1_cal.get("summary", {}),
            "module2_summary": {
                "total": m2_sum.get("total", 0),
                "accepted": m2_sum.get("accepted", 0),
                "categories": m2_cat.get("categories", {}),
            },
            "module3_summary": m3_overall,
            "module3_categories": m3_cat.get("categories", {}),
            "module3_methods": m3_meth.get("methods", {}),
            "category_sheets": category_sheets,
            "charts": charts,
            "review_items": [it for it in items if it["m1_status"] != "processed" or it["m3_status"] == "review"],
        }

    @staticmethod
    def _rel_url(kind: str, category: str, filename: str) -> str:
        from urllib.parse import quote

        return f"/api/image?kind={quote(kind)}&category={quote(category)}&filename={quote(filename)}"


def resolve_artifact_path(
    repo_root: Path,
    *,
    kind: str,
    category: str = "",
    filename: str = "",
    run_id: str = "",
    stage: str = "",
) -> Optional[Path]:
    """Safely resolve an allowlisted image artifact under repo_root without traversal."""

    root = repo_root.resolve()
    if kind == "web_run":
        if not (_SAFE_RUN_ID_RE.match(run_id) and stage in _SAFE_STAGE_NAMES):
            return None
        base = (root / "outputs" / "web_runs" / run_id).resolve()
        for ext in (".png", ".jpg"):
            cand = (base / f"{stage}{ext}").resolve()
            if cand.is_relative_to(base) and cand.is_file():
                return cand
        return None

    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None

    global_kinds = {
        "m3_category_sheet": root / "dataset" / "segmented" / "comparisons",
        "m2_category_sheet": root / "outputs" / "debug" / "module2" / "comparisons",
        "m0_chart": root / "dataset" / "manifests" / "charts",
    }
    if kind in global_kinds:
        base = global_kinds[kind].resolve()
        cand = (base / filename).resolve()
        return cand if cand.is_relative_to(base) and cand.is_file() else None

    if category not in DEFAULT_CATEGORIES:
        return None

    cat_kinds = {
        "raw": root / "Raw Images",
        "processed": root / "dataset" / "processed",
        "m1_review": root / "dataset" / "review",
        "m1_debug_marker": root / "outputs" / "debug" / "marker_detection",
        "m1_debug_perspective": root / "outputs" / "debug" / "perspective",
        "m1_debug_quality": root / "outputs" / "debug" / "quality",
        "enhanced": root / "dataset" / "enhanced",
        "minimal_enhanced": root / "dataset" / "enhanced" / "intermediate" / "minimal_enhanced",
        "grid_mask": root / "dataset" / "enhanced" / "grid_masks",
        "m2_comparison": root / "dataset" / "enhanced" / "comparison",
        "m3_mask": root / "dataset" / "segmented",
        "m3_raw_mask": root / "dataset" / "segmented" / "masks",
        "m3_refined_mask": root / "dataset" / "segmented" / "refined_masks",
        "m3_overlay": root / "dataset" / "segmented" / "overlays",
        "m3_background": root / "dataset" / "segmented" / "background",
        "m3_candidates": root / "dataset" / "segmented" / "candidates",
        "m3_comparison": root / "dataset" / "segmented" / "comparisons",
    }
    base_parent = cat_kinds.get(kind)
    if base_parent is None:
        return None
    base = (base_parent / category).resolve()
    cand = (base / filename).resolve()
    return cand if cand.is_relative_to(base) and cand.is_file() else None
