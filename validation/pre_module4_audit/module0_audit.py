"""Read-only Phase 2 audit for Module 0 (dataset management).

Writes only validation/pre_module4_audit/module0_metrics.json.
Never writes to src/, config/, tests/, Raw Images/, Mix/, All photos sand/,
dataset/, or outputs/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import imagehash  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from src.dataset_manager.config import load_dataset_config  # noqa: E402
from src.dataset_manager.duplicate import DuplicateRecord, DuplicateResult  # noqa: E402
from src.dataset_manager.metadata import ImageMetadata  # noqa: E402
from src.dataset_manager.splitter import split_dataset  # noqa: E402

AUDIT_DIR = Path(__file__).resolve().parent
RAW = ROOT / "Raw Images"
CATEGORIES = ["53 M", "75 M", "106 M", "150 M", "212 M", "425 M", "600 M", "850 M", "1700 M"]
EXCLUDED = ["Mix", "All photos sand"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> dict:
    cfg = load_dataset_config(ROOT / "config" / "dataset.yaml")
    images = read_csv(ROOT / "dataset" / "manifests" / "images.csv")
    cats = read_csv(ROOT / "dataset" / "manifests" / "categories.csv")
    dup_rows = read_csv(ROOT / "dataset" / "duplicates" / "duplicate_report.csv")
    splits = {
        name: read_csv(ROOT / "dataset" / "splits" / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    summary = json.loads((ROOT / "dataset" / "manifests" / "dataset_summary.json").read_text(encoding="utf-8"))
    val_report = json.loads((ROOT / "dataset" / "manifests" / "validation_report.json").read_text(encoding="utf-8"))

    result: dict = {}
    failures: list[str] = []

    # ------------------------------------------------------------------
    # 1. Raw inventory vs manifests
    # ------------------------------------------------------------------
    raw_files: list[Path] = []
    raw_by_cat: dict[str, list[Path]] = {}
    for cat in CATEGORIES:
        files = sorted(p for p in (RAW / cat).rglob("*") if p.is_file())
        raw_by_cat[cat] = files
        raw_files.extend(files)

    dir_entries = sorted(p.name for p in RAW.iterdir())
    all_root_files = [p for p in RAW.iterdir() if p.is_file()]

    manifest_paths = {r["original_path"] for r in images}
    actual_rel = {p.relative_to(ROOT).as_posix() for p in raw_files}
    missing_from_manifest = sorted(actual_rel - manifest_paths)
    extra_in_manifest = sorted(manifest_paths - actual_rel)

    cat_counts = {cat: len(raw_by_cat[cat]) for cat in CATEGORIES}
    cat_rows = {r["category_name"]: r for r in cats}

    # Per-row field verification
    row_errors = []
    image_ids = set()
    path_by_id = {}
    sha_by_id = {}
    for row in images:
        p = ROOT / row["original_path"]
        if row["image_id"] in image_ids:
            row_errors.append(f"duplicate_image_id:{row['image_id']}")
        image_ids.add(row["image_id"])
        path_by_id[row["image_id"]] = p
        if not p.exists():
            row_errors.append(f"missing_file:{row['original_path']}")
            continue
        expected_id = f"sv_{int(row['category_id']):02d}_{hashlib.sha256(row['original_path'].encode('utf-8')).hexdigest()[:10]}"
        if row["image_id"] != expected_id:
            row_errors.append(f"id_mismatch:{row['image_id']}")
        folder = p.parent.name
        if folder != row["category_name"]:
            row_errors.append(f"wrong_folder:{row['original_path']}->{row['category_name']}")
        if int(row["category_id"]) != CATEGORIES.index(row["category_name"]):
            row_errors.append(f"category_id_mismatch:{row['original_path']}")
        if int(row["size_microns"]) != int(row["category_name"].split()[0]):
            row_errors.append(f"size_mismatch:{row['original_path']}")
        if int(row["file_size_bytes"]) != p.stat().st_size:
            row_errors.append(f"size_bytes_mismatch:{row['original_path']}")
        sha = sha256_file(p)
        sha_by_id[row["image_id"]] = sha
        if sha != row["sha256"]:
            row_errors.append(f"sha_mismatch:{row['original_path']}")
        with Image.open(p) as im:
            if (im.width, im.height) != (int(row["width"]), int(row["height"])):
                row_errors.append(f"dims_mismatch:{row['original_path']}")
            if len(im.getbands()) != int(row["channels"]):
                row_errors.append(f"channels_mismatch:{row['original_path']}")

    # No wrong-folder: every image sits under exactly one configured category folder
    nested = [p.relative_to(ROOT).as_posix() for p in raw_files if len(p.relative_to(RAW).parts) != 2]
    cat_counts_match = all(
        int(cat_rows[cat]["image_count"]) == len(raw_by_cat[cat])
        and int(cat_rows[cat]["valid_count"]) == len(raw_by_cat[cat])
        for cat in CATEGORIES
    )
    ids_stable = all(
        row["image_id"] == f"sv_{int(row['category_id']):02d}_{hashlib.sha256(row['original_path'].encode('utf-8')).hexdigest()[:10]}"
        for row in images
    )

    result["inventory"] = {
        "raw_total": len(raw_files),
        "manifest_total": len(images),
        "raw_by_category": cat_counts,
        "sum_category_counts": sum(cat_counts.values()),
        "manifest_by_category": dict(Counter(r["category_name"] for r in images)),
        "categories_csv_rows": len(cats),
        "root_stray_files": [p.name for p in all_root_files],
        "root_dirs": [d for d in dir_entries if (RAW / d).is_dir()],
        "nested_files": nested,
        "missing_from_manifest": missing_from_manifest,
        "extra_in_manifest": extra_in_manifest,
        "row_errors": row_errors,
        "categories_csv_match": cat_counts_match,
        "image_ids_unique": len(image_ids) == len(images),
        "image_ids_stable_recomputed": ids_stable,
        "resolution_distribution": dict(Counter(f"{r['width']}x{r['height']}" for r in images)),
        "channel_distribution": dict(Counter(r["channels"] for r in images)),
        "camera_models": dict(Counter(r["camera_model"] for r in images)),
    }
    if len(raw_files) != 259:
        failures.append(f"raw total {len(raw_files)} != 259")
    if not cat_counts_match:
        failures.append("categories.csv counts do not match disk")
    if row_errors:
        failures.append(f"{len(row_errors)} manifest row verification errors")

    # ------------------------------------------------------------------
    # 2. Excluded directories
    # ------------------------------------------------------------------
    excluded_counts = {}
    for name in EXCLUDED:
        excluded_counts[name] = sum(1 for p in (ROOT / name).rglob("*") if p.is_file())

    # Search every derived text artifact for excluded path tokens.
    text_artifacts: list[Path] = []
    for pattern in (
        "dataset/manifests/*.csv",
        "dataset/manifests/*.json",
        "dataset/splits/*.csv",
        "dataset/duplicates/*.csv",
        "dataset/calibration/*.json",
        "dataset/enhanced/manifests/*.csv",
        "dataset/segmented/manifests/*.csv",
        "outputs/reports/*.csv",
        "outputs/reports/*.json",
        "outputs/reports/module2/*.csv",
        "outputs/reports/module2/*.json",
        "outputs/reports/module3/*.csv",
        "outputs/reports/module3/*.json",
    ):
        text_artifacts.extend(sorted(ROOT.glob(pattern)))

    excluded_hits = []
    for path in text_artifacts:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="ignore")
        except OSError:
            continue
        for name in EXCLUDED:
            if name in text:
                # Find concrete occurrences for reporting.
                for line in text.splitlines():
                    if name in line:
                        excluded_hits.append({"file": path.relative_to(ROOT).as_posix(), "line": line[:240]})
                        break

    excluded_in_output_dirs = []
    for outdir in ("dataset/processed", "dataset/review", "dataset/enhanced", "dataset/segmented"):
        for name in EXCLUDED:
            if (ROOT / outdir / name).exists():
                excluded_in_output_dirs.append(f"{outdir}/{name}")

    # Basename collisions are expected (same phone filename scheme), so use full
    # relative paths for leakage checks. Record collisions separately as context.
    excluded_rel = set()
    excluded_basenames = set()
    for name in EXCLUDED:
        for p in (ROOT / name).rglob("*"):
            if p.is_file():
                excluded_rel.add(p.relative_to(ROOT).as_posix())
                excluded_basenames.add(p.name)
    basename_collisions = sorted(
        p.relative_to(ROOT).as_posix()
        for outdir in ("dataset/processed", "dataset/review", "dataset/enhanced", "dataset/segmented")
        for p in (ROOT / outdir).rglob("*")
        if p.is_file() and p.name in excluded_basenames
    )
    # A path is leaked only when the exact excluded relative path appears.
    path_hits = []
    for path in text_artifacts:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="ignore")
        except OSError:
            continue
        for rel in excluded_rel:
            if rel in text or rel.replace("/", "\\") in text:
                path_hits.append({"file": path.relative_to(ROOT).as_posix(), "excluded_path": rel})
                break
    # SHA-256 overlap between excluded corpora and the 259-image dataset
    # (informational only: the excluded folders are outside the dataset scope).
    excluded_shas = {}
    for rel in sorted(excluded_rel):
        try:
            excluded_shas[rel] = sha256_file(ROOT / rel)
        except OSError:
            continue
    raw_sha_set = set(sha_by_id.values())
    sha_overlap = sorted(rel for rel, sha in excluded_shas.items() if sha in raw_sha_set)

    result["excluded"] = {
        "counts": excluded_counts,
        "artifact_files_scanned": len(text_artifacts),
        "text_hits": excluded_hits[:20],
        "exact_path_hits": path_hits[:20],
        "output_dirs_with_excluded_folder": excluded_in_output_dirs,
        "basename_collisions_context_only": len(basename_collisions),
        "sha256_overlap_with_raw_dataset": len(sha_overlap),
        "sha256_overlap_examples": sha_overlap[:10],
    }
    if excluded_counts.get("Mix") != 21:
        failures.append(f"Mix count {excluded_counts.get('Mix')} != 21")
    if excluded_counts.get("All photos sand") != 382:
        failures.append(f"All photos sand count {excluded_counts.get('All photos sand')} != 382")
    if excluded_hits or path_hits or excluded_in_output_dirs:
        failures.append("excluded-directory leakage found")

    # ------------------------------------------------------------------
    # 3. Duplicates: report integrity + independent pHash reproduction
    # ------------------------------------------------------------------
    known_ids = set(image_ids)
    pair_set = set()
    dup_errors = []
    for row in dup_rows:
        a, b = row["image_id"], row["compared_image_id"]
        if a not in known_ids or b not in known_ids:
            dup_errors.append(f"unknown_id:{a}:{b}")
        if a == b:
            dup_errors.append(f"self_pair:{a}")
        key = tuple(sorted((a, b)))
        if key in pair_set:
            dup_errors.append(f"duplicate_pair:{key}")
        pair_set.add(key)
        h = int(row["hamming_distance"])
        sim = float(row["hash_similarity"])
        expected_sim = round(1.0 - h / 256.0, 4)
        if abs(sim - expected_sim) > 1e-9:
            dup_errors.append(f"similarity_mismatch:{key}:{sim}!={expected_sim}")
        if row["duplicate_type"] != "near_phash" or row["review_status"] != "review_near_duplicate":
            dup_errors.append(f"unexpected_type:{key}")
        pa, pb = path_by_id[a], path_by_id[b]
        if not pa.exists() or not pb.exists():
            dup_errors.append(f"missing_duplicate_source:{key}")
        ca = next(r for r in images if r["image_id"] == a)
        cb = next(r for r in images if r["image_id"] == b)
        if (row["original_filename"], row["original_category"], row["original_path"]) != (
            ca["filename"], ca["category_name"], ca["original_path"]
        ):
            dup_errors.append(f"original_metadata_mismatch:{key}")
        if (row["compared_filename"], row["compared_category"], row["compared_path"]) != (
            cb["filename"], cb["category_name"], cb["original_path"]
        ):
            dup_errors.append(f"compared_metadata_mismatch:{key}")

    # Recomputed duplicate map from source files
    recomputed_phashes: dict[str, str] = {}
    for idx, row in enumerate(images, 1):
        p = ROOT / row["original_path"]
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            recomputed_phashes[row["image_id"]] = str(imagehash.phash(im, hash_size=16))
        if idx % 50 == 0:
            print(f"  pHash {idx}/{len(images)}", flush=True)

    ids_sorted = sorted(image_ids)
    recomputed_pairs = {}
    all_hammings = []
    zero_hamming_pairs = []
    for i in range(len(ids_sorted)):
        hi = imagehash.hex_to_hash(recomputed_phashes[ids_sorted[i]])
        for j in range(i + 1, len(ids_sorted)):
            hj = imagehash.hex_to_hash(recomputed_phashes[ids_sorted[j]])
            h = int(hi - hj)
            all_hammings.append(h)
            if h == 0:
                zero_hamming_pairs.append((ids_sorted[i], ids_sorted[j]))
            if h <= 8:
                recomputed_pairs[tuple(sorted((ids_sorted[i], ids_sorted[j])))] = h

    missing_pairs = sorted(set(recomputed_pairs) - pair_set)
    extra_pairs = sorted(pair_set - set(recomputed_pairs))
    hamming_mismatch = [
        key for key in pair_set & set(recomputed_pairs)
        if recomputed_pairs[key] != int(next(r["hamming_distance"] for r in dup_rows if tuple(sorted((r["image_id"], r["compared_image_id"]))) == key))
    ]
    if missing_pairs or extra_pairs or hamming_mismatch:
        dup_errors.append(f"pHash_reproduction_diff:missing={len(missing_pairs)},extra={len(extra_pairs)},hamming={len(hamming_mismatch)}")

    # Connected components (union across all reported pairs, including cross-category)
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for row in dup_rows:
        union(row["image_id"], row["compared_image_id"])
    components: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        components[find(node)].append(node)
    comp_sizes = Counter(len(v) for v in components.values())
    flagged = set(parent)

    # Cross-category pairs (splitter intentionally does not union these)
    cross_cat = [
        (row["image_id"], row["compared_image_id"], row["original_category"], row["compared_category"])
        for row in dup_rows
        if row["original_category"] != row["compared_category"]
    ]
    cross_cat_cross_split = [
        (a, b, row["original_category"], row["compared_category"])
        for row in dup_rows
        if row["original_category"] != row["compared_category"]
        for a, b in [(row["image_id"], row["compared_image_id"])]
        if next(r for r in images if r["image_id"] == a)["split"]
        != next(r for r in images if r["image_id"] == b)["split"]
    ]
    cross_cat_details = [
        {
            "a": row["original_filename"],
            "a_category": row["original_category"],
            "a_split": next(r for r in images if r["image_id"] == row["image_id"])["split"],
            "b": row["compared_filename"],
            "b_category": row["compared_category"],
            "b_split": next(r for r in images if r["image_id"] == row["compared_image_id"])["split"],
            "hamming": int(row["hamming_distance"]),
            "similarity": float(row["hash_similarity"]),
        }
        for row in dup_rows
        if row["original_category"] != row["compared_category"]
    ]

    result["duplicates"] = {
        "report_rows": len(dup_rows),
        "exact_pairs": sum(1 for r in dup_rows if r["duplicate_type"] == "exact_sha256"),
        "near_pairs": sum(1 for r in dup_rows if r["duplicate_type"] == "near_phash"),
        "unique_unordered_pairs": len(pair_set),
        "flagged_images": len(flagged),
        "unflagged_images": len(image_ids - flagged),
        "hamming_distribution": dict(sorted(Counter(int(r["hamming_distance"]) for r in dup_rows).items())),
        "similarity_min": min(float(r["hash_similarity"]) for r in dup_rows),
        "similarity_max": max(float(r["hash_similarity"]) for r in dup_rows),
        "components_over_all_pairs": len(components),
        "component_size_distribution": dict(sorted(comp_sizes.items())),
        "largest_component_size": max(comp_sizes),
        "cross_category_pairs": len(cross_cat),
        "cross_category_pairs_crossing_splits": len(cross_cat_cross_split),
        "cross_category_pair_details": cross_cat_details,
        "all_pairs": len(all_hammings),
        "all_pair_hamming_stats": {
            "min": min(all_hammings),
            "max": max(all_hammings),
            "mean": float(sum(all_hammings) / len(all_hammings)),
            "median": sorted(all_hammings)[len(all_hammings) // 2],
            "le_8": sum(1 for h in all_hammings if h <= 8),
            "le_16": sum(1 for h in all_hammings if h <= 16),
            "le_32": sum(1 for h in all_hammings if h <= 32),
            "gt_32": sum(1 for h in all_hammings if h > 32),
        },
        "zero_hamming_pairs": len(zero_hamming_pairs),
        "zero_hamming_pair_examples": [
            {
                "a": next(r["filename"] for r in images if r["image_id"] == a),
                "b": next(r["filename"] for r in images if r["image_id"] == b),
                "a_category": next(r["category_name"] for r in images if r["image_id"] == a),
                "b_category": next(r["category_name"] for r in images if r["image_id"] == b),
            }
            for a, b in zero_hamming_pairs[:12]
        ],
        "report_integrity_errors": dup_errors[:30],
        "report_integrity_error_count": len(dup_errors),
        "recomputed_pairs": len(recomputed_pairs),
        "pair_set_reproduced_exactly": not missing_pairs and not extra_pairs and not hamming_mismatch,
        "decimal_similarity_formula_holds": not any("similarity_mismatch" in e for e in dup_errors),
        "exact_sha_groups": len({
            sha for sha, count in Counter(r["sha256"] for r in images).items() if count > 1
        }),
        "duplicate_basenames_distinct_paths": len(images) - len({r["filename"] for r in images}),
    }
    if dup_errors:
        failures.append(f"duplicate report errors: {len(dup_errors)}")

    # ------------------------------------------------------------------
    # 4. Splits: counts, partition integrity, reproducibility, leakage
    # ------------------------------------------------------------------
    split_map = {}
    split_rows_all = []
    for name, rows in splits.items():
        for row in rows:
            split_rows_all.append(row)
            if row["image_id"] in split_map:
                failures.append(f"image in multiple splits: {row['image_id']}")
            split_map[row["image_id"]] = name
    images_by_id = {r["image_id"]: r for r in images}
    split_partition_ok = set(split_map) == set(image_ids)
    split_field_consistent = all(
        r["split"] == split_map.get(r["image_id"])
        for r in images
    )
    manifest_vs_split_row_diff = []
    for row in split_rows_all:
        src = images_by_id.get(row["image_id"])
        if src is None:
            manifest_vs_split_row_diff.append(f"split_id_not_in_images:{row['image_id']}")
            continue
        for key in src:
            if key == "split":
                continue
            if src[key] != row.get(key, ""):
                manifest_vs_split_row_diff.append(f"{row['image_id']}:{key}")
                break
    split_counts = {name: len(rows) for name, rows in splits.items()}
    split_counts["excluded"] = 0
    per_cat = {
        cat: {name: sum(1 for r in splits[name] if r["category_name"] == cat) for name in splits}
        for cat in CATEGORIES
    }

    # Reproduce splitter deterministically from manifest metadata + reported duplicate graph.
    metadata = []
    for row in images:
        metadata.append(
            ImageMetadata(
                image_id=row["image_id"],
                filename=row["filename"],
                file_extension=Path(row["filename"]).suffix.lower(),
                original_path=row["original_path"],
                absolute_path=str(ROOT / row["original_path"]),
                category_id=int(row["category_id"]),
                category_name=row["category_name"],
                size_microns=int(row["size_microns"]),
                width=int(row["width"]),
                height=int(row["height"]),
                channels=int(row["channels"]),
                file_size_bytes=int(row["file_size_bytes"]),
                sha256=row["sha256"],
                capture_date=row["capture_date"],
                camera_model=row["camera_model"],
                capture_session_id=row["capture_session_id"] or None,
                processing_status=row["processing_status"],
                validation_status=row["validation_status"],
                split=row["split"],
            )
        )
    dup_result = DuplicateResult()
    for row in dup_rows:
        dup_result.records.append(
            DuplicateRecord(
                image_id=row["image_id"],
                original_filename=row["original_filename"],
                compared_filename=row["compared_filename"],
                hash_similarity=float(row["hash_similarity"]),
                duplicate_type=row["duplicate_type"],
                review_status=row["review_status"],
                compared_image_id=row["compared_image_id"],
                original_category=row["original_category"],
                compared_category=row["compared_category"],
                hamming_distance=int(row["hamming_distance"]),
                original_path=row["original_path"],
                compared_path=row["compared_path"],
            )
        )
    reproduced = split_dataset(metadata, cfg, duplicate_result=dup_result)
    reproduced_map = {m.image_id: m.split for m in metadata}
    split_reproduction_mismatches = sorted(
        i for i in image_ids if reproduced_map.get(i) != split_map.get(i)
    )

    # Leakage: within-category duplicate components that span >1 split
    within_parent: dict[str, str] = {}

    def wfind(x: str) -> str:
        within_parent.setdefault(x, x)
        while within_parent[x] != x:
            within_parent[x] = within_parent[within_parent[x]]
            x = within_parent[x]
        return x

    def wunion(a: str, b: str) -> None:
        ra, rb = wfind(a), wfind(b)
        if ra != rb:
            within_parent[rb] = ra

    for row in dup_rows:
        if row["original_category"] == row["compared_category"]:
            wunion(row["image_id"], row["compared_image_id"])
    wcomp: dict[str, list[str]] = defaultdict(list)
    for node in within_parent:
        wcomp[wfind(node)].append(node)
    cross_split_components = [v for v in wcomp.values() if len({split_map[x] for x in v}) > 1]

    # Observation-only timestamp adjacency (NOT session metadata).
    import datetime

    def ts(value: str) -> datetime.datetime:
        return datetime.datetime.strptime(value, "%Y:%m:%d %H:%M:%S")

    ordered = sorted(images, key=lambda r: (r["category_name"], ts(r["capture_date"])))
    gaps = []
    for left, right in zip(ordered, ordered[1:]):
        if left["category_name"] != right["category_name"]:
            continue
        seconds = (ts(right["capture_date"]) - ts(left["capture_date"])).total_seconds()
        gaps.append((seconds, left, right))
    adjacency = {
        "le_2s": sum(1 for g, _, _ in gaps if 0 <= g <= 2),
        "le_10s": sum(1 for g, _, _ in gaps if 0 <= g <= 10),
        "le_60s": sum(1 for g, _, _ in gaps if 0 <= g <= 60),
        "cross_split_le_60s": sum(
            1 for g, a, b in gaps if 0 <= g <= 60 and split_map[a["image_id"]] != split_map[b["image_id"]]
        ),
        "cross_split_examples": [
            {
                "gap_s": g,
                "category": a["category_name"],
                "a": a["filename"],
                "a_split": split_map[a["image_id"]],
                "b": b["filename"],
                "b_split": split_map[b["image_id"]],
            }
            for g, a, b in gaps
            if 0 <= g <= 60 and split_map[a["image_id"]] != split_map[b["image_id"]]
        ][:12],
        "capture_dates": dict(Counter(ts(r["capture_date"]).date().isoformat() for r in images)),
        "span_start": min(r["capture_date"] for r in images),
        "span_end": max(r["capture_date"] for r in images),
    }

    session_values = Counter(r["capture_session_id"] for r in images)
    session_in_splits = Counter(r["capture_session_id"] for r in split_rows_all)
    result["splits"] = {
        "counts": split_counts,
        "per_category": per_cat,
        "partition_covers_all_images": split_partition_ok,
        "manifest_split_field_consistent": split_field_consistent,
        "manifest_vs_split_row_differences": manifest_vs_split_row_diff[:20],
        "image_ids_unique": len(split_map) == len(split_rows_all),
        "reproduced_splitter": {
            "train": reproduced.split_counts.get("train"),
            "validation": reproduced.split_counts.get("validation"),
            "test": reproduced.split_counts.get("test"),
            "excluded": reproduced.split_counts.get("excluded"),
            "group_count": reproduced.group_count,
            "session_metadata_available": reproduced.session_metadata_available,
            "mismatched_images": split_reproduction_mismatches[:20],
            "mismatch_count": len(split_reproduction_mismatches),
        },
        "duplicate_components_within_category": len(wcomp),
        "duplicate_components_crossing_splits": len(cross_split_components),
        "crossing_component_sizes": sorted(len(v) for v in cross_split_components),
        "capture_session_id_distinct_values": len(session_values),
        "capture_session_id_null_or_blank": sum(
            1 for k, v in session_values.items() if not str(k).strip()
        ),
        "capture_session_id_values": {str(k): v for k, v in session_values.items()},
        "split_capture_session_values": {str(k): v for k, v in session_in_splits.items()},
        "timestamp_adjacency_observation": adjacency,
        "summary_group_count": summary.get("group_count"),
        "summary_note": summary.get("splitting_limitation_note"),
    }
    if split_counts != {"train": 178, "validation": 39, "test": 42, "excluded": 0}:
        failures.append(f"unexpected split counts {split_counts}")
    if not split_partition_ok or not split_field_consistent:
        failures.append("split partition/manifest inconsistency")
    if split_reproduction_mismatches:
        failures.append(f"{len(split_reproduction_mismatches)} split reassignment mismatches")

    # ------------------------------------------------------------------
    # 5. Null-metadata audit
    # ------------------------------------------------------------------
    pre = read_csv(ROOT / "dataset" / "manifests" / "preprocessing_manifest.csv")
    cal = json.loads((ROOT / "dataset" / "calibration" / "calibration.json").read_text(encoding="utf-8"))
    session_nulls = {
        "images_csv": sum(1 for r in images if not r["capture_session_id"].strip()),
        "splits_csv": sum(1 for r in split_rows_all if not r["capture_session_id"].strip()),
        "preprocessing_manifest": sum(1 for r in pre if not r["capture_session_id"].strip()),
    }
    camera_height_nulls = {
        "preprocessing_manifest": sum(1 for r in pre if not r["camera_height"].strip()),
    }
    result["metadata_nulls"] = {
        "capture_session_id": session_nulls,
        "camera_height": camera_height_nulls,
        "validation_warning_counts": val_report.get("warning_counts", {}),
        "calibration_records_with_session_field": sum(
            1 for im in cal["images"] if "capture_session_id" in im
        ),
    }

    result["failures"] = failures
    result["passed"] = not failures

    out = AUDIT_DIR / "module0_metrics.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nWROTE {out}")
    return result


if __name__ == "__main__":
    start = time.time()
    res = main()
    print(f"\nDone in {time.time() - start:.1f}s; passed={res['passed']}")
