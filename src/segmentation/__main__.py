"""Command-line entry point for SandVision Module 3 (py -m src.segmentation)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .config import load_segmentation_settings
from .pipeline import print_segmentation_summary, run_segmentation_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Segment sand particles from background using Module 2 accepted outputs "
            "(global, adaptive, color, and illumination-aware methods)."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to segmentation.yaml (defaults to config/segmentation.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run segmentation and proxy quality checks without writing output files.",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help='Filter to one or more categories (e.g. --category "53 M").',
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of accepted images per category.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help='Process a single image filename (e.g. --image "IMG20261028144902.jpg").',
    )
    parser.add_argument(
        "--method",
        action="append",
        default=None,
        help=(
            "Candidate method(s) to run (repeatable or comma-separated): "
            "otsu, fixed, auto_threshold, adaptive, adaptive_mean, adaptive_gaussian, "
            "color, illumination_aware, all."
        ),
    )
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="Write extra per-image debug visuals under outputs/debug/module3/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Explicitly allow overwriting existing Module 3 output files "
            "(never modifies Module 0/1/2 inputs)."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip images that already have Module 3 manifest entries and final outputs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of worker threads for batch execution (default: 4).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be zero or greater")
    if args.workers < 1:
        parser.error("--workers must be one or greater")

    cfg_path: Optional[Path] = Path(args.config) if args.config else None
    settings = load_segmentation_settings(cfg_path)

    if not settings.enhanced_path.is_dir():
        print(f"Module 2 enhanced directory not found: {settings.enhanced_path}")
        return 2

    summary = run_segmentation_batch(
        settings,
        categories=args.category,
        limit=args.limit,
        image_name=args.image,
        methods=args.method,
        dry_run=bool(args.dry_run),
        save_debug=bool(args.save_debug),
        force=bool(args.force),
        resume=True if args.resume else None,
        workers=int(args.workers),
    )
    print_segmentation_summary(summary)
    return 0 if summary.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
