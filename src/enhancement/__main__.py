"""Command-line entry point for SandVision Module 2 (python -m src.enhancement)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .config import load_enhancement_settings
from .pipeline import STAGE_CHOICES, print_enhancement_summary, run_enhancement_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Enhance, normalize illumination, suppress grid lines, and validate "
            "SandVision Module 1 crops for Module 3 segmentation."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to enhancement.yaml (defaults to config/enhancement.yaml).",
    )
    parser.add_argument(
        "--stage",
        choices=STAGE_CHOICES,
        default="all",
        help="Module 2 stage to execute (default: all).",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help="Filter to one or more categories (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images per category.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Process a single image filename (e.g. IMG20261028144902.jpg).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run enhancement and quality checks without writing output files.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip images that already have existing final outputs and manifest entries.",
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
    settings = load_enhancement_settings(cfg_path)

    if not settings.processed_path.is_dir():
        print(f"Processed input directory not found: {settings.processed_path}")
        return 2

    summary = run_enhancement_batch(
        settings,
        stage=args.stage,
        categories=args.category,
        limit=args.limit,
        image_name=args.image,
        dry_run=bool(args.dry_run),
        resume=True if args.resume else None,
        workers=int(args.workers),
    )
    print_enhancement_summary(summary)
    return 0 if summary.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
