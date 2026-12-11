"""Command-line entry point for the SandVision Module 1 preprocessing pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .batch_processor import print_stage_summary, run_stage
from .config import load_settings

MODULE_CHOICES = ("all", "acquisition", "geometry", "calibration", "quality")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Acquire, validate, perspective-correct, calibrate, and quality-check "
            "7x9 sand sampling grids from Raw Images."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to settings.yaml (defaults to config/settings.yaml).",
    )
    parser.add_argument(
        "--module",
        choices=MODULE_CHOICES,
        default="all",
        help="Module 1 stage to execute (default: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run inspection/detection/QC/calibration without writing files.",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help="Only process this micron category (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images to process per category.",
    )
    parser.add_argument(
        "--save-debug-all",
        action="store_true",
        help="Write debug overlays for every image, not just review frames.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path: Optional[Path] = Path(args.config) if args.config else None
    settings = load_settings(config_path)

    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be zero or greater")

    if not settings.raw_images_path.is_dir():
        print(f"Input directory not found: {settings.raw_images_path}")
        return 2

    result = run_stage(
        settings,
        args.module,
        dry_run=bool(args.dry_run),
        categories=args.category,
        limit=args.limit,
        save_debug_all=bool(args.save_debug_all),
    )
    print_stage_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
