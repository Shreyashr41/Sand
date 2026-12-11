"""Command-line entry point for the sand-grid pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .batch_processor import print_summary, process_batch
from .config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Detect and crop the 7x9 sand sampling grid from Raw Images, "
            "then sort crops into processed/review."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to settings.yaml (defaults to config/settings.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run detection/QC but write no files.",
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
        help="Write a debug overlay for every image, not just review frames.",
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

    summary = process_batch(
        settings,
        dry_run=bool(args.dry_run),
        categories=args.category,
        limit=args.limit,
        save_debug_all=bool(args.save_debug_all),
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
