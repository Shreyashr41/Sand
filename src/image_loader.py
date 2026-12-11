"""Image discovery and safe loading."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _is_image(path: Path) -> bool:
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_categories(
    raw_dir: str | Path,
    categories: Sequence[str] | None = None,
) -> List[str]:
    """List category folders that actually exist below ``raw_dir``."""

    root = Path(raw_dir)
    if not root.is_dir():
        return []

    if categories is None:
        candidates = [
            child.name
            for child in sorted(root.iterdir(), key=lambda p: p.name.lower())
            if child.is_dir() and not child.name.startswith(".")
        ]
    else:
        candidates = [str(category) for category in categories]

    return [name for name in candidates if (root / name).is_dir()]


def discover_images(
    raw_dir: str | Path,
    categories: Sequence[str] | None = None,
) -> List[Tuple[str, Path]]:
    """Return ``(category, path)`` pairs for direct category sub-folders only."""

    root = Path(raw_dir)
    if not root.is_dir():
        return []

    if categories is None:
        search = discover_categories(root)
    else:
        search = list(categories)
    found: List[Tuple[str, Path]] = []
    for category in search:
        category_dir = root / category
        if not category_dir.is_dir():
            continue
        images = sorted(
            (path for path in category_dir.iterdir() if _is_image(path)),
            key=lambda path: path.name.lower(),
        )
        found.extend((category, path) for path in images)
    return found


def load_image(path: str | Path) -> np.ndarray | None:
    """Load an image in BGR, returning ``None`` for unreadable files."""

    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    except Exception:
        return None
    if image is None or image.size == 0:
        return None
    return image


__all__ = [
    "IMAGE_EXTENSIONS",
    "discover_categories",
    "discover_images",
    "load_image",
]
