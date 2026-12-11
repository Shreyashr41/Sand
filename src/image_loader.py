"""Image discovery and safe loading."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _normalize_extensions(extensions: Optional[Sequence[str]]) -> set[str]:
    if extensions is None:
        return set(IMAGE_EXTENSIONS)
    normalized: set[str] = set()
    for ext in extensions:
        value = str(ext).strip().lower()
        if not value:
            continue
        if not value.startswith("."):
            value = f".{value}"
        normalized.add(value)
    return normalized or set(IMAGE_EXTENSIONS)


def _is_image(path: Path, extensions: Optional[Sequence[str]] = None) -> bool:
    allowed = _normalize_extensions(extensions)
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in allowed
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
    *,
    extensions: Optional[Sequence[str]] = None,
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
            (path for path in category_dir.iterdir() if _is_image(path, extensions)),
            key=lambda path: path.name.lower(),
        )
        found.extend((category, path) for path in images)
    return found


def _load_with_pillow(path: Path) -> np.ndarray | None:
    """Fallback loader for formats/encodings OpenCV cannot decode."""

    try:
        from PIL import Image
    except Exception:
        return None

    try:
        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    # Pillow gives RGB; pipeline expects BGR uint8.
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image(path: str | Path) -> np.ndarray | None:
    """Load an image in BGR, returning ``None`` for unreadable files."""

    source = Path(path)
    try:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    except Exception:
        image = None
    if image is None or getattr(image, "size", 0) == 0:
        image = _load_with_pillow(source)
    if image is None or getattr(image, "size", 0) == 0:
        return None
    # Ensure BGR uint8 for downstream OpenCV code.
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    if image.shape[2] > 3:
        image = image[:, :, :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


__all__ = [
    "IMAGE_EXTENSIONS",
    "discover_categories",
    "discover_images",
    "load_image",
]
