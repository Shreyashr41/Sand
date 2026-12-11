"""Image acquisition source abstractions for SandVision Module 1.

This module provides:
- ``ImageFrame``: a loaded frame + acquisition metadata
- ``ImageSource``: abstract acquisition interface
- ``DirectoryImageSource``: reads images from category folders (offline mode)

The directory source preserves original image resolution and reuses the
project's Phase 1 loader/validator behavior while adding Module 1 metadata.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

from src.image_loader import discover_categories, discover_images, load_image
from src.image_validator import ensure_bgr, validate_image

from .camera_metadata import (
    AcquisitionMetadata,
    Module0Lookup,
    extract_acquisition_metadata,
    load_module0_lookup,
)


@dataclass
class ImageFrame:
    """A single acquired image frame and its metadata."""

    image: Optional[np.ndarray]
    metadata: AcquisitionMetadata
    source_path: Optional[Path]
    category_name: str
    valid: bool
    error: str = ""


class ImageSource(ABC):
    """Abstract source of image frames (directory now, camera later)."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable source name."""

    @abstractmethod
    def iter_frames(self) -> Iterator[ImageFrame]:
        """Yield frames from this source."""


class DirectoryImageSource(ImageSource):
    """Offline image source backed by category subfolders in a directory."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        categories: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        supported_formats: Optional[Sequence[str]] = None,
        exif_transpose: bool = False,
        dataset_config_path: str | Path | None = "config/dataset.yaml",
        manifests_dir: str | Path | None = "dataset/manifests",
        module0_lookup: Module0Lookup | None = None,
        base_dir: str | Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.categories = list(categories) if categories is not None else None
        self.limit = None if limit is None else max(0, int(limit))
        self.supported_formats = (
            list(supported_formats)
            if supported_formats is not None
            else [".jpg", ".jpeg", ".png", ".webp"]
        )
        self.exif_transpose = bool(exif_transpose)
        self._lookup = module0_lookup
        self._dataset_config_path = dataset_config_path
        self._manifests_dir = manifests_dir
        self._base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd()

    @property
    def source_name(self) -> str:
        return f"directory:{self.root_dir}"

    def _get_lookup(self) -> Module0Lookup | None:
        if self._lookup is not None:
            return self._lookup
        try:
            self._lookup = load_module0_lookup(
                dataset_config_path=self._dataset_config_path,
                manifests_dir=self._manifests_dir,
                base_dir=self._base_dir,
            )
        except Exception:
            self._lookup = None
        return self._lookup

    def _apply_exif_transpose_if_needed(self, image: np.ndarray, path: Path) -> np.ndarray:
        if not self.exif_transpose:
            return image
        try:
            with Image.open(path) as pil_img:
                transposed = ImageOps.exif_transpose(pil_img)
                arr = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
        except Exception:
            return image
        # Convert RGB -> BGR
        if arr.ndim == 3 and arr.shape[2] == 3:
            return arr[:, :, ::-1].copy()
        return image

    def iter_frames(self) -> Iterator[ImageFrame]:
        """Yield one :class:`ImageFrame` per discovered image file."""

        root = self.root_dir
        if not root.exists() or not root.is_dir():
            return

        available = discover_categories(root, self.categories)
        pairs = discover_images(root, available, extensions=self.supported_formats)

        per_category_counts: dict[str, int] = {}
        lookup = self._get_lookup()

        for category_name, path in pairs:
            count = per_category_counts.get(category_name, 0)
            if self.limit is not None and count >= self.limit:
                continue
            per_category_counts[category_name] = count + 1

            image = load_image(path)
            if image is not None:
                image = ensure_bgr(image)
                if image is not None:
                    image = self._apply_exif_transpose_if_needed(image, path)

            is_valid, reason = validate_image(image)

            # Metadata is extracted even when decode fails (shape may be 0x0).
            shape = image.shape if image is not None else None
            metadata = extract_acquisition_metadata(
                path,
                category_name=category_name,
                image_shape=shape,
                module0_lookup=lookup,
                base_dir=self._base_dir,
            )

            yield ImageFrame(
                image=image if is_valid else None,
                metadata=metadata,
                source_path=Path(path),
                category_name=category_name,
                valid=bool(is_valid),
                error="" if is_valid else str(reason or "invalid_image"),
            )


__all__ = [
    "DirectoryImageSource",
    "ImageFrame",
    "ImageSource",
]
