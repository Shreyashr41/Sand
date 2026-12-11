"""Validation helpers for decoded images."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def ensure_bgr(image: np.ndarray) -> np.ndarray | None:
    """Normalise grayscale/BGRA images to three-channel BGR."""

    if image is None or not isinstance(image, np.ndarray):
        return None
    if image.ndim == 2:
        import cv2

        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        import cv2

        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] >= 3:
        return image[:, :, :3]
    return None


def validate_image(image: np.ndarray | None, min_side: int = 16) -> Tuple[bool, str]:
    """Return ``(is_valid, reason)`` for a decoded image."""

    if image is None:
        return False, "unreadable_or_empty"
    if not isinstance(image, np.ndarray):
        return False, "not_an_array"
    if image.size == 0:
        return False, "empty_image"
    if image.ndim not in (2, 3):
        return False, "unsupported_dimensions"
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        return False, "unsupported_channels"

    height, width = int(image.shape[0]), int(image.shape[1])
    if height < min_side or width < min_side:
        return False, "image_too_small"
    return True, ""


__all__ = ["ensure_bgr", "validate_image"]
