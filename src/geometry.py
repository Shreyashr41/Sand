"""Quad geometry primitives used by detection, cropping and tests."""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np


def _as_quad(points: Iterable[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected exactly 4 points, got {pts.shape[0]}.")
    return pts


def order_quad_points(points: Iterable[Sequence[float]]) -> np.ndarray:
    """Order four points deterministically as ``[TL, TR, BR, BL]``.

    The classic sum/difference trick is used first.  If it produces duplicate
    indices (possible for strongly rotated quads) the points are ordered by
    angle around their centroid instead.
    """

    pts = _as_quad(points)
    s = pts.sum(axis=1)
    d = pts[:, 0] - pts[:, 1]

    indices = [int(np.argmin(s)), int(np.argmax(d)), int(np.argmax(s)), int(np.argmin(d))]
    if len(set(indices)) == 4:
        return pts[indices].astype(np.float32)

    # Fallback: sort clockwise around the centroid, then rotate so the
    # top-left-most point (smallest x + y) comes first.
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered = pts[order]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)

    # Ensure clockwise order in image coordinates (y grows downwards).
    area = _signed_area(ordered)
    if area < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)


def _signed_area(quad: np.ndarray) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def quad_side_lengths(quad: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    """Return ``(top_w, bottom_w, left_h, right_h)`` for an ordered quad."""

    tl, tr, br, bl = order_quad_points(quad)
    top_w = float(np.linalg.norm(tr - tl))
    bottom_w = float(np.linalg.norm(br - bl))
    left_h = float(np.linalg.norm(bl - tl))
    right_h = float(np.linalg.norm(br - tr))
    return top_w, bottom_w, left_h, right_h


def _interior_angle(prev: np.ndarray, current: np.ndarray, nxt: np.ndarray) -> float:
    v1 = prev - current
    v2 = nxt - current
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return 0.0
    cosine = float(np.dot(v1, v2) / (n1 * n2))
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def quad_interior_angles(quad: Sequence[Sequence[float]]) -> np.ndarray:
    """Return the four interior angles ``[TL, TR, BR, BL]`` in degrees."""

    tl, tr, br, bl = order_quad_points(quad)
    return np.asarray(
        [
            _interior_angle(bl, tl, tr),
            _interior_angle(tl, tr, br),
            _interior_angle(tr, br, bl),
            _interior_angle(br, bl, tl),
        ],
        dtype=np.float64,
    )


def quad_area_fraction(quad: Sequence[Sequence[float]], img_shape: Sequence[int]) -> float:
    """Fraction of the image area covered by the quad (0..1)."""

    height, width = int(img_shape[0]), int(img_shape[1])
    if height <= 0 or width <= 0:
        return 0.0
    pts = order_quad_points(quad)
    return float(abs(_signed_area(pts)) / (float(height) * float(width)))


def quad_aspect_ratio(quad: Sequence[Sequence[float]]) -> float:
    """Height/width ratio of the ordered quad (``9/7`` for a 7x9 grid)."""

    top_w, bottom_w, left_h, right_h = quad_side_lengths(quad)
    width = max(top_w, bottom_w, 1e-9)
    height = max(left_h, right_h, 1e-9)
    return float(height / width)


def expand_quad_margin(
    quad: Sequence[Sequence[float]],
    margin_fraction: float,
    img_shape: Sequence[int],
) -> np.ndarray:
    """Expand a quad radially from its centroid and clip it to the image.

    ``margin_fraction`` is the expansion applied to *each* edge, so the total
    linear scale becomes ``1 + 2 * margin_fraction``.
    """

    pts = order_quad_points(quad)
    height, width = int(img_shape[0]), int(img_shape[1])
    margin = max(0.0, float(margin_fraction))
    if margin <= 0.0:
        expanded = pts.copy()
    else:
        centroid = pts.mean(axis=0)
        factor = 1.0 + 2.0 * margin
        expanded = centroid + (pts - centroid) * factor

    expanded[:, 0] = np.clip(expanded[:, 0], 0.0, max(0.0, width - 1.0))
    expanded[:, 1] = np.clip(expanded[:, 1], 0.0, max(0.0, height - 1.0))
    return expanded.astype(np.float32)


def perspective_crop(image: np.ndarray, quad: Sequence[Sequence[float]]) -> np.ndarray | None:
    """Warp the quad to a rectangle whose size follows the quad's own edges."""

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim < 2:
        return None

    ordered = order_quad_points(quad)
    if not np.all(np.isfinite(ordered)):
        return None

    top_w, bottom_w, left_h, right_h = quad_side_lengths(ordered)
    dst_w = int(round(max(top_w, bottom_w)))
    dst_h = int(round(max(left_h, right_h)))
    if dst_w < 2 or dst_h < 2:
        return None

    dst = np.asarray(
        [
            [0.0, 0.0],
            [dst_w - 1.0, 0.0],
            [dst_w - 1.0, dst_h - 1.0],
            [0.0, dst_h - 1.0],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered.astype(np.float32), dst)
    if not np.all(np.isfinite(matrix)):
        return None

    return cv2.warpPerspective(
        image,
        matrix,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


__all__ = [
    "expand_quad_margin",
    "order_quad_points",
    "perspective_crop",
    "quad_area_fraction",
    "quad_aspect_ratio",
    "quad_interior_angles",
    "quad_side_lengths",
]
