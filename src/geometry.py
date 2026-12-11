"""Quad geometry primitives used by detection, cropping and tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import Settings, load_settings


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


def is_quad_convex(quad: Sequence[Sequence[float]]) -> bool:
    """Return ``True`` when the four points form a strictly convex polygon.

    Convexity is checked against the point sequence as supplied (the detector
    already emits ``[TL, TR, BR, BL]`` order).  A self-intersecting "bowtie"
    quad therefore fails because consecutive turn directions change sign.
    """

    try:
        pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return False
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False

    signs: list[bool] = []
    for index in range(4):
        current = pts[index]
        nxt = pts[(index + 1) % 4]
        after = pts[(index + 2) % 4]
        edge_a = nxt - current
        edge_b = after - nxt
        norm = float(np.linalg.norm(edge_a) * np.linalg.norm(edge_b))
        if norm <= 1e-12:
            return False
        cross = float(
            (edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0]) / norm
        )
        if abs(cross) <= 1e-9:
            return False
        signs.append(cross > 0.0)

    return all(signs) or not any(signs)


def compute_homography_matrix(
    src_quad: Sequence[Sequence[float]],
    dst_quad: Sequence[Sequence[float]],
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Return a 3x3 float64 homography plus its condition number.

    ``(None, None)`` is returned when the points are invalid, the homography is
    non-finite, or its condition number cannot be computed.
    """

    try:
        src = np.asarray(src_quad, dtype=np.float64).reshape(-1, 2)
        dst = np.asarray(dst_quad, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        return None, None
    if src.shape != (4, 2) or dst.shape != (4, 2):
        return None, None
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(dst)):
        return None, None

    matrix = cv2.getPerspectiveTransform(
        src.astype(np.float32), dst.astype(np.float32)
    )
    if matrix is None:
        return None, None
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        return None, None

    try:
        cond = float(np.linalg.cond(matrix))
    except np.linalg.LinAlgError:  # pragma: no cover - defensive
        return matrix, None
    if not np.isfinite(cond):
        return matrix, None
    return matrix, cond


def _cfg_value(cfg: Any, name: str, default: Any) -> Any:
    return getattr(cfg, name, default)


def _geometry_config(cfg: Any) -> Any:
    return getattr(cfg, "geometry", cfg)


def _dst_rectangle(dst_w: int, dst_h: int) -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0],
            [float(dst_w - 1), 0.0],
            [float(dst_w - 1), float(dst_h - 1)],
            [0.0, float(dst_h - 1)],
        ],
        dtype=np.float64,
    )


@dataclass
class QuadValidationResult:
    """Outcome of geometric validation for one detected 7x9 quad."""

    is_valid: bool = False
    reasons: list[str] = field(default_factory=list)
    is_convex: bool = False
    area_fraction: float = 0.0
    aspect_ratio: float = 0.0  # height / width
    width_to_height_ratio: float = 0.0  # raw width / height
    canonical_aspect_ratio: float = 0.0  # max(w, h) / min(w, h)
    edge_lengths: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    opposite_width_ratio: float = 0.0
    opposite_height_ratio: float = 0.0
    interior_angles_deg: list[float] = field(default_factory=list)
    homography_cond: Optional[float] = None

    def __post_init__(self) -> None:
        if self.reasons is None:
            self.reasons = []
        if self.interior_angles_deg is None:
            self.interior_angles_deg = []

    def as_dict(self) -> dict[str, Any]:
        def _round(value: float, digits: int = 6) -> Optional[float]:
            value = float(value)
            if not np.isfinite(value):
                return None
            return round(value, digits)

        return {
            "is_valid": bool(self.is_valid),
            "reasons": list(self.reasons),
            "is_convex": bool(self.is_convex),
            "area_fraction": _round(self.area_fraction),
            "aspect_ratio": _round(self.aspect_ratio),
            "width_to_height_ratio": _round(self.width_to_height_ratio),
            "canonical_aspect_ratio": _round(self.canonical_aspect_ratio),
            "edge_lengths": [round(float(edge), 4) for edge in self.edge_lengths],
            "opposite_width_ratio": _round(self.opposite_width_ratio),
            "opposite_height_ratio": _round(self.opposite_height_ratio),
            "interior_angles_deg": [
                round(float(angle), 4) for angle in self.interior_angles_deg
            ],
            "homography_cond": (
                None if self.homography_cond is None else _round(self.homography_cond)
            ),
        }


def validate_quad_geometry(
    quad: Sequence[Sequence[float]],
    img_shape: Sequence[int],
    cfg: Optional[Settings] = None,
    *,
    homography: Optional[np.ndarray] = None,
) -> QuadValidationResult:
    """Validate a detected quad in an orientation-independent way.

    The check intentionally uses ``max(w, h) / min(w, h)`` so a portrait 7x9
    grid and a 90-degree rotated (landscape) capture are both accepted.
    """

    cfg = cfg or load_settings()
    geom = _geometry_config(cfg)

    result = QuadValidationResult()
    try:
        pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        result.reasons = ["non_finite_points"]
        return result
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        result.reasons = ["non_finite_points"]
        return result

    result.is_convex = is_quad_convex(pts)
    if not result.is_convex:
        result.reasons.append("non_convex")

    ordered = order_quad_points(pts)
    top_w, bottom_w, left_h, right_h = quad_side_lengths(ordered)
    result.edge_lengths = (top_w, bottom_w, left_h, right_h)

    width = max(top_w, bottom_w, 1e-9)
    height = max(left_h, right_h, 1e-9)
    result.aspect_ratio = float(height / width)
    result.width_to_height_ratio = float(width / height)
    result.canonical_aspect_ratio = float(max(width, height) / min(width, height))

    result.opposite_width_ratio = float(max(top_w, bottom_w) / max(min(top_w, bottom_w), 1e-9))
    result.opposite_height_ratio = float(max(left_h, right_h) / max(min(left_h, right_h), 1e-9))

    result.area_fraction = quad_area_fraction(ordered, img_shape)
    result.interior_angles_deg = [
        float(angle) for angle in quad_interior_angles(ordered)
    ]

    min_edge = float(_cfg_value(geom, "min_edge_length_px", 20.0))
    if min(result.edge_lengths) < min_edge:
        result.reasons.append("edge_length_below_min")

    max_opposite_ratio = float(
        _cfg_value(geom, "max_opposite_edge_ratio", 1.65)
    )
    if (
        result.opposite_width_ratio > max_opposite_ratio
        or result.opposite_height_ratio > max_opposite_ratio
    ):
        result.reasons.append("opposite_edge_ratio_exceeded")

    min_angle = float(_cfg_value(cfg, "crosshair_min_angle_deg", 72.0))
    max_angle = float(_cfg_value(cfg, "crosshair_max_angle_deg", 108.0))
    if any(
        angle < min_angle or angle > max_angle
        for angle in result.interior_angles_deg
    ):
        result.reasons.append("interior_angle_out_of_range")

    min_area = float(_cfg_value(cfg, "min_area_fraction", 0.02))
    max_area = float(_cfg_value(cfg, "max_area_fraction", 0.98))
    if not (min_area <= result.area_fraction <= max_area):
        result.reasons.append("area_fraction_out_of_range")

    crosshair_max = float(_cfg_value(cfg, "crosshair_max_aspect_ratio", 2.0))
    qc_max = float(_cfg_value(cfg, "qc_max_aspect_ratio", 1.55))
    preserve = bool(_cfg_value(geom, "preserve_aspect_ratio", True))
    aspect_limit = max(crosshair_max, qc_max) if preserve else crosshair_max
    if result.canonical_aspect_ratio > aspect_limit:
        result.reasons.append("aspect_ratio_out_of_range")

    dst_w = int(round(max(top_w, bottom_w)))
    dst_h = int(round(max(left_h, right_h)))

    if homography is not None:
        matrix = np.asarray(homography, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            result.reasons.append("homography_cond_too_high")
        else:
            try:
                cond = float(np.linalg.cond(matrix))
            except np.linalg.LinAlgError:  # pragma: no cover - defensive
                cond = None
            if cond is None or not np.isfinite(cond):
                result.reasons.append("homography_cond_too_high")
            else:
                result.homography_cond = cond
    elif dst_w >= 2 and dst_h >= 2:
        _, cond = compute_homography_matrix(ordered, _dst_rectangle(dst_w, dst_h))
        if cond is None:
            result.reasons.append("homography_cond_too_high")
        else:
            result.homography_cond = cond

    max_cond = float(_cfg_value(geom, "max_homography_cond", 1000000.0))
    if result.homography_cond is not None and result.homography_cond > max_cond:
        result.reasons.append("homography_cond_too_high")

    # Keep reason ordering deterministic and duplicate-free.
    seen: set[str] = set()
    unique: list[str] = []
    for reason in result.reasons:
        if reason not in seen:
            seen.add(reason)
            unique.append(reason)
    result.reasons = unique
    result.is_valid = not unique
    return result


def perspective_crop_with_homography(
    image: np.ndarray,
    quad: Sequence[Sequence[float]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """Warp ``quad`` to a rectangle and return the crop, H (float64) and info.

    A single ``cv2.getPerspectiveTransform`` call produces the 64-bit homography
    used for calibration; a float32 copy is handed to ``cv2.warpPerspective``.
    Destination sizing is identical to :func:`perspective_crop` so existing
    aspect-ratio behaviour is preserved.
    """

    info: dict[str, Any] = {
        "dst_width": 0,
        "dst_height": 0,
        "homography_cond": None,
        "ordered_quad": None,
    }

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None, None, info
    if image.ndim < 2:
        return None, None, info

    try:
        ordered = order_quad_points(quad)
    except (TypeError, ValueError):
        return None, None, info
    if not np.all(np.isfinite(ordered)):
        return None, None, info
    info["ordered_quad"] = ordered

    top_w, bottom_w, left_h, right_h = quad_side_lengths(ordered)
    dst_w = int(round(max(top_w, bottom_w)))
    dst_h = int(round(max(left_h, right_h)))
    info["dst_width"] = dst_w
    info["dst_height"] = dst_h
    if dst_w < 2 or dst_h < 2:
        return None, None, info

    matrix64, cond = compute_homography_matrix(
        ordered, _dst_rectangle(dst_w, dst_h)
    )
    info["homography_cond"] = cond
    if matrix64 is None:
        return None, None, info

    matrix32 = matrix64.astype(np.float32)
    warped = cv2.warpPerspective(
        image,
        matrix32,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if warped is None or warped.size == 0:
        return None, None, info
    return warped, matrix64, info


def perspective_crop(image: np.ndarray, quad: Sequence[Sequence[float]]) -> np.ndarray | None:
    """Warp the quad to a rectangle whose size follows the quad's own edges."""

    warped, _matrix, _info = perspective_crop_with_homography(image, quad)
    return warped


__all__ = [
    "QuadValidationResult",
    "compute_homography_matrix",
    "expand_quad_margin",
    "is_quad_convex",
    "order_quad_points",
    "perspective_crop",
    "perspective_crop_with_homography",
    "quad_area_fraction",
    "quad_aspect_ratio",
    "quad_interior_angles",
    "quad_side_lengths",
    "validate_quad_geometry",
]
