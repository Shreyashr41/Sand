"""Synthetic sand-sheet renderer used by the unit tests.

The renderer produces a 7x9 grid of dark lines on a sandy background with four
dark-blue ``+`` marks at the box corners.  Box size, canvas size and rotation can
all be varied so tests can cover normal, close-up and far distances.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


def _box_corners(
    canvas_w: int,
    canvas_h: int,
    box_w: float,
    box_h: float,
    rotation_deg: float,
    center: Point | None = None,
) -> np.ndarray:
    cx, cy = center if center is not None else (canvas_w / 2.0, canvas_h / 2.0)
    theta = np.deg2rad(rotation_deg)
    u = np.asarray([np.cos(theta), np.sin(theta)], dtype=np.float64)
    v = np.asarray([-np.sin(theta), np.cos(theta)], dtype=np.float64)
    half_w = box_w / 2.0
    half_h = box_h / 2.0
    center_vec = np.asarray([cx, cy], dtype=np.float64)
    return np.asarray(
        [
            center_vec - half_w * u - half_h * v,  # TL
            center_vec + half_w * u - half_h * v,  # TR
            center_vec + half_w * u + half_h * v,  # BR
            center_vec - half_w * u + half_h * v,  # BL
        ],
        dtype=np.float32,
    )


def make_sand_grid_image(
    canvas_w: int = 1600,
    canvas_h: int = 2000,
    box_w: float = 1120.0,
    box_h: float = 1440.0,
    *,
    rotation_deg: float = 0.0,
    center: Point | None = None,
    with_sand: bool = True,
    corner_indices: Sequence[int] = (0, 1, 2, 3),
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(image_bgr, corners_tl_tr_br_bl)`` for a synthetic sheet."""

    rng = np.random.default_rng(seed)

    if with_sand:
        base = np.asarray([150.0, 166.0, 182.0], dtype=np.float32)  # BGR
        noise = rng.normal(0.0, 9.0, size=(canvas_h, canvas_w, 3)).astype(np.float32)
        image = np.clip(base.reshape(1, 1, 3) + noise, 0, 255).astype(np.uint8)
    else:
        base = np.asarray([228.0, 228.0, 228.0], dtype=np.float32)
        noise = rng.normal(0.0, 2.0, size=(canvas_h, canvas_w, 3)).astype(np.float32)
        image = np.clip(base.reshape(1, 1, 3) + noise, 0, 255).astype(np.uint8)

    corners = _box_corners(canvas_w, canvas_h, box_w, box_h, rotation_deg, center)
    tl, tr, br, bl = corners
    cell = min(box_w / 7.0, box_h / 9.0)

    grid_color = (82, 82, 82)
    grid_thickness = max(1, int(round(cell * 0.022)))

    # Vertical grid lines (8 lines for 7 columns).
    for index in range(8):
        top = tl + (tr - tl) * (index / 7.0)
        bottom = bl + (br - bl) * (index / 7.0)
        cv2.line(
            image,
            (int(round(top[0])), int(round(top[1]))),
            (int(round(bottom[0])), int(round(bottom[1]))),
            grid_color,
            grid_thickness,
            cv2.LINE_AA,
        )

    # Horizontal grid lines (10 lines for 9 rows).
    for index in range(10):
        left = tl + (bl - tl) * (index / 9.0)
        right = tr + (br - tr) * (index / 9.0)
        cv2.line(
            image,
            (int(round(left[0])), int(round(left[1]))),
            (int(round(right[0])), int(round(right[1]))),
            grid_color,
            grid_thickness,
            cv2.LINE_AA,
        )

    blue = (180, 58, 38)  # BGR: strongly blue, dark ink
    arm = max(6, int(round(cell * 0.16)))
    mark_thickness = max(2, int(round(cell * 0.045)))

    for index in corner_indices:
        cx, cy = corners[index]
        x = int(round(cx))
        y = int(round(cy))
        cv2.line(image, (x - arm, y), (x + arm, y), blue, mark_thickness, cv2.LINE_AA)
        cv2.line(image, (x, y - arm), (x, y + arm), blue, mark_thickness, cv2.LINE_AA)

    return image, corners


def box_for_area(canvas_w: int, canvas_h: int, area_fraction: float) -> Tuple[float, float]:
    """Return a 7x9 box size occupying ``area_fraction`` of the canvas."""

    area = float(area_fraction) * float(canvas_w) * float(canvas_h)
    box_w = float(np.sqrt(area * 7.0 / 9.0))
    box_h = box_w * 9.0 / 7.0
    return box_w, box_h


__all__ = ["box_for_area", "make_sand_grid_image"]
