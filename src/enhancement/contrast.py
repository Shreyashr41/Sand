"""Module 2.4: contrast enhancement with chromaticity preservation.

Contrast is always manipulated in a luminance-aware space (LAB ``L`` channel or
a luminance gain) so hue/chroma relationships between sand grains are kept.
Enhancement is blended and bounded so the output does not hard-clip into
saturated blacks/whites.

Public API
----------
``enhance_contrast(image, cfg, method=None)``
    Apply one contrast method and return a :class:`ContrastResult` containing
    ``image_bgr`` and, when configured, ``image_gray``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .config import ContrastConfig
from .models import ContrastResult

SUPPORTED_METHODS: Tuple[str, ...] = (
    "clahe",
    "adaptive_hist",
    "gamma",
    "lab",
    "none",
)

_METHOD_ALIASES: Dict[str, str] = {
    "clahe": "clahe",
    "lab_clahe": "clahe",
    "adaptive_hist": "adaptive_hist",
    "adaptivehist": "adaptive_hist",
    "adaptive_histogram": "adaptive_hist",
    "hist": "adaptive_hist",
    "equalize": "adaptive_hist",
    "gamma": "gamma",
    "gamma_correction": "gamma",
    "lab": "lab",
    "percentile_lab": "lab",
    "stretch": "lab",
    "none": "none",
    "identity": "none",
    "off": "none",
}


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a numpy array, got {type(image)!r}")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape!r}")
    if image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got shape {image.shape!r}")


def _resolve_method(method: str | None) -> str:
    name = str(method or "none").strip().lower()
    canonical = _METHOD_ALIASES.get(name)
    if canonical is None:
        raise ValueError(
            f"Unsupported contrast method {method!r}; "
            f"expected one of {', '.join(SUPPORTED_METHODS)}"
        )
    return canonical


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Return a ``uint8`` 3-channel BGR view/copy of the input."""

    if image.ndim == 3 and image.shape[2] == 3:
        out = image
    elif image.ndim == 3 and image.shape[2] == 1:
        out = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    else:
        out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def _gray_u8(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _clahe(cfg: ContrastConfig) -> cv2.CLAHE:
    tiles = tuple(max(1, int(v)) for v in cfg.clahe_tile_grid_size)
    return cv2.createCLAHE(
        clipLimit=max(0.01, float(cfg.clahe_clip_limit)),
        tileGridSize=tiles,
    )


def _blend_weight(cfg: ContrastConfig) -> float:
    return float(np.clip(cfg.lab_l_weight, 0.0, 1.0))


def _enhance_lab_l(
    bgr: np.ndarray,
    cfg: ContrastConfig,
    *,
    stretch: bool = False,
) -> np.ndarray:
    """CLAHE (optionally percentile-stretched) on LAB ``L`` only."""

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness, a_chan, b_chan = cv2.split(lab)

    if stretch:
        low, high = cfg.clip_percentiles
        low = float(np.clip(min(low, high), 0.0, 100.0))
        high = float(np.clip(max(low, high), 0.0, 100.0))
        if high - low < 1.0:
            low, high = 0.0, 100.0
        lo = float(np.percentile(lightness, low))
        hi = float(np.percentile(lightness, high))
        if hi - lo >= 1.0:
            lut = np.clip(
                (np.arange(256, dtype=np.float32) - lo) * (255.0 / (hi - lo)),
                0.0,
                255.0,
            ).astype(np.uint8)
            lightness = cv2.LUT(lightness, lut)

    enhanced = _clahe(cfg).apply(lightness)
    weight = _blend_weight(cfg)
    lightness = cv2.addWeighted(lightness, 1.0 - weight, enhanced, weight, 0.0)
    return cv2.cvtColor(cv2.merge([lightness, a_chan, b_chan]), cv2.COLOR_LAB2BGR)


def _adaptive_hist(bgr: np.ndarray, cfg: ContrastConfig) -> np.ndarray:
    """Global histogram equalization expressed as a bounded luminance gain."""

    gray = _gray_u8(bgr).astype(np.float32)
    equalized = cv2.equalizeHist(_gray_u8(bgr)).astype(np.float32)
    gain = equalized / np.maximum(gray, 1.0)
    weight = _blend_weight(cfg)
    gain = 1.0 + (gain - 1.0) * weight
    out = bgr.astype(np.float32) * gain[:, :, None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _gamma(bgr: np.ndarray, cfg: ContrastConfig) -> np.ndarray:
    gamma = float(np.clip(cfg.gamma, 0.05, 5.0))
    lut = np.array(
        [((value / 255.0) ** gamma) * 255.0 for value in range(256)],
        dtype=np.float32,
    )
    lut = np.clip(lut, 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(bgr, lut)


def _clipped_fraction(bgr: np.ndarray) -> float:
    if bgr.size == 0:
        return 0.0
    clipped = np.count_nonzero((bgr == 0) | (bgr == 255))
    return float(clipped) / float(bgr.size)


def _empty_result(
    method: str,
    image: np.ndarray,
    cfg: ContrastConfig,
) -> ContrastResult:
    bgr = _to_bgr(image) if image.size else np.zeros((0, 0, 3), dtype=np.uint8)
    gray = _gray_u8(bgr) if (cfg.produce_grayscale and bgr.size) else None
    return ContrastResult(
        method=method,
        image_bgr=bgr.copy(),
        image_gray=gray,
        params={"empty_image": True},
        contrast_std_before=0.0,
        contrast_std_after=0.0,
        clipped_fraction=0.0,
    )


def enhance_contrast(
    image: np.ndarray,
    cfg: ContrastConfig,
    method: str | None = None,
) -> ContrastResult:
    """Enhance contrast while preserving colour and avoiding hard clipping.

    ``method`` overrides ``cfg.method`` for a single call. Supported methods:
    ``clahe``, ``adaptive_hist``, ``gamma``, ``lab`` and ``none``. The result
    always exposes ``image_bgr`` as ``uint8`` BGR; ``image_gray`` is populated
    when ``cfg.produce_grayscale`` is true.
    """

    _validate_image(image)
    canonical = _resolve_method(method if method is not None else cfg.method)
    if image.size == 0:
        return _empty_result(canonical, image, cfg)

    bgr = _to_bgr(image)
    gray_before = _gray_u8(bgr).astype(np.float32)
    std_before = float(np.std(gray_before))

    params: Dict[str, object] = {"method": canonical}
    if canonical == "clahe":
        output = _enhance_lab_l(bgr, cfg)
        params.update(
            {
                "clahe_clip_limit": float(cfg.clahe_clip_limit),
                "clahe_tile_grid_size": list(cfg.clahe_tile_grid_size),
                "lab_l_weight": _blend_weight(cfg),
            }
        )
    elif canonical == "adaptive_hist":
        output = _adaptive_hist(bgr, cfg)
        params.update(
            {
                "blend_weight": _blend_weight(cfg),
                "lab_l_weight": _blend_weight(cfg),
            }
        )
    elif canonical == "gamma":
        output = _gamma(bgr, cfg)
        params.update({"gamma": float(np.clip(cfg.gamma, 0.05, 5.0))})
    elif canonical == "lab":
        output = _enhance_lab_l(bgr, cfg, stretch=True)
        params.update(
            {
                "clip_percentiles": list(cfg.clip_percentiles),
                "clahe_clip_limit": float(cfg.clahe_clip_limit),
                "clahe_tile_grid_size": list(cfg.clahe_tile_grid_size),
                "lab_l_weight": _blend_weight(cfg),
            }
        )
    else:  # none
        output = bgr.copy()
        params["identity"] = True

    output = np.clip(output, 0, 255).astype(np.uint8)
    gray_after = _gray_u8(output).astype(np.float32)

    return ContrastResult(
        method=canonical,
        image_bgr=output,
        image_gray=_gray_u8(output) if cfg.produce_grayscale else None,
        params=params,
        contrast_std_before=std_before,
        contrast_std_after=float(np.std(gray_after)),
        clipped_fraction=_clipped_fraction(output),
    )


__all__ = [
    "SUPPORTED_METHODS",
    "enhance_contrast",
]
